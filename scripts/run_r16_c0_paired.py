"""Frozen C0 Gemma-native/Qwen-HTTP plan, live tasks, and paired artifact audit.

Uses the existing verified ZIP worker and Wave 18 official browser driver. Plan
mode never imports a model or creates scores. Run one arm/seed at a time so the
two models need not coexist in GPU memory. See docs/R16_QWEN_C0_G4.md for input
schemas and the distinction between a CPU check and a completed live G4.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import zipfile
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from typing import Any, Mapping
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

ARMS = ("gemma", "qwen")
QWEN_PROFILE = "qwen38_flash_next_w4a16_pennyroyal253"
GEMMA_PROFILE = "gemma4_26b_a4b_bf16_native"
GEMMA_MODEL = "google/gemma-4-26B-A4B-it"
FEATURES = {
    "GGC_ORCHESTRATOR": "1", "GGC_HERO_DISCOVERY": "1", "GGC_V11_PERCEPTION": "1",
    "GGC_VLM_BRIEF_CONTROLS": "1", "GGC_OPTION_EXECUTOR": "0", "GGC_LEARNED_EVIDENCE_SHADOW": "0",
}
BUDGET = {"max_consults": 32, "max_inference_s": 180.0, "emergency_reserve": .25,
          "accounting_mode": "request_wall"}
INPUT_CONTRACT = {"schema": "ggc_policy_v2", "three_shot": True, "image_count": 3,
                  "max_output_tokens": 384, "temperature": 0., "top_p": 1., "enable_thinking": False}
PROVENANCE = ("model_revision", "processor_sha", "engine_binary_sha", "wheel_lock_sha")
SOURCE_ARTIFACTS = ("adapter_sha256", "clock_contract_sha256", "normalization_sha256")
# Explicit cumulative counters only. Queue depth and cost estimates are gauges,
# so subtracting every numeric field would manufacture episode event counts.
WORKER_COUNTERS = (
    "offered", "accepted", "started", "finished", "schema_valid", "schema_invalid", "errors",
    "cache_misses", "replaced_pending", "superseded_results", "discarded_pending", "stale_results",
    "expired_results", "consumed", "lock_contention", "gpu_seconds", "latency_ms_total",
    "discarded_policy_v2_results", "unsupported_request_kind", "duplicate_requests",
    "request_identity_backpressure", "result_identity_mismatch", "fatal_contract_errors",
    "event_backpressure", "active_result_backpressure", "refresh_rejected", "program_outputs",
    "visual_token_cap_exceeded", "visual_token_count_unavailable",
)
FRAMES, CADENCE, FPS = 12000, 4, 20


class C0Error(ValueError):
    """Missing or mismatched evidence; no comparative score may be published."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise C0Error(message)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _digest(value: Any, label: str) -> str:
    _require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None
             and len(set(value)) > 1, f"Missing/malformed {label}")
    return value


def _read(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"Expected an object: {path}")
    return value


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _resolve(base: Path, value: Any, label: str) -> Path:
    _require(isinstance(value, str) and bool(value.strip()), f"Missing {label}")
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve()


def load_config(path: str | Path) -> dict:
    config = _read(path)
    _require(config.get("schema") == "r16_c0_config_v1", "Unknown C0 config schema")
    _require(config.get("comparison") == "model_and_serving_path", "C0 is a model + serving comparison")
    _require((config.get("episode_seconds"), config.get("fps"), config.get("cadence")) == (600, FPS, CADENCE),
             "C0 requires full 600-second, 20-FPS, 4-frame episodes")
    _require(config.get("budget") == BUDGET, "C0 common budget changed")
    _require(config.get("input_contract") == INPUT_CONTRACT, "C0 input/schema/sampling contract changed")
    _require(config.get("feature_flags") == FEATURES, "C0 production feature flags changed")
    seeds = config.get("seeds")
    _require(isinstance(seeds, list) and len(seeds) >= 3 and all(type(s) is int and 0 <= s < 2**32 for s in seeds)
             and len(set(seeds)) == len(seeds), "Predeclare at least three distinct integer seeds")
    _require(config.get("evaluation_split") in {"val_unseen_family", "wild_holdout"}, "Never evaluate the train split")
    _require(config.get("warmup_requests") == 1, "C0 requires one identical pre-episode warmup request per arm/seed")
    _require(type(config.get("bootstrap_seed")) is int and type(config.get("bootstrap_draws")) is int
             and config["bootstrap_draws"] >= 1000, "Predeclare source-cluster bootstrap settings")
    return config


def load_sources(path: str | Path, split: str) -> dict:
    """Read-only hydration of the existing source-graph format, not a new splitter."""
    from src.game_forge.provenance import SplitAssignment, build_source_graph, validate_no_leakage

    path = Path(path).resolve()
    document = _read(path)
    _require(document.get("schema") == "r16_c0_sources_v1", "Unknown source manifest schema")
    entries = document.get("entries")
    _require(isinstance(entries, list) and bool(entries), "Source catalog is empty")
    hydrated, resolved = [], {}
    for entry in entries:
        _require(isinstance(entry, dict), "Invalid source entry")
        key = entry.get("entry_id")
        _require(isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", key) is not None,
                 "Source entry_id must be a safe evaluator identifier")
        _require(key not in resolved, f"Duplicate source entry {key}")
        root = _resolve(path.parent, entry.get("asset_root"), "asset_root")
        _require(root.is_dir(), f"Missing asset root for {key}")
        names = entry.get("files")
        _require(isinstance(names, dict) and bool(names), f"Missing complete file map for {key}")
        files = {}
        for name, expected in names.items():
            _digest(expected, f"{key}:{name}")
            rel = Path(name)
            _require(not rel.is_absolute() and ".." not in rel.parts and "\\" not in name,
                     f"Unbounded runtime path: {name}")
            file = root / rel
            _require(not file.is_symlink() and file.is_file() and file.resolve().is_relative_to(root),
                     f"Missing/unbounded runtime file: {key}:{name}")
            files[name] = file.read_bytes()
            _require(_sha(files[name]) == expected, f"Runtime bytes changed: {key}:{name}")
        actual = set()
        for file in root.rglob("*"):
            _require(not file.is_symlink(), f"Runtime symlinks are not allowed: {key}")
            if file.is_file():
                actual.add(file.relative_to(root).as_posix())
        _require(actual == set(names), f"Runtime file map is incomplete or contains extras: {key}")
        artifacts = entry.get("audit_artifacts", {})
        for field in SOURCE_ARTIFACTS:
            artifact = _resolve(path.parent, artifacts.get(field), field)
            _require(artifact.is_file() and _sha(artifact.read_bytes()) == entry.get(field),
                     f"Missing/changed evaluator artifact: {key}:{field}")
        viewport = entry.get("viewport")
        _require(isinstance(viewport, list) and len(viewport) == 2
                 and all(type(v) is int and v > 0 for v in viewport), f"Missing viewport: {key}")
        hydrated.append({**entry, "files": files})
        resolved[key] = {**entry, "asset_root": str(root)}
    graph = build_source_graph(hydrated)
    assignment = SplitAssignment({entry["entry_id"]: entry.get("split") for entry in entries})
    audit = validate_no_leakage(graph, assignment)
    _require(audit.passed, "; ".join(audit.violations))
    provenance = json.loads(_canonical([asdict(row) for row in assignment.manifest(graph)]))
    selected = [row for row in provenance if row["split"] == split]
    _require(bool(selected), f"No games in frozen split {split}")
    # Public text/viewport affect observations; include them in the frozen identity too.
    public = {key: {name: resolved[key].get(name, "") for name in ("description", "controls", "viewport")}
              for key in sorted(resolved)}
    return {"sources_sha256": _sha(_canonical({"provenance": provenance, "public": public})),
            "source_manifest_sha256": _sha(path.read_bytes()), "provenance": provenance,
            "selected": selected, "resolved": resolved,
            "scope": "complete supplied catalog; upstream catalog completeness remains a collector obligation"}


def _bundle(path: str | Path) -> dict:
    from scripts.unified_eval_entrypoint import _read_verified_zip

    path = Path(path).resolve()
    with zipfile.ZipFile(path) as archive:
        manifest, _ = _read_verified_zip(archive)
    source = manifest.get("source_commit") or manifest.get("bundle_source_commit")
    _require(isinstance(source, str) and re.fullmatch(r"[0-9a-f]{40}", source) is not None,
             "Bundle needs its real source commit")
    return {"path": str(path), "sha256": _sha(path.read_bytes()), "source_commit": source,
            "runtime_files_sha256": manifest["bundle_sha256"]}


def load_warmup(path: str | Path, sources: dict) -> dict:
    from PIL import Image
    from scripts.ggc_blackwell_bench import request_from_row
    from src.game_compiler.compiler import _visual_inputs

    path = Path(path).resolve()
    document = _read(path)
    _require(document.get("schema") == "r16_c0_warmup_v1", "Unknown warmup schema")
    entry_id = document.get("source_entry_id")
    matching = [row for row in sources["provenance"] if row["entry_id"] == entry_id and row["split"] == "train"]
    _require(len(matching) == 1, "Warmup must use a source-grouped train entry, never a validation/holdout family")
    request = document.get("request")
    _require(isinstance(request, dict) and request.get("request_kind", "compile") == "compile",
             "Warmup must be a production compile request")
    _require(not any(key in request for key in ("game_id", "title", "source_entry_id", "image_path", "image_jpeg")),
             "Warmup request contains private identity or an unfrozen image path")
    image = _resolve(path.parent, document.get("image_path"), "warmup image")
    _require(image.is_file() and _sha(image.read_bytes()) == document.get("image_sha256"), "Warmup image changed")
    with Image.open(image) as picture:
        _require(list(picture.size) == request.get("viewport") == sources["resolved"][entry_id]["viewport"],
                 "Warmup must preserve the source's production viewport, not a reduced test thumbnail")
    _require(isinstance(request.get("crop_boxes"), list) and len(request["crop_boxes"]) == 2,
             "Warmup must freeze both production crop boxes")
    production = replace(request_from_row(request), image_path=str(image),
                         crop_boxes=tuple(tuple(box) for box in request["crop_boxes"]))
    images, _ = _visual_inputs(production)
    _require(len(images) == INPUT_CONTRACT["image_count"], "Warmup does not match the production image contract")
    return {"path": str(path), "image_path": str(image), "request": request,
            "source_provenance": matching[0], "image_sha256": document["image_sha256"],
            "warmup_sha256": _sha(_canonical({"request": request, "source": matching[0],
                                             "image_sha256": document["image_sha256"]}))}


def load_arm(path: str | Path, arm: str) -> dict:
    path = Path(path).resolve()
    document = _read(path)
    _require(document.get("schema") == "r16_c0_arm_v1" and document.get("arm") == arm,
             f"Wrong arm document for {arm}")
    provenance = document.get("provenance", {})
    _require(isinstance(provenance, dict), "Missing arm provenance")
    _require(isinstance(provenance.get("model_revision"), str)
             and re.fullmatch(r"[0-9a-f]{40}", provenance["model_revision"]) is not None,
             "Pin the actual model revision, not a mutable branch")
    for field in PROVENANCE[1:]:
        _digest(provenance.get(field), field)
    if arm == "gemma":
        from scripts.ggc_blackwell_bench import _fingerprint_weights, _model_files
        from src.game_compiler.gemma_profile import MODEL_REVISION, verify_frozen_gemma_config

        model_dir = _resolve(path.parent, document.get("model_dir"), "model_dir")
        _require((model_dir / "config.json").is_file(), "Gemma local config.json is missing")
        _require(document.get("model") == GEMMA_MODEL and document.get("profile_id") == GEMMA_PROFILE,
                 "C0 Gemma identity changed")
        _require(provenance["model_revision"] == MODEL_REVISION, "Gemma revision differs from the frozen baseline")
        model_config = verify_frozen_gemma_config(model_dir)
        files = _fingerprint_weights(model_dir, _model_files(model_dir))
        _require(document.get("native_files") == files, "Gemma model/processor file inventory changed or is incomplete")
        env = {"GGC_VLM_DIR": str(model_dir), "GGC_VLM_QUANTIZATION": "bf16",
               "GGC_MAX_VISUAL_TOKENS": "4096", "GGC_VLM_PROFILE": GEMMA_PROFILE}
        route = {"engine": "native", "model": GEMMA_MODEL, "profile_id": GEMMA_PROFILE,
                 "model_dir": str(model_dir), "quantization": "bf16", "max_visual_tokens": 4096,
                 "model_assets_sha256": _sha(_canonical(files)),
                 **{key: model_config[key] for key in ("config_sha256", "canonical_config_sha256", "model_revision")}}
        route_sha = None  # Never label a caller-supplied native digest as measured backend identity.
    else:
        from src.game_compiler.vllm_backend import BackendRouteSpec
        from src.game_compiler.qwen_profile import verify_qwen_manifest

        route = document.get("backend_route_spec")
        _require(isinstance(route, dict), "Qwen needs a frozen BackendRouteSpec")
        spec = BackendRouteSpec.from_environment({"GGC_BACKEND_ROUTE_SPEC": json.dumps(route)})
        route = spec.to_dict()
        _require(route.get("profile_id") == QWEN_PROFILE and route.get("strict_model_identity") is True,
                 "Qwen requires the verified profile and strict served-model identity")
        _require((spec.three_shot, spec.policy_v2, spec.max_output_tokens) == (True, True, 384)
                 and dict(spec.chat_template_kwargs) == {"enable_thinking": False},
                 "Qwen schema/few-shot/sampling contract changed")
        for field in ("asset_manifest", "runtime_proof"):
            _require(isinstance(route.get(field), str) and Path(route[field]).is_absolute()
                     and Path(route[field]).is_file(), f"Qwen {field} must be an existing absolute local path")
        _digest(route.get("asset_manifest_sha256"), "Qwen manifest digest")
        _require(_sha(Path(route["asset_manifest"]).read_bytes()) == route["asset_manifest_sha256"],
                 "Qwen asset manifest bytes changed")
        snapshot = route.get("readonly_snapshot")
        snapshot_sha = route.get("readonly_snapshot_sha256")
        # Existing C0 callers with no snapshot retain the CPU full verification.
        # A supplied snapshot is authoritative and never falls back to rereading
        # weights if it is missing, stale, or no longer on a readonly mount.
        snapshot_args = ({"readonly_snapshot_path": snapshot, "readonly_snapshot_sha256": snapshot_sha}
                         if snapshot is not None or snapshot_sha is not None else {})
        assets = verify_qwen_manifest(route["asset_manifest"], route["asset_manifest_sha256"], **snapshot_args)
        _require(spec.model == assets.verified_metadata["served_model"]
                 and provenance["model_revision"] == assets.verified_metadata["model_revision"],
                 "Qwen served alias/model revision differs from verified assets")
        env = spec.submission_environment()
        env.update(GGC_VLM_ENGINE="vllm", GGC_VLM_MODEL=spec.model, GGC_VLM_PROFILE=QWEN_PROFILE)
        route_sha = spec.sha256
    return {"arm": arm, "profile_id": route["profile_id"], "model": route["model"], "route": route,
            "route_config_sha": route_sha, "provenance": {field: provenance[field] for field in PROVENANCE},
            "env": env, "arm_contract_sha256": _sha(_canonical({"route": route, "provenance": provenance}))}


def arm_environment(arm: Mapping[str, Any]) -> dict[str, str]:
    return {**FEATURES, "CHIMERA_MODE": "compiler", "GGC_EVAL_FAIL_FAST": "1", "GGC_VLM_POLICY_V2": "1",
            "GGC_VLM_SUBPROCESS": "0", "GGC_MAX_CONSULTS_PER_EPISODE": "32",
            "GGC_MAX_INFERENCE_SECONDS_PER_EPISODE": "180", "GGC_CONSULT_EMERGENCY_RESERVE": "0.25",
            "GGC_INFERENCE_ACCOUNTING": "request_wall", **arm["env"]}


@contextmanager
def clean_runtime_environment():
    """Do not let an interactive notebook's unrelated GGC treatments enter C0."""
    removed = {key: value for key, value in os.environ.items() if key.startswith(("GGC_", "CHIMERA_"))}
    try:
        for key in removed:
            os.environ.pop(key)
        yield sorted(removed)
    finally:
        for key in tuple(os.environ):
            if key.startswith(("GGC_", "CHIMERA_")):
                os.environ.pop(key)
        os.environ.update(removed)


def build_plan(config: dict, *, sources: dict | None = None, bundle: dict | None = None,
               arms: dict | None = None, warmup: dict | None = None) -> dict:
    bound = all(value is not None for value in (sources, bundle, arms, warmup))
    plan = {"schema": "r16_c0_plan_v1", "status": "FROZEN_READY_FOR_LIVE" if bound else "PLAN_ONLY_INPUTS_UNBOUND",
            "config": config, "config_sha256": _sha(_canonical(config)), "episode_frames": FRAMES,
            "sources_sha256": sources["sources_sha256"] if sources else None,
            "selected": sources["selected"] if sources else None,
            "bundle": bundle, "arms": arms, "warmup": warmup, "tasks": [],
            "comparison": "model_and_serving_path", "live_executed": False}
    for index, seed in enumerate(config["seeds"]):
        # AB/BA counters a persistent early/late drift without simultaneous models.
        for arm in ARMS if index % 2 == 0 else ARMS[::-1]:
            plan["tasks"].append({"task_id": f"seed-{seed}-{arm}", "arm": arm, "seed": seed})
    plan["plan_sha256"] = _sha(_canonical(plan))
    return plan


def _effective_budget(agent: Any) -> dict:
    controller = agent._compiler
    router = controller.router
    maximum = router.max_consults_per_episode
    return {"max_consults": maximum, "max_inference_s": router.max_gpu_seconds_per_episode,
            "emergency_reserve": 1 - router.normal_gpu_limit / router.max_gpu_seconds_per_episode,
            "normal_consult_limit": router.normal_consult_limit,
            "accounting_mode": getattr(controller.worker, "_accounting_mode", None)}


def evaluate_c0_worker(agent, *, source_manifest: str, sources_sha256: str, split: str, seed: int,
                       warmup: dict, run_context=None, episode_budget: dict | None = None) -> dict:
    """Trusted evaluator callback; privileged source/score data never enters the agent."""
    from scripts.run_wave16_g4_ab_suite import _evaluate_game, _import_forge_harness
    from gga.lockstep import CADENCE as official_cadence, FPS as official_fps
    from gga.protocol import API_VERSION

    _require((API_VERSION, official_cadence, official_fps) == ("1.3", CADENCE, FPS), "Official GGA protocol mismatch")
    _import_forge_harness()
    from src.game_forge.wild_js13k_runner import WildGame, _official_game

    episode_budget = BUDGET if episode_budget is None else episode_budget
    sources = load_sources(source_manifest, split)
    _require(sources["sources_sha256"] == sources_sha256, "Source catalog changed after the plan was frozen")
    observed_warmup = load_warmup(warmup["path"], sources)
    _require(observed_warmup == warmup, "Warmup input changed after the plan was frozen")
    from scripts.ggc_blackwell_bench import request_from_row
    from src.game_compiler.compiler import _Work

    request = replace(request_from_row(warmup["request"]), image_path=warmup["image_path"],
                      crop_boxes=tuple(tuple(box) for box in warmup["request"]["crop_boxes"]))
    # Same production backend and validator, before any scene/episode exists.
    # Calling the compile primitive directly does not reserve router credit, put
    # a result in the controller inbox, or change worker episode cost counters.
    completed = agent._compiler.worker._compile(_Work(request, 0, 0, time.perf_counter()))
    warmup_output = {"status": completed.status, "schema_valid": completed.schema_valid,
                     "output_tokens": completed.output_tokens, "output_schema": completed.output_schema,
                     "total_ms": completed.total_ms, "error": completed.error,
                     "error_code": completed.error_code, "telemetry": completed.telemetry}
    if completed.status != "ready" or not completed.schema_valid or completed.error_code:
        return {"rows": [], "sources_sha256": sources_sha256, "warmup_output": warmup_output}
    rows = []
    for source in sources["selected"]:
        entry = sources["resolved"][source["entry_id"]]
        root = Path(entry["asset_root"])
        # No title/family identifiers are sent as public metadata or used by policy.
        game = WildGame(source["entry_id"], root / entry["entry_path"], root, "",
                        entry.get("description", ""), entry.get("controls", ""), tuple(entry["viewport"]), "")
        row = {"game_id": source["entry_id"], "run_id": "standard", "seed": seed,
               "viewport": entry["viewport"], "episode_frames": FRAMES, "source_provenance": source}
        stats_before = agent._compiler.worker.stats()
        fatal_before = stats_before.get("fatal_contract_errors")
        created = []

        def create_game(stack):
            runtime = _official_game(stack, game, FRAMES)
            created.append(runtime)
            return runtime

        game_started = time.perf_counter()
        row = _evaluate_game(agent, row, create_game,
                             seed=seed, query=urlencode({"seed": seed}), frames=FRAMES, wild=True,
                             read_score_metadata=True)
        row["actual_terminal_frame"] = created[0]._browser.episode_frame if created else None
        stats_after = agent._compiler.worker.stats()
        fatal_after = stats_after.get("fatal_contract_errors")
        row["fatal_contract_errors"] = (fatal_after - fatal_before
                                        if type(fatal_before) is int and type(fatal_after) is int else None)
        row["effective_budget"] = _effective_budget(agent)
        row["game_wall_s"] = time.perf_counter() - game_started
        row["compiler_diagnostics"] = agent._compiler.stats()
        # Worker counters span all games. Subtract the pre-game snapshot after
        # final drain; lifetime rejected/stale counts are not per-game events.
        row["worker_episode_delta"] = {}
        for key in WORKER_COUNTERS:
            before, after = stats_before.get(key, 0), stats_after.get(key, 0)
            _require(_number(before) and _number(after) and after >= before,
                     f"Worker counter decreased or became invalid: {key}")
            row["worker_episode_delta"][key] = after - before
        row["diagnostic_scope"] = "compiler snapshot includes lifetime worker counters; worker_episode_delta is per game after drain"
        charged = (stats_after["gpu_s"] - stats_before["gpu_s"]
                   if _number(stats_after.get("gpu_s")) and _number(stats_before.get("gpu_s")) else None)
        accepted = (stats_after["accepted"] - stats_before["accepted"]
                    if type(stats_after.get("accepted")) is int and type(stats_before.get("accepted")) is int else None)
        row["actual_budget"] = {"accepted_consults": accepted,
                                "router_consults": agent._compiler.router.consult_count,
                                "charged_inference_s": charged,
                                "overshoot_s": max(0., charged - episode_budget["max_inference_s"]) if charged is not None else None}
        row["submission_status"] = agent.telemetry_summary().get("submission", {})
        rows.append(row)
    if all(row["ok"] for row in rows):
        agent._run_identity.cadence_evidence = "official_lockstep_checked"
        agent._run_identity.seed_evidence = "agent_rng_seeded; official_browser_seed_checked"
    _require(load_sources(source_manifest, split)["sources_sha256"] == sources_sha256,
             "Source catalog changed during evaluation")
    return {"rows": rows, "sources_sha256": sources_sha256, "warmup_output": warmup_output}


def run_task(plan: dict, task_id: str, source_manifest: Path, *, timeout_s: float = 32400.) -> dict:
    from scripts.unified_eval_entrypoint import EvalRunSpec, run_bundle_evaluation
    from scripts.run_blackwell_challenger_matrix import _sample_resources
    from gga.lockstep import CADENCE as official_cadence, FPS as official_fps
    from gga.protocol import API_VERSION

    _require(plan["status"] == "FROZEN_READY_FOR_LIVE", "Live run requires all frozen inputs")
    _require((API_VERSION, official_cadence, official_fps) == ("1.3", CADENCE, FPS), "Official GGA protocol mismatch")
    matches = [row for row in plan["tasks"] if row["task_id"] == task_id]
    _require(len(matches) == 1, "Unknown task_id")
    task = matches[0]
    arm = plan["arms"][task["arm"]]
    with clean_runtime_environment() as discarded, _sample_resources() as resources:
        manifest = run_bundle_evaluation(EvalRunSpec(
            plan["bundle"]["path"], evaluator=f"{Path(__file__).resolve()}:evaluate_c0_worker",
            evaluator_kwargs={"source_manifest": str(source_manifest.resolve()),
                              "sources_sha256": plan["sources_sha256"],
                              "split": plan["config"]["evaluation_split"], "seed": task["seed"],
                              "warmup": plan["warmup"]},
            env_overrides={**arm_environment(arm), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            provenance=arm["provenance"], fail_fast=True, seed=task["seed"], cadence=CADENCE, timeout_s=timeout_s,
        ))
    return {"schema": "r16_c0_task_v1", "task": task, "plan_sha256": plan["plan_sha256"],
            "config_sha256": plan["config_sha256"], "sources_sha256": plan["sources_sha256"],
            "arm_contract_sha256": arm["arm_contract_sha256"], "run_identity": manifest.identity.to_dict(),
            "rows": manifest.results["rows"], "evaluation_wall_s": manifest.evaluation_wall_s,
            "warmup_sha256": plan["warmup"]["warmup_sha256"], "warmup_output": manifest.results["warmup_output"],
            "resources": {**resources, "scope": "whole visible device and host, sampled every 250ms"},
            "wall_scope": "submission worker load + common warmup + episodes + teardown; "
                          "external Qwen server startup excluded, record separately for G4",
            "discarded_ambient_flag_names": discarded, "live_executed": True}


def _audit_completion(event: dict, arm: dict, *, contract: dict | None = None) -> bool:
    """Shared output identity audit; the C0 defaults stay frozen.

    R18/R19 supply their separately validated, explicit treatment contracts. They
    cannot relax the serving identity, reasoning, fatal-error or token checks.
    """
    contract = {} if contract is None else contract
    telemetry = event.get("telemetry") or {}
    _require(not event.get("error_code") and not telemetry.get("fatal_contract_error"),
             "Fatal model/serving contract error blocks C0 even when another request succeeded")
    _require(telemetry.get("request_kind") == contract.get("request_kind", "compile"), "Unexpected or unidentified request kind")
    _require(telemetry.get("accounting_mode") == contract.get("accounting_mode", "request_wall"), "Inference accounting changed")
    if "request_features" in contract:
        _require(telemetry.get("request_features") == contract["request_features"],
                 "Requested ablation features did not reach the model request")
        context_bytes = telemetry.get("coach_context_bytes")
        _require(type(context_bytes) is int and context_bytes >= 0, "Missing actual context size")
    has_output = type(telemetry.get("raw_output_chars")) is int and telemetry["raw_output_chars"] > 0
    ready = event.get("status") == "ready" and event.get("schema_valid") is True
    if not has_output and not ready:
        return False
    runtime = telemetry.get("runtime_profile") or {}
    _require(runtime.get("profile_id") == arm["profile_id"] and runtime.get("served_model") == arm["model"],
             "Observed model/profile mismatch")
    observed_input = telemetry.get("input_contract")
    if contract.get("temporal_images"):
        _require(isinstance(observed_input, dict) and type(observed_input.get("image_count")) is int
                 and 1 <= observed_input["image_count"] <= 3
                 and {**observed_input, "image_count": 3} == INPUT_CONTRACT,
                 "Observed temporal image/schema/sampling mismatch")
        _require(telemetry.get("event_image_count") == observed_input["image_count"], "Missing actual event image count")
        roles = telemetry.get("event_frame_roles")
        allowed_roles = {"before_action", "after_action"}
        if contract.get("causal_temporal_images") is True:
            allowed_roles.add("during_action")
        _require(isinstance(roles, list) and len(roles) == observed_input["image_count"]
                 and all(isinstance(role, str) for role in roles)
                 and roles[0] == "current" and len(set(roles)) == len(roles)
                 and set(roles[1:]) <= allowed_roles,
                 "Temporal images must start with the current real frame and have distinct evidence roles")
        _require(type(telemetry.get("document_epoch")) is int and telemetry["document_epoch"] >= 0,
                 "Missing temporal document epoch")
    else:
        _require(observed_input == INPUT_CONTRACT, "Observed input/schema/sampling mismatch")
    _require(has_output and type(event.get("output_tokens")) is int and 0 < event["output_tokens"] <= 384,
             "No real nonempty bounded completion output")
    if arm["arm"] == "qwen":
        _require(runtime.get("asset_manifest_sha256") == arm["route"]["asset_manifest_sha256"]
                 and runtime.get("route_config_sha") == arm["route_config_sha"]
                 and runtime.get("model_revision") == arm["provenance"]["model_revision"],
                 "Observed Qwen manifest/route/revision mismatch")
    else:
        _require(all(runtime.get(key) == arm["route"].get(key) for key in
                     ("config_sha256", "canonical_config_sha256", "model_revision")),
                 "Observed native Gemma config/revision mismatch")
    return ready


def audit_task(artifact: dict, plan: dict, *, contract: dict | None = None) -> dict[tuple[str, int], dict]:
    contract = {} if contract is None else contract
    budget_contract = contract.get("budget", BUDGET)
    require_valid_output = contract.get("require_valid_game_output", True)
    _require(artifact.get("schema") == contract.get("task_schema", "r16_c0_task_v1") and artifact.get("live_executed") is True,
             "Expected an actual live C0 task artifact")
    task = artifact.get("task")
    _require(task in plan["tasks"], "Unexpected arm/seed task")
    for field in ("plan_sha256", "config_sha256", "sources_sha256"):
        _require(artifact.get(field) == plan[field], f"Frozen {field} mismatch")
    arm = plan["arms"][task["arm"]]
    _require(artifact.get("arm_contract_sha256") == arm["arm_contract_sha256"], "Arm contract mismatch")
    _require(artifact.get("warmup_sha256") == plan["warmup"]["warmup_sha256"], "Common warmup input mismatch")
    _require(_audit_completion(artifact.get("warmup_output", {}), arm, contract=contract.get("warmup_completion")),
             "Missing actual valid common warmup output")
    resources = artifact.get("resources", {})
    _require(all(_number(resources.get(key)) and resources[key] > 0 for key in ("peak_vram_gib", "host_ram_peak_gib"))
             and _number(artifact.get("evaluation_wall_s")) and artifact["evaluation_wall_s"] > 0,
             "Missing measured GPU/host memory or worker wall time")
    identity = artifact.get("run_identity", {})
    _require(identity.get("requested_mode") == identity.get("effective_mode") == "compiler"
             and identity.get("compiler_backend") == "vlm" and identity.get("fallback_reason") is None
             and identity.get("step_faults") == 0, "Rule fallback/mode mismatch/step fault blocks C0")
    _require(identity.get("seed") == task["seed"] and identity.get("cadence") == CADENCE
             and identity.get("cadence_evidence") == "official_lockstep_checked"
             and identity.get("seed_evidence") == "agent_rng_seeded; official_browser_seed_checked",
             "Missing actual paired seed or official cadence evidence")
    _require(identity.get("flags") == contract.get("environment", arm_environment(arm)), "Unexpected or missing runtime feature flag")
    _require(identity.get("bundle_sha256") == identity.get("zip_sha256") == plan["bundle"]["sha256"]
             and identity.get("bundle_source_commit") == plan["bundle"]["source_commit"]
             and identity.get("runtime_files_sha256") == plan["bundle"]["runtime_files_sha256"],
             "ZIP/runtime/source commit mismatch")
    for field in PROVENANCE:
        _require(identity.get(field) == arm["provenance"][field], f"Runtime {field} mismatch")
    if arm["route_config_sha"] is not None:
        _require(identity.get("route_config_sha") == arm["route_config_sha"], "Observed HTTP route mismatch")
    sources = {row["entry_id"]: row for row in plan["selected"]}
    rows = artifact.get("rows")
    _require(isinstance(rows, list) and len(rows) == len(sources), "Incomplete game rows")
    indexed = {}
    for row in rows:
        key = (row.get("game_id"), row.get("seed"))
        _require(key[0] in sources and key[1] == task["seed"] and key not in indexed, "Missing/duplicate game-seed pair")
        _require(row.get("source_provenance") == sources[key[0]], "Source family/runtime hash mismatch")
        _require(row.get("episode_frames") == row.get("actual_terminal_frame") == FRAMES
                 and row.get("ok") is True and row.get("agent_errors") == 0
                 and row.get("binding_errors") == 0, "Episode incomplete, shortened, or action faulted")
        _require(type(row.get("fatal_contract_errors")) is int and row["fatal_contract_errors"] == 0,
                 "Fatal or unmeasured model/serving contract errors in this episode")
        status = row.get("submission_status", {})
        _require(status.get("requested_mode") == status.get("effective_mode") == "compiler"
                 and status.get("compiler_backend") == "vlm" and status.get("fallback_reason") is None
                 and status.get("step_faults") == 0, "Per-game submission mode/fallback mismatch")
        _require(_number(row.get("raw_score")) and _number(row.get("normalized_score"))
                 and _number(row.get("score_reference")) and row["score_reference"] > 0,
                 "Missing actual score; null is not zero")
        budget = row.get("effective_budget", {})
        normal_limit = budget_contract["max_consults"] - int(budget_contract["max_consults"] * budget_contract["emergency_reserve"])
        _require(all(budget.get(field) == expected for field, expected in budget_contract.items())
                 and budget.get("normal_consult_limit") == normal_limit, "Actual budget differs from the frozen arm")
        usage = row.get("actual_budget", {})
        minimum_consults = 1 if require_valid_output else 0
        _require(type(usage.get("accepted_consults")) is int
                 and minimum_consults <= usage["accepted_consults"] <= budget_contract["max_consults"]
                 and _number(usage.get("charged_inference_s")) and usage["charged_inference_s"] >= 0
                 and (not require_valid_output or usage["charged_inference_s"] > 0)
                 and usage.get("overshoot_s") == max(0., usage["charged_inference_s"] - budget_contract["max_inference_s"]),
                 "Missing/inconsistent measured consult and wall-time budget usage")
        _require(usage["charged_inference_s"] <= budget_contract["max_inference_s"] + 1e-6,
                 "Actual inference charge exceeds the frozen comparison budget")
        completions = row.get("recent_completions")
        _require(isinstance(completions, list) and (bool(completions) or not require_valid_output), "No actual model output for this game")
        _require(type(row.get("generation_attempts")) is int and row["generation_attempts"] >= minimum_consults
                 and type(row.get("generation_errors")) is int and row["generation_errors"] >= 0,
                 "Missing measured generation attempts/errors")
        ready = sum(_audit_completion(event, arm, contract=contract.get("completion")) for event in completions)
        _require(ready > 0 or not require_valid_output, "No valid real model output for this game")
        _require(ready <= row["generation_attempts"], "Completion evidence exceeds measured generation attempts")
        indexed[key] = row
    return indexed


def compare_artifacts(plan: dict, artifacts: list[dict]) -> dict:
    _require(plan.get("status") == "FROZEN_READY_FOR_LIVE", "Comparison requires a fully bound plan")
    _require(len(artifacts) == len(plan["tasks"]), "Missing paired arm/seed artifacts")
    seen, indexed = set(), {arm: {} for arm in ARMS}
    harnesses = set()
    for artifact in artifacts:
        task_id = artifact.get("task", {}).get("task_id")
        _require(task_id not in seen, "Duplicate arm/seed artifact")
        seen.add(task_id)
        rows = audit_task(artifact, plan)
        indexed[artifact["task"]["arm"]].update(rows)
        harnesses.add(artifact["run_identity"].get("harness_commit"))
    _require(len(harnesses) == 1 and None not in harnesses and "unknown" not in harnesses,
             "Harness revision differs or is missing")
    _require(indexed["gemma"].keys() == indexed["qwen"].keys(), "Unpaired game/seed rows")
    for key, baseline in indexed["gemma"].items():
        candidate = indexed["qwen"][key]
        _require(all(baseline.get(field) == candidate.get(field) for field in ("viewport", "score_reference")),
                 "Paired viewport or actual normalization reference differs")
    groups = defaultdict(list)
    per_game = []
    for source in plan["selected"]:
        game = source["entry_id"]
        values = {arm: mean(indexed[arm][(game, seed)]["normalized_score"] for seed in plan["config"]["seeds"])
                  for arm in ARMS}
        result = {"entry_id": game, "family_component_id": source["family_component_id"],
                  "gemma_mean": values["gemma"], "qwen_mean": values["qwen"],
                  "paired_delta": values["qwen"] - values["gemma"]}
        per_game.append(result)
        groups[source["family_component_id"]].append(result)
    grouped = [{"family_component_id": component,
                **{field: mean(row[field] for row in rows) for field in ("gemma_mean", "qwen_mean", "paired_delta")}}
               for component, rows in sorted(groups.items())]
    ci = None
    if len(grouped) > 1:
        rng = random.Random(plan["config"]["bootstrap_seed"])
        samples = sorted(mean(rng.choice(grouped)["paired_delta"] for _ in grouped)
                         for _ in range(plan["config"]["bootstrap_draws"]))
        ci = [samples[int(.025 * (len(samples) - 1))], samples[int(.975 * (len(samples) - 1))]]
    diagnostics = {}
    for arm in ARMS:
        tasks = [artifact for artifact in artifacts if artifact["task"]["arm"] == arm]
        rows = list(indexed[arm].values())
        events = [event for row in rows for event in row["recent_completions"]]

        def p95(values):
            values = sorted(value for value in values if _number(value))
            return values[max(0, math.ceil(.95 * len(values)) - 1)] if values else None

        diagnostics[arm] = {
            "generation_attempts": sum(row["generation_attempts"] for row in rows),
            "generation_errors": sum(row["generation_errors"] for row in rows),
            "charged_inference_s": sum(row["actual_budget"]["charged_inference_s"] for row in rows),
            "inference_budget_overshoot_s": sum(row["actual_budget"]["overshoot_s"] for row in rows),
            "schema_valid_completions": sum(event.get("status") == "ready" and event.get("schema_valid") is True for event in events),
            "step_p95_ms": p95(value for row in rows for value in row.get("step_ms", [])),
            "ttft_p95_ms": p95(event.get("ttft_ms") for event in events),
            "request_p95_ms": p95(event.get("total_ms") for event in events),
            "verified_control_game_seeds": sum(row.get("first_verified_control_frame") is not None for row in rows),
            "policy_dispatched_game_seeds": sum((row.get("vlm_policy_v2_dispatched") or 0) > 0 for row in rows),
            "peak_vram_gib": max(task["resources"]["peak_vram_gib"] for task in tasks),
            "host_ram_peak_gib": max(task["resources"]["host_ram_peak_gib"] for task in tasks),
            "submission_worker_wall_s": sum(task["evaluation_wall_s"] for task in tasks),
        }
    return {"schema": "r16_c0_comparison_v1", "status": "AUDITED_COMPLETE", "plan_sha256": plan["plan_sha256"],
            "comparison": "model_and_serving_path", "promotion": "NOT_EVALUATED_G4_REQUIRED",
            "paired_game_seeds": len(indexed["gemma"]), "source_components": len(grouped),
            "source_balanced": {field: mean(row[field] for row in grouped)
                                for field in ("gemma_mean", "qwen_mean", "paired_delta")},
            "game_balanced": {field: mean(row[field] for row in per_game)
                              for field in ("gemma_mean", "qwen_mean", "paired_delta")},
            "source_cluster_bootstrap_95pct": ci,
            "uncertainty_note": "descriptive source-cluster bootstrap; three seeds are averaged within each game; "
                                "one source component cannot estimate between-family uncertainty",
            "per_game": per_game, "per_source_component": grouped, "diagnostics": diagnostics,
            "efficiency_limit": "Qwen external server startup is excluded from worker wall; record launcher startup "
                                "separately before any end-to-end efficiency claim; the shared time budget is an "
                                "admission threshold, not a hard cancellation deadline, and actual overshoot is retained"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run-task", metavar="TASK_ID")
    mode.add_argument("--compare", nargs="+", metavar="TASK_JSON")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/r16_c0.json")
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--gemma-arm", type=Path)
    parser.add_argument("--qwen-arm", type=Path)
    parser.add_argument("--warmup", type=Path)
    parser.add_argument("--frozen-plan", type=Path)
    parser.add_argument("--timeout-s", type=float, default=32400.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        inputs = (args.sources, args.bundle, args.gemma_arm, args.qwen_arm, args.warmup)
        _require(not any(inputs) or all(inputs), "Bind --sources, --bundle, --gemma-arm, --qwen-arm and --warmup together")
        if all(inputs):
            sources = load_sources(args.sources, config["evaluation_split"])
            plan = build_plan(config, sources=sources, bundle=_bundle(args.bundle),
                              arms={"gemma": load_arm(args.gemma_arm, "gemma"), "qwen": load_arm(args.qwen_arm, "qwen")},
                              warmup=load_warmup(args.warmup, sources))
        elif args.frozen_plan:
            plan = _read(args.frozen_plan)
            _require(plan.get("config") == config, "Config differs from frozen plan")
            expected = plan.get("plan_sha256")
            _require(_sha(_canonical({k: v for k, v in plan.items() if k != "plan_sha256"})) == expected,
                     "Frozen plan digest mismatch")
        else:
            plan = build_plan(config)
        if args.frozen_plan and all(inputs):
            _require(_read(args.frozen_plan) == plan, "Inputs differ from the frozen plan")
        if args.plan:
            result = plan
        elif args.run_task:
            _require(all(inputs) and args.frozen_plan is not None, "Live run must revalidate every frozen input")
            result = run_task(plan, args.run_task, args.sources, timeout_s=args.timeout_s)
            try:
                audit_task(result, plan)
                result["audit_status"] = "AUDITED_TASK_COMPLETE"
            except C0Error as exc:
                result["audit_status"], result["audit_error"] = "BLOCKED_INCOMPLETE_EVIDENCE", str(exc)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                return 2
        else:
            _require(args.frozen_plan is not None, "Comparison requires the frozen plan")
            result = compare_artifacts(plan, [_read(path) for path in args.compare])
        code = 0
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        result, code = {"status": "BLOCKED_INCOMPLETE_EVIDENCE", "error": f"{type(exc).__name__}: {exc}"}, 2
        manifest = getattr(exc, "manifest", None)
        if manifest is not None:
            result["run_identity"] = manifest.to_dict()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result.get("status", result.get("audit_status")), "output": str(args.output)}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
