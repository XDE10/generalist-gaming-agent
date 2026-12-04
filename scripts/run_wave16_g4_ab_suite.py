"""Run the paired Wave 16–18 suites using one verified submission process per arm.

Offline: python scripts/run_wave16_g4_ab_suite.py --dry-run-synthetic
G4: python scripts/run_wave16_g4_ab_suite.py --live --wild-root WILD \
    --baseline-bundle SUBMISSION.zip --baseline-route ROUTE.json --output report.json

Live mode uses a running local Blackwell inference server. ROUTE.json accepts a
BackendRouteSpec directly or a challenger-matrix arm containing backend_route_spec.
Supply model_revision, processor_sha, engine_binary_sha and wheel_lock_sha in
the route document's provenance object (or the corresponding GGC_* environment
variables). The optional comparison_unit overrides the route's engine_metadata
for comparison descriptors. A 14-game registry can be selected with
--wild-registry. Wild games expose evaluation scores via __GGA_BENCH__.getState.
Omitted candidate paths reuse the baseline inputs with the candidate flags.
The report includes the formal gate for each suite. Overall promotion requires
all three suites to qualify for the same promotion path.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

COUNTS = {"wild": 14, "forge": 20, "cpg_v3": 24}
CADENCE, FPS = 4, 20
ARMS = ("baseline", "candidate")
FLAGS = (
    "GGC_VLM_BRIEF_CONTROLS", "GGC_HERO_DISCOVERY", "GGC_ORCHESTRATOR",
    "GGC_OPTION_EXECUTOR", "GGC_LEARNED_EVIDENCE_SHADOW",
)
PROVENANCE = ("model_revision", "processor_sha", "engine_binary_sha", "wheel_lock_sha")
RUN_FIELDS = ("harness_commit", "bundle_source_commit", "bundle_sha256", "runtime_files_sha256",
              "flags", "route_config_sha", *PROVENANCE)
INCONCLUSIVE = "INCONCLUSIVE_MISSING_EVIDENCE"

# The fixture exercises the real verified ZIP/worker protocol without a model.
SYNTHETIC_AGENT = '''\
import os

class Agent:
    def __init__(self):
        self.submission_status = dict(requested_mode="synthetic", effective_mode="synthetic",
                                      fallback_reason=None, compiler_backend="fixture")
        self.calls = 0
        self.bonus = int(os.environ["GGC_ORCHESTRATOR"])

    def step(self, obs, tools):
        self.calls += 1
        return obs.target + self.bonus
'''


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _flags(arm: str) -> dict[str, str]:
    return dict.fromkeys(FLAGS, "1" if arm == "candidate" else "0")


def _fixture_bundle(path: Path) -> None:
    from scripts.build_submission_bundle import (
        BUNDLE_FORMAT, _file_records, _json_bytes, _zip_payload,
    )
    from scripts.unified_eval_entrypoint import _git_commit

    payload = {"agent.py": SYNTHETIC_AGENT.encode()}
    files = _file_records(payload)
    path.write_bytes(_zip_payload(payload, {
        "format": BUNDLE_FORMAT, "files": files, "file_count": len(files),
        "bundle_sha256": _hash(_json_bytes(files)), "source_commit": _git_commit(),
    }))


def _play_fixtures(agent, seed: int) -> dict:
    results = {}
    for suite in ("wild", "forge"):
        rows = []
        for index in range(COUNTS[suite]):
            target = 2 + (index + seed) % 4
            started = time.perf_counter()
            score = agent.step(SimpleNamespace(target=target), [])
            step_ms = (time.perf_counter() - started) * 1000
            rows.append({
                "game_id": f"fixture-{suite}-{index:02d}", "run_id": str(index), "seed": seed,
                "archetype": "fixture", "raw_score": score, "normalized_score": score / 10,
                "step_ms": [step_ms], "ok": True, "agent_errors": 0,
                "generation_attempts": 1, "generation_errors": 0, "binding_errors": 0,
                "agent_decision_index": agent.calls,
            })
        results[suite] = rows
    return results


def _import_forge_harness() -> None:
    """Expose the trusted driver package, keeping the ZIP's runtime import path."""
    name = "src.game_forge"
    if name in sys.modules:
        return
    path = ROOT / "src" / "game_forge" / "__init__.py"
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=[str(path.parent)])
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load the Forge and JS13K evaluation drivers")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


def _terminal_truth(stack, game, frames: int, *, wild: bool, read_score_metadata: bool = False) -> dict:
    from src.game_forge.lockstep_adapter import _TRUTH_JS, _scoped_attribute

    browser = game._browser
    original = browser._run_pictured_frame
    truth = {}
    script = _TRUTH_JS
    if wild:
        script = """() => {
          const bench = window.__GGA_BENCH__;
          return bench?.getState?.() ?? (bench && {
            phase: bench.getPhase?.(), score: bench.getScore?.(),
            best_score: bench.getBestScore?.(), human_reference: bench.human_reference,
          }) ?? null;
        }"""
        if read_score_metadata:
            script = """() => {
              const bench = window.__GGA_BENCH__;
              if (!bench) return null;
              const state = bench.getState?.() ?? {};
              const positive = value => typeof value === 'number' && Number.isFinite(value) && value > 0;
              const reference = [state.human_reference, bench.human_reference]
                .find(positive) ?? bench.getMetadata?.()?.human_reference;
              return {
                ...state,
                phase: state.phase ?? bench.getPhase?.(),
                score: state.score ?? bench.getScore?.(),
                best_score: state.best_score ?? bench.getBestScore?.(),
                human_reference: reference,
              };
            }"""

    async def pictured_frame():
        result = await original()
        if browser.episode_frame == frames:
            value = await asyncio.wait_for(browser.page.evaluate(script), timeout=2)
            if isinstance(value, dict):
                truth.update(value)
        return result

    stack.enter_context(_scoped_attribute(browser, "_run_pictured_frame", pictured_frame))
    return truth


def _drive(agent, game, frames: int, row: dict, stats: dict) -> None:
    from gga.protocol import Action, validate

    game.initialize({"minutes": frames / (FPS * 60)})
    tools = game.tools()
    last_frame = -1
    while True:
        obs = game.get_observation()
        frame = obs.frame
        terminal = obs.info.get("remaining_s") == 0
        if type(frame) is not int or frame <= last_frame or frame > frames or frame % CADENCE:
            raise RuntimeError(f"Invalid lockstep observation frame {frame!r}")
        if terminal != (frame == frames):
            raise RuntimeError(f"Terminal clock disagrees with frame {frame}/{frames}")
        if obs.info.get("grid_frames", CADENCE) != CADENCE:
            raise RuntimeError(f"Observation cadence mismatch at frame {frame}")
        width, height = row["viewport"]
        if (obs.info.get("width"), obs.info.get("height")) != (width, height):
            raise RuntimeError(f"Observation viewport mismatch at frame {frame}")
        obs = replace(obs, info={key: value for key, value in obs.info.items()
                                if key not in {"game_id", "title", "genre"}})
        started = time.perf_counter()
        try:
            action = agent.step(obs, tools)
        except Exception:
            row["agent_errors"] += 1
            raise
        row["step_ms"].append((time.perf_counter() - started) * 1000)
        try:
            valid = isinstance(action, Action) and validate(action.tool, action.params, width, height) == action.params
        except (TypeError, ValueError):
            valid = False
        if not valid:
            row["agent_errors"] += 1
            raise RuntimeError(f"Invalid official action at frame {frame}")
        stats["binding_errors"] += int(bool((action.meta or {}).get("validated_fallback")))
        if terminal:
            break
        mount = agent._compiler.active_vlm_policy_mount(FPS)
        stats["observed_grids"] += 1
        if mount is not None and mount.observed.frame == frame and mount.available and mount.executable:
            stats["covered_grids"] += 1
        game.handle_tool(action.tool, action.params)
        last_frame = frame
    game._driver.result(timeout=15)
    if game.driver_error or game._browser.episode_frame != frames:
        raise RuntimeError(f"Incomplete official driver run: {game.driver_error}")


def _runtime_telemetry(agent) -> dict:
    compiler = agent.telemetry_summary().get("compiler_stats") or {}
    orchestrator = getattr(agent, "_orchestrator", None)
    coverage = (agent.orchestrator_summary() or {}).get("policy_coverage", {})
    grants = [item for item in coverage.get("compile_grants", [])
              if item["game"] == getattr(orchestrator, "_game_generation", None)]
    return {
        "vlm_policy_v2_mounted": compiler.get("vlm_policy_v2_mounted"),
        "vlm_policy_v2_dispatched": compiler.get("vlm_policy_v2_dispatched"),
        "first_verified_control_frame": compiler.get("first_verified_control_frame"),
        "first_verified_control_emitted_frame": compiler.get("first_verified_control_emitted_frame"),
        "refresh_funnel": {
            "reserved": len(grants), "accepted": sum(row["accepted"] for row in grants),
            "started": sum(row["started"] for row in grants),
            "completed": sum(row["terminal"] == "completed" for row in grants),
            "consumed": sum(row["consumed"] for row in grants),
            "by_reason": coverage.get("exploit_refresh_by_reason", {}), "grants": grants,
        } if orchestrator is not None else None,
        "orchestrator_policy_coverage": coverage.get("effective_policy_coverage"),
        "recent_completions": compiler.get("recent_completions", []),
    }


def _evaluate_game(agent, row: dict, create_game, *, seed: int, query: str, frames: int, wild: bool,
                   read_score_metadata: bool = False) -> dict:
    from src.game_forge.lockstep_adapter import _episode_environment

    controller = getattr(agent, "_compiler", None)
    if controller is None:
        raise RuntimeError("Live evaluation requires a compiler-mode submission")
    before = controller.worker.stats()
    stats = {"binding_errors": 0, "observed_grids": 0, "covered_grids": 0}
    row.update(step_ms=[], agent_errors=0, ok=False, error=None, raw_score=None, normalized_score=None)
    try:
        with _episode_environment(seed, query), ExitStack() as stack:
            game = create_game(stack)
            stack.callback(game.stop)
            if game._browser.seed != seed:
                raise RuntimeError("Official browser did not use the paired seed")
            truth = _terminal_truth(stack, game, frames, wild=wild, read_score_metadata=read_score_metadata)
            _drive(agent, game, frames, row, stats)
        if not controller.worker.drain(timeout=120):
            raise TimeoutError("Episode compiler work did not drain")
        row["ok"] = True
    except Exception as exc:
        if row["agent_errors"]:
            # Unified evaluation owns the fatal fault gate and retains the worker identity.
            raise
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row

    after = controller.worker.stats()
    row.update(_runtime_telemetry(agent), binding_errors=stats["binding_errors"],
               generation_attempts=after["started"] - before["started"],
               generation_errors=after["errors"] - before["errors"],
               effective_policy_coverage=(stats["covered_grids"] / stats["observed_grids"]
                                          if stats["observed_grids"] else None))
    row["valid_dsl_latencies_ms"] = [event["total_ms"] for event in row["recent_completions"]
                                       if event["schema_valid"] and event["status"] == "ready"
                                       and event["total_ms"] is not None]
    if wild:
        from src.game_forge.wild_js13k_runner import _read_bench_truth

        try:
            score = _read_bench_truth(SimpleNamespace(bench_truth=lambda: truth or None)) or {}
            row.update(raw_score=score.get("best_score"), normalized_score=score.get("normalized_score"),
                       score_reference=score.get("human_reference"))
        except ValueError as exc:
            row["score_error"] = str(exc)
    else:
        from gga.scoring import floor_of, normalize

        scoring = row["scoring"]
        raw = truth.get("best_score")
        if (type(raw) in (int, float) and math.isfinite(raw) and truth.get("viewport") == row["viewport"]
                and truth.get("canvas_wh") == row["viewport"]):
            row.update(raw_score=raw, normalized_score=normalize(
                raw, float(scoring["reference"]), scoring["direction"], floor_of(scoring),
            ))
    return row


def _play_live(agent, wild_root: str, wild_registry: str | None, seed: int, frames: int) -> dict:
    from gga.lockstep import CADENCE as official_cadence, FPS as official_fps
    from gga.protocol import API_VERSION

    if (API_VERSION, official_cadence, official_fps) != ("1.3", CADENCE, FPS):
        raise RuntimeError("Live A/B needs GGA API 1.3 at 20 FPS with 4-frame grids")
    _import_forge_harness()
    from src.game_forge.lockstep_adapter import (
        EpisodeResult, ForgeCase, _configure_game, load_forge_catalog, resolve_case_viewport,
    )
    from src.game_forge.wild_js13k_runner import _official_game, discover_games

    wild = discover_games(wild_root, wild_registry)
    forge = load_forge_catalog("blindspot")
    if len(wild) != COUNTS["wild"] or len(forge) * 2 != COUNTS["forge"]:
        raise ValueError(f"Expected 14 wild games and 10 Forge blindspot games, got {len(wild)} and {len(forge)}")
    results = {"wild": [], "forge": []}
    for game in wild:
        row = {"game_id": game.game_id, "run_id": "standard", "seed": seed, "viewport": list(game.viewport),
               "archetype": game.family, "episode_frames": frames, "source_sha256": _hash(game.entry.read_bytes())}
        results["wild"].append(_evaluate_game(
            agent, row, lambda stack: _official_game(stack, game, frames), seed=seed,
            query=urlencode({"seed": seed}), frames=frames, wild=True,
        ))
    for game_id, spec in sorted(forge.items()):
        for mutate in (False, True):
            query = urlencode({"seed": seed, **({"mutate": 1} if mutate else {})})
            case = ForgeCase(game_id, mutate=mutate, seed=seed, episode_frames=frames, mode="compiler", holdout="blindspot")
            viewport = resolve_case_viewport(spec, mutate, None, holdout=case.holdout)
            episode = EpisodeResult(game_id, mutate, seed, case.mode, viewport, frames, query, dict(spec["scoring"]))
            row = {"game_id": game_id, "run_id": "mutate" if mutate else "standard", "seed": seed,
                   "mutate": mutate, "viewport": viewport, "archetype": spec["genre"],
                   "scoring": episode.scoring, "episode_frames": frames,
                   "source_sha256": _hash((ROOT / spec["entry"]).read_bytes())}
            results["forge"].append(_evaluate_game(
                agent, row, lambda stack: _configure_game(stack, case, spec, episode), seed=seed,
                query=query, frames=frames, wild=False,
            ))
    all_games_checked = all(row["ok"] for rows in results.values() for row in rows)
    if all_games_checked:
        agent._run_identity.cadence_evidence = "official_lockstep_checked"
        agent._run_identity.seed_evidence = "agent_rng_seeded; official_browser_seed_checked"
    return results


def _cpg_results(agent, corpus: str, *, synthetic: bool) -> list[dict]:
    from scripts.ggc_blackwell_bench import (
        _compile_cpg_v3_arm, _prepare_cpg_v3_sample, _read_cpg_v3_corpus,
    )
    from src.game_compiler.cpg_v3_prompt import cpg_v3_few_shot_examples

    _, samples = _read_cpg_v3_corpus(Path(corpus))
    if len(samples) != COUNTS["cpg_v3"]:
        raise ValueError("Expected all 24 Task E raw/SoM pairs")
    with ThreadPoolExecutor(max_workers=min(4, len(samples))) as pool:
        prepared = list(pool.map(_prepare_cpg_v3_sample, samples))

    if synthetic:
        # The offline response uses only prompt mark IDs and valid fixture DSL.
        policy = json.loads(cpg_v3_few_shot_examples()[0].output_text)["policy"]

        def generate(messages, image):
            marks = json.loads(messages[-1]["content"][-1]["text"])["marks"]
            return json.dumps({"policy": policy, "roles": dict.fromkeys(marks, "neutral")})
    else:
        from scripts.run_blackwell_challenger_matrix import _generate

        backend = agent._compiler.worker._backend
        if getattr(backend, "route_config_sha", None) != agent._run_identity.route_config_sha:
            raise RuntimeError("Task E must use the same frozen backend as gameplay")

        def generate(messages, image):
            telemetry, error, raw = _generate(backend, messages, [image])
            return raw, None, telemetry.get("visual_tokens"), error

    rows = []
    for index, (sample, _, images, marks) in enumerate(prepared):
        order = ("plain", "som") if index % 2 == 0 else ("som", "plain")
        pair = {arm: _compile_cpg_v3_arm(sample, images[arm], marks, arm, generate) for arm in order}
        truth = sample["truth_roles"]
        for record in pair.values():
            expected = record["parsed_roles"] if record["generation_error"] is None else {}
            illegal = (record["illegal_bindings"] or record["dropped_mark_ids"] or record["dropped_illegal_roles"]
                       or any(error.startswith(("unknown_mark_id:", "unexpected_top_keys:", "invalid_role:"))
                              for error in record["raw_errors"]))
            record.update(raw_score=sum(expected.get(mark) == role for mark, role in truth.items()),
                          binding_error=bool(illegal), hazards=sum(role == "hazard" for role in truth.values()),
                          hazard_misses=sum(role == "hazard" and expected.get(mark) != role
                                            for mark, role in truth.items()))
        som = pair["som"]
        rows.append({"sample_id": sample["sample_id"], "run_id": sample["sample_id"],
                     "family": sample["family_id"], "archetype": sample["archetype"],
                     "raw_score": som["raw_score"], "normalized_score": som["raw_score"] / len(truth),
                     "p95_ms": max(record["compile_ms"] for record in pair.values()),
                     "valid_dsl_latency_ms": som["compile_ms"] if som["post_repair_valid"]
                     and som["generation_error"] is None else None, "ok": True, "agent_errors": 0,
                     "generation_attempts": len(pair),
                     "generation_errors": sum(record["generation_error"] is not None for record in pair.values()),
                     "binding_errors": sum(record["binding_error"] for record in pair.values()), "pair": pair})
    return rows


def evaluate_worker(agent, *, corpus: str, synthetic: bool, wild_root: str | None,
                    wild_registry: str | None, frames: int, run_context: dict) -> dict:
    """Called inside the isolated ZIP process by unified_eval_entrypoint."""
    seed = run_context["seed"]
    gameplay = (_play_fixtures(agent, seed) if synthetic else
                _play_live(agent, wild_root, wild_registry, seed, frames))
    return {**gameplay, "cpg_v3": _cpg_results(agent, corpus, synthetic=synthetic)}


def _route_inputs(path: Path) -> tuple[dict, dict, dict]:
    from src.game_compiler.vllm_backend import BackendRouteSpec

    doc = json.loads(path.read_text(encoding="utf-8"))
    spec = BackendRouteSpec.from_environment({"GGC_BACKEND_ROUTE_SPEC": json.dumps(doc.get("backend_route_spec", doc))})
    unit = doc.get("comparison_unit", spec.to_dict()["engine_metadata"])
    provenance = {name: doc.get("provenance", {}).get(name) or os.environ.get(f"GGC_{name.upper()}")
                  for name in PROVENANCE}
    if "revision" not in unit and provenance["model_revision"]:
        unit = {**unit, "revision": provenance["model_revision"]}
    env = {**spec.submission_environment(), "GGC_VLM_MODEL": spec.model,
           "GGC_VLM_POLICY_V2": str(int(spec.policy_v2)), "GGC_VLM_SUBPROCESS": "0"}
    return env, unit, {**provenance, "route_config_sha": spec.sha256}


def _fixture_inputs(arm: str) -> tuple[dict, dict, dict]:
    env = {"CHIMERA_MODE": "synthetic"}
    provenance = {name: _hash(f"fixture:{name}".encode()) for name in PROVENANCE}
    unit = {"model_id": "fixture", "revision": provenance["model_revision"], "processor": "fixture",
            "quantization": "none", "engine_version": "fixture", "kv_dtype": "none",
            "draft_model": "none", "io_profile": "fixture"}
    return env, unit, {**provenance, "route_config_sha": _hash(f"fixture:{arm}".encode())}


def _suite_report(suite: str, rows: list[dict], identity: dict, unit: dict, resources: dict,
                  wall: float | None, gameplay_times: list[float]) -> dict:
    from src.game_compiler.promotion_gate import nearest_rank

    evidence = {key: identity.get(key) for key in RUN_FIELDS}
    for row in rows:
        row.update(evidence)
        if "p95_ms" not in row:
            row["p95_ms"] = nearest_rank(row.get("step_ms", []), .95)
        for key in ("vlm_policy_v2_mounted", "vlm_policy_v2_dispatched", "first_verified_control_frame",
                    "first_verified_control_emitted_frame", "refresh_funnel", "effective_policy_coverage"):
            row.setdefault(key, None)
        row.setdefault("pair_id", f"{row.get('game_id', suite)}/{row['run_id']}")
        row.setdefault("worker_pid", identity.get("worker_pid"))

    attempts = sum(row.get("generation_attempts", 0) for row in rows)
    failures = sum(row.get("generation_errors", 0) for row in rows)
    binding_errors = sum(row.get("binding_errors", 0) for row in rows)
    # Gameplay checks emitted official actions and compiler failures. Task E
    # checks mark bindings and generation across both visual presentations.
    bindings = attempts if suite == "cpg_v3" else len(gameplay_times)
    som = [row["pair"]["som"] for row in rows if "pair" in row]
    hazards = sum(row["hazards"] for row in som)
    if suite != "cpg_v3":
        # Gameplay includes the action-policy feature configuration in its I/O identity.
        io_profile = unit.get("io_profile") or {key: unit[key] for key in ("input_config", "output_config") if key in unit}
        if io_profile:
            flags = {key: identity.get("flags", {}).get(key) for key in FLAGS}
            unit = {**unit, "io_profile": {"backend": io_profile, "agent_flags": flags}}
    return {"suite": suite, "runs": rows, "run_identity": identity, "worker_pid": identity.get("worker_pid"),
            "comparison_unit": unit, "wall_clock_s": wall, "p0_max_ms": max(gameplay_times, default=None),
            "p0_p95_ms": nearest_rank(gameplay_times, .95), **resources,
            "generation_error_rate": failures / attempts if attempts else None,
            "illegal_binding_rate": binding_errors / bindings if bindings else None,
            "fatal_runtime_errors": sum(not row["ok"] for row in rows) if rows else None,
            "hazard_miss_rate": sum(row["hazard_misses"] for row in som) / hazards if hazards else None,
            "recent_completions": [event for row in rows for event in row.get("recent_completions", [])]}


def _promotion(suite: str, baseline: dict, candidate: dict) -> dict:
    from src.game_compiler.promotion_gate import KEEP_BASELINE, decide

    missing = []
    filtered = []
    for label, arm in zip(ARMS, (baseline, candidate), strict=True):
        rows = [row for row in arm["runs"] if row["normalized_score"] is not None]
        if len(rows) != COUNTS[suite]:
            missing.append(f"{label}.normalized_score ({len(rows)}/{COUNTS[suite]})")
        filtered.append({**arm, "runs": rows})
    has_runtime_failure = any(arm.get("fatal_runtime_errors") for arm in filtered)
    if not all(arm["runs"] for arm in filtered):
        if has_runtime_failure:
            return {"suite": suite, "verdict": "REJECT", "missing_evidence": missing,
                    "pairing": {"complete": False, "paired_runs": 0}, "gate_verdict": None}
        return {"suite": suite, "verdict": INCONCLUSIVE, "missing_evidence": missing,
                "pairing": {"complete": False, "paired_runs": 0}, "gate_verdict": None}

    verdict = decide(*filtered, suite=suite)
    gate = verdict["verdict"]
    paired_conditions = {row["pair_id"]: row for row in filtered[0]["runs"]}
    for row in filtered[1]["runs"]:
        left = paired_conditions.get(row["pair_id"])
        if left is not None and any(left.get(field) != row.get(field)
                                    for field in ("source_sha256", "score_reference", "scoring")):
            missing.append(f"matched score/source evidence for {row['pair_id']}")
    hard_errors = any(arm.get(metric) and arm[metric] > 0 for arm in filtered
                      for metric in ("generation_error_rate", "illegal_binding_rate"))
    failed_absolute = any(report["failed"] for report in verdict["absolute_resources"].values())
    if has_runtime_failure or hard_errors or failed_absolute:
        result = "REJECT"
    elif missing or not verdict["pairing"]["complete"] or gate == INCONCLUSIVE:
        result = INCONCLUSIVE
    elif gate == KEEP_BASELINE:
        regressions = {"noninferiority_failed", "archetype_regression", "hard_gate_hazard_miss_regression"}
        result = "REJECT" if regressions.intersection(verdict["blocked_by"]) else "HOLD"
    else:
        result = gate
    return {**verdict, "verdict": result, "gate_verdict": gate,
            "missing_evidence": verdict["missing_evidence"] + missing}


def _run_arm(args, arm: str, bundle: Path, route: Path | None, corpus: Path, timeout: float) -> dict:
    from scripts.unified_eval_entrypoint import EvalRunSpec, run_bundle_evaluation

    env, unit, provenance = _route_inputs(route) if route is not None else _fixture_inputs(arm)
    env.update(_flags(arm))
    resources = nullcontext({"peak_vram_gib": 0.0})
    if args.live:
        from scripts.run_blackwell_challenger_matrix import _sample_resources

        resources = _sample_resources()
    with resources as peak:
        evaluation = run_bundle_evaluation(EvalRunSpec(
            bundle, evaluator=f"{Path(__file__).resolve()}:evaluate_worker", env_overrides=env,
            provenance=provenance, seed=args.seed, cadence=CADENCE, timeout_s=timeout,
            evaluator_kwargs={"corpus": str(corpus), "synthetic": not args.live,
                              "wild_root": str(args.wild_root.resolve()) if args.wild_root else None,
                              "wild_registry": str(args.wild_registry.resolve()) if args.wild_registry else None,
                              "frames": args.episode_frames},
        ))
    identity = evaluation.identity.to_dict()
    if identity["route_config_sha"] != provenance["route_config_sha"]:
        raise RuntimeError("Worker's observed route hash disagrees with the selected route")
    if any(identity["flags"].get(name) != value for name, value in _flags(arm).items()):
        raise RuntimeError("Worker did not receive the arm's feature flags")
    resources = {"peak_vram_gib": peak["peak_vram_gib"], "peak_host_ram_gib": peak.get("host_ram_peak_gib")}
    p0 = {suite: [ms for row in evaluation.results[suite] for ms in row["step_ms"]] for suite in ("wild", "forge")}
    p0["cpg_v3"] = p0["wild"] + p0["forge"]
    return {suite: _suite_report(suite, evaluation.results[suite], identity, unit, resources,
                                 evaluation.evaluation_wall_s, p0[suite])
            for suite in COUNTS}


def _consensus(suites: dict) -> str:
    verdicts = {suite["promotion"]["verdict"] for suite in suites.values()}
    if "REJECT" in verdicts:
        return "REJECT"
    if INCONCLUSIVE in verdicts:
        return INCONCLUSIVE
    if verdicts in ({"PROMOTE_SCORE"}, {"PROMOTE_EFFICIENCY"}):
        return verdicts.pop()
    return "HOLD"


def _run(args, scratch: Path) -> dict:
    from scripts.audit_corpus_shortcuts import audit_corpus
    from scripts.build_antishortcut_cpg_eval import build_corpus, validate_corpus
    from scripts.unified_eval_entrypoint import _git_commit

    deadline = time.monotonic() + args.timeout_s
    manifest = {"schema_version": 1, "mode": "live" if args.live else "synthetic", "harness_commit": _git_commit(),
                "seed": args.seed, "cadence": CADENCE, "episode_frames": args.episode_frames,
                "expected_pairs": COUNTS, "corpus": None, "suites": {}, "errors": {}}
    corpus = build_corpus(scratch / "task_e", seed=args.corpus_seed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        audit = pool.submit(audit_corpus, Path(corpus["manifest"]))
        validation = pool.submit(validate_corpus, scratch / "task_e")
        corpus["audit"] = audit.result()
        corpus["validation_errors"] = validation.result()
    # Temporary corpus paths are local working files and are removed on exit.
    manifest["corpus"] = {key: value for key, value in corpus.items() if key not in {"archive", "manifest"}}
    manifest["corpus"]["audit"].pop("corpus", None)
    if corpus["validation_errors"] or not corpus["audit"]["shortcut_resistant"] or corpus["samples"] != COUNTS["cpg_v3"]:
        manifest["errors"]["corpus"] = "Task E validation or shortcut audit failed"
        return {**manifest, "verdict": INCONCLUSIVE}
    if args.live:
        import torch
        from scripts.ggc_blackwell_bench import require_blackwell

        manifest["hardware"] = require_blackwell(torch)
        bundles = (args.baseline_bundle, args.candidate_bundle or args.baseline_bundle)
        routes = (args.baseline_route, args.candidate_route or args.baseline_route)
    else:
        bundle = scratch / "synthetic.zip"
        _fixture_bundle(bundle)
        bundles, routes = (bundle, bundle), (None, None)

    def run(arm, bundle, route):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("A/B suite reached its wall-clock limit")
        return _run_arm(args, arm, bundle, route, Path(corpus["archive"]), remaining)

    inputs = dict(zip(ARMS, zip(bundles, routes, strict=True), strict=True))
    reports = {}
    with (nullcontext() if args.live else ThreadPoolExecutor(max_workers=2)) as pool:
        jobs = {arm: pool.submit(run, arm, *inputs[arm]) for arm in ARMS} if pool is not None else {}
        for arm in ARMS:
            try:
                reports[arm] = jobs[arm].result() if pool is not None else run(arm, *inputs[arm])
            except (RuntimeError, ValueError, OSError, TimeoutError, subprocess.SubprocessError) as exc:
                manifest["errors"][arm] = f"{type(exc).__name__}: {exc}"

    for suite in COUNTS:
        arms = {arm: reports[arm][suite] for arm in reports}
        promotion = (_promotion(suite, arms["baseline"], arms["candidate"]) if len(arms) == len(ARMS) else
                     {"suite": suite, "verdict": INCONCLUSIVE, "missing_evidence": [arm for arm in ARMS if arm not in arms],
                      "pairing": {"complete": False, "paired_runs": 0}, "gate_verdict": None})
        manifest["suites"][suite] = {**arms, "promotion": promotion}
    manifest["verdict"] = _consensus(manifest["suites"])
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run-synthetic", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--wild-root", type=Path)
    parser.add_argument("--wild-registry", type=Path)
    parser.add_argument("--baseline-bundle", type=Path)
    parser.add_argument("--candidate-bundle", type=Path)
    parser.add_argument("--baseline-route", type=Path)
    parser.add_argument("--candidate-route", type=Path)
    parser.add_argument("--episode-frames", type=int, default=FPS * 600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--corpus-seed", type=int, default=15)
    parser.add_argument("--timeout-s", type=float, default=32400)
    parser.add_argument("--output", "--json-out", type=Path)
    args = parser.parse_args(argv)
    if args.live and not all((args.wild_root, args.baseline_bundle, args.baseline_route)):
        parser.error("--live requires --wild-root, --baseline-bundle and --baseline-route")
    if not (0 <= args.seed < 2**32 and CADENCE < args.episode_frames <= FPS * 600
            and args.episode_frames % CADENCE == 0 and 0 < args.timeout_s <= 32400):
        parser.error("Expected an unsigned seed, 8–12000 grid-aligned frames and timeout in (0, 32400]")
    from scripts.unified_eval_entrypoint import _staging_root

    try:
        with tempfile.TemporaryDirectory(prefix="wave18-ab-", dir=_staging_root()) as scratch:
            report = _run(args, Path(scratch))
    except (ImportError, RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        report = {"schema_version": 1, "mode": "live" if args.live else "synthetic",
                  "verdict": INCONCLUSIVE, "errors": {"setup": f"{type(exc).__name__}: {exc}"}}
    if args.output is None:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return int(bool(report["errors"]) or report["verdict"] in {"REJECT", INCONCLUSIVE})


if __name__ == "__main__":
    raise SystemExit(main())
