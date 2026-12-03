"""Staged R19 evidence experiments using the existing official C0/Wave16 driver.

Plan mode is CPU-only and produces no scores. Screening is diagnostic; only
predeclared full 600-second tasks can enter confirmation or budget comparisons.
No GPU launch, package install, cloud mutation, or Kaggle submission is provided.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, median
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from scripts import run_r16_c0_paired as c0
from scripts import run_r18_control_ablation as r18

BASE_COMMIT = "5afb5bcc7d40df1faaf3c35ca4262f3465ea93b9"
NEW_FLAGS = {
    "consult_effect_audit": "GGC_CONSULT_EFFECT_AUDIT", "queue_context": "GGC_QUEUE_CONTEXT",
    "temporal_motion": "GGC_TEMPORAL_MOTION", "typed_fact_memory": "GGC_TYPED_FACT_MEMORY",
    "causal_tracking": "GGC_CAUSAL_TRACKING",
}
BASE_FLAGS = {"GGC_HERO_FINE_GRID": "0", **dict.fromkeys(r18.FEATURE_ENV.values(), "0"),
              **dict.fromkeys(NEW_FLAGS.values(), "0"), "GGC_CONSULT_EFFECT_AUDIT": "1"}
FACTORS = {
    "hero_only": {"GGC_HERO_FINE_GRID": "1"},
    "temporal_only": {"GGC_TEMPORAL_EVIDENCE": "1", "GGC_TEMPORAL_MOTION": "1"},
    "queue_only": {"GGC_QUEUE_CONTEXT": "1"},
    "recovery_only": {"GGC_CONTROL_RECOVERY": "1"},
    "memory_only": {"GGC_EPISODE_MEMORY": "1"},
    "typed_memory_only": {"GGC_EPISODE_MEMORY": "1", "GGC_TYPED_FACT_MEMORY": "1"},
    "program_only": {"GGC_PROGRAM_RUNTIME": "1"},
    "tracking_only": {"GGC_CAUSAL_TRACKING": "1"},
}
STAGES = ("screen", "confirm", "budget")
EFFECT_COUNTS = ("accepted_non_skip_count", "effect_eligible_accepted_count",
                 "verified_effect_count", "accepted_no_effect_count")
TAIL_FIELDS = ("idle_observed_frames", "idle_eligible_frames", "observed_death_count",
               "death_observed_frames", "stuck_observed_frames", "stuck_eligible_frames")
EXPANDED_BUDGET = {**r18.PRODUCTION_BUDGET, "max_consults": 32, "max_inference_s": 180.}


def default_config() -> dict:
    return {
        "schema": "r19_evidence_config_v1", "fps": 20, "cadence": 4, "seeds": [0, 1],
        "screen": {"seconds": 120, "games": 8, "factors": ["hero_only", "temporal_only"],
                   "effective_action_relative_gain": .10, "idle_relative_reduction": .20},
        "confirm": {"seconds": 600, "games": 8, "max_arms": 4, "design": "factorial"},
        "budget": {"seconds": 600, "games": 10},
        "base_flags": copy.deepcopy(BASE_FLAGS), "original_budget": copy.deepcopy(r18.PRODUCTION_BUDGET),
        "expanded_budget": copy.deepcopy(EXPANDED_BUDGET),
        "bootstrap_unit": "game", "bootstrap_draws": 4000, "bootstrap_seed": 1901,
        "tie_tolerance": 1e-12, "fault_delays_s": [.5, 1.5, 3., 6.],
        "fault_scenarios": ["scene_switch", "receipt_loss", "camera_only", "held_input"],
        "training": "DISABLED_PILOT_CONTRACT_ONLY", "official_target": .400,
    }


def validate_config(config: dict) -> dict:
    expected = default_config()
    c0._require(set(config) == set(expected), "Unknown/missing R19 configuration fields")
    for field in expected:
        if field not in {"screen", "confirm", "seeds", "bootstrap_draws", "bootstrap_seed"}:
            c0._require(config[field] == expected[field], f"Frozen R19 {field} changed")
    screen, confirm = config["screen"], config["confirm"]
    c0._require(set(screen) == set(expected["screen"]) and screen["seconds"] == 120
                and type(screen["games"]) is int and 6 <= screen["games"] <= 8
                and screen["effective_action_relative_gain"] == .10 and screen["idle_relative_reduction"] == .20,
                "Screening must retain the diagnostic horizon, game count, and declared thresholds")
    c0._require(isinstance(screen["factors"], list) and 1 <= len(screen["factors"]) <= 3
                and all(type(name) is str and name in FACTORS for name in screen["factors"])
                and len(set(screen["factors"])) == len(screen["factors"]),
                "Screen baseline and single factors only; at most four arms")
    c0._require(confirm == {"seconds": 600, "games": confirm.get("games"), "max_arms": 4,
                            "design": confirm.get("design")}
                and confirm["design"] in {"factorial", "nested"}
                and type(confirm["games"]) is int and confirm["games"] in (8, 12),
                "Confirmation requires 8 or 12 sealed games and at most four arms")
    seeds = config["seeds"]
    c0._require(isinstance(seeds, list) and len(seeds) == 2 and len(set(seeds)) == 2
                and all(type(seed) is int and 0 <= seed < 2**32 for seed in seeds), "Freeze two paired seeds")
    c0._require(type(config["bootstrap_draws"]) is int and config["bootstrap_draws"] >= 1000
                and type(config["bootstrap_seed"]) is int, "Freeze reproducible game-cluster bootstrap settings")
    return config


def _seal(document: dict, field: str) -> dict:
    document[field] = c0._sha(c0._canonical({key: value for key, value in document.items() if key != field}))
    return document


def _verify_seal(document: dict, field: str) -> None:
    c0._require(document.get(field) == c0._sha(c0._canonical({key: value for key, value in document.items() if key != field})),
                f"Changed or missing {field}")


def load_bindings(path: str | Path, config: dict) -> dict:
    """CPU preparation only. Bind all stages' game choices before screening."""
    path = Path(path).resolve()
    document = c0._read(path)
    c0._require(document.get("schema") == "r19_bindings_v1", "Unknown bindings schema")
    resolve = lambda field: c0._resolve(path.parent, document.get(field), field)
    source_path = resolve("sources")
    sources = c0.load_sources(source_path, "val_unseen_family")
    selections = document.get("game_selections")
    c0._require(isinstance(selections, dict) and set(selections) == set(STAGES), "Predeclare every stage's games")
    provenance = {row["entry_id"]: row for row in sources["provenance"]}
    selected = {}
    for stage, ids in selections.items():
        c0._require(isinstance(ids, list) and len(ids) == config[stage]["games"]
                    and all(isinstance(key, str) and key in provenance for key in ids)
                    and len(set(ids)) == len(ids), f"Wrong {stage} game count or duplicate/unbound source")
        wanted_split = "val_unseen_family" if stage == "screen" else "wild_holdout"
        c0._require(all(provenance[key]["split"] == wanted_split for key in ids), f"Wrong sealed split for {stage}")
        selected[stage] = [provenance[key] for key in ids]
    # The existing source graph verifies family leakage across these splits.
    normal_ids = sorted(set(selections["confirm"]) | set(selections["budget"]))
    normalization = r18.load_normalization(resolve("normalization"), {
        **sources, "selected": [provenance[key] for key in normal_ids],
    })
    arm = c0.load_arm(resolve("qwen_arm"), "qwen")
    c0._require(arm["route"].get("readonly_snapshot") and arm["route"].get("readonly_snapshot_sha256"),
                "R19 must freeze the real readonly Qwen snapshot before live tasks")
    gemma_config = ROOT / "configs/r16_c0.json"
    return _seal({"schema": "r19_bound_inputs_v1", "path": str(path),
                  "sources_path": str(source_path), "sources_sha256": sources["sources_sha256"],
                  "source_manifest_sha256": sources["source_manifest_sha256"], "selected": selected,
                  "bundle": c0._bundle(resolve("bundle")), "model_arm": arm,
                  "warmup": c0.load_warmup(resolve("warmup"), sources), "normalization": normalization,
                  "gemma_c0_anchor": {"protocol": "configs/r16_c0.json", "sha256": c0._sha(gemma_config.read_bytes()),
                                      "r18_variant": copy.deepcopy(r18.VARIANTS["GEMMA_C0"]),
                                      "status": "SEPARATE_FROZEN_C0_VALIDATION_REQUIRED"}}, "bindings_sha256")


def _architecture(name: str, *, factors: tuple[str, ...] = ()) -> dict:
    flags = copy.deepcopy(BASE_FLAGS)
    for factor in factors:
        flags.update(FACTORS[factor])
    return {"name": name, "factors": list(factors), "flags": flags,
            "budget": copy.deepcopy(r18.PRODUCTION_BUDGET),
            "attribution": "baseline" if not factors else "single_factor" if len(factors) == 1 else "factor_interaction"}


def _validate_bindings(bindings: dict, config: dict) -> None:
    _verify_seal(bindings, "bindings_sha256")
    c0._require(bindings.get("schema") == "r19_bound_inputs_v1", "Unknown frozen input schema")
    for key in ("sources_sha256", "source_manifest_sha256"):
        c0._digest(bindings.get(key), key)
    selections = bindings.get("selected", {})
    c0._require(set(selections) == set(STAGES), "All later game choices must be sealed before screening")
    for stage, rows in selections.items():
        c0._require(isinstance(rows, list) and len(rows) == config[stage]["games"]
                    and len({row["entry_id"] for row in rows}) == len(rows)
                    and all(row.get("split") == ("val_unseen_family" if stage == "screen" else "wild_holdout") for row in rows),
                    "Frozen game count/split changed")
    arm = bindings.get("model_arm", {})
    c0._require(arm.get("arm") == "qwen" and arm.get("route", {}).get("readonly_snapshot")
                and arm["route"].get("readonly_snapshot_sha256"), "Bound R19 arm must use the readonly Qwen profile")
    c0._digest(arm["route"]["readonly_snapshot_sha256"], "readonly snapshot identity")
    expected_normal = {row["entry_id"] for stage in ("confirm", "budget") for row in selections[stage]}
    c0._require(set(bindings.get("normalization", {}).get("entries", {})) == expected_normal,
                "Frozen 600-second references do not cover exactly the predeclared confirmation/budget games")
    anchor = bindings.get("gemma_c0_anchor", {})
    c0._require(anchor.get("protocol") == "configs/r16_c0.json"
                and anchor.get("sha256") == c0._sha((ROOT / "configs/r16_c0.json").read_bytes())
                and anchor.get("r18_variant") == r18.VARIANTS["GEMMA_C0"], "Frozen Gemma C0 anchor changed")


def build_plan(config: dict, *, stage: str = "screen", bindings: dict | None = None,
               prior: dict | None = None, selected_factors: list[str] | None = None) -> dict:
    validate_config(config)
    c0._require(stage in STAGES, "Unknown experiment stage")
    if bindings is not None:
        _validate_bindings(bindings, config)
    if stage == "screen":
        c0._require(prior is None and not selected_factors, "Screening cannot use a later outcome")
        variants = {"baseline": _architecture("baseline"), **{
            name: _architecture(name, factors=(name,)) for name in config["screen"]["factors"]}}
    elif stage == "confirm":
        c0._require(prior is not None and bindings is not None, "Confirmation requires audited screening and frozen inputs")
        _verify_seal(prior, "report_sha256")
        c0._require(prior.get("schema") == "r19_stage_report_v1" and prior.get("stage") == "screen"
                    and prior.get("status") == "DIAGNOSTIC_COMPLETE"
                    and prior.get("live_executed") is True
                    and prior.get("bindings_sha256") == bindings["bindings_sha256"]
                    and prior.get("config_sha256") == c0._sha(c0._canonical(config))
                    and prior.get("plan_sha256") == build_plan(config, stage="screen", bindings=bindings)["plan_sha256"],
                    "Screening provenance mismatch")
        choices = selected_factors or []
        maximum = 3 if config["confirm"]["design"] == "nested" else 2
        c0._require(1 <= len(choices) <= maximum and len(set(choices)) == len(choices)
                    and all(name in FACTORS and name in config["screen"]["factors"]
                            and name in prior.get("screen_eligible_factors", [])
                            and prior.get("screen_gates", {}).get(name, {}).get("status") == "OBSERVED_PASS"
                            and prior["screen_gates"][name].get("eligible_for_confirmation") is True for name in choices),
                    "Select only screened factors within the predeclared confirmation design")
        if config["confirm"]["design"] == "nested":
            variants = {"baseline": _architecture("baseline")}
            for count in range(1, len(choices) + 1):
                name = f"nested_{count}"
                variants[name] = _architecture(name, factors=tuple(choices[:count]))
        else:
            variants = {"baseline": _architecture("baseline"), **{name: _architecture(name, factors=(name,)) for name in choices}}
            if len(choices) == 2:
                variants["combined"] = _architecture("combined", factors=tuple(choices))
        c0._require(len({c0._canonical(item["flags"]) for item in variants.values()}) == len(variants),
                    "Redundant factors produce identical architectures")
    else:
        c0._require(prior is not None and bindings is not None and not selected_factors,
                    "Budget comparison follows the best confirmed architecture")
        _verify_seal(prior, "report_sha256")
        c0._require(prior.get("schema") == "r19_stage_report_v1" and prior.get("stage") == "confirm"
                    and prior.get("status") == "CONFIRMATION_COMPLETE"
                    and prior.get("live_executed") is True
                    and prior.get("bindings_sha256") == bindings["bindings_sha256"]
                    and prior.get("config_sha256") == c0._sha(c0._canonical(config)), "Confirmation provenance mismatch")
        best = prior.get("best_architecture")
        c0._require(isinstance(best, dict) and best.get("budget") == r18.PRODUCTION_BUDGET,
                    "Missing best architecture under the original budget")
        c0._require(isinstance(best.get("factors"), list)
                    and len(best["factors"]) <= (3 if config["confirm"]["design"] == "nested" else 2)
                    and all(factor in config["screen"]["factors"] for factor in best["factors"])
                    and best == _architecture(best.get("name"), factors=tuple(best["factors"]))
                    and best in prior.get("tested_architectures", {}).values(), "Budget architecture was not independently confirmed")
        variants = {"budget_original": copy.deepcopy(best), "budget_expanded": copy.deepcopy(best)}
        for name, item in variants.items():
            item["name"] = name
        variants["budget_expanded"]["budget"] = copy.deepcopy(EXPANDED_BUDGET)
    tasks = [{"task_id": f"{stage}-seed-{seed}-{name}", "arm": name, "seed": seed}
             for index, seed in enumerate(config["seeds"])
             for name in (list(variants) if index % 2 == 0 else list(variants)[::-1])]
    plan = {"schema": "r19_stage_plan_v1", "status": "FROZEN_READY_FOR_LIVE" if bindings else "PLAN_ONLY_INPUTS_UNBOUND",
            "stage": stage, "config": copy.deepcopy(config), "config_sha256": c0._sha(c0._canonical(config)),
            "bindings": bindings, "bindings_sha256": bindings["bindings_sha256"] if bindings else None,
            "sources_sha256": bindings["sources_sha256"] if bindings else None,
            "selected": bindings["selected"][stage] if bindings else None,
            "bundle": bindings["bundle"] if bindings else None, "warmup": bindings["warmup"] if bindings else None,
            "variants": variants, "arms": {name: copy.deepcopy(bindings["model_arm"]) for name in variants} if bindings else None,
            "episode_frames": config[stage]["seconds"] * 20, "tasks": tasks,
            "parent_report": prior, "selected_factors": selected_factors or [], "base_commit": BASE_COMMIT,
            "live_executed": False, "kaggle_public_score": None,
            "score_scope": "diagnostic_only_no_score_selection" if stage == "screen" else "development_only",
            "budget_treatment": "Only stage D changes call/time limits; both arms retain backend_reported accounting",
            "fault_matrix": {"delays_s": config["fault_delays_s"], "scenarios": config["fault_scenarios"],
                             "scope": "CPU fault injection; no gameplay score"},
            "pilot": {"training": "DISABLED", "status": "DATA_UNBOUND", "scope": "typed evidence/data readiness only"}}
    return _seal(plan, "plan_sha256")


def verify_plan(plan: dict) -> None:
    c0._require(plan.get("schema") == "r19_stage_plan_v1", "Unknown stage plan")
    _verify_seal(plan, "plan_sha256")
    expected = build_plan(plan["config"], stage=plan["stage"], bindings=plan["bindings"],
                          prior=plan["parent_report"], selected_factors=plan["selected_factors"])
    c0._require(plan == expected, "Stage plan differs from its frozen rules")


def environment(variant: dict, arm: dict) -> dict:
    budget = variant["budget"]
    return {**c0.arm_environment(arm), **variant["flags"],
            "GGC_MAX_CONSULTS_PER_EPISODE": str(budget["max_consults"]),
            "GGC_MAX_INFERENCE_SECONDS_PER_EPISODE": str(budget["max_inference_s"]),
            "GGC_CONSULT_EMERGENCY_RESERVE": str(budget["emergency_reserve"]),
            "GGC_INFERENCE_ACCOUNTING": budget["accounting_mode"]}


def _features(variant: dict, names: dict) -> dict:
    return {key: variant["flags"][flag] == "1" for key, flag in names.items()}


def _contract(plan: dict, name: str) -> dict:
    variant, arm = plan["variants"][name], plan["arms"][name]
    features = _features(variant, r18.FEATURE_ENV)
    return {"task_schema": "r19_task_v1", "budget": variant["budget"], "environment": environment(variant, arm),
            "require_valid_game_output": False,
            "warmup_completion": {"accounting_mode": variant["budget"]["accounting_mode"]},
            "completion": {"accounting_mode": variant["budget"]["accounting_mode"],
                           "request_kind": "coach" if features["episode_memory"] or features["program_runtime"] else "compile",
                           "temporal_images": features["temporal_evidence"], "request_features": features,
                           "causal_temporal_images": variant["flags"]["GGC_TEMPORAL_MOTION"] == "1"}}


def audit_fault_report(report: dict, config: dict) -> None:
    c0._require(report.get("schema") == "r19_cpu_fault_report_v1" and report.get("scope") == "cpu_fault_injection"
                and report.get("passed") is True and report.get("gpu_used") is False
                and report.get("offline_network_verified") is True
                and report.get("source_dirty") is False
                and report.get("source_unchanged_during_run") is True
                and report.get("unit_regressions_passed") is True,
                "Missing clean committed, passing offline CPU regression/fault-injection gate")
    required = {(delay, scenario) for delay in config["fault_delays_s"] for scenario in config["fault_scenarios"]}
    rows = report.get("cases", [])
    c0._require(isinstance(rows, list) and len(rows) == len(required)
                and {(row.get("delay_s"), row.get("scenario")) for row in rows} == required
                and all(row.get("passed") is True for row in rows), "Incomplete delay/scene/receipt/camera/held-input fault matrix")
    c0._digest(report.get("source_files_sha256"), "fault test source identity")
    c0._digest(report.get("test_log_sha256"), "fault test output identity")
    commit = report.get("code_commit")
    c0._require(isinstance(commit, str) and len(commit) == 40 and all(char in "0123456789abcdef" for char in commit),
                "CPU faults need the actual tested code commit")


def evaluate_r19_worker(agent, *, source_manifest: str, sources_sha256: str, source_manifest_sha256: str,
                        selected: list[dict], split: str, seed: int, frames: int, warmup: dict,
                        episode_budget: dict, run_context=None) -> dict:
    """Use the official Wave16 driver with the real, stage-specific horizon.

    This only wraps the already-audited driver with provenance and counter
    snapshots. No source identity, labels, scores, or references enter policy.
    """
    from scripts.run_wave16_g4_ab_suite import _evaluate_game, _import_forge_harness
    from gga.lockstep import CADENCE as official_cadence, FPS as official_fps
    from gga.protocol import API_VERSION

    c0._require((API_VERSION, official_cadence, official_fps) == ("1.3", 4, 20), "Official GGA protocol mismatch")
    c0._require(frames in (2400, 12000), "Unregistered R19 horizon")
    _import_forge_harness()
    from src.game_forge.wild_js13k_runner import WildGame, _official_game
    from scripts.ggc_blackwell_bench import request_from_row
    from src.game_compiler.compiler import _Work

    sources = c0.load_sources(source_manifest, split)
    c0._require(sources["sources_sha256"] == sources_sha256
                and sources["source_manifest_sha256"] == source_manifest_sha256, "Frozen source catalog changed")
    available = {row["entry_id"]: row for row in sources["selected"]}
    c0._require(bool(selected) and all(available.get(row["entry_id"]) == row for row in selected),
                "Selected games differ from the sealed source graph")
    c0._require(c0.load_warmup(warmup["path"], sources) == warmup, "Frozen common warmup changed")
    request = replace(request_from_row(warmup["request"]), image_path=warmup["image_path"],
                      crop_boxes=tuple(tuple(box) for box in warmup["request"]["crop_boxes"]))
    completed = agent._compiler.worker._compile(_Work(request, 0, 0, time.perf_counter()))
    warmup_output = {"status": completed.status, "schema_valid": completed.schema_valid,
                     "output_tokens": completed.output_tokens, "output_schema": completed.output_schema,
                     "total_ms": completed.total_ms, "error": completed.error,
                     "error_code": completed.error_code, "telemetry": completed.telemetry}
    if completed.status != "ready" or not completed.schema_valid or completed.error_code:
        return {"rows": [], "sources_sha256": sources_sha256, "warmup_output": warmup_output}
    rows = []
    for source in selected:
        entry = sources["resolved"][source["entry_id"]]
        root = Path(entry["asset_root"])
        game = WildGame(source["entry_id"], root / entry["entry_path"], root, "",
                        entry.get("description", ""), entry.get("controls", ""), tuple(entry["viewport"]), "")
        row = {"game_id": source["entry_id"], "run_id": "standard", "seed": seed,
               "viewport": entry["viewport"], "episode_frames": frames, "source_provenance": source}
        stats_before = agent._compiler.worker.stats()
        created = []

        def create_game(stack):
            runtime = _official_game(stack, game, frames)
            created.append(runtime)
            return runtime

        started = time.perf_counter()
        row = _evaluate_game(agent, row, create_game, seed=seed, query=urlencode({"seed": seed}),
                             frames=frames, wild=True, read_score_metadata=True)
        row["actual_terminal_frame"] = created[0]._browser.episode_frame if created else None
        after = agent._compiler.worker.stats()
        before_fatal, after_fatal = stats_before.get("fatal_contract_errors"), after.get("fatal_contract_errors")
        row["fatal_contract_errors"] = (after_fatal - before_fatal
                                        if type(before_fatal) is int and type(after_fatal) is int else None)
        row["effective_budget"] = c0._effective_budget(agent)
        row["game_wall_s"] = time.perf_counter() - started
        row["compiler_diagnostics"] = agent._compiler.stats()
        row["worker_episode_delta"] = {}
        for key in c0.WORKER_COUNTERS:
            before, value = stats_before.get(key), after.get(key)
            c0._require(c0._number(before) and c0._number(value) and value >= before,
                        f"Missing or decreasing worker counter: {key}")
            row["worker_episode_delta"][key] = value - before
        charged = (after["gpu_s"] - stats_before["gpu_s"]
                   if c0._number(after.get("gpu_s")) and c0._number(stats_before.get("gpu_s")) else None)
        accepted = (after["accepted"] - stats_before["accepted"]
                    if type(after.get("accepted")) is int and type(stats_before.get("accepted")) is int else None)
        row["actual_budget"] = {"accepted_consults": accepted,
                                "router_consults": agent._compiler.router.consult_count,
                                "charged_inference_s": charged,
                                "overshoot_s": max(0., charged - episode_budget["max_inference_s"]) if charged is not None else None}
        row["submission_status"] = agent.telemetry_summary().get("submission", {})
        row["audit_envelope"] = {"source": "controller.control_metrics", "game_id": source["entry_id"], "seed": seed,
                                  "metrics": copy.deepcopy(row["compiler_diagnostics"].get("control_metrics"))}
        row["diagnostic_scope"] = ("actual controller snapshot after drain; explicit lifetime-counter deltas; "
                                    "missing effect/tail measurements remain null; legacy coverage is availability")
        rows.append(row)
    if all(row["ok"] for row in rows):
        agent._run_identity.cadence_evidence = "official_lockstep_checked"
        agent._run_identity.seed_evidence = "agent_rng_seeded; official_browser_seed_checked"
    final_sources = c0.load_sources(source_manifest, split)
    c0._require(final_sources["sources_sha256"] == sources_sha256
                and final_sources["source_manifest_sha256"] == source_manifest_sha256,
                "Source catalog changed during evaluation")
    return {"rows": rows, "sources_sha256": sources_sha256, "warmup_output": warmup_output}


def run_task(plan: dict, task_id: str, fault_report: dict, *, timeout_s: float = 32400.,
             execution_state: dict | None = None) -> dict:
    """Run only on the separately provisioned validator host; no GPU launch."""
    from scripts.verify_blackwell_preflight import run_preflight

    verify_plan(plan)
    c0._require(plan["status"] == "FROZEN_READY_FOR_LIVE", "Live tasks require every frozen input")
    task = next((item for item in plan["tasks"] if item["task_id"] == task_id), None)
    c0._require(task is not None, "Unknown task_id")
    gates = run_preflight(ROOT)
    preflight = {"passed": all(gate.passed for gate in gates),
                 "checks": [{**asdict(gate), "passed": gate.passed} for gate in gates]}
    c0._require(preflight["passed"], "Preflight blocked: " + "; ".join(
        f"{gate.name}: {', '.join(gate.issues)}" for gate in gates if not gate.passed))
    c0._require(len(gates) == 5 and {gate.name for gate in gates} == r18.PREFLIGHT_GATES,
                "Preflight blocked: missing required gates")
    audit_fault_report(fault_report, plan["config"])
    c0._require(fault_report.get("code_commit") == plan["bundle"]["source_commit"], "CPU fault tests cover a different code commit")
    variant, arm = plan["variants"][task["arm"]], plan["arms"][task["arm"]]
    # Strict fast path only: never call load_arm or its legacy full verifier at
    # live startup, and never fall back to hashing approximately 181 GB weights.
    r18.require_readonly_qwen_snapshot(arm)
    bindings = plan["bindings"]
    sources = c0.load_sources(bindings["sources_path"], "val_unseen_family")
    c0._require(sources["sources_sha256"] == bindings["sources_sha256"]
                and sources["source_manifest_sha256"] == bindings["source_manifest_sha256"], "Bound source graph changed")
    for stage in STAGES:
        actual = {row["entry_id"]: row for row in sources["provenance"]}
        c0._require(all(actual.get(row["entry_id"]) == row for row in bindings["selected"][stage]), "Predeclared games changed")
    normal_ids = {row["entry_id"] for stage in ("confirm", "budget") for row in bindings["selected"][stage]}
    normal_sources = {**sources, "selected": [row for row in sources["provenance"] if row["entry_id"] in normal_ids]}
    c0._require(r18.load_normalization(bindings["normalization"]["path"], normal_sources) == bindings["normalization"],
                "Frozen 600-second calibration evidence changed")
    c0._require(c0._bundle(plan["bundle"]["path"]) == plan["bundle"], "Frozen submission ZIP changed")
    from scripts.unified_eval_entrypoint import EvalRunSpec, run_bundle_evaluation
    from scripts.run_blackwell_challenger_matrix import _sample_resources

    with c0.clean_runtime_environment() as discarded, _sample_resources() as resources:
        if execution_state is not None:
            execution_state["live_attempted"] = True
        manifest = run_bundle_evaluation(EvalRunSpec(
            plan["bundle"]["path"], evaluator=f"{Path(__file__).resolve()}:evaluate_r19_worker",
            evaluator_kwargs={"source_manifest": bindings["sources_path"], "sources_sha256": bindings["sources_sha256"],
                              "source_manifest_sha256": bindings["source_manifest_sha256"], "selected": plan["selected"],
                              "split": "val_unseen_family" if plan["stage"] == "screen" else "wild_holdout",
                              "seed": task["seed"], "frames": plan["episode_frames"], "warmup": plan["warmup"],
                              "episode_budget": variant["budget"]},
            env_overrides={**environment(variant, arm), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            provenance=arm["provenance"], fail_fast=True, seed=task["seed"], cadence=4, timeout_s=timeout_s))
    return {"schema": "r19_task_v1", "task": task, "plan_sha256": plan["plan_sha256"],
            "config_sha256": plan["config_sha256"], "sources_sha256": plan["sources_sha256"],
            "bindings_sha256": plan["bindings_sha256"], "arm_contract_sha256": arm["arm_contract_sha256"],
            "run_identity": manifest.identity.to_dict(), "rows": manifest.results["rows"],
            "evaluation_wall_s": manifest.evaluation_wall_s,
            "warmup_sha256": plan["warmup"]["warmup_sha256"], "warmup_output": manifest.results["warmup_output"],
            "normalization_sha256": bindings["normalization"]["sha256"], "preflight": preflight, "fault_report": fault_report,
            "resources": {**resources, "scope": "whole visible device and host, sampled every 250 ms"},
            "discarded_ambient_flag_names": discarded, "live_executed": True,
            "wall_scope": "worker load + common warmup + actual episodes + teardown; external Qwen startup excluded"}


def _audit_screen_identity(artifact: dict, plan: dict, contract: dict) -> dict:
    """Audit the actual 2,400-frame diagnostic; never relabel it as 12,000."""
    task = artifact["task"]
    arm = plan["arms"][task["arm"]]
    c0._require(artifact.get("schema") == "r19_task_v1" and artifact.get("live_executed") is True,
                "Expected a real official task artifact")
    for field in ("plan_sha256", "config_sha256", "sources_sha256"):
        c0._require(artifact.get(field) == plan[field], f"Changed {field}")
    c0._require(artifact.get("arm_contract_sha256") == arm["arm_contract_sha256"]
                and artifact.get("warmup_sha256") == plan["warmup"]["warmup_sha256"], "Changed arm or common warmup")
    c0._require(c0._audit_completion(artifact.get("warmup_output", {}), arm, contract=contract["warmup_completion"]),
                "No real valid common warmup output")
    identity = artifact.get("run_identity", {})
    c0._require(identity.get("requested_mode") == identity.get("effective_mode") == "compiler"
                and identity.get("compiler_backend") == "vlm" and identity.get("fallback_reason") is None
                and identity.get("step_faults") == 0, "Compiler mode/fallback/fault mismatch")
    c0._require(identity.get("seed") == task["seed"] and identity.get("cadence") == 4
                and identity.get("cadence_evidence") == "official_lockstep_checked"
                and identity.get("seed_evidence") == "agent_rng_seeded; official_browser_seed_checked",
                "Missing official clock or paired-seed evidence")
    c0._require(identity.get("flags") == contract["environment"], "Actual feature/budget flags changed")
    c0._require(identity.get("bundle_sha256") == identity.get("zip_sha256") == plan["bundle"]["sha256"]
                and identity.get("bundle_source_commit") == plan["bundle"]["source_commit"]
                and identity.get("runtime_files_sha256") == plan["bundle"]["runtime_files_sha256"],
                "Submission ZIP/runtime/source mismatch")
    c0._require(all(identity.get(field) == arm["provenance"][field] for field in c0.PROVENANCE)
                and identity.get("route_config_sha") == arm["route_config_sha"], "Model or serving provenance mismatch")
    resources = artifact.get("resources", {})
    c0._require(all(c0._number(resources.get(key)) and resources[key] > 0 for key in ("peak_vram_gib", "host_ram_peak_gib"))
                and c0._number(artifact.get("evaluation_wall_s")) and artifact["evaluation_wall_s"] > 0,
                "Missing measured resource peaks or actual task wall time")
    sources = {row["entry_id"]: row for row in plan["selected"]}
    rows = artifact.get("rows")
    c0._require(isinstance(rows, list) and len(rows) == len(sources), "Incomplete diagnostic game list")
    indexed = {}
    for row in rows:
        key = row.get("game_id"), row.get("seed")
        c0._require(key[0] in sources and key[1] == task["seed"] and key not in indexed
                    and row.get("source_provenance") == sources[key[0]], "Unpaired diagnostic source/seed")
        c0._require(row.get("episode_frames") == row.get("actual_terminal_frame") == 2400
                    and row.get("ok") is True and row.get("agent_errors") == row.get("binding_errors") == 0,
                    "Incomplete official 120-second diagnostic or action fault")
        status = row.get("submission_status", {})
        c0._require(status.get("requested_mode") == status.get("effective_mode") == "compiler"
                    and status.get("compiler_backend") == "vlm" and status.get("fallback_reason") is None
                    and status.get("step_faults") == 0 and row.get("fatal_contract_errors") == 0,
                    "Per-game fallback or fatal serving contract fault")
        completions = row.get("recent_completions")
        c0._require(isinstance(completions, list), "Missing bounded actual completion trace")
        for event in completions:
            c0._audit_completion(event, arm, contract=contract["completion"])
        indexed[key] = row
    return indexed


def _audit_effect_envelope(row: dict, frames: int) -> dict:
    diagnostics = row["compiler_diagnostics"]
    metrics = diagnostics.get("control_metrics")
    envelope = row.get("audit_envelope")
    c0._require(isinstance(metrics, dict) and isinstance(envelope, dict)
                and envelope.get("source") == "controller.control_metrics"
                and envelope.get("game_id") == row["game_id"] and envelope.get("seed") == row["seed"]
                and envelope.get("metrics") == metrics, "Effect envelope must preserve the actual controller metrics")
    c0._require(metrics.get("effect_unit") == "decision_id"
                and all(type(metrics.get(field)) is int and metrics[field] >= 0 for field in EFFECT_COUNTS),
                "Missing measured decision-level acceptance/effect counts")
    eligible, accepted = metrics["effect_eligible_accepted_count"], metrics["accepted_non_skip_count"]
    c0._require(metrics["verified_effect_count"] + metrics["accepted_no_effect_count"] <= eligible <= accepted,
                "Effect outcomes exceed eligible accepted action decisions")
    for field in ("first_accepted_non_skip_frame", "first_verified_effect_frame"):
        value = metrics.get(field)
        c0._require(field in metrics and (value is None or type(value) is int and 0 <= value <= frames),
                    f"Missing/invalid {field}")
    c0._require((accepted == 0) == (metrics["first_accepted_non_skip_frame"] is None)
                and (metrics["verified_effect_count"] == 0) == (metrics["first_verified_effect_frame"] is None),
                "First-event timestamps disagree with observed counts")
    if metrics["verified_effect_count"]:
        c0._require(metrics["first_verified_effect_frame"] >= metrics["first_accepted_non_skip_frame"],
                    "Verified effect precedes accepted input")
    c0._require(isinstance(metrics.get("consultation_effect_trace"), list)
                and isinstance(metrics.get("effect_status_counts"), dict)
                and isinstance(metrics.get("latency_chain_ms"), list), "Missing consultation effect/latency evidence")
    trace_ids = [item.get("request_id") for item in metrics["consultation_effect_trace"]]
    c0._require(all(isinstance(key, str) and key for key in trace_ids) and len(set(trace_ids)) == len(trace_ids),
                "Invalid/duplicate request IDs in bounded consultation trace")
    for item in metrics["consultation_effect_trace"]:
        c0._require("server_admit_mono_s" in item and item["server_admit_mono_s"] is None,
                    "Client timings cannot fabricate a server-admission timestamp")
    c0._require([item.get("request_id") for item in metrics["latency_chain_ms"]] == trace_ids,
                "Latency chains do not match the bounded actual consultation trace")
    for chain in metrics["latency_chain_ms"]:
        c0._require(all(value is None or c0._number(value) and value >= 0
                        for key, value in chain.items() if key != "request_id"), "Invalid measured latency chain")
    c0._require(all(type(value) is int and value >= 0 for value in metrics["effect_status_counts"].values()),
                "Invalid effect disposition counters")
    # Null is required when the host has no measurement; never derive idle or
    # death from an absent counter and never treat input receipt as game success.
    for field in TAIL_FIELDS:
        c0._require(field in metrics and (metrics[field] is None or type(metrics[field]) is int and metrics[field] >= 0),
                    f"Missing {field}; explicitly record unknown measurements as null")
    for numerator, denominator in (("idle_observed_frames", "idle_eligible_frames"),
                                   ("stuck_observed_frames", "stuck_eligible_frames")):
        n, d = metrics[numerator], metrics[denominator]
        c0._require(n is None or d is not None and 0 <= n <= d <= frames,
                    "Invalid observed idle/stuck exposure denominator")
    death_n, death_d = metrics["observed_death_count"], metrics["death_observed_frames"]
    c0._require(death_n is None or death_d is not None and 0 < death_d <= frames,
                "Deaths lack a measured observation denominator")
    c0._require(all(type(metrics.get(key)) is int and metrics[key] >= 0 for key in
                    ("eligible_observed_frames", "idle_known_frames", "idle_unknown_frames"))
                and metrics["idle_eligible_frames"] == metrics["eligible_observed_frames"]
                and metrics["idle_known_frames"] + metrics["idle_unknown_frames"] == metrics["idle_eligible_frames"],
                "Idle exposure lacks the known/unknown frame accounting")
    expected_idle = (_ratio(metrics["idle_observed_frames"], metrics["idle_eligible_frames"])
                     if not metrics["idle_unknown_frames"] else None)
    c0._require("idle_fraction" in metrics and metrics["idle_fraction"] == expected_idle,
                "Unknown idle frames cannot become neutral inputs")
    observed = metrics.get("observed_episode_frames")
    confirmed = metrics.get("receipt_confirmed_model_frames")
    unknown = metrics.get("model_exposure_unknown_frames")
    c0._require(type(observed) is int and frames - 4 <= observed <= frames
                and type(confirmed) is int and type(unknown) is int and min(confirmed, unknown) >= 0
                and confirmed + unknown <= observed, "Missing full receipt-exposure denominator")
    c0._require(c0._number(metrics.get("receipt_confirmed_input_coverage"))
                and metrics.get("coverage_definition") == "known_model_input_frames/observed_episode_frames"
                and math.isclose(metrics["receipt_confirmed_input_coverage"], confirmed / observed, abs_tol=1e-12),
                "Receipt-confirmed coverage does not match actual input frames")
    return metrics


def audit_task(artifact: dict, plan: dict) -> dict:
    verify_plan(plan)
    c0._require(plan["status"] == "FROZEN_READY_FOR_LIVE", "No live audit of an unbound plan")
    task = artifact.get("task")
    c0._require(task in plan["tasks"], "Unknown or altered task")
    checks = artifact.get("preflight", {}).get("checks", [])
    c0._require(artifact.get("preflight", {}).get("passed") is True and len(checks) == 5
                and {item.get("name") for item in checks} == r18.PREFLIGHT_GATES
                and all(item.get("passed") is True and not item.get("issues") for item in checks),
                "All five real preflight gates must pass")
    audit_fault_report(artifact.get("fault_report", {}), plan["config"])
    c0._require(artifact["fault_report"].get("code_commit") == plan["bundle"]["source_commit"],
                "Fault tests and submission source commits differ")
    c0._require(artifact.get("bindings_sha256") == plan["bindings_sha256"], "Predeclared inputs changed")
    contract = _contract(plan, task["arm"])
    rows = (_audit_screen_identity(artifact, plan, contract) if plan["stage"] == "screen"
            else c0.audit_task(artifact, plan, contract=contract))
    variant = plan["variants"][task["arm"]]
    budget = variant["budget"]
    for (game, _), row in rows.items():
        if plan["stage"] != "screen":
            c0._require(artifact.get("normalization_sha256") == plan["bindings"]["normalization"]["sha256"]
                        and row["score_reference"] == plan["bindings"]["normalization"]["entries"][game]["reference"],
                        "600-second normalization/reference changed")
            c0._require(math.isclose(row["normalized_score"], round(max(0., row["raw_score"]) / row["score_reference"], 6),
                                    abs_tol=1e-9), "Development normalized score differs from the frozen wild-score formula")
        actual = row.get("effective_budget", {})
        c0._require(all(actual.get(field) == value for field, value in budget.items())
                    and actual.get("normal_consult_limit") == budget["max_consults"] - int(budget["max_consults"] * budget["emergency_reserve"]),
                    "Measured consultation policy changed")
        usage, delta = row.get("actual_budget", {}), row.get("worker_episode_delta", {})
        c0._require(set(c0.WORKER_COUNTERS) <= set(delta)
                    and all(c0._number(delta.get(key)) and delta[key] >= 0 for key in c0.WORKER_COUNTERS)
                    and all(type(delta[key]) is int for key in c0.WORKER_COUNTERS if key not in {"gpu_seconds", "latency_ms_total"}),
                    "Missing per-game cumulative worker deltas")
        c0._require(type(usage.get("accepted_consults")) is int and 0 <= usage["accepted_consults"] <= budget["max_consults"]
                    and c0._number(usage.get("charged_inference_s")) and 0 <= usage["charged_inference_s"] <= budget["max_inference_s"] + 1e-6
                    and usage.get("overshoot_s") == max(0., usage["charged_inference_s"] - budget["max_inference_s"]),
                    "Missing or over-budget actual consultation usage")
        c0._require(delta["accepted"] == usage["accepted_consults"] and delta["started"] == delta["finished"] == row.get("generation_attempts")
                    and delta["errors"] == row.get("generation_errors") and delta["started"] <= delta["accepted"]
                    and math.isclose(delta["gpu_seconds"], usage["charged_inference_s"], abs_tol=1e-8),
                    "Worker lifecycle/cost counters do not reconcile after drain")
        c0._require(delta["schema_valid"] + delta["schema_invalid"] + delta["errors"] + delta["cache_misses"] == delta["finished"],
                    "Unreconciled output dispositions")
        diagnostics = row.get("compiler_diagnostics", {})
        c0._require(diagnostics.get("r18_features") == _features(variant, r18.FEATURE_ENV)
                    and diagnostics.get("r19_features") == _features(variant, NEW_FLAGS), "Actual controller features differ from the arm")
        c0._require("first_verified_control_frame" in row and (row["first_verified_control_frame"] is None
                    or type(row["first_verified_control_frame"]) is int and 0 <= row["first_verified_control_frame"] <= plan["episode_frames"]),
                    "Missing measured first verified control frame")
        if not usage["accepted_consults"]:
            c0._require(usage["charged_inference_s"] == 0 and not row["recent_completions"], "Zero-call episode carries model cost/output")
        refusals = diagnostics.get("router_rejections")
        c0._require(isinstance(refusals, dict) and all(isinstance(key, str) and type(value) is int and value >= 0
                                                     for key, value in refusals.items()), "Missing measured refusal reasons")
        for event in row["recent_completions"]:
            telemetry = event.get("telemetry", {})
            c0._require(telemetry.get("r19_features") == _features(variant, NEW_FLAGS),
                        "Requested new features did not reach actual completion telemetry")
            context_limit = 16384 if variant["flags"]["GGC_TYPED_FACT_MEMORY"] == "1" else 8192
            c0._require(type(telemetry.get("coach_context_bytes")) is int
                        and 0 <= telemetry["coach_context_bytes"] <= context_limit,
                        "Actual episode memory exceeded its declared serialized bound")
        c0._require(c0._number(row.get("game_wall_s")) and row["game_wall_s"] > 0
                    and c0._number(row.get("effective_policy_coverage")) and 0 <= row["effective_policy_coverage"] <= 1,
                    "Missing actual game wall time or unchanged availability coverage")
        _audit_effect_envelope(row, plan["episode_frames"])
    return rows


def _quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    c0._require(bool(ordered), "No observations for a quantile")
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (position - lower)


def paired_game_statistics(baseline: dict, candidate: dict, *, seeds: list[int], draws: int,
                           bootstrap_seed: int, tie_tolerance: float = 1e-12) -> dict:
    """Seeds are within-game repetitions; resampling unit and n are games."""
    c0._require(baseline.keys() == candidate.keys(), "Game/seed pairing differs")
    games = sorted({key[0] for key in baseline})
    c0._require(set(baseline) == {(game, seed) for game in games for seed in seeds}, "Incomplete game seed repetitions")
    pairs = [{"game_id": game,
              "baseline": mean(baseline[(game, seed)]["normalized_score"] for seed in seeds),
              "candidate": mean(candidate[(game, seed)]["normalized_score"] for seed in seeds)} for game in games]
    for pair in pairs:
        pair["delta"] = pair["candidate"] - pair["baseline"]
    deltas = [pair["delta"] for pair in pairs]
    rng = random.Random(bootstrap_seed)
    sampled = [[rng.choice(deltas) for _ in deltas] for _ in range(draws)]
    means, medians = [mean(sample) for sample in sampled], [median(sample) for sample in sampled]
    return {"n_games": len(games), "within_game_seeds": len(seeds), "bootstrap_unit": "game",
            "baseline_mean": mean(pair["baseline"] for pair in pairs), "candidate_mean": mean(pair["candidate"] for pair in pairs),
            "mean_paired_delta": mean(deltas), "median_paired_delta": median(deltas),
            "mean_delta_95pct": [_quantile(means, .025), _quantile(means, .975)],
            "median_delta_95pct": [_quantile(medians, .025), _quantile(medians, .975)],
            "wins": sum(value > tie_tolerance for value in deltas),
            "losses": sum(value < -tie_tolerance for value in deltas),
            "ties": sum(abs(value) <= tie_tolerance for value in deltas),
            "tail_05": {"definition": "linear empirical 5th percentile of seed-averaged game values",
                        "baseline": _quantile([pair["baseline"] for pair in pairs], .05),
                        "candidate": _quantile([pair["candidate"] for pair in pairs], .05),
                        "paired_delta": _quantile(deltas, .05)},
            "per_game": pairs,
            "interpretation": "descriptive game-cluster interval; small game count and related source families limit generalization"}


def _ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator is not None and denominator > 0 else None


def load_tail_audits(path: str | Path, plan: dict, artifacts: list[dict]) -> dict:
    """Bind real/manual frame labels without replacing raw controller telemetry.

    Labels require hash-bound original observations and explicit frame semantics.
    Partial labels are reportable but cannot establish a full-episode tail.
    """
    path = Path(path).resolve()
    document = c0._read(path)
    c0._require(document.get("schema") == "r19_tail_audits_v1"
                and document.get("plan_sha256") == plan["plan_sha256"], "Tail audits use a different plan")
    tasks = {item["task"]["task_id"]: item for item in artifacts}
    envelopes, seen = [], set()
    c0._require(isinstance(document.get("entries"), list), "Missing tail-audit entries")
    for entry in document["entries"]:
        task_id = entry.get("task_id")
        artifact = tasks.get(task_id)
        c0._require(artifact is not None, "Unknown tail-audit task")
        artifact_sha = c0._sha(c0._canonical(artifact))
        key = task_id, entry.get("game_id"), entry.get("seed")
        c0._require(key not in seen and entry.get("task_artifact_sha256") == artifact_sha, "Duplicate/changed tail-audit task")
        seen.add(key)
        matching = [row for row in artifact["rows"] if (row["game_id"], row["seed"]) == key[1:]]
        c0._require(len(matching) == 1 and matching[0].get("actual_terminal_frame") == plan["episode_frames"],
                    "Tail audit has no matching complete actual episode")
        labels_path = c0._resolve(path.parent, entry.get("labels_path"), "tail frame labels")
        c0._require(labels_path.is_file() and c0._sha(labels_path.read_bytes()) == entry.get("labels_sha256"),
                    "Tail label bytes changed")
        labels = c0._read(labels_path)
        c0._require(labels.get("schema") == "r19_tail_labels_v1" and labels.get("task_id") == task_id
                    and labels.get("game_id") == key[1] and labels.get("seed") == key[2]
                    and labels.get("task_artifact_sha256") == artifact_sha
                    and labels.get("episode_frames") == plan["episode_frames"], "Tail labels lack exact episode identity")
        c0._require(labels.get("source") in {"manual_frame_review", "official_frame_audit"}
                    and all(isinstance(labels.get(field), str) and labels[field].strip()
                            for field in ("reviewer", "death_definition", "stuck_definition")),
                    "Tail labels need their real source, reviewer, and operational definitions")
        evidence = entry.get("evidence")
        c0._require(isinstance(evidence, list) and bool(evidence), "Tail labels require original observation evidence")
        verified_evidence = []
        for item in evidence:
            evidence_path = c0._resolve(path.parent, item.get("path"), "tail observation evidence")
            c0._require(item.get("kind") in {"frame_archive", "video", "official_event_trace"}
                        and isinstance(item.get("frame_mapping"), str) and item["frame_mapping"].strip()
                        and evidence_path.is_file() and evidence_path != labels_path
                        and c0._sha(evidence_path.read_bytes()) == item.get("sha256"),
                        "Missing/changed original observations or frame mapping")
            verified_evidence.append({**item, "path": str(evidence_path)})
        frame_labels = labels.get("frame_labels")
        c0._require(isinstance(frame_labels, list) and len(frame_labels) <= plan["episode_frames"], "Invalid tail label count")
        frame_ids = [row.get("frame") for row in frame_labels]
        c0._require(all(type(frame) is int and 0 <= frame < plan["episode_frames"] for frame in frame_ids)
                    and len(set(frame_ids)) == len(frame_ids), "Invalid/duplicate tail frame")
        c0._require(all(set(row) == {"frame", "death_event", "stuck"}
                        and all(row[field] is None or type(row[field]) is bool for field in ("death_event", "stuck"))
                        for row in frame_labels), "Every frame label must explicitly be true, false, or unknown")
        known = {field: sum(type(row[field]) is bool for row in frame_labels) for field in ("death_event", "stuck")}
        counts = {field: sum(row[field] is True for row in frame_labels) for field in ("death_event", "stuck")}
        complete = {field: known[field] == plan["episode_frames"] for field in known}
        measured = {"observed_death_count": counts["death_event"], "death_observed_frames": known["death_event"],
                    "stuck_observed_frames": counts["stuck"], "stuck_eligible_frames": known["stuck"]}
        raw = matching[0]["audit_envelope"]["metrics"]
        for field, value in measured.items():
            c0._require(raw.get(field) is None or raw[field] == value, "External tail labels conflict with existing measured telemetry")
        envelopes.append({"task_id": task_id, "game_id": key[1], "seed": key[2], "task_artifact_sha256": artifact_sha,
                          "source": labels["source"], "reviewer": labels["reviewer"],
                          "death_definition": labels["death_definition"], "stuck_definition": labels["stuck_definition"],
                          "labels_path": str(labels_path), "labels_sha256": entry["labels_sha256"], "evidence": verified_evidence,
                          "episode_frames": plan["episode_frames"], "measurements": measured,
                          "coverage": {field: known[field] / plan["episode_frames"] for field in known},
                          "full_episode": complete,
                          "status": "COMPLETE_FRAME_LABELS" if all(complete.values()) else "PARTIAL_UNKNOWN_TAIL"})
    return _seal({"schema": "r19_bound_tail_audits_v1", "plan_sha256": plan["plan_sha256"],
                  "manifest_path": str(path), "manifest_sha256": c0._sha(path.read_bytes()), "entries": envelopes,
                  "scope": "separate observed/manual labels; never overwrite raw controller metrics or infer unknown frames"},
                 "tail_audits_sha256")


def diagnostic_game_metrics(indexed: dict, seeds: list[int], tail_overrides: dict | None = None) -> dict:
    output = {}
    tail_overrides = {} if tail_overrides is None else tail_overrides
    for game in sorted({key[0] for key in indexed}):
        repetitions = []
        for seed in seeds:
            c0._require((game, seed) in indexed, "Missing within-game seed")
            metrics = indexed[(game, seed)]["audit_envelope"]["metrics"]
            tail = tail_overrides.get((game, seed))
            death = _ratio(metrics["observed_death_count"], metrics["death_observed_frames"])
            stuck = _ratio(metrics["stuck_observed_frames"], metrics["stuck_eligible_frames"])
            if tail is not None:
                if death is None and tail["full_episode"]["death_event"]:
                    death = _ratio(tail["measurements"]["observed_death_count"], tail["measurements"]["death_observed_frames"])
                if stuck is None and tail["full_episode"]["stuck"]:
                    stuck = _ratio(tail["measurements"]["stuck_observed_frames"], tail["measurements"]["stuck_eligible_frames"])
            repetitions.append({
                "effective_action_rate": _ratio(metrics["verified_effect_count"], metrics["effect_eligible_accepted_count"]),
                "idle_fraction": metrics["idle_fraction"],
                "death_rate_per_frame": death, "stuck_fraction": stuck,
            })
        output[game] = {key: mean(row[key] for row in repetitions) if all(row[key] is not None for row in repetitions) else None
                        for key in repetitions[0]}
    return output


def screen_gate(baseline: dict, candidate: dict, config: dict) -> dict:
    c0._require(baseline.keys() == candidate.keys(), "Unpaired diagnostic games")
    def aggregate(rows, key, tail=False):
        values = [row[key] for row in rows.values()]
        return (_quantile(values, .95) if tail else mean(values)) if all(value is not None for value in values) else None
    a_effect, b_effect = (aggregate(rows, "effective_action_rate") for rows in (baseline, candidate))
    a_idle, b_idle = (aggregate(rows, "idle_fraction") for rows in (baseline, candidate))
    effect_gain = (b_effect / a_effect - 1) if a_effect is not None and a_effect > 0 and b_effect is not None else None
    idle_reduction = (1 - b_idle / a_idle) if a_idle is not None and a_idle > 0 and b_idle is not None else None
    tails = {key: {"baseline_p95": aggregate(baseline, key, True), "candidate_p95": aggregate(candidate, key, True)}
             for key in ("death_rate_per_frame", "stuck_fraction")}
    measured = all(row["baseline_p95"] is not None and row["candidate_p95"] is not None for row in tails.values())
    tail_ok = measured and all(row["candidate_p95"] <= row["baseline_p95"] for row in tails.values())
    improved = ((effect_gain is not None and effect_gain >= config["screen"]["effective_action_relative_gain"] - 1e-12)
                or (idle_reduction is not None and idle_reduction >= config["screen"]["idle_relative_reduction"] - 1e-12))
    status = ("BLOCKED_MISSING_TAIL_MEASUREMENTS" if not measured else
              "BLOCKED_MISSING_CONTROL_MEASUREMENTS" if effect_gain is None and idle_reduction is None else
              "OBSERVED_PASS" if tail_ok and improved else "OBSERVED_NO_PASS")
    return {"eligible_for_confirmation": bool(tail_ok and improved),
            "status": status,
            "effective_action_relative_gain": effect_gain, "idle_relative_reduction": idle_reduction,
            "tail_checks": tails, "observed_tail_not_worse": bool(tail_ok),
            "scope": "120-second engineering screen only; not a score comparison, significance claim, or performance guarantee"}


def compare_artifacts(plan: dict, artifacts: list[dict], *, tail_audits: dict | None = None) -> dict:
    verify_plan(plan)
    c0._require(plan["status"] == "FROZEN_READY_FOR_LIVE" and len(artifacts) == len(plan["tasks"]), "Incomplete stage matrix")
    indexed = {name: {} for name in plan["variants"]}
    seen, harnesses = set(), set()
    for artifact in artifacts:
        task = artifact.get("task", {})
        key = task.get("task_id")
        c0._require(key not in seen, "Duplicate task artifact")
        seen.add(key)
        rows = audit_task(artifact, plan)
        indexed[task["arm"]].update(rows)
        harnesses.add(artifact["run_identity"].get("harness_commit"))
    c0._require(len(harnesses) == 1 and None not in harnesses and "unknown" not in harnesses,
                "Missing/different harness revisions")
    first = next(iter(indexed.values()))
    c0._require(all(rows.keys() == first.keys() for rows in indexed.values()), "Unpaired stage game/seed matrix")
    tails_by_arm = {name: {} for name in indexed}
    if tail_audits is not None:
        _verify_seal(tail_audits, "tail_audits_sha256")
        c0._require(tail_audits.get("schema") == "r19_bound_tail_audits_v1"
                    and tail_audits.get("plan_sha256") == plan["plan_sha256"], "Tail audit provenance mismatch")
        tasks = {item["task"]["task_id"]: item for item in artifacts}
        for row in tail_audits["entries"]:
            task = tasks.get(row["task_id"])
            c0._require(task is not None and row["task_artifact_sha256"] == c0._sha(c0._canonical(task)), "Tail episode artifact changed")
            key = row["game_id"], row["seed"]
            arm_rows = tails_by_arm[task["task"]["arm"]]
            c0._require(key in indexed[task["task"]["arm"]] and key not in arm_rows, "Unknown/duplicate tail episode")
            arm_rows[key] = row
    diagnostics = {}
    for name, rows in indexed.items():
        metrics = [row["audit_envelope"]["metrics"] for row in rows.values()]
        diagnostics[name] = {"game_seeds": len(rows),
                             "accepted_consults": sum(row["actual_budget"]["accepted_consults"] for row in rows.values()),
                             "charged_inference_s": sum(row["actual_budget"]["charged_inference_s"] for row in rows.values()),
                             "request_wall_s": sum(row["worker_episode_delta"]["latency_ms_total"] for row in rows.values()) / 1000.,
                             "game_wall_s": sum(row["game_wall_s"] for row in rows.values()),
                             "mean_availability_coverage": mean(row["effective_policy_coverage"] for row in rows.values()),
                             "mean_receipt_confirmed_input_coverage": mean(row["receipt_confirmed_input_coverage"] for row in metrics),
                             "first_accepted_non_skip_frames": [row["first_accepted_non_skip_frame"] for row in metrics],
                             "first_verified_control_frames": [row["first_verified_control_frame"] for row in rows.values()],
                             "first_verified_effect_frames": [row["first_verified_effect_frame"] for row in metrics],
                             "effect_counts": {key: sum(row[key] for row in metrics) for key in EFFECT_COUNTS},
                             "per_game_diagnostics": diagnostic_game_metrics(rows, plan["config"]["seeds"], tails_by_arm[name]),
                             "raw_audit_envelopes": [row["audit_envelope"] for row in rows.values()]}
    report = {"schema": "r19_stage_report_v1", "stage": plan["stage"], "plan_sha256": plan["plan_sha256"],
              "config_sha256": plan["config_sha256"], "bindings_sha256": plan["bindings_sha256"],
              "artifact_sha256": [c0._sha(c0._canonical(item)) for item in artifacts],
              "live_executed": True, "kaggle_public_score": None, "official_target_met": None,
              "diagnostics": diagnostics, "gemma_c0_anchor": plan["bindings"]["gemma_c0_anchor"],
              "tail_audit_envelopes": tail_audits,
              "promotion": "NOT_EVALUATED_OFFICIAL_G4_AND_KAGGLE_REQUIRED"}
    if plan["stage"] == "screen":
        baseline = diagnostics["baseline"]["per_game_diagnostics"]
        gates = {name: screen_gate(baseline, diagnostics[name]["per_game_diagnostics"], plan["config"])
                 for name in indexed if name != "baseline"}
        report.update(status="DIAGNOSTIC_BLOCKED" if any(row["status"].startswith("BLOCKED") for row in gates.values()) else "DIAGNOSTIC_COMPLETE",
                      score_comparison=None, screen_gates=gates,
                      screen_eligible_factors=[name for name, gate in gates.items() if gate["eligible_for_confirmation"]],
                      selection_scope="Observed control/idle engineering criterion; no score or statistical guarantee")
    else:
        baseline_name = "baseline" if plan["stage"] == "confirm" else "budget_original"
        comparisons = {}
        for name in indexed:
            if name != baseline_name:
                comparisons[name] = paired_game_statistics(indexed[baseline_name], indexed[name], seeds=plan["config"]["seeds"],
                                                          draws=plan["config"]["bootstrap_draws"], bootstrap_seed=plan["config"]["bootstrap_seed"],
                                                          tie_tolerance=plan["config"]["tie_tolerance"])
        report.update(status="CONFIRMATION_COMPLETE" if plan["stage"] == "confirm" else "BUDGET_COMPARISON_COMPLETE",
                      score_scope="Development 600-second score only", comparisons=comparisons)
        if plan["stage"] == "confirm":
            if plan["config"]["confirm"]["design"] == "nested":
                order = list(plan["variants"])
                report["incremental_comparisons"] = {
                    f"{before}_to_{after}": paired_game_statistics(
                        indexed[before], indexed[after], seeds=plan["config"]["seeds"],
                        draws=plan["config"]["bootstrap_draws"], bootstrap_seed=plan["config"]["bootstrap_seed"],
                        tie_tolerance=plan["config"]["tie_tolerance"])
                    for before, after in zip(order, order[1:])}
                report["incremental_attribution"] = "conditional_on_preceding_architecture_not_marginal_independent_effect"
            # Equal seeds per game: the game-first mean equals the row mean.
            ranking = sorted(indexed, key=lambda name: (-mean(row["normalized_score"] for row in indexed[name].values()),
                                                       len(plan["variants"][name]["factors"]), name))
            report["best_architecture"] = copy.deepcopy(plan["variants"][ranking[0]])
            report["tested_architectures"] = copy.deepcopy(plan["variants"])
            report["selection_rule"] = "highest equal-game mean under original budget; ties prefer fewer factors then name"
    return _seal(report, "report_sha256")


def audit_pilot_data(path: str | Path, plan: dict) -> dict:
    """Stage E checks provenance/evidence only. It never starts training."""
    verify_plan(plan)
    c0._require(plan["bindings"] is not None, "Pilot data requires frozen source-family provenance")
    path = Path(path).resolve()
    document = c0._read(path)
    c0._require(document.get("schema") == "r19_pilot_dataset_v1"
                and document.get("sources_sha256") == plan["sources_sha256"], "Pilot source catalog changed")
    sources = c0.load_sources(plan["bindings"]["sources_path"], "train")
    c0._require(sources["sources_sha256"] == plan["sources_sha256"], "Pilot runtime source bytes changed")
    training = {row["entry_id"]: row for row in sources["selected"]}
    records = document.get("records")
    c0._require(isinstance(records, list) and bool(records), "No collected pilot evidence")
    seen, families = set(), set()
    counts = {"verified_effect": 0, "accepted_no_effect": 0, "ambiguous": 0}
    for row in records:
        key = row.get("record_id")
        c0._require(isinstance(key, str) and key and key not in seen, "Duplicate/absent pilot record identity")
        seen.add(key)
        source = training.get(row.get("source_entry_id"))
        c0._require(source is not None and row.get("source_provenance") == source,
                    "Pilot learning examples must remain in source-grouped train families")
        families.add(source["family_component_id"])
        c0._require(row.get("outcome") in counts and row.get("label_source") in {"progress_ledger", "manual_frame_review"},
                    "Pilot outcome needs explicit verified, no-effect-observed, or ambiguous labeling")
        for field in ("episode_epoch", "scene_epoch", "document_epoch", "decision_id", "source_frame", "target_frame", "post_frame"):
            c0._require(type(row.get(field)) is int and row[field] >= 0, "Pilot temporal identity is incomplete")
        c0._require(row["source_frame"] < row["target_frame"] <= row["post_frame"], "Pilot pre/action/post frames are unordered")
        receipt = row.get("input_receipt", {})
        c0._require(receipt.get("matched") is True and receipt.get("accepted") is True
                    and receipt.get("decision_id") == row["decision_id"] and receipt.get("target_frame") == row["target_frame"],
                    "Pilot action lacks its exact accepted input receipt")
        action = row.get("action")
        c0._require(isinstance(action, dict) and isinstance(action.get("tool"), str)
                    and isinstance(action.get("params"), dict), "Pilot must include the actual typed action")
        for role, expected_frame in (("pre_image", "source_frame"), ("post_image", "post_frame")):
            picture = row.get(role, {})
            picture_path = c0._resolve(path.parent, picture.get("path"), role)
            c0._require(picture.get("frame") == row[expected_frame] and picture_path.is_file()
                        and c0._sha(picture_path.read_bytes()) == picture.get("sha256"), "Pilot real-frame evidence changed")
            from PIL import Image

            with Image.open(picture_path) as image:
                c0._require(list(image.size) == sources["resolved"][source["entry_id"]]["viewport"],
                            "Pilot frame is not the frozen source viewport")
        evidence = row.get("evidence", {})
        evidence_path = c0._resolve(path.parent, evidence.get("path"), "pilot label evidence")
        c0._require(evidence_path.is_file() and c0._sha(evidence_path.read_bytes()) == evidence.get("sha256"),
                    "Pilot label evidence changed")
        counts[row["outcome"]] += 1
    return _seal({"schema": "r19_pilot_data_audit_v1", "status": "DATA_INTEGRITY_CHECKED_NO_TRAINING",
                  "dataset_path": str(path), "dataset_sha256": c0._sha(path.read_bytes()),
                  "sources_sha256": plan["sources_sha256"], "records": len(records), "source_families": len(families),
                  "outcome_counts": counts, "training_executed": False, "training_authorized": False,
                  "effect_semantics": "accepted_no_effect means no verified effect in the observed window, not proof of no causal effect",
                  "readiness_limits": ["No training adequacy threshold or score improvement is inferred from record count",
                                       "Unknown labels remain ambiguous; paired actual frames and receipts do not by themselves prove causality",
                                       "Validation/holdout sources cannot be moved into pilot training"],
                  "kaggle_public_score": None}, "report_sha256")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run-task", metavar="TASK_ID")
    mode.add_argument("--compare", nargs="+", metavar="TASK_ARTIFACT")
    mode.add_argument("--audit-faults", metavar="CPU_REPORT")
    mode.add_argument("--pilot-check", metavar="DATASET")
    parser.add_argument("--config", default=str(ROOT / "configs/r19_evidence_ablation.json"))
    parser.add_argument("--stage", choices=STAGES, default="screen")
    parser.add_argument("--bindings", help="CPU preparation only: real local source/arm/bundle/warmup/calibration paths")
    parser.add_argument("--frozen-plan")
    parser.add_argument("--prior-report")
    parser.add_argument("--selected-factors", nargs="+")
    parser.add_argument("--fault-report", help="Stage A report for the same source commit")
    parser.add_argument("--tail-audits", help="Optional observed/manual frame labels bound to the task artifacts")
    parser.add_argument("--timeout-s", type=float, default=32400.)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    attempt = {"live_attempted": False}
    artifact = None
    exit_code = 0
    try:
        config = validate_config(c0._read(args.config))
        if args.plan:
            c0._require(not args.frozen_plan and not args.tail_audits, "Plan inputs cannot include result-only flags")
            bindings = load_bindings(args.bindings, config) if args.bindings else None
            artifact = build_plan(config, stage=args.stage, bindings=bindings,
                                  prior=c0._read(args.prior_report) if args.prior_report else None,
                                  selected_factors=args.selected_factors)
        elif args.audit_faults:
            report = c0._read(args.audit_faults)
            audit_fault_report(report, config)
            artifact = {"schema": "r19_fault_audit_v1", "status": "AUDITED_CPU_ONLY", "fault_report": report,
                        "live_executed": False, "kaggle_public_score": None}
        else:
            c0._require(args.frozen_plan is not None and args.bindings is None,
                        "Execution/comparison/pilot require --frozen-plan; do not rebind weights at GPU startup")
            plan = c0._read(args.frozen_plan)
            verify_plan(plan)
            c0._require(plan["config"] == config, "Selected config differs from the frozen plan")
            if args.run_task:
                c0._require(args.fault_report is not None and not args.tail_audits, "Live task needs its CPU fault report")
                c0._require(math.isfinite(args.timeout_s) and args.timeout_s > 0, "Invalid task wall timeout")
                artifact = run_task(plan, args.run_task, c0._read(args.fault_report), timeout_s=args.timeout_s,
                                    execution_state=attempt)
                try:
                    audit_task(artifact, plan)
                    artifact["audit_status"] = "AUDITED_COMPLETE"
                except (c0.C0Error, KeyError, TypeError, ValueError) as exc:
                    artifact.update(audit_status="BLOCKED_INCOMPLETE_EVIDENCE", audit_error=str(exc))
                    exit_code = 2
            elif args.compare:
                artifacts = [c0._read(path) for path in args.compare]
                tails = load_tail_audits(args.tail_audits, plan, artifacts) if args.tail_audits else None
                artifact = compare_artifacts(plan, artifacts, tail_audits=tails)
                exit_code = 2 if artifact["status"] == "DIAGNOSTIC_BLOCKED" else 0
            else:
                artifact = audit_pilot_data(args.pilot_check, plan)
    except (c0.C0Error, OSError, ImportError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        artifact = {"schema": "r19_blocked_v1", "status": "BLOCKED_INCOMPLETE_EVIDENCE",
                    "error": f"{type(exc).__name__}: {exc}", "live_attempted": attempt["live_attempted"],
                    "live_executed": None if attempt["live_attempted"] else False,
                    "kaggle_public_score": None, "official_target_met": None}
        exit_code = 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "status": artifact.get("status", artifact.get("audit_status")),
                      "live_executed": artifact.get("live_executed"), "kaggle_public_score": None}))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
