"""Freeze and audit 600-second control-mechanism ablations using the C0 runner.

Plan mode needs only Python and emits no scores. Live tasks reuse the official
C0 browser/ZIP worker, real preflight, source graph, warmup and serving checks.
This script never launches a GPU, changes a cloud task or submits to Kaggle.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from scripts import run_r16_c0_paired as c0

BASELINE_COMMIT = "21b22b1abdb7dbef0847f31a7b346bc41fa2f24f"
HANDOFF_COMMIT = "06dc4b19913cee8c4124206934d8050a4a7806cc"
PRODUCTION_BUDGET = {"max_consults": 16, "max_inference_s": 6.0,
                     "emergency_reserve": .25, "accounting_mode": "backend_reported"}
FEATURE_ENV = {"control_recovery": "GGC_CONTROL_RECOVERY", "temporal_evidence": "GGC_TEMPORAL_EVIDENCE",
               "episode_memory": "GGC_EPISODE_MEMORY", "program_runtime": "GGC_PROGRAM_RUNTIME"}
PREFLIGHT_GATES = {"Game hardcoding", "Offline runtime", "Tracked data integrity",
                   "Blackwell artifacts", "Submission runtime"}
CONTROL_COUNTS = ("observed_episode_frames", "receipt_confirmed_model_frames", "model_exposure_unknown_frames",
                  "model_dispatched", "model_receipts_accepted", "model_receipts_unconfirmed")
PROGRAM_COUNTS = ("program_mounted", "program_proposed", "program_dispatched", "program_install_rejected")


def _variant(model="qwen", *, hero=False, budget=False, control=False, temporal=False, memory=False, program=False):
    return {"model_arm": model, "hero_fine_grid": hero,
            "budget": copy.deepcopy(c0.BUDGET if budget else PRODUCTION_BUDGET),
            "features": {"control_recovery": control, "temporal_evidence": temporal,
                         "episode_memory": memory, "program_runtime": program}}


VARIANTS = {
    "Q0": _variant(),
    "QH": _variant(hero=True),
    "QB": _variant(budget=True),
    "QHB": _variant(hero=True, budget=True),
    "QC": _variant(hero=True, budget=True, control=True),
    "QT": _variant(hero=True, budget=True, control=True, temporal=True),
    "QM": _variant(hero=True, budget=True, control=True, temporal=True, memory=True),
    "QP": _variant(hero=True, budget=True, control=True, temporal=True, memory=True, program=True),
    # Match the original C0 controller: no PR15 refinement or R18 mechanism.
    # QB is the paired Qwen C0 arm with exactly these controller/budget settings.
    "GEMMA_C0": _variant("gemma", budget=True),
}
CONTRASTS = (("Q0", "QH"), ("Q0", "QB"), ("QH", "QHB"), ("QB", "QHB"),
             ("QHB", "QC"), ("QC", "QT"), ("QT", "QM"), ("QM", "QP"), ("GEMMA_C0", "QB"))


def default_config() -> dict:
    return {"schema": "r18_control_ablation_config_v1", "episode_seconds": 600, "fps": 20, "cadence": 4,
            "seeds": [0, 1, 2], "evaluation_split": "val_unseen_family", "warmup_requests": 1,
            "variants": copy.deepcopy(VARIANTS), "bootstrap_seed": 1801, "bootstrap_draws": 2000,
            "comparison": "development_selection_only", "official_target": 0.400}


def load_config(path: str | Path) -> dict:
    config = c0._read(path)
    return validate_config(config)


def validate_config(config: dict) -> dict:
    expected = default_config()
    c0._require(set(config) == set(expected), "Unexpected ablation config fields")
    for field in expected:
        if field not in {"evaluation_split", "bootstrap_seed", "bootstrap_draws"}:
            c0._require(config[field] == expected[field], f"Frozen {field} changed")
    c0._require(config["evaluation_split"] in {"val_unseen_family", "wild_holdout"}, "Never evaluate training sources")
    c0._require(type(config["bootstrap_seed"]) is int and type(config["bootstrap_draws"]) is int
                and config["bootstrap_draws"] >= 1000, "Predeclare source-component uncertainty settings")
    return config


def variant_environment(variant: dict, arm: dict) -> dict[str, str]:
    budget = variant["budget"]
    return {**c0.arm_environment(arm), "GGC_HERO_FINE_GRID": str(int(variant["hero_fine_grid"])),
            **{name: str(int(variant["features"][key])) for key, name in FEATURE_ENV.items()},
            "GGC_MAX_CONSULTS_PER_EPISODE": str(budget["max_consults"]),
            "GGC_MAX_INFERENCE_SECONDS_PER_EPISODE": str(budget["max_inference_s"]),
            "GGC_CONSULT_EMERGENCY_RESERVE": str(budget["emergency_reserve"]),
            "GGC_INFERENCE_ACCOUNTING": budget["accounting_mode"]}


def load_normalization(path: str | Path, sources: dict) -> dict:
    """Require duration-bound calibration evidence; old 120s labels cannot bind."""
    path = Path(path).resolve()
    document = c0._read(path)
    c0._require(document.get("schema") == "r18_normalization_v1"
                and document.get("sources_sha256") == sources["sources_sha256"]
                and document.get("episode_seconds") == 600 and document.get("fps") == 20,
                "Normalization must bind this source catalog and 600-second horizon")
    records = document.get("entries")
    c0._require(isinstance(records, dict) and set(records) == {s["entry_id"] for s in sources["selected"]},
                "Missing/extra normalization entries")
    for source in sources["selected"]:
        record = records[source["entry_id"]]
        c0._require(isinstance(record, dict) and record.get("normalization_sha256") == source.get("normalization_sha256"),
                    "Calibration normalization fingerprint differs from source graph")
        c0._require(c0._number(record.get("reference")) and record["reference"] > 0
                    and record.get("calibration_seconds") == 600, "Missing positive 600-second reference")
        artifact = c0._resolve(path.parent, record.get("calibration_artifact"), "calibration_artifact")
        expected = c0._digest(record.get("calibration_sha256"), "calibration digest")
        c0._require(artifact.is_file() and c0._sha(artifact.read_bytes()) == expected, "Missing or changed calibration evidence")
        evidence = c0._read(artifact)
        c0._require(evidence.get("schema") == "r18_reference_calibration_v1"
                    and evidence.get("source_entry_id") == source["entry_id"]
                    and evidence.get("sources_sha256") == sources["sources_sha256"]
                    and evidence.get("normalization_sha256") == source["normalization_sha256"]
                    and evidence.get("reference") == record["reference"]
                    and evidence.get("episode_seconds") == 600 and evidence.get("fps") == 20
                    and evidence.get("actual_terminal_frame") == 12000,
                    "Calibration artifact itself must bind this source and the observed 600-second horizon")
    return {"path": str(path), "sha256": c0._sha(path.read_bytes()), "entries": records,
            "sources_sha256": sources["sources_sha256"], "episode_seconds": 600,
            "scope": "independently prepared calibration evidence; evaluator-only, never sent to Agent"}


def build_plan(config: dict, *, sources=None, bundle=None, model_arms=None, warmup=None, normalization=None) -> dict:
    supplied = (sources, bundle, model_arms, warmup, normalization)
    c0._require(not any(x is not None for x in supplied) or all(x is not None for x in supplied),
                "Bind sources, bundle, both model arms, warmup and normalization together")
    bound = all(x is not None for x in supplied)
    if bound:
        c0._require(set(model_arms) == {"qwen", "gemma"}, "Keep the frozen Gemma BF16 C0 control")
    arms = {name: copy.deepcopy(model_arms[variant["model_arm"]]) for name, variant in config["variants"].items()} if bound else None
    names = list(config["variants"])
    tasks = [{"task_id": f"seed-{seed}-{name}", "arm": name, "seed": seed}
             for index, seed in enumerate(config["seeds"])
             for name in (names if index % 2 == 0 else names[::-1])]
    plan = {"schema": "r18_control_ablation_plan_v1", "status": "FROZEN_READY_FOR_LIVE" if bound else "PLAN_ONLY_INPUTS_UNBOUND",
            "live_executed": False, "config": config, "config_sha256": c0._sha(c0._canonical(config)),
            "episode_frames": 12000, "sources_sha256": sources["sources_sha256"] if bound else None,
            "selected": sources["selected"] if bound else None, "bundle": bundle, "arms": arms,
            "warmup": warmup, "normalization": normalization, "tasks": tasks,
            "contrasts": [list(pair) for pair in CONTRASTS],
            "baseline_behavior_commit": BASELINE_COMMIT, "handoff_commit": HANDOFF_COMMIT,
            "budget_treatment": "limits and accounting mode change together; not a pure extra-seconds effect",
            "required_before_live": ["five passing real preflight gates", "official API 1.3 and browser",
                                     "frozen source graph and 600-second calibration", "real model/route/process proof"],
            "official_result": "Kaggle only; no local result is an official public score"}
    plan["plan_sha256"] = c0._sha(c0._canonical(plan))
    return plan


def verify_plan(plan: dict) -> None:
    expected = plan.get("plan_sha256")
    raw = {key: value for key, value in plan.items() if key != "plan_sha256"}
    c0._require(plan.get("schema") == "r18_control_ablation_plan_v1" and c0._sha(c0._canonical(raw)) == expected,
                "Frozen plan digest mismatch")
    c0._require(c0._sha(c0._canonical(plan["config"])) == plan["config_sha256"], "Frozen config digest mismatch")
    validate_config(plan["config"])
    expected = build_plan(plan["config"])
    c0._require(plan["tasks"] == expected["tasks"] and plan["contrasts"] == expected["contrasts"]
                and plan["episode_frames"] == 12000, "Frozen matrix or episode horizon changed")
    if plan["status"] == "FROZEN_READY_FOR_LIVE":
        c0._require(set(plan["arms"]) == set(VARIANTS), "Missing frozen variant routes")
        qwen = plan["arms"]["Q0"]
        c0._require(all(arm == qwen for name, arm in plan["arms"].items() if name != "GEMMA_C0"),
                    "Qwen model or serving route differs across mechanism arms")


def _contract(plan: dict, name: str) -> dict:
    variant, arm = plan["config"]["variants"][name], plan["arms"][name]
    features, budget = variant["features"], variant["budget"]
    return {"task_schema": "r18_control_task_v1", "budget": budget,
            "environment": variant_environment(variant, arm),
            # A zero-consult game is a genuine control-pipeline outcome, not a
            # reason to drop a hard game. The shared warmup still proves the model.
            "require_valid_game_output": False,
            "warmup_completion": {"accounting_mode": budget["accounting_mode"]},
            "completion": {"accounting_mode": budget["accounting_mode"],
                           "request_kind": "coach" if features["episode_memory"] or features["program_runtime"] else "compile",
                           "temporal_images": features["temporal_evidence"], "request_features": features}}


def require_readonly_qwen_snapshot(arm: dict) -> None:
    """Fail before a live model load; never fall back to hashing all weights."""
    if arm.get("arm") != "qwen":
        return
    route = arm.get("route", {})
    snapshot = route.get("readonly_snapshot")
    expected = c0._digest(route.get("readonly_snapshot_sha256"), "Qwen readonly snapshot digest")
    c0._require(isinstance(snapshot, str) and Path(snapshot).is_absolute() and Path(snapshot).is_file(),
                "R18 Qwen live execution requires a CPU-frozen readonly_snapshot")
    c0._require(c0._sha(Path(snapshot).read_bytes()) == expected, "Qwen readonly snapshot bytes changed")
    # The route is the backend's authority. Verify both serialized and expanded
    # fields, so the child cannot silently take the legacy full-hash path.
    from src.game_compiler.vllm_backend import BackendRouteSpec
    from src.game_compiler.qwen_profile import verify_qwen_manifest

    spec = BackendRouteSpec.from_environment({"GGC_BACKEND_ROUTE_SPEC": json.dumps(route)})
    c0._require(spec.sha256 == arm["route_config_sha"], "Qwen route changed after freezing")
    c0._require(all(arm["env"].get(key) == value for key, value in spec.submission_environment().items()),
                "Qwen runtime environment does not bind the frozen readonly route")
    verify_qwen_manifest(route["asset_manifest"], route["asset_manifest_sha256"],
                         readonly_snapshot_path=snapshot, readonly_snapshot_sha256=expected)


def run_task(plan: dict, task_id: str, source_manifest: Path, *, timeout_s: float = 32400.) -> dict:
    """Run on an already provisioned host. No model download, launch or rehash."""
    from scripts.verify_blackwell_preflight import run_preflight
    verify_plan(plan)
    c0._require(plan["status"] == "FROZEN_READY_FOR_LIVE", "Live run requires all frozen inputs")
    gates = run_preflight(ROOT)
    preflight = {"passed": all(gate.passed for gate in gates),
                 "checks": [{**asdict(gate), "passed": gate.passed} for gate in gates]}
    c0._require(preflight["passed"], "Preflight blocked: " + "; ".join(
        f"{gate.name}: {', '.join(gate.issues)}" for gate in gates if not gate.passed))
    task = next((task for task in plan["tasks"] if task["task_id"] == task_id), None)
    c0._require(task is not None, "Unknown task_id")
    variant, arm = plan["config"]["variants"][task["arm"]], plan["arms"][task["arm"]]
    require_readonly_qwen_snapshot(arm)
    from scripts.unified_eval_entrypoint import EvalRunSpec, run_bundle_evaluation
    from scripts.run_blackwell_challenger_matrix import _sample_resources

    sources = c0.load_sources(source_manifest, plan["config"]["evaluation_split"])
    c0._require(sources["sources_sha256"] == plan["sources_sha256"], "Frozen source catalog changed")
    c0._require(load_normalization(plan["normalization"]["path"], sources) == plan["normalization"], "Calibration evidence changed")
    c0._require(c0._bundle(plan["bundle"]["path"]) == plan["bundle"], "Frozen submission ZIP changed")
    with c0.clean_runtime_environment() as discarded, _sample_resources() as resources:
        manifest = run_bundle_evaluation(EvalRunSpec(
            plan["bundle"]["path"], evaluator=f"{Path(c0.__file__).resolve()}:evaluate_c0_worker",
            evaluator_kwargs={"source_manifest": str(source_manifest.resolve()), "sources_sha256": plan["sources_sha256"],
                              "split": plan["config"]["evaluation_split"], "seed": task["seed"],
                              "warmup": plan["warmup"], "episode_budget": variant["budget"]},
            env_overrides={**variant_environment(variant, arm), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            provenance=arm["provenance"], fail_fast=True, seed=task["seed"], cadence=4, timeout_s=timeout_s))
    return {"schema": "r18_control_task_v1", "task": task, "plan_sha256": plan["plan_sha256"],
            "config_sha256": plan["config_sha256"], "sources_sha256": plan["sources_sha256"],
            "arm_contract_sha256": arm["arm_contract_sha256"], "run_identity": manifest.identity.to_dict(),
            "rows": manifest.results["rows"], "evaluation_wall_s": manifest.evaluation_wall_s,
            "warmup_sha256": plan["warmup"]["warmup_sha256"], "warmup_output": manifest.results["warmup_output"],
            "normalization_sha256": plan["normalization"]["sha256"], "preflight": preflight,
            "resources": {**resources, "scope": "whole visible device and host, sampled every 250ms"},
            "discarded_ambient_flag_names": discarded, "live_executed": True,
            "wall_scope": "worker load + shared warmup + games + teardown; Qwen server startup separately recorded"}


def audit_task(artifact: dict, plan: dict) -> dict:
    verify_plan(plan)
    task = artifact.get("task", {})
    c0._require(task in plan["tasks"], "Unexpected arm/seed")
    preflight = artifact.get("preflight", {})
    checks = preflight.get("checks", [])
    c0._require(preflight.get("passed") is True and len(checks) == 5
                and {check.get("name") for check in checks} == PREFLIGHT_GATES
                and all(c.get("passed") is True and not c.get("issues") for c in checks), "Missing passing five-gate preflight")
    c0._require(artifact.get("normalization_sha256") == plan["normalization"]["sha256"], "600-second normalization changed")
    rows = c0.audit_task(artifact, plan, contract=_contract(plan, task["arm"]))
    for (game, _), row in rows.items():
        c0._require(row["score_reference"] == plan["normalization"]["entries"][game]["reference"],
                    "Observed reference differs from frozen 600-second calibration")
        c0._require("first_verified_control_frame" in row and (row["first_verified_control_frame"] is None
                    or type(row["first_verified_control_frame"]) is int and 0 <= row["first_verified_control_frame"] <= 12000),
                    "Missing/invalid first verified control frame")
        c0._require(c0._number(row.get("effective_policy_coverage")) and 0 <= row["effective_policy_coverage"] <= 1,
                    "Missing measured effective strategy coverage")
        c0._require(c0._number(row.get("game_wall_s")) and row["game_wall_s"] > 0, "Missing actual game wall time")
        usage = row["actual_budget"]
        c0._require(row["generation_attempts"] <= usage["accepted_consults"]
                    and row["generation_errors"] <= row["generation_attempts"], "Unreconciled accepted/started/error counts")
        if not usage["accepted_consults"]:
            c0._require(usage["charged_inference_s"] == 0 and not row["recent_completions"], "Zero-call game carries output/cost")
        diagnostics = row.get("compiler_diagnostics")
        delta = row.get("worker_episode_delta")
        c0._require(isinstance(diagnostics, dict) and isinstance(delta, dict), "Missing per-game worker/refusal diagnostics")
        c0._require(set(delta) == set(c0.WORKER_COUNTERS)
                    and all(c0._number(value) and value >= 0 for value in delta.values())
                    and all(type(value) is int for key, value in delta.items() if key not in {"gpu_seconds", "latency_ms_total"}),
                    "Missing/invalid episode worker counters")
        c0._require(delta["accepted"] == usage["accepted_consults"]
                    and delta["started"] == delta["finished"] == row["generation_attempts"]
                    and delta["errors"] == row["generation_errors"]
                    and math.isclose(delta["gpu_seconds"], usage["charged_inference_s"], abs_tol=1e-8),
                    "Per-game worker counters do not reconcile after drain")
        c0._require(delta["schema_valid"] + delta["schema_invalid"] + delta["errors"] + delta["cache_misses"] == delta["finished"],
                    "Completion disposition counters do not reconcile")
        c0._require(diagnostics.get("r18_features") == plan["config"]["variants"][task["arm"]]["features"],
                    "Controller mechanism flags differ from the frozen arm")
        refusals = diagnostics.get("router_rejections")
        c0._require(isinstance(refusals, dict) and all(isinstance(k, str) and type(v) is int and v >= 0 for k, v in refusals.items()),
                    "Missing measured router refusal reasons")
        metrics = diagnostics.get("control_metrics", {})
        c0._require(isinstance(metrics, dict) and all(type(metrics.get(key)) is int and metrics[key] >= 0 for key in CONTROL_COUNTS),
                    "Missing measured control-exposure counters")
        observed = metrics["observed_episode_frames"]
        confirmed = metrics["receipt_confirmed_model_frames"]
        c0._require(12000 - c0.CADENCE <= observed <= 12000
                    and confirmed + metrics["model_exposure_unknown_frames"] <= observed,
                    "Control exposure lacks the full episode denominator or exceeds observed frames")
        c0._require(metrics.get("coverage_definition") == "known_model_input_frames/observed_episode_frames"
                    and c0._number(metrics.get("receipt_confirmed_input_coverage"))
                    and math.isclose(metrics["receipt_confirmed_input_coverage"], confirmed / observed, abs_tol=1e-12),
                    "Receipt-confirmed input coverage has an unidentified or inconsistent denominator")
        c0._require(metrics["model_receipts_accepted"] + metrics["model_receipts_unconfirmed"] <= metrics["model_dispatched"],
                    "Model receipt counts exceed actual model dispatches")
        for key in ("completion_status_counts", "reply_age_frame_bins"):
            counts = metrics.get(key)
            c0._require(isinstance(counts, dict) and all(isinstance(k, str) and type(v) is int and v >= 0 for k, v in counts.items()),
                        "Missing episode completion/age histogram")
        c0._require(sum(metrics["completion_status_counts"].values()) == sum(metrics["reply_age_frame_bins"].values())
                    <= delta["finished"], "Consumed completion/age counts do not reconcile")
        c0._require(all(type(diagnostics.get(key)) is int and diagnostics[key] >= 0 for key in PROGRAM_COUNTS),
                    "Missing program mount/proposal/dispatch counters")
        sample_outputs = sum(event.get("telemetry", {}).get("program_output") is True for event in row["recent_completions"])
        c0._require(all(type(event.get("telemetry", {}).get("program_output")) is bool for event in row["recent_completions"]),
                    "Missing actual program-output telemetry")
        c0._require(sample_outputs <= delta["program_outputs"] <= delta["schema_valid"]
                    and diagnostics["program_mounted"] <= delta["program_outputs"]
                    and diagnostics["program_dispatched"] <= diagnostics["program_proposed"], "Program contribution counters do not reconcile")
    return rows


def compare_artifacts(plan: dict, artifacts: list[dict]) -> dict:
    verify_plan(plan)
    c0._require(plan["status"] == "FROZEN_READY_FOR_LIVE" and len(artifacts) == len(plan["tasks"]), "Incomplete paired matrix")
    indexed = {name: {} for name in plan["config"]["variants"]}
    seen, harnesses = set(), set()
    for artifact in artifacts:
        key = artifact.get("task", {}).get("task_id")
        c0._require(key not in seen, "Duplicate task artifact")
        seen.add(key)
        indexed[artifact["task"]["arm"]].update(audit_task(artifact, plan))
        harnesses.add(artifact["run_identity"].get("harness_commit"))
    c0._require(len(harnesses) == 1 and None not in harnesses and "unknown" not in harnesses, "Missing/different harness revision")
    c0._require(all(rows.keys() == indexed["Q0"].keys() for rows in indexed.values()), "Unpaired game/seed matrix")
    contrasts = []
    for left, right in plan["contrasts"]:
        groups = defaultdict(list)
        games = []
        for source in plan["selected"]:
            game = source["entry_id"]
            for seed in plan["config"]["seeds"]:
                a, b = indexed[left][(game, seed)], indexed[right][(game, seed)]
                c0._require((a["viewport"], a["score_reference"]) == (b["viewport"], b["score_reference"]), "Unpaired viewport/reference")
            a = mean(indexed[left][(game, seed)]["normalized_score"] for seed in plan["config"]["seeds"])
            b = mean(indexed[right][(game, seed)]["normalized_score"] for seed in plan["config"]["seeds"])
            games.append({"entry_id": game, "baseline_mean": a, "candidate_mean": b, "delta": b - a})
            groups[source["family_component_id"]].append(games[-1])
        components = [{"component": key, **{field: mean(row[field] for row in values)
                                            for field in ("baseline_mean", "candidate_mean", "delta")}}
                      for key, values in sorted(groups.items())]
        ci = None
        if len(components) > 1:
            rng = random.Random(plan["config"]["bootstrap_seed"])
            samples = sorted(mean(rng.choice(components)["delta"] for _ in components)
                             for _ in range(plan["config"]["bootstrap_draws"]))
            ci = [samples[int(.025 * (len(samples) - 1))], samples[int(.975 * (len(samples) - 1))]]
        contrasts.append({"baseline": left, "candidate": right,
                          "source_balanced": {f: mean(row[f] for row in components) for f in ("baseline_mean", "candidate_mean", "delta")},
                          "component_bootstrap_95pct": ci, "per_game": games, "per_component": components})
    diagnostics = {}
    for name, indexed_rows in indexed.items():
        rows = list(indexed_rows.values())
        controls = [row["first_verified_control_frame"] for row in rows]
        worker = {key: sum(row["worker_episode_delta"][key] for row in rows) for key in c0.WORKER_COUNTERS}
        exposure = {key: sum(row["compiler_diagnostics"]["control_metrics"][key] for row in rows) for key in CONTROL_COUNTS}
        programs = {key: sum(row["compiler_diagnostics"][key] for row in rows) for key in PROGRAM_COUNTS}
        programs["program_outputs"] = worker["program_outputs"]
        programs["sampled_program_outputs"] = sum(event["telemetry"]["program_output"] for row in rows for event in row["recent_completions"])
        histograms = {}
        for key in ("completion_status_counts", "reply_age_frame_bins"):
            merged = defaultdict(int)
            for row in rows:
                for label, value in row["compiler_diagnostics"]["control_metrics"][key].items():
                    merged[label] += value
            histograms[key] = dict(merged)
        refusals = defaultdict(int)
        for row in rows:
            for reason, count in row["compiler_diagnostics"]["router_rejections"].items():
                refusals[reason] += count
        diagnostics[name] = {"game_seeds": len(rows), "verified_control_game_seeds": sum(x is not None for x in controls),
                             "first_verified_control_frames": controls,
                             "coverage_definitions": {"effective_policy_coverage": "available_executable_policy_at_observed_grid",
                                                      "receipt_confirmed_input_coverage": "known_model_input_frames/observed_episode_frames"},
                             "mean_effective_policy_coverage": mean(row["effective_policy_coverage"] for row in rows),
                             "mean_receipt_confirmed_input_coverage": mean(row["compiler_diagnostics"]["control_metrics"]["receipt_confirmed_input_coverage"] for row in rows),
                             "pooled_receipt_confirmed_input_coverage": exposure["receipt_confirmed_model_frames"] / exposure["observed_episode_frames"],
                             "control_exposure_totals": exposure, "program_totals": programs, **histograms,
                             "worker_episode_totals": worker,
                             "router_rejection_counts": dict(refusals),
                             "orchestrator_phase_suppressed_turns": sum(row["compiler_diagnostics"].get("orchestrator_phase_suppressed_turns", 0) for row in rows),
                             "request_wall_s": worker["latency_ms_total"] / 1000.,
                             "accepted_consults": sum(row["actual_budget"]["accepted_consults"] for row in rows),
                             "charged_inference_s": sum(row["actual_budget"]["charged_inference_s"] for row in rows),
                             "game_wall_s": sum(row["game_wall_s"] for row in rows),
                             "raw_diagnostics": [row["compiler_diagnostics"] for row in rows]}
    return {"schema": "r18_control_comparison_v1", "status": "AUDITED_COMPLETE", "plan_sha256": plan["plan_sha256"],
            "scope": "development_selection_only", "kaggle_public_score": None, "official_target_met": None,
            "promotion": "NOT_EVALUATED_G4_AND_KAGGLE_REQUIRED", "contrasts": contrasts, "diagnostics": diagnostics,
            "uncertainty": "source-component bootstrap after averaging seeds within game; one component yields no interval"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run-task")
    mode.add_argument("--compare", nargs="+")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/r18_control_ablation.json")
    parser.add_argument("--frozen-plan", type=Path)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--qwen-arm", type=Path)
    parser.add_argument("--gemma-arm", type=Path)
    parser.add_argument("--warmup", type=Path)
    parser.add_argument("--normalization", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-s", type=float, default=32400.)
    args = parser.parse_args(argv)
    result = None
    try:
        config = load_config(args.config)
        if args.frozen_plan:
            plan = c0._read(args.frozen_plan)
            verify_plan(plan)
            c0._require(plan["config"] == config, "Config differs from frozen plan")
        elif args.plan:
            inputs = (args.sources, args.bundle, args.qwen_arm, args.gemma_arm, args.warmup, args.normalization)
            c0._require(not any(inputs) or all(inputs), "Bind all six external inputs together")
            if all(inputs):
                sources = c0.load_sources(args.sources, config["evaluation_split"])
                plan = build_plan(config, sources=sources, bundle=c0._bundle(args.bundle),
                                  model_arms={"gemma": c0.load_arm(args.gemma_arm, "gemma"), "qwen": c0.load_arm(args.qwen_arm, "qwen")},
                                  warmup=c0.load_warmup(args.warmup, sources), normalization=load_normalization(args.normalization, sources))
            else:
                plan = build_plan(config)
        else:
            raise c0.C0Error("Use --frozen-plan for execution or comparison")
        if args.plan:
            result = plan
        elif args.run_task:
            c0._require(args.sources is not None, "A live task requires --sources")
            result = run_task(plan, args.run_task, args.sources, timeout_s=args.timeout_s)
            audit_task(result, plan)
        else:
            result = compare_artifacts(plan, [c0._read(path) for path in args.compare])
    except Exception as exc:
        result = {"schema": "r18_control_failure_v1", "status": "BLOCKED_INCOMPLETE_EVIDENCE",
                  "error": f"{type(exc).__name__}: {exc}", "live_executed": bool(result and result.get("live_executed")),
                  "actual_task": result}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
