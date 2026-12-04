"""Timing-evidence adversarial cases; no timings from this synthetic unit fixture."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from performance_gate import SCHEMA, MODES, BOXES, BRANCHES, STAGES, BUDGETS, evaluate, statistics, sha
from benchmark_g1g4 import fail_999_negative


def fixture():
    reg = dict(schema=SCHEMA, modes=list(MODES), boxes=list(BOXES), branch_order=list(BRANCHES),
               sample_ids=list(range(270)), temperature_order=["cold"]*10+["warm"]*260,
               iterations_per_case=270, cold_per_case=10, warm_per_case=260,
               p95_definition="sorted[int(0.95*n)-1]", budgets=copy.deepcopy(BUDGETS),
               release_evidence_eligible=False, protocol_stub=True)
    for key in ("candidate_sha256", "benchmark_sha256", "loader_sha256", "gate_sha256", "fixture_helper_sha256",
                "legacy_verifier_sha256", "make_boxes_function_sha256"):
        reg[key] = "a"*64
    rows = []
    for mode in MODES:
        for box in BOXES:
            for i in range(270):
                row = dict(mode=mode, box=box, sample_id=i, frame=32+4*i,
                           temperature="cold" if i < 10 else "warm", branches={})
                for label in BRANCHES:
                    row["branches"][label] = dict(stage_ns=dict.fromkeys(STAGES, 100_000),
                        stage_boundaries_ns=[1+j*100_000 for j in range(6)], total_ns=500_000,
                        eyes_r4_ns=200_000, scene_constructed=mode == "opening_scene")
                rows.append(row)
    return reg, rows


def reject(mutator):
    reg, rows = fixture()
    mutator(reg, rows)
    try:
        evaluate(reg, rows)
    except ValueError:
        return True
    return False


def change_stage(row, stage, ns):
    for value in row["branches"].values():
        value["stage_ns"][stage] = ns
        values = [1]
        for name in STAGES:
            values.append(values[-1]+value["stage_ns"][name])
        value["stage_boundaries_ns"] = values
        value["total_ns"] = values[-1]-1
        value["eyes_r4_ns"] = value["stage_ns"]["evidence_ui"]+value["stage_ns"]["state_and_cycles"]


def run():
    checks = []
    def record(name, value):
        checks.append(dict(name=name, passed=bool(value)))
    reg, rows = fixture()
    good = evaluate(reg, rows)
    record("valid_complete_1080_pairs_scoped_only", good["decision"] == "PASS_SCOPED" and
           good["paired_branch_timings"] == 2160 and good["release_evidence_eligible"] is False)
    record("999ms_consistent_raw_evidence_fails_actual_gate", fail_999_negative(reg, rows)["passed"])
    record("missing_duplicate_reordered_rows_rejected", all([
        reject(lambda r,x:x.pop()), reject(lambda r,x:x.__setitem__(1, copy.deepcopy(x[0]))),
        reject(lambda r,x:x.reverse())]))
    record("cold_warm_reclassification_rejected", reject(lambda r,x:x[10].__setitem__("temperature", "cold")))
    record("boolean_sample_id_rejected", reject(lambda r,x:x[0].__setitem__("sample_id", False)))
    record("missing_paired_branch_rejected", reject(lambda r,x:x[10]["branches"].pop(BRANCHES[0])))
    record("missing_stage_rejected", reject(lambda r,x:x[10]["branches"][BRANCHES[0]]["stage_ns"].pop("scene")))
    record("boolean_nan_negative_duration_rejected", all(reject(
        lambda r,x,bad=bad:x[10]["branches"][BRANCHES[0]]["stage_ns"].__setitem__("scene",bad))
        for bad in (True, float("nan"), float("inf"), -1, 1.5)))
    record("arithmetic_forgery_rejected", all([
        reject(lambda r,x:x[10]["branches"][BRANCHES[0]].__setitem__("total_ns", 1)),
        reject(lambda r,x:x[10]["branches"][BRANCHES[0]].__setitem__("eyes_r4_ns", 1)),
        reject(lambda r,x:x[10]["branches"][BRANCHES[0]]["stage_boundaries_ns"].__setitem__(2, 1))]))
    record("Scene_mode_rejected", reject(lambda r,x:x[-1]["branches"][BRANCHES[0]].__setitem__("scene_constructed", True)))
    record("budget_quantile_and_scope_drift_rejected", all([
        reject(lambda r,x:r["budgets"].__setitem__("eyes_r4_p95_ms_lt", 1000)),
        reject(lambda r,x:r.__setitem__("p95_definition", "median")),
        reject(lambda r,x:r.__setitem__("release_evidence_eligible", True)),
        reject(lambda r,x:r.__setitem__("candidate_sha256", "unverified"))]))
    reg, rows = fixture()
    for row in rows:
        if row["temperature"] == "warm":
            change_stage(row, "evidence_ui", 900_000)
    strict = evaluate(reg, rows)
    record("strict_equality_0_9ms_fails", all(not c["passed"] for c in strict["checks"] if c["metric"] == "evidence_ui"))
    reg, rows = fixture()
    for row in rows:
        if row["temperature"] == "warm":
            change_stage(row, "state_and_cycles", 1_900_000)
    strict = evaluate(reg, rows)
    record("strict_equality_2ms_fails", all(not c["passed"] for c in strict["checks"] if c["metric"] == "eyes_r4"))
    record("original_order_statistic_p95_retained", statistics(list(range(260)))["p95_ms"] == 246/1e6)
    # p95(sum) is measured per sample; it must not be formed by adding stage p95s.
    reg, rows = fixture()
    for row in rows:
        if row["temperature"] == "warm":
            change_stage(row, "evidence_ui", 800_000 if row["sample_id"] % 2 else 100_000)
            change_stage(row, "state_and_cycles", 100_000 if row["sample_id"] % 2 else 800_000)
    warm = evaluate(reg, rows)["profiles"][MODES[0]][BOXES[0]][BRANCHES[1]]["warm"]
    record("p95_of_sample_sum_not_sum_of_p95s", warm["eyes_r4"]["p95_ms"] == .9 and
           warm["stages"]["evidence_ui"]["p95_ms"]+warm["stages"]["state_and_cycles"]["p95_ms"] == 1.6)
    return dict(test_sha256=sha(Path(__file__).read_bytes()), gate_sha256=sha((Path(__file__).resolve().parents[1]/"performance_gate.py").read_bytes()),
                scope="synthetic validator unit evidence, not measured performance", checks=checks,
                passed=sum(c["passed"] for c in checks), total=len(checks), optimization=sys.flags.optimize)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(result["passed"] != result["total"])
