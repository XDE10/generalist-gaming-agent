"""Fail-closed G1-G4 supplemental timing checks, independent of the legacy gate.

This recomputes budgets from all registered raw samples. A PASS applies only to
these synthetic CPU boundaries; it never authorizes production/B execution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

SCHEMA = "r21-g1g4-performance-v1"
MODES = ("opening_scene", "gameplay_scene_skipped")
BOXES = ("small", "worst")
BRANCHES = ("without_cycle_calls", "with_cycle_calls")
STAGES = ("scene", "decode_motion_small", "crop_view_tracker", "evidence_ui", "state_and_cycles")
BUDGETS = {"eyes_r4_p95_ms_lt": 2.0, "full_small_p95_ms_lt": 10.0,
           "full_worst_p95_ms_lt": 45.0, "evidence_ui_p95_ms_lt": .9,
           "crop_view_tracker_p95_ms_lt": 18.0, "decode_motion_small_p95_ms_lt": 12.0}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def statistics(values):
    require(bool(values), "empty timing series")
    require(all(type(x) is int and x >= 0 for x in values), "timing must be nonnegative integer ns")
    ordered = sorted(values)
    n = len(ordered)
    midpoint = (ordered[n//2] if n % 2 else (ordered[n//2-1] + ordered[n//2])/2)
    return dict(samples=n, p50_ms=midpoint/1e6,
                p95_ms=ordered[max(0, int(.95*n)-1)]/1e6, max_ms=ordered[-1]/1e6)


def validate_registration(reg):
    require(isinstance(reg, dict), "registration object")
    require(reg.get("schema") == SCHEMA, "registration schema")
    for key in ("candidate_sha256", "benchmark_sha256", "loader_sha256", "gate_sha256", "fixture_helper_sha256",
                "legacy_verifier_sha256", "make_boxes_function_sha256"):
        require(isinstance(reg.get(key), str) and re.fullmatch(r"[0-9a-f]{64}", reg[key]), "invalid hash: " + key)
    require(reg.get("modes") == list(MODES) and reg.get("boxes") == list(BOXES), "registered modes/boxes")
    require(reg.get("branch_order") == list(BRANCHES), "registered branch order")
    require(reg.get("sample_ids") == list(range(270)), "registered sample IDs")
    require(reg.get("temperature_order") == ["cold"]*10 + ["warm"]*260, "registered temperatures")
    require(reg.get("iterations_per_case") == 270 and reg.get("cold_per_case") == 10
            and reg.get("warm_per_case") == 260, "registered sample counts")
    require(reg.get("budgets") == BUDGETS, "budget drift")
    require(reg.get("p95_definition") == "sorted[int(0.95*n)-1]", "quantile drift")
    require(reg.get("release_evidence_eligible") is False and reg.get("protocol_stub") is True,
            "supplemental scope must remain explicit")


def evaluate(reg, rows):
    validate_registration(reg)
    require(isinstance(rows, list) and len(rows) == len(MODES)*len(BOXES)*270, "incomplete raw denominator")
    profiles, checks = {}, []
    index = 0
    for mode in MODES:
        profiles[mode] = {}
        for box in BOXES:
            group = rows[index:index+270]
            for i, row in enumerate(group):
                require(isinstance(row, dict) and type(row.get("sample_id")) is int
                        and type(row.get("frame")) is int, "raw row/frame/sample ID types")
                require((row.get("mode"), row.get("box"), row.get("sample_id"), row.get("frame"), row.get("temperature"))
                        == (mode, box, i, 32+4*i, "cold" if i < 10 else "warm"), "sample identity/order/temperature")
                branches = row.get("branches")
                require(isinstance(branches, dict) and list(branches) == list(BRANCHES), "paired branches missing/reordered")
                for label in BRANCHES:
                    value = branches[label]
                    require(isinstance(value, dict), "raw branch object")
                    stages = value.get("stage_ns")
                    boundaries = value.get("stage_boundaries_ns")
                    require(isinstance(stages, dict) and list(stages) == list(STAGES), "stage coverage/order")
                    require(all(type(x) is int and x >= 0 for x in stages.values()), "stage ns type/range")
                    require(isinstance(boundaries, list) and len(boundaries) == 6 and
                            all(type(x) is int and x > 0 for x in boundaries), "clock boundaries")
                    require(all(boundaries[j+1]-boundaries[j] == stages[s] for j, s in enumerate(STAGES)),
                            "stage boundary arithmetic")
                    total = value.get("total_ns")
                    require(type(total) is int and total > 0 and total == sum(stages.values())
                            == boundaries[-1]-boundaries[0], "full-boundary arithmetic")
                    require(value.get("eyes_r4_ns") == stages["evidence_ui"]+stages["state_and_cycles"]
                            and type(value.get("eyes_r4_ns")) is int, "Eyes boundary arithmetic")
                    require(value.get("scene_constructed") is (mode == "opening_scene"), "Scene mode mismatch")
            index += 270
            result = profiles[mode][box] = {}
            for label in BRANCHES:
                result[label] = {}
                for temperature in ("cold", "warm"):
                    values = [r["branches"][label] for r in group if r["temperature"] == temperature]
                    result[label][temperature] = dict(
                        full=statistics([v["total_ns"] for v in values]),
                        eyes_r4=statistics([v["eyes_r4_ns"] for v in values]),
                        stages={s: statistics([v["stage_ns"][s] for v in values]) for s in STAGES})
                warm = result[label]["warm"]
                metrics = [("eyes_r4", warm["eyes_r4"]["p95_ms"], BUDGETS["eyes_r4_p95_ms_lt"]),
                           ("full", warm["full"]["p95_ms"], BUDGETS["full_"+box+"_p95_ms_lt"])]
                metrics += [(s, warm["stages"][s]["p95_ms"], BUDGETS[s+"_p95_ms_lt"])
                            for s in ("evidence_ui", "crop_view_tracker", "decode_motion_small")]
                checks += [dict(mode=mode, box=box, branch=label, metric=metric, p95_ms=value,
                                strict_limit_ms=limit, passed=value < limit) for metric, value, limit in metrics]
                result[label]["historical_full_under_2ms"] = warm["full"]["p95_ms"] < 2.0
    return dict(schema=SCHEMA, candidate_sha256=reg["candidate_sha256"],
                decision="PASS_SCOPED" if all(c["passed"] for c in checks) else "FAIL_SCOPED",
                release_evidence_eligible=False, sample_count=len(rows), paired_branch_timings=2*len(rows),
                profiles=profiles, checks=checks,
                formal_gate_decision="UNVERIFIED: synthetic protocol and component calls do not close production/B gates",
                historical_threshold_note="Historical full-boundary 2ms is reported separately; no silent redefinition or waiver.")


def validate_files(directory, candidate=None):
    root = Path(directory)
    reg_bytes = (root/"registration.json").read_bytes()
    raw_bytes = (root/"raw_samples.json").read_bytes()
    reg = json.loads(reg_bytes)
    entry = Path(candidate) if candidate else root/"entry-under-test.ipynb"
    require(sha(entry.read_bytes()) == reg.get("candidate_sha256"), "candidate bytes drift")
    require(sha(Path(__file__).read_bytes()) == reg.get("gate_sha256"), "gate bytes drift")
    require(sha(Path(__file__).with_name("benchmark_g1g4.py").read_bytes()) == reg.get("benchmark_sha256"), "benchmark bytes drift")
    require(sha(Path(__file__).with_name("benchmark_full_perception.py").read_bytes()) == reg.get("fixture_helper_sha256"), "fixture helper bytes drift")
    require(sha((Path(__file__).parent/"tests/runtime_loader.py").read_bytes()) == reg.get("loader_sha256"), "loader bytes drift")
    result = evaluate(reg, json.loads(raw_bytes))
    result.update(registration_sha256=sha(reg_bytes), raw_samples_sha256=sha(raw_bytes))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate_files(args.directory, args.candidate)
    body = json.dumps(result, indent=2)+"\n"
    if args.output:
        args.output.write_text(body)
    print(body)
    raise SystemExit(result["decision"] != "PASS_SCOPED")
