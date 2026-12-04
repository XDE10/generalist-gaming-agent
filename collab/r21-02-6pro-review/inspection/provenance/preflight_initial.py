"""CPU release evidence validator. Read-only; cannot launch B, GPU or Kaggle.

This validates a pre-registered evidence schema, not the truth of self-reported
measurements. Every result remains subject to independent runner/source review.
Missing evidence fails closed. This review ships no passing release packet.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from source_audit import check_identity
from asset_admission import reject_sealed

REQUIRED_ENV = {
    "GGA_RTC_PREFETCH": "1", "GGA_RTC_OPEN_HOLD_FIX": "1",
    "GGA_BORROWED_EYES_CTL": "1", "GGA_EYES_R4": "1",
    "GGA_DEFEAT_MODAL_HANDOFF": "0", "GGA_CONTROLLER_AUDIT": "1",
}


def finite_number(x) -> bool:
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def percentile(values: list[float], p: float) -> float:
    if not values or not all(finite_number(v) for v in values):
        raise ValueError("nonempty finite nonnegative raw timing values required")
    values = sorted(values)
    r = p * (len(values) - 1)
    lo = int(r)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] * (1 - (r - lo)) + values[hi] * (r - lo)


def validate(packet: dict, candidate_sha: str) -> dict:
    gates = []
    def gate(name, operation):
        try:
            detail = operation()
            gates.append({"gate": name, "status": "PASS", "detail": detail})
        except (AssertionError, KeyError, TypeError, ValueError) as e:
            gates.append({"gate": name, "status": "BLOCK", "reason": str(e) or "failed required condition"})

    def identity():
        assert packet["candidate_sha256"] == candidate_sha, "evidence candidate hash mismatch"
        assert packet["candidate_origin"] in {"frozen_R21_delivery", "independent_R21_review_build"}, "candidate origin is not identified"
        assert isinstance(packet["commit"], str) and len(packet["commit"]) == 40, "missing exact commit"
        assert packet["environment"] == REQUIRED_ENV, "acceptance environment mismatch"
        assert packet["coach_think"] == 2000, "COACH_THINK overridden"
        assert packet["c3"] == 0, "C3 must remain zero"
        assert packet["runner_sha256"] == packet["registered_runner_sha256"], "runner differs from preregistration"
        assert len(packet["runner_sha256"]) == 64, "runner identity missing"
        return {"candidate_sha256": candidate_sha}

    def behavior():
        rows = packet["behavior14"]
        assert len(rows) == 14 and {r["id"] for r in rows} == set(range(1, 15)), "all fourteen distinct matrix IDs required"
        assert all(r["candidate_sha256"] == candidate_sha for r in rows), "behavior tests use another candidate"
        assert all(r["passed"] is True and r["real_entry"] is True and r["assertion_count"] > 0 for r in rows), "behavior failure or non-entry/string-only coverage"
        return {"passed": 14, "total": 14}

    def paired():
        data = packet["paired_path"]
        assert data["measurement_scope"] == "complete_perception_paired_path", "partial/helper timing is insufficient"
        assert data["candidate_sha256"] == candidate_sha, "timing uses another candidate"
        assert data["fixture_sha256"] == packet["registered_paired_fixture_sha256"], "paired fixture changed"
        results = {}
        for name in ("small", "worst"):
            profile = data["profiles"][name]
            samples = profile["raw_samples"]
            assert len(samples) == profile["registered_sample_count"], "timing samples deleted/added"
            assert samples, "raw samples missing"
            assert len({r["sample_id"] for r in samples}) == len(samples), "duplicate timing sample"
            assert all(r["workload_sha256"] == profile["registered_workload_sha256"] for r in samples), "paired work changed"
            assert all(r["both_branches_executed"] is True for r in samples), "pair is incomplete"
            assert all(r["temperature"] in {"warm", "cold"} for r in samples), "unknown warm/cold classification"
            assert all(finite_number(r["total_ms"]) for r in samples), "invalid raw timing sample"
            warm = [r["total_ms"] for r in samples if r["temperature"] == "warm"]
            assert len(warm) == profile["registered_warm_count"], "warm samples deleted/added"
            value = percentile(warm, .95)
            assert value < 2.0, f"{name} warm p95={value:.9f}ms must be strictly below 2.0ms"
            results[name] = {"warm_p95_ms": value, "warm_count": len(warm), "all_count": len(samples)}
        return results

    def rtc():
        data = packet["rtc59"]
        assert data["candidate_sha256"] == candidate_sha, "RTC uses another candidate"
        assert data["fixture_sha256"] == packet["registered_rtc_fixture_sha256"], "59-grid fixture changed"
        assert data["injected_actor_latency_ms"] == 350, "Actor injection must be 350ms"
        rows = data["rows"]
        expected = data["registered_nonterminal_grid_frames"]
        assert len(expected) == 59 and len(set(expected)) == 59, "registration must have 59 unique grids"
        assert [r["frame"] for r in rows] == expected, "missing, duplicated, reordered or extra grid"
        assert all(r["state"] in {"called", "missed"} for r in rows), "unknown grid state"
        called = [r for r in rows if r["state"] == "called"]
        assert all(type(r["active_program_coverage"]) is bool for r in rows), "active coverage must be separate from missed/skip"
        samples = [r["agent_step_ms"] for r in called]
        p50, p95 = percentile(samples, .50), percentile(samples, .95)
        missed = len(rows) - len(called)
        assert p50 < 45 and p95 < 85 and missed <= 3, f"RTC p50={p50:.6f}, p95={p95:.6f}, missed={missed}/59"
        return {"p50_ms": p50, "p95_ms": p95, "missed": missed, "denominator": 59,
                "explicit_skip": sum(r["action_tool"] == "skip" for r in called),
                "active_coverage": sum(r["active_program_coverage"] for r in rows)}

    def snapshots():
        data = packet["snapshots68"]
        assert data["candidate_sha256"] == candidate_sha, "snapshots use another candidate"
        assert data["manifest_sha256"] == packet["registered_development_manifest_sha256"], "development set changed"
        rows = data["rows"]
        approved = data["approved_asset_ids"]
        assert len(rows) == 68 and len(approved) == 68 and len(set(approved)) == 68, "exact frozen 68 required"
        assert len({r["asset_id"] for r in rows}) == 68, "duplicate frame"
        assert {r["asset_id"] for r in rows} == set(approved), "frame outside frozen admission list"
        for row in rows:
            reject_sealed(row["asset_id"], row["source"], row["resolved_path"])
            assert row["admission_verified"] is True, "unverified provenance"
            assert type(row["candidate_count"]) is int and row["candidate_count"] >= 0, "invalid candidate count"
            assert len(row["sha256"]) == 64, "missing asset hash"
        zero = sum(r["candidate_count"] == 0 for r in rows)
        assert zero <= 5, f"zero candidates {zero}/68 exceeds 5"
        return {"zero_candidates": zero, "total": 68}

    def closure():
        obj = packet["no_route_and_admission"]
        for key in ("candidate", "runner", "dependency_closure", "archive", "development_admission", "b_plan"):
            assert obj[key]["independently_reviewed"] is True, f"{key} not independently reviewed"
            assert obj[key]["passed"] is True, f"{key} blocked"
            assert obj[key]["evidence_sha256"], f"{key} lacks bound evidence"
        return {"reviewed_components": 6}

    for name, operation in [("frozen_identity_and_environment", identity), ("behavior14", behavior),
                             ("paired_path", paired), ("rtc59", rtc), ("snapshots68", snapshots),
                             ("no_route_and_admission", closure)]:
        gate(name, operation)
    return {"decision": "PASS" if all(g["status"] == "PASS" for g in gates) else "BLOCK",
            "candidate_sha256": candidate_sha, "scope": "CPU evidence schema validation only; no execution or B authorization",
            "gate_results": gates,
            "limitation": "Passing self-reported fields is insufficient; independent source/runtime review remains required."}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("notebook", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    check_identity(args.notebook, manifest)
    result = validate(json.loads(args.evidence.read_text()), manifest["candidate_sha256"])
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text)
    raise SystemExit(result["decision"] != "PASS")
