"""CPU evidence validation against separate, frozen registration metadata.

Read-only: no assets, browser, model, GPU or B run is started. This checks schema,
identity and arithmetic; independent review must still verify actual collection.
Synthetic parser fixtures can never authorize release.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path

from source_audit import check_identity
from asset_admission import _check_metadata

REQUIRED_ENV = {
    "GGA_RTC_PREFETCH": "1", "GGA_RTC_OPEN_HOLD_FIX": "1",
    "GGA_BORROWED_EYES_CTL": "1", "GGA_EYES_R4": "1",
    "GGA_DEFEAT_MODAL_HANDOFF": "0", "GGA_CONTROLLER_AUDIT": "1",
}
GRID_FRAMES = list(range(4, 240, 4))
COMPONENTS = ("candidate", "runner", "dependency_closure", "archive", "development_admission", "b_plan")
HASH = re.compile(r"[0-9a-f]{64}\Z")
COMMIT = re.compile(r"[0-9a-f]{40}\Z")


def require(condition, message):
    # Runtime gate checks must survive python -O.
    if not condition:
        raise ValueError(message)


def digest_string(value):
    return isinstance(value, str) and HASH.fullmatch(value) is not None


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def percentile(values, p):
    """Historical build_beta.py/RTC linear interpolation convention."""
    require(bool(values) and all(finite_number(v) for v in values), "finite nonnegative raw timing values required")
    require(type(p) in (int, float) and math.isfinite(p) and 0 <= p <= 1, "invalid quantile")
    values = sorted(values)
    rank = p * (len(values) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] * (1 - (rank - lo)) + values[hi] * (rank - lo)


def paired_p95(values):
    """Exact verify_r4.py:stats_ms convention; never substitute interpolation."""
    require(bool(values) and all(finite_number(v) for v in values), "finite raw paired timings required")
    return sorted(values)[max(0, int(.95 * len(values)) - 1)]


def validate(packet, candidate_sha, registration=None):
    gates = []

    def reg():
        require(isinstance(registration, dict) and registration is not packet, "separate independent preregistration required")
        require(registration.get("purpose") in {"release_preregistration", "synthetic_schema_test"}, "registration purpose missing")
        require(isinstance(registration.get("registrar"), str) and registration["registrar"].strip(), "registration provenance missing")
        require(digest_string(candidate_sha) and registration.get("candidate_sha256") == candidate_sha, "registration candidate mismatch")
        return registration

    def digest(value, registered, label):
        require(digest_string(value) and digest_string(registered) and value == registered, label + " is missing, malformed, or unregistered")

    def gate(name, operation):
        try:
            gates.append({"gate": name, "status": "PASS", "detail": operation()})
        except (AssertionError, KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError) as error:
            gates.append({"gate": name, "status": "BLOCK", "reason": str(error) or "required condition failed"})

    def identity():
        r = reg()
        require(packet["candidate_sha256"] == candidate_sha, "evidence candidate mismatch")
        require(packet["candidate_origin"] in {"frozen_R21_delivery", "independent_R21_review_build"}, "unknown candidate origin")
        require(isinstance(packet["commit"], str) and COMMIT.fullmatch(packet["commit"]) is not None and packet["commit"] == r["commit"], "Git commit missing or mismatched")
        require(packet["environment"] == REQUIRED_ENV, "acceptance environment mismatch")
        require(type(packet["coach_think"]) is int and packet["coach_think"] == 2000, "COACH_THINK overridden")
        require(type(packet["c3"]) is int and packet["c3"] == 0, "C3 must remain zero")
        digest(packet["runner_sha256"], r["runner_sha256"], "runner identity")
        require(packet.get("registered_runner_sha256", r["runner_sha256"]) == r["runner_sha256"], "self-reported registration contradiction")
        return {"candidate_sha256": candidate_sha, "registration_purpose": r["purpose"]}

    def behavior():
        r = reg()
        rows = packet["behavior14"]
        require(isinstance(rows, list) and len(rows) == 14 and all(type(x["id"]) is int for x in rows) and {x["id"] for x in rows} == set(range(1, 15)), "fourteen unique integer matrix IDs required")
        digest(packet["behavior_test_sha256"], r["behavior_test_sha256"], "behavior suite")
        require(all(x["candidate_sha256"] == candidate_sha for x in rows), "behavior candidate mismatch")
        require(all(x["passed"] is True and x["real_entry"] is True and type(x["assertion_count"]) is int and x["assertion_count"] > 0 for x in rows), "failed behavior or non-entry/string-only assertions")
        return {"passed": 14, "total": 14}

    def paired():
        r = reg()
        data = packet["paired_path"]
        require(data["measurement_scope"] == "complete_perception_paired_path", "partial/helper timing insufficient")
        require(data["candidate_sha256"] == candidate_sha, "paired candidate mismatch")
        digest(data["fixture_sha256"], r["paired_fixture_sha256"], "paired fixture")
        require(type(data["seed"]) is int and data["seed"] == 7, "paired seed must remain seven")
        require(data["p95_method"] == "verify_r4_order_statistic", "paired percentile convention changed")
        results = {}
        for name in ("small", "worst"):
            profile = data["profiles"][name]
            samples = profile["raw_samples"]
            require(isinstance(samples, list) and len(samples) == 270, name + " requires 270 original samples")
            require(type(profile["registered_sample_count"]) is int and profile["registered_sample_count"] == 270 and type(profile["registered_warm_count"]) is int and profile["registered_warm_count"] == 260, "paired denominator changed")
            require(all(type(x["sample_id"]) is int for x in samples) and [x["sample_id"] for x in samples] == list(range(270)), "paired samples deleted, duplicated or reordered")
            require([x["temperature"] for x in samples] == ["cold"] * 10 + ["warm"] * 260, "warm/cold schedule changed")
            workload = r["paired_workload_sha256"][name]
            digest(profile["registered_workload_sha256"], workload, "paired workload")
            for sample in samples:
                digest(sample["workload_sha256"], workload, "candidate sample workload")
                digest(sample["baseline_workload_sha256"], workload, "baseline sample workload")
                require(sample["both_branches_executed"] is True, "incomplete pair")
                require(finite_number(sample["total_ms"]) and finite_number(sample["baseline_ms"]), "invalid paired raw timing")
            value = paired_p95([x["total_ms"] for x in samples[10:]])
            require(value < 2.0, f"{name} warm p95={value:.9f}ms must be strictly below 2.0ms")
            results[name] = {"warm_p95_ms": value, "warm_count": 260, "cold_count": 10, "all_count": 270, "p95_method": "sorted[int(0.95*n)-1]"}
        return results

    def rtc():
        r = reg()
        data = packet["rtc59"]
        require(data["candidate_sha256"] == candidate_sha, "RTC candidate mismatch")
        digest(data["fixture_sha256"], r["rtc_fixture_sha256"], "RTC fixture")
        require(type(data["injected_actor_latency_ms"]) is int and data["injected_actor_latency_ms"] == 350, "fixed 350ms Actor injection required")
        require(type(data["seed"]) is int and data["seed"] == 42 and data["coach_enabled"] is False, "RTC seed/Coach configuration changed")
        require(data["measurement_scope"] == "Agent.step", "RTC timer must surround actual Agent.step")
        require(data["registered_nonterminal_grid_frames"] == GRID_FRAMES, "original RTC schedule is frames 4..236 at cadence four")
        rows = data["rows"]
        require(isinstance(rows, list) and len(rows) == 59 and all(type(x["frame"]) is int for x in rows) and [x["frame"] for x in rows] == GRID_FRAMES, "missing, extra, reordered or duplicate RTC grid")
        require(all(x["state"] in {"called", "missed"} for x in rows), "unknown grid state")
        require(all(type(x["active_program_coverage"]) is bool for x in rows), "active coverage must be separate")
        called = [x for x in rows if x["state"] == "called"]
        missed = [x for x in rows if x["state"] == "missed"]
        require(all(x.get("agent_step_ms") is None and x.get("action_tool") is None for x in missed), "missed grid has fabricated timing/action")
        require(all(isinstance(x["action_tool"], str) and x["action_tool"] for x in called), "called grid action missing")
        values = [x["agent_step_ms"] for x in called]
        p50, p95 = percentile(values, .5), percentile(values, .95)
        require(p50 < 45 and p95 < 85 and len(missed) <= 3, f"RTC p50={p50:.6f}, p95={p95:.6f}, missed={len(missed)}/59")
        return {"p50_ms": p50, "p95_ms": p95, "missed": len(missed), "denominator": 59, "latency_sample_count": len(called), "explicit_skip": sum(x["action_tool"] == "skip" for x in called), "active_coverage": sum(x["active_program_coverage"] for x in rows)}

    def snapshots():
        r = reg()
        data = packet["snapshots68"]
        require(data["candidate_sha256"] == candidate_sha, "snapshot candidate mismatch")
        digest(data["manifest_sha256"], r["development_manifest_sha256"], "development manifest")
        rows, approval_rows = data["rows"], r["approved_assets"]
        require(isinstance(rows, list) and isinstance(approval_rows, list) and len(rows) == len(approval_rows) == 68, "exact frozen 68 and independent approval records required")
        require(len({x["asset_id"] for x in rows}) == 68 and len({x["asset_id"] for x in approval_rows}) == 68, "duplicate snapshot or approval")
        approved = {x["asset_id"]: x for x in approval_rows}
        require({x["asset_id"] for x in rows} == set(approved) and len(data["approved_asset_ids"]) == 68 and set(data["approved_asset_ids"]) == set(approved), "snapshot outside frozen independent admission list")
        for row in rows:
            approval = approved[row["asset_id"]]
            _check_metadata(row)
            _check_metadata(approval)
            for key in ("asset_id", "source", "resolved_path", "sha256", "approval_ref", "mechanism"):
                require(isinstance(row[key], str) and bool(row[key]) and row[key] == approval[key], "snapshot source/path/hash/mechanism differs from approval")
            require(row["admission_verified"] is True, "unverified snapshot admission")
            require(type(row["candidate_count"]) is int and 0 <= row["candidate_count"] <= 14, "invalid candidate count")
            require(digest_string(row["sha256"]), "asset hash missing or malformed")
            mechanism = re.sub(r"[-_\s]+", "", unicodedata.normalize("NFKC", row["mechanism"]).lower())
            require(mechanism != "match3" or row["source"] == "synthetic_batch2:S37_prism_match3", "unadmitted Match-3 source")
        zero = sum(x["candidate_count"] == 0 for x in rows)
        require(zero <= 5, f"zero candidates {zero}/68 exceeds five")
        return {"zero_candidates": zero, "total": 68, "approval_records_bound": 68}

    def closure():
        r = reg()
        for key in COMPONENTS:
            obj = packet["no_route_and_admission"][key]
            require(obj["independently_reviewed"] is True and obj["passed"] is True, key + " lacks independent passing review")
            digest(obj["evidence_sha256"], r["review_evidence_sha256"][key], key + " review evidence")
        return {"reviewed_components": 6}

    for name, operation in (("frozen_identity_and_environment", identity), ("behavior14", behavior), ("paired_path", paired), ("rtc59", rtc), ("snapshots68", snapshots), ("no_route_and_admission", closure)):
        gate(name, operation)
    passed = all(x["status"] == "PASS" for x in gates)
    synthetic = isinstance(registration, dict) and registration.get("purpose") == "synthetic_schema_test"
    return {"decision": "PASS" if passed and not synthetic else "BLOCK", "schema_validation": "PASS" if passed else "BLOCK", "synthetic_fixture": synthetic, "candidate_sha256": candidate_sha, "scope": "CPU evidence schema/arithmetic validation only; no B authorization", "gate_results": gates, "limitation": "Separate registration and matching hashes do not prove truthful collection; independent runner/source/provenance review remains required. Synthetic schema tests never authorize release."}


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result
    def invalid(value):
        raise ValueError("nonfinite JSON constant")
    body = path.read_bytes()
    result = json.loads(body, object_pairs_hook=pairs, parse_constant=invalid)
    require(isinstance(result, dict), "top-level JSON object required")
    return result, hashlib.sha256(body).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("notebook", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("--registration", type=Path, help="separate independently frozen registration")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    try:
        manifest, _ = read_json(args.manifest)
        check_identity(args.notebook, manifest)
        evidence, evidence_sha = read_json(args.evidence)
        registration, registration_sha = None, None
        if args.registration is not None:
            require(args.registration.resolve() != args.evidence.resolve(), "registration cannot be the evidence file itself")
            registration, registration_sha = read_json(args.registration)
        result = validate(evidence, manifest["candidate_sha256"], registration)
        result.update(evidence_file_sha256=evidence_sha, registration_file_sha256=registration_sha)
    except (OSError, KeyError, TypeError, ValueError) as error:
        result = {"decision": "BLOCK", "scope": "input identity/format preflight", "reason": str(error)}
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text)
    raise SystemExit(result["decision"] != "PASS")
