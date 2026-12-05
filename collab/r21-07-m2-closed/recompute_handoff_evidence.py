"""Recompute admitted R21-07 evidence without opening unadmitted frame bytes."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import re
import statistics
import zipfile

PACKAGE = pathlib.Path(__file__).resolve().parent
ROOT = PACKAGE / "evidence"
ARCHIVE = None
HANDOFF = PACKAGE / "handoff"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_json(name):
    return json.loads((HANDOFF / name).read_text(encoding="utf-8"))


def stats(values):
    values = sorted(values)
    return {"samples": len(values), "p50_ms": statistics.median(values),
            "p95_ms": values[math.ceil(.95 * len(values)) - 1], "max_ms": max(values)}


class DirectoryArchive:
    """Read only the supplied, positively admitted extracted handoff tree."""
    def __init__(self, path): self.path = path
    def __enter__(self): return self
    def __exit__(self, *exc): return False
    def namelist(self): return [str(p.relative_to(self.path)).replace("\\", "/") for p in self.path.rglob("*") if p.is_file()]
    def read(self, name): return (self.path / name).read_bytes()


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = read_json("m2/admission-gate-manifest.json")
    summary = read_json("m2/snapshots68.json")
    mapping = read_json("source-mapping.json")
    pins = read_json("sha256-manifest.json")
    require(manifest["ok"] and manifest["snapshots"]["admission_ok"], "admission not open")
    require(not manifest["snapshots"]["blocked_samples"], "blocked metadata present")
    require(summary["manifest_sha256"] == sha256((HANDOFF / "m2/admission-gate-manifest.json").read_bytes()), "manifest binding")
    candidates = {v["candidate_id"]: v for v in manifest["snapshots"]["candidates"]}
    rows = {v["asset_id"]: v for v in summary["rows"]}
    sources = {v["asset_id"]: v for v in mapping["frames"]}
    approved = set(summary["approved_asset_ids"])
    require(len(candidates) == len(rows) == len(sources) == len(approved) == 68, "68 unique identities")
    require(set(candidates) == set(rows) == set(sources) == approved, "identity sets differ")
    banned = re.compile(r"wild_holdout_primary|replicated_holdout|(?:^|[/_:@\\])s(?:2[4-9]|30)(?:$|[/_:@\\])|pulse", re.I)
    expected_paths = set()
    frame_results = []
    for asset_id in sorted(approved):
        c, r, s = candidates[asset_id], rows[asset_id], sources[asset_id]
        require(c["admit"] and not c["flags"] and r["admission_verified"], f"not admitted: {asset_id}")
        require(c["canonical_split"] in {"replicated_dev", "wild_stress"}, f"unexpected split: {asset_id}")
        require(c["canonical_split"] == r["canonical_split"], f"split mismatch: {asset_id}")
        require(c["frame_rel"] == r["relative_path"], f"relative path mismatch: {asset_id}")
        require(not banned.search(json.dumps([asset_id, c["game_id"], c["frame_rel"], c["canonical_split"], s["archive_path"]])), f"sealed identity: {asset_id}")
        archive_path = s["archive_path"]
        require(archive_path == f"snapshots/{asset_id}/F_curr.jpg", f"path mismatch: {asset_id}")
        require(not pathlib.PurePosixPath(archive_path).is_absolute() and ".." not in pathlib.PurePosixPath(archive_path).parts, f"unsafe path: {asset_id}")
        require(s["sha256"] == r["sha256"] == pins[archive_path], f"frame pins mismatch: {asset_id}")
        expected_paths.add(archive_path)
        frame_results.append({"asset_id": asset_id, "archive_path": archive_path, "sha256": s["sha256"],
                              "canonical_split": c["canonical_split"], "admission_verified": True})
    # All frame identities are positively admitted before any frame bytes are read.
    with zipfile.ZipFile(ARCHIVE) if ARCHIVE else DirectoryArchive(HANDOFF) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "duplicate ZIP members")
        require({n for n in names if n.startswith("snapshots/")} == expected_paths, "unexpected ZIP frame")
        require(set(names) == set(pins) | {"sha256-manifest.json"}, "unmanifested ZIP member")
        verified_files = []
        for name in names:
            data = archive.read(name)
            if name in pins:
                require(sha256(data) == pins[name], f"hash mismatch: {name}")
                verified_files.append(name)
            if name in expected_paths:
                path = HANDOFF / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if ARCHIVE:
                    path.write_bytes(data)
    m1_trace = read_json("m1/rtc.trace.json")
    m1 = read_json("m1/rtc.json")
    receipt = read_json("m1/receipt.json")
    require(receipt["trace_sha256"] == pins["m1/rtc.trace.json"], "M1 trace binding")
    timings = m1_trace["timings"]
    frames = [r["frame"] for r in timings]
    require(frames == list(range(4, m1["frames"], 4)), "M1 frame grid")
    m1_stats = stats([(r["agent"][1] - r["agent"][0]) * 1000 for r in timings])
    for k in ["p50_ms", "p95_ms", "max_ms"]:
        require(abs(m1_stats[k] - receipt[k]) < 1e-10, f"M1 {k}")
    m1_stats.update({"eligible": (m1["frames"] - 1) // 4, "missed": sum(r["gap"] for r in timings),
                     "accepted_non_skip": sum(r["tool"] != "skip" and r["ok"] for r in timings),
                     "nonterminal_non_skip": sum(r["tool"] != "skip" and r["ok"] and r["effective"] < m1["frames"] for r in timings),
                     "scope": "historical 240-frame CPU functional validation; 350 ms actor mock; no Coach; no score reader",
                     "candidate_notebook_sha256": receipt["candidate_notebook_sha256"],
                     "agent_sha256": receipt["agent_sha256"], "commit_sha": None,
                     "requires_new_frozen_sha_m1_recheck": True})
    require(m1_stats["missed"] == receipt["missed"] == m1["missed_grids"] == 0, "M1 missed")
    require(m1_stats["eligible"] == receipt["eligible"] == m1["eligible_grids"] == 59, "M1 eligible")
    pair = read_json("m3/pair.json")
    prior_verified = read_json("m3/m3-verified.json")
    require(prior_verified["archive_pair_sha256"] == pins["m3/pair.json"], "M3 pair hash")
    m3 = {"scope": prior_verified["scope"], "rows": {}, "requires_new_frozen_sha_g4": True}
    for arm in ["baseline", "rtc"]:
        data = read_json(f"m3/{arm}.json")
        trace = read_json(f"m3/{arm}.trace.json")
        timings = trace["timings"]
        frames = [r["frame"] for r in timings]
        require(frames == sorted(set(frames)) and all(f % 4 == 0 for f in frames), "M3 unique aligned frames")
        eligible = (data["frames"] - 1) // 4
        gap_sum = sum(r["gap"] for r in timings)
        inferred_gaps = sum((b - a) // 4 - 1 for a, b in zip([0] + frames, frames))
        terminal_gap = (data["frames"] - 4 - frames[-1]) // 4
        require(gap_sum == inferred_gaps, f"M3 {arm} gap derivation")
        require(gap_sum + terminal_gap == eligible - len(timings) == data["missed_grids"], f"M3 {arm} missed")
        require(all(pair["arms"][arm][k] == v for k, v in data.items()), f"M3 {arm} pair summary")
        for filename, digest in prior_verified["rows"][arm]["sha256"].items():
            require(pins[f"m3/{filename}"] == digest, f"M3 {filename} pin")
        m3["rows"][arm] = {"frames": data["frames"], "eligible_grids": eligible, "measured_rows": len(timings),
                            "gap_sum": gap_sum, "inferred_gap_sum": inferred_gaps, "terminal_gap": terminal_gap,
                            "missed_grids": gap_sum + terminal_gap, "raw_score_archived_summary": data["raw_score"],
                            "raw_score_source": data["score_source"], "controller_active_grids_archived_summary": data["controller_active_grids"],
                            "agent_sha256": data["agent_sha256"], "tool_counts": dict(collections.Counter(r["tool"] for r in timings)),
                            "coach_calls_summary": data["coach"]["calls"], "coach_events_in_trace": len(trace["events"]["coach"])}
    m3["raw_delta_archived_summary"] = m3["rows"]["rtc"]["raw_score_archived_summary"] - m3["rows"]["baseline"]["raw_score_archived_summary"]
    m3["missed_grid_delta_recomputed"] = m3["rows"]["rtc"]["missed_grids"] - m3["rows"]["baseline"]["missed_grids"]
    m3["limitations"] = ["Raw scores and controller_active_grids lack per-frame derivation in supplied trace; summary consistency and hashes verified only.",
                          "RTC Coach summary counts 83 calls, while events.coach contains 82 events; no last-event record supplied to reconcile this.",
                          "Different historical agent hashes and feature flags; not new-SHA G4 evidence and not official Kaggle ranking evidence."]
    profile = read_json("profile/r21-07-tier-profile.json")
    profile_verified = {}
    for condition, record in profile["conditions"].items():
        raw = record["raw_frames"]
        require(len(raw) == profile["samples_per_condition"], "profile sample count")
        require(all(r["ui_cache_hit"] is False for r in raw), "profile cache hit")
        require(len({r["jpeg_sha256"] for r in raw}) == len(raw), "profile unique frames")
        profile_verified[condition] = {"cache_hits": 0, "unique_jpegs": len(raw), "stages": {}}
        for stage in ["evidence_ui", "ui_candidates", "resample", "hash", "ledger"]:
            field = "stage_ms" if stage == "evidence_ui" else "evidence_ui_breakdown_ms"
            values = [r[field][stage] for r in raw]
            measured = stats(values)
            declared = profile["aggregate_stage_p50_p95_ms"][f"{condition}.{field}.{stage}"]
            require(all(abs(measured[k] - declared[k]) <= .000051 for k in ["p50_ms", "p95_ms"]), f"profile {condition} {stage}")
            profile_verified[condition]["stages"][stage] = measured
    plan = read_json("m5/dependencies-plan.json")
    require(plan["status"] == "offline_plan_only", "M5 plan scope")
    require(plan["six_flags_required"] == {"GGA_RTC_PREFETCH": "1", "GGA_RTC_OPEN_HOLD_FIX": "1", "GGA_BORROWED_EYES_CTL": "1", "GGA_EYES_R4": "1", "GGA_DEFEAT_MODAL_HANDOFF": "0", "GGA_CONTROLLER_AUDIT": "1"}, "M5 flags")
    require(plan["deployment"]["lane"] == "r21-07" and plan["deployment"]["runner_argv"][-1] == "r21-07", "M5 lane")
    require("upstream" not in plan["deployment"]["allowed_shared_symlinks"], "M5 upstream route")
    require(set(plan["authorized_game_asset_paths_only"]) - {"note"} == set(plan["episode"]["games_in_order"]), "M5 game allowlist")
    output = {
        "schema": "gga.r21-07.independent_handoff_recomputation.v1",
        "archive_sha256": sha256(ARCHIVE.read_bytes()) if ARCHIVE else None,
        "original_ingest_archive_sha256": "6e3105d9e46ce351fc50fe1e7b54b05fc3be5c760556f37e8baf31701054433a", "hash_verified_member_count": len(verified_files),
        "sealed_frame_reads": 0, "admission": {"manifest_sha256": summary["manifest_sha256"], "games": 34, "frames": 68,
             "splits": dict(collections.Counter(v["canonical_split"] for v in frame_results)), "rows": frame_results},
        "m1": m1_stats, "m3": m3,
        "profile": {"decision": profile["decision"], "samples_per_condition": profile["samples_per_condition"],
           "warmup_per_condition": profile["warmup_per_condition"], "raw_recomputed": profile_verified,
           "limitations": profile["limitations"], "does_not_match_prompt_2_13_and_3_02_ms": True},
        "m5": {"status": "offline_plan_consistency_verified_only", "base_repo": plan["base_repo"],
               "six_flags_required": plan["six_flags_required"], "deployment": plan["deployment"],
               "missing_release_evidence": plan["release_blocked_until"],
               "external_trusted_runner_bytes_not_in_attachment": list(plan["trusted_runner_bytes"]),
               "routes_started": 0, "gpu_colab_kaggle_operations": 0},
        "limitations": ["Admission inventory CSV and per-frame pack.json are referenced by hashes but not present in the attachment; this audit binds to the supplied approved manifest.",
                        "M1 uses notebook/agent SHA256 identities; no exact Git commit SHA is supplied for those historical bytes.",
                        "All new-SHA M1/G4 performance and deployment receipts remain pending."]}
    (ROOT / "evidence_audit.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verified_files": len(verified_files), "admitted_frames_extracted": 68, "m1": m1_stats,
                      "m3_missed_delta": m3["missed_grid_delta_recomputed"], "m3_raw_delta": m3["raw_delta_archived_summary"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=pathlib.Path, default=HANDOFF)
    parser.add_argument("--archive", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, default=ROOT)
    args = parser.parse_args()
    HANDOFF, ARCHIVE, ROOT = args.handoff, args.archive, args.out
    main()
