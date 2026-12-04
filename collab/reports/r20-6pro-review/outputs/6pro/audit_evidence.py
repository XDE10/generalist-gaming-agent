#!/usr/bin/env python3
"""Read archived development results only. No model, game, network, or data/ access."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

REPO = "https://github.com/XDE10/generalist-gaming-agent"
PAIR_SHA = "99ec58ab5e00504d3d648e25f71fc3e983f8f3d7"
PUBLIC_SHA = "c85e6d246b0c77b876ef3b5af792d6d982c8abcc"
LONG_SHA = "47a0cd7909cdc48f29b311ef85ebe8904226aa13"
PAIR_DIR = "collab/reports/r19-kaggle-paired"
PUBLIC_DIR = "collab/reports/r19-public-reference"
LONG_DIR = "collab/reports/r16-g4/colab-factor-seven-hours-20261204"
IDENTITY = ("game_id", "seed", "source_sha256", "viewport", "episode_frames", "scoring")
READ_PATHS = set()


def read(path):
    READ_PATHS.add(path)
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(row):
    scoring = row["scoring"]
    if scoring["direction"] != "maximize":
        raise ValueError("This audit's arithmetic is limited to archived maximize rows")
    floor, ref = float(scoring["floor"]), float(scoring["reference"])
    return min(1.0, max(0.0, (float(row["raw_score"]) - floor) / (ref - floor)))


def compare(a, b, keys=IDENTITY):
    missing = [k for k in keys if k not in a or k not in b]
    mismatch = [k for k in keys if k in a and k in b and a[k] != b[k]]
    if mismatch:
        raise ValueError(f"Pair identity mismatch: {mismatch}")
    return {"equal_keys": [k for k in keys if k not in missing], "missing_keys": missing,
            "self_contained_identity_complete": not missing}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    root = args.evidence_root
    result = {"schema": "independent_gga_audit_v1", "execution": {"models_loaded": False,
        "gpu_used": False, "games_run": False, "scope": "archived result arithmetic"},
        "three_game_pairs": [], "long_run_pairs": [], "cross_run_mismatches": []}
    source_files, rows = [], []

    def record(row, cohort, sha, rel, runtime_sha):
        if row.get("ok") is not True or row.get("normalized_score") is None:
            raise ValueError(f"Incomplete scored row: {rel}")
        recalculated = normalize(row)
        if abs(recalculated - float(row["normalized_score"])) > 1e-12:
            raise ValueError(f"Score arithmetic differs: {rel}")
        receipts = row.get("official_action_receipts", {})
        rows.append({"cohort": cohort, "arm": row["arm"], "game_id": row["game_id"],
            "seed": row["seed"], "source_sha256": row["source_sha256"],
            "viewport": json.dumps(row.get("viewport")), "episode_frames": row["episode_frames"],
            "scoring": json.dumps(row["scoring"], sort_keys=True), "raw_score": row["raw_score"],
            "normalized_score": recalculated, "ok": row["ok"], "error": row.get("error"),
            "generation_attempts": row.get("generation_attempts"),
            "mounted": row.get("vlm_policy_v2_mounted"), "dispatched": row.get("vlm_policy_v2_dispatched"),
            "accepted_non_skip": receipts.get("accepted_non_skip"), "accepted_skip": receipts.get("accepted_skip"),
            "refused": receipts.get("refused"), "reported_drops": receipts.get("reported_drops"),
            "runtime_sha": runtime_sha, "archive_sha": sha, "source_url": f"{REPO}/blob/{sha}/{rel}"})

    pair_status = read(root/"pair"/PAIR_DIR/"r19-paired-status.json")
    public_status = read(root/"public"/PUBLIC_DIR/"public-general-status.json")
    for idx in range(3):
        baseline = read(root/"pair"/PAIR_DIR/f"pair-{idx}-baseline.json")
        candidate = read(root/"pair"/PAIR_DIR/f"pair-{idx}-candidate.json")
        public = read(root/"public"/PUBLIC_DIR/f"public-general-{idx}.json")
        same = compare(baseline, candidate)
        public_same = compare(candidate, public)
        for arm, row in (("baseline",baseline),("candidate",candidate)):
            record(row,"three_game",PAIR_SHA,f"{PAIR_DIR}/pair-{idx}-{arm}.json",pair_status["commits"][arm])
        record(public,"three_game",PUBLIC_SHA,f"{PUBLIC_DIR}/public-general-{idx}.json",
            "upstream_notebook_sha256:"+public_status["reference"]["file_sha256"])
        result["three_game_pairs"].append({"game_id": candidate["game_id"], "seed": candidate["seed"],
            "baseline_candidate_identity": same, "candidate_public_identity": public_same,
            "public_viewport_evidence": "producer checks official width/height, terminal viewport and canvas; omitted from result row",
            "raw": {"baseline":baseline["raw_score"], "candidate":candidate["raw_score"], "public":public["raw_score"]},
            "normalized": {"baseline":normalize(baseline), "candidate":normalize(candidate), "public":normalize(public)},
            "delta_public_minus_candidate":normalize(public)-normalize(candidate),
            "delta_candidate_minus_baseline":normalize(candidate)-normalize(baseline),
            "raw_delta_public_minus_candidate":public["raw_score"]-candidate["raw_score"]})

    long_status = read(root/"long_final"/LONG_DIR/"long-status.json")
    long_rows = []
    for fn in sorted((root/"long_final"/LONG_DIR).glob("batch-*.json")):
        batch = read(fn)
        if batch["status"] != "complete": raise ValueError("Incomplete long-run batch")
        groups = defaultdict(dict)
        for row in batch["rows"]:
            groups[(row["game_id"],row["seed"])][row["arm"]] = row
            record(row,"factor_long",LONG_SHA,f"{LONG_DIR}/{fn.name}",batch["checkout"])
            long_rows.append(row)
        for (game,seed),arms in groups.items():
            base=arms["baseline"]
            result["long_run_pairs"].append({"batch":fn.name,"game_id":game,"seed":seed,
                "identity": {arm:compare(base,arms[arm]) for arm in ("hero_only","budget_only")},
                "normalized_scores":{arm:normalize(row) for arm,row in arms.items()},
                "deltas":{arm:normalize(arms[arm])-normalize(base) for arm in ("hero_only","budget_only")},
                "raw_scores":{arm:row["raw_score"] for arm,row in arms.items()},
                "generation_attempts":{arm:row.get("generation_attempts") for arm,row in arms.items()},
                "mounted":{arm:row.get("vlm_policy_v2_mounted") for arm,row in arms.items()},
                "dispatched":{arm:row.get("vlm_policy_v2_dispatched") for arm,row in arms.items()}})
        result["factor_budgets"] = batch["budgets"]
    for idx in range(3):
        kaggle=read(root/"pair"/PAIR_DIR/f"pair-{idx}-baseline.json")
        long=next(r for r in long_rows if r["game_id"]==kaggle["game_id"] and r["seed"]==42 and r["arm"]=="baseline")
        result["cross_run_mismatches"].append({"game_id":kaggle["game_id"],
            "differing_keys":[k for k in IDENTITY if kaggle[k]!=long[k]],
            "kaggle_source_sha256":kaggle["source_sha256"],"long_source_sha256":long["source_sha256"]})

    result["three_game_means"]={arm:mean(p["normalized"][arm] for p in result["three_game_pairs"])
        for arm in ("baseline","candidate","public")}
    result["three_game_mean_delta_public_minus_candidate"] = mean(p["delta_public_minus_candidate"] for p in result["three_game_pairs"])
    result["long_run"]={"status":long_status["phase"],"archived_rows":len(long_rows),
        "paired_game_seeds":len(result["long_run_pairs"]),"unique_games":len({r["game_id"] for r in long_rows}),
        "seeds":sorted({r["seed"] for r in long_rows}),"completed_episode_seconds":long_status["completed_episode_seconds"],
        "score_means":{arm:mean(normalize(r) for r in long_rows if r["arm"]==arm) for arm in ("baseline","hero_only","budget_only")},
        "mean_deltas":{arm:mean(p["deltas"][arm] for p in result["long_run_pairs"]) for arm in ("hero_only","budget_only")},
        "zero_dispatch_rows":sum(r.get("vlm_policy_v2_dispatched")==0 for r in long_rows),
        "zero_generation_rows":sum(r.get("generation_attempts")==0 for r in long_rows),
        "generation_sums":{arm:sum(r.get("generation_attempts",0) for r in long_rows if r["arm"]==arm) for arm in ("baseline","hero_only","budget_only")},
        "normalization_saturation_rows":sum(normalize(r)==1 for r in long_rows)}
    # Source provenance is limited to the explicitly selected reports; never scan game/data contents.
    archive_shas = {"pair": PAIR_SHA, "public": PUBLIC_SHA, "long_final": LONG_SHA}
    for path in sorted(READ_PATHS):
        relative = path.relative_to(root)
        source_files.append({"path":str(relative),"archive_sha":archive_shas[relative.parts[0]],
            "bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    result["source_manifest"] = source_files
    (out/"evidence-recalculation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    with (out/"evidence-ledger.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    compact={k:result[k] for k in ("three_game_means","three_game_mean_delta_public_minus_candidate","long_run","cross_run_mismatches")}
    print(json.dumps(compact,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
