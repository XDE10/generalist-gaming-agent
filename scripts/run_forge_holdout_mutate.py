#!/usr/bin/env python3
"""Run forge holdout list (forge_holdout_mutate.json) under lockstep."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
HOLDOUT = PROJECT / "games" / "forge_holdout_mutate.json"


def main() -> int:
    data = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    failures = 0
    out = PROJECT / "runs" / "forge_regress_mutate"
    for row in data["games"]:
        gid = row["game_id"]
        q = row.get("url_suffix", "?seed=42&mutate=1").lstrip("?")
        os.environ["GGA_PAGE_QUERY"] = q
        print(f"\n>>> holdout {gid} ?{q}", flush=True)
        rc = subprocess.call(
            [
                sys.executable,
                str(PROJECT / "scripts" / "run_forge_lockstep.py"),
                "--seconds",
                "10",
                "--games",
                gid,
                "--out",
                str(out),
            ],
            env=os.environ.copy(),
        )
        if rc != 0:
            failures += 1
    os.environ.pop("GGA_PAGE_QUERY", None)
    print(f"\nHoldout failures: {failures}/{len(data['games'])}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())