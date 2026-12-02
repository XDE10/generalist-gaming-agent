#!/usr/bin/env python3
"""Build an isolated GGA registry overlay for Wave 10; never writes under data/."""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WAVE10 = ROOT / "game_factory" / "wave10_manifest.json"


def build(official_path: Path, output_path: Path) -> Path:
    official_path = official_path.resolve()
    output_path = output_path.resolve()
    data_root = (ROOT / "data").resolve()
    if output_path.is_relative_to(data_root):
        raise ValueError("Wave 10 registry output must stay outside official data/")
    if output_path == official_path:
        raise ValueError("Wave 10 output must not overwrite official registry")
    official = json.loads(official_path.read_text(encoding="utf-8"))
    wave = json.loads(WAVE10.read_text(encoding="utf-8"))
    merged: dict[str, Any] = {
        **official,
        "comment": str(official.get("comment", "")) + " | local Game Factory Wave 10 overlay; not official hidden games.",
        "default_viewport": official.get("default_viewport", wave.get("default_viewport", [1280, 720])),
        "default_minutes": official.get("default_minutes", wave.get("default_minutes", 10)),
        "games": dict(official.get("games", {})),
    }
    overlap = set(merged["games"]) & set(wave["games"])
    if overlap:
        raise ValueError(f"Wave 10 IDs collide with official registry: {sorted(overlap)}")
    games_root = (ROOT / "games").resolve()
    for game_id, row in wave["games"].items():
        entry = str(row["entry"])
        path = PurePosixPath(entry)
        if (path.is_absolute() or "\\" in entry or ".." in path.parts
                or not path.parts or path.parts[0] != "games"):
            raise ValueError(f"Wave 10 entry must be repo-relative under games/: {entry}")
        resolved = (ROOT / entry).resolve()
        if not resolved.is_relative_to(games_root) or not resolved.is_file():
            raise ValueError(f"Wave 10 entry must resolve to an existing file under games/: {entry}")
        merged["games"][game_id] = {
            **row,
            "entry": entry,
            "split": "local_factory",
            "published": False,
            "forge_seed": True,
            "factory_source": "wave10",
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, default=ROOT / "data" / "games.json")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "game_factory" / "games.wave10.json")
    args = parser.parse_args()
    path = build(args.official, args.out)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

