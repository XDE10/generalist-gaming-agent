"""Merge games/forge_games.json into the local GGA data registry."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data"
FORGE_MANIFEST = PROJECT / "games" / "forge_games.json"
OFFICIAL = DATA / "games.json"
OVERLAY_DIR = (
    Path("D:/Codex/Artifacts/generalist-ggc-registry") if os.name == "nt"
    else PROJECT / "runs" / "forge_registry"
)
MERGED = OVERLAY_DIR / "games.forge_merged.json"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def merge_forge_into_registry(
    official_path: Path = OFFICIAL,
    forge_path: Path = FORGE_MANIFEST,
    out_path: Path = MERGED,
    backup: bool = True,
) -> Path:
    if not forge_path.is_file():
        raise FileNotFoundError(forge_path)
    if not official_path.is_file():
        raise FileNotFoundError(official_path)
    out_path = out_path.resolve()
    backup_path = out_path.with_name(out_path.name + ".bak").resolve()
    if out_path.is_relative_to(DATA.resolve()) or (backup and backup_path.is_relative_to(DATA.resolve())):
        raise ValueError("Forge overlay output must be outside the official data directory")
    if out_path == official_path.resolve() or (backup and backup_path == official_path.resolve()):
        raise ValueError("Forge overlay output must differ from the input registry")

    official = _load_json(official_path)
    forge = _load_json(forge_path)
    merged = {
        "comment": (
            official.get("comment", "")
            + " | forge overlay from games/forge_games.json (S01–S20)."
        ),
        "default_viewport": official.get("default_viewport", forge.get("default_viewport", [1280, 720])),
        "default_minutes": official.get("default_minutes", forge.get("default_minutes", 10)),
        "games": dict(official.get("games", {})),
    }
    for game_id, row in forge.get("games", {}).items():
        entry = row["entry"].lstrip("/")
        if entry.startswith("games/"):
            pass  # served from repo games/ via gga/spec FORGE_ROOT
        elif not entry.startswith("forge/"):
            entry = f"forge/{entry}"
        merged["games"][game_id] = {
            **row,
            "entry": entry,
            "split": row.get("split", "unassigned"),
            "published": bool(row.get("published", False)),
            "forge_seed": True,
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if backup and not backup_path.exists():
        shutil.copy2(official_path, backup_path)
    out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return out_path


def forge_game_ids(path: Path = FORGE_MANIFEST) -> list[str]:
    data = _load_json(path)
    return sorted(data.get("games", {}).keys())


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Merge forge_games.json into games.forge_merged.json")
    p.add_argument("--out", type=Path, default=MERGED)
    p.add_argument("--no-backup", action="store_true")
    args = p.parse_args()
    out = merge_forge_into_registry(out_path=args.out, backup=not args.no_backup)
    print(out)
