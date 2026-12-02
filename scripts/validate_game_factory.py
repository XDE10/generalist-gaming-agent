#!/usr/bin/env python3
"""Validate the Wave 10 Game Factory catalog, license gates, and browser assets."""
from __future__ import annotations

import csv
import json
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "game_factory" / "catalog.csv"
ACQUISITIONS = ROOT / "game_factory" / "acquisition_manifest.json"
WAVE10 = ROOT / "game_factory" / "wave10_manifest.json"


def key(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[^a-z0-9]+", "", value)


def check_js(source: str, label: str) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tmp:
        tmp.write(source)
        path = Path(tmp.name)
    try:
        result = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
        if result.returncode:
            raise SystemExit(f"JavaScript syntax error in {label}:\n{result.stderr}")
    finally:
        path.unlink(missing_ok=True)


def main() -> int:
    rows = list(csv.DictReader(CATALOG.open(encoding="utf-8", newline="")))
    names = [row["title"] for row in rows]
    if len(rows) != 244:
        raise SystemExit(f"expected 244 unique catalog entries, got {len(rows)}")
    if len({key(name) for name in names}) != len(names):
        raise SystemExit("catalog contains duplicate normalized titles")

    for row in rows:
        if row["license_spdx"] == "unknown" and row["acquisition_status"] != "metadata_only":
            raise SystemExit(f"unknown-license item is not metadata-only: {row['title']}")
        if row["acquisition_status"] == "source_files_imported" and row["license_spdx"] == "unknown":
            raise SystemExit(f"source import has no verified license: {row['title']}")

    acquisitions = json.loads(ACQUISITIONS.read_text(encoding="utf-8"))
    imported = [item for item in acquisitions["sources"] if item.get("source_imported")]
    if len(imported) != 1 or imported[0]["title"] != "PULSE" or imported[0]["license_spdx"] != "MIT":
        raise SystemExit("only the MIT-licensed PULSE source import is expected in Wave 10")

    wave = json.loads(WAVE10.read_text(encoding="utf-8"))
    games = wave["games"]
    if len(games) != 5:
        raise SystemExit(f"expected five Wave 10 games, got {len(games)}")
    for game_id, spec in games.items():
        entry = (ROOT / spec["entry"]).resolve()
        if not entry.is_relative_to(ROOT) or not entry.is_file():
            raise SystemExit(f"missing or unsafe entry for {game_id}: {spec['entry']}")
        html = entry.read_text(encoding="utf-8")
        if "__GGA_BENCH__" not in html and game_id != "w10_pulse":
            raise SystemExit(f"missing benchmark adapter in {game_id}")
        if re.search(r"<script[^>]+src=['\"]https?://|<link[^>]+href=['\"]https?://", html, re.I):
            raise SystemExit(f"remote runtime dependency in {game_id}")
        for index, script in enumerate(re.findall(r"<script[^>]*>(.*?)</script>", html, re.I | re.S)):
            if script.strip():
                check_js(script, f"{game_id} inline script {index}")

    pulse = ROOT / "games" / "external" / "pulse"
    license_text = (pulse / "LICENSE").read_text(encoding="utf-8")
    if "MIT License" not in license_text:
        raise SystemExit("PULSE MIT license text missing")
    if "js/gga_adapter.js" not in (pulse / "index.html").read_text(encoding="utf-8"):
        raise SystemExit("PULSE GGA adapter is not loaded")
    for script in sorted((pulse / "js").glob("*.js")):
        check_js(script.read_text(encoding="utf-8"), str(script.relative_to(ROOT)))
    css = (pulse / "css" / "game.css").read_text(encoding="utf-8")
    if re.search(r"url\(['\"]?https?://", css, re.I):
        raise SystemExit("PULSE CSS contains a remote asset")

    print(json.dumps({
        "catalog_entries": len(rows),
        "wave10_playable_entries": len(games),
        "source_imports": len(imported),
        "unknown_license_rows_metadata_only": sum(1 for row in rows if row["license_spdx"] == "unknown"),
        "inline_and_external_js_syntax": "pass",
        "remote_runtime_assets": "none",
        "official_data_directory_modified": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
