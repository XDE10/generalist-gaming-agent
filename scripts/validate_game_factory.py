#!/usr/bin/env python3
"""Validate the Wave 10 Game Factory catalog, license gates, and browser assets."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "game_factory" / "catalog.csv"
ACQUISITIONS = ROOT / "game_factory" / "acquisition_manifest.json"
WAVE10 = ROOT / "game_factory" / "wave10_manifest.json"
AUDIT = ROOT / "game_factory" / "catalog_audit.json"


def key(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return "".join(char for char in value if char.isalnum())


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
    with CATALOG.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    if hashlib.sha256(CATALOG.read_bytes()).hexdigest() != audit["catalog_sha256"]:
        raise SystemExit("catalog content differs from audited SHA-256")
    if len(rows) != audit["catalog_entries"]:
        raise SystemExit(f"catalog count differs from audit: {len(rows)} != {audit['catalog_entries']}")
    owners: dict[str, str] = {}
    for row in rows:
        if not row["title"].strip():
            raise SystemExit("catalog contains an empty title")
        for name in [row["title"], *row["aliases"].split("|")]:
            normalized = key(name)
            if not normalized:
                continue
            if normalized in owners and owners[normalized] != row["title"]:
                raise SystemExit(f"catalog alias collision: {name} belongs to {owners[normalized]} and {row['title']}")
            owners[normalized] = row["title"]
    if len({key(row['title']) for row in rows}) != len(rows):
        raise SystemExit("catalog contains duplicate normalized titles")
    counts = {
        "source_group_counts": Counter(group for row in rows for group in row["source_groups"].split("|") if group),
        "resource_type_counts": Counter(row["resource_type"] for row in rows),
        "acquisition_status_counts": Counter(row["acquisition_status"] for row in rows),
    }
    for name, actual in counts.items():
        if dict(actual) != audit[name]:
            raise SystemExit(f"catalog {name} differs from audit")

    for row in rows:
        if row["license_spdx"] == "unknown" and row["acquisition_status"] != "metadata_only":
            raise SystemExit(f"unknown-license item is not metadata-only: {row['title']}")
        if row["acquisition_status"] == "source_files_imported" and row["license_spdx"] == "unknown":
            raise SystemExit(f"source import has no verified license: {row['title']}")

    acquisitions = json.loads(ACQUISITIONS.read_text(encoding="utf-8"))
    evidence = {owners.get(key(item["title"]), item["title"]): item for item in acquisitions["sources"]}
    for row in rows:
        if row["license_spdx"] != "unknown":
            source = evidence.get(row["title"])
            if not source or source["license_spdx"] != row["license_spdx"]:
                raise SystemExit(f"catalog license has no matching acquisition evidence: {row['title']}")
            expected = "source_files_imported" if source.get("source_imported") else "source_repo_verified"
            if row["acquisition_status"] != expected:
                raise SystemExit(f"catalog acquisition status differs from manifest: {row['title']}")
    imported = [item for item in acquisitions["sources"] if item.get("source_imported")]
    if len(imported) != 1 or imported[0]["title"] != "PULSE" or imported[0]["license_spdx"] != "MIT":
        raise SystemExit("only the MIT-licensed PULSE source import is expected in Wave 10")

    wave = json.loads(WAVE10.read_text(encoding="utf-8"))
    games = wave["games"]
    if len(games) != 5:
        raise SystemExit(f"expected five Wave 10 games, got {len(games)}")
    for game_id, spec in games.items():
        entry = (ROOT / spec["entry"]).resolve()
        if not entry.is_relative_to((ROOT / "games").resolve()) or not entry.is_file():
            raise SystemExit(f"missing or unsafe entry for {game_id}: {spec['entry']}")
        html = entry.read_text(encoding="utf-8")
        if "__GGA_BENCH__" not in html and game_id != "w10_pulse":
            raise SystemExit(f"missing benchmark adapter in {game_id}")
        if re.search(r"<(?:script|img|audio|video|source|iframe)[^>]+src=['\"](?:https?:)?//|<link[^>]+href=['\"](?:https?:)?//", html, re.I):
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
    if re.search(r"url\(['\"]?(?:https?:)?//", css, re.I):
        raise SystemExit("PULSE CSS contains a remote asset")

    print(json.dumps({
        "catalog_entries": len(rows),
        "wave10_playable_entries": len(games),
        "source_imports": len(imported),
        "unknown_license_rows_metadata_only": sum(1 for row in rows if row["license_spdx"] == "unknown"),
        "resource_type_counts": dict(counts["resource_type_counts"]),
        "inline_and_external_js_syntax": "pass",
        "declared_remote_runtime_assets": "none_found",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

