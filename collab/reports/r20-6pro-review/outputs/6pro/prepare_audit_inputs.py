#!/usr/bin/env python3
"""Materialize fixed audit inputs from an already prepared local Git object store.

Run under a network namespace for strict offline preparation. No fetching,
checkout, repository mutation, game execution, model loading, or data/ access.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--dest", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    repo, dest = args.repo.resolve(), args.dest.resolve()
    if dest == repo or dest.is_relative_to(repo):
        parser.error("Use a separate audit directory, not the source repository")
    manifest = json.loads((Path(__file__).resolve().parent / "audit-input-manifest.json").read_text())
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0")
    prepared = []
    for item in manifest["sources"]:
        path = item["repository_path"]
        if "data" in Path(path).parts or path.startswith("games/"):
            raise ValueError("Unexpected game/data input")
        target = (dest / item["local_path"]).resolve()
        if not target.is_relative_to(dest):
            raise ValueError("Input target escapes the audit directory")
        result = subprocess.run(["git", "-C", str(repo), "show", item["revision"] + ":" + path],
            env=env, capture_output=True)
        if result.returncode:
            raise RuntimeError("Missing local Git object; prepare this fixed source before the offline run: " + item["url"])
        payload = result.stdout
        if len(payload) != item["bytes"] or hashlib.sha256(payload).hexdigest() != item["sha256"]:
            raise ValueError("Input checksum mismatch: " + path)
        if target.exists() and target.read_bytes() != payload:
            raise FileExistsError("Refusing to replace different audit input: " + str(target))
        prepared.append((target, payload))
    for target, payload in prepared:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(payload)
    receipt = {"source_files": len(prepared), "bytes": sum(len(b) for _, b in prepared),
        "all_sha256_verified": True, "repository_mutated": False,
        "models_loaded": False, "games_executed": False, "network_fetch_requested": False}
    (dest / "materialization-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
