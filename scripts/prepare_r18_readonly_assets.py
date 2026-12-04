"""CPU-only full verification and readonly snapshot preparation for later startup.

Run this on the same immutable mount identity the serving process will use.
Model files are read, never copied or modified.  The output SHA256 must be pinned
in BackendRouteSpec; a snapshot is never created automatically by GPU startup.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.game_compiler.qwen_profile import (
    QwenProfileError, _json, _readonly_weight_record, _weight_entries,
    verify_qwen_manifest, write_readonly_snapshot,
)


def prepare(manifest: Path, expected_manifest_sha256: str, output: Path) -> dict:
    # This entry point is asset preparation, never a GPU launcher.  Refuse an
    # obvious GPU allocation before any large file reads, rather than trusting
    # CUDA_VISIBLE_DEVICES as evidence that such an allocation is absent.
    if any(Path("/dev").glob("nvidia[0-9]*")):
        raise QwenProfileError("Prepare the snapshot on CPU before allocating the serving GPU")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    document = _json(manifest)
    for root, weight, _ in _weight_entries(document).values():
        _readonly_weight_record(root, weight)
    assets = verify_qwen_manifest(manifest, expected_manifest_sha256)
    return write_readonly_snapshot(assets, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.manifest, args.expected_manifest_sha256, args.output)
    print(json.dumps({"status": "CPU_FULL_VERIFIED_READONLY_SNAPSHOT", **result}, sort_keys=True))


if __name__ == "__main__":
    main()
