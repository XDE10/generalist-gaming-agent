"""Fixed-color and oracle-box shortcut probe for a CPG v3 eval corpus.

Reproduces the Section 2.2 diagnostic: inside each supplied box, count pixels that
match the 48-scene generator's five fixed role colors and take the majority.
No VLM, GPU, or game controller. ``shortcut_resistant`` is true only when that
macro-F1 is below 0.55 and the corpus publishes at least four ``family_id`` values.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.game_compiler.som import evaluate_role_predictions

# Exact fills from scripts/build_cpg_eval_corpus.py. The diagnostic knows this table.
FIXED_ROLE_COLORS: dict[str, tuple[int, int, int]] = {
    "hero": (50, 220, 130),
    "hazard": (235, 65, 65),
    "reward": (245, 205, 45),
    "ui_button": (70, 165, 240),
    "neutral": (125, 135, 150),
}
COLOR_MATCH_TOLERANCE = 28
MATCH_IOU = 0.5
BOX_COPY_TOLERANCE = 1e-4
COLOR_SHORTCUT_F1_LIMIT = 0.55
MIN_HOLDOUT_FAMILIES = 4
_BOX_KEYS = ("x", "y", "w", "h")


def _iou(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    ax0, ay0 = float(a["x"]) - float(a["w"]) / 2.0, float(a["y"]) - float(a["h"]) / 2.0
    ax1, ay1 = float(a["x"]) + float(a["w"]) / 2.0, float(a["y"]) + float(a["h"]) / 2.0
    bx0, by0 = float(b["x"]) - float(b["w"]) / 2.0, float(b["y"]) - float(b["h"]) / 2.0
    bx1, by1 = float(b["x"]) + float(b["w"]) / 2.0, float(b["y"]) + float(b["h"]) / 2.0
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = float(a["w"]) * float(a["h"]) + float(b["w"]) * float(b["h"]) - inter
    return inter / union if union > 0.0 else 0.0


def _copied_box(mark: Mapping[str, Any], oracle: Mapping[str, Any]) -> bool:
    return all(abs(float(mark[key]) - float(oracle[key])) <= BOX_COPY_TOLERANCE for key in _BOX_KEYS)


def _family_id(row: Mapping[str, Any]) -> str:
    for value in (row.get("family_id"), (row.get("world_summary") or {}).get("family_id")):
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _predict_role(image: Image.Image, mark: Mapping[str, Any]) -> str | None:
    """Majority fixed-palette color inside one normalized center box."""
    array = np.asarray(image.convert("RGB"))
    height, width = array.shape[:2]
    x, y, bw, bh = (float(mark[key]) for key in _BOX_KEYS)
    x0 = max(0, int(math.floor((x - bw / 2.0) * width)))
    y0 = max(0, int(math.floor((y - bh / 2.0) * height)))
    x1 = min(width, int(math.ceil((x + bw / 2.0) * width)))
    y1 = min(height, int(math.ceil((y + bh / 2.0) * height)))
    if x1 <= x0 or y1 <= y0:
        return None
    pixels = array[y0:y1, x0:x1].reshape(-1, 3).astype(np.int32)
    limit = COLOR_MATCH_TOLERANCE * COLOR_MATCH_TOLERANCE
    counts: dict[str, int] = {}
    for role, color in FIXED_ROLE_COLORS.items():
        distance = np.sum((pixels - np.asarray(color, dtype=np.int32)) ** 2, axis=1)
        counts[role] = int(np.count_nonzero(distance <= limit))
    best = max(counts.values(), default=0)
    if best <= 0:
        return None
    return min(role for role, count in counts.items() if count == best)


def _oracle_dependency(row: Mapping[str, Any]) -> float:
    marks = list(row.get("marks") or [])
    oracles = row.get("oracle_boxes")
    if not marks or not isinstance(oracles, list) or not oracles:
        # No separate detector geometry: the published boxes are the oracle boxes.
        return 1.0
    copied = sum(1 for mark in marks if any(_copied_box(mark, oracle) for oracle in oracles if isinstance(oracle, Mapping)))
    return copied / len(marks)


def _candidate_recall(row: Mapping[str, Any]) -> float | None:
    oracles = row.get("oracle_boxes")
    marks = [mark for mark in (row.get("marks") or []) if isinstance(mark, Mapping)]
    if not isinstance(oracles, list) or not oracles:
        if "candidate_recall" in row:
            return float(row["candidate_recall"])
        return None
    used: set[int] = set()
    matched = 0
    for oracle in oracles:
        if not isinstance(oracle, Mapping):
            continue
        best_index, best_score = None, MATCH_IOU
        for index, mark in enumerate(marks):
            if index in used:
                continue
            score = _iou(mark, oracle)
            if score >= best_score:
                best_index, best_score = index, score
        if best_index is not None:
            used.add(best_index)
            matched += 1
    return matched / len(oracles)


def _read_rows(source: Path) -> list[tuple[dict[str, Any], Image.Image]]:
    def pairs(rows: list[dict[str, Any]], read_image) -> list[tuple[dict[str, Any], Image.Image]]:
        loaded = []
        for row in rows:
            name = row.get("raw_image")
            if not isinstance(name, str):
                raise ValueError(f"{row.get('sample_id', '?')} is missing raw_image")
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name or relative.suffix.lower() != ".png":
                raise ValueError(f"Invalid corpus image path: {name!r}")
            with Image.open(io.BytesIO(read_image(relative))) as image:
                frame = image.convert("RGB")
                frame.load()
            loaded.append((row, frame))
        return loaded

    if source.is_dir():
        manifests = sorted(path for path in source.glob("*.jsonl") if path.is_file())
        if len(manifests) != 1:
            raise ValueError(f"{source} must contain exactly one JSONL manifest")
        return _read_rows(manifests[0])

    if source.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(source, "r:*") as archive:
            files = {}
            for member in archive:
                if not member.isfile():
                    continue
                name = PurePosixPath(member.name)
                if name.is_absolute() or ".." in name.parts or "\\" in member.name:
                    raise ValueError(f"Unsafe archive member: {member.name!r}")
                if name in files:
                    raise ValueError(f"Duplicate archive member: {name}")
                files[name] = member
            manifests = [name for name in files if name.suffix == ".jsonl"]
            if len(manifests) != 1:
                raise ValueError(f"Expected one JSONL manifest in {source}")
            manifest = manifests[0]

            def read_member(relative: PurePosixPath) -> bytes:
                member_name = manifest.parent / relative
                if member_name not in files:
                    raise FileNotFoundError(f"Missing archive image: {member_name}")
                extracted = archive.extractfile(files[member_name])
                if extracted is None:
                    raise FileNotFoundError(f"Missing archive image: {member_name}")
                return extracted.read()

            payload = read_member(PurePosixPath(manifest.name))
            rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
            return pairs(rows, read_member)

    if source.suffix != ".jsonl":
        raise ValueError(f"Unsupported corpus path: {source}")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]

    def read_file(relative: PurePosixPath) -> bytes:
        path = source.parent.joinpath(*relative.parts).resolve()
        if not path.is_relative_to(source.parent.resolve()):
            raise ValueError(f"Corpus image escapes its directory: {relative}")
        return path.read_bytes()

    return pairs(rows, read_file)


def audit_corpus(source: Path) -> dict[str, Any]:
    """Score one JSONL, corpus directory, or ``.tar.gz`` and return the shortcut verdict."""
    source = Path(source)
    loaded = _read_rows(source)
    if not loaded:
        raise ValueError(f"{source} has no samples")
    predictions: list[dict[str, str]] = []
    truths: list[dict[str, str]] = []
    predicted = 0
    considered = 0
    recalls: list[float] = []
    dependencies: list[float] = []
    families: set[str] = set()
    for row, image in loaded:
        family = _family_id(row)
        if family:
            families.add(family)
        dependencies.append(_oracle_dependency(row))
        recall = _candidate_recall(row)
        if recall is not None:
            recalls.append(recall)
        truth = {str(mark_id): str(role) for mark_id, role in dict(row.get("truth_roles") or {}).items()}
        marks = {str(mark.get("mark_id")): mark for mark in (row.get("marks") or []) if isinstance(mark, Mapping)}
        guessed: dict[str, str] = {}
        for mark_id, role in truth.items():
            considered += 1
            mark = marks.get(mark_id)
            if mark is None:
                continue
            role_guess = _predict_role(image, mark)
            if role_guess is not None:
                guessed[mark_id] = role_guess
                predicted += 1
        predictions.append(guessed)
        truths.append(truth)
    metrics = evaluate_role_predictions(predictions, truths)
    macro_f1 = float(metrics["macro_f1"])
    family_count = len(families)
    report = {
        "corpus": str(source),
        "samples": len(loaded),
        "color_shortcut_macro_f1": macro_f1,
        "color_shortcut_accuracy": metrics["accuracy"],
        "color_prediction_coverage": round(predicted / considered, 4) if considered else 0.0,
        "color_shortcut_per_class": metrics["per_class"],
        "oracle_box_dependency": round(sum(dependencies) / len(dependencies), 4),
        "candidate_recall_mean": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "family_count": family_count,
        "families": sorted(families),
        "shortcut_resistant": bool(macro_f1 < COLOR_SHORTCUT_F1_LIMIT and family_count >= MIN_HOLDOUT_FAMILIES),
        "rule": f"color_shortcut_macro_f1 < {COLOR_SHORTCUT_F1_LIMIT} and family_count >= {MIN_HOLDOUT_FAMILIES}",
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="JSONL, corpus directory, or .tar.gz")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    report = audit_corpus(args.corpus)
    text = json.dumps(report, indent=2)
    print(text)
    if args.json_out is not None:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    return 0 if report["shortcut_resistant"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
