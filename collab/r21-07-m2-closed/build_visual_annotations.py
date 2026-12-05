"""Evaluation-only pixel oracles on four positively admitted real board images.

The labeled rectangles and visible-line counts were chosen by independent image
inspection. No candidate code/output participates in oracle construction. The
detector never imports this module or receives any identity/annotation from it.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PACKAGE = Path(__file__).resolve().parent
REVIEW = PACKAGE.parent / "r21-02-6pro-review/review-fixes"
sys.path.insert(0, str(REVIEW))
from benchmark_r21_07 import admitted_frames


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def bands(values, threshold, offset):
    indexes = np.flatnonzero(values > threshold)
    groups = np.split(indexes, np.flatnonzero(np.diff(indexes) > 1) + 1)
    return [{"start_px": int(g[0]) + offset, "end_px": int(g[-1]) + offset,
             "center_px": float(g.mean()) + offset, "minimum_support": float(values[g].min())}
            for g in groups if g.size]


def annotate(row):
    pixels = np.asarray(Image.open(row["path"]).convert("RGB"))
    require(pixels.shape == (540, 960, 3), "annotation image dimensions")
    if row["asset_id"].startswith("gameworld_19_minesweeper@"):
        # Visually labeled 9x9 beveled closed squares. Dark separators are
        # confirmed across hundreds of independent orthogonal pixels.
        vertical = bands((pixels[112:337, 365:595, 0] < 100).mean(0), .70, 365)
        horizontal = bands((pixels[108:340, 370:589, 0] < 100).mean(1), .70, 108)
        require(len(vertical) == len(horizontal) == 9, "nine visible Minesweeper separators per axis")
        xs = [365.5] + [v["center_px"] for v in vertical]
        ys = [108.5] + [v["center_px"] for v in horizontal]
        require(int(pixels[121, 366, 0]) - int(pixels[121, 365, 0]) >= 60, "left exterior boundary pixel evidence")
        require(int(pixels[109, 380, 0]) - int(pixels[108, 380, 0]) >= 60, "top exterior boundary pixel evidence")
        note = "Nine closed cells per axis; left/top exterior seams independently verified by local pixel transitions."
    else:
        # Visually labeled gold line lattice on a dark board. Fifteen visible
        # vertical/horizontal lines bound fourteen closed cells, not fifteen.
        vertical = bands((pixels[80:431, 250:700, 0] > 75).mean(0), .70, 250)
        horizontal = bands((pixels[65:470, 268:619, 0] > 75).mean(1), .70, 65)
        require(len(vertical) == len(horizontal) == 15, "15 observed Gomoku lines per axis")
        xs, ys = [v["center_px"] for v in vertical], [v["center_px"] for v in horizontal]
        note = ("The image contains 15 lines per axis and 14 closed intervals. Horizontal line tails beyond the "
                "last vertical line (x=620), and vertical tails below the last horizontal line (y=431), "
                "are not additional closed cells and are excluded.")
    centers = []
    # Strict interior cells exclude the outermost row/column. Acceptance is
    # limited to the central half of a cell on each axis; a grid line can never
    # satisfy this criterion. Every accepted proposal is matched to a unique cell.
    for y in range(1, len(ys) - 2):
        for x in range(1, len(xs) - 2):
            centers.append({"cell": [y, x], "center_px": [(xs[x]+xs[x+1])/2, (ys[y]+ys[y+1])/2],
                            "bounds_px": [xs[x], ys[y], xs[x+1], ys[y+1]],
                            "tolerance_px": [(xs[x+1]-xs[x])/4, (ys[y+1]-ys[y])/4]})
    require(len(centers) >= 49, "interior-cell oracle coverage")
    return {"asset_id": row["asset_id"], "frame_sha256": row["sha256"], "image_size": [960, 540],
            "vertical_lines_px": xs, "horizontal_lines_px": ys, "vertical_pixel_evidence": vertical,
            "horizontal_pixel_evidence": horizontal, "interior_cells": centers,
            "minimum_unique_interior_matches": 3, "annotation_note": note}


def main():
    selected = [r for r in admitted_frames(PACKAGE / "handoff")
                if r["asset_id"].startswith(("gameworld_19_minesweeper@", "replicated_fredygames_gomoku@"))]
    require(len(selected) == 4, "four admitted board images")
    result = {"schema": "gga.r21-07.visual-oracles.v1", "scope": "evaluation-only; never passed to production logic",
              "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "method": "Independent visual rectangles/line-count inspection, verified by orthogonal pixel projections; no detector outputs used",
              "center_acceptance": "Unique strictly interior cells; proposal within central half of each cell along both axes",
              "rows": [annotate(row) for row in selected],
              "zero_candidate_assets": [{"asset_id": r["asset_id"], "frame_sha256": r["sha256"]}
                                        for r in admitted_frames(PACKAGE / "handoff") if "cruel_mines@" in r["asset_id"]]}
    path = PACKAGE / "evidence/m2_visual_annotations.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "boards": [{"asset_id": r["asset_id"], "x_lines": r["vertical_lines_px"],
                                  "y_lines": r["horizontal_lines_px"], "interior_cells": len(r["interior_cells"])}
                                 for r in result["rows"]]}))


if __name__ == "__main__":
    main()
