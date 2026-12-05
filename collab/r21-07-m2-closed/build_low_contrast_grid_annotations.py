#!/usr/bin/env python3
"""Rebuild a pixel-only, evaluation-only oracle for two admitted low-contrast grids.

This script deliberately imports no runtime, detector, benchmark, or property test.
The manually inspected image rectangle and stripe counts below are annotations,
not production rules.  Only the two hash-pinned, positively admitted frames may
be opened.  The original four-frame oracle is read only to verify its frozen hash.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
ASSET_IDS = tuple(f"replicated_fredygames_cellular_automata@t{t}" for t in (15, 20))
FRAME_SHA256 = "02d3740fbbe228f304c024c419c25ac0de73b7667cfcca1bd6aa74cb94145ce9"
MAIN_ORACLE_SHA256 = "30e145c1394981b6aca3b962c4a4dd387ef9a2c9fba90ccbe3dccb1489586834"
METADATA_SHA256 = {
    "sha256-manifest.json": "9fbc6b0fe90554d77dec2fd3cbbe21b1e159a03da4ef4e53d4d1a53df2a022ec",
    "m2/admission-gate-manifest.json": "923f0c19f06cabbee94008ca159bd55a1e92442e55e5479210c14ed01924c989",
    "m2/snapshots68.json": "02af379c09b2bbc266d1a9b5168d63a59b8a2c85dc55685265f64fb13c5f18e5",
    "source-mapping.json": "97d8f5d31be6edbcce21df05036feafb39eb0d2be4e700a5076784a38a7db337",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def unique_record(records, key, value):
    matches = [record for record in records if record.get(key) == value]
    require(len(matches) == 1, f"Expected one metadata record for {value}")
    return matches[0]


def admitted_frames(handoff):
    """Finish all admission checks before reading even one image's bytes."""
    metadata = {}
    for relative, expected in METADATA_SHA256.items():
        raw = (handoff / relative).read_bytes()
        require(sha256(raw) == expected, f"Metadata hash mismatch: {relative}")
        metadata[relative] = json.loads(raw)
    hashes = metadata["sha256-manifest.json"]
    admission = metadata["m2/admission-gate-manifest.json"]
    snapshots = metadata["m2/snapshots68.json"]
    mapping = metadata["source-mapping.json"]
    manifest_sha = METADATA_SHA256["m2/admission-gate-manifest.json"]
    require(admission["ok"] is True, "Admission manifest is not approved")
    require(snapshots["manifest_sha256"] == manifest_sha, "Manifest reference differs")
    for relative, expected in METADATA_SHA256.items():
        if relative != "sha256-manifest.json":
            require(hashes[relative] == expected, f"Hash inventory differs: {relative}")
    permitted = []
    for asset_id in ASSET_IDS:
        admitted = unique_record(admission["snapshots"]["candidates"], "candidate_id", asset_id)
        listed = unique_record(snapshots["rows"], "asset_id", asset_id)
        mapped = unique_record(mapping["frames"], "asset_id", asset_id)
        relative = f"snapshots/{asset_id}/F_curr.jpg"
        require(admitted["admit"] is True and admitted["flags"] == [], "Frame not admitted")
        require(admitted["canonical_split"] == "replicated_dev", "Unexpected admission split")
        require(listed["canonical_split"] == "replicated_dev", "Unexpected snapshot split")
        require(listed["admission_verified"] is True, "Snapshot admission not verified")
        require(asset_id in snapshots["approved_asset_ids"], "Missing positive approval")
        require(admitted["frame_rel"] == listed["relative_path"], "Frame mapping differs")
        require(mapped["archive_path"] == relative, "Unexpected image path")
        require(listed["sha256"] == mapped["sha256"] == hashes[relative] == FRAME_SHA256,
                "Frame hash references differ")
        permitted.append({"asset_id": asset_id, "archive_path": relative,
                          "pack_sha256": admitted["pack_sha256"],
                          "canonical_split": admitted["canonical_split"]})
    return permitted


def stripe_evidence(gray, axis):
    """Measure dark line bands in the visually inspected board interior.

    Median orthogonal projections suppress the three small occupied-cell marks.
    Each band must also have independently measured local darkening along at
    least 99% of the other axis; line-center spacing is checked without fitting
    or replacing it by an idealized lattice.
    """
    if axis == "x":
        projection = np.median(gray[70:440], axis=0)
        low, high, expected_count = 236, 685, 47
    else:
        projection = np.median(gray[:, 235:685], axis=1)
        low, high, expected_count = 70, 442, 39
    selected = np.flatnonzero(projection[low:high] <= 31.0) + low
    require(selected.size > 0, f"No {axis} stripe pixels")
    bands = np.split(selected, np.flatnonzero(np.diff(selected) > 1) + 1)
    require(len(bands) == expected_count, f"Visually counted {axis} stripes not reproduced")
    evidence = []
    for band in bands:
        first, last = int(band[0]), int(band[-1])
        require(last - first <= 1, f"Unexpectedly wide {axis} stripe")
        if axis == "x":
            dark = gray[70:440, first:last + 1].min(axis=1)
            flank = (gray[70:440, first - 3] + gray[70:440, last + 3]) / 2.0
        else:
            dark = gray[first:last + 1, 235:685].min(axis=0)
            flank = (gray[first - 3, 235:685] + gray[last + 3, 235:685]) / 2.0
        contrast = flank - dark
        support_count = int(np.count_nonzero(contrast >= 2.0))
        support_fraction = support_count / int(contrast.size)
        median_contrast = float(np.median(contrast))
        require(support_fraction >= 0.99, f"Insufficient orthogonal support for {axis} stripe")
        require(median_contrast >= 3.0, f"Unconfirmed local contrast for {axis} stripe")
        evidence.append({
            "start_px": first, "end_px": last, "center_px": (first + last) / 2.0,
            "minimum_projected_mean_rgb": float(projection[first:last + 1].min()),
            "median_local_flank_minus_line": median_contrast,
            "support_at_least_2_mean_rgb": {"pixels": support_count,
                                           "total_pixels": int(contrast.size),
                                           "fraction": support_fraction},
        })
    centers = [entry["center_px"] for entry in evidence]
    spacing = np.diff(centers)
    require(float(spacing.min()) >= 9.0 and float(spacing.max()) <= 10.0,
            f"The visually identified {axis} lattice is not periodic")
    return centers, evidence, {"minimum_px": float(spacing.min()),
                               "median_px": float(np.median(spacing)),
                               "maximum_px": float(spacing.max())}


def annotate(raw, admitted):
    require(sha256(raw) == FRAME_SHA256, "Image bytes differ from positive admission")
    with Image.open(io.BytesIO(raw)) as image:
        require(image.size == (960, 540), "Unexpected image dimensions")
        rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
    gray = rgb.mean(axis=2)
    xs, xe, xspacing = stripe_evidence(gray, "x")
    ys, ye, yspacing = stripe_evidence(gray, "y")
    cells = []
    # These are internal seams, not the board outline: every enclosed interval
    # already excludes the visible board's first and last row/column of cells.
    for row, (y0, y1) in enumerate(zip(ys[:-1], ys[1:]), start=1):
        for column, (x0, x1) in enumerate(zip(xs[:-1], xs[1:]), start=1):
            cells.append({"cell": [row, column],
                          "center_px": [(x0 + x1) / 2.0, (y0 + y1) / 2.0],
                          "bounds_px": [x0, y0, x1, y1],
                          "tolerance_px": [(x1 - x0) / 4.0, (y1 - y0) / 4.0]})
    require(len(cells) == 1748, "Strictly interior cell count differs")
    return {
        **admitted, "frame_sha256": FRAME_SHA256, "image_size": [960, 540],
        "coordinate_units": "original full-image pixels, origin at the top-left pixel center",
        "visually_inspected_board_extent_px_half_open": [232, 66, 689, 446],
        "extent_role": "Context only; every accepted cell is bounded by measured INTERNAL seams",
        "vertical_lines_px": xs, "horizontal_lines_px": ys,
        "vertical_pixel_evidence": xe, "horizontal_pixel_evidence": ye,
        "measured_spacing": {"x": xspacing, "y": yspacing},
        "strictly_interior_cell_shape_rows_columns": [38, 46],
        "strictly_interior_cell_count": len(cells), "interior_cells": cells,
    }


def build(handoff):
    admitted = admitted_frames(handoff)
    main_path = ROOT / "evidence" / "m2_visual_annotations.json"
    require(sha256(main_path.read_bytes()) == MAIN_ORACLE_SHA256,
            "Original four-frame oracle changed; this script must not replace it")
    rows = [annotate((handoff / item["archive_path"]).read_bytes(), item) for item in admitted]
    return {
        "schema": "gga.r21-07.low-contrast-grid-oracles.v1",
        "scope": "independent evaluation-only supplemental oracle; never passed to production",
        "builder_sha256": sha256(Path(__file__).read_bytes()),
        "original_four_frame_oracle_sha256": MAIN_ORACLE_SHA256,
        "admission_metadata_sha256": METADATA_SHA256,
        "method": "Independent original-image inspection plus median RGB-brightness projections and local orthogonal stripe support; no candidate coordinates used",
        "independence": "No runtime, detector, benchmark, property experiment or proposal output is imported, executed or supplied. Historical candidate_count metadata fields are ignored.",
        "projection_specification": {
            "brightness": "arithmetic mean of decoded RGB channels, float64; no image resizing",
            "vertical_support_y_half_open": [70, 440],
            "horizontal_support_x_half_open": [235, 685],
            "vertical_search_x_half_open": [236, 685],
            "horizontal_search_y_half_open": [70, 442],
            "band_rule": "contiguous projected brightness <= 31; center = (first + last) / 2",
            "independent_support_rule": "At >=99% of orthogonal pixels, minimum brightness across the line band is at least 2 below the mean of flanks 3 pixels outside the band",
            "minimum_median_flank_contrast": 3.0,
            "line_counts_from_visual_annotation": {"internal_vertical": 47, "internal_horizontal": 39},
            "periodicity_check": "Every measured adjacent seam gap is between 9 and 10 original-image pixels; no ideal lattice substitutes for measured seams",
        },
        "center_acceptance": "Map proposals through the actual production Compiler.pix into original full-image pixels, then match each axis within one quarter of that measured cell extent; count distinct cells only",
        "cell_index_convention": "[row, column], starting at 1 for the first interval between the first two INTERNAL seams; outermost board cells are intentionally excluded",
        "evaluation_status": "PENDING; this file contains no candidate evaluation or performance result",
        "supplemental_evaluation_guidance": {
            "recovery_requires_real_cells": True,
            "suggested_minimum_distinct_interior_cells_per_frame": 3,
            "report_unmatched_candidates_separately": True,
            "does_not_change_existing_68_frame_gate_or_four_frame_oracle": True,
        },
        "limitations": [
            "The two admitted timepoints are byte-identical: two frame IDs, one unique visual sample; no temporal robustness claim follows.",
            "The annotations establish visible geometric cells, not successful actions or game outcomes.",
            "The pixel threshold and image rectangle belong solely to this independent evaluation annotation; they are not production detector parameters.",
        ],
        "frame_count": 2, "unique_frame_sha256_count": 1, "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, default=ROOT / "handoff")
    parser.add_argument("--out", type=Path, default=ROOT / "evidence" / "m2_low_contrast_grid_annotations.json")
    parser.add_argument("--check", action="store_true", help="Recompute and require byte identity; do not write")
    args = parser.parse_args()
    document = build(args.handoff.resolve())
    raw = (json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    if args.check:
        require(args.out.read_bytes() == raw, "Stored supplemental oracle differs from pixel recomputation")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(raw)
    print(json.dumps({"path": str(args.out), "sha256": sha256(raw),
                      "mode": "BYTE_IDENTICAL_RECOMPUTATION" if args.check else "ANNOTATIONS_WRITTEN",
                      "frame_count": 2, "unique_image_count": 1,
                      "interior_cells_per_frame": 1748, "candidate_evaluation": "PENDING"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
