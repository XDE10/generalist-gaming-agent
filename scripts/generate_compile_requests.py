"""Build Track C visual requests from archived browser captures, without a browser."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageStat

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.telemetry_json import dumps as report_json_dumps

CAPTURE_DIR = ROOT / "runs" / "forge_regress"
OUT_DIR = ROOT / "runs" / "ggc_bench"
SAMPLE_DIR = ROOT / "tests" / "fixtures" / "ggc_bench_sample"
FULL_NAME = "compile_requests_v1_200.jsonl"
CALIBRATION_NAME = "compile_requests_v1_calibration_11.jsonl"
CALIBRATION_WARMUP_COUNT = 10
SAMPLE_NAME = "compile_requests_v1_5.jsonl"

# Normalized xyxy. Coverage and detail are fixed for each benchmark scenario.
CROP_BOXES = {
    "menu_ambiguity": ((0.12, 0.24, 0.88, 0.87), (0.42, 0.52, 0.97, 0.97)),
    "static_board": ((0.12, 0.18, 0.88, 0.89), (0.03, 0.02, 0.68, 0.28)),
    "continuous_action": ((0.18, 0.25, 0.84, 0.93), (0.02, 0.04, 0.98, 0.36)),
    "stale_result_check": ((0.08, 0.13, 0.64, 0.83), (0.39, 0.19, 0.94, 0.91)),
    "refused_input_recovery": ((0.13, 0.17, 0.86, 0.77), (0.03, 0.03, 0.97, 0.31)),
}

# Controls visible in the archived frame_00_menu.jpg captures of these titles.
# Values are label and normalized center/extent, independently of the crop boxes.
MENU_TARGETS = {
    "s01_cinder_wake": ("PLAY", 0.50, 0.40, 0.19, 0.08),
    "s03_keel": ("CAST OFF", 0.50, 0.62, 0.07, 0.12),
    "s05_herring_drift": ("Play mark", 0.50, 0.64, 0.06, 0.11),
    "s10_key_warden": ("PLAY", 0.12, 0.60, 0.13, 0.07),
    "s11_shutter_maze": ("ENTER", 0.914, 0.855, 0.075, 0.14),
    "s12_deadend_clock": ("BEGIN", 0.94, 0.078, 0.10, 0.07),
    "s13_kiln_keep": ("DEPLOY", 0.075, 0.58, 0.10, 0.09),
    "s14_burrow_ordnance": ("PLAY", 0.50, 0.89, 0.08, 0.07),
    "s15_late_banner": ("MUSTER", 0.50, 0.575, 0.12, 0.08),
}


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _select_captures(folder: Path) -> dict[str, Path]:
    shots = sorted(folder.glob("frame_*.jpg"))
    if len(shots) < len(CROP_BOXES) or shots[0].name != "frame_00_menu.jpg":
        raise ValueError(f"Incomplete archived browser series: {folder}")
    thumbs = []
    hashes = []
    for shot in shots:
        with Image.open(shot) as image:
            thumbs.append(image.convert("L").resize((64, 64), Image.Resampling.BOX))
        hashes.append(hashlib.sha256(shot.read_bytes()).digest())
    differences = sorted(
        (ImageStat.Stat(ImageChops.difference(thumbs[i - 1], thumbs[i])).mean[0], i)
        for i in range(1, len(shots))
    )
    static, continuous = differences[0][1], differences[-1][1]
    used = {hashes[i] for i in (0, static, continuous)}
    remaining = []
    repeated = []
    for i in range(1, len(shots)):
        if i in (static, continuous):
            continue
        if hashes[i] in used:
            repeated.append(i)
        else:
            remaining.append(i)
            used.add(hashes[i])
    remaining.extend(repeated)
    return dict(zip(CROP_BOXES, (shots[i] for i in (0, static, continuous, *remaining[:2])), strict=True))


def _render_request(
    idx: int, episode: int, category: str, source: Path, info: dict, spec: dict,
    out_dir: Path, *, sample: bool, prefix: str = "req",
) -> dict[str, Any]:
    source_bytes = source.read_bytes()
    with Image.open(io.BytesIO(source_bytes)) as captured:
        image = captured.convert("RGB")
    viewport = list(image.size)
    if viewport != info["viewport"]:
        raise ValueError(f"Capture {source} is {viewport}, expected {info['viewport']}")
    if sample:
        image.thumbnail((48, 48), Image.Resampling.LANCZOS)
    request_id = f"{prefix}_{idx:03d}"
    screenshot = Path("images") / f"{request_id}.png"
    path = out_dir / screenshot
    image.save(path, format="PNG", compress_level=4)

    # Old captures lack exact frame and phase. These stamps identify the replay requests.
    frame = 4 * (int(source.name.split("_")[1]) + 1)
    stamp = {"episode_epoch": episode, "scene_epoch": 1, "frame": frame}
    crop_boxes = CROP_BOXES[category]
    control = MENU_TARGETS.get(info["game_id"]) if category == "menu_ambiguity" else None
    if control is not None:
        _, cx, cy, width, height = control
        x_pad, y_pad = max(0.15, width), max(0.12, height)
        control_region = (max(0.0, cx - x_pad), max(0.0, cy - y_pad), min(1.0, cx + x_pad), min(1.0, cy + y_pad))
        crop_boxes = (crop_boxes[0], control_region)
    targets = [
        {
            "handle_id": f"region_{i}",
            "kind": "ui_region",
            "label": f"Image crop {i}",
            "cx": (x0 + x1) / 2,
            "cy": (y0 + y1) / 2,
            "w": x1 - x0,
            "h": y1 - y0,
            "conf": 1.0,
            "visible": True,
            "expires_at_frame": frame + 16,
            "episode_epoch": stamp["episode_epoch"],
            "scene_epoch": stamp["scene_epoch"],
        }
        for i, (x0, y0, x1, y1) in enumerate(crop_boxes, start=1)
    ]
    if control is not None:
        label, cx, cy, width, height = control
        targets.append({
            "handle_id": "start_control", "kind": "ocr_button", "label": label,
            "cx": cx, "cy": cy, "w": width, "h": height, "conf": 0.95, "visible": True,
            "expires_at_frame": frame + 16, "episode_epoch": episode, "scene_epoch": 1,
        })
    refused = category == "refused_input_recovery"
    return {
        "request_id": request_id,
        "category": category,
        "schema_version": "ggc_dsl_v1",
        "stamp": stamp,
        "brief_description": spec.get("description", ""),
        "brief_controls": spec.get("controls", ""),
        "viewport": viewport,
        "facts": {
            "gameplay_confirmed": "UNKNOWN",
            "hazard_imminent": "UNKNOWN",
            "plan_failed": "TRUE" if refused else "UNKNOWN",
        },
        "targets": targets,
        "recent_progress": [],
        "allowed_skills": ["observe", "activate_target", "reactive_move"],
        "image_path": screenshot.as_posix(),
        "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "image_size": list(image.size),
        "crop_boxes": crop_boxes,
        "capture": {
            "source_game_id": info["game_id"],
            "source_game_family": spec.get("genre", "Unknown"),
            "source_file": f"{source.parent.name}/{source.name}",
            "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "source_seed": info["seed"],
            "source_mutate": info["mutate"],
            "source_frame": None,
            "source_phase": None,
            "stamp_kind": "replay",
            "target_annotation": "manual" if control is not None else None,
        },
    }


def _calibration_sources(folders: list[Path], formal_rows: list[dict]) -> list[Path]:
    used_paths = {row["capture"]["source_file"] for row in formal_rows}
    used_hashes = {row["capture"]["source_sha256"] for row in formal_rows}
    selected = []
    for folder in folders:
        for path in sorted(folder.glob("frame_*.jpg")):
            if f"{folder.name}/{path.name}" in used_paths:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in used_hashes:
                continue
            selected.append(path)
            used_hashes.add(digest)
            if len(selected) == CALIBRATION_WARMUP_COUNT + 1:
                return selected
    raise ValueError("Expected 11 calibration captures with distinct content absent from the formal manifest")


def generate(capture_dir: Path, out_dir: Path, sample_dir: Path, workers: int) -> None:
    catalog = _json(ROOT / "games" / "forge_games.json")["games"]
    folders = sorted(p.parent for p in capture_dir.glob("*/summary.json"))
    if len(folders) != 40:
        raise ValueError(f"Expected 40 archived browser series under {capture_dir}, found {len(folders)}")

    def write_series(episode: int, folder: Path) -> list[dict[str, Any]]:
        info = _json(folder / "summary.json")
        if info["game_id"] != folder.name:
            raise ValueError(f"Capture folder disagrees with its summary: {folder}")
        spec = catalog.get(info["game_id"], {})
        base_index = episode * len(CROP_BOXES)
        return [
            _render_request(base_index + offset, episode + 1, category, source, info, spec, out_dir, sample=False)
            for offset, (category, source) in enumerate(_select_captures(folder).items())
        ]

    def write_sample(idx: int, game_id: str, category: str) -> dict[str, Any]:
        folder = capture_dir / game_id
        info = _json(folder / "summary.json")
        return _render_request(
            idx, idx + 1, category, _select_captures(folder)[category],
            info, catalog[game_id], sample_dir, sample=True,
        )

    def write_calibration(idx: int, source: Path) -> dict[str, Any]:
        info = _json(source.parent / "summary.json")
        row = _render_request(
            idx, len(folders) + idx + 1, "continuous_action", source, info,
            catalog.get(info["game_id"], {}), out_dir, sample=False, prefix="calibration",
        )
        row["calibration_stage"] = "cold" if idx == 0 else "warmup"
        return row

    sample_titles = ("s10_key_warden", "s15_late_banner", "s03_keel", "s11_shutter_maze", "s17_pend_window")
    for directory in (out_dir, sample_dir):
        (directory / "images").mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        full = [pool.submit(write_series, episode, folder) for episode, folder in enumerate(folders)]
        small = [pool.submit(write_sample, idx, gid, cat) for idx, (gid, cat) in enumerate(zip(sample_titles, CROP_BOXES, strict=True))]
        rows = [row for series in full for row in series.result()]
        samples = [item.result() for item in small]
        calibration_sources = _calibration_sources(folders, rows)
        calibration = list(pool.map(write_calibration, range(len(calibration_sources)), calibration_sources))

    for manifest, values in (
        (out_dir / FULL_NAME, rows),
        (out_dir / CALIBRATION_NAME, calibration),
        (sample_dir / SAMPLE_NAME, samples),
    ):
        manifest.write_text(
            "".join(report_json_dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in values),
            encoding="utf-8",
            newline="\n",
        )
        unique = len({row["image_sha256"] for row in values})
        print(f"{len(values)} PNG requests ({unique} distinct images) -> {manifest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, default=CAPTURE_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE_DIR)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    generate(args.capture_dir, args.out_dir, args.sample_dir, args.workers)


if __name__ == "__main__":
    main()
