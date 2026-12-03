"""Build a deterministic 20-sample temporal and edge-case CPG v3 stress corpus.

Five stress categories, four samples each. Raw and SoM PNGs plus a JSONL manifest
are readable by ``ggc_blackwell_bench.py --cpg-v3-eval`` as a JSONL path or as the
companion ``.tar.gz``. Scenes are synthetic mechanism sketches and carry no catalog id.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Mapping

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.game_compiler.cpg_v3_prompt import ARCHETYPES, build_cpg_v3_messages
from src.game_compiler.som import ALLOWED_ROLES, render_som

CATEGORIES: tuple[str, ...] = (
    "direction_reversal",
    "hero_enemy_crossing",
    "small_target_som_occlusion",
    "menu_death_restart",
    "mid_compile_scene_change",
)
PER_CATEGORY = 4
WIDTH = 320
HEIGHT = 240
MANIFEST_NAME = "temporal_cpg_v3.jsonl"
ARCHIVE_NAME = "temporal_cpg_v3.tar.gz"
_FILLS = {
    "hero": (40, 210, 120),
    "hazard": (220, 60, 60),
    "reward": (240, 200, 40),
    "ui_button": (60, 150, 230),
    "neutral": (120, 130, 145),
}
_KINDS = {
    "hero": "hero",
    "hazard": "hazard",
    "reward": "salient_object",
    "ui_button": "ui_rect",
    "neutral": "entity",
}
_BADGE = (10, 12, 18)
_HEADINGS = ((0.5, 0.0), (0.0, 0.5), (-0.5, 0.0), (0.0, -0.5))
_MENU_PHASES = ("menu", "death", "restart", "transition")
_SCENE_CLASSES = ("constant_velocity", "kinematic", "grid", "turn_based")


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue()


def _px(norm: float, size: int) -> int:
    return int(round(float(norm) * (size - 1)))


def _mark(mid: str, role: str, x: float, y: float, w: float, h: float, vx: float = 0.0, vy: float = 0.0,
          text: str = "", prev: tuple[float, float] | None = None) -> dict[str, Any]:
    item = {
        "mark_id": mid,
        "x": round(x, 4),
        "y": round(y, 4),
        "w": round(w, 4),
        "h": round(h, 4),
        "vx": round(vx, 4),
        "vy": round(vy, 4),
        "kind_hint": _KINDS[role],
        "text": text,
    }
    if prev is not None:
        item["prev_vx"] = round(prev[0], 4)
        item["prev_vy"] = round(prev[1], 4)
    return item


def _paint(draw: ImageDraw.ImageDraw, mark: Mapping[str, Any], shape: str = "rect") -> None:
    cx, cy = _px(mark["x"], WIDTH), _px(mark["y"], HEIGHT)
    bw, bh = max(8, int(round(mark["w"] * WIDTH))), max(8, int(round(mark["h"] * HEIGHT)))
    box = [cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2]
    fill = _FILLS[next(role for role, kind in _KINDS.items() if kind == mark["kind_hint"] or role == mark["kind_hint"])]
    if mark["kind_hint"] == "hero":
        fill = _FILLS["hero"]
    elif mark["kind_hint"] == "hazard":
        fill = _FILLS["hazard"]
    elif mark["kind_hint"] == "salient_object":
        fill = _FILLS["reward"]
    elif mark["kind_hint"] == "ui_rect":
        fill = _FILLS["ui_button"]
    else:
        fill = _FILLS["neutral"]
    if shape == "ellipse":
        draw.ellipse(box, fill=fill, outline=(250, 250, 250))
    else:
        draw.rectangle(box, fill=fill, outline=(240, 245, 250))
    if mark.get("text"):
        draw.text((box[0] + 4, cy - 4), str(mark["text"]), fill=(10, 12, 18))


def _canvas(seed: int, category_index: int, index: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    tint = seed % 40
    image = Image.new("RGB", (WIDTH, HEIGHT), (16 + tint, 22 + category_index * 5, 30 + index * 3))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, WIDTH, 22], fill=(12, 14, 20))
    draw.text((8, 6), f"HP 3   PTS {index + 1}", fill=(230, 235, 240))
    return image, draw


def _world(category: str, model_class: str, **extra: Any) -> dict[str, Any]:
    payload = {
        "bucket": category,
        "stress_category": category,
        "modal_open": False,
        "model_class_hint": model_class,
        "capabilities": ["keyboard"],
    }
    payload.update(extra)
    return payload


def _direction(seed: int, index: int) -> tuple[Image.Image, list[dict[str, Any]], dict[str, str], dict[str, Any], dict[str, Any]]:
    image, draw = _canvas(seed, 0, index)
    heading = _HEADINGS[index]
    hero = _mark("M1", "hero", 0.32, 0.66, 0.08, 0.1, heading[0] * 0.4, heading[1] * 0.4, prev=(-heading[0] * 0.4, -heading[1] * 0.4))
    hazard = _mark("M2", "hazard", 0.62, 0.34 + 0.04 * index, 0.07, 0.08, heading[0], heading[1], prev=(-heading[0], -heading[1]))
    reward = _mark("M3", "reward", 0.78, 0.7, 0.05, 0.06)
    marks = [hero, hazard, reward]
    for mark in marks:
        _paint(draw, mark, "ellipse" if mark["kind_hint"] == "hero" else "rect")
    truth = {"M1": "hero", "M2": "hazard", "M3": "reward"}
    temporal = {"kind": "direction_reversal", "frames": 2, "flipped_mark_ids": ["M1", "M2"]}
    return image, marks, truth, _world("direction_reversal", "constant_velocity", heading_reversed=True), temporal


def _crossing(seed: int, index: int) -> tuple[Image.Image, list[dict[str, Any]], dict[str, str], dict[str, Any], dict[str, Any]]:
    image, draw = _canvas(seed, 1, index)
    shift = 0.02 * index
    hero = _mark("M1", "hero", 0.42 + shift, 0.48, 0.08, 0.08, 0.35, 0.2)
    hazard = _mark("M2", "hazard", 0.46 + shift, 0.51, 0.08, 0.08, -0.35, -0.2)
    neutral = _mark("M3", "neutral", 0.2, 0.75, 0.05, 0.05)
    marks = [hero, hazard, neutral]
    for mark in marks:
        _paint(draw, mark, "ellipse" if mark["mark_id"] == "M1" else "rect")
    truth = {"M1": "hero", "M2": "hazard", "M3": "neutral"}
    temporal = {"kind": "hero_enemy_crossing"}
    return image, marks, truth, _world("hero_enemy_crossing", "constant_velocity", trajectories_cross=True), temporal


def _occlusion(seed: int, index: int) -> tuple[Image.Image, list[dict[str, Any]], dict[str, str], dict[str, Any], dict[str, Any]]:
    image, draw = _canvas(seed, 2, index)
    cx, cy = (46 + 2 * index) / 100, 0.5
    hero = _mark("M1", "hero", 0.22, 0.72, 0.06, 0.08)
    hazard = _mark("M2", "hazard", 0.78, 0.28, 0.06, 0.07, -0.2, 0.1)
    reward = _mark("M3", "reward", cx, cy, 0.02, 0.02)
    marks = [hero, hazard, reward]
    offsets = ((0.10, 0.0), (-0.10, 0.0), (0.0, 0.10), (0.0, -0.10), (0.08, 0.08), (-0.08, 0.08), (0.08, -0.08), (-0.08, -0.08))
    for offset_index, (dx, dy) in enumerate(offsets, 4):
        marks.append(_mark(f"M{offset_index}", "neutral", cx + dx, cy + dy, 0.04, 0.04))
    for mark in marks:
        _paint(draw, mark, "ellipse" if mark["mark_id"] == "M3" else "rect")
    px, py = _px(reward["x"], WIDTH), _px(reward["y"], HEIGHT)
    draw.rectangle([px - 14, py - 10, px + 14, py + 10], fill=_BADGE)
    truth = {mark["mark_id"]: ("reward" if mark["mark_id"] == "M3" else "neutral") for mark in marks}
    truth["M1"] = "hero"
    truth["M2"] = "hazard"
    temporal = {"kind": "small_target_som_occlusion", "occluded_mark_id": "M3"}
    return image, marks, truth, _world("small_target_som_occlusion", "constant_velocity"), temporal


def _menu(seed: int, index: int) -> tuple[Image.Image, list[dict[str, Any]], dict[str, str], dict[str, Any], dict[str, Any]]:
    image, draw = _canvas(seed, 3, index)
    phase = _MENU_PHASES[index]
    draw.rectangle([36, 40, WIDTH - 36, HEIGHT - 28], fill=(28, 34, 48), outline=(220, 225, 235))
    draw.text((WIDTH // 2 - 40, 52), phase.upper(), fill=(255, 230, 140))
    labels = ("CONTINUE", "BACK") if phase == "menu" else (("RETRY", "BACK") if phase != "death" else ("RETRY",))
    marks = []
    for label_index, label in enumerate(labels):
        marks.append(_mark(f"M{label_index + 1}", "ui_button", 0.36 + label_index * 0.28, 0.58, 0.22, 0.16, text=label))
    marks.append(_mark(f"M{len(marks) + 1}", "neutral", 0.5, 0.28, 0.08, 0.06))
    for mark in marks:
        _paint(draw, mark)
    truth = {mark["mark_id"]: ("ui_button" if mark["kind_hint"] == "ui_rect" else "neutral") for mark in marks}
    temporal = {"kind": "menu_death_restart", "phase": phase}
    return image, marks, truth, _world("menu_death_restart", "ui_stack", modal_open=True, capabilities=["mouse", "keyboard"]), temporal


def _scene_change(seed: int, index: int) -> tuple[Image.Image, list[dict[str, Any]], dict[str, str], dict[str, Any], dict[str, Any]]:
    image, draw = _canvas(seed, 4, index)
    model_class = _SCENE_CLASSES[index]
    if model_class == "grid":
        for gx in range(40, WIDTH - 20, 40):
            draw.line([(gx, 30), (gx, HEIGHT - 16)], fill=(40, 48, 62))
    hero = _mark("M1", "hero", 0.3, 0.64, 0.07, 0.1)
    hazard = _mark("M2", "hazard", 0.68, 0.4, 0.07, 0.08, -0.25, 0.05)
    reward = _mark("M3", "reward", 0.5, 0.78, 0.05, 0.06)
    marks = [hero, hazard, reward]
    for mark in marks:
        _paint(draw, mark, "ellipse" if mark["mark_id"] == "M1" else "rect")
    truth = {"M1": "hero", "M2": "hazard", "M3": "reward"}
    temporal = {
        "kind": "mid_compile_scene_change",
        "issued_scene_epoch": 1,
        "observed_scene_epoch": 2 + index,
        "invalidated_handles": ["prior_a", "prior_b"],
    }
    return image, marks, truth, _world("mid_compile_scene_change", model_class, scene_changed="TRUE"), temporal


_BUILDERS = {
    "direction_reversal": _direction,
    "hero_enemy_crossing": _crossing,
    "small_target_som_occlusion": _occlusion,
    "menu_death_restart": _menu,
    "mid_compile_scene_change": _scene_change,
}


def _box_error(mark: Mapping[str, Any]) -> str | None:
    x, y, w, h = (float(mark[key]) for key in ("x", "y", "w", "h"))
    if min(w, h) <= 0 or max(x, y, w, h) > 1 or min(x, y, w, h) < 0:
        return "box outside unit square"
    if x - w / 2 < -1e-3 or x + w / 2 > 1 + 1e-3 or y - h / 2 < -1e-3 or y + h / 2 > 1 + 1e-3:
        return "box is not fully inside the frame"
    return None


def _row(category: str, index: int, seed: int) -> tuple[dict[str, Any], bytes, bytes]:
    image, marks, truth, world, temporal = _BUILDERS[category](seed, index)
    for mark in marks:
        if error := _box_error(mark):
            raise ValueError(f"{category} #{index} {mark['mark_id']}: {error}")
    if set(truth) != {mark["mark_id"] for mark in marks}:
        raise ValueError(f"{category} #{index} truth roles do not match marks")
    sample_id = f"tcpg_{category}_{index:02d}"
    raw = _png_bytes(image)
    with Image.open(io.BytesIO(raw)) as loaded:
        som, mark_map = render_som(loaded.convert("RGB"), marks)
    som_bytes = _png_bytes(som)
    row = {
        "sample_id": sample_id,
        "schema": "temporal_cpg_v3",
        "bucket": category,
        "stress_category": category,
        "expected_model_class": world["model_class_hint"],
        "seed": seed,
        "raw_image": f"raw/{sample_id}.png",
        "som_image": f"som/{sample_id}.png",
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "world_summary": world,
        "marks": marks,
        "mark_map": mark_map,
        "truth_roles": truth,
        "temporal": temporal,
    }
    if world["model_class_hint"] not in ARCHETYPES:
        raise ValueError(f"unknown model class {world['model_class_hint']}")
    return row, raw, som_bytes


def _archive(members: list[tuple[str, bytes]]) -> bytes:
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            archive.addfile(info, io.BytesIO(data))
    return gzip.compress(payload.getvalue(), mtime=0)


def corpus_sha256(manifest: bytes, images: list[bytes], archive: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(manifest)
    for blob in images:
        digest.update(blob)
    digest.update(archive)
    return digest.hexdigest()


def build_corpus(out_dir: Path, *, seed: int = 14) -> dict[str, Any]:
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(exist_ok=True)
    (out_dir / "som").mkdir(exist_ok=True)
    rows = []
    images: list[bytes] = []
    members: list[tuple[str, bytes]] = []
    for category_index, category in enumerate(CATEGORIES):
        del category_index
        for index in range(PER_CATEGORY):
            row, raw, som = _row(category, index, seed)
            (out_dir / "raw" / f"{row['sample_id']}.png").write_bytes(raw)
            (out_dir / "som" / f"{row['sample_id']}.png").write_bytes(som)
            rows.append(row)
            images.extend((raw, som))
    manifest = ("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows)).encode("utf-8")
    manifest_path = out_dir / MANIFEST_NAME
    manifest_path.write_bytes(manifest)
    members.append((MANIFEST_NAME, manifest))
    for row, offset in zip(rows, range(0, len(images), 2)):
        members.append((row["raw_image"], images[offset]))
        members.append((row["som_image"], images[offset + 1]))
    archive = _archive(members)
    archive_path = out_dir / ARCHIVE_NAME
    archive_path.write_bytes(archive)
    return {
        "manifest": str(manifest_path),
        "archive": str(archive_path),
        "samples": len(rows),
        "categories": list(CATEGORIES),
        "per_category": {category: PER_CATEGORY for category in CATEGORIES},
        "corpus_sha256": corpus_sha256(manifest, images, archive),
        "seed": seed,
    }


def _prompt_problems(row: Mapping[str, Any], mark_map: Mapping[str, Mapping[str, Any]]) -> list[str]:
    problems = []
    sample = row["sample_id"]
    for use_som in (True, False):
        try:
            messages = build_cpg_v3_messages(row["world_summary"], mark_map, use_som=use_som)
            payload = json.loads(messages[-1]["content"][-1]["text"])
        except (ValueError, json.JSONDecodeError, KeyError, TypeError) as exc:
            problems.append(f"{sample} prompt failed: {exc}")
            continue
        marks = payload.get("marks") or {}
        if not marks or set(marks) - set(row["truth_roles"]):
            problems.append(f"{sample} prompt marks are empty or invent ids")
        arm = "som" if use_som else "no_som"
        if payload.get("arm") != arm:
            problems.append(f"{sample} prompt arm is {payload.get('arm')!r}")
        boxes = [isinstance(item, dict) and "box_norm" in item for item in marks.values()]
        if use_som and any(boxes):
            problems.append(f"{sample} som prompt leaked box_norm")
        if not use_som and not all(boxes):
            problems.append(f"{sample} plain prompt dropped box_norm")
    return problems


def _stress_problems(row: Mapping[str, Any], raw: Image.Image) -> list[str]:
    sample = row["sample_id"]
    category = row["bucket"]
    marks = {mark["mark_id"]: mark for mark in row["marks"]}
    problems = []
    if category == "direction_reversal":
        flipped = [marks[mid] for mid in row["temporal"]["flipped_mark_ids"]]
        if any(mark["prev_vx"] * mark["vx"] + mark["prev_vy"] * mark["vy"] >= 0 for mark in flipped):
            problems.append(f"{sample} heading did not reverse")
    elif category == "hero_enemy_crossing":
        hero, hazard = marks["M1"], marks["M2"]
        distance = ((hero["x"] - hazard["x"]) ** 2 + (hero["y"] - hazard["y"]) ** 2) ** 0.5
        closing = (hazard["x"] - hero["x"]) * (hazard["vx"] - hero["vx"]) + (hazard["y"] - hero["y"]) * (hazard["vy"] - hero["vy"])
        if distance >= 0.08 or closing >= 0:
            problems.append(f"{sample} hero and hazard are not crossing")
    elif category == "small_target_som_occlusion":
        reward = marks["M3"]
        if reward["w"] * reward["h"] > 0.001:
            problems.append(f"{sample} reward is not tiny")
        near = sum(1 for mark in marks.values() if mark["mark_id"] != "M3" and abs(mark["x"] - reward["x"]) <= 0.15 and abs(mark["y"] - reward["y"]) <= 0.15)
        pixel = raw.getpixel((_px(reward["x"], WIDTH), _px(reward["y"], HEIGHT)))
        if near < 6 or pixel != _BADGE:
            problems.append(f"{sample} tiny reward is not badge-occluded")
    elif category == "menu_death_restart":
        if row["world_summary"].get("modal_open") is not True or "ui_button" not in row["truth_roles"].values():
            problems.append(f"{sample} menu overlay is missing")
        if row["temporal"]["phase"] not in _MENU_PHASES:
            problems.append(f"{sample} unknown menu phase")
    elif category == "mid_compile_scene_change":
        temporal = row["temporal"]
        if set(temporal["invalidated_handles"]) & set(marks) or temporal["observed_scene_epoch"] <= temporal["issued_scene_epoch"]:
            problems.append(f"{sample} prior handles were not invalidated")
        if row["world_summary"].get("scene_changed") != "TRUE":
            problems.append(f"{sample} scene_changed fact missing")
    return problems


def validate_corpus(out_dir: Path) -> list[str]:
    problems = []
    manifest_path = out_dir / MANIFEST_NAME
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts: dict[str, int] = {category: 0 for category in CATEGORIES}
    if len(rows) != len(CATEGORIES) * PER_CATEGORY or len({row["sample_id"] for row in rows}) != len(rows):
        problems.append(f"expected {len(CATEGORIES) * PER_CATEGORY} unique samples, found {len(rows)}")
    for row in rows:
        counts[row["bucket"]] = counts.get(row["bucket"], 0) + 1
        if set(row["truth_roles"].values()) - ALLOWED_ROLES or set(row["truth_roles"]) != {mark["mark_id"] for mark in row["marks"]}:
            problems.append(f"{row['sample_id']} has invalid truth roles")
        raw_path = out_dir / row["raw_image"]
        som_path = out_dir / row["som_image"]
        raw_bytes = raw_path.read_bytes()
        if hashlib.sha256(raw_bytes).hexdigest() != row["raw_sha256"] or som_path.stat().st_size <= 0:
            problems.append(f"{row['sample_id']} image hash or som file is invalid")
        with Image.open(io.BytesIO(raw_bytes)) as raw:
            raw_rgb = raw.convert("RGB")
            if raw_rgb.size != (WIDTH, HEIGHT):
                problems.append(f"{row['sample_id']} png size is {raw_rgb.size}")
            for mark in row["marks"]:
                if error := _box_error(mark):
                    problems.append(f"{row['sample_id']} {mark['mark_id']} {error}")
            som, mark_map = render_som(raw_rgb, row["marks"])
            if set(mark_map) != set(row["truth_roles"]) or som.size != raw_rgb.size:
                problems.append(f"{row['sample_id']} som boxes do not match marks")
            problems.extend(_prompt_problems(row, mark_map))
            problems.extend(_stress_problems(row, raw_rgb))
    if counts != {category: PER_CATEGORY for category in CATEGORIES}:
        problems.append(f"category counts are {counts}")
    try:
        from scripts.ggc_blackwell_bench import _prepare_cpg_v3_sample, _read_cpg_v3_corpus
    except Exception as exc:
        problems.append(f"bench reader import failed: {exc}")
        return problems
    for source in (manifest_path, out_dir / ARCHIVE_NAME):
        try:
            _manifest, samples = _read_cpg_v3_corpus(source)
            if len(samples) != len(rows):
                problems.append(f"{source.name} reader returned {len(samples)} samples")
            for sample in samples:
                _prepare_cpg_v3_sample(sample)
        except Exception as exc:
            problems.append(f"{source.name} is not readable by --cpg-v3-eval: {exc}")
    return problems


def self_check(*, seed: int = 14) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="temporal-cpg-") as first, tempfile.TemporaryDirectory(prefix="temporal-cpg-") as second:
        left = build_corpus(Path(first), seed=seed)
        right = build_corpus(Path(second), seed=seed)
        problems = [] if left["corpus_sha256"] == right["corpus_sha256"] else ["generation is not deterministic"]
        problems.extend(validate_corpus(Path(first)))
    return {
        "ok": not problems,
        "problems": problems,
        "samples": len(CATEGORIES) * PER_CATEGORY,
        "categories": list(CATEGORIES),
        "per_category": {category: PER_CATEGORY for category in CATEGORIES},
        "corpus_sha256": left["corpus_sha256"],
        "deterministic": left["corpus_sha256"] == right["corpus_sha256"],
        "som_boxes_valid": not any("som" in problem or "box" in problem for problem in problems),
        "prompt_compatible": not any("prompt" in problem for problem in problems),
        "bench_reader_samples": 0 if any("cpg-v3-eval" in problem or "reader" in problem for problem in problems) else len(CATEGORIES) * PER_CATEGORY,
        "seed": seed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.out is None and not args.self_check:
        parser.error("--out is required unless --self-check")
    report = None
    if args.out is not None:
        report = build_corpus(args.out, seed=args.seed)
    if args.self_check:
        checked = self_check(seed=args.seed)
        print(json.dumps(checked, indent=2))
        return 0 if checked["ok"] else 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
