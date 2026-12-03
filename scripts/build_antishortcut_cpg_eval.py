"""Build a deterministic 24-sample anti-shortcut multi-frame CPG v3 corpus.

Six mechanism families crossed with the six CPG archetypes, four samples each.
Every sample is a prev/curr pair. Role colors are a derangement of the fixed
48-scene palette or a monochrome contrast pair, so a fixed RGB table cannot
recover roles. Published marks are NeuralVirtualMod connected-component
candidates tracked across the two frames, not the generator's oracle boxes.
The JSONL and ``.tar.gz`` are readable by ``ggc_blackwell_bench.py --cpg-v3-eval``.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import random
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_corpus_shortcuts import (
    COLOR_MATCH_TOLERANCE,
    FIXED_ROLE_COLORS,
    MATCH_IOU,
    audit_corpus,
)
from src.game_compiler.cpg_v3_prompt import ARCHETYPES, build_cpg_v3_messages
from src.game_compiler.som import ALLOWED_ROLES, render_som
from src.neural_virtual_mod import NeuralVirtualMod

FAMILIES: tuple[str, ...] = (
    "family_drift",
    "family_hop",
    "family_cell",
    "family_counter",
    "family_commit",
    "family_modal",
)
PER_ARCHETYPE = 4
WIDTH = 320
HEIGHT = 240
HERO_STEP = 0.045
SPRITE_W_RANGE = (0.07, 0.13)
SPRITE_H_RANGE = (0.08, 0.13)
HAZARD_STEP = 0.07
TRACK_DT = 0.1
MIN_EDGE_GAP = 0.035
MANIFEST_NAME = "antishortcut_cpg_v3.jsonl"
ARCHIVE_NAME = "antishortcut_cpg_v3.tar.gz"
_DIRECTIONS: tuple[tuple[str, float, float], ...] = (
    ("ArrowRight", 1.0, 0.0),
    ("ArrowLeft", -1.0, 0.0),
    ("ArrowUp", 0.0, -1.0),
    ("ArrowDown", 0.0, 1.0),
)
_SHAPES: dict[str, tuple[str, ...]] = {
    "hero": ("ellipse", "rect", "diamond", "ellipse"),
    "hazard": ("diamond", "ellipse", "rect", "diamond"),
    "reward": ("ellipse", "diamond", "ellipse", "rect"),
    "neutral": ("rect", "ellipse", "rect", "diamond"),
    "ui_button": ("rect", "rect", "rect", "rect"),
}
_ROLE_ORDER: tuple[str, ...] = ("hero", "hazard", "reward", "ui_button", "neutral")
_CHROMA_BG = (15, 17, 21)
_MONO_DARK_BG = (14, 16, 20)
_MONO_LIGHT_BG = (230, 230, 226)
_MONO_DARK: dict[str, tuple[int, int, int]] = {
    "hero": (214, 212, 208),
    "hazard": (100, 98, 94),
    "reward": (244, 244, 242),
    "ui_button": (188, 186, 182),
    "neutral": (92, 94, 98),
}
_MONO_LIGHT: dict[str, tuple[int, int, int]] = {
    "hero": (22, 24, 26),
    "hazard": (54, 56, 60),
    "reward": (86, 82, 76),
    "ui_button": (40, 42, 46),
    "neutral": (112, 106, 98),
}
_TEXT_DARK = (12, 12, 14)
_TEXT_LIGHT = (236, 236, 234)
# entity_id, role, x, y, w, h, text. Centers stay clear of each other after a 0.045 hero step.
_LAYOUTS: dict[str, tuple[tuple[str, str, float, float, float, float, str], ...]] = {
    "constant_velocity": (
        ("hero", "hero", 0.30, 0.68, 0.08, 0.10, ""),
        ("hazard", "hazard", 0.74, 0.38, 0.07, 0.09, ""),
        ("reward", "reward", 0.78, 0.74, 0.06, 0.08, ""),
        ("neutral", "neutral", 0.20, 0.30, 0.07, 0.07, ""),
    ),
    "kinematic": (
        ("hero", "hero", 0.30, 0.72, 0.08, 0.10, ""),
        ("hazard", "hazard", 0.76, 0.72, 0.07, 0.09, ""),
        ("reward", "reward", 0.52, 0.34, 0.06, 0.08, ""),
        ("neutral", "neutral", 0.22, 0.34, 0.07, 0.07, ""),
    ),
    "grid": (
        ("hero", "hero", 0.36, 0.66, 0.08, 0.10, ""),
        ("hazard", "hazard", 0.74, 0.40, 0.07, 0.09, ""),
        ("reward", "reward", 0.78, 0.72, 0.06, 0.08, ""),
        ("neutral", "neutral", 0.16, 0.40, 0.07, 0.07, ""),
    ),
    "incremental": (
        ("mine", "ui_button", 0.28, 0.38, 0.20, 0.12, "MINE"),
        ("sell", "ui_button", 0.72, 0.38, 0.20, 0.12, "SELL"),
        ("counter", "neutral", 0.50, 0.16, 0.07, 0.07, ""),
        ("hero", "hero", 0.24, 0.78, 0.08, 0.10, ""),
        ("reward", "reward", 0.66, 0.74, 0.06, 0.08, ""),
    ),
    "turn_based": (
        ("hero", "hero", 0.34, 0.62, 0.08, 0.10, ""),
        ("hazard", "hazard", 0.74, 0.62, 0.07, 0.09, ""),
        ("reward", "reward", 0.34, 0.26, 0.06, 0.08, ""),
        ("neutral", "neutral", 0.74, 0.26, 0.07, 0.07, ""),
    ),
    "ui_stack": (
        ("continue", "ui_button", 0.30, 0.38, 0.20, 0.12, "CONTINUE"),
        ("back", "ui_button", 0.70, 0.38, 0.20, 0.12, "BACK"),
        ("reward", "reward", 0.50, 0.16, 0.06, 0.08, ""),
        ("neutral", "neutral", 0.50, 0.58, 0.07, 0.07, ""),
        ("hero", "hero", 0.28, 0.80, 0.08, 0.10, ""),
        ("hazard", "hazard", 0.74, 0.80, 0.07, 0.09, ""),
    ),
}
if set(_LAYOUTS) != set(ARCHETYPES) or len(FAMILIES) != len(ARCHETYPES) or len(ARCHETYPES) != 6:
    raise RuntimeError("anti-shortcut layouts drifted from the six CPG archetypes")


def _far(color: tuple[int, int, int]) -> None:
    limit = COLOR_MATCH_TOLERANCE + 16.0
    for role, canon in FIXED_ROLE_COLORS.items():
        distance = math.dist(color, canon)
        if distance <= limit:
            raise RuntimeError(f"{color} is only {distance:.1f} from the fixed {role} color")


def _swapped(shift: int) -> dict[str, tuple[int, int, int]]:
    return {role: FIXED_ROLE_COLORS[_ROLE_ORDER[(index + shift) % len(_ROLE_ORDER)]] for index, role in enumerate(_ROLE_ORDER)}


for _shift in (1, 2, 3, 4):
    _palette = _swapped(_shift)
    if any(_palette[role] == FIXED_ROLE_COLORS[role] for role in _ROLE_ORDER):
        raise RuntimeError(f"color shift {_shift} leaves a role on its canonical color")
for _color in (*_MONO_DARK.values(), *_MONO_LIGHT.values(), _MONO_DARK_BG, _MONO_LIGHT_BG, _CHROMA_BG, _TEXT_DARK, _TEXT_LIGHT):
    _far(_color)
for _color in (*_MONO_DARK.values(), *_MONO_LIGHT.values()):
    _far(tuple(channel // 3 for channel in _color))


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue()


def _iou(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    ax0, ay0 = a["x"] - a["w"] / 2.0, a["y"] - a["h"] / 2.0
    ax1, ay1 = a["x"] + a["w"] / 2.0, a["y"] + a["h"] / 2.0
    bx0, by0 = b["x"] - b["w"] / 2.0, b["y"] - b["h"] / 2.0
    bx1, by1 = b["x"] + b["w"] / 2.0, b["y"] + b["h"] / 2.0
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0.0 else 0.0


def _edge_gap(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    ax0, ay0 = a["x"] - a["w"] / 2.0, a["y"] - a["h"] / 2.0
    ax1, ay1 = a["x"] + a["w"] / 2.0, a["y"] + a["h"] / 2.0
    bx0, by0 = b["x"] - b["w"] / 2.0, b["y"] - b["h"] / 2.0
    bx1, by1 = b["x"] + b["w"] / 2.0, b["y"] + b["h"] / 2.0
    dx = max(bx0 - ax1, ax0 - bx1)
    dy = max(by0 - ay1, ay0 - by1)
    if dx > 0.0 and dy > 0.0:
        return math.hypot(dx, dy)
    return max(dx, dy)


def _inside(box: Mapping[str, float]) -> bool:
    return (
        box["w"] > 0.02 and box["h"] > 0.02
        and box["x"] - box["w"] / 2.0 >= 0.01 and box["y"] - box["h"] / 2.0 >= 0.01
        and box["x"] + box["w"] / 2.0 <= 0.99 and box["y"] + box["h"] / 2.0 <= 0.99
    )


def _step_toward(src: tuple[float, float], dst: tuple[float, float], step: float) -> tuple[float, float]:
    dx, dy = dst[0] - src[0], dst[1] - src[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return src
    scale = min(step, dist * 0.45)
    return src[0] + dx / dist * scale, src[1] + dy / dist * scale


def _palette_for(mode: int) -> tuple[str, dict[str, tuple[int, int, int]], tuple[int, int, int]]:
    if mode < 4:
        return f"swap_{mode + 1}", _swapped(mode + 1), _CHROMA_BG
    if mode == 4:
        return "mono_dark", dict(_MONO_DARK), _MONO_DARK_BG
    return "mono_invert", dict(_MONO_LIGHT), _MONO_LIGHT_BG


def _context_color(bg: tuple[int, int, int]) -> tuple[int, int, int]:
    delta = 8 if sum(bg) < 380 else -8
    return tuple(int(min(255, max(0, channel + delta))) for channel in bg)


def _entities(archetype: str, variant: int, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, str]:
    rng = random.Random(f"antishortcut:{seed}:{archetype}:{variant}")
    jx, jy = rng.uniform(-0.008, 0.008), rng.uniform(-0.008, 0.008)
    key, ax, ay = _DIRECTIONS[variant]
    # Per-sample mirroring keeps edge gaps but stops a role from owning a screen region.
    flip_x, flip_y = rng.random() < 0.5, rng.random() < 0.5
    prev = []
    for entity_id, role, x, y, width, height, text in _LAYOUTS[archetype]:
        x, y = (1.0 - x if flip_x else x), (1.0 - y if flip_y else y)
        # Role-independent sprite size: every role draws from one shared distribution so
        # box geometry alone cannot identify the role (audit geometry-only probe).
        width, height = rng.uniform(*SPRITE_W_RANGE), rng.uniform(*SPRITE_H_RANGE)
        prev.append({
            "entity_id": entity_id,
            "role": role,
            "x": x + jx,
            "y": y + jy,
            "w": width,
            "h": height,
            "text": text,
            "shape": _SHAPES[role][variant],
        })
    hero = next(item for item in prev if item["role"] == "hero")
    hero_curr = (hero["x"] + ax * HERO_STEP, hero["y"] + ay * HERO_STEP)
    collected = variant % 2 == 1
    curr = []
    for item in prev:
        moved = dict(item)
        if item["role"] == "hero":
            moved["x"], moved["y"] = hero_curr
        elif item["role"] == "hazard":
            moved["x"], moved["y"] = _step_toward((item["x"], item["y"]), hero_curr, HAZARD_STEP)
        elif item["role"] == "reward" and collected:
            continue
        curr.append(moved)
    pickup = "collected" if collected else "static"
    return prev, curr, key, pickup


def _check_layout(sample_id: str, entities: list[dict[str, Any]]) -> None:
    for item in entities:
        if not _inside(item):
            raise ValueError(f"{sample_id} {item['entity_id']} leaves the frame at {(item['x'], item['y'])}")
    for index, left in enumerate(entities):
        for right in entities[index + 1:]:
            gap = _edge_gap(left, right)
            if gap < MIN_EDGE_GAP:
                raise ValueError(f"{sample_id} {left['entity_id']} and {right['entity_id']} are {gap:.3f} apart")


def _paint(entities: list[dict[str, Any]], fills: Mapping[str, tuple[int, int, int]], bg: tuple[int, int, int],
           archetype: str) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), bg)
    draw = ImageDraw.Draw(image)
    context = _context_color(bg)
    if archetype == "grid":
        for gx in range(36, WIDTH - 20, 40):
            draw.line([(gx, 28), (gx, HEIGHT - 18)], fill=context)
        for gy in range(36, HEIGHT - 16, 40):
            draw.line([(28, gy), (WIDTH - 28, gy)], fill=context)
    elif archetype == "kinematic":
        top = int(HEIGHT * 0.90)
        draw.rectangle([0, top, WIDTH, HEIGHT], fill=context)
    for item in entities:
        cx, cy = int(round(item["x"] * (WIDTH - 1))), int(round(item["y"] * (HEIGHT - 1)))
        bw, bh = max(8, int(round(item["w"] * WIDTH))), max(8, int(round(item["h"] * HEIGHT)))
        box = [cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2]
        fill = fills[item["role"]]
        outline = tuple(channel // 3 for channel in fill)
        shape = item["shape"]
        if shape == "ellipse":
            draw.ellipse(box, fill=fill, outline=outline)
        elif shape == "diamond":
            draw.polygon([(cx, box[1]), (box[2], cy), (cx, box[3]), (box[0], cy)], fill=fill, outline=outline)
        else:
            draw.rectangle(box, fill=fill, outline=outline)
        if item["text"]:
            ink = _TEXT_DARK if sum(fill) > 380 else _TEXT_LIGHT
            draw.text((box[0] + 4, cy - 4), item["text"], fill=ink)
    return image


def _box_from_det(det: tuple[Any, ...]) -> dict[str, float]:
    x, y, w, h, area, _bgr = det
    return {"x": float(x), "y": float(y), "w": float(w), "h": float(h), "area": float(area)}


def _plain_det(det: tuple[Any, ...]) -> tuple[Any, ...]:
    x, y, w, h, area, bgr = det
    return (float(x), float(y), float(w), float(h), float(area), (int(bgr[0]), int(bgr[1]), int(bgr[2])))


def _extract(mod: NeuralVirtualMod, rgb: np.ndarray) -> tuple[list[tuple[Any, ...]], list[dict[str, float]], list[Any], np.ndarray, np.ndarray]:
    """Run production connected components on a flat-field difference plus static proposals."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    flat = np.full_like(gray, int(np.median(gray)))
    detections, _ratio = mod._detect_moving_blobs(flat, gray, bgr, 0.0, 0.0)
    proposals = mod._detect_static_proposals(gray, bgr, max_items=16)
    plain = [_plain_det(det) for det in detections]
    return plain, [_box_from_det(det) for det in plain], proposals, gray, bgr


def _link_tracks(mod: NeuralVirtualMod, boxes: list[dict[str, float]]) -> list[Any]:
    live = [track for track in mod._tracks.values() if track.missed == 0]
    linked = []
    used: set[int] = set()
    for box in boxes:
        best, best_distance = None, 1e9
        for track in live:
            if track.eid in used:
                continue
            distance = math.hypot(track.x - box["x"], track.y - box["y"])
            if distance < best_distance:
                best, best_distance = track, distance
        if best is None or best_distance > 1e-6:
            raise RuntimeError("connected-component track did not land on its detection")
        used.add(best.eid)
        linked.append(best)
    return linked


def _match(boxes: list[dict[str, float]], oracles: list[dict[str, Any]], threshold: float) -> list[tuple[int, int, float]]:
    pairs = [(_iou(box, oracle), index, oracle_index) for index, box in enumerate(boxes) for oracle_index, oracle in enumerate(oracles)]
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_boxes: set[int] = set()
    used_oracles: set[int] = set()
    matched = []
    for score, index, oracle_index in pairs:
        if score < threshold or index in used_boxes or oracle_index in used_oracles:
            continue
        used_boxes.add(index)
        used_oracles.add(oracle_index)
        matched.append((index, oracle_index, score))
    return matched


def _kind_hint(box: Mapping[str, float], proposals: list[Any]) -> str:
    best, best_score = "entity", 0.25
    for proposal in proposals:
        score = _iou(box, {"x": float(proposal.x), "y": float(proposal.y), "w": float(proposal.w), "h": float(proposal.h)})
        if score > best_score and proposal.kind_hint in {"entity", "salient_object", "ui_rect"}:
            best, best_score = proposal.kind_hint, score
    return best


def _oracle_view(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "role": item["role"],
        "x": round(float(item["x"]), 4),
        "y": round(float(item["y"]), 4),
        "w": round(float(item["w"]), 4),
        "h": round(float(item["h"]), 4),
    }


def _candidates(sample_id: str, prev_rgb: np.ndarray, curr_rgb: np.ndarray, prev_entities: list[dict[str, Any]],
                curr_entities: list[dict[str, Any]], action: tuple[float, float]) -> tuple[list[dict[str, Any]], dict[str, str], list[dict[str, Any]], dict[str, Any]]:
    mod = NeuralVirtualMod(proc_width=256, max_entities=32)
    prev_dets, prev_boxes, _prev_static, prev_gray, _prev_bgr = _extract(mod, prev_rgb)
    curr_dets, curr_boxes, curr_static, curr_gray, curr_bgr = _extract(mod, curr_rgb)
    _motion_dets, motion_ratio = mod._detect_moving_blobs(prev_gray, curr_gray, curr_bgr, 0.0, 0.0)
    prev_oracles = [_oracle_view(item) | {"entity_id": item["entity_id"], "text": item["text"]} for item in prev_entities]
    curr_oracles = [_oracle_view(item) | {"entity_id": item["entity_id"], "text": item["text"]} for item in curr_entities]
    mod._update_tracks(prev_dets, TRACK_DT, action)
    prev_tracks = _link_tracks(mod, prev_boxes)
    prev_matched = _match(prev_boxes, prev_oracles, MATCH_IOU)
    eid_of = {prev_oracles[oracle_index]["entity_id"]: prev_tracks[index].eid for index, oracle_index, _score in prev_matched}
    mod._update_tracks(curr_dets, TRACK_DT, action)
    curr_tracks = _link_tracks(mod, curr_boxes)
    curr_matched = _match(curr_boxes, curr_oracles, MATCH_IOU)
    if len(curr_matched) != len(curr_oracles) or len(prev_matched) != len(prev_oracles):
        raise ValueError(
            f"{sample_id} detector recall curr {len(curr_matched)}/{len(curr_oracles)} "
            f"prev {len(prev_matched)}/{len(prev_oracles)} components={len(curr_boxes)}"
        )
    marks = []
    truth: dict[str, str] = {}
    ious = []
    for index, oracle_index, score in sorted(curr_matched, key=lambda item: curr_tracks[item[0]].eid):
        oracle = curr_oracles[oracle_index]
        track = curr_tracks[index]
        if eid_of.get(oracle["entity_id"]) != track.eid or track.age < 2:
            raise ValueError(f"{sample_id} lost id continuity for {oracle['entity_id']}")
        box = curr_boxes[index]
        published = {key: round(float(box[key]), 4) for key in ("x", "y", "w", "h")}
        rounded_score = _iou(published, oracle)
        if rounded_score < MATCH_IOU:
            raise ValueError(f"{sample_id} rounded candidate for {oracle['entity_id']} fell below IoU {MATCH_IOU}")
        kind = _kind_hint(box, curr_static)
        if kind in ALLOWED_ROLES:
            raise ValueError(f"{sample_id} detector kind leaked a role label")
        mark_id = f"M{track.eid}"
        marks.append({
            "mark_id": mark_id,
            "x": published["x"],
            "y": published["y"],
            "w": published["w"],
            "h": published["h"],
            "vx": round(float(track.vx), 4),
            "vy": round(float(track.vy), 4),
            "kind_hint": kind,
            "text": oracle["text"],
        })
        truth[mark_id] = oracle["role"]
        ious.append(rounded_score)
    stored_oracles = [{key: oracle[key] for key in ("role", "x", "y", "w", "h")} for oracle in curr_oracles]
    stats = {
        "candidate_recall": 1.0,
        "id_continuity": 1.0,
        "iou_matched_marks": len(marks),
        "match_iou_mean": round(sum(ious) / len(ious), 4),
        "motion_ratio": round(float(motion_ratio), 4),
        "component_count": len(curr_boxes),
    }
    return marks, truth, stored_oracles, stats


def _world(archetype: str, family_id: str, key: str, pickup: str, has_hazard: bool) -> dict[str, Any]:
    world: dict[str, Any] = {
        "bucket": archetype,
        "family_id": family_id,
        "model_class_hint": archetype,
        "modal_open": archetype == "ui_stack",
        "awaiting_commit": False,
        "last_action": key,
        "pickup_state": pickup,
        "capabilities": ["keyboard", "mouse"] if archetype in {"ui_stack", "incremental"} else ["keyboard"],
        "hazard_imminent": "TRUE" if has_hazard else "FALSE",
        "hero_locked": "TRUE",
        "input_effect_seen": "TRUE",
        "target_visible": "TRUE" if pickup == "static" else "FALSE",
    }
    if archetype == "kinematic":
        world["on_ground"] = "TRUE"
    elif archetype == "grid":
        world["lane_aligned"] = "TRUE"
    elif archetype == "incremental":
        world["bought"] = "FALSE"
    elif archetype == "turn_based":
        world["animation_active"] = "TRUE"
    return world


def _check_cues(sample_id: str, marks: list[dict[str, Any]], truth: Mapping[str, str], key: str, ax: float, ay: float) -> None:
    by_role: dict[str, list[dict[str, Any]]] = {}
    for mark in marks:
        by_role.setdefault(truth[mark["mark_id"]], []).append(mark)
    hero = by_role["hero"][0]
    alignment = hero["vx"] * ax + hero["vy"] * ay
    if alignment <= 0.12:
        raise ValueError(f"{sample_id} hero velocity does not follow {key}")
    for role, group in by_role.items():
        if role in {"hero", "hazard"}:
            continue
        if any(abs(mark["vx"]) > 0.05 or abs(mark["vy"]) > 0.05 for mark in group):
            raise ValueError(f"{sample_id} {role} candidate is not static")
    if "hazard" in by_role:
        hazard = by_role["hazard"][0]
        closing = (hazard["x"] - hero["x"]) * (hazard["vx"] - hero["vx"]) + (hazard["y"] - hero["y"]) * (hazard["vy"] - hero["vy"])
        if closing >= -1e-3:
            raise ValueError(f"{sample_id} hazard is not on a closing trajectory")


def _row(archetype_index: int, variant: int, seed: int) -> tuple[dict[str, Any], bytes, bytes, bytes]:
    archetype = ARCHETYPES[archetype_index]
    family_id = FAMILIES[(archetype_index + variant) % len(FAMILIES)]
    sample_id = f"acpg_{family_id}_{archetype}_{variant:02d}"
    prev_entities, curr_entities, key, pickup = _entities(archetype, variant, seed)
    _check_layout(sample_id, prev_entities)
    _check_layout(sample_id, curr_entities)
    _ax = _DIRECTIONS[variant][1]
    _ay = _DIRECTIONS[variant][2]
    palette_id, fills, bg = _palette_for((seed + archetype_index * PER_ARCHETYPE + variant) % 6)
    prev_image = _paint(prev_entities, fills, bg, archetype)
    curr_image = _paint(curr_entities, fills, bg, archetype)
    marks, truth, oracles, stats = _candidates(
        sample_id, np.asarray(prev_image), np.asarray(curr_image), prev_entities, curr_entities, (_ax, _ay),
    )
    _check_cues(sample_id, marks, truth, key, _ax, _ay)
    prev_bytes = _png_bytes(prev_image)
    raw = _png_bytes(curr_image)
    with Image.open(io.BytesIO(raw)) as loaded:
        som, mark_map = render_som(loaded.convert("RGB"), marks)
    som_bytes = _png_bytes(som)
    if set(mark_map) != set(truth):
        raise ValueError(f"{sample_id} som marks do not match detector ids")
    has_hazard = any(role == "hazard" for role in truth.values())
    row = {
        "sample_id": sample_id,
        "schema": "antishortcut_cpg_v3",
        "bucket": archetype,
        "family_id": family_id,
        "archetype": archetype,
        "expected_model_class": archetype,
        "palette_id": palette_id,
        "seed": seed,
        "raw_image": f"raw/{sample_id}.png",
        "prev_image": f"prev/{sample_id}.png",
        "som_image": f"som/{sample_id}.png",
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "prev_sha256": hashlib.sha256(prev_bytes).hexdigest(),
        "world_summary": _world(archetype, family_id, key, pickup, has_hazard),
        "marks": marks,
        "mark_map": mark_map,
        "truth_roles": truth,
        "oracle_boxes": oracles,
        "temporal": {
            "frames": 2,
            "last_action": key,
            "hero_follows_action": True,
            "hazard_closing": has_hazard,
            "pickup": pickup,
        },
        "candidate_source": "neural_virtual_mod_connected_components",
        "candidate_recall": stats["candidate_recall"],
        "id_continuity": stats["id_continuity"],
        "iou_matched_marks": stats["iou_matched_marks"],
        "match_iou_mean": stats["match_iou_mean"],
        "motion_component_ratio": stats["motion_ratio"],
        "component_count": stats["component_count"],
    }
    return row, prev_bytes, raw, som_bytes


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


def build_corpus(out_dir: Path, *, seed: int = 15) -> dict[str, Any]:
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    out_dir.mkdir(parents=True, exist_ok=True)
    for folder in ("prev", "raw", "som"):
        (out_dir / folder).mkdir(exist_ok=True)
    rows = []
    images: list[bytes] = []
    members: list[tuple[str, bytes]] = []
    for archetype_index in range(len(ARCHETYPES)):
        for variant in range(PER_ARCHETYPE):
            row, prev, raw, som = _row(archetype_index, variant, seed)
            (out_dir / row["prev_image"]).write_bytes(prev)
            (out_dir / row["raw_image"]).write_bytes(raw)
            (out_dir / row["som_image"]).write_bytes(som)
            rows.append(row)
            images.extend((prev, raw, som))
    manifest = "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows).encode("utf-8")
    manifest_path = out_dir / MANIFEST_NAME
    manifest_path.write_bytes(manifest)
    members.append((MANIFEST_NAME, manifest))
    for row, offset in zip(rows, range(0, len(images), 3)):
        members.append((row["prev_image"], images[offset]))
        members.append((row["raw_image"], images[offset + 1]))
        members.append((row["som_image"], images[offset + 2]))
    archive = _archive(members)
    archive_path = out_dir / ARCHIVE_NAME
    archive_path.write_bytes(archive)
    return {
        "manifest": str(manifest_path),
        "archive": str(archive_path),
        "samples": len(rows),
        "families": list(FAMILIES),
        "archetypes": list(ARCHETYPES),
        "per_family": {family: PER_ARCHETYPE for family in FAMILIES},
        "per_archetype": {archetype: PER_ARCHETYPE for archetype in ARCHETYPES},
        "corpus_sha256": corpus_sha256(manifest, images, archive),
        "seed": seed,
    }


def _prompt_problems(row: Mapping[str, Any]) -> list[str]:
    problems = []
    sample = row["sample_id"]
    mark_map = row["mark_map"]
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
    if row["world_summary"].get("model_class_hint") not in ARCHETYPES:
        problems.append(f"{sample} model class is not a CPG archetype")
    return problems


def validate_corpus(out_dir: Path) -> list[str]:
    problems = []
    manifest_path = out_dir / MANIFEST_NAME
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = len(ARCHETYPES) * PER_ARCHETYPE
    if len(rows) != expected or len({row["sample_id"] for row in rows}) != len(rows):
        problems.append(f"expected {expected} unique samples, found {len(rows)}")
    families = {row.get("family_id") for row in rows}
    archetypes = {row.get("archetype") for row in rows}
    if families != set(FAMILIES) or archetypes != set(ARCHETYPES):
        problems.append(f"families {sorted(str(item) for item in families)} archetypes {sorted(str(item) for item in archetypes)}")
    for row in rows:
        sample = row["sample_id"]
        if set(row["truth_roles"].values()) - ALLOWED_ROLES or set(row["truth_roles"]) != {mark["mark_id"] for mark in row["marks"]}:
            problems.append(f"{sample} has invalid truth roles")
        if row.get("candidate_source") != "neural_virtual_mod_connected_components":
            problems.append(f"{sample} marks are not production candidates")
        if float(row.get("candidate_recall", 0.0)) < 1.0 or float(row.get("id_continuity", 0.0)) < 1.0:
            problems.append(f"{sample} recall or id continuity dropped")
        raw_path = out_dir / row["raw_image"]
        prev_path = out_dir / row["prev_image"]
        som_path = out_dir / row["som_image"]
        raw_bytes = raw_path.read_bytes()
        prev_bytes = prev_path.read_bytes()
        if hashlib.sha256(raw_bytes).hexdigest() != row["raw_sha256"] or hashlib.sha256(prev_bytes).hexdigest() != row["prev_sha256"]:
            problems.append(f"{sample} image hash mismatch")
        if raw_bytes == prev_bytes or som_path.stat().st_size <= 0:
            problems.append(f"{sample} prev/curr frames are not a real pair")
        with Image.open(io.BytesIO(raw_bytes)) as raw_image, Image.open(io.BytesIO(prev_bytes)) as prev_image:
            raw_rgb = raw_image.convert("RGB")
            prev_rgb = prev_image.convert("RGB")
            if raw_rgb.size != (WIDTH, HEIGHT) or prev_rgb.size != (WIDTH, HEIGHT) or raw_image.format != "PNG":
                problems.append(f"{sample} png size is {raw_rgb.size}")
            _som, mark_map = render_som(raw_rgb, row["marks"])
            if set(mark_map) != set(row["truth_roles"]):
                problems.append(f"{sample} som boxes do not match marks")
        held = dict(row)
        held["mark_map"] = mark_map
        problems.extend(_prompt_problems(held))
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


def self_check(*, seed: int = 15) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="antishortcut-cpg-") as first, tempfile.TemporaryDirectory(prefix="antishortcut-cpg-") as second:
        left = build_corpus(Path(first), seed=seed)
        right = build_corpus(Path(second), seed=seed)
        problems = [] if left["corpus_sha256"] == right["corpus_sha256"] else ["generation is not deterministic"]
        problems.extend(validate_corpus(Path(first)))
        try:
            report = audit_corpus(Path(first) / MANIFEST_NAME)
        except Exception as exc:
            problems.append(f"shortcut audit failed: {exc}")
            report = {}
        else:
            if not report["shortcut_resistant"] or float(report["color_shortcut_macro_f1"]) >= 0.55:
                problems.append(f"color shortcut still solves the corpus: {report['color_shortcut_macro_f1']}")
            if float(report["candidate_recall_mean"]) < 0.9 or int(report["family_count"]) < len(FAMILIES):
                problems.append(
                    f"recall {report['candidate_recall_mean']} families {report['family_count']}"
                )
    return {
        "ok": not problems,
        "problems": problems,
        "samples": len(ARCHETYPES) * PER_ARCHETYPE,
        "families": list(FAMILIES),
        "archetypes": list(ARCHETYPES),
        "corpus_sha256": left["corpus_sha256"],
        "deterministic": left["corpus_sha256"] == right["corpus_sha256"],
        "shortcut_resistant": bool(report.get("shortcut_resistant")),
        "color_shortcut_macro_f1": report.get("color_shortcut_macro_f1"),
        "candidate_recall_mean": report.get("candidate_recall_mean"),
        "family_count": report.get("family_count"),
        "oracle_box_dependency": report.get("oracle_box_dependency"),
        "seed": seed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=15)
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
