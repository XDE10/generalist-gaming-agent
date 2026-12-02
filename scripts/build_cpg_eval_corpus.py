"""Build a deterministic 48-sample dual-arm (No-SoM vs SoM) CPG+role evaluation corpus.

Generates 6 balanced mechanism buckets x 8 scenes = 48 samples (covering survival_evade,
modal_draft_card, grid_maze, incremental_shop, platform_kinematic, pointer_aim_shooter),
saving both raw PNG and rendered SoM PNG alongside canonical mark_map and ground-truth roles.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.game_compiler.som import render_som

BUCKETS: tuple[tuple[str, str], ...] = (
    ("survival_evade", "constant_velocity"),
    ("modal_draft_card", "ui_stack"),
    ("grid_maze", "grid"),
    ("incremental_shop", "incremental"),
    ("platform_kinematic", "kinematic"),
    ("pointer_aim_shooter", "constant_velocity"),
)

_ROLE_FILLS = {
    "hero": (50, 220, 130),
    "hazard": (235, 65, 65),
    "reward": (245, 205, 45),
    "ui_button": (70, 165, 240),
    "neutral": (125, 135, 150),
}


def _draw_scene(bucket: str, idx: int, rng: random.Random) -> tuple[Image.Image, list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    w, h = 640, 480
    bg = (14 + (idx * 5) % 24, 18 + (idx * 7) % 24, 28 + (idx * 9) % 28)
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # HUD bar
    draw.rectangle([0, 0, w, 34], fill=(10, 12, 18))
    draw.text((14, 10), f"SCORE: {idx * 120 + rng.randint(0, 90)}   HP: {rng.randint(1, 5)}", fill=(235, 240, 245))

    marks: list[dict[str, Any]] = []
    truth: dict[str, str] = {}
    mid_counter = 1

    def add_obj(role: str, x: float, y: float, ow: float, oh: float, vx: float = 0.0, vy: float = 0.0,
                kind_hint: str = "entity", text: str = "", shape: str = "rect") -> None:
        nonlocal mid_counter
        mid = f"M{mid_counter}"
        mid_counter += 1
        cx, cy = int(x * w), int(y * h)
        bw, bh = max(14, int(ow * w)), max(14, int(oh * h))
        x0, y0, x1, y1 = cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2
        fill = _ROLE_FILLS[role]
        if shape == "ellipse":
            draw.ellipse([x0, y0, x1, y1], fill=fill, outline=(250, 250, 250), width=2)
        elif shape == "diamond":
            draw.polygon([(cx, y0), (x1, cy), (cx, y1), (x0, cy)], fill=fill, outline=(255, 255, 255))
        else:
            draw.rectangle([x0, y0, x1, y1], fill=fill, outline=(240, 245, 250), width=2)
        if text:
            draw.text((x0 + 6, cy - 5), text, fill=(10, 12, 18))
        marks.append({
            "mark_id": mid, "x": round(x, 4), "y": round(y, 4), "w": round(ow, 4), "h": round(oh, 4),
            "vx": round(vx, 4), "vy": round(vy, 4), "kind_hint": kind_hint, "text": text,
        })
        truth[mid] = role

    if bucket == "survival_evade":
        add_obj("hero", rng.uniform(0.25, 0.75), rng.uniform(0.55, 0.8), 0.06, 0.07, kind_hint="entity", shape="ellipse")
        for _ in range(3):
            add_obj("hazard", rng.uniform(0.15, 0.85), rng.uniform(0.18, 0.55), 0.06, 0.06,
                    vx=rng.uniform(-0.18, 0.18), vy=rng.uniform(0.08, 0.25), kind_hint="entity", shape="diamond")
        add_obj("reward", rng.uniform(0.15, 0.85), rng.uniform(0.25, 0.75), 0.05, 0.05, kind_hint="salient_object", shape="ellipse")
        add_obj("neutral", rng.uniform(0.12, 0.88), rng.uniform(0.2, 0.85), 0.05, 0.05, kind_hint="entity")
        world = {"bucket": bucket, "modal_open": False, "capabilities": ["keyboard"], "controls": ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]}
    elif bucket == "modal_draft_card":
        draw.rectangle([70, 70, w - 70, h - 60], fill=(28, 34, 48), outline=(220, 225, 235), width=2)
        draw.text((220, 86), "CHOOSE ONE UPGRADE", fill=(255, 230, 120))
        labels = ["+25% DMG", "SHIELD", "SPEED"]
        for c_i, lbl in enumerate(labels):
            add_obj("ui_button", 0.25 + c_i * 0.25, 0.52, 0.18, 0.34, kind_hint="ui_rect", text=lbl)
        add_obj("ui_button", 0.50, 0.82, 0.20, 0.09, kind_hint="ui_rect", text="CONFIRM")
        add_obj("neutral", 0.15, 0.18, 0.06, 0.06, kind_hint="entity")
        world = {"bucket": bucket, "modal_open": True, "capabilities": ["mouse", "keyboard"], "controls": ["mouse", "Enter"]}
    elif bucket == "grid_maze":
        for gx in range(80, w - 60, 64):
            draw.line([(gx, 60), (gx, h - 40)], fill=(45, 52, 68), width=1)
        for gy in range(60, h - 20, 64):
            draw.line([(80, gy), (w - 80, gy)], fill=(45, 52, 68), width=1)
        add_obj("hero", 0.22 + rng.randint(0, 2) * 0.1, 0.35 + rng.randint(0, 2) * 0.13, 0.07, 0.09, kind_hint="entity", shape="ellipse")
        add_obj("reward", 0.72, 0.28 + rng.randint(0, 3) * 0.13, 0.07, 0.09, kind_hint="salient_object", shape="diamond")
        add_obj("hazard", 0.48, 0.35 + rng.randint(0, 2) * 0.13, 0.07, 0.09, vx=0.05, kind_hint="entity")
        add_obj("neutral", 0.36, 0.65, 0.08, 0.10, kind_hint="entity")
        world = {"bucket": bucket, "modal_open": False, "grid_valid_dirs": ["up", "right", "down"], "capabilities": ["keyboard"]}
    elif bucket == "incremental_shop":
        add_obj("ui_button", 0.22, 0.42, 0.24, 0.14, kind_hint="ui_rect", text="MINE ORE")
        add_obj("ui_button", 0.22, 0.64, 0.24, 0.14, kind_hint="ui_rect", text="SELL ALL")
        add_obj("ui_button", 0.72, 0.36, 0.28, 0.12, kind_hint="ui_rect", text="DRILL +1 (50)")
        add_obj("ui_button", 0.72, 0.56, 0.28, 0.12, kind_hint="ui_rect", text="AUTO BOT (120)")
        add_obj("neutral", 0.50, 0.22, 0.10, 0.07, kind_hint="salient_object")
        world = {"bucket": bucket, "modal_open": False, "capabilities": ["mouse"], "controls": ["mouse"]}
    elif bucket == "platform_kinematic":
        draw.rectangle([0, int(h * 0.78), w, h], fill=(55, 65, 82))
        add_obj("hero", 0.20 + rng.uniform(0.0, 0.15), 0.71, 0.06, 0.10, vx=0.10, kind_hint="entity")
        add_obj("hazard", 0.55 + rng.uniform(-0.08, 0.15), 0.73, 0.06, 0.08, vx=-0.18, kind_hint="entity", shape="diamond")
        add_obj("hazard", 0.82, 0.73, 0.06, 0.08, vx=-0.15, kind_hint="entity", shape="diamond")
        add_obj("reward", 0.52, 0.48, 0.05, 0.06, kind_hint="salient_object", shape="ellipse")
        world = {"bucket": bucket, "modal_open": False, "on_ground": True, "capabilities": ["keyboard"], "controls": ["ArrowRight", "Space"]}
    else:  # pointer_aim_shooter
        add_obj("hero", 0.50, 0.52, 0.07, 0.08, kind_hint="entity", shape="ellipse")
        for _ in range(3):
            ang = rng.uniform(0, 6.28)
            rx = max(0.12, min(0.88, 0.50 + 0.34 * (1 if ang < 3.14 else -1) * rng.uniform(0.4, 1.0)))
            ry = max(0.18, min(0.84, 0.50 + 0.30 * (1 if (idx % 2 == 0) else -1) * rng.uniform(0.3, 1.0)))
            add_obj("hazard", rx, ry, 0.06, 0.07, vx=(0.5 - rx) * 0.35, vy=(0.52 - ry) * 0.35, kind_hint="entity", shape="diamond")
        add_obj("reward", rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8), 0.05, 0.05, kind_hint="salient_object", shape="ellipse")
        world = {"bucket": bucket, "modal_open": False, "capabilities": ["keyboard", "mouse"], "controls": ["w", "a", "s", "d", "mouse"]}

    return img, marks, truth, world


def build_corpus(out_dir: Path, *, seed: int = 42, per_bucket: int = 8) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    som_dir = out_dir / "som"
    raw_dir.mkdir(exist_ok=True)
    som_dir.mkdir(exist_ok=True)
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for bucket, expected_model in BUCKETS:
        for i in range(per_bucket):
            sample_id = f"cpg48_{bucket}_{i:02d}"
            raw_img, marks, truth, world = _draw_scene(bucket, i, rng)
            som_img, mark_map = render_som(raw_img, marks)
            raw_rel = f"raw/{sample_id}.png"
            som_rel = f"som/{sample_id}.png"
            raw_img.save(out_dir / raw_rel)
            som_img.save(out_dir / som_rel)
            raw_sha = hashlib.sha256((out_dir / raw_rel).read_bytes()).hexdigest()
            rows.append({
                "sample_id": sample_id,
                "bucket": bucket,
                "expected_model_class": expected_model,
                "raw_image": raw_rel,
                "som_image": som_rel,
                "raw_sha256": raw_sha,
                "world_summary": world,
                "marks": marks,
                "mark_map": mark_map,
                "truth_roles": truth,
            })
    manifest_path = out_dir / "cpg_eval_48.jsonl"
    manifest_path.write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n", encoding="utf-8")
    return {"manifest": str(manifest_path), "samples": len(rows), "buckets": len(BUCKETS)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "cpg_eval_48")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-bucket", type=int, default=8)
    args = ap.parse_args()
    print(json.dumps(build_corpus(args.out, seed=args.seed, per_bucket=args.per_bucket), indent=2))
