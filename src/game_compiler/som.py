"""Set-of-Marks (SoM) overlay renderer and paired No-SoM vs SoM CPG evaluation contract.

Pure PIL + NumPy, CPU-only (<3 ms per frame), zero external network or heavy dependencies.
Used by Wave 10.1 Blackwell 96 GB dual-arm CPG model selection (`--cpg-eval`) and
downstream VLM->CPG compilation.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Collection, Mapping, Sequence

from PIL import Image, ImageDraw

from .compiler import contains_raw_coordinates, decode_json_output
from .dsl import DSLValidationError
from .policy_engine import (
    ALLOWED_ACTION_KINDS,
    ALLOWED_FACTS,
    MODEL_CLASSES,
    SCHEMA_VERSION as CPG_SCHEMA_VERSION,
    validate_policy_spec,
)

ALLOWED_ROLES: frozenset[str] = frozenset({
    "hero",
    "hazard",
    "reward",
    "ui_button",
    "neutral",
})

MAX_SOM_MARKS = 24

_KIND_COLORS: dict[str, tuple[int, int, int]] = {
    "hero": (0, 230, 118),
    "hazard": (255, 68, 68),
    "reward": (255, 214, 0),
    "ui_rect": (64, 196, 255),
    "ui_button": (64, 196, 255),
    "salient_object": (213, 128, 255),
    "entity": (255, 171, 64),
    "neutral": (180, 190, 200),
}


@dataclass(frozen=True)
class MarkItem:
    mark_id: str
    x: float
    y: float
    w: float
    h: float
    vx: float = 0.0
    vy: float = 0.0
    kind_hint: str = "entity"
    text: str = ""


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _normalize_marks(marks: Sequence[MarkItem | Mapping[str, Any]], max_marks: int = MAX_SOM_MARKS) -> list[MarkItem]:
    out: list[MarkItem] = []
    seen: set[str] = set()
    for idx, item in enumerate(marks[: max(0, int(max_marks))], 1):
        if isinstance(item, MarkItem):
            mid = item.mark_id or f"M{idx}"
            cand = item if item.mark_id else MarkItem(
                mark_id=mid, x=item.x, y=item.y, w=item.w, h=item.h,
                vx=item.vx, vy=item.vy, kind_hint=item.kind_hint, text=item.text,
            )
        else:
            mid = str(item.get("mark_id") or f"M{idx}")
            cand = MarkItem(
                mark_id=mid,
                x=_clamp01(float(item.get("x", 0.5))),
                y=_clamp01(float(item.get("y", 0.5))),
                w=max(0.01, min(1.0, float(item.get("w", 0.05)))),
                h=max(0.01, min(1.0, float(item.get("h", 0.05)))),
                vx=float(item.get("vx", 0.0)),
                vy=float(item.get("vy", 0.0)),
                kind_hint=str(item.get("kind_hint", "entity")),
                text=str(item.get("text", ""))[:32],
            )
        if cand.mark_id in seen:
            continue
        seen.add(cand.mark_id)
        out.append(cand)
    return out


def render_som(
    image: Image.Image,
    marks: Sequence[MarkItem | Mapping[str, Any]],
    *,
    max_marks: int = MAX_SOM_MARKS,
) -> tuple[Image.Image, dict[str, dict[str, Any]]]:
    """Overlay crisp numbered Set-of-Marks badges + motion vectors without obscuring entity centers."""
    canvas = image.convert("RGB").copy()
    w, h = canvas.size
    draw = ImageDraw.Draw(canvas)
    norm_marks = _normalize_marks(marks, max_marks=max_marks)
    mark_map: dict[str, dict[str, Any]] = {}
    occupied_badges: list[tuple[int, int, int, int]] = []

    def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
        return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])

    for item in norm_marks:
        cx = int(round(item.x * w))
        cy = int(round(item.y * h))
        bw = max(8, int(round(item.w * w)))
        bh = max(8, int(round(item.h * h)))
        x0 = max(0, cx - bw // 2)
        y0 = max(0, cy - bh // 2)
        x1 = min(w - 1, cx + bw // 2)
        y1 = min(h - 1, cy + bh // 2)
        color = _KIND_COLORS.get(item.kind_hint, (255, 171, 64))

        # Perimeter box leaves interior/center unobstructed.
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)

        # Subtle motion ghost arrow starting outside the center.
        speed = math.hypot(item.vx, item.vy)
        if speed > 0.008:
            dx = item.vx * w * 0.25
            dy = item.vy * h * 0.25
            mag = math.hypot(dx, dy)
            if mag > 3.0:
                scale = min(36.0, mag) / mag
                ex = int(round(max(0, min(w - 1, cx + dx * scale))))
                ey = int(round(max(0, min(h - 1, cy + dy * scale))))
                sx = int(round(cx + (dx / mag) * min(6.0, bw * 0.35)))
                sy = int(round(cy + (dy / mag) * min(6.0, bh * 0.35)))
                draw.line([sx, sy, ex, ey], fill=color, width=2)

        # Place label badge OUTSIDE entity center (prefer above-left, then below-right, etc.).
        label = item.mark_id
        tw = max(14, len(label) * 6 + 6)
        th = 13
        center_guard = (cx - 4, cy - 4, cx + 4, cy + 4)
        candidate_origins = [
            (x0, max(0, y0 - th - 2)),
            (min(w - tw - 1, x1 + 2), y0),
            (x0, min(h - th - 1, y1 + 2)),
            (max(0, x0 - tw - 2), y0),
            (min(w - tw - 1, x1 - tw), max(0, y0 - th - 2)),
        ]
        chosen = None
        for ox, oy in candidate_origins:
            ox = max(0, min(w - tw - 1, ox))
            oy = max(0, min(h - th - 1, oy))
            box = (ox, oy, ox + tw, oy + th)
            if _overlaps(box, center_guard):
                continue
            if not any(_overlaps(box, prev) for prev in occupied_badges):
                chosen = box
                break
        if chosen is None:
            ox = max(0, min(w - tw - 1, x0))
            oy = max(0, min(h - th - 1, y0 - th - 2 if y0 >= th + 2 else y1 + 2))
            chosen = (ox, oy, ox + tw, oy + th)
        occupied_badges.append(chosen)
        draw.rectangle(chosen, fill=(10, 12, 18), outline=color, width=1)
        draw.text((chosen[0] + 3, chosen[1] + 1), label, fill=color)

        mark_map[item.mark_id] = {
            "bbox_norm": [round(item.x, 4), round(item.y, 4), round(item.w, 4), round(item.h, 4)],
            "vel_norm": [round(item.vx, 4), round(item.vy, 4)],
            "kind_hint": item.kind_hint,
            "text": item.text,
            "badge_px": list(chosen),
        }
    return canvas, mark_map


def cpg_eval_messages(
    world_summary: Mapping[str, Any],
    mark_map: Mapping[str, Mapping[str, Any]],
    *,
    use_som: bool,
) -> list[dict[str, Any]]:
    """Build strictly paired No-SoM vs SoM prompt sharing an identical JSON output contract."""
    mark_ids = sorted(mark_map.keys())
    system = (
        "You are an offline real-time game policy compiler for CHIMERA (ggc_policy_v2). "
        "Return ONLY one valid JSON object with exact top-level keys `policy` and `roles`. "
        "Never include markdown fences, comments, or raw pixel coordinates (x/y). "
        f"`policy.schema_version` MUST be `{CPG_SCHEMA_VERSION}`. "
        f"`policy.model_class` MUST be one of {sorted(MODEL_CLASSES)}. "
        "`policy.ttl_frames` MUST be an integer in [60, 2400]. "
        "`policy.weights` MUST have float keys survive, reward, progress, explore each in [0.0, 2.0]. "
        "`policy.params` MUST have ttc_horizon_frames (int 2..16), dodge_margin_px (float 2..120), "
        "bfs_horizon (int 2..16), bfs_budget_us (int 100..2500), roi_min_samples (int 1..5), "
        "stall_frames (int 20..400). "
        f"`policy.rules` MUST be a list (<=8) of {{id, when:{{fact,op,value}}, action_kind}} with "
        f"fact in {sorted(ALLOWED_FACTS)}, op in ['eq','lt','gt','ne'], action_kind in {sorted(ALLOWED_ACTION_KINDS)}. "
        f"`roles` MUST map ONLY listed mark IDs {mark_ids} to one of {sorted(ALLOWED_ROLES)}."
    )
    compact_marks = {
        mid: {
            "kind_hint": info.get("kind_hint", "entity"),
            "text": info.get("text", ""),
            "vel": info.get("vel_norm", [0.0, 0.0]),
            **({} if use_som else {"box_norm": info.get("bbox_norm", [0.5, 0.5, 0.05, 0.05])}),
        }
        for mid, info in sorted(mark_map.items())
    }
    mode_note = (
        "Image has numbered Set-of-Marks (M1..Mk) bounding boxes and motion arrows drawn directly on it."
        if use_som
        else "Image is raw (unannotated). Use the normalized candidate boxes in `marks` to identify each mark ID."
    )
    payload = {
        "arm": "som" if use_som else "no_som",
        "note": mode_note,
        "world": dict(world_summary),
        "marks": compact_marks,
    }
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": json.dumps(payload, separators=(",", ":"), ensure_ascii=False)},
            ],
        },
    ]


def _strip_whitelisted_policy_scalars(doc: dict[str, Any]) -> dict[str, Any]:
    """Exclude official scalar param `dodge_margin_px` before raw-coordinate scanning."""
    out = dict(doc)
    pol = out.get("policy")
    if isinstance(pol, dict):
        pol_copy = dict(pol)
        params = pol_copy.get("params")
        if isinstance(params, dict) and "dodge_margin_px" in params:
            p_copy = dict(params)
            p_copy.pop("dodge_margin_px", None)
            pol_copy["params"] = p_copy
        out["policy"] = pol_copy
    return out


def validate_cpg_eval_response(
    raw: str,
    allowed_mark_ids: Collection[str],
) -> dict[str, Any]:
    """Strictly validate dual-arm `{"policy": ..., "roles": ...}` output with zero illegal bindings."""
    allowed = frozenset(str(m) for m in allowed_mark_ids)
    errors: list[str] = []
    illegal_bindings = 0
    try:
        doc = decode_json_output(raw)
    except DSLValidationError as exc:
        return {
            "raw_json_ok": False,
            "no_coord_violation": False,
            "policy_valid": False,
            "roles_valid": False,
            "schema_valid": False,
            "illegal_bindings": 0,
            "errors": [str(exc)],
            "parsed_policy": None,
            "parsed_roles": {},
        }

    no_coord = not contains_raw_coordinates(_strip_whitelisted_policy_scalars(doc))
    if not no_coord:
        errors.append("raw_coordinate_violation")

    extra_top = set(doc.keys()) - {"policy", "roles"}
    if extra_top:
        errors.append(f"unexpected_top_keys:{sorted(extra_top)}")
        illegal_bindings += len(extra_top)

    policy_raw = doc.get("policy")
    spec = None
    if not isinstance(policy_raw, dict):
        errors.append("missing_or_invalid_policy")
    else:
        spec, perrs = validate_policy_spec(policy_raw)
        if perrs:
            errors.extend(f"policy:{e}" for e in perrs)

    roles_raw = doc.get("roles")
    parsed_roles: dict[str, str] = {}
    roles_valid = False
    if not isinstance(roles_raw, dict):
        errors.append("missing_or_invalid_roles")
    else:
        role_errs: list[str] = []
        for k, v in roles_raw.items():
            sk = str(k)
            if sk not in allowed:
                illegal_bindings += 1
                role_errs.append(f"unknown_mark_id:{sk}")
                continue
            if not isinstance(v, str) or v not in ALLOWED_ROLES:
                illegal_bindings += 1
                role_errs.append(f"invalid_role:{sk}={v!r}")
                continue
            parsed_roles[sk] = v
        errors.extend(role_errs)
        roles_valid = (len(role_errs) == 0) and (len(parsed_roles) > 0 or len(allowed) == 0)

    policy_valid = spec is not None
    schema_valid = bool(no_coord and not extra_top and policy_valid and roles_valid and illegal_bindings == 0)
    return {
        "raw_json_ok": True,
        "no_coord_violation": no_coord,
        "policy_valid": policy_valid,
        "roles_valid": roles_valid,
        "schema_valid": schema_valid,
        "illegal_bindings": illegal_bindings,
        "errors": errors,
        "parsed_policy": spec,
        "parsed_roles": parsed_roles,
    }


def evaluate_role_predictions(
    predictions: Sequence[Mapping[str, str]],
    truths: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    """Compute macro-F1, per-class P/R/F1, and hazard recall across a dual-arm CPG benchmark."""
    if len(predictions) != len(truths):
        raise ValueError("predictions and truths must have identical length")
    tp: dict[str, int] = {r: 0 for r in ALLOWED_ROLES}
    fp: dict[str, int] = {r: 0 for r in ALLOWED_ROLES}
    fn: dict[str, int] = {r: 0 for r in ALLOWED_ROLES}
    total = 0
    correct = 0
    for pred, truth in zip(predictions, truths):
        for mid, t_role in truth.items():
            if t_role not in ALLOWED_ROLES:
                continue
            total += 1
            p_role = pred.get(mid)
            if p_role == t_role:
                correct += 1
                tp[t_role] += 1
            else:
                fn[t_role] += 1
                if p_role in ALLOWED_ROLES:
                    fp[p_role] += 1
    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    for role in sorted(ALLOWED_ROLES):
        support = tp[role] + fn[role]
        prec = tp[role] / (tp[role] + fp[role]) if (tp[role] + fp[role]) > 0 else 0.0
        rec = tp[role] / support if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[role] = {
            "support": support,
            "tp": tp[role],
            "fp": fp[role],
            "fn": fn[role],
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if support > 0:
            f1s.append(f1)
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    hazard_rec = float(per_class["hazard"]["recall"]) if per_class["hazard"]["support"] > 0 else None
    return {
        "total_marks": total,
        "accuracy": round(correct / total, 4) if total > 0 else 0.0,
        "macro_f1": round(macro_f1, 4),
        "hazard_recall": hazard_rec,
        "per_class": per_class,
    }
