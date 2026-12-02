"""Compiled Policy Graph (CPG) executor — ggc_policy_v2, pure NumPy, P0 real-time."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

import numpy as np

SCHEMA_VERSION = "ggc_policy_v2"
MAX_JSON_BYTES = 8192
MAX_RULES = 8

MODEL_CLASSES = frozenset({
    "constant_velocity",
    "kinematic",
    "grid",
    "incremental",
    "turn_based",
    "ui_stack",
})

ALLOWED_FACTS = frozenset({
    "gameplay_confirmed",
    "hazard_imminent",
    "plan_failed",
    "target_resolved",
    "target_visible",
    "scene_changed",
    "running_program_safe",
    "hero_locked",
    "bought",
    "done",
    "animation_active",
    "on_ground",
    "lane_aligned",
    "landed",
    "phase_window_ready",
    "phase_hit",
    "tooltip_visible",
    "highlight_visible",
    "content_changed",
    "input_effect_seen",
})

ALLOWED_RULE_OPS = frozenset({"eq", "lt", "gt", "ne"})

ALLOWED_ACTION_KINDS = frozenset({
    "evade_max_ttc",
    "chase_reward",
    "fire_primary",
    "explore_roi",
    "grid_advance",
    "platform_jump",
    "commit_turn",
    "ui_affordance",
    "heuristic_default",
})

ToolKind = Literal["sequence", "click", "drag", "skip"]


def _default_weights() -> dict[str, float]:
    return {"survive": 1.0, "reward": 0.8, "progress": 0.5, "explore": 0.3}


def _default_params() -> dict[str, float | int]:
    return {
        "ttc_horizon_frames": 8,
        "dodge_margin_px": 16.0,
        "bfs_horizon": 8,
        "bfs_budget_us": 2000,
        "roi_min_samples": 2,
        "stall_frames": 120,
    }


@dataclass(frozen=True)
class PolicyRule:
    id: str
    when_fact: str
    when_op: str
    when_value: bool | int | float | str
    action_kind: str


@dataclass(frozen=True)
class PolicySpec:
    schema_version: str
    ttl_frames: int
    model_class: str
    weights: Mapping[str, float]
    rules: tuple[PolicyRule, ...]
    params: Mapping[str, float | int]


@dataclass
class PolicyWorldState:
    frame: int
    cadence: float
    viewport_wh: tuple[int, int]
    hero_xy: np.ndarray
    hero_vel: np.ndarray
    verified_controls: dict[str, dict[str, Any]]
    threats: np.ndarray
    rewards: np.ndarray
    static_targets: tuple[dict[str, Any], ...]
    hud_slope: float
    min_ttc_frames: float
    modal_open: bool
    awaiting_commit: bool
    grid_hash: int
    grid_valid_dirs: Mapping[str, int]
    scene_hash: int
    facts: Mapping[str, Any]


@dataclass(frozen=True)
class PolicyDecision:
    tool: ToolKind
    params: dict[str, Any]
    rule_id: str | None
    executor_kind: str
    reason: str
    utility: float


def _coerce_json_bytes(raw: bytes | str | dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    if isinstance(raw, dict):
        try:
            blob = json.dumps(raw, separators=(",", ":"), sort_keys=True).encode("utf-8")
        except (TypeError, ValueError):
            return None, ["invalid_json_structure"]
        if len(blob) > MAX_JSON_BYTES:
            errors.append("json_too_large")
        return raw, errors
    if isinstance(raw, str):
        raw_b = raw.encode("utf-8")
    else:
        raw_b = raw
    if len(raw_b) > MAX_JSON_BYTES:
        return None, ["json_too_large"]
    try:
        parsed = json.loads(raw_b.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, ["invalid_json"]
    if not isinstance(parsed, dict):
        return None, ["root_not_object"]
    return parsed, errors


def _in_range(val: Any, lo: float, hi: float) -> bool:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return False
    return lo <= fv <= hi


def validate_policy_spec(raw: bytes | str | dict[str, Any]) -> tuple[PolicySpec | None, list[str]]:
    parsed, errors = _coerce_json_bytes(raw)
    if parsed is None:
        return None, errors or ["invalid_json"]
    if errors:
        return None, errors

    if parsed.get("schema_version") != SCHEMA_VERSION:
        errors.append("bad_schema_version")
    ttl = parsed.get("ttl_frames")
    if not isinstance(ttl, int) or not (60 <= ttl <= 2400):
        errors.append("bad_ttl_frames")
    model_class = parsed.get("model_class")
    if model_class not in MODEL_CLASSES:
        errors.append("bad_model_class")

    weights_raw = parsed.get("weights")
    weights: dict[str, float] = {}
    if not isinstance(weights_raw, dict):
        errors.append("bad_weights")
    else:
        for k in ("survive", "reward", "progress", "explore"):
            if k not in weights_raw:
                errors.append(f"missing_weight:{k}")
                continue
            w = weights_raw[k]
            if not isinstance(w, (int, float)) or not (0.0 <= float(w) <= 2.0):
                errors.append(f"bad_weight:{k}")
            else:
                weights[k] = float(w)

    params_raw = parsed.get("params")
    params: dict[str, float | int] = {}
    if not isinstance(params_raw, dict):
        errors.append("bad_params")
    else:
        bounds = {
            "ttc_horizon_frames": (2, 16, int),
            "dodge_margin_px": (2.0, 120.0, float),
            "bfs_horizon": (2, 16, int),
            "bfs_budget_us": (100, 2500, int),
            "roi_min_samples": (1, 5, int),
            "stall_frames": (20, 400, int),
        }
        for key, (lo, hi, typ) in bounds.items():
            if key not in params_raw:
                errors.append(f"missing_param:{key}")
                continue
            val = params_raw[key]
            if typ is int:
                if not isinstance(val, int) or isinstance(val, bool):
                    errors.append(f"bad_param:{key}")
                    continue
            else:
                if not isinstance(val, (int, float)) or isinstance(val, bool):
                    errors.append(f"bad_param:{key}")
                    continue
            if not _in_range(val, lo, hi):
                errors.append(f"bad_param_range:{key}")
            else:
                params[key] = int(val) if typ is int else float(val)

    rules_raw = parsed.get("rules")
    rules_list: list[PolicyRule] = []
    if not isinstance(rules_raw, list):
        errors.append("bad_rules")
    else:
        if len(rules_raw) > MAX_RULES:
            errors.append("too_many_rules")
        for i, r in enumerate(rules_raw):
            rule_errs: list[str] = []
            if not isinstance(r, dict):
                errors.append(f"bad_rule:{i}")
                continue
            rid = r.get("id")
            if not isinstance(rid, str) or not rid:
                rule_errs.append(f"bad_rule_id:{i}")
            when = r.get("when")
            if not isinstance(when, dict):
                rule_errs.append(f"bad_rule_when:{i}")
            fact = when.get("fact") if isinstance(when, dict) else None
            op = when.get("op") if isinstance(when, dict) else None
            value = when.get("value") if isinstance(when, dict) else None
            if fact not in ALLOWED_FACTS:
                rule_errs.append(f"unknown_fact:{fact}")
            if op not in ALLOWED_RULE_OPS:
                rule_errs.append(f"bad_rule_op:{i}")
            if value is None or isinstance(value, (dict, list)):
                rule_errs.append(f"bad_rule_value:{i}")
            action_kind = r.get("action_kind")
            if action_kind not in ALLOWED_ACTION_KINDS:
                rule_errs.append(f"bad_action_kind:{i}")
            if rule_errs:
                errors.extend(rule_errs)
            elif isinstance(rid, str) and isinstance(when, dict):
                rules_list.append(
                    PolicyRule(
                        id=rid,
                        when_fact=str(fact),
                        when_op=str(op),
                        when_value=value,
                        action_kind=str(action_kind),
                    )
                )

    if errors:
        return None, errors

    spec = PolicySpec(
        schema_version=SCHEMA_VERSION,
        ttl_frames=int(ttl),
        model_class=str(model_class),
        weights=weights,
        rules=tuple(rules_list),
        params=params,
    )
    return spec, []


def _fact_truth(facts: Mapping[str, Any], key: str) -> bool | int | float | str | None:
    if key not in facts:
        return None
    return facts[key]


def _rule_matches(rule: PolicyRule, facts: Mapping[str, Any]) -> bool:
    actual = _fact_truth(facts, rule.when_fact)
    if actual is None:
        return False
    expected = rule.when_value
    if rule.when_op == "eq":
        return actual == expected
    if rule.when_op == "ne":
        return actual != expected
    try:
        a = float(actual)
        e = float(expected)
    except (TypeError, ValueError):
        return False
    if rule.when_op == "lt":
        return a < e
    if rule.when_op == "gt":
        return a > e
    return False


def _control_key(controls: Mapping[str, dict[str, Any]], role: str, default: str) -> str:
    entry = controls.get(role) or {}
    key = entry.get("key")
    return str(key) if isinstance(key, str) and key else default


def _sequence_steps(keys: list[str], hold_frames: int = 2) -> dict[str, Any]:
    return {
        "steps": [
            {"keys": list(keys), "duration_frames": max(1, hold_frames)},
            {"keys": [], "duration_frames": 0},
        ]
    }


def _click_params(x: float, y: float, button: str = "left") -> dict[str, Any]:
    return {"x": int(round(x)), "y": int(round(y)), "button": button}


def _diag(viewport_wh: tuple[int, int]) -> float:
    w, h = viewport_wh
    return float(np.hypot(w, h)) or 1.0


def _min_ttc_for_action(
    hero_xy: np.ndarray,
    hero_vel: np.ndarray,
    threats: np.ndarray,
    action_vel: np.ndarray,
    horizon: int,
    margin: float,
) -> float:
    if threats.size == 0:
        return float(horizon)
    best = float(horizon)
    pos = hero_xy.astype(np.float64)
    for f in range(1, horizon + 1):
        pos = pos + action_vel
        for row in threats:
            tx, ty, tvx, tvy, rad = row
            tpos = np.array([tx + tvx * f, ty + tvy * f], dtype=np.float64)
            dist = np.linalg.norm(pos - tpos) - float(rad) - margin
            if dist <= 0:
                return float(f - 1)
            if dist < best * 10:
                pass
        for row in threats:
            tx, ty, tvx, tvy, rad = row
            tpos = np.array([tx + tvx * f, ty + tvy * f], dtype=np.float64)
            dist = np.linalg.norm(pos - tpos) - float(rad) - margin
            if dist < best:
                best = max(0.0, dist / (np.linalg.norm(action_vel - np.array([tvx, tvy])) + 1e-6))
    return min(float(horizon), best)


def _dist_nearest_reward(hero_xy: np.ndarray, rewards: np.ndarray) -> float:
    if rewards.size == 0:
        return 1e6
    pts = rewards[:, :2]
    d = np.linalg.norm(pts - hero_xy, axis=1)
    return float(np.min(d))


def _collision_imminent(
    hero_xy: np.ndarray,
    hero_vel: np.ndarray,
    threats: np.ndarray,
    horizon: int,
    margin: float,
) -> bool:
    ttc = _min_ttc_for_action(hero_xy, hero_vel, threats, hero_vel, horizon, margin)
    return ttc < horizon * 0.35


def _evade_decision(
    world: PolicyWorldState,
    spec: PolicySpec,
    rule_id: str | None,
    reason: str,
) -> PolicyDecision:
    H = int(spec.params["ttc_horizon_frames"])
    margin = float(spec.params["dodge_margin_px"])
    keys = {
        "left": _control_key(world.verified_controls, "move_left", "ArrowLeft"),
        "right": _control_key(world.verified_controls, "move_right", "ArrowRight"),
        "up": _control_key(world.verified_controls, "move_up", "ArrowUp"),
        "down": _control_key(world.verified_controls, "move_down", "ArrowDown"),
    }
    speed = max(4.0, float(np.linalg.norm(world.hero_vel)) or 8.0)
    candidates: list[tuple[str, list[str], float]] = []
    for klist, vec in (
        ([keys["left"]], np.array([-speed, 0.0])),
        ([keys["right"]], np.array([speed, 0.0])),
        ([keys["up"]], np.array([0.0, -speed])),
        ([keys["down"]], np.array([0.0, speed])),
        ([], world.hero_vel.astype(np.float64)),
    ):
        ttc = _min_ttc_for_action(world.hero_xy, world.hero_vel, world.threats, vec, H, margin)
        candidates.append((klist, vec, ttc))
    klist, _, util = max(candidates, key=lambda c: c[2])
    return PolicyDecision(
        tool="sequence",
        params=_sequence_steps(klist, 2),
        rule_id=rule_id,
        executor_kind="constant_velocity",
        reason=reason,
        utility=float(util),
    )


def _fire_primary_decision(world: PolicyWorldState, rule_id: str | None) -> PolicyDecision | None:
    primary = _control_key(world.verified_controls, "primary_action", " ")
    if world.threats.size == 0:
        return None
    hero = world.hero_xy
    best_idx = int(np.argmin(np.linalg.norm(world.threats[:, :2] - hero, axis=1)))
    tx, ty = world.threats[best_idx, :2]
    angle = np.arctan2(ty - hero[1], tx - hero[0])
    if abs(angle) < 0.6:
        return PolicyDecision(
            tool="sequence",
            params=_sequence_steps([primary], 1),
            rule_id=rule_id,
            executor_kind="constant_velocity",
            reason="fire_primary",
            utility=1.0,
        )
    return None


def exec_constant_velocity(
    world: PolicyWorldState,
    spec: PolicySpec,
    rule_id: str | None = None,
) -> PolicyDecision:
    w_s = float(spec.weights["survive"])
    w_r = float(spec.weights["reward"])
    w_p = float(spec.weights["progress"])
    H = int(spec.params["ttc_horizon_frames"])
    margin = float(spec.params["dodge_margin_px"])
    diag = _diag(world.viewport_wh)

    danger = world.min_ttc_frames < H * 0.4 or _collision_imminent(
        world.hero_xy, world.hero_vel, world.threats, H, margin
    )
    if danger or world.facts.get("hazard_imminent"):
        return _evade_decision(world, spec, rule_id, "evade_max_ttc")

    fire = _fire_primary_decision(world, rule_id)
    if fire is not None and w_r >= 0.5:
        return fire

    keys = {
        "left": _control_key(world.verified_controls, "move_left", "ArrowLeft"),
        "right": _control_key(world.verified_controls, "move_right", "ArrowRight"),
    }
    speed = max(4.0, float(np.linalg.norm(world.hero_vel)) or 8.0)
    reward_dist = _dist_nearest_reward(world.hero_xy, world.rewards)
    best_util = -1e9
    best_keys: list[str] = [keys["right"]]
    for klist, vel in (
        ([keys["left"]], np.array([-speed, 0.0])),
        ([keys["right"]], np.array([speed, 0.0])),
        ([], world.hero_vel),
    ):
        ttc = _min_ttc_for_action(world.hero_xy, world.hero_vel, world.threats, vel, H, margin)
        sim_pos = world.hero_xy + vel * min(8, H)
        rd = _dist_nearest_reward(sim_pos, world.rewards) if world.rewards.size else reward_dist
        coll = 1.0 if ttc < H * 0.25 else 0.0
        u = w_s * (ttc / H) + w_r * (1.0 - min(rd, diag) / diag) + w_p * world.hud_slope - w_s * coll
        if u > best_util:
            best_util = u
            best_keys = klist
    return PolicyDecision(
        tool="sequence",
        params=_sequence_steps(best_keys, 2),
        rule_id=rule_id,
        executor_kind="constant_velocity",
        reason="chase_reward",
        utility=float(best_util),
    )


def exec_incremental(world: PolicyWorldState, spec: PolicySpec, rule_id: str | None = None) -> PolicyDecision:
    roi_min = int(spec.params["roi_min_samples"])
    w_explore = float(spec.weights["explore"])
    candidates = [t for t in world.static_targets if t.get("clickable", True)]
    if not candidates:
        base = _control_key(world.verified_controls, "primary_action", " ")
        return PolicyDecision(
            tool="sequence",
            params=_sequence_steps([base], 1),
            rule_id=rule_id,
            executor_kind="incremental",
            reason="baseline_key",
            utility=w_explore,
        )

    explore = [t for t in candidates if int(t.get("samples", 0)) < roi_min]
    if explore:
        pick = min(explore, key=lambda t: int(t.get("samples", 0)))
        x, y = float(pick["x"]), float(pick["y"])
        return PolicyDecision(
            tool="click",
            params=_click_params(x, y),
            rule_id=rule_id,
            executor_kind="incremental",
            reason="explore_roi",
            utility=float(w_explore + 0.1),
        )

    affordable = [
        t
        for t in candidates
        if int(t.get("cost", 1)) <= max(1, int(world.facts.get("budget", 999)))
    ]
    pool = affordable if affordable else candidates
    best = max(
        pool,
        key=lambda t: float(t.get("delta_score", 0)) / max(1.0, float(t.get("cost", 1))),
    )
    return PolicyDecision(
        tool="click",
        params=_click_params(float(best["x"]), float(best["y"])),
        rule_id=rule_id,
        executor_kind="incremental",
        reason="max_roi",
        utility=float(best.get("delta_score", 0)) / max(1.0, float(best.get("cost", 1))),
    )


def exec_grid(
    world: PolicyWorldState,
    spec: PolicySpec,
    visited: set[int],
    rule_id: str | None = None,
) -> PolicyDecision:
    budget_us = min(2000, int(spec.params["bfs_budget_us"]))
    horizon = int(spec.params["bfs_horizon"])
    key_map = {
        "up": _control_key(world.verified_controls, "move_up", "ArrowUp"),
        "down": _control_key(world.verified_controls, "move_down", "ArrowDown"),
        "left": _control_key(world.verified_controls, "move_left", "ArrowLeft"),
        "right": _control_key(world.verified_controls, "move_right", "ArrowRight"),
    }
    start = time.perf_counter_ns()
    visited.add(world.grid_hash)
    queue: list[tuple[int, list[str]]] = [(world.grid_hash, [])]
    best_dir: list[str] = []
    seen: set[int] = {world.grid_hash}

    while queue and (time.perf_counter_ns() - start) / 1000 <= budget_us:
        _, path = queue.pop(0)
        if len(path) >= horizon:
            continue
        for direction, nxt in world.grid_valid_dirs.items():
            if nxt in visited or nxt in seen:
                continue
            if not best_dir:
                best_dir = [direction]
            if nxt not in visited:
                best_dir = [direction]
                break
            seen.add(nxt)
            queue.append((nxt, path + [direction]))
        if best_dir and world.grid_valid_dirs.get(best_dir[0], -1) not in visited:
            break

    if not best_dir:
        for direction in ("right", "down", "left", "up"):
            if direction in world.grid_valid_dirs:
                best_dir = [direction]
                break

    d0 = best_dir[0] if best_dir else "right"
    k = key_map.get(d0, "ArrowRight")
    return PolicyDecision(
        tool="sequence",
        params=_sequence_steps([k], 1),
        rule_id=rule_id,
        executor_kind="grid",
        reason="grid_advance",
        utility=float(spec.weights["explore"]),
    )


def exec_kinematic(world: PolicyWorldState, spec: PolicySpec, rule_id: str | None = None) -> PolicyDecision:
    on_ground = bool(world.facts.get("on_ground", True))
    jump_key = _control_key(world.verified_controls, "jump", "ArrowUp")
    margin = float(spec.params["dodge_margin_px"])
    hero_x = float(world.hero_xy[0])
    threat_front = None
    for row in world.threats:
        tx, _, tvx, _, rad = row
        if tx >= hero_x - margin and tvx <= 0:
            threat_front = float(tx - rad)
            break
    x_lo = hero_x + margin
    x_hi = hero_x + margin * 3.5
    need_jump = threat_front is not None and x_lo <= threat_front <= x_hi
    hold = 3 if need_jump else 2
    if on_ground and (need_jump or world.facts.get("phase_window_ready")):
        return PolicyDecision(
            tool="sequence",
            params=_sequence_steps([jump_key], hold),
            rule_id=rule_id,
            executor_kind="kinematic",
            reason="platform_jump",
            utility=1.2,
        )
    lateral = _control_key(world.verified_controls, "move_right", "ArrowRight")
    return PolicyDecision(
        tool="sequence",
        params=_sequence_steps([lateral], 2),
        rule_id=rule_id,
        executor_kind="kinematic",
        reason="approach",
        utility=0.5,
    )


def exec_turn_based(
    world: PolicyWorldState,
    spec: PolicySpec,
    tried: dict[str, int],
    rule_id: str | None = None,
) -> PolicyDecision:
    targets = [t for t in world.static_targets if t.get("clickable", True)]
    for t in targets:
        tid = str(t.get("id", t.get("x", 0)))
        if tried.get(tid, 0) >= 1:
            continue
        if float(t.get("delta_score", 0)) > 0 or int(t.get("samples", 0)) == 0:
            tried[tid] = tried.get(tid, 0) + 1
            drag = t.get("drag_to")
            if drag is not None:
                dx, dy = drag
                return PolicyDecision(
                    tool="drag",
                    params={
                        "x0": int(t["x"]),
                        "y0": int(t["y"]),
                        "x1": int(dx),
                        "y1": int(dy),
                        "button": "left",
                    },
                    rule_id=rule_id,
                    executor_kind="turn_based",
                    reason="try_target",
                    utility=float(t.get("delta_score", 0.5)),
                )
            return PolicyDecision(
                tool="click",
                params=_click_params(float(t["x"]), float(t["y"])),
                rule_id=rule_id,
                executor_kind="turn_based",
                reason="try_target",
                utility=float(t.get("delta_score", 0.5)),
            )

    if world.awaiting_commit:
        commit = next((t for t in targets if t.get("commit")), targets[0] if targets else None)
        if commit:
            return PolicyDecision(
                tool="click",
                params=_click_params(float(commit["x"]), float(commit["y"])),
                rule_id=rule_id,
                executor_kind="turn_based",
                reason="commit_turn",
                utility=1.0,
            )
    return PolicyDecision(
        tool="skip",
        params={},
        rule_id=rule_id,
        executor_kind="turn_based",
        reason="no_action",
        utility=0.0,
    )


def _ui_score(t: dict[str, Any], vw: tuple[int, int]) -> float:
    w, h = vw
    contrast = float(t.get("contrast", 0.5))
    blink = float(t.get("blink", 0.0))
    x, y = float(t.get("x", 0)), float(t.get("y", 0))
    rb = (x / max(1, w)) + (y / max(1, h))
    return contrast * 2.0 + blink * 1.5 + rb


def exec_ui_stack(
    world: PolicyWorldState,
    spec: PolicySpec,
    blacklist: set[str],
    rule_id: str | None = None,
) -> PolicyDecision:
    if not world.modal_open:
        return PolicyDecision(
            tool="skip",
            params={},
            rule_id=rule_id,
            executor_kind="ui_stack",
            reason="no_modal",
            utility=0.0,
        )
    ranked = sorted(
        [t for t in world.static_targets if t.get("clickable", True)],
        key=lambda t: _ui_score(t, world.viewport_wh),
        reverse=True,
    )
    for t in ranked:
        tid = str(t.get("id", f"{t.get('x')},{t.get('y')}"))
        if tid in blacklist:
            continue
        return PolicyDecision(
            tool="click",
            params=_click_params(float(t["x"]), float(t["y"])),
            rule_id=rule_id,
            executor_kind="ui_stack",
            reason="ui_affordance",
            utility=_ui_score(t, world.viewport_wh),
        )
    primary = _control_key(world.verified_controls, "primary_action", "Enter")
    return PolicyDecision(
        tool="sequence",
        params=_sequence_steps([primary], 1),
        rule_id=rule_id,
        executor_kind="ui_stack",
        reason="ui_fallback",
        utility=0.3,
    )


def _dispatch_rule_action(
    action_kind: str,
    world: PolicyWorldState,
    spec: PolicySpec,
    rule_id: str,
    executor: "PolicyExecutor",
) -> PolicyDecision:
    if action_kind == "evade_max_ttc":
        return _evade_decision(world, spec, rule_id, "rule:evade_max_ttc")
    if action_kind in ("chase_reward", "heuristic_default"):
        return exec_constant_velocity(world, spec, rule_id)
    if action_kind == "fire_primary":
        d = _fire_primary_decision(world, rule_id)
        return d if d else exec_constant_velocity(world, spec, rule_id)
    if action_kind == "explore_roi":
        return exec_incremental(world, spec, rule_id)
    if action_kind == "grid_advance":
        return exec_grid(world, spec, executor.visited_hashes, rule_id)
    if action_kind == "platform_jump":
        return exec_kinematic(world, spec, rule_id)
    if action_kind == "commit_turn":
        return exec_turn_based(world, spec, executor.turn_trials, rule_id)
    if action_kind == "ui_affordance":
        return exec_ui_stack(world, spec, executor.ui_failed, rule_id)
    return exec_constant_velocity(world, spec, rule_id)


@dataclass
class PolicyExecutor:
    visited_hashes: set[int] = field(default_factory=set)
    turn_trials: dict[str, int] = field(default_factory=dict)
    ui_failed: set[str] = field(default_factory=set)
    last_scene_hash: int = -1

    def reset_scene(self, scene_hash: int) -> None:
        if scene_hash != self.last_scene_hash:
            self.turn_trials.clear()
            self.last_scene_hash = scene_hash

    def step(self, world_state: PolicyWorldState, spec: PolicySpec) -> PolicyDecision | None:
        self.reset_scene(world_state.scene_hash)
        for rule in spec.rules:
            if _rule_matches(rule, world_state.facts):
                return _dispatch_rule_action(
                    rule.action_kind, world_state, spec, rule.id, self
                )
        mc = spec.model_class
        if mc == "constant_velocity":
            return exec_constant_velocity(world_state, spec)
        if mc == "incremental":
            return exec_incremental(world_state, spec)
        if mc == "grid":
            return exec_grid(world_state, spec, self.visited_hashes)
        if mc == "kinematic":
            return exec_kinematic(world_state, spec)
        if mc == "turn_based":
            return exec_turn_based(world_state, spec, self.turn_trials)
        if mc == "ui_stack":
            return exec_ui_stack(world_state, spec, self.ui_failed)
        return exec_constant_velocity(world_state, spec)


def _infer_model_class(world: PolicyWorldState, identified: str | None) -> str:
    if identified in MODEL_CLASSES:
        return str(identified)
    if world.modal_open:
        return "ui_stack"
    if world.awaiting_commit or world.facts.get("animation_active"):
        return "turn_based"
    if world.grid_valid_dirs:
        return "grid"
    if world.static_targets and not world.threats.size:
        return "incremental"
    if world.facts.get("on_ground") is not None and world.threats.size:
        return "kinematic"
    return "constant_velocity"


def compile_heuristic_policy(
    world_state: PolicyWorldState,
    identified_class: str | None = None,
) -> PolicySpec:
    model = _infer_model_class(world_state, identified_class)
    w_survive = 1.2 if world_state.min_ttc_frames < 5 else 0.9
    weights = {
        "survive": w_survive,
        "reward": 0.85,
        "progress": max(0.2, min(1.5, world_state.hud_slope + 0.5)),
        "explore": 0.4 if model == "grid" else 0.25,
    }
    params = _default_params()
    rules: tuple[PolicyRule, ...] = ()
    if world_state.facts.get("hazard_imminent"):
        rules = (
            PolicyRule(
                id="p0_evade",
                when_fact="hazard_imminent",
                when_op="eq",
                when_value=True,
                action_kind="evade_max_ttc",
            ),
        )
    elif world_state.modal_open:
        rules = (
            PolicyRule(
                id="p0_modal",
                when_fact="target_visible",
                when_op="eq",
                when_value=True,
                action_kind="ui_affordance",
            ),
        )
    raw = {
        "schema_version": SCHEMA_VERSION,
        "ttl_frames": 600,
        "model_class": model,
        "weights": weights,
        "rules": [
            {
                "id": r.id,
                "when": {"fact": r.when_fact, "op": r.when_op, "value": r.when_value},
                "action_kind": r.action_kind,
            }
            for r in rules
        ],
        "params": params,
    }
    spec, _errors = validate_policy_spec(raw)
    if spec is not None:
        return spec
    return PolicySpec(
        schema_version=SCHEMA_VERSION,
        ttl_frames=600,
        model_class="constant_velocity",
        weights=_default_weights(),
        rules=(),
        params=params,
    )