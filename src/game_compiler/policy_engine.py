"""Compiled Policy Graph (CPG) executor — ggc_policy_v2, pure NumPy, P0 real-time."""

from __future__ import annotations

import json
import math
import time
from collections import deque
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .contracts import FrameView, TriState
from .safety_shield import first_contact_time

if TYPE_CHECKING:
    from .memory import GameMemory
    from .option_executor import OptionPlanV1, OptionSpec, PointerTransaction

# AsyncCompilerWorker validates on its own thread. The controller sets this
# only around compilation for the instance that opted in.
_OPTION_PLAN_VALIDATION = ContextVar("option_plan_validation", default=False)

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
    params: Mapping[str, float | int | OptionPlanV1]
    option_plan_v1: OptionPlanV1 | None = None


@dataclass
class PolicyWorldState:
    frame: int
    cadence: float
    viewport_wh: tuple[int, int]
    hero_xy: np.ndarray
    hero_vel: np.ndarray
    verified_controls: Mapping[str, Mapping[str, Any]]
    threats: np.ndarray
    rewards: np.ndarray
    static_targets: tuple[dict[str, Any], ...]
    hud_slope: float
    min_ttc_frames: float
    modal_open: bool
    awaiting_commit: bool
    grid_hash: int
    grid_valid_dirs: Mapping[str, int | None]
    scene_hash: int
    facts: Mapping[str, Any]
    grid_adjacency: Mapping[int, Mapping[str, int]] = field(default_factory=dict)
    allow_live_exploration: bool = False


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


def validate_policy_spec(
    raw: bytes | str | dict[str, Any], *, option_executor_enabled: bool | None = None,
    program_runtime_enabled: bool = False,
) -> tuple[PolicySpec | None, list[str]]:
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
    params: dict[str, float | int | OptionPlanV1] = {}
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

    option_plan = None
    options_enabled = _OPTION_PLAN_VALIDATION.get() if option_executor_enabled is None else option_executor_enabled
    if options_enabled:
        # The compiler's closed envelope accepts extensions inside params.
        nested = isinstance(params_raw, dict) and "option_plan_v1" in params_raw
        if nested and "option_plan_v1" in parsed:
            errors.append("duplicate_option_plan_v1")
        elif nested or "option_plan_v1" in parsed:
            from .option_executor import validate_option_plan_v1

            source = params_raw if nested else parsed
            option_plan, plan_errors = validate_option_plan_v1(source["option_plan_v1"])
            errors.extend(plan_errors)
            if nested and option_plan is not None:
                params["option_plan_v1"] = option_plan

    if isinstance(params_raw, dict) and "program_v1" in params_raw:
        if not program_runtime_enabled:
            errors.append("program_runtime_disabled")
        else:
            from .program_ir import validate_program_spec

            program, program_errors = validate_program_spec(params_raw["program_v1"])
            errors.extend(program_errors)
            if program is not None:
                params["program_v1"] = program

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
        option_plan_v1=option_plan,
    )
    return spec, []


def _as_tristate(value: Any) -> TriState | None:
    if isinstance(value, (bool, np.bool_)):
        return TriState.TRUE if value else TriState.FALSE
    if isinstance(value, str) and value in (TriState.TRUE, TriState.FALSE, TriState.UNKNOWN):
        return TriState(value)
    return None


def fact_is_true(facts: Mapping[str, Any], key: str) -> bool:
    return _as_tristate(facts.get(key)) is TriState.TRUE


def fact_is_false(facts: Mapping[str, Any], key: str) -> bool:
    return _as_tristate(facts.get(key)) is TriState.FALSE


def fact_is_unknown(facts: Mapping[str, Any], key: str) -> bool:
    value = _as_tristate(facts.get(key))
    return value is None or value is TriState.UNKNOWN


def _rule_matches(rule: PolicyRule, facts: Mapping[str, Any]) -> bool:
    actual = facts.get(rule.when_fact)
    expected = rule.when_value
    actual_state = _as_tristate(actual)
    expected_state = _as_tristate(expected)
    if expected_state is not None:
        if rule.when_op == "eq":
            if expected_state is TriState.UNKNOWN:
                return fact_is_unknown(facts, rule.when_fact)
            return actual_state is expected_state
        if rule.when_op == "ne":
            return not fact_is_unknown(facts, rule.when_fact) and actual_state is not expected_state
        return False
    if actual is None or actual_state is not None:
        return False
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


def _control_key(controls: Mapping[str, Mapping[str, Any]], *roles: str) -> str | None:
    for role in roles:
        entry = controls.get(role)
        key = entry.get("key") if isinstance(entry, Mapping) else None
        if isinstance(key, str) and key:
            return key
    return None


def _skip(kind: str, rule_id: str | None, reason: str) -> PolicyDecision:
    return PolicyDecision("skip", {}, rule_id, kind, reason, 0.0)


def _clickable_targets(world: PolicyWorldState) -> list[dict[str, Any]]:
    return [
        target for target in world.static_targets
        if fact_is_true(target, "clickable") and int(target.get("cooldown_until", 0)) <= world.frame
    ]


def _sequence_steps(keys: list[str], hold_frames: int = 2) -> dict[str, Any]:
    return {
        "steps": [
            {"keys": list(keys), "duration_frames": max(1, hold_frames)},
            {"keys": [], "duration_frames": 0},
        ]
    }


def _exploration_pulse(
    world: PolicyWorldState, spec: PolicySpec, kind: str, rule_id: str | None, *preferred_roles: str,
) -> PolicyDecision | None:
    if not world.allow_live_exploration or fact_is_true(world.facts, "hazard_imminent"):
        return None
    key = _control_key(world.verified_controls, *preferred_roles, "primary_action", "action_btn", "jump_btn",
                       "timing_btn", "move_right", "move_left", "move_up", "move_down", "steer_right", "steer_left")
    if key is None:
        return None
    # One active frame leaves a neutral interval between action-grid dispatches.
    return PolicyDecision("sequence", _sequence_steps([key], 1), rule_id, kind, "explore_key",
                          float(spec.weights["explore"]))


def _click_params(x: float, y: float, button: str = "left") -> dict[str, Any]:
    return {"x": int(round(x)), "y": int(round(y)), "button": button}


def _diag(viewport_wh: tuple[int, int]) -> float:
    w, h = viewport_wh
    return float(np.hypot(w, h)) or 1.0


def _min_ttc_for_action(
    hero_xy: np.ndarray,
    hero_vel: np.ndarray,
    threats: np.ndarray,
    action_vel: np.ndarray | None,
    horizon: int,
    margin: float,
) -> float:
    if threats.size == 0:
        return float(horizon)
    velocity = hero_vel if action_vel is None else action_vel
    contact_frames = first_contact_time(threats[:, :2] - hero_xy, threats[:, 2:4] - velocity,
                                        threats[:, 4] + margin)
    return min(float(horizon), float(np.min(contact_frames)))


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
    ttc = _min_ttc_for_action(hero_xy, hero_vel, threats, None, horizon, margin)
    return ttc < horizon * 0.35


def _movement_candidates(world: PolicyWorldState) -> list[tuple[list[str], np.ndarray]]:
    speed = max(float(np.linalg.norm(world.hero_vel)), 0.005 * _diag(world.viewport_wh))
    directions = (("left", -speed, 0.0), ("right", speed, 0.0), ("up", 0.0, -speed), ("down", 0.0, speed))
    candidates = []
    for direction, vx, vy in directions:
        key = _control_key(world.verified_controls, f"move_{direction}")
        if key is not None:
            candidates.append(([key], np.array([vx, vy])))
    return candidates


def _evade_decision(
    world: PolicyWorldState,
    spec: PolicySpec,
    rule_id: str | None,
    reason: str,
) -> PolicyDecision:
    H = int(spec.params["ttc_horizon_frames"])
    margin = float(spec.params["dodge_margin_px"])
    moves = _movement_candidates(world)
    if not moves:
        return _skip("constant_velocity", rule_id, "no_verified_direction")
    candidates = [([], world.hero_vel), *moves]

    def _evade_score(item: tuple[list[str], np.ndarray]) -> tuple[float, float]:
        keys, velocity = item
        ttc = _min_ttc_for_action(world.hero_xy, world.hero_vel, world.threats, velocity, H, margin)
        if world.threats.size == 0:
            return (ttc, 0.0)
        clearance = float(np.min(
            np.linalg.norm((world.threats[:, :2] + 2.0 * world.threats[:, 2:4]) - (world.hero_xy + 2.0 * velocity), axis=1)
            - world.threats[:, 4]
        ))
        return (ttc, clearance)

    (klist, _), (util, _) = max(
        ((item, _evade_score(item)) for item in candidates),
        key=lambda entry: entry[1],
    )
    return PolicyDecision(
        tool="sequence",
        params=_sequence_steps(klist, 2),
        rule_id=rule_id,
        executor_kind="constant_velocity",
        reason=reason,
        utility=float(util),
    )


_POINTER_ROLES = ("pointer", "mouse", "aim", "pointer_aim", "fire_pointer")
_AIM_ALIGN_RAD = 0.6
_STILL_SPEED = 1e-3


def _viewport_size(viewport: tuple[int, int]) -> tuple[int, int] | None:
    if not isinstance(viewport, tuple) or len(viewport) != 2:
        return None
    width, height = viewport
    if isinstance(width, bool) or isinstance(height, bool):
        return None
    if not isinstance(width, (int, np.integer)) or not isinstance(height, (int, np.integer)):
        return None
    width, height = int(width), int(height)
    if width < 1 or height < 1:
        return None
    return width, height


def _finite_pair(values: Any) -> tuple[float, float] | None:
    if isinstance(values, (tuple, list)) and len(values) >= 2:
        raw = values[0], values[1]
    else:
        return None
    numbers = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            return None
        number = float(value)
        if not math.isfinite(number):
            return None
        numbers.append(number)
    return numbers[0], numbers[1]


def _explicit_aim_point(raw: Any) -> tuple[float, float, float, float] | None:
    if isinstance(raw, Mapping):
        point = _finite_pair((raw.get("x"), raw.get("y")))
        velocity = _finite_pair((raw.get("vx", 0.0), raw.get("vy", 0.0)))
    elif isinstance(raw, (tuple, list)) and len(raw) >= 2:
        point = _finite_pair(raw)
        velocity = _finite_pair((raw[2] if len(raw) > 2 else 0.0, raw[3] if len(raw) > 3 else 0.0))
    else:
        return None
    if point is None or velocity is None:
        return None
    return point[0], point[1], velocity[0], velocity[1]


def _pointer_aiming_enabled(world: PolicyWorldState) -> bool:
    if fact_is_true(world.facts, "mouse_capable") or _explicit_aim_point(world.facts.get("aim_target")) is not None:
        return True
    capabilities = world.facts.get("capabilities")
    if isinstance(capabilities, Mapping) and capabilities.get("mouse") is True:
        return True
    if isinstance(capabilities, (set, frozenset, tuple, list)) and "mouse" in capabilities:
        return True
    for role, entry in world.verified_controls.items():
        if role in _POINTER_ROLES:
            return True
        if not isinstance(entry, Mapping):
            continue
        if entry.get("pointer") is True or entry.get("device") in ("mouse", "pointer"):
            return True
        if entry.get("button") in ("left", "middle", "right"):
            return True
    return False


def _fire_target(world: PolicyWorldState) -> tuple[np.ndarray, np.ndarray] | None:
    hero = np.asarray(world.hero_xy, dtype=float).reshape(-1)
    if hero.shape != (2,) or not np.all(np.isfinite(hero)):
        return None
    threats = np.asarray(world.threats, dtype=float)
    if threats.ndim == 2 and threats.shape[0] > 0 and threats.shape[1] >= 2 and np.all(np.isfinite(threats[:, :2])):
        index = int(np.argmin(np.linalg.norm(threats[:, :2] - hero, axis=1)))
        row = threats[index]
        velocity = row[2:4] if row.shape[0] >= 4 else np.zeros(2)
        if not np.all(np.isfinite(velocity)):
            velocity = np.zeros(2)
        return row[:2], np.asarray(velocity, dtype=float)
    aim = _explicit_aim_point(world.facts.get("aim_target"))
    if aim is None:
        return None
    return np.array(aim[:2], dtype=float), np.array(aim[2:], dtype=float)


def _intercept_frames(rx: float, ry: float, vx: float, vy: float, speed: float) -> float | None:
    closing = vx * vx + vy * vy - speed * speed
    linear = 2.0 * (rx * vx + ry * vy)
    gap = rx * rx + ry * ry
    if gap <= 1e-8:
        return 0.0
    if abs(closing) <= 1e-8:
        if linear >= -1e-8:
            return None
        hit = -gap / linear
        return hit if hit >= 0.0 and math.isfinite(hit) else None
    discriminant = linear * linear - 4.0 * closing * gap
    if discriminant < 0.0:
        return None
    root = math.sqrt(discriminant)
    hits = [
        max(0.0, time_s)
        for time_s in ((-linear - root) / (2.0 * closing), (-linear + root) / (2.0 * closing))
        if time_s >= -1e-6 and math.isfinite(time_s)
    ]
    return min(hits) if hits else None


def _lead_aim_pixel(world: PolicyWorldState, hero: np.ndarray, target: np.ndarray, velocity: np.ndarray) -> tuple[int, int] | None:
    viewport = _viewport_size(world.viewport_wh)
    if viewport is None:
        return None
    width, height = viewport
    speed = world.facts.get("projectile_speed_px_per_frame", world.facts.get("projectile_speed"))
    lead = None
    if isinstance(speed, (int, float)) and not isinstance(speed, bool) and math.isfinite(float(speed)) and float(speed) > 0.0:
        lead = _intercept_frames(
            float(target[0] - hero[0]), float(target[1] - hero[1]),
            float(velocity[0]), float(velocity[1]), float(speed),
        )
    if lead is None:
        requested = world.facts.get("lead_frames", 2.0)
        if isinstance(requested, bool) or not isinstance(requested, (int, float)) or not math.isfinite(float(requested)):
            requested = 2.0
        lead = max(0.0, float(requested))
    lead = min(30.0, lead)
    aim_x = float(target[0] + velocity[0] * lead)
    aim_y = float(target[1] + velocity[1] * lead)
    if not math.isfinite(aim_x) or not math.isfinite(aim_y):
        return None
    return (
        int(min(width - 1, max(0, int(round(aim_x))))),
        int(min(height - 1, max(0, int(round(aim_y))))),
    )


def _safe_aim_move_key(world: PolicyWorldState, aim_delta: np.ndarray) -> str | None:
    """A verified cardinal that aims with the shot and does not close a threat sooner."""
    tracked = (
        isinstance(world.threats, np.ndarray) and world.threats.ndim == 2 and world.threats.shape[1] >= 5
    )
    if fact_is_true(world.facts, "hazard_imminent") or not tracked:
        return None
    span = float(np.linalg.norm(aim_delta))
    if not math.isfinite(span) or span <= 1e-6:
        return None
    ux, uy = float(aim_delta[0] / span), float(aim_delta[1] / span)
    horizon, margin = 8, 16.0
    coast = _min_ttc_for_action(world.hero_xy, world.hero_vel, world.threats, world.hero_vel, horizon, margin)
    speed = max(float(np.linalg.norm(world.hero_vel)), 0.005 * _diag(world.viewport_wh))
    best_key = None
    best_align = 0.25
    for name, dx, dy in (("left", -1.0, 0.0), ("right", 1.0, 0.0), ("up", 0.0, -1.0), ("down", 0.0, 1.0)):
        align = ux * dx + uy * dy
        if align <= best_align:
            continue
        key = _control_key(world.verified_controls, f"move_{name}")
        if not isinstance(key, str) or not key or len(key) > 32 or any(ch.isspace() for ch in key):
            continue
        velocity = np.array([dx * speed, dy * speed])
        ttc = _min_ttc_for_action(world.hero_xy, world.hero_vel, world.threats, velocity, horizon, margin)
        if ttc + 1e-6 < coast:
            continue
        best_align = align
        best_key = key
    return best_key


def _pointer_fire_params(x: int, y: int, hold_frames: int, move_key: str | None) -> dict[str, Any]:
    return {
        "steps": [
            {
                "keys": [move_key] if move_key else [],
                "buttons": ["left"],
                "x": int(x),
                "y": int(y),
                "duration_frames": int(hold_frames),
            },
            {"keys": [], "buttons": [], "duration_frames": 0},
        ]
    }


def _mouse_explicitly_denied(world: PolicyWorldState) -> bool:
    if fact_is_false(world.facts, "mouse_capable"):
        return True
    capabilities = world.facts.get("capabilities")
    if isinstance(capabilities, Mapping) and capabilities.get("mouse") is False:
        return True
    if isinstance(capabilities, (set, frozenset, tuple, list)) and "mouse" not in capabilities:
        return True
    return False


def _pointer_fire_available(
    world: PolicyWorldState,
    *,
    aligned: bool,
    primary: str | None,
    implicit: bool = False,
) -> bool:
    if _mouse_explicitly_denied(world):
        return False
    aiming = _pointer_aiming_enabled(world)
    viewport_ok = _viewport_size(world.viewport_wh) is not None
    if aiming and not aligned:
        return viewport_ok
    if not implicit and primary is None and world.threats.size > 0 and viewport_ok:
        return True
    if aiming and primary is None and viewport_ok:
        return True
    return _explicit_aim_point(world.facts.get("aim_target")) is not None and viewport_ok


def _fire_primary_decision(
    world: PolicyWorldState,
    rule_id: str | None,
    *,
    implicit: bool = False,
) -> PolicyDecision | None:
    target = _fire_target(world)
    if target is None:
        return None
    hero = np.asarray(world.hero_xy, dtype=float)
    point, velocity = target
    delta = point - hero
    angle = float(np.arctan2(delta[1], delta[0])) if float(np.linalg.norm(delta)) > 1e-6 else 0.0
    aligned = abs(angle) < _AIM_ALIGN_RAD
    primary = _control_key(world.verified_controls, "primary_action", "action_btn")
    if primary is not None and world.threats.size > 0 and aligned:
        return PolicyDecision(
            tool="sequence",
            params=_sequence_steps([primary], 1),
            rule_id=rule_id,
            executor_kind="constant_velocity",
            reason="fire_primary",
            utility=1.0,
        )
    if not _pointer_fire_available(world, aligned=aligned, primary=primary, implicit=implicit):
        return None
    aim = _lead_aim_pixel(world, hero, point, velocity)
    if aim is None:
        return None
    requested = world.facts.get("fire_frames", 2)
    hold = requested if type(requested) is int and requested in (1, 2) else 2
    return PolicyDecision(
        tool="sequence",
        params=_pointer_fire_params(*aim, hold, _safe_aim_move_key(world, delta)),
        rule_id=rule_id,
        executor_kind="constant_velocity",
        reason="fire_primary",
        utility=1.0,
    )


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
    if danger or fact_is_true(world.facts, "hazard_imminent"):
        return _evade_decision(world, spec, rule_id, "evade_max_ttc")

    fire = _fire_primary_decision(world, rule_id, implicit=True)
    if fire is not None and w_r >= 0.5:
        return fire

    moves = _movement_candidates(world)
    if not moves:
        return _skip("constant_velocity", rule_id, "no_verified_direction")
    reward_dist = _dist_nearest_reward(world.hero_xy, world.rewards)
    w_e = float(spec.weights.get("explore", 0.0))
    explore_idx = (world.frame // 12) % len(moves) if moves else -1
    best_util = -1e9
    best_keys: list[str] = []
    for idx, (klist, vel) in enumerate([([], world.hero_vel), *moves]):
        ttc = _min_ttc_for_action(world.hero_xy, world.hero_vel, world.threats, vel, H, margin)
        sim_pos = world.hero_xy + vel * min(8, H)
        rd = _dist_nearest_reward(sim_pos, world.rewards) if world.rewards.size else reward_dist
        coll = 1.0 if ttc < H * 0.25 else 0.0
        # A tie keeps the current velocity. Break it only while stopped, and only
        # when exploration was requested (live probe, or an explore weight of 0.5+).
        still = float(np.linalg.norm(np.asarray(world.hero_vel, dtype=float))) <= _STILL_SPEED
        explicit_explore = bool(world.allow_live_exploration) or w_e >= 0.5
        explore_bonus = (
            0.01 * w_e
            if explicit_explore and still and not world.rewards.size and klist and ttc >= H * 0.5 and idx - 1 == explore_idx
            else 0.0
        )
        u = w_s * (ttc / H) + w_r * (1.0 - min(rd, diag) / diag) + w_p * world.hud_slope - w_s * coll + explore_bonus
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
    candidates = _clickable_targets(world)
    if not candidates:
        base = _control_key(world.verified_controls, "primary_action", "action_btn")
        if base is None:
            if not world.static_targets:
                pulse = _exploration_pulse(world, spec, "incremental", rule_id)
                if pulse is not None:
                    return pulse
            return _skip("incremental", rule_id, "no_verified_action")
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
    if not world.grid_valid_dirs:
        return _skip("grid", rule_id, "no_grid_neighbors")
    budget_us = min(2000, int(spec.params["bfs_budget_us"]))
    horizon = int(spec.params["bfs_horizon"])
    start = time.perf_counter_ns()
    if len(visited) >= 512 and world.grid_hash not in visited:
        visited.clear()
    visited.add(world.grid_hash)
    queue: deque[tuple[int, str | None, int]] = deque([(world.grid_hash, None, 0)])
    seen: set[int] = {world.grid_hash}

    while queue and (time.perf_counter_ns() - start) / 1000 <= budget_us:
        node, first_key, depth = queue.popleft()
        if depth >= horizon:
            continue
        edges = world.grid_valid_dirs if node == world.grid_hash else world.grid_adjacency.get(node, {})
        for direction, nxt in edges.items():
            key = _control_key(world.verified_controls, f"move_{direction}")
            if key is None or nxt in seen:
                continue
            initial_key = key if first_key is None else first_key
            if nxt is None or nxt not in visited:
                return PolicyDecision(
                    tool="sequence",
                    params=_sequence_steps([initial_key], 1),
                    rule_id=rule_id,
                    executor_kind="grid",
                    reason="grid_advance",
                    utility=float(spec.weights["explore"]),
                )
            seen.add(nxt)
            queue.append((nxt, initial_key, depth + 1))
    return _skip("grid", rule_id, "no_verified_grid_route")


def exec_kinematic(world: PolicyWorldState, spec: PolicySpec, rule_id: str | None = None) -> PolicyDecision:
    on_ground = fact_is_true(world.facts, "on_ground")
    jump_key = _control_key(world.verified_controls, "jump", "jump_btn")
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
    if jump_key is not None and on_ground and (need_jump or fact_is_true(world.facts, "phase_window_ready")):
        return PolicyDecision(
            tool="sequence",
            params=_sequence_steps([jump_key], hold),
            rule_id=rule_id,
            executor_kind="kinematic",
            reason="platform_jump",
            utility=1.2,
        )
    lateral = _control_key(world.verified_controls, "move_right")
    decision_slot = world.frame // max(1, int(world.cadence))
    if not world.rewards.size and (lateral is None or (jump_key is not None and decision_slot % 3 == 2)):
        pulse = _exploration_pulse(world, spec, "kinematic", rule_id, "jump", "jump_btn")
        if pulse is not None:
            return pulse
    if lateral is None:
        return _skip("kinematic", rule_id, "no_verified_action")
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
    targets = _clickable_targets(world)
    for t in targets:
        tid = str(t.get("id", t.get("x", 0)))
        track_trials = t.get("track_trials") is True
        if not track_trials and tried.get(tid, 0) >= 1:
            continue
        if float(t.get("delta_score", 0)) > 0 or int(t.get("samples", 0)) == 0:
            if not track_trials:
                tried[tid] = tried.get(tid, 0) + 1
            drag = t.get("drag_to")
            if drag is not None:
                dx, dy = drag
                return PolicyDecision(
                    tool="drag",
                    params={
                        "x": int(round(float(t["x"]))),
                        "y": int(round(float(t["y"]))),
                        "x2": int(round(float(dx))),
                        "y2": int(round(float(dy))),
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
    if not world.static_targets:
        pulse = _exploration_pulse(world, spec, "turn_based", rule_id)
        if pulse is not None:
            return pulse
    return _skip("turn_based", rule_id, "no_action")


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
        return _skip("ui_stack", rule_id, "no_modal")
    ranked = sorted(
        _clickable_targets(world),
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
    primary = _control_key(world.verified_controls, "primary_action", "action_btn")
    if primary is None:
        return _skip("ui_stack", rule_id, "no_verified_action")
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


def _grid_model_may_fall_through(world: PolicyWorldState, spec: PolicySpec) -> bool:
    """Keep a pure empty grid on skip.

    A grid that still has neighbors may coast after its frontier search fails.
    An empty neighbor map leaves the grid executor only for a live VLM probe
    or a spec that already named a non-grid action.
    """
    if world.grid_valid_dirs:
        return True
    if world.allow_live_exploration:
        return True
    return any(rule.action_kind != "grid_advance" for rule in spec.rules)


@dataclass
class PolicyExecutor:
    visited_hashes: set[int] = field(default_factory=set)
    turn_trials: dict[str, int] = field(default_factory=dict)
    ui_failed: set[str] = field(default_factory=set)
    last_scene_hash: int = -1

    def select_option(self, view: FrameView, memory: GameMemory) -> OptionSpec | PointerTransaction | None:
        """Select a registered option from current, scene-stamped control witnesses."""
        from .capability_registry import check_preconditions, validate_mechanism_params
        from .evidence import current_record
        from .option_executor import OptionSpec, PointerTransaction, TargetSelector, resolve_selector

        stamp = view.stamp
        envelope = current_record(view.input_state.get("verified_controls"), "verified_controls", stamp)
        controls = envelope.get("controls", {})
        if not isinstance(controls, Mapping):
            return None
        allowed_buttons = view.input_state.get("allowed_click_buttons", ("left",))
        if not isinstance(allowed_buttons, (tuple, frozenset)):
            allowed_buttons = ()
        # Game memory can retain controls across restarts. Live witnesses alone
        # carry the scene and execution-frame authority required here.
        pointer = current_record(controls.get("pointer_select"), "verified_controls", stamp)
        button = pointer.get("button")
        if "mouse" in view.capabilities and button in allowed_buttons:
            source_selector, target_selector = TargetSelector("source"), TargetSelector("destination")
            source, target = resolve_selector(source_selector, view), resolve_selector(target_selector, view)
            ready, _ = check_preconditions("pointer_transaction", {
                "pointer_available": True,
                "source_visible": not isinstance(source, TriState),
                "destination_visible": not isinstance(target, TriState),
            }, {})
            costs = view.input_state.get("visible_costs")
            legal = view.input_state.get("legal_target_handles", ())
            if (ready and source.handle_id != target.handle_id and isinstance(costs, Mapping)
                    and source.handle_id in costs and isinstance(legal, (tuple, frozenset))
                    and target.handle_id in legal):
                width, height = view.viewport
                valid, _ = validate_mechanism_params("pointer_transaction", {
                    "tool": "sequence", "button": button,
                    "x": min(width - 1, round(source.cx * width)), "y": min(height - 1, round(source.cy * height)),
                    "end_x": min(width - 1, round(target.cx * width)),
                    "end_y": min(height - 1, round(target.cy * height)),
                })
                if valid:
                    return PointerTransaction(source_selector, target_selector)
        actor_visible = any(target.kind == "hero" and target.is_current(stamp) for target in view.targets)
        if actor_visible:
            for role in ("charge", "charge_button"):
                witness = current_record(controls.get(role), "verified_controls", stamp)
                key, button = witness.get("key"), witness.get("button")
                if (("keyboard" in view.capabilities and isinstance(key, str) and bool(key))
                        or ("mouse" in view.capabilities and button in allowed_buttons)):
                    valid, _ = validate_mechanism_params(
                        "hold_release_charge", {"tool": "sequence", "hold_frames": 3},
                    )
                    if valid:
                        return OptionSpec("hold_release_charge", (role,), 3, 24, "charge_released")
        return None

    def reset_scene(self, scene_hash: int) -> None:
        if scene_hash != self.last_scene_hash:
            if self.last_scene_hash != -1:
                self.visited_hashes.clear()
            self.turn_trials.clear()
            self.ui_failed.clear()
            self.last_scene_hash = scene_hash

    def step(self, world_state: PolicyWorldState, spec: PolicySpec) -> PolicyDecision | None:
        self.reset_scene(world_state.scene_hash)
        first_skip: PolicyDecision | None = None
        for rule in spec.rules:
            if _rule_matches(rule, world_state.facts):
                decision = _dispatch_rule_action(
                    rule.action_kind, world_state, spec, rule.id, self
                )
                if decision is not None and decision.tool != "skip":
                    return decision
                if first_skip is None:
                    first_skip = decision
        mc = spec.model_class
        fallback_decision: PolicyDecision | None = None
        if mc == "constant_velocity":
            fallback_decision = exec_constant_velocity(world_state, spec)
        elif mc == "incremental":
            fallback_decision = exec_incremental(world_state, spec)
        elif mc == "grid":
            fallback_decision = exec_grid(world_state, spec, self.visited_hashes)
            if fallback_decision.tool == "skip" and _grid_model_may_fall_through(world_state, spec):
                fallback_decision = exec_constant_velocity(world_state, spec)
        elif mc == "kinematic":
            fallback_decision = exec_kinematic(world_state, spec)
        elif mc == "turn_based":
            fallback_decision = exec_turn_based(world_state, spec, self.turn_trials)
        elif mc == "ui_stack":
            fallback_decision = exec_ui_stack(world_state, spec, self.ui_failed)
        if fallback_decision is not None and fallback_decision.tool != "skip":
            return fallback_decision
        if world_state.allow_live_exploration and not fact_is_true(world_state.facts, "hazard_imminent"):
            if _clickable_targets(world_state):
                return exec_incremental(world_state, spec)
            pulse = _exploration_pulse(world_state, spec, mc, None)
            if pulse is not None:
                return pulse
        return first_skip if first_skip is not None else fallback_decision


def _infer_model_class(world: PolicyWorldState, identified: str | None) -> str:
    if identified in MODEL_CLASSES:
        return str(identified)
    if world.modal_open:
        return "ui_stack"
    if world.awaiting_commit or fact_is_true(world.facts, "animation_active"):
        return "turn_based"
    if world.grid_valid_dirs:
        return "grid"
    if _clickable_targets(world) and not world.threats.size:
        return "incremental"
    if not fact_is_unknown(world.facts, "on_ground") and world.threats.size:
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
    if fact_is_true(world_state.facts, "hazard_imminent"):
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
