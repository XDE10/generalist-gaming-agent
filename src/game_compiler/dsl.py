"""Strict JSON v1 constrained DSL schema validator for CHIMERA: GAME COMPILER.

Hard security & real-time guarantees (hardened against all Codex R06 findings):
- Rejects duplicate JSON keys via custom `object_pairs_hook`.
- Rejects falsy wrong-typed `args` (e.g., `args=[]` or `args=0`).
- Per-skill strict argument type, enum, and range validation (never leaks runtime TypeError/ValueError).
- Whitelisted fact names in predicates; `observe_until` MUST declare a valid `wait_fact`.
- Requires an explicit trusted `issued_stamp` (never fabricates a default epoch).
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable

from .contracts import (
    FrameStamp,
    OptionSpec,
    PredicateSpec,
    PrimitiveSpec,
    TriState,
    VerifiedPlan,
)

SCHEMA_VERSION = "ggc_dsl_v1"
MAX_FALLBACKS = 2
MAX_STEPS_PER_OPTION = 4
MAX_TOTAL_PREDICATES = 32
MAX_STR_LEN = 96
MAX_TTL_FRAMES = 120
MAX_STEP_FRAMES = 8
MAX_CALLS_PER_OPTION = 12
MAX_JSON_BYTES = 16 * 1024

ALLOWED_TOP_KEYS = {"schema_version", "plan_version", "ttl_frames", "primary", "fallbacks"}
ALLOWED_OPTION_KEYS = {
    "option_id",
    "goal",
    "preconditions",
    "invariants",
    "steps",
    "postconditions",
    "abort_conditions",
    "ttl_frames",
    "max_calls",
}
ALLOWED_STEP_KEYS = {"op", "skill_id", "target_handle", "args", "max_frames"}
ALLOWED_PRED_KEYS = {"fact", "expected"}
ALLOWED_OPS = {"call_skill", "observe_until"}
ALLOWED_FACTS = {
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
}
ALLOWED_BUTTONS = {"left", "right", "middle"}
ALLOWED_KEY_HINTS = {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "w", "a", "s", "d"}
GRID_DIRECTIONS = frozenset({"up", "down", "left", "right"})
TARGET_HANDLE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,47}")
TARGET_SKILLS = frozenset({
    "activate_target", "aim_and_fire", "drag_throw", "platform_jump", "phase_timing", "hover_and_scroll",
})
OPTIONAL_TARGET_SKILLS = frozenset({"steer_drive"})

SKILL_ARG_WHITELIST: dict[str, set[str]] = {
    "observe": {"max_commit_frames"},
    "activate_target": {"button"},
    "reactive_move": {"safety_margin", "max_commit_frames", "key_hint", "avoid_hazard"},
    "aim_and_fire": {"fire_frames", "prediction_s"},
    "grid_step": {"direction", "lockout_safe"},
    "drag_throw": {"dx_norm", "dy_norm", "hold_frames"},
    "steer_drive": {"steering", "throttle", "brake", "horizon_frames", "curvature_goal"},
    "platform_jump": {"lateral_direction", "jump_style", "jump_control_id", "max_air_frames", "require_landing"},
    "phase_timing": {"action_control_id", "action_kind", "target_phase", "tolerance_frames", "max_wait_frames"},
    "hover_and_scroll": {"operation", "scroll_extent", "hover_observe_frames", "expected_reveal"},
}
REQUIRED_SKILL_ARGS = {
    "aim_and_fire": {"fire_frames"},
    "grid_step": {"direction", "lockout_safe"},
    "drag_throw": {"dx_norm", "dy_norm", "hold_frames"},
    "steer_drive": {"steering"},
    "platform_jump": {"jump_style", "jump_control_id"},
    "phase_timing": {"action_control_id", "action_kind", "target_phase"},
    "hover_and_scroll": {"operation"},
}
SKILL_ARG_ENUMS = {
    "button": frozenset(ALLOWED_BUTTONS),
    "key_hint": frozenset(ALLOWED_KEY_HINTS),
    "direction": GRID_DIRECTIONS,
    "steering": frozenset({"left", "neutral", "right"}),
    "throttle": frozenset({"coast", "low", "medium", "high"}),
    "brake": frozenset({"none", "light", "firm"}),
    "curvature_goal": frozenset({"reduce", "hold", "increase"}),
    "lateral_direction": frozenset({"none", "left", "right"}),
    "jump_style": frozenset({"tap", "hold_short", "hold_long"}),
    "action_kind": frozenset({"tap", "release", "confirm"}),
    "target_phase": frozenset({"rising", "peak", "falling", "trough", "open_window"}),
    "operation": frozenset({"hover", "scroll_up", "scroll_down"}),
    "scroll_extent": frozenset({"small"}),
    "expected_reveal": frozenset({"tooltip", "highlight", "page_change", "none"}),
}
SKILL_ARG_INT_BOUNDS = {
    "max_commit_frames": (1, 4), "fire_frames": (1, 4), "hold_frames": (1, 4),
    "horizon_frames": (1, 4), "max_air_frames": (1, 16), "tolerance_frames": (0, 2),
    "max_wait_frames": (1, 40), "hover_observe_frames": (1, 4),
}
SKILL_ARG_FLOAT_BOUNDS = {
    "safety_margin": (0.05, 2.0), "prediction_s": (0.0, 0.25),
    "dx_norm": (-0.5, 0.5), "dy_norm": (-0.5, 0.5),
}
SKILL_ARG_BOUNDS = {**SKILL_ARG_INT_BOUNDS, **SKILL_ARG_FLOAT_BOUNDS}
SKILL_ARG_BOOLEANS = frozenset({"avoid_hazard", "lockout_safe", "require_landing"})
SKILL_ARG_CONTROL_IDS = frozenset({"jump_control_id", "action_control_id"})


class DSLValidationError(ValueError):
    """Raised when a candidate VLM plan violates GGC DSL v1 safety or schema bounds."""


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise DSLValidationError(f"Duplicate JSON key rejected: {k!r}")
        out[k] = v
    return out


def _reject_constant(value: str) -> Any:
    raise DSLValidationError(f"Non-finite JSON number: {value}")


def _reject_unknown_fields(obj: dict[str, Any], allowed: set[str], field_name: str) -> None:
    extra = obj.keys() - allowed
    if extra:
        raise DSLValidationError(f"{field_name} has unknown keys: {sorted(map(repr, extra))}")


def _check_str(val: Any, name: str, max_len: int = MAX_STR_LEN) -> str:
    if not isinstance(val, str) or not val.strip() or len(val) > max_len:
        raise DSLValidationError(f"{name} must be a non-empty string <= {max_len} chars")
    return val.strip()


def _check_identifier(value: Any, name: str) -> str:
    handle = _check_str(value, name, 48)
    if TARGET_HANDLE.fullmatch(handle) is None:
        raise DSLValidationError(f"{name} must be a symbolic identifier")
    return handle


def _check_int(val: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise DSLValidationError(f"{name} must be int in [{lo}, {hi}]")
    return val


def _check_float(val: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not (lo <= val <= hi):
        raise DSLValidationError(f"{name} must be finite float in [{lo}, {hi}]")
    return float(val)


def _parse_predicates(raw_list: Any, field_name: str, counter: list[int]) -> tuple[PredicateSpec, ...]:
    if not isinstance(raw_list, list):
        raise DSLValidationError(f"{field_name} must be a list")
    out: list[PredicateSpec] = []
    for idx, item in enumerate(raw_list):
        if not isinstance(item, dict):
            raise DSLValidationError(f"{field_name}[{idx}] must be an object")
        _reject_unknown_fields(item, ALLOWED_PRED_KEYS, f"{field_name}[{idx}]")
        fact = _check_str(item.get("fact"), f"{field_name}[{idx}].fact", 64)
        if fact not in ALLOWED_FACTS:
            raise DSLValidationError(f"{field_name}[{idx}].fact {fact!r} is not a registered fact")
        exp_raw = _check_str(item.get("expected", "TRUE"), f"{field_name}[{idx}].expected", 8)
        try:
            exp = TriState(exp_raw.upper())
        except ValueError as exc:
            raise DSLValidationError(f"{field_name}[{idx}].expected invalid: {exp_raw!r}") from exc
        if exp == TriState.UNKNOWN and field_name != "abort_conditions":
            raise DSLValidationError(f"{field_name}[{idx}] cannot authorize UNKNOWN evidence")
        counter[0] += 1
        if counter[0] > MAX_TOTAL_PREDICATES:
            raise DSLValidationError(f"Total predicates exceed max {MAX_TOTAL_PREDICATES}")
        out.append(PredicateSpec(fact=fact, expected=exp))
    return tuple(out)


def _validate_typed_args(op: str, skill_id: str | None, raw_args: Any, idx: int) -> dict[str, Any]:
    if not isinstance(raw_args, dict):
        raise DSLValidationError(f"step[{idx}].args must be an object, got {type(raw_args).__name__}")

    clean: dict[str, Any] = {}
    if op == "observe_until":
        _reject_unknown_fields(raw_args, {"wait_fact"}, f"step[{idx}].args")
        wf = _check_str(raw_args.get("wait_fact"), f"step[{idx}].args.wait_fact", 64)
        if wf not in ALLOWED_FACTS:
            raise DSLValidationError(f"step[{idx}].args.wait_fact {wf!r} is not a registered fact")
        clean["wait_fact"] = wf
        return clean

    assert skill_id is not None
    _reject_unknown_fields(raw_args, SKILL_ARG_WHITELIST[skill_id], f"step[{idx}].args for {skill_id}")
    missing = REQUIRED_SKILL_ARGS.get(skill_id, set()) - raw_args.keys()
    if missing:
        raise DSLValidationError(f"step[{idx}].args for {skill_id} is missing {sorted(missing)}")

    for k, v in raw_args.items():
        name = f"step[{idx}].args.{k}"
        if k in SKILL_ARG_INT_BOUNDS:
            clean[k] = _check_int(v, name, *SKILL_ARG_INT_BOUNDS[k])
        elif k in SKILL_ARG_FLOAT_BOUNDS:
            clean[k] = _check_float(v, name, *SKILL_ARG_FLOAT_BOUNDS[k])
        elif k in SKILL_ARG_ENUMS:
            options = SKILL_ARG_ENUMS[k]
            selected = _check_str(v, name, max(map(len, options)))
            if selected not in options:
                raise DSLValidationError(f"{name} must be one of {sorted(options)}")
            clean[k] = selected
        elif k in SKILL_ARG_BOOLEANS:
            if type(v) is not bool:
                raise DSLValidationError(f"{name} must be bool")
            clean[k] = v
        elif k in SKILL_ARG_CONTROL_IDS:
            clean[k] = _check_identifier(v, name)
        else:
            raise DSLValidationError(f"{name} has no argument schema")
    if clean.get("throttle", "coast") != "coast" and clean.get("brake", "none") != "none":
        raise DSLValidationError(f"step[{idx}] throttle and brake are mutually exclusive")
    return clean


def _parse_step(
    raw: Any, idx: int, allowed_skills: set[str], allowed_targets: frozenset[str] | None,
) -> PrimitiveSpec:
    if not isinstance(raw, dict):
        raise DSLValidationError(f"step[{idx}] must be an object")
    _reject_unknown_fields(raw, ALLOWED_STEP_KEYS, f"step[{idx}]")
    op = _check_str(raw.get("op"), f"step[{idx}].op", 32)
    if op not in ALLOWED_OPS:
        raise DSLValidationError(f"step[{idx}].op {op!r} not in {sorted(ALLOWED_OPS)}")
    max_frames = _check_int(raw.get("max_frames", 4), f"step[{idx}].max_frames", 1, MAX_STEP_FRAMES)

    skill_id: str | None = None
    target_handle: str | None = None
    if op == "call_skill":
        skill_id = _check_str(raw.get("skill_id"), f"step[{idx}].skill_id", 48)
        if skill_id not in allowed_skills:
            raise DSLValidationError(f"Unregistered skill_id: {skill_id!r}")
        if skill_id in TARGET_SKILLS or (skill_id in OPTIONAL_TARGET_SKILLS and "target_handle" in raw):
            target_handle = _check_identifier(raw.get("target_handle"), f"step[{idx}].target_handle")
            if allowed_targets is not None and target_handle not in allowed_targets:
                raise DSLValidationError(f"Unknown target handle: {target_handle!r}")
        elif "target_handle" in raw:
            raise DSLValidationError(f"Skill {skill_id!r} does not accept a target handle")
    else:
        if "skill_id" in raw:
            raise DSLValidationError("observe_until must not specify skill_id")
        if "target_handle" in raw:
            raise DSLValidationError("observe_until must not specify target_handle")

    clean_args = _validate_typed_args(op, skill_id, raw.get("args", {}), idx)
    intervals = {
        "max_commit_frames": 0, "fire_frames": 0, "hold_frames": 1,
        "horizon_frames": 0, "hover_observe_frames": 0,
    }
    for name, extra_frames in intervals.items():
        if name in clean_args and clean_args[name] + extra_frames > max_frames:
            raise DSLValidationError(f"step[{idx}] {name} plus motion must fit step max_frames ({max_frames})")

    return PrimitiveSpec(
        op=op,
        skill_id=skill_id,
        target_handle=target_handle,
        args=clean_args,
        max_frames=max_frames,
    )


def _parse_option(
    raw: Any, allowed_skills: set[str], allowed_targets: frozenset[str] | None, pred_counter: list[int],
) -> OptionSpec:
    if not isinstance(raw, dict):
        raise DSLValidationError("option must be an object")
    _reject_unknown_fields(raw, ALLOWED_OPTION_KEYS, "option")

    option_id = _check_str(raw.get("option_id"), "option_id", 48)
    goal = _check_str(raw.get("goal"), "goal", MAX_STR_LEN)
    ttl_frames = _check_int(raw.get("ttl_frames", 24), "option.ttl_frames", 4, MAX_TTL_FRAMES)
    max_calls = _check_int(raw.get("max_calls", 4), "option.max_calls", 1, MAX_CALLS_PER_OPTION)

    pre = _parse_predicates(raw.get("preconditions", []), "preconditions", pred_counter)
    inv = _parse_predicates(raw.get("invariants", []), "invariants", pred_counter)
    post = _parse_predicates(raw.get("postconditions", []), "postconditions", pred_counter)
    abort = _parse_predicates(raw.get("abort_conditions", []), "abort_conditions", pred_counter)
    if not post and not abort:
        raise DSLValidationError(f"option {option_id!r} must define at least one postcondition or abort_condition")

    raw_steps = raw.get("steps")
    if not isinstance(raw_steps, list) or not (1 <= len(raw_steps) <= MAX_STEPS_PER_OPTION):
        raise DSLValidationError(f"option {option_id!r} steps must have 1..{MAX_STEPS_PER_OPTION} items")
    steps = tuple(_parse_step(st, i, allowed_skills, allowed_targets) for i, st in enumerate(raw_steps))

    return OptionSpec(
        option_id=option_id,
        goal=goal,
        preconditions=pre,
        invariants=inv,
        steps=steps,
        postconditions=post,
        abort_conditions=abort,
        ttl_frames=ttl_frames,
        max_calls=max_calls,
    )


def parse_validate(
    raw: str | dict[str, Any],
    catalog: Iterable[str],
    *,
    issued_stamp: FrameStamp | None = None,
    allowed_targets: Iterable[str] | None = None,
) -> VerifiedPlan:
    """Parse and statically verify a GGC DSL v1 plan. Requires explicit trusted `issued_stamp`."""
    if not isinstance(issued_stamp, FrameStamp) or any(
        type(value) is not int or value < 0
        for value in (issued_stamp.episode_epoch, issued_stamp.scene_epoch, issued_stamp.frame)
    ):
        raise DSLValidationError("issued_stamp must be an explicit trusted FrameStamp")
    if isinstance(raw, str):
        try:
            if len(raw) > MAX_JSON_BYTES or len(raw.encode("utf-8")) > MAX_JSON_BYTES:
                raise DSLValidationError("Raw DSL JSON exceeds 16 KiB limit")
            obj = json.loads(raw, object_pairs_hook=_no_duplicate_keys_hook, parse_constant=_reject_constant)
        except DSLValidationError:
            raise
        except (ValueError, RecursionError) as exc:
            raise DSLValidationError(f"Invalid JSON: {exc}") from exc
    elif isinstance(raw, dict):
        obj = raw
    else:
        raise DSLValidationError("DSL input must be JSON str or dict")

    if not isinstance(obj, dict):
        raise DSLValidationError("Top-level DSL must be a JSON object")
    _reject_unknown_fields(obj, ALLOWED_TOP_KEYS, "Top-level")

    sv = _check_str(obj.get("schema_version"), "schema_version", 32)
    if sv != SCHEMA_VERSION:
        raise DSLValidationError(f"Unsupported schema_version {sv!r}, expected {SCHEMA_VERSION!r}")

    plan_version = _check_int(obj.get("plan_version", 1), "plan_version", 1, 100000)
    ttl_frames = _check_int(obj.get("ttl_frames", 40), "ttl_frames", 4, MAX_TTL_FRAMES)

    allowed_skills = SKILL_ARG_WHITELIST.keys() & set(catalog)
    target_ids = None if allowed_targets is None else frozenset(allowed_targets)
    pred_counter = [0]
    primary = _parse_option(obj.get("primary"), allowed_skills, target_ids, pred_counter)

    raw_fallbacks = obj.get("fallbacks", [])
    if not isinstance(raw_fallbacks, list) or len(raw_fallbacks) > MAX_FALLBACKS:
        raise DSLValidationError(f"fallbacks must be a list of at most {MAX_FALLBACKS} options")
    fallbacks = tuple(_parse_option(fb, allowed_skills, target_ids, pred_counter) for fb in raw_fallbacks)

    plan = VerifiedPlan(
        schema_version=sv,
        plan_version=plan_version,
        issued_stamp=issued_stamp,
        expires_at_frame=issued_stamp.frame + ttl_frames,
        primary=primary,
        fallbacks=fallbacks,
    )
    object.__setattr__(plan, "_validated", True)
    return plan
