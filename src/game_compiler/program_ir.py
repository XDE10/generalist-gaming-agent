"""Small, typed, bounded program language; no Python evaluation or external I/O.

The optional ``params.program_v1`` extension is validated before installation.
Observation updates and receipt-accepted updates are distinct transactions.
Selectors read only the host's live, stamped perception; no game identity or
model-supplied key binding is part of this language.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

SCHEMA_VERSION = "ggc_program_v1"
MAX_JSON_BYTES = 8192
MAX_NODES = 192
MAX_DEPTH = 8
MAX_STATES = 8
MAX_RULES = 24
MAX_REGISTERS = 8
MAX_OPERATIONS = 256
MAX_TARGETS = 32
IDENTIFIER = re.compile(r"[a-z][a-z0-9_]{0,39}\Z")
FACTS = frozenset({
    "gameplay_confirmed", "hazard_imminent", "plan_failed", "target_visible",
    "scene_changed", "hero_locked", "done", "animation_active", "on_ground",
    "lane_aligned", "landed", "phase_window_ready", "phase_hit",
    "tooltip_visible", "highlight_visible", "content_changed", "input_effect_seen",
})
METRICS = frozenset({
    "elapsed_s", "motion_ratio", "ttc_alert_count", "motion_evidence", "hero_cx",
    "hero_cy", "nearest_ttc_s", "nearest_hazard_dx", "nearest_hazard_dy",
    "fps", "visible_resource",
}) | frozenset(f"motion_{axis}_{i}" for axis in ("x", "y") for i in range(4))
TARGET_KINDS = frozenset({"hero", "hazard", "pickup", "entity", "ui_region", "ocr_button"})
TARGET_FIELDS = frozenset({"cx", "cy", "w", "h", "vx", "vy", "conf"})
INTENTS = frozenset({"control", "point", "click", "release", "wait", "keep", "consult"})


@dataclass(frozen=True)
class Expression:
    kind: str
    value: Any
    args: tuple["Expression", ...] = ()
    value_type: str = "number"


@dataclass(frozen=True)
class Selector:
    kind: str
    order: str = "confidence"
    rank: int = 0


@dataclass(frozen=True)
class RegisterSpec:
    initial: float | bool
    kind: str
    minimum: float = 0.0
    maximum: float = 1.0


@dataclass(frozen=True)
class IntentSpec:
    kind: str
    control: str | None = None
    frames: int = 1
    target: Selector | None = None


@dataclass(frozen=True)
class Rule:
    when: Expression
    intent: IntentSpec
    observe_set: Mapping[str, Expression]
    accepted_set: Mapping[str, Expression]
    next_state: str | None


@dataclass(frozen=True)
class ProgramSpec:
    schema_version: str
    program_hash: str
    ttl_frames: int
    max_wall_s: float
    initial_state: str
    registers: Mapping[str, RegisterSpec]
    states: Mapping[str, tuple[Rule, ...]]
    node_count: int
    _validated: bool = field(default=False, init=False, repr=False, compare=False)


class _Invalid(ValueError):
    pass


def _object(value: Any, required: set[str], optional: set[str] = frozenset()) -> dict:
    if type(value) is not dict or set(value) - required - optional or required - set(value):
        raise _Invalid("bad_object_fields")
    return value


def _identifier(value: Any) -> str:
    if type(value) is not str or IDENTIFIER.fullmatch(value) is None:
        raise _Invalid("bad_identifier")
    return value


def _number(value: Any, low: float = -1e6, high: float = 1e6) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise _Invalid("bad_finite_number")
    return float(value)


def _integer(value: Any, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise _Invalid("bad_integer")
    return value


def _selector(raw: Any) -> Selector:
    value = _object(raw, {"kind"}, {"rank", "order"})
    if value["kind"] not in TARGET_KINDS or value.get("order", "confidence") not in {
        "confidence", "left", "right", "nearest_hero",
    }:
        raise _Invalid("bad_selector")
    return Selector(value["kind"], value.get("order", "confidence"), _integer(value.get("rank", 0), 0, 3))


def _intent(raw: Any) -> IntentSpec:
    value = _object(raw, {"kind"}, {"control", "frames", "target"})
    kind = value["kind"]
    if kind not in INTENTS:
        raise _Invalid("bad_intent_kind")
    control = _identifier(value["control"]) if "control" in value else None
    frames = _integer(value.get("frames", 1), 1, 8)
    target = _selector(value["target"]) if "target" in value else None
    if (kind in {"control", "point", "click"}) != (control is not None):
        raise _Invalid("intent_control_required_only_for_input")
    if (kind in {"point", "click"}) != (target is not None):
        raise _Invalid("intent_target_required_only_for_pointer")
    if kind in {"release", "keep", "consult"} and "frames" in value:
        raise _Invalid("non_timed_intent")
    if kind == "click" and frames != 1:
        raise _Invalid("click_requires_single_pulse")
    return IntentSpec(kind, control, frames, target)


def _json_object(pairs: list[tuple[str, Any]]) -> dict:
    out = {}
    for key, value in pairs:
        if key in out:
            raise _Invalid("duplicate_json_key")
        out[key] = value
    return out


def validate_program_spec(raw: Any) -> tuple[ProgramSpec | None, list[str]]:
    """Reject unknown fields, untyped expressions and unbounded resources."""
    try:
        if isinstance(raw, (str, bytes)):
            if len(raw.encode() if isinstance(raw, str) else raw) > MAX_JSON_BYTES:
                raise _Invalid("json_too_large")
            raw = json.loads(raw, object_pairs_hook=_json_object)
        canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if len(canonical) > MAX_JSON_BYTES:
            raise _Invalid("json_too_large")
        value = _object(raw, {"schema_version", "ttl_frames", "max_wall_s", "initial_state", "registers", "states"})
        if value["schema_version"] != SCHEMA_VERSION:
            raise _Invalid("bad_program_schema")
        ttl = _integer(value["ttl_frames"], 4, 2400)
        wall = _number(value["max_wall_s"], .05, 600)
        initial = _identifier(value["initial_state"])
        regs_raw, states_raw = value["registers"], value["states"]
        if type(regs_raw) is not dict or len(regs_raw) > MAX_REGISTERS:
            raise _Invalid("too_many_or_bad_registers")
        registers = {}
        for name, register in regs_raw.items():
            _identifier(name)
            register = _object(register, {"type", "initial"}, {"min", "max"})
            if register["type"] == "bool":
                if type(register["initial"]) is not bool or set(register) != {"type", "initial"}:
                    raise _Invalid("bad_bool_register")
                registers[name] = RegisterSpec(register["initial"], "bool")
            elif register["type"] == "number":
                if not {"min", "max"} <= set(register):
                    raise _Invalid("number_register_requires_bounds")
                lo, hi = _number(register["min"]), _number(register["max"])
                registers[name] = RegisterSpec(_number(register["initial"], lo, hi), "number", lo, hi)
            else:
                raise _Invalid("bad_register_type")
        if type(states_raw) is not dict or not 1 <= len(states_raw) <= MAX_STATES or initial not in states_raw:
            raise _Invalid("bad_states")
        for name in states_raw:
            _identifier(name)
        nodes = 0

        def expression(raw_expr: Any, depth: int = 0) -> Expression:
            nonlocal nodes
            nodes += 1
            if nodes > MAX_NODES or depth > MAX_DEPTH:
                raise _Invalid("expression_resource_limit")
            if type(raw_expr) is bool:
                return Expression("constant", raw_expr, value_type="bool")
            if type(raw_expr) in (int, float):
                return Expression("constant", _number(raw_expr))
            if type(raw_expr) is not dict:
                raise _Invalid("bad_expression")
            if set(raw_expr) == {"fact"} and raw_expr["fact"] in FACTS:
                return Expression("fact", raw_expr["fact"], value_type="bool")
            if set(raw_expr) == {"metric"} and raw_expr["metric"] in METRICS:
                return Expression("metric", raw_expr["metric"])
            if set(raw_expr) == {"reg"} and raw_expr["reg"] in registers:
                return Expression("register", raw_expr["reg"], value_type=registers[raw_expr["reg"]].kind)
            if set(raw_expr) == {"target", "field"} and raw_expr["field"] in TARGET_FIELDS:
                return Expression("target", (_selector(raw_expr["target"]), raw_expr["field"]))
            op = _object(raw_expr, {"op", "args"})
            arities = {"add": 2, "sub": 2, "mul": 2, "div": 2, "min": 2, "max": 2,
                       "abs": 1, "clamp": 3, "distance": 4, "lt": 2, "le": 2,
                       "gt": 2, "ge": 2, "eq": 2, "ne": 2, "and": 2, "or": 2, "not": 1}
            if type(op["op"]) is not str or op["op"] not in arities or type(op["args"]) is not list:
                raise _Invalid("bad_operator")
            name = op["op"]
            if len(op["args"]) != arities[name]:
                raise _Invalid("bad_operator_arity")
            args = tuple(expression(arg, depth + 1) for arg in op["args"])
            kinds = {arg.value_type for arg in args}
            if name in {"and", "or", "not"}:
                if kinds != {"bool"}:
                    raise _Invalid("boolean_operator_type")
            elif name in {"eq", "ne"}:
                if len(kinds) != 1:
                    raise _Invalid("equality_type_mismatch")
            elif kinds != {"number"}:
                raise _Invalid("numeric_operator_type")
            result = "bool" if name in {"lt", "le", "gt", "ge", "eq", "ne", "and", "or", "not"} else "number"
            return Expression("operation", name, args, result)

        def updates(raw_updates: Any) -> Mapping[str, Expression]:
            if type(raw_updates) is not dict or set(raw_updates) - set(registers):
                raise _Invalid("unknown_register_update")
            out = {}
            for name, raw_expr in raw_updates.items():
                expr = expression(raw_expr)
                if expr.value_type != registers[name].kind:
                    raise _Invalid("register_update_type")
                out[name] = expr
            return MappingProxyType(out)

        states, rules_count = {}, 0
        for name, raw_rules in states_raw.items():
            if type(raw_rules) is not list or not raw_rules:
                raise _Invalid("empty_or_bad_state")
            rules_count += len(raw_rules)
            if rules_count > MAX_RULES:
                raise _Invalid("too_many_rules")
            rules = []
            for raw_rule in raw_rules:
                rule = _object(raw_rule, {"when", "intent"}, {"observe_set", "accepted_set", "next_state"})
                when = expression(rule["when"])
                if when.value_type != "bool":
                    raise _Invalid("condition_must_be_boolean")
                next_state = rule.get("next_state")
                if next_state is not None and next_state not in states_raw:
                    raise _Invalid("unknown_next_state")
                intent = _intent(rule["intent"])
                if intent.kind in {"keep", "consult"} and (rule.get("accepted_set") or next_state is not None):
                    raise _Invalid("keep_consult_cannot_commit_action_state")
                rules.append(Rule(when, intent, updates(rule.get("observe_set", {})),
                                  updates(rule.get("accepted_set", {})), next_state))
            states[name] = tuple(rules)
        spec = ProgramSpec(SCHEMA_VERSION, hashlib.sha256(canonical).hexdigest(), ttl, wall, initial,
                           MappingProxyType(registers), MappingProxyType(states), nodes)
        object.__setattr__(spec, "_validated", True)
        return spec, []
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        return None, [f"program_v1:{exc}"[:160]]


PROGRAM_PROMPT = '''You may add params.program_v1 (otherwise keep the six standard params):
{schema_version:"ggc_program_v1",ttl_frames:4..2400,max_wall_s:0.05..600,initial_state,registers,states}.
Up to 8 registers: {name:{type:"number",initial,min,max}} or {name:{type:"bool",initial}}.
Up to 8 states: {name:[{when,intent,observe_set?,accepted_set?,next_state?},...]}; first TRUE wins.
Expressions: numbers, booleans, {fact:name}, {metric:name}, {reg:name},
{target:{kind,order?,rank?:0..3},field}, {op,args}. Operations: add/sub/mul/div/min/max/abs/clamp/
distance/lt/le/gt/ge/eq/ne/and/or/not. distance args are x1,y1,x2,y2; UNKNOWN never triggers.
Target kinds: hero,hazard,pickup,entity,ui_region,ocr_button. Fields: cx,cy,w,h,vx,vy,conf.
Orders: confidence,left,right,nearest_hero. Coordinates normalized; read only fresh host evidence.
Intent {kind:"control",control:<verified role>,frames:1..8}; wait accepts frames:1..8.
point/click require control and target selector; click frames=1. pointer_select uses grounded UI;
aim/fire/hover require corresponding host evidence. release/keep/consult have no extra fields.
observe_set updates registers once per fresh frame. accepted_set/next_state update only on the
matching accepted receipt, NOT proof of an effect. Gate effects on fresh host facts.
No raw keys, code, loops, I/O, game IDs or titles. Use release when uncertain.'''
