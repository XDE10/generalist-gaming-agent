"""Generic mechanism capability registry (R14 PR-4).

The registry describes reusable interaction mechanisms purely in terms of
generic visible state (facts), execution receipts and the protocol primitives
(``sequence`` / ``click`` / ``scroll`` / ``drag`` / ``wait``).  It contains no
per-title knowledge: every entry must be applicable to any environment that
exposes the listed facts and verified controls.

All records are immutable (frozen dataclasses, tuples, frozensets and
``MappingProxyType``), and every public helper is a pure function.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from .contracts import TriState

__all__ = [
    "ParamBound",
    "MechanismSpec",
    "MECHANISM_REGISTRY",
    "PROTOCOL_PRIMITIVES",
    "get_mechanism",
    "list_mechanisms",
    "validate_mechanism_params",
    "check_preconditions",
]

REGISTRY_VERSION = "1.0.0"

PROTOCOL_PRIMITIVES = frozenset({"sequence", "click", "scroll", "drag", "wait"})
PRIMITIVE_FIELDS = ("primitive", "tool")

CARDINAL_DIRECTIONS = ("down", "left", "right", "up")
POINTER_BUTTONS = ("left", "middle", "right")
COORD_MAX = 4095


@dataclass(frozen=True)
class ParamBound:
    """Type/range constraint of one mechanism parameter.

    ``kind`` is one of ``int``, ``float``, ``bool``, ``enum``, ``str``.
    """

    kind: str
    required: bool = True
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()

    def check(self, name: str, value: Any) -> list[str]:
        errors: list[str] = []
        if self.kind == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                return [f"type error: {name} must be int"]
        elif self.kind == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return [f"type error: {name} must be number"]
            if value != value:  # NaN
                return [f"type error: {name} must not be NaN"]
        elif self.kind == "bool":
            if not isinstance(value, bool):
                return [f"type error: {name} must be bool"]
            return []
        elif self.kind in ("enum", "str"):
            if not isinstance(value, str):
                return [f"type error: {name} must be str"]
            if self.kind == "enum" and value not in self.choices:
                return [f"out of bounds: {name}={value!r} not in {list(self.choices)}"]
            if self.kind == "str" and not value:
                return [f"out of bounds: {name} must be non-empty"]
            return []
        else:  # pragma: no cover - registry construction error
            return [f"type error: {name} has unsupported bound kind {self.kind!r}"]
        if self.minimum is not None and value < self.minimum:
            errors.append(f"out of bounds: {name}={value!r} < {self.minimum!r}")
        if self.maximum is not None and value > self.maximum:
            errors.append(f"out of bounds: {name}={value!r} > {self.maximum!r}")
        return errors


@dataclass(frozen=True)
class MechanismSpec:
    """Immutable description of one generic mechanism."""

    mechanism_id: str
    required_facts: tuple[str, ...]
    effect_types: frozenset[str]
    verification_conditions: tuple[str, ...]
    param_bounds: Mapping[str, ParamBound]
    allowed_primitives: frozenset[str]
    termination_reasons: tuple[str, ...]
    version: str = REGISTRY_VERSION
    required_control_roles: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        object.__setattr__(self, "required_facts", tuple(self.required_facts))
        object.__setattr__(self, "effect_types", frozenset(self.effect_types))
        object.__setattr__(self, "verification_conditions", tuple(self.verification_conditions))
        object.__setattr__(self, "param_bounds", MappingProxyType(dict(self.param_bounds)))
        object.__setattr__(self, "allowed_primitives", frozenset(self.allowed_primitives))
        object.__setattr__(self, "termination_reasons", tuple(self.termination_reasons))
        object.__setattr__(self, "required_control_roles", tuple(self.required_control_roles))
        unknown = self.allowed_primitives - PROTOCOL_PRIMITIVES
        if unknown:
            raise ValueError(f"{self.mechanism_id}: non-protocol primitives {sorted(unknown)}")


_COMMON_TERMINATION = ("lease_expired", "budget_exhausted", "safety_abort")

_COORD = ParamBound("int", minimum=0, maximum=COORD_MAX)
_OPT_COORD = ParamBound("int", required=False, minimum=0, maximum=COORD_MAX)


def _spec(**kwargs: Any) -> MechanismSpec:
    return MechanismSpec(**kwargs)


_SPECS = (
    _spec(
        mechanism_id="cardinal_move",
        required_facts=("actor_visible",),
        effect_types={"actor_translation"},
        verification_conditions=("receipt_inputs_applied", "actor_displacement_observed"),
        param_bounds={
            "direction": ParamBound("enum", choices=CARDINAL_DIRECTIONS),
            "duration_frames": ParamBound("int", minimum=1, maximum=30),
        },
        allowed_primitives={"sequence"},
        termination_reasons=("displacement_verified", "movement_blocked") + _COMMON_TERMINATION,
        required_control_roles=("move",),
    ),
    _spec(
        mechanism_id="pointer_aim_fire",
        required_facts=("pointer_available", "target_visible"),
        effect_types={"projectile_spawned", "target_state_changed"},
        verification_conditions=("receipt_inputs_applied", "target_change_observed"),
        param_bounds={
            "x": _COORD,
            "y": _COORD,
            "button": ParamBound("enum", choices=POINTER_BUTTONS),
            "duration_frames": ParamBound("int", required=False, minimum=1, maximum=30),
        },
        allowed_primitives={"click", "sequence"},
        termination_reasons=("hit_verified", "target_lost") + _COMMON_TERMINATION,
        required_control_roles=("fire",),
    ),
    _spec(
        mechanism_id="hold_release_charge",
        required_facts=("actor_visible",),
        effect_types={"charge_accumulated", "charged_release"},
        verification_conditions=("receipt_hold_duration_matched", "release_effect_observed"),
        param_bounds={
            "hold_frames": ParamBound("int", minimum=1, maximum=240),
            "release_frames": ParamBound("int", required=False, minimum=0, maximum=30),
        },
        allowed_primitives={"sequence"},
        termination_reasons=("released", "charge_interrupted") + _COMMON_TERMINATION,
        required_control_roles=("charge",),
    ),
    _spec(
        mechanism_id="pointer_transaction",
        required_facts=("pointer_available", "source_visible", "destination_visible"),
        effect_types={"object_relocated", "selection_changed"},
        verification_conditions=("receipt_inputs_applied", "source_destination_change_observed"),
        param_bounds={
            "x": _COORD,
            "y": _COORD,
            "end_x": _COORD,
            "end_y": _COORD,
            "button": ParamBound("enum", required=False, choices=POINTER_BUTTONS),
            "duration_ms": ParamBound("int", required=False, minimum=16, maximum=2000),
        },
        allowed_primitives={"drag", "click", "sequence"},
        termination_reasons=("transaction_committed", "transaction_rejected") + _COMMON_TERMINATION,
    ),
    _spec(
        mechanism_id="grid_step",
        required_facts=("grid_detected", "actor_visible"),
        effect_types={"actor_cell_changed"},
        verification_conditions=("receipt_inputs_applied", "actor_cell_delta_matches_direction"),
        param_bounds={
            "direction": ParamBound("enum", choices=CARDINAL_DIRECTIONS),
            "count": ParamBound("int", minimum=1, maximum=16),
        },
        allowed_primitives={"sequence"},
        termination_reasons=("cell_reached", "movement_blocked") + _COMMON_TERMINATION,
        required_control_roles=("move",),
    ),
    _spec(
        mechanism_id="ui_escape",
        required_facts=("ui_overlay_visible",),
        effect_types={"overlay_dismissed"},
        verification_conditions=("receipt_inputs_applied", "overlay_absent_after_action"),
        param_bounds={
            "method": ParamBound("enum", choices=("click", "key", "scroll")),
            "x": _OPT_COORD,
            "y": _OPT_COORD,
            "wheel": ParamBound("int", required=False, minimum=-10, maximum=10),
        },
        allowed_primitives={"sequence", "click", "scroll"},
        termination_reasons=("overlay_dismissed", "overlay_persistent") + _COMMON_TERMINATION,
        required_control_roles=("dismiss",),
    ),
)

MECHANISM_REGISTRY: Mapping[str, MechanismSpec] = MappingProxyType(
    {spec.mechanism_id: spec for spec in _SPECS}
)


def get_mechanism(mechanism_id: str) -> MechanismSpec:
    """Return the spec for ``mechanism_id``; raise ``KeyError`` if unknown."""
    try:
        return MECHANISM_REGISTRY[mechanism_id]
    except (KeyError, TypeError):
        raise KeyError(mechanism_id) from None


def list_mechanisms() -> tuple[str, ...]:
    """Return all registered mechanism ids, sorted."""
    return tuple(sorted(MECHANISM_REGISTRY))


def validate_mechanism_params(mechanism_id: str, params: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Validate ``params`` against the mechanism's bounds and allowed primitives."""
    try:
        spec = get_mechanism(mechanism_id)
    except KeyError:
        return False, [f"unknown mechanism: {mechanism_id!r}"]
    if not isinstance(params, Mapping):
        return False, ["type error: params must be a mapping"]
    errors: list[str] = []
    for name in PRIMITIVE_FIELDS:
        if name in params:
            primitive = params[name]
            if not isinstance(primitive, str) or primitive not in spec.allowed_primitives:
                errors.append(f"unknown primitive: {name}={primitive!r}")
    for name in sorted(k for k in params if k not in PRIMITIVE_FIELDS):
        if not isinstance(name, str) or name not in spec.param_bounds:
            errors.append(f"unknown field: {name!r}")
    for name, bound in spec.param_bounds.items():
        if name not in params:
            if bound.required:
                errors.append(f"missing param: {name}")
            continue
        errors.extend(bound.check(name, params[name]))
    return not errors, errors


def _fact_true(value: Any) -> bool:
    return value is True or (isinstance(value, TriState) and value is TriState.TRUE)


def check_preconditions(
    mechanism_id: str,
    facts: Mapping[str, Any] | None,
    verified_controls: Mapping[str, Any] | None,
) -> tuple[bool, list[str]]:
    """Check required facts are TRUE and required control roles are verified."""
    try:
        spec = get_mechanism(mechanism_id)
    except KeyError:
        return False, [f"unknown mechanism: {mechanism_id!r}"]
    facts = facts if isinstance(facts, Mapping) else {}
    controls = verified_controls if isinstance(verified_controls, Mapping) else {}
    errors: list[str] = []
    for name in spec.required_facts:
        if name not in facts:
            errors.append(f"missing fact: {name}")
        elif not _fact_true(facts[name]):
            errors.append(f"fact not true: {name}={facts[name]!r}")
    for role in spec.required_control_roles:
        witness = controls.get(role)
        if not isinstance(witness, Mapping):
            errors.append(f"unverified control: {role}")
            continue
        key = witness.get("key")
        if not isinstance(key, str) or not key.strip():
            errors.append(f"unverified control: {role} has no key")
    return not errors, errors
