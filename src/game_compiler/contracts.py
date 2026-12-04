"""Deeply immutable P0/P1 contracts for CHIMERA: GAME COMPILER (GGC).

All facts use explicit three-valued logic (`TRUE`, `FALSE`, `UNKNOWN`).
All dicts inside frozen dataclasses are wrapped in `MappingProxyType` so neither
P0 nor P1 workers can mutate shared snapshots or verified plans in place.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
from math import isfinite
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any, Mapping


# These are routing identities, not permission to emit additional output schemas.
# The C0 compiler worker accepts only ``compile``; coach/actor remain reserved.
REQUEST_KINDS = frozenset({"compile", "coach", "actor"})
MAX_REQUEST_ID_CHARS = 256


class TriState(str, Enum):
    TRUE = "TRUE"
    FALSE = "FALSE"
    UNKNOWN = "UNKNOWN"


def finite_number(value: Any) -> float | None:
    if not isinstance(value, Real) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if isfinite(number) else None


def positive_int(value: Any, fallback: int) -> int:
    number = finite_number(value)
    return int(number) if number is not None and number >= 1 else fallback


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in value)
    if value is None or type(value) in (str, int, float, bool, bytes) or isinstance(value, TriState):
        return value
    if type(value).__module__ == "numpy" and type(value).__name__ in ("bool", "bool_"):
        return bool(value)
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    raise TypeError(f"Unsupported mutable snapshot value: {type(value).__name__}")


def _to_wire(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _to_wire(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_to_wire(item) for item in value]
    return value


@dataclass(frozen=True)
class FrameStamp:
    episode_epoch: int
    scene_epoch: int
    frame: int

    def same_generation(self, other: FrameStamp) -> bool:
        return self.episode_epoch == other.episode_epoch and self.scene_epoch == other.scene_epoch


@dataclass(frozen=True)
class TargetHandle:
    handle_id: str
    kind: str  # "ocr_button" | "entity" | "hazard" | "pickup" | "ui_region"
    label: str
    cx: float  # normalized [0, 1]
    cy: float  # normalized [0, 1]
    w: float
    h: float
    conf: float
    expires_at_frame: int
    scene_epoch: int = 1
    episode_epoch: int = 1
    visible: bool = True
    vx: float | None = None  # screen-normalized velocity per second
    vy: float | None = None
    source_frame: int | None = None
    label_hash: str | None = None

    def is_current(self, stamp: FrameStamp) -> bool:
        return (
            self.visible is True
            and self.episode_epoch == stamp.episode_epoch
            and self.scene_epoch == stamp.scene_epoch
            and stamp.frame <= self.expires_at_frame
        )


@dataclass(frozen=True)
class FrameView:
    stamp: FrameStamp
    viewport: tuple[int, int]
    capabilities: frozenset[str]
    targets: tuple[TargetHandle, ...]
    facts: Mapping[str, TriState]
    metrics: Mapping[str, float]
    input_state: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "viewport", tuple(self.viewport))
        object.__setattr__(self, "capabilities", frozenset(self.capabilities))
        object.__setattr__(self, "targets", tuple(self.targets))
        object.__setattr__(self, "facts", _freeze(self.facts))
        object.__setattr__(self, "metrics", _freeze(self.metrics))
        object.__setattr__(self, "input_state", _freeze(self.input_state))


@dataclass(frozen=True)
class ActionProposal:
    tool: str
    params: Mapping[str, Any]
    lease_frames: int
    evidence: str
    skill_id: str = ""
    abstained: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", _freeze(self.params))

    def action_params(self) -> dict[str, Any]:
        """Return an independent copy using the official action schema's dicts and lists."""
        return _to_wire(self.params)


@dataclass(frozen=True)
class CompileRequest:
    request_id: str
    stamp: FrameStamp
    brief_description: str
    brief_controls: str
    viewport: tuple[int, int]
    facts: Mapping[str, str]
    targets: tuple[Mapping[str, Any], ...]
    recent_progress: tuple[Mapping[str, Any], ...]
    allowed_skills: tuple[str, ...]
    image_path: str | None = None
    crop_boxes: tuple[tuple[float, float, float, float], ...] = ()
    schema_version: str = "ggc_dsl_v1"
    image_jpeg: bytes | None = None
    capabilities: frozenset[str] = frozenset()
    scene_hash: str = ""
    category: str = ""
    ledger: Mapping[str, Any] = field(default_factory=dict)
    crop_witnesses: tuple[Mapping[str, Any], ...] = ()
    source_timestamp_s: float | None = None
    crop_compute_ms: float | None = None
    evidence: Mapping[str, Any] = field(default_factory=dict)
    option_preferences: Mapping[str, float] = field(default_factory=dict)
    request_kind: str = "compile"
    document_epoch: int = 0
    temporal_evidence_enabled: bool = False
    event_frames: tuple[Mapping[str, Any], ...] = ()
    event_evidence: Mapping[str, Any] = field(default_factory=dict)
    coach_context: Mapping[str, Any] = field(default_factory=dict)
    memory_enabled: bool = False
    program_enabled: bool = False
    consult_effect_audit: bool = False
    queue_context_enabled: bool = False
    queue_context: Mapping[str, Any] = field(default_factory=dict)
    temporal_motion_enabled: bool = False
    typed_fact_memory_enabled: bool = False
    causal_tracking_enabled: bool = False
    motion_context: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.request_id) is not str or not 1 <= len(self.request_id) <= MAX_REQUEST_ID_CHARS:
            raise ValueError(f"CompileRequest.request_id must be a string of 1..{MAX_REQUEST_ID_CHARS} characters")
        if type(self.request_kind) is not str or self.request_kind not in REQUEST_KINDS:
            raise ValueError("CompileRequest.request_kind must be compile, coach, or actor")
        if type(self.document_epoch) is not int or self.document_epoch < 0:
            raise ValueError("document_epoch must be a non-negative integer")
        if any(type(flag) is not bool for flag in (
            self.temporal_evidence_enabled, self.program_enabled, self.memory_enabled,
            self.consult_effect_audit, self.queue_context_enabled, self.temporal_motion_enabled,
            self.typed_fact_memory_enabled, self.causal_tracking_enabled,
        )):
            raise TypeError("request feature switches must be booleans")
        if len(self.event_frames) > 3:
            raise ValueError("event evidence has at most three real frames")
        if not self.temporal_evidence_enabled and (self.event_frames or self.event_evidence):
            raise ValueError("temporal evidence requires its explicit request feature switch")
        if not self.memory_enabled and self.coach_context:
            raise ValueError("episode memory requires its explicit request feature switch")
        if not self.queue_context_enabled and self.queue_context:
            raise ValueError("queue context requires its explicit request feature switch")
        if not (self.temporal_motion_enabled or self.causal_tracking_enabled) and self.motion_context:
            raise ValueError("motion context requires its explicit request feature switch")
        if self.temporal_motion_enabled and not self.temporal_evidence_enabled:
            raise ValueError("temporal motion requires real temporal evidence")
        if self.typed_fact_memory_enabled and not self.memory_enabled:
            raise ValueError("typed facts require episode memory")
        for value in (self.queue_context, self.motion_context):
            if not isinstance(value, Mapping) or len(json.dumps(_to_wire(value), allow_nan=False).encode()) > 16384:
                raise ValueError("bounded model context exceeds 16 KiB")
        if any(not isinstance(frame, Mapping) or not isinstance(frame.get("image_jpeg"), bytes)
               for frame in self.event_frames):
            raise TypeError("event frames require immutable JPEG bytes")
        if sum(len(frame["image_jpeg"]) for frame in self.event_frames) > 4 * 1024 * 1024:
            raise ValueError("event frame byte budget exceeded")
        object.__setattr__(self, "viewport", tuple(self.viewport))
        object.__setattr__(self, "facts", _freeze(self.facts))
        object.__setattr__(self, "targets", _freeze(self.targets))
        object.__setattr__(self, "recent_progress", _freeze(self.recent_progress))
        object.__setattr__(self, "allowed_skills", tuple(self.allowed_skills))
        object.__setattr__(self, "crop_boxes", _freeze(self.crop_boxes))
        object.__setattr__(self, "capabilities", frozenset(self.capabilities))
        object.__setattr__(self, "ledger", _freeze(self.ledger))
        object.__setattr__(self, "crop_witnesses", _freeze(self.crop_witnesses))
        object.__setattr__(self, "evidence", _freeze(self.evidence))
        object.__setattr__(self, "option_preferences", _freeze(self.option_preferences))
        object.__setattr__(self, "event_frames", _freeze(self.event_frames))
        object.__setattr__(self, "event_evidence", _freeze(self.event_evidence))
        object.__setattr__(self, "coach_context", _freeze(self.coach_context))
        object.__setattr__(self, "queue_context", _freeze(self.queue_context))
        object.__setattr__(self, "motion_context", _freeze(self.motion_context))
        if self.image_jpeg is not None and not isinstance(self.image_jpeg, bytes):
            raise TypeError("CompileRequest.image_jpeg must be immutable bytes")


@dataclass(frozen=True)
class PredicateSpec:
    fact: str
    expected: TriState


@dataclass(frozen=True)
class PrimitiveSpec:
    op: str  # "call_skill" | "observe_until"
    skill_id: str | None = None
    target_handle: str | None = None
    args: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    max_frames: int = 4

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", _freeze(self.args))


@dataclass(frozen=True)
class OptionSpec:
    option_id: str
    goal: str
    preconditions: tuple[PredicateSpec, ...]
    invariants: tuple[PredicateSpec, ...]
    steps: tuple[PrimitiveSpec, ...]
    postconditions: tuple[PredicateSpec, ...]
    abort_conditions: tuple[PredicateSpec, ...]
    ttl_frames: int = 24
    max_calls: int = 4

    def __post_init__(self) -> None:
        for field_name in ("preconditions", "invariants", "steps", "postconditions", "abort_conditions"):
            object.__setattr__(self, field_name, tuple(getattr(self, field_name)))


@dataclass(frozen=True)
class VerifiedPlan:
    schema_version: str
    plan_version: int
    issued_stamp: FrameStamp
    expires_at_frame: int
    primary: OptionSpec
    fallbacks: tuple[OptionSpec, ...] = ()
    _validated: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "fallbacks", tuple(self.fallbacks))
