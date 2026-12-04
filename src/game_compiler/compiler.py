"""Single-worker compiler with a latest-request slot and verified plan handoff."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import time
import unicodedata
from collections import Counter, deque
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from threading import Condition, Lock, Thread
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol

from .contracts import CompileRequest, FrameStamp, TargetHandle, TriState, VerifiedPlan, _to_wire
from .evidence import current_record, verified_control
from .dsl import (
    ALLOWED_FACTS, ALLOWED_OPS, MAX_JSON_BYTES, SCHEMA_VERSION, SKILL_ARG_ENUMS, SKILL_ARG_WHITELIST,
    DSLValidationError, _no_duplicate_keys_hook, _reject_constant, parse_validate,
)
from .policy_engine import (
    ALLOWED_ACTION_KINDS as POLICY_ACTION_KINDS,
    ALLOWED_FACTS as POLICY_ALLOWED_FACTS,
    ALLOWED_RULE_OPS as POLICY_RULE_OPS,
    MAX_JSON_BYTES as MAX_POLICY_BYTES,
    MODEL_CLASSES as POLICY_MODEL_CLASSES,
    SCHEMA_VERSION as POLICY_SCHEMA_VERSION,
    PolicySpec,
    validate_policy_spec,
)
if __package__ == "game_compiler":
    from telemetry_json import dumps as compact_json_dumps
else:
    from ..telemetry_json import dumps as compact_json_dumps

__all__ = [
    "ALLOWED_SEMANTIC_ROLES", "AsyncCompilerWorker", "BackendOutput", "CompiledPolicyArtifact", "CompileResult",
    "CompilerBackend", "FrameViewBuilder", "SemanticRoleBinding",
    "HeuristicCompilerBackend", "ReplayCompilerBackend", "SubprocessVLMCompilerBackend",
    "SYSTEM_PROMPT_V1", "THREE_SHOT_EXAMPLES",
    "VLMCompilerBackend", "deterministic_repair", "reject_thinking_prefix", "select_controlled_crops",
    "serialize_compact_state",
]

def __getattr__(name: str) -> Any:
    # Retain historical re-exports without importing OpenCV into a compiler-only
    # worker/test process. The real frame builder still requires its real decoder.
    if name in {"FrameViewBuilder", "select_controlled_crops"}:
        from . import frame_view

        value = getattr(frame_view, name)
        globals()[name] = value
        return value
    raise AttributeError(name)


MAX_OUTPUT_TOKENS = 384
DEFAULT_MAX_VISUAL_TOKENS = 4096
# Retain every accepted identity for the latest frame. On saturation refuse new
# identities until the real frame/epoch advances, so replay cannot follow eviction.
MAX_SAME_FRAME_REQUESTS = 64
VLM_QUANTIZATIONS = ("nf4", "bf16", "fp8")
MAX_PROMPT_TARGETS = 8
MAX_TEXT_CHARS = 48
_WHITESPACE_RE = re.compile(r"\s+")
_THINK_PREFIX_RE = re.compile(r"^(?:<think>|```|thought\b|analysis\b|reasoning\b)", re.IGNORECASE)

SYSTEM_PROMPT_V1 = (
    "You are GGC, a constrained compiler for an unknown interactive game. "
    "Compile the current FrameView into one short, verifiable ggc_dsl_v1 JSON object only.\n"
    "HARD RULES:\n"
    "1. Output exactly one JSON object starting with '{'. No Markdown, no prose, no code fences.\n"
    "2. Never emit <think>, analysis, explanations, or scratch work.\n"
    "3. Only DSL v1 operations are allowed: call_skill and observe_until.\n"
    "4. Never emit raw screen coordinates (x, y, pixel positions), arbitrary key sequences, Python, or JS.\n"
    "5. Reference targets only via current FrameView target_handle ids; never invent handle ids.\n"
    "6. Use only listed skills and their exact typed parameter schemas.\n"
    "7. Use only whitelisted tri-state facts (TRUE, FALSE, UNKNOWN); missing or stale evidence is UNKNOWN.\n"
    "8. Every option has at most 4 steps, a finite frame bound, and a verifiable postcondition or abort condition.\n"
    "9. observe_until requires args.wait_fact from the allowed facts.\n"
    "10. Never infer game_id, title, or public-game identity; rely solely on current visual/semantic evidence.\n"
    f"Allowed facts: {', '.join(sorted(ALLOWED_FACTS))}."
)
_SYSTEM_PROMPT = SYSTEM_PROMPT_V1

THREE_SHOT_EXAMPLES: tuple[tuple[str, str], ...] = (
    (
        '{"category":"menu_ambiguity","facts":{"gameplay_confirmed":"FALSE","hazard_imminent":"FALSE","target_visible":"TRUE"},"skills":["activate_target","observe"],"targets":[{"handle_id":"ocr_0","kind":"ocr_button","label":"Start"}]}',
        '{"schema_version":"ggc_dsl_v1","ttl_frames":24,"primary":{"option_id":"start_game","goal":"Activate visible start control","steps":[{"op":"call_skill","skill_id":"activate_target","target_handle":"ocr_0","max_frames":2}],"postconditions":[{"fact":"gameplay_confirmed","expected":"TRUE"}],"abort_conditions":[{"fact":"hazard_imminent","expected":"TRUE"}]}}',
    ),
    (
        '{"category":"menu_ambiguity","facts":{"gameplay_confirmed":"TRUE","hazard_imminent":"FALSE","target_visible":"TRUE","target_resolved":"UNKNOWN"},"skills":["observe","activate_target"],"targets":[{"handle_id":"opt_a","kind":"ocr_button","label":"A"},{"handle_id":"opt_b","kind":"ocr_button","label":"B"}]}',
        '{"schema_version":"ggc_dsl_v1","ttl_frames":16,"primary":{"option_id":"observe_ambiguous_modal","goal":"Observe until target is resolved","steps":[{"op":"observe_until","args":{"wait_fact":"target_resolved"},"max_frames":8}],"postconditions":[{"fact":"target_resolved","expected":"TRUE"}]}}',
    ),
    (
        '{"category":"continuous_action","facts":{"gameplay_confirmed":"TRUE","hazard_imminent":"TRUE","target_visible":"TRUE"},"skills":["reactive_move","observe"],"targets":[]}',
        '{"schema_version":"ggc_dsl_v1","ttl_frames":12,"primary":{"option_id":"evade_hazard","goal":"Evade imminent hazard","steps":[{"op":"call_skill","skill_id":"reactive_move","max_frames":2}],"postconditions":[{"fact":"hazard_imminent","expected":"FALSE"}],"abort_conditions":[{"fact":"scene_changed","expected":"TRUE"}]}}',
    ),
)

SYSTEM_PROMPT_POLICY_V2 = (
    "You are GGC, a real-time visual game policy compiler for an unknown HTML5 game. "
    "Inspect the live game frame(s) and state, then compile one verifiable ggc_policy_v2 JSON object only.\n"
    "HARD RULES:\n"
    "1. Output exactly one JSON object starting with '{'. No Markdown, no prose, no code fences, no <think>.\n"
    "2. Include these top-level keys: schema_version, ttl_frames, model_class, weights, params, rules. "
    "Optional roles maps a mark id to hero, hazard, reward, neutral, or ui_button. Any other key is invalid.\n"
    "3. schema_version MUST be \"ggc_policy_v2\"; ttl_frames MUST be an integer in [60, 2400] (use 600).\n"
    f"4. model_class MUST be one of: {', '.join(sorted(POLICY_MODEL_CLASSES))}.\n"
    "5. weights MUST have exact keys survive, reward, progress, explore (floats in [0.0, 2.0]).\n"
    "6. params MUST have exact keys ttc_horizon_frames (int 2..16), dodge_margin_px (float 2.0..120.0), "
    "bfs_horizon (int 2..16), bfs_budget_us (int 100..2500), roi_min_samples (int 1..5), stall_frames (int 20..400).\n"
    "7. rules is a list of 1..8 objects, each with exact keys id, when, action_kind; "
    "when has exact keys fact, op, value.\n"
    f"Allowed facts: {', '.join(sorted(POLICY_ALLOWED_FACTS))}.\n"
    f"Allowed op: {', '.join(sorted(POLICY_RULE_OPS))}.\n"
    f"Allowed action_kind: {', '.join(sorted(POLICY_ACTION_KINDS))}.\n"
    "8. Never emit raw coordinates, key names, or extra keys; rely solely on visual and state evidence."
)

POLICY_V2_THREE_SHOT_EXAMPLES: tuple[tuple[str, str], ...] = (
    (
        '{"category":"continuous_action","description":"Dodge enemies and shoot targets","controls":"Arrow keys move, Space shoots","facts":{"gameplay_confirmed":"TRUE","hazard_imminent":"FALSE","target_visible":"TRUE"}}',
        '{"schema_version":"ggc_policy_v2","ttl_frames":600,"model_class":"constant_velocity","weights":{"survive":1.2,"reward":0.9,"progress":0.6,"explore":0.3},"params":{"ttc_horizon_frames":10,"dodge_margin_px":24.0,"bfs_horizon":8,"bfs_budget_us":1500,"roi_min_samples":2,"stall_frames":120},"rules":[{"id":"r_evade","when":{"fact":"hazard_imminent","op":"eq","value":"TRUE"},"action_kind":"evade_max_ttc"},{"id":"r_fire","when":{"fact":"target_visible","op":"eq","value":"TRUE"},"action_kind":"fire_primary"},{"id":"r_reward","when":{"fact":"gameplay_confirmed","op":"eq","value":"TRUE"},"action_kind":"chase_reward"}]}',
    ),
    (
        '{"category":"grid_puzzle","description":"Navigate maze and collect coins","controls":"WASD movement","facts":{"gameplay_confirmed":"TRUE","hazard_imminent":"FALSE","target_visible":"TRUE"}}',
        '{"schema_version":"ggc_policy_v2","ttl_frames":600,"model_class":"grid","weights":{"survive":1.0,"reward":1.0,"progress":0.8,"explore":0.5},"params":{"ttc_horizon_frames":8,"dodge_margin_px":16.0,"bfs_horizon":12,"bfs_budget_us":2000,"roi_min_samples":2,"stall_frames":100},"rules":[{"id":"r_evade","when":{"fact":"hazard_imminent","op":"eq","value":"TRUE"},"action_kind":"evade_max_ttc"},{"id":"r_grid","when":{"fact":"gameplay_confirmed","op":"eq","value":"TRUE"},"action_kind":"grid_advance"}]}',
    ),
    (
        '{"category":"menu_ambiguity","description":"Click upgrades and manage resources","controls":"Mouse click","facts":{"gameplay_confirmed":"TRUE","hazard_imminent":"FALSE","target_visible":"TRUE"}}',
        '{"schema_version":"ggc_policy_v2","ttl_frames":600,"model_class":"incremental","weights":{"survive":0.6,"reward":1.2,"progress":1.0,"explore":0.7},"params":{"ttc_horizon_frames":6,"dodge_margin_px":12.0,"bfs_horizon":6,"bfs_budget_us":1200,"roi_min_samples":2,"stall_frames":90},"rules":[{"id":"r_ui","when":{"fact":"target_visible","op":"eq","value":"TRUE"},"action_kind":"explore_roi"},{"id":"r_commit","when":{"fact":"done","op":"eq","value":"FALSE"},"action_kind":"commit_turn"}]}',
    ),
)
_FALLBACK_CROPS = (
    (0.02, 0.02, 0.48, 0.48), (0.52, 0.02, 0.98, 0.48),
    (0.02, 0.52, 0.48, 0.98), (0.52, 0.52, 0.98, 0.98),
)


@dataclass(frozen=True)
class BackendOutput:
    raw: str
    gpu_seconds: float = 0.0
    ttft_ms: float | None = None
    tokens_per_second: float | None = None
    output_tokens: int | None = None
    fallback_crops: int = 0
    input_tokens: int | None = None
    visual_tokens: int | None = None
    allow_repair: bool = False
    crop_sizes: tuple[tuple[int, int], ...] = ()
    visual_resolution_retried: bool = False
    telemetry: dict[str, Any] | None = None


class CompilerBackend(Protocol):
    def compile(self, request: CompileRequest) -> BackendOutput | str:
        """Return a candidate DSL string. Verification always happens in the worker."""
        ...


ALLOWED_SEMANTIC_ROLES = frozenset({"hero", "hazard", "reward", "neutral", "ui_button"})
_POLICY_FIELD_KEYS = frozenset({"schema_version", "ttl_frames", "model_class", "weights", "params", "rules"})
_ROLE_OBJECT_KEYS = frozenset({"role", "confidence", "episode_epoch", "scene_epoch", "source_frame", "valid_until"})
_MARK_ID = re.compile(r"\S{1,512}")


@dataclass(frozen=True)
class SemanticRoleBinding:
    """VLM mark label with an explicit generation and lifetime.

    A binding is a semantic candidate. It never becomes a verified control.
    """

    mark_id: str
    role: str
    episode_epoch: int
    scene_epoch: int
    source_frame: int
    valid_until: int
    confidence: float
    handle_id: str | None = None

    def is_active(self, stamp: FrameStamp) -> bool:
        if self.role not in ALLOWED_SEMANTIC_ROLES or not _MARK_ID.fullmatch(self.mark_id):
            return False
        if type(self.confidence) not in (int, float) or isinstance(self.confidence, bool):
            return False
        if not math.isfinite(self.confidence) or not 0 < float(self.confidence) <= 1:
            return False
        if type(self.episode_epoch) is not int or type(self.scene_epoch) is not int:
            return False
        if type(self.source_frame) is not int or type(self.valid_until) is not int:
            return False
        return (
            self.episode_epoch == stamp.episode_epoch
            and self.scene_epoch == stamp.scene_epoch
            and 0 <= self.source_frame <= stamp.frame <= self.valid_until
        )


@dataclass(frozen=True)
class SemanticEntity:
    """Screen geometry derived from one active role binding."""

    role: str
    mark_id: str
    handle_id: str
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    confidence: float


@dataclass(frozen=True)
class CompiledPolicyArtifact:
    spec: PolicySpec
    stamp: FrameStamp
    role_bindings: Mapping[str, SemanticRoleBinding] = field(default_factory=dict)

    def __post_init__(self) -> None:
        frozen = {}
        for mark, binding in dict(self.role_bindings).items():
            if not isinstance(binding, SemanticRoleBinding):
                raise TypeError("role_bindings values must be SemanticRoleBinding")
            frozen[str(mark)] = binding
        object.__setattr__(self, "role_bindings", MappingProxyType(frozen))

    @property
    def expires_at_frame(self) -> int:
        return self.stamp.frame + self.spec.ttl_frames

    def is_current(self, stamp: FrameStamp) -> bool:
        return stamp.same_generation(self.stamp) and self.stamp.frame <= stamp.frame < self.expires_at_frame


@dataclass(frozen=True)
class CompileResult:
    request_id: str
    stamp: FrameStamp
    status: str
    plan: VerifiedPlan | None
    latency_ms: float
    queue_ms: float
    gpu_seconds: float = 0.0
    schema_valid: bool = False
    error: str | None = None
    ttft_ms: float | None = None
    tokens_per_second: float | None = None
    output_tokens: int | None = None
    fallback_crops: int = 0
    expires_at_frame: int | None = None
    input_tokens: int | None = None
    visual_tokens: int | None = None
    crop_sizes: tuple[tuple[int, int], ...] = ()
    visual_resolution_retried: bool = False
    compiled_policy: CompiledPolicyArtifact | None = None
    output_schema: str = SCHEMA_VERSION
    telemetry: dict[str, Any] | None = None
    request_kind: str = "compile"
    # gpu_seconds preserves the raw backend measurement. The optional charge
    # keeps old constructed results compatible and makes the C0 wall budget
    # explicit without relabeling HTTP/CPU wall time as CUDA time.
    charged_seconds: float | None = None
    error_code: str | None = None

    @property
    def total_ms(self) -> float:
        return self.latency_ms

    @property
    def gpu_s(self) -> float:
        return self.gpu_seconds if self.charged_seconds is None else self.charged_seconds


@dataclass(frozen=True)
class _Work:
    request: CompileRequest
    epoch: int
    sequence: int
    offered_at: float
    grant_id: str | None = None


class _ReplayMiss(LookupError):
    pass


def _stamp_key(stamp: FrameStamp) -> tuple[int, int, int]:
    return stamp.episode_epoch, stamp.scene_epoch, stamp.frame


def _current_target_expiries(request: CompileRequest) -> dict[str, int]:
    expiry = {}
    ambiguous = set()
    stamp = request.stamp
    for target in request.targets:
        handle_id = target.get("handle_id")
        if not isinstance(handle_id, str) or not handle_id:
            continue
        end = target.get("expires_at_frame")
        if (
            target.get("visible") is not True or type(end) is not int or end < stamp.frame
            or target.get("episode_epoch") != stamp.episode_epoch or target.get("scene_epoch") != stamp.scene_epoch
        ):
            continue
        if handle_id in expiry:
            ambiguous.add(handle_id)
        expiry[handle_id] = end
    return {handle: end for handle, end in expiry.items() if handle not in ambiguous}


def _declares_policy(raw: str) -> bool:
    try:
        document = decode_json_output(raw)
    except (ValueError, RecursionError, DSLValidationError):
        return False
    if not isinstance(document, dict):
        return False
    if POLICY_SCHEMA_VERSION in (document.get("schema"), document.get("schema_version")):
        return True
    policy = document.get("policy")
    return isinstance(policy, dict) and POLICY_SCHEMA_VERSION in (policy.get("schema"), policy.get("schema_version"))


def _policy_schema(document: Mapping[str, Any]) -> str | None:
    schema = document.get("schema", document.get("schema_version"))
    return schema if isinstance(schema, str) else None


def _unwrap_policy_document(document: dict[str, Any]) -> tuple[dict[str, Any], Any]:
    """Accept a flat policy or a `{policy, roles}` envelope. Unknown keys stay visible."""
    nested = document.get("policy")
    top_schema = _policy_schema(document)
    nested_schema = _policy_schema(nested) if isinstance(nested, Mapping) else None
    if isinstance(nested, dict) and top_schema != POLICY_SCHEMA_VERSION and nested_schema == POLICY_SCHEMA_VERSION:
        if set(document) - {"policy", "roles"}:
            raise DSLValidationError("Unexpected policy fields")
        return dict(nested), document.get("roles", None) if "roles" in document else None
    roles = document["roles"] if "roles" in document else None
    return {key: value for key, value in document.items() if key != "roles"}, roles


def _strict_int(value: Any, message: str) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise DSLValidationError(message)
    return value


def _compile_handle(mark: str, targets: tuple[Mapping[str, Any], ...] | Any, stamp: FrameStamp) -> str | None:
    for target in targets or ():
        if not isinstance(target, Mapping):
            continue
        handle = target.get("handle_id")
        label = target.get("label")
        if handle != mark and label != mark:
            continue
        if not isinstance(handle, str) or not handle:
            continue
        if target.get("visible") is False:
            continue
        episode, scene = target.get("episode_epoch"), target.get("scene_epoch")
        if type(episode) is int and episode != stamp.episode_epoch:
            continue
        if type(scene) is int and scene != stamp.scene_epoch:
            continue
        expires = target.get("expires_at_frame")
        if type(expires) is int and expires < stamp.frame:
            continue
        return handle
    return None


def semantic_bindings_from_roles(
    roles: Any, stamp: FrameStamp, ttl_frames: int, targets: Any = (),
) -> dict[str, SemanticRoleBinding]:
    """Validate a roles object. Unknown marks are kept so consumers can ignore them."""
    if not isinstance(roles, dict):
        raise DSLValidationError("Unexpected policy fields")
    ttl = _strict_int(ttl_frames, "Invalid semantic role lifetime")
    if ttl < 1:
        raise DSLValidationError("Invalid semantic role lifetime")
    horizon = stamp.frame + ttl
    bindings = {}
    for mark, value in roles.items():
        if type(mark) is not str or _MARK_ID.fullmatch(mark) is None:
            raise DSLValidationError("Unexpected policy fields")
        episode, scene = stamp.episode_epoch, stamp.scene_epoch
        source, valid, confidence = stamp.frame, horizon, 1.0
        if isinstance(value, str):
            role = value
        elif isinstance(value, dict):
            if set(value) - _ROLE_OBJECT_KEYS or "role" not in value:
                raise DSLValidationError("Unexpected policy fields")
            role = value["role"]
            if "confidence" in value:
                raw_confidence = value["confidence"]
                if isinstance(raw_confidence, bool) or not isinstance(raw_confidence, (int, float)):
                    raise DSLValidationError("Invalid semantic role confidence")
                if not math.isfinite(float(raw_confidence)) or not 0 <= float(raw_confidence) <= 1:
                    raise DSLValidationError("Invalid semantic role confidence")
                confidence = float(raw_confidence)
            if "episode_epoch" in value:
                episode = _strict_int(value["episode_epoch"], "Invalid semantic role lifetime")
            if "scene_epoch" in value:
                scene = _strict_int(value["scene_epoch"], "Invalid semantic role lifetime")
            if "source_frame" in value:
                source = _strict_int(value["source_frame"], "Invalid semantic role lifetime")
            if "valid_until" in value:
                valid = min(horizon, _strict_int(value["valid_until"], "Invalid semantic role lifetime"))
        else:
            raise DSLValidationError("Unexpected policy fields")
        if type(role) is not str or role not in ALLOWED_SEMANTIC_ROLES:
            raise DSLValidationError("Invalid semantic role")
        bindings[mark] = SemanticRoleBinding(
            mark, role, episode, scene, source, valid, confidence, _compile_handle(mark, targets, stamp),
        )
    return bindings


def resolve_semantic_entities(
    bindings: Mapping[str, SemanticRoleBinding], stamp: FrameStamp, targets: Any,
    viewport: tuple[Any, Any], fps: float,
) -> tuple[SemanticEntity, ...]:
    """Map active bindings onto current targets. Neutral and UI labels add no geometry."""
    if not bindings or len(viewport) != 2:
        return ()
    try:
        width, height, rate = float(viewport[0]), float(viewport[1]), float(fps)
    except (TypeError, ValueError):
        return ()
    if not (width > 0 and height > 0 and math.isfinite(rate) and rate > 0):
        return ()
    chosen: dict[str, tuple[SemanticRoleBinding, TargetHandle]] = {}
    for binding in bindings.values():
        if not isinstance(binding, SemanticRoleBinding) or not binding.is_active(stamp):
            continue
        if binding.role not in {"hero", "hazard", "reward"}:
            continue
        keys = {binding.mark_id}
        if isinstance(binding.handle_id, str) and binding.handle_id:
            keys.add(binding.handle_id)
        target = next((
            item for item in targets
            if isinstance(item, TargetHandle) and item.is_current(stamp)
            and (item.handle_id in keys or item.label in keys)
        ), None)
        if target is None:
            continue
        current = chosen.get(target.handle_id)
        rank = (float(binding.confidence), binding.mark_id)
        if current is None or rank > (float(current[0].confidence), current[0].mark_id):
            chosen[target.handle_id] = (binding, target)
    entities = []
    for binding, target in chosen.values():
        vx = 0.0 if target.vx is None else float(target.vx) * width / rate
        vy = 0.0 if target.vy is None else float(target.vy) * height / rate
        x, y = float(target.cx) * width, float(target.cy) * height
        radius = math.hypot(float(target.w) * width, float(target.h) * height) / 2
        if not all(math.isfinite(value) for value in (x, y, vx, vy, radius)) or radius < 0:
            continue
        entities.append(SemanticEntity(
            binding.role, binding.mark_id, target.handle_id, x, y, vx, vy, radius, float(binding.confidence),
        ))
    return tuple(entities)


def _validate_compiled_policy(raw: str, stamp: FrameStamp, targets: Any = (), *,
                              program_enabled: bool = False) -> CompiledPolicyArtifact:
    document = decode_json_output(raw)
    if len(raw.encode("utf-8")) > MAX_POLICY_BYTES:
        raise DSLValidationError("Policy JSON exceeds 8 KiB limit")
    policy, roles = _unwrap_policy_document(document)
    if policy.pop("schema", POLICY_SCHEMA_VERSION) != POLICY_SCHEMA_VERSION:
        raise DSLValidationError("Conflicting policy schema tags")
    policy.setdefault("schema_version", POLICY_SCHEMA_VERSION)
    if set(policy) - _POLICY_FIELD_KEYS:
        raise DSLValidationError("Unexpected policy fields")
    try:
        spec, errors = validate_policy_spec(policy, program_runtime_enabled=program_enabled)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DSLValidationError("Invalid policy field values") from exc
    if spec is None:
        raise DSLValidationError(f"Invalid policy: {', '.join(errors)}")
    if "program_v1" in spec.params and spec.params["program_v1"].ttl_frames > spec.ttl_frames:
        raise DSLValidationError("Program TTL exceeds its enclosing source policy TTL")
    # The executor resolves semantic roles and targets against live evidence.
    # A policy has no fields for model-supplied key bindings or coordinates.
    if (set(policy["weights"]) != set(spec.weights) or set(policy["params"]) != set(spec.params)
            or any(set(rule) != {"id", "when", "action_kind"} or set(rule["when"]) != {"fact", "op", "value"}
                   for rule in policy["rules"])):
        raise DSLValidationError("Unexpected policy weight, parameter or rule fields")
    bindings = {} if roles is None else semantic_bindings_from_roles(roles, stamp, spec.ttl_frames, targets)
    spec = replace(spec, weights=MappingProxyType(spec.weights), params=MappingProxyType(spec.params))
    return CompiledPolicyArtifact(spec, stamp, bindings)


class SubprocessVLMCompilerBackend:
    """Bridge the compiler thread to a single spawned inference process."""

    is_vlm = True
    _MODEL_FACTORY = f"{__name__}:_subprocess_model_factory"

    def __init__(
        self, model_options: Mapping[str, Any] | None = None, *,
        backend_factory_path: str | None = None, request_timeout_s: float = 120.0,
    ) -> None:
        self._factory_path = backend_factory_path or self._MODEL_FACTORY
        self._model_options = dict(model_options) if model_options is not None else {
            "model_dir": os.environ.get("GGC_MODEL_DIR") or os.environ.get("GGC_VLM_DIR"),
            "model_family": os.environ.get("GGC_MODEL_FAMILY", "auto"),
            "quantization": os.environ.get("GGC_VLM_QUANTIZATION", "nf4"),
            "max_visual_tokens": int(os.environ.get("GGC_MAX_VISUAL_TOKENS", DEFAULT_MAX_VISUAL_TOKENS)),
        }
        self._request_timeout_s = request_timeout_s
        self._lock = Lock()
        self._client = None
        self._min_generation = 0
        self._closed = False
        self._restarts = self._drops = 0

    def compile(self, request: CompileRequest, *, generation: int = 0) -> BackendOutput | str:
        from .vlm_server import VLMClient

        payload = {"request": {f.name: _to_wire(getattr(request, f.name)) for f in fields(request)}}
        stamp = request.stamp
        payload["request"]["stamp"] = asdict(stamp)
        if self._factory_path == self._MODEL_FACTORY:
            payload["model_options"] = self._model_options
        with self._lock:
            if self._closed or generation < self._min_generation:
                raise RuntimeError("Subprocess VLM request was cancelled")
            if self._client is None:
                self._client = VLMClient(self._factory_path, request_timeout_s=self._request_timeout_s)
            client = self._client
            ticket = client.submit(payload, episode_epoch=stamp.episode_epoch, scene_epoch=stamp.scene_epoch,
                                   source_frame=stamp.frame)
            if ticket is None:
                self._drops += 1
                raise RuntimeError("Subprocess VLM unavailable")
        # Only the compiler thread waits. Agent.step uses AsyncCompilerWorker.offer/poll_result.
        while True:
            reply = client.poll(episode_epoch=stamp.episode_epoch, scene_epoch=stamp.scene_epoch,
                                current_frame=stamp.frame)
            if reply is not None:
                if not reply.ok or reply.raw_text is None:
                    raise RuntimeError((reply.error or "Subprocess VLM failed").strip().splitlines()[-1])
                if self._factory_path != self._MODEL_FACTORY:
                    return reply.raw_text
                output = json.loads(reply.raw_text)
                output["crop_sizes"] = tuple(tuple(size) for size in output["crop_sizes"])
                return BackendOutput(**output)
            if not client.stats().inflight:
                raise RuntimeError("Subprocess VLM request did not complete")
            time.sleep(.01)

    @staticmethod
    def _client_drops(stats: Any) -> int:
        return stats.dropped_stale_epoch + stats.timed_out + stats.worker_crashes

    def stats(self) -> dict[str, int | bool]:
        with self._lock:
            stats = self._client.stats() if self._client is not None else None
            return {
                "vlm_subprocess_enabled": True,
                "vlm_subprocess_restarts": self._restarts + (stats.restarts if stats is not None else 0),
                "vlm_subprocess_drops": self._drops + (self._client_drops(stats) if stats is not None else 0),
            }

    def _reap_client(self) -> None:
        # The caller holds the adapter lock so a new child cannot start before the old one is reaped.
        if self._client is not None:
            self._drops += self._client.stats().inflight
            self._client.close(timeout=0.0)
            stats = self._client.stats()
            self._restarts += stats.restarts
            self._drops += self._client_drops(stats)
            self._client = None

    def reset_for_new_game(self, generation: int) -> None:
        with self._lock:
            self._min_generation = generation
            self._reap_client()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._reap_client()


def _subprocess_model_factory() -> Callable[[dict[str, Any]], str]:
    backend = None

    def infer(payload: dict[str, Any]) -> str:
        nonlocal backend
        if backend is None:
            backend = VLMCompilerBackend(**payload["model_options"])
        request = {**payload["request"], "stamp": FrameStamp(**payload["request"]["stamp"])}
        return json.dumps(asdict(backend.compile(CompileRequest(**request))), allow_nan=False)

    return infer


class AsyncCompilerWorker:
    """Own one backend thread, one running request and one replaceable queued request."""

    def __init__(self, backend: CompilerBackend, *, accounting_mode: str = "backend_reported",
                 preserve_active: bool = False, allow_coach: bool = False) -> None:
        if accounting_mode not in ("backend_reported", "request_wall"):
            raise ValueError("accounting_mode must be backend_reported or request_wall")
        self._backend = backend
        self._accounting_mode = accounting_mode
        self._preserve_active = bool(preserve_active)
        self._allowed_request_kinds = frozenset({"compile", "coach"} if allow_coach else {"compile"})
        self._lock = Lock()
        self._condition = Condition(self._lock)
        self._epoch: tuple[int, FrameStamp | None] = (0, None)
        self._last_offer: tuple[int, FrameStamp] | None = None
        self._same_frame_identities: set[tuple[str, str]] = set()
        self._episode_gpu: tuple[int | None, float] = (None, 0.0)
        self._sequence = 0
        # Events contain only plain values. The P0 owner drains them and alone
        # mutates the orchestrator budget. Never call it from this worker thread.
        self._events: deque[dict[str, Any]] = deque()
        self._cost_by_episode: dict[int, dict[str, float]] = {}
        self._last_cost: tuple[float, str] = (0.25, "request_wall")
        self._event_capacity = 256
        self._pending: _Work | None = None
        self._active: _Work | None = None
        self._result: tuple[_Work, CompileResult] | None = None
        self._closed = False
        self._started = False
        self._counts: Counter[str] = Counter(dict.fromkeys((
            "offered", "accepted", "started", "finished", "schema_valid", "schema_invalid", "errors",
            "cache_misses", "replaced_pending", "superseded_results", "discarded_pending", "stale_results",
            "expired_results", "consumed", "lock_contention", "gpu_seconds", "latency_ms_total",
            "discarded_policy_v2_results", "unsupported_request_kind", "duplicate_requests",
            "request_identity_backpressure", "result_identity_mismatch", "fatal_contract_errors",
            "program_outputs", "active_result_backpressure", "audit_event_evictions",
        ), 0))
        self._thread = Thread(target=self._run, name="ggc-compiler", daemon=True)
        self._thread.start()
        with self._condition:
            self._condition.wait_for(lambda: self._started)

    @property
    def inflight(self) -> bool:
        epoch, _ = self._epoch
        return any(work is not None and work.epoch == epoch for work in (self._active, self._pending))

    @property
    def gpu_s(self) -> float:
        """Cumulative selected charge, including superseded and invalid output.

        The default retains backend GPU accounting. ``request_wall`` measures
        backend execution plus output validation, excluding queue and P0 work.
        """
        return self._counts["gpu_seconds"]

    def gpu_seconds_for(self, episode_epoch: int) -> float:
        """Charge stale scene work to its episode without charging the next game."""
        episode, seconds = self._episode_gpu
        return seconds if episode == episode_epoch else 0.0

    def estimate_cost(self) -> tuple[float, str]:
        """Last measured request cost; the initial .25 s is an explicit prior."""
        return self._last_cost

    def costs_for(self, episode_epoch: int) -> dict[str, float]:
        return dict(self._cost_by_episode.get(episode_epoch, {}))

    def poll_events(self, *, only_ungranted: bool = False) -> tuple[dict[str, Any], ...]:
        if not self._lock.acquire(blocking=False):
            return ()
        try:
            if only_ungranted:
                events = tuple(event for event in self._events if event.get("grant_id") is None)
                self._events = deque(event for event in self._events if event.get("grant_id") is not None)
            else:
                events = tuple(self._events)
                self._events.clear()
            return events
        finally:
            self._lock.release()

    def _event(self, work: _Work, event: str, **values: Any) -> None:
        if work.grant_id is not None or work.request.consult_effect_audit:
            # Grant events carry budget debt and must never be dropped. Optional
            # ungranted audit rows share this queue but cannot change admission:
            # evict the oldest such row when necessary, exposing the loss count.
            # offer() reserves space for the at most two accepted grant owners.
            if len(self._events) >= self._event_capacity:
                expendable = next((i for i, row in enumerate(self._events)
                                   if row.get("grant_id") is None), None)
                if expendable is not None:
                    del self._events[expendable]
                    self._counts["audit_event_evictions"] += 1
                elif work.grant_id is None:
                    self._counts["audit_event_evictions"] += 1
                    return
            audit = values.pop("audit", None)
            row = {"grant_id": work.grant_id, "request_id": work.request.request_id,
                   "request_kind": work.request.request_kind, "event": event, **values}
            if work.request.consult_effect_audit:
                row["audit"] = {**(audit or {}), "event_mono_s": time.perf_counter(),
                                "worker_offer_mono_s": work.offered_at}
            self._events.append(row)

    def offer(self, request: CompileRequest, *, compile_grant: Any = None) -> bool:
        """Queue a request or overwrite the waiting slot without waiting for the worker."""
        self._counts["offered"] += 1
        if not self._lock.acquire(blocking=False):
            self._counts["lock_contention"] += 1
            return False
        try:
            if sum(event.get("grant_id") is not None for event in self._events) > self._event_capacity - 8:
                self._counts["event_backpressure"] += 1
                return False
            if self._closed or not isinstance(request, CompileRequest):
                return False
            if request.request_kind not in self._allowed_request_kinds:
                self._counts["unsupported_request_kind"] += 1
                return False
            stamp = request.stamp
            if not isinstance(stamp, FrameStamp) or any(type(n) is not int or n < 0 for n in _stamp_key(stamp)):
                return False
            if compile_grant is not None:
                if (self._active is not None or self._pending is not None
                        or not compile_grant.stamp.same_generation(stamp)
                        or not compile_grant.stamp.frame <= stamp.frame <= compile_grant.expires_at_frame):
                    self._counts["refresh_rejected"] += 1
                    return False
            epoch, barrier = self._epoch
            if barrier is not None and (not barrier.same_generation(stamp) or stamp.frame < barrier.frame):
                return False
            # Recovery mode gives an accepted request one opportunity to be used.
            # A newer observation is not a cancellation of work already paid for.
            # Actual epoch changes and source TTL still invalidate it normally.
            if self._preserve_active and (
                self._active is not None and self._active.epoch == epoch
                or self._result is not None and self._result[0].epoch == epoch
            ):
                self._counts["active_result_backpressure"] += 1
                return False
            last_offer = self._last_offer
            if last_offer is not None and last_offer[0] == epoch and _stamp_key(stamp) < _stamp_key(last_offer[1]):
                return False
            same_frame = last_offer is not None and last_offer == (epoch, stamp)
            identity = (request.request_kind, request.request_id)
            if same_frame and identity in self._same_frame_identities:
                self._counts["duplicate_requests"] += 1
                return False
            if same_frame and len(self._same_frame_identities) >= MAX_SAME_FRAME_REQUESTS:
                self._counts["request_identity_backpressure"] += 1
                return False
            if self._pending is not None:
                key = "replaced_pending" if self._pending.epoch == epoch else "discarded_pending"
                self._counts[key] += 1
                self._event(self._pending, "superseded", reason="replaced_before_start")
            if self._result is not None:
                key = "superseded_results" if self._result[0].epoch == epoch else "stale_results"
                self._counts[key] += 1
                self._event(self._result[0], "superseded" if self._result[0].epoch == epoch else "expired",
                            reason="replaced_completed_result")
                if self._result[1].output_schema == POLICY_SCHEMA_VERSION:
                    self._counts["discarded_policy_v2_results"] += 1
                self._result = None
            self._sequence += 1
            self._pending = _Work(request, epoch, self._sequence, time.perf_counter(),
                                  getattr(compile_grant, "grant_id", None))
            self._event(self._pending, "accepted")
            if not same_frame:
                self._same_frame_identities.clear()
            self._same_frame_identities.add(identity)
            self._last_offer = (epoch, stamp)
            if self._episode_gpu[0] != stamp.episode_epoch:
                self._episode_gpu = (stamp.episode_epoch, 0.0)
            self._counts["accepted"] += 1
            self._condition.notify()
            return True
        finally:
            self._lock.release()

    def invalidate_epoch(self, stamp: FrameStamp | None = None) -> None:
        """Make queued, running and completed work from the prior epoch unusable immediately."""
        self._epoch = (self._epoch[0] + 1, stamp)

    def reset_for_new_game(self) -> None:
        self.invalidate_epoch()
        if isinstance(self._backend, SubprocessVLMCompilerBackend):
            self._backend.reset_for_new_game(self._epoch[0])

    def poll(self, stamp: FrameStamp) -> VerifiedPlan | None:
        result = self.poll_result(stamp)
        return result.plan if result is not None else None

    def poll_result(
        self, stamp: FrameStamp, *, expected_request_id: str | None = None,
        expected_request_kind: str | None = None,
    ) -> CompileResult | None:
        """Consume a matching completion once, including expired-plan telemetry.

        Optional identity filters leave a different consumer's result untouched.
        The stamp still determines generation and TTL validity; an ID match does
        not make an old result fresh.
        """
        if not self._lock.acquire(blocking=False):
            self._counts["lock_contention"] += 1
            return None
        try:
            if self._result is None:
                return None
            work, result = self._result
            if ((expected_request_id is not None and result.request_id != expected_request_id)
                    or (expected_request_kind is not None and result.request_kind != expected_request_kind)):
                self._counts["result_identity_mismatch"] += 1
                return None
            self._result = None
            if (
                work.epoch != self._epoch[0] or not stamp.same_generation(result.stamp)
                or stamp.frame < result.stamp.frame
            ):
                self._counts["stale_results"] += 1
                self._event(work, "expired", reason="stale_at_consumption")
                return replace(result, plan=None, compiled_policy=None, status="stale")
            if result.expires_at_frame is not None and stamp.frame >= result.expires_at_frame:
                self._counts["expired_results"] += 1
                self._event(work, "expired", reason="ttl_expired_at_consumption")
                return replace(result, plan=None, compiled_policy=None, status="expired")
            if result.plan is not None or result.compiled_policy is not None:
                self._counts["consumed"] += 1
                self._event(work, "consumed")
            return result
        finally:
            self._lock.release()

    def stats(self) -> dict[str, Any]:
        counts = self._counts.copy()
        replay_stats = self._backend.stats() if isinstance(self._backend, ReplayCompilerBackend) else {}
        subprocess_stats = self._backend.stats() if isinstance(self._backend, SubprocessVLMCompilerBackend) else {}
        return {
            **counts,
            **replay_stats,
            **subprocess_stats,
            "requested": counts["offered"],
            "validated": counts["schema_valid"],
            "rejected": counts["schema_invalid"] + counts["errors"] + counts["cache_misses"],
            "expired": counts["expired_results"],
            "gpu_s": counts["gpu_seconds"],
            "inflight": self.inflight,
            "closed": self._closed,
            "queued_compile_events": len(self._events),
            "cost_by_episode": {str(k): v.copy() for k, v in self._cost_by_episode.copy().items()},
            "estimated_next_cost_s": self._last_cost[0],
            "estimated_cost_kind": self._last_cost[1],
            "accounting_mode": self._accounting_mode,
            "preserve_active": self._preserve_active,
            "allowed_request_kinds": sorted(self._allowed_request_kinds),
        }

    def drain(self, timeout: float | None = None) -> bool:
        """Wait outside P0 for running and queued work to finish."""
        with self._condition:
            return self._condition.wait_for(lambda: self._pending is None and self._active is None, timeout)

    def close(self, timeout: float | None = None) -> bool:
        """Stop accepting offers and discard queued work. An active backend may finish."""
        with self._condition:
            self._closed = True
            if self._pending is not None:
                self._counts["discarded_pending"] += 1
                self._event(self._pending, "cancelled", reason="closed_before_start")
                self._pending = None
            if self._result is not None:
                self._event(self._result[0], "cancelled", reason="closed_completed_result")
            self._result = None
            self._condition.notify_all()
        if isinstance(self._backend, SubprocessVLMCompilerBackend):
            self._backend.close()
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _run(self) -> None:
        with self._condition:
            self._started = True
            self._condition.notify_all()
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                work = self._pending
                assert work is not None
                if work.epoch != self._epoch[0]:
                    self._pending = None
                    self._counts["discarded_pending"] += 1
                    self._event(work, "cancelled", reason="epoch_changed_before_start")
                    self._condition.notify_all()
                    continue
                self._active = work
                self._pending = None
                self._counts["started"] += 1
                self._event(work, "started")
            result = self._compile(work)
            with self._condition:
                self._counts["finished"] += 1
                # A later valid completion or scene transition must not hide a
                # served-model/experiment-contract fault. This lifetime counter
                # survives result replacement and is charged exactly once here.
                if result.error_code is not None:
                    self._counts["fatal_contract_errors"] += 1
                details = result.telemetry or {}
                self._counts["program_outputs"] += int(details.get("program_output") is True)
                kind = details.get("cost_kind", "request_wall")
                cost = float(details.get("charged_inference_s", result.latency_ms / 1000))
                self._last_cost = (cost, kind)
                episode_cost = self._cost_by_episode.setdefault(work.request.stamp.episode_epoch, {})
                episode_cost[kind] = episode_cost.get(kind, 0.0) + cost
                # 32 competition games plus a bounded audit margin. Active work
                # is charged to its source episode even when the next one began.
                for old in sorted(self._cost_by_episode)[:-64]:
                    del self._cost_by_episode[old]
                terminal = "completed" if result.status == "ready" else (
                    "timed_out" if "timeout" in str(result.error).lower() or "timed out" in str(result.error).lower()
                    else "failed")
                if self._closed:
                    terminal = "cancelled"
                elif work.epoch != self._epoch[0]:
                    terminal = "expired"
                elif work.sequence != self._sequence:
                    terminal = "superseded"
                self._event(work, terminal, charged_inference_s=cost, measurement_kind=kind, reason=result.error,
                            audit={"lifecycle": details.get("lifecycle", {})})
                self._counts["gpu_seconds"] += result.gpu_s
                episode, seconds = self._episode_gpu
                if work.request.stamp.episode_epoch == episode:
                    self._episode_gpu = (episode, seconds + result.gpu_s)
                self._counts["latency_ms_total"] += result.latency_ms
                count_key = {
                    "ready": "schema_valid", "invalid": "schema_invalid", "error": "errors", "cache_miss": "cache_misses",
                }[result.status]
                self._counts[count_key] += 1
                if result.error in {"visual_token_cap_exceeded", "visual_token_count_unavailable"}:
                    self._counts[result.error] += 1
                if work.epoch != self._epoch[0] or self._closed:
                    self._counts["stale_results"] += 1
                    if result.output_schema == POLICY_SCHEMA_VERSION:
                        self._counts["discarded_policy_v2_results"] += 1
                elif work.sequence != self._sequence:
                    self._counts["superseded_results"] += 1
                    if result.output_schema == POLICY_SCHEMA_VERSION:
                        self._counts["discarded_policy_v2_results"] += 1
                else:
                    self._result = (work, result)
                self._active = None
                self._condition.notify_all()

    def _compile(self, work: _Work) -> CompileResult:
        request = work.request
        started_at = time.perf_counter()
        output = BackendOutput("")
        plan = None
        compiled_policy = None
        output_schema = SCHEMA_VERSION
        expires = None
        error = None
        error_code = None
        status = "ready"
        validation_started = None
        backend_return_at = None
        try:
            if request.schema_version != SCHEMA_VERSION:
                raise DSLValidationError(f"Unexpected request schema {request.schema_version!r}")
            if isinstance(self._backend, SubprocessVLMCompilerBackend):
                candidate = self._backend.compile(request, generation=work.epoch)
            else:
                candidate = self._backend.compile(request)
            backend_return_at = time.perf_counter()
            if isinstance(candidate, str):
                candidate = BackendOutput(candidate)
            if (
                not isinstance(candidate, BackendOutput) or type(candidate.gpu_seconds) not in (float, int)
                or candidate.gpu_seconds < 0 or not math.isfinite(candidate.gpu_seconds)
            ):
                raise TypeError("Compiler backend returned invalid output or GPU accounting")
            output = candidate
            if output.telemetry is not None:
                validation_started = time.perf_counter()
            if not isinstance(output.raw, str):
                raise DSLValidationError("Compiler output must be a JSON string")
            raw = reject_thinking_prefix(output.raw)
            if _declares_policy(raw):
                output_schema = POLICY_SCHEMA_VERSION
                compiled_policy = _validate_compiled_policy(
                    raw, request.stamp, request.targets, program_enabled=request.program_enabled,
                )
                expires = compiled_policy.expires_at_frame
            else:
                targets = _current_target_expiries(request)
                try:
                    plan = parse_validate(raw, request.allowed_skills, issued_stamp=request.stamp, allowed_targets=targets)
                except DSLValidationError:
                    repaired = deterministic_repair(raw) if output.allow_repair else raw
                    if repaired == raw:
                        raise
                    plan = parse_validate(repaired, request.allowed_skills, issued_stamp=request.stamp, allowed_targets=targets)
                expires = min(
                    [plan.expires_at_frame]
                    + [
                        targets[step.target_handle] + 1
                        for option in (plan.primary, *plan.fallbacks) for step in option.steps
                        if step.target_handle is not None
                    ]
                )
        except DSLValidationError as exc:
            status, error = "invalid", str(exc)[:240]
        except _ReplayMiss:
            status, error = "cache_miss", "No recorded response for request identity"
        except _VisualTokenBudgetError as exc:
            status, error = "error", exc.reason
            output = BackendOutput(
                "", input_tokens=exc.stats.input_tokens, visual_tokens=exc.stats.visual_tokens,
                crop_sizes=exc.stats.crop_sizes, visual_resolution_retried=exc.stats.retried,
            )
        except Exception as exc:
            status, error = "error", f"{type(exc).__name__}: {exc}"[:240]
            code = getattr(exc, "error_code", None)
            if type(code) is str and code.strip():
                error_code = code.strip()[:64]
        if status != "ready":
            plan, compiled_policy, expires = None, None, None
        finished_at = time.perf_counter()
        queue_ms = (started_at - work.offered_at) * 1000
        telemetry = dict(output.telemetry or {})
        request_wall = finished_at - started_at
        # A failed backend can lose its CUDA/server measurement. Its measured
        # request wall is still a real liability, not a zero or a guessed prior.
        kind = telemetry.get("gpu_time_source")
        if kind not in {"cuda_event_span", "server_inference_wall", "request_wall"}:
            kind = "request_wall"
        cost = output.gpu_seconds if kind != "request_wall" else request_wall
        charged_seconds = output.gpu_seconds
        if self._accounting_mode == "request_wall":
            # Includes validation but not time in the latest-request slot. Both
            # backends use this same measurement for C0; raw measurements remain
            # available separately in gpu_seconds and gpu_time_source.
            kind, cost = "request_wall", request_wall
            charged_seconds = request_wall
        telemetry.update(queue_ms=queue_ms, cost_kind=kind, charged_inference_s=cost,
                         request_wall_s=request_wall, accounting_mode=self._accounting_mode,
                         backend_reported_gpu_seconds=output.gpu_seconds,
                         budget_charge_s=charged_seconds, request_id=request.request_id,
                         request_kind=request.request_kind)
        telemetry.update(
            request_features={"control_recovery": self._preserve_active,
                              "temporal_evidence": request.temporal_evidence_enabled,
                              "episode_memory": request.memory_enabled,
                              "program_runtime": request.program_enabled},
            event_image_count=len(request.event_frames),
            event_frame_roles=[frame["role"] for frame in request.event_frames],
            document_epoch=request.document_epoch,
            coach_context_bytes=len(compact_json_dumps(
                _to_wire(request.coach_context), ensure_ascii=False, separators=(",", ":"),
            ).encode("utf-8")),
            program_output=bool(compiled_policy is not None and "program_v1" in compiled_policy.spec.params),
        )
        r19_features = {
            "consult_effect_audit": request.consult_effect_audit,
            "queue_context": request.queue_context_enabled,
            "temporal_motion": request.temporal_motion_enabled,
            "typed_fact_memory": request.typed_fact_memory_enabled,
            "causal_tracking": request.causal_tracking_enabled,
        }
        if any(r19_features.values()):
            telemetry["r19_features"] = r19_features
        if request.queue_context_enabled:
            telemetry["queue_context"] = _to_wire(request.queue_context)
        if request.consult_effect_audit:
            telemetry["lifecycle"] = {
                **telemetry.get("lifecycle", {}),
                "worker_offer_mono_s": work.offered_at, "backend_start_mono_s": started_at,
                "reply_complete_mono_s": backend_return_at, "validation_end_mono_s": finished_at,
                "clock": "client_monotonic_seconds", "server_admit_mono_s": None,
            }
        telemetry.pop("fatal_contract_error", None)
        if error_code is not None:
            telemetry["fatal_contract_error"] = error_code
        if validation_started is not None:
            telemetry["validate_ms"] = (finished_at - validation_started) * 1000
        return CompileResult(
            request.request_id, request.stamp, status, plan,
            latency_ms=(finished_at - started_at) * 1000,
            queue_ms=queue_ms,
            schema_valid=status == "ready", error=error, gpu_seconds=output.gpu_seconds,
            ttft_ms=output.ttft_ms, tokens_per_second=output.tokens_per_second,
            output_tokens=output.output_tokens, fallback_crops=output.fallback_crops,
            expires_at_frame=expires,
            input_tokens=output.input_tokens, visual_tokens=output.visual_tokens,
            crop_sizes=output.crop_sizes, visual_resolution_retried=output.visual_resolution_retried,
            compiled_policy=compiled_policy, output_schema=output_schema, telemetry=telemetry,
            request_kind=request.request_kind, charged_seconds=charged_seconds, error_code=error_code,
        )


def _predicate(fact: str, expected: bool = True) -> dict[str, str]:
    return {"fact": fact, "expected": "TRUE" if expected else "FALSE"}


def _observation() -> dict[str, Any]:
    return {
        "option_id": "observe_scene", "goal": "Observe until gameplay is confirmed",
        "steps": [{"op": "observe_until", "args": {"wait_fact": "gameplay_confirmed"}, "max_frames": 8}],
        "postconditions": [_predicate("gameplay_confirmed")],
    }


class HeuristicCompilerBackend:
    """Compile short options from current proof and scene-local strategy credit."""

    def __init__(self, *, grid_direction: str | None = None) -> None:
        if grid_direction is not None and grid_direction not in {"up", "down", "left", "right"}:
            raise ValueError(f"Unknown deterministic grid direction: {grid_direction!r}")
        self._grid_direction = grid_direction

    @property
    def fixed_grid_direction(self) -> bool:
        return self._grid_direction is not None

    def compile(self, request: CompileRequest) -> str:
        return self._serialize(self._choose(request))

    def compile_action(self, request: CompileRequest) -> VerifiedPlan | None:
        """Select and validate the bounded local templates while their evidence is fresh."""
        primary = self._choose(request)
        if primary["option_id"] == "observe_scene":
            return None
        return parse_validate(self._serialize(primary), request.allowed_skills, issued_stamp=request.stamp,
                              allowed_targets=_current_target_expiries(request))

    @staticmethod
    def _serialize(primary: dict[str, Any]) -> str:
        doc = {"schema_version": SCHEMA_VERSION, "ttl_frames": 40, "primary": primary}
        if primary["option_id"] != "observe_scene":
            doc["fallbacks"] = [_observation()]
        return json.dumps(doc, separators=(",", ":"))

    def _choose(self, request: CompileRequest) -> dict[str, Any]:
        skills = request.allowed_skills
        facts = request.facts
        primary = _observation()
        evidence = getattr(request, "evidence", {})
        preferences = getattr(request, "option_preferences", {})
        visible = _current_target_expiries(request)
        candidates: list[tuple[float, dict[str, Any]]] = []
        gameplay = facts.get("gameplay_confirmed") == TriState.TRUE
        keyboard, mouse = ("keyboard" in request.capabilities, "mouse" in request.capabilities)
        safe = facts.get("hazard_imminent") == TriState.FALSE
        cadence = evidence.get("grid_frames", 4)
        effect_frame = (request.stamp.frame // cadence + 1) * cadence

        def proof(field):
            return current_record(evidence.get(field), field, request.stamp)

        def offer(skill, option_id, goal, priority, *, args=None, target=None, lease=2, pre=(),
                  post="input_effect_seen", guarded=True):
            if skill not in skills or (target is not None and visible.get(target, -1) < effect_frame):
                return
            step = {"op": "call_skill", "skill_id": skill, "max_frames": lease}
            if args:
                step["args"] = args
            if target is not None:
                step["target_handle"] = target
            preconditions = [_predicate("gameplay_confirmed"), _predicate("hazard_imminent", False), *pre]
            options = {
                "option_id": option_id, "goal": goal, "max_calls": 1,
                "preconditions": preconditions,
                "invariants": [_predicate("gameplay_confirmed"), _predicate("hazard_imminent", False)] if guarded else [],
                "steps": [step], "postconditions": [_predicate(post)],
                "abort_conditions": [_predicate("hazard_imminent"), _predicate("scene_changed")],
            }
            # Several observation grids may elapse while a stamped OCR gain is confirmed.
            # Hold inputs released while waiting for that same action's independent evidence.
            if post == "input_effect_seen":
                options["steps"].append({
                    "op": "observe_until", "args": {"wait_fact": post}, "max_frames": 8,
                })
            score = priority + .35 * preferences.get(skill, 0.) + .65 * preferences.get(option_id, 0.)
            candidates.append((score, options))

        if (
            request.category == "menu_ambiguity" and "activate_target" in skills
            and mouse and facts.get("hazard_imminent") != TriState.TRUE
        ):
            buttons = [
                target for target in request.targets
                if target.get("kind") == "ocr_button" and target.get("handle_id") in visible
                and type(target.get("conf")) in (int, float) and 0.80 <= target["conf"] <= 1
            ]
            if len(buttons) == 1:
                primary = {
                    "option_id": "activate_visible_button", "goal": "Activate the sole confirmed menu control",
                    "steps": [{"op": "call_skill", "skill_id": "activate_target", "target_handle": buttons[0]["handle_id"], "max_frames": 2}],
                    "postconditions": [_predicate("gameplay_confirmed")],
                    "abort_conditions": [_predicate("hazard_imminent")],
                }
        elif gameplay and safe:
            if keyboard and facts.get("animation_active") == TriState.FALSE:
                directions = proof("grid_evidence").get("directions", ())
                for rank, direction in enumerate(directions):
                    if verified_control(evidence, request.stamp, f"move_{direction}"):
                        offer("grid_step", f"grid_{direction}", "Explore a reachable neighboring board cell",
                              .90 - rank * .05, args={"direction": direction, "lockout_safe": True},
                              lease=1, pre=(_predicate("animation_active", False),))
                if not directions and self._grid_direction is not None and request.category == "static_board":
                    offer("grid_step", "grid_step", "Take a single step when the board is ready", .70,
                          args={"direction": self._grid_direction, "lockout_safe": True}, lease=1,
                          pre=(_predicate("animation_active", False),), post="animation_active", guarded=False)
            if mouse:
                by_handle = {target["handle_id"]: target for target in request.targets if "handle_id" in target}
                for handle in proof("aim_evidence").get("handles", ())[:4]:
                    target = by_handle.get(handle, {})
                    predictive = all(type(target.get(axis)) in (int, float) for axis in ("vx", "vy"))
                    offer("aim_and_fire", "aim_visible_threat", "Fire a short pulse at a tracked threat", .95,
                          args={"fire_frames": 1, "prediction_s": (effect_frame - request.stamp.frame) / 20
                                if predictive else 0.}, target=handle)
                hover = proof("hover_evidence")
                if hover.get("hover_safe") and hover.get("can_scroll_down"):
                    offer("hover_and_scroll", "scroll_visible_panel", "Reveal verified content below the current panel",
                          .54, target=hover.get("target_handle"), lease=1, args={"operation": "scroll_down"})
                elif hover.get("hover_safe") and not hover.get("pointer_at_target"):
                    offer("hover_and_scroll", "hover_inspect", "Reveal an interior control without clicking", .42,
                          target=hover.get("target_handle"), args={"operation": "hover", "hover_observe_frames": 1})
            if keyboard:
                phase = proof("phase_evidence")
                if phase.get("target_phase") and facts.get("phase_window_ready") == TriState.TRUE:
                    offer("phase_timing", "timed_action", "Tap in the measured periodic window", 1.05,
                          target=phase.get("phase_source"), lease=1, pre=(_predicate("phase_window_ready"),),
                          args={"action_control_id": phase["action_control_id"], "action_kind": "tap",
                                "target_phase": phase["target_phase"], "tolerance_frames": 2})
                jump = proof("jump_evidence")
                if jump.get("landing_safe") and facts.get("on_ground") == TriState.TRUE:
                    offer("platform_jump", "proven_jump", "Jump within the measured landing envelope", .55,
                          target=jump.get("platform_handle"), lease=1, pre=(_predicate("on_ground"),),
                          args={"jump_control_id": jump["jump_control_id"], "jump_style": "tap",
                                "max_air_frames": jump["air_frames"]})
                drive = proof("drive_evidence")
                if drive.get("steering_confirmed"):
                    error = .7 * drive["lane_error"] + .3 * drive["heading_error"]
                    if abs(error) >= .05:
                        steer = "left" if error < 0 else "right"
                        offer("steer_drive", f"drive_{steer}", "Correct toward the observed lane center", .79,
                              target=drive.get("lane_handle"), lease=1,
                              args={"steering": steer, "horizon_frames": 1})
                move = evidence.get("observed_move_key")
                direction = evidence.get("move_direction")
                if move and direction and move == verified_control(evidence, request.stamp, f"move_{direction}"):
                    offer("reactive_move", f"seek_{direction}", "Move toward a visible objective or a less visited area",
                          .74, args={"key_hint": move})
            best_score, best = max(candidates, key=lambda candidate: candidate[0], default=(0., primary))
            if best_score > 0:
                primary = best
            elif not self.fixed_grid_direction:
                primary = {**primary, "steps": [{"op": "call_skill", "skill_id": "observe", "max_frames": 1}]}
        return primary


ReplayKey = tuple[int, str, str]
REPLAY_IDENTITY_VERSION = "ggc_replay_v2"


class ReplayCompilerBackend:
    """Play back a raw candidate only against its recorded compiler request."""

    def __init__(self, cache: Mapping[ReplayKey, str] | str | Path, *, exact: bool = False) -> None:
        self._exact_cache: dict[str, str] = {}
        candidates: dict[ReplayKey, str] = {}
        if isinstance(cache, (Path, str)):
            text = Path(cache).read_text(encoding="utf-8")
            if text.lstrip().startswith("["):
                rows = json.loads(text)
            else:
                rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("Invalid compile replay row")
                if "identity" in row:
                    key = self._identity_key(row["identity"])
                    if key in self._exact_cache:
                        raise ValueError("Duplicate compile replay identity")
                    if not isinstance(row.get("raw"), str):
                        raise ValueError("Compile replay candidate must be a string")
                    self._exact_cache[key] = row["raw"]
                    continue
                if exact:
                    raise ValueError("Forge Replay requires exact ggc_replay_v2 identities")
                key = (row["episode_epoch"], row["scene_hash"], row["category"])
                if key in candidates:
                    raise ValueError(f"Duplicate compile replay identity: {key!r}")
                candidates[key] = row["raw"]
        else:
            candidates = dict(cache)
        if exact and not self._exact_cache:
            raise ValueError("Forge Replay requires a nonempty exact replay cache")
        if self._exact_cache and candidates:
            raise ValueError("Do not mix legacy and exact compile replay entries")
        for key, raw in candidates.items():
            if (
                not isinstance(key, tuple) or len(key) != 3 or type(key[0]) is not int or key[0] < 0
                or not all(isinstance(value, str) and value for value in key[1:])
                or not isinstance(raw, str)
            ):
                raise ValueError(f"Invalid compile replay entry for identity {key!r}")
        self._cache = MappingProxyType(candidates)
        # Bind legacy API fixtures once. Forge rejects these incomplete keys.
        self._legacy_bindings: dict[ReplayKey, str] = {}
        self._lock = Lock()
        self._cache_hits = self._cache_misses = 0

    @classmethod
    def from_file(cls, path: str | Path, *, exact: bool = False) -> ReplayCompilerBackend:
        return cls(path, exact=exact)

    @staticmethod
    def _identity_key(identity: Mapping[str, Any]) -> str:
        try:
            if (
                set(identity) != {"version", "stamp", "scene_hash", "view_sha256", "schema_version",
                                  "allowed_skills", "targets"}
                or identity["version"] != REPLAY_IDENTITY_VERSION
                or set(identity["stamp"]) != {"episode_epoch", "scene_epoch", "frame"}
                or any(type(n) is not int or n < 0 for n in identity["stamp"].values())
                or re.fullmatch(r"[0-9a-f]{64}", identity["view_sha256"]) is None
                or not isinstance(identity["scene_hash"], str) or not identity["scene_hash"]
                or not isinstance(identity["schema_version"], str)
                or not isinstance(identity["allowed_skills"], (list, tuple))
                or not all(isinstance(skill, str) for skill in identity["allowed_skills"])
                or not isinstance(identity["targets"], (list, tuple))
                or any(not isinstance(target, (list, tuple)) or len(target) != 2
                       or not isinstance(target[0], str) or type(target[1]) is not int or target[1] < 0
                       for target in identity["targets"])
            ):
                raise ValueError("Invalid exact compile replay identity")
            return compact_json_dumps(identity, sort_keys=True, separators=(",", ":"))
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError("Invalid exact compile replay identity") from exc

    @staticmethod
    def record(request: CompileRequest, raw: str) -> dict[str, Any]:
        """Record a candidate with only the identity of its currently visible inputs."""
        if not isinstance(raw, str):
            raise ValueError("Compile replay candidate must be a string")
        stamp = request.stamp
        view = {
            "categories": request.category, "viewport": request.viewport, "facts": request.facts,
            "targets": request.targets, "progress": request.recent_progress, "ledger": request.ledger,
            "evidence": request.evidence, "preferences": request.option_preferences,
            "capabilities": sorted(request.capabilities), "crops": request.crop_boxes,
            "brief_description": request.brief_description, "brief_controls": request.brief_controls,
            "image_sha256": hashlib.sha256(request.image_jpeg).hexdigest() if request.image_jpeg is not None else None,
        }
        if (request.queue_context_enabled or request.temporal_motion_enabled
                or request.typed_fact_memory_enabled or request.causal_tracking_enabled):
            view["bounded_context"] = {
                "event_frames": [{**{key: _to_wire(value) for key, value in frame.items() if key != "image_jpeg"},
                                  "image_sha256": hashlib.sha256(frame["image_jpeg"]).hexdigest()}
                                 for frame in request.event_frames],
                "event_evidence": request.event_evidence, "coach_context": request.coach_context,
                "queue_context": request.queue_context, "motion_context": request.motion_context,
                "program_enabled": request.program_enabled,
            }
        return {
            "identity": {
                "version": REPLAY_IDENTITY_VERSION,
                "stamp": {"episode_epoch": stamp.episode_epoch, "scene_epoch": stamp.scene_epoch,
                          "frame": stamp.frame},
                "scene_hash": request.scene_hash,
                "schema_version": request.schema_version,
                "view_sha256": hashlib.sha256(compact_json_dumps(
                    view, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                "allowed_skills": request.allowed_skills,
                "targets": sorted(_current_target_expiries(request).items()),
            },
            "raw": raw,
        }

    def compile(self, request: CompileRequest) -> str:
        identity = self.record(request, "")["identity"]
        key = self._identity_key(identity)
        with self._lock:
            if key in self._exact_cache:
                self._cache_hits += 1
                return self._exact_cache[key]
            legacy = (request.stamp.episode_epoch, request.scene_hash, request.category)
            if legacy in self._cache and key == self._legacy_bindings.setdefault(legacy, key):
                self._cache_hits += 1
                return self._cache[legacy]
            self._cache_misses += 1
        raise _ReplayMiss(key)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"cache_hits": self._cache_hits, "cache_misses": self._cache_misses}


def _area_of_overlap(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)


def _visual_inputs(request: CompileRequest) -> tuple[list[Any], int]:
    from PIL import Image

    if request.temporal_evidence_enabled:
        frames = request.event_frames
        if not frames:
            raise ValueError("Temporal request lacks fresh, source-stamped evidence frames")
        images, seen, roles, timeline = [], set(), set(), []
        allowed_roles = {"current", "before_action", "after_action"}
        if request.temporal_motion_enabled:
            allowed_roles.add("during_action")
        for index, frame in enumerate(frames):
            stamp = frame.get("stamp", {})
            source = stamp.get("frame")
            role = frame.get("role")
            if (stamp.get("episode_epoch") != request.stamp.episode_epoch
                    or stamp.get("scene_epoch") != request.stamp.scene_epoch
                    or frame.get("document_epoch") != request.document_epoch
                    or type(source) is not int or not 0 <= source <= request.stamp.frame
                    or source in seen
                    or type(frame.get("source_frame")) is not int or frame.get("source_frame") != source
                    or type(frame.get("observed_frame")) is not int or frame.get("observed_frame") != source
                    or role not in allowed_roles or role in roles
                    or (role == "current") != (index == 0)
                    or index == 0 and source != request.stamp.frame
                    or tuple(frame.get("viewport", ())) != request.viewport):
                raise ValueError("Temporal evidence source/generation/order mismatch")
            timestamp = frame.get("source_timestamp_s")
            if (type(timestamp) not in (float, int) or not math.isfinite(timestamp) or timestamp < 0
                    or type(request.source_timestamp_s) not in (float, int)
                    or not math.isfinite(request.source_timestamp_s)
                    or timestamp > request.source_timestamp_s + 1e-6
                    or index == 0 and abs(timestamp - request.source_timestamp_s) > 1e-6):
                raise ValueError("Temporal evidence time is invalid or from the future")
            timeline.append((source, timestamp, role))
            with Image.open(io.BytesIO(frame["image_jpeg"])) as decoded:
                if (decoded.format != "JPEG" or decoded.size != request.viewport
                        or decoded.width * decoded.height > 16_000_000):
                    raise ValueError("Temporal JPEG format or viewport mismatch")
                picture = decoded.convert("RGB")
            picture.thumbnail((640, 640), Image.Resampling.LANCZOS)
            images.append(picture)
            seen.add(source)
            roles.add(role)
        timeline.sort()
        if any(later[1] <= earlier[1] for earlier, later in zip(timeline, timeline[1:])):
            raise ValueError("Temporal source time must advance with source frame")
        by_role = {role: source for source, _, role in timeline}
        if ("before_action" in by_role and any(by_role["before_action"] >= by_role[role]
                for role in ("after_action", "during_action") if role in by_role)):
            raise ValueError("Temporal before/after roles disagree with source order")
        return images, 0

    if request.image_jpeg is not None:
        source = io.BytesIO(request.image_jpeg)
    elif request.image_path:
        source = request.image_path
    else:
        raise ValueError("VLM request lacks a screenshot")
    with Image.open(source) as decoded:
        if request.image_jpeg is not None and (decoded.format != "JPEG" or decoded.size != request.viewport):
            raise ValueError("Live JPEG format or viewport does not match the request")
        image = decoded.convert("RGB")
    boxes = list(request.crop_boxes)
    if len(boxes) > 2 or len(set(boxes)) != len(boxes) or any(
        len(box) != 4 or any(type(v) not in (int, float) for v in box)
        or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)
        for box in boxes
    ):
        raise ValueError("VLM crop boxes must be distinct normalized xyxy regions")
    fallback_count = 2 - len(boxes)
    for _ in range(fallback_count):
        boxes.append(min(
            (box for box in _FALLBACK_CROPS if box not in boxes),
            key=lambda candidate: sum(_area_of_overlap(candidate, used) for used in boxes),
        ))
    full = image.copy()
    full.thumbnail((640, 640), Image.Resampling.LANCZOS)
    images = [full]
    for x0, y0, x1, y1 in boxes:
        crop = image.crop((
            math.floor(x0 * image.width), math.floor(y0 * image.height),
            math.ceil(x1 * image.width), math.ceil(y1 * image.height),
        ))
        crop.thumbnail((448, 448), Image.Resampling.LANCZOS)
        images.append(crop)
    return images, fallback_count


class _TokenClock:
    def __init__(self) -> None:
        self._seen_prompt = False
        self.first: float | None = None
        self.last: float | None = None
        self.count = 0

    @staticmethod
    def _chunk_tokens(values: Any) -> int:
        if values is None:
            return 1
        numel = getattr(values, "numel", None)
        if callable(numel):
            return max(0, int(numel()))
        size = getattr(values, "size", None)
        if isinstance(size, int):
            return max(0, size)
        if isinstance(values, (list, tuple)):
            return sum(_TokenClock._chunk_tokens(item) for item in values)
        return 1

    def put(self, values: Any) -> None:
        if not self._seen_prompt:
            self._seen_prompt = True
            return
        n = self._chunk_tokens(values)
        if n <= 0:
            return
        now = time.perf_counter()
        if self.first is None:
            self.first = now
        self.last = now
        self.count += n

    def end(self) -> None:
        pass


def _clean_text(value: Any, max_chars: int = MAX_TEXT_CHARS) -> str:
    text = unicodedata.normalize("NFC", str(value or ""))
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text[:max_chars]


def _target_priority(target: Mapping[str, Any]) -> tuple[int, float]:
    kind = str(target.get("kind") or "")
    rank = {"ocr_button": 0, "hazard": 1, "goal": 2, "player": 3, "actor": 3, "ocr_text": 4, "region": 5}.get(kind, 6)
    conf = target.get("conf")
    score = float(conf) if isinstance(conf, (int, float)) and math.isfinite(conf) else 0.0
    return (rank, -score)


def serialize_compact_state(request: CompileRequest) -> str:
    """Serialize CompileRequest into a compact, pixel-coordinate-free JSON prompt payload."""
    ordered = sorted(request.targets, key=_target_priority)[:MAX_PROMPT_TARGETS]
    compact_targets = []
    for target in ordered:
        item: dict[str, Any] = {
            "handle_id": _clean_text(target.get("handle_id"), 32),
            "kind": _clean_text(target.get("kind"), 24),
        }
        if target.get("label"):
            item["label"] = _clean_text(target.get("label"))
        if isinstance(target.get("conf"), (int, float)) and math.isfinite(target["conf"]):
            item["conf"] = round(float(target["conf"]), 2)
        if type(target.get("expires_at_frame")) is int:
            item["ttl_f"] = max(0, target["expires_at_frame"] - request.stamp.frame)
        compact_targets.append(item)
    facts = {
        k: (v.value if isinstance(v, TriState) else str(v))
        for k, v in request.facts.items()
    }
    data = {
        "v": 1,
        "f": request.stamp.frame,
        "epoch": request.stamp.episode_epoch,
        "description": _clean_text(request.brief_description, 160),
        "controls": _clean_text(request.brief_controls, 160),
        "category": request.category,
        "skills": list(request.allowed_skills),
        "capabilities": sorted(request.capabilities),
        "facts": facts,
        "targets": compact_targets,
        "progress": list(request.recent_progress[-2:]),
    }
    context = request.evidence
    affordances = {}
    controls = current_record(context.get("verified_controls"), "verified_controls", request.stamp).get("controls", {})
    if controls:
        affordances["control_ids"] = sorted(key for key in controls if verified_control(context, request.stamp, key))
    grid = current_record(context.get("grid_evidence"), "grid_evidence", request.stamp)
    if grid:
        affordances["grid_directions"] = grid["directions"]
    for kind in ("aim", "drag"):
        field = f"{kind}_evidence"
        proof = current_record(context.get(field), field, request.stamp)
        if proof.get("handles"):
            affordances[kind] = proof["handles"][:4]
    for kind, keys in (
        ("phase", ("phase_source", "action_control_id", "target_phase", "latency_frames")),
        ("hover", ("target_handle", "scrollable", "can_scroll_up", "can_scroll_down")),
        ("drive", ("lane_handle", "vehicle_handle", "steering_confirmed")),
        ("jump", ("platform_handle", "actor_handle", "jump_control_id", "air_frames")),
    ):
        field = f"{kind}_evidence"
        proof = current_record(context.get(field), field, request.stamp)
        if proof:
            affordances[kind] = {key: proof[key] for key in keys if key in proof}
    if affordances:
        data["affordances"] = affordances
    if request.temporal_evidence_enabled:
        data["source_time_s"] = request.source_timestamp_s
        data["scene_epoch"] = request.stamp.scene_epoch
        data["document_epoch"] = request.document_epoch
        data["actual_input_ledger"] = _to_wire(request.ledger)
        data["event_evidence"] = _to_wire(request.event_evidence)
    if request.program_enabled:
        data["program_extension"] = "params.program_v1:ggc_program_v1"
    if request.queue_context_enabled:
        data["committed_queue"] = _to_wire(request.queue_context)
    if request.temporal_motion_enabled or request.causal_tracking_enabled:
        data["advisory_motion"] = _to_wire(request.motion_context)
    return compact_json_dumps(data, ensure_ascii=False, separators=(",", ":"))


def _prompt(request: CompileRequest) -> str:
    return serialize_compact_state(request)


def resolve_model_family(model: Any, requested: str = "auto") -> str:
    supported = ("qwen3_5", "qwen3_vl", "gemma4")
    if requested not in ("auto", *supported):
        raise ValueError(f"Unsupported VLM model family: {requested!r}")
    model_type = str(getattr(getattr(model, "config", None), "model_type", "")).lower()
    model_type = model_type.replace("-", "_").replace(".", "_")
    detected = next(
        (family for family in supported if model_type == family or model_type.startswith(family + "_")), "auto",
    )
    if requested != "auto" and detected not in (requested, "auto"):
        raise ValueError(f"Mounted model family {detected!r} does not match requested {requested!r}")
    return detected if requested == "auto" else requested


def compiler_messages(
    request: CompileRequest, image_count: int, *, three_shot: bool, policy_v2: bool = False,
) -> list[dict[str, Any]]:
    system_prompt = SYSTEM_PROMPT_POLICY_V2 if policy_v2 else SYSTEM_PROMPT_V1
    if request.temporal_evidence_enabled:
        system_prompt += (
            "\nImages are labeled real source frames: current, before, after when available. "
            "Use event_evidence times and actual input segments, never equate a planned action "
            "or an accepted receipt with a verified outcome. Missing history remains unknown."
        )
    if request.temporal_motion_enabled:
        system_prompt += (
            "\nDuring-action frames are not after completion. Only timing_verified proves sampled boundary "
            "ordering; actuator wall timestamps may be unknown. Motion samples cover only their labeled pairs."
        )
    if request.coach_context:
        system_prompt += (
            "\nEpisode memory is host evidence, with inactive rules and model hypotheses explicitly labeled. "
            "A historical rule requires current control witnesses; counterexamples do not prove a cause."
        )
    if request.queue_context_enabled:
        system_prompt += (
            "\ncommitted_queue is the host's remaining schedule, clipped to the current frame. "
            "Plan a successor after its active tail. Never copy/replay consumed or committed steps. "
            "The host waits for that tail, rechecks scene, owner and TTL, and rejects changed queues. "
            "Unknown queue or tracking evidence grants no action permission."
        )
    if request.temporal_motion_enabled or request.causal_tracking_enabled:
        system_prompt += (
            "\nMotion and tracks are advisory measurements with exact frame/time pairs. "
            "Compensation is unavailable when background consensus fails; predictions are not verified controls."
        )
    if policy_v2 and request.program_enabled:
        from .program_ir import PROGRAM_PROMPT

        system_prompt += "\n" + PROGRAM_PROMPT
    examples = POLICY_V2_THREE_SHOT_EXAMPLES if policy_v2 else THREE_SHOT_EXAMPLES
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    if three_shot:
        for example_input, example_output in examples:
            messages.append({"role": "user", "content": [{"type": "text", "text": example_input}]})
            messages.append({"role": "assistant", "content": example_output})
    if request.coach_context:
        messages.append({"role": "user", "content": [{"type": "text", "text":
            "Bounded episode memory: " + compact_json_dumps(
                _to_wire(request.coach_context), ensure_ascii=False, separators=(",", ":"),
            )}]})
    messages.append({
        "role": "user",
        "content": [
            *({"type": "image"} for _ in range(image_count)), {"type": "text", "text": _prompt(request)},
        ],
    })
    return messages


def apply_native_template(processor: Any, messages: list[dict[str, Any]], family: str) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if family == "gemma4":
        # Gemma4's native template defaults thinking off and owns its turn markers.
        return processor.apply_chat_template(messages, **kwargs)
    return processor.apply_chat_template(messages, enable_thinking=False, **kwargs)


def decode_generated_output(processor: Any, model: Any, tokens: Any) -> str:
    end_tokens = set()
    for owner in (getattr(model, "generation_config", None), getattr(model, "config", None), getattr(processor, "tokenizer", None)):
        ids = getattr(owner, "eos_token_id", None)
        if isinstance(ids, (tuple, list)):
            end_tokens.update(token for token in ids if type(token) is int)
        elif type(ids) is int:
            end_tokens.add(ids)
    end = tokens.shape[1]
    while end and end_tokens and int(tokens[0, end - 1].item()) in end_tokens:
        end -= 1
    # Preserve generated reasoning markers. Strip only the configured EOS IDs.
    return processor.batch_decode(tokens[:, :end], skip_special_tokens=False)[0].strip()


def reject_thinking_prefix(raw: str) -> str:
    """R07 §2.5: Reject reasoning/markdown prefixes immediately; valid outputs must begin with '{'."""
    if not isinstance(raw, str):
        raise DSLValidationError("Compiler output must be a JSON string")
    stripped = raw.strip()
    if not stripped:
        raise DSLValidationError("Compiler output is empty")
    if _THINK_PREFIX_RE.match(stripped) or not stripped.startswith("{"):
        raise DSLValidationError("Compiler output must start with '{' without thinking or markdown prose")
    return stripped


_INERT_METADATA = frozenset({"comment", "debug", "extra_note", "note", "notes"})
_PREDICATE_FIELDS = ("preconditions", "invariants", "postconditions", "abort_conditions")
_COORDINATE_KEY = re.compile(
    r"(?:^|_)(?:x[0-9]*|y[0-9]*|xy|cx|cy|px|py|coord(?:s|inates?)?|pixel(?:s|_positions?)?|bbox)(?:_|$)",
)


def decode_json_output(raw: str) -> dict[str, Any]:
    stripped = reject_thinking_prefix(raw)
    def finite_float(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise DSLValidationError("Non-finite JSON number")
        return value

    try:
        if len(stripped) > MAX_JSON_BYTES or len(stripped.encode("utf-8")) > MAX_JSON_BYTES:
            raise DSLValidationError("Raw DSL JSON exceeds 16 KiB limit")
        value = json.loads(stripped, object_pairs_hook=_no_duplicate_keys_hook, parse_constant=_reject_constant, parse_float=finite_float)
    except (ValueError, RecursionError, UnicodeError) as exc:
        raise DSLValidationError(f"Invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise DSLValidationError("Compiler output must contain one JSON object")
    return value


def contains_raw_coordinates(doc: dict) -> bool:
    pending: list[Any] = [doc]
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            for name, value in current.items():
                key = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower().replace("-", "_")
                if _COORDINATE_KEY.search(key):
                    return True
                pending.append(value)
        elif isinstance(current, list):
            pending.extend(current)
    return False


def _strip_inert(fields: dict) -> dict:
    return {
        key: value for key, value in fields.items()
        if key not in _INERT_METADATA or type(value) not in (str, int, float, bool, type(None))
    }


def _canonical_enum(fields: dict, key: str, choices) -> None:
    value = fields.get(key)
    if isinstance(value, str):
        spelling = value.strip().casefold()
        for canonical in choices:
            if spelling == canonical.casefold():
                fields[key] = canonical
                return


def _repair_predicates(items: Any) -> Any:
    if not isinstance(items, list):
        return items
    fixed = []
    for pred in items:
        if not isinstance(pred, dict):
            fixed.append(pred)
            continue
        clean = _strip_inert(pred)
        _canonical_enum(clean, "fact", ALLOWED_FACTS)
        _canonical_enum(clean, "expected", tuple(state.value for state in TriState))
        fixed.append(clean)
    return fixed


def _repair_option(option: Any) -> Any:
    if not isinstance(option, dict):
        return option
    clean = _strip_inert(option)
    for key in _PREDICATE_FIELDS:
        if key in clean:
            clean[key] = _repair_predicates(clean[key])
    steps = clean.get("steps")
    if isinstance(steps, list):
        repaired_steps = []
        for step in steps:
            if not isinstance(step, dict):
                repaired_steps.append(step)
                continue
            s_clean = _strip_inert(step)
            _canonical_enum(s_clean, "op", ALLOWED_OPS)
            _canonical_enum(s_clean, "skill_id", SKILL_ARG_WHITELIST)
            args = s_clean.get("args")
            if isinstance(args, dict):
                prepared = _strip_inert(args)
                if s_clean.get("op") == "observe_until":
                    _canonical_enum(prepared, "wait_fact", ALLOWED_FACTS)
                else:
                    for name in prepared.keys() & SKILL_ARG_ENUMS.keys():
                        _canonical_enum(prepared, name, SKILL_ARG_ENUMS[name])
                s_clean["args"] = prepared
            repaired_steps.append(s_clean)
        clean["steps"] = repaired_steps
    return clean


def deterministic_repair(raw: str) -> str:
    """R07 §2.5 one-pass deterministic repair: strip unknown metadata keys & normalize case only.

    Never fabricates target handles, never flips UNKNOWN to TRUE, never strips coordinate violations,
    and never parses thinking/prose prefixes.
    """
    stripped = reject_thinking_prefix(raw)
    doc = decode_json_output(stripped)
    if contains_raw_coordinates(doc):
        return stripped
    repaired = _strip_inert(doc)
    _canonical_enum(repaired, "schema_version", (SCHEMA_VERSION,))
    if "primary" in repaired:
        repaired["primary"] = _repair_option(repaired["primary"])
    if isinstance(repaired.get("fallbacks"), list):
        repaired["fallbacks"] = [_repair_option(opt) for opt in repaired["fallbacks"]]
    if repaired == doc:
        return stripped
    return json.dumps(repaired, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _visual_token_count(inputs: Any, processor: Any, model: Any) -> int | None:
    token_types = inputs.get("mm_token_type_ids")
    if token_types is not None:
        count = int((token_types == 1).sum().item())
        if count:
            return count
    tokens = set()
    for owner in (getattr(model, "config", None), processor, getattr(processor, "tokenizer", None)):
        for attr in ("image_token_id", "image_token_index", "image_token_ids"):
            value = getattr(owner, attr, None)
            candidates = value if isinstance(value, (tuple, list)) else (value,)
            tokens.update(token_id for token_id in candidates if type(token_id) is int)
    count = sum(int((inputs["input_ids"] == token_id).sum().item()) for token_id in tokens)
    return count or None


@dataclass(frozen=True)
class _VisualPromptStats:
    input_tokens: int
    visual_tokens: int | None
    image_sizes: tuple[tuple[int, int], ...]
    retried: bool

    @property
    def crop_sizes(self) -> tuple[tuple[int, int], ...]:
        return self.image_sizes[1:]


class _VisualTokenBudgetError(RuntimeError):
    def __init__(self, reason: str, stats: _VisualPromptStats) -> None:
        super().__init__(reason)
        self.reason = reason
        self.stats = stats


def _encode_visual_prompt(
    processor: Any, model: Any, prompt: str, images: list[Any], max_visual_tokens: int,
) -> tuple[Any, _VisualPromptStats]:
    """Count actual language-model image placeholders before moving inputs to CUDA."""
    from PIL import Image

    if type(max_visual_tokens) is not int or max_visual_tokens < 1:
        raise ValueError("max_visual_tokens must be a positive integer")
    retried = False
    while True:
        inputs = processor(text=[prompt], images=images, return_tensors="pt")
        if not any(name in inputs for name in ("pixel_values", "pixel_values_images")):
            raise RuntimeError("VLM processor did not return visual tensors")
        stats = _VisualPromptStats(
            int(inputs["input_ids"].shape[1]), _visual_token_count(inputs, processor, model),
            tuple(image.size for image in images), retried,
        )
        if stats.visual_tokens is None:
            raise _VisualTokenBudgetError("visual_token_count_unavailable", stats)
        if stats.visual_tokens <= max_visual_tokens:
            return inputs, stats
        if retried:
            raise _VisualTokenBudgetError("visual_token_cap_exceeded", stats)
        smaller = [image.copy() for image in images]
        for index, image in enumerate(smaller):
            bound = 320 if index == 0 else 384
            image.thumbnail((bound, bound), Image.Resampling.LANCZOS)
        if tuple(image.size for image in smaller) == stats.image_sizes:
            raise _VisualTokenBudgetError("visual_token_cap_exceeded", stats)
        # Preprocessing can hold large CPU tensors; free the first encoding before re-running it.
        del inputs
        images, retried = smaller, True


def _check_device_residency(model: Any) -> dict[str, Any]:
    device_map = {name: str(device) for name, device in (getattr(model, "hf_device_map", None) or {}).items()}
    invalid_map = [name for name, device in device_map.items() if device not in {"0", "cuda", "cuda:0"}]
    named_params = list(model.named_parameters())
    bad_parameters = [name for name, value in named_params if str(value.device) != "cuda:0"]
    input_device = str(model.get_input_embeddings().weight.device)
    cache = getattr(model.generation_config, "cache_implementation", None)
    cpu_buffers = {}
    bad_buffers = []
    offload_hooks = []
    for name, module in model.named_modules():
        hook = getattr(module, "_hf_hook", None)
        if any(getattr(h, "offload", False) for h in (hook, *(getattr(hook, "hooks", ()) or ()))):
            offload_hooks.append(name)
        nonpersistent = module._non_persistent_buffers_set
        for key, value in module.named_buffers(recurse=False):
            device = str(value.device)
            if device == "cuda:0":
                continue
            qualified = f"{name}.{key}" if name else key
            # Persistent buffers include checkpoint weights such as AWQ qweight.
            if device == "cpu" and key in nonpersistent and not value.requires_grad:
                cpu_buffers[qualified] = {"dtype": str(value.dtype), "bytes": value.numel() * value.element_size()}
            else:
                bad_buffers.append((qualified, device))
    # Transformers 5.x direct single-device placement (device_map={"": 0}) leaves hf_device_map empty
    # while loading all parameters, persistent buffers, and input embeddings directly onto cuda:0.
    if (
        invalid_map or (not device_map and not named_params) or bad_parameters or bad_buffers or offload_hooks
        or input_device != "cuda:0" or "offload" in (cache or "")
    ):
        raise RuntimeError(
            f"Unexpected model offload. Device map={device_map}, input={input_device}, cache={cache}, "
            f"parameters={bad_parameters[:10]}, buffers={bad_buffers[:10]}, hooks={offload_hooks[:10]}"
        )
    return {
        "device_map": device_map, "input_device": input_device, "cache_implementation": cache,
        "cpu_nonpersistent_buffers": cpu_buffers,
    }


def require_kaggle_blackwell(torch: Any) -> dict[str, Any]:
    """Verify the supported single-device offline submission profile."""
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible RTX PRO 6000 Blackwell 96 GB device")
    gpu = torch.cuda.get_device_properties(0)
    memory_gib = gpu.total_memory / 2**30
    capability = (gpu.major, gpu.minor)
    if (not re.search(r"\bRTX\s+PRO\s+6000\b.*\bBlackwell\b", gpu.name, re.I)
            or not 92 <= memory_gib <= 97 or capability != (12, 0)
            or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Visible CUDA device is outside the supported Blackwell profile")
    return {"name": gpu.name, "memory_gib": memory_gib, "capability": list(capability)}


def _load_offline_vlm(
    model_dir: Path, torch: Any, *, quantization: str = "nf4",
) -> tuple[Any, Any, dict[str, Any]]:
    if quantization not in VLM_QUANTIZATIONS:
        raise ValueError(f"Unsupported VLM quantization: {quantization!r}")
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Local VLM mount unavailable: {model_dir}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Offline VLM backend requires a CUDA GPU with BF16 support")
    if quantization == "fp8" and torch.cuda.get_device_capability(0) < (8, 9):
        raise RuntimeError("Native FP8 requires CUDA compute capability 8.9 or newer")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    quant = getattr(config, "quantization_config", None)
    fields = quant if isinstance(quant, dict) else quant.to_dict() if quant is not None else {}
    options = {}
    if quantization == "nf4":
        if not fields:
            from transformers import BitsAndBytesConfig

            quant = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            )
            options["quantization_config"] = quant
            fields = quant.to_dict()
        if fields.get("load_in_4bit") is not True and fields.get("bits") != 4:
            raise RuntimeError("The nf4 profile requires a 4-bit checkpoint or unquantized weights")
        effective = str(fields.get("bnb_4bit_quant_type") or fields.get("quant_method") or "4-bit")
    elif quantization == "bf16":
        if fields:
            raise RuntimeError("Native BF16 requires an unquantized checkpoint")
        effective = "bf16"
    else:
        if not fields:
            from transformers import FineGrainedFP8Config

            quant = FineGrainedFP8Config()
            options["quantization_config"] = quant
            fields = quant.to_dict()
        if fields.get("quant_method") not in {"fp8", "mxfp8"} or fields.get("dequantize", False):
            raise RuntimeError("Native FP8 requires a fine-grained FP8 checkpoint or unquantized weights")
        effective = str(fields["quant_method"])
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}, **options,
    ).eval()
    if quantization == "nf4":
        module_types = {type(module).__name__.lower() for module in model.modules()}
        if not any("4bit" in name or "quantlinear" in name or "wqlinear" in name for name in module_types):
            raise RuntimeError("The loaded model has no supported 4-bit weight modules")
    elif quantization == "bf16":
        if model.get_input_embeddings().weight.dtype != torch.bfloat16:
            raise RuntimeError("Model did not load its embeddings in native BF16")
    elif not any(str(parameter.dtype).startswith("torch.float8_e4m3") for _, parameter in model.named_parameters()):
        raise RuntimeError("Model did not retain native FP8 weight tensors")
    return processor, model, {
        "requested_quantization": quantization, "effective_quantization": effective,
        "quantization": fields, **_check_device_residency(model),
    }


class VLMCompilerBackend:
    """Offline image-to-text backend. Model loading runs only at explicit initialization."""

    def __init__(
        self, model_dir: str | Path | None = None, *,
        processor: Any = None, model: Any = None, torch_module: Any = None, device: Any = None,
        model_family: str = "auto", use_three_shot: bool = True, enable_repair: bool = True,
        quantization: str = "nf4", max_visual_tokens: int = DEFAULT_MAX_VISUAL_TOKENS,
        prefer_policy_v2: bool | None = None,
    ) -> None:
        if model_family not in ("auto", "qwen3_5", "qwen3_vl", "gemma4"):
            raise ValueError(f"Unsupported VLM model_family: {model_family!r}")
        if quantization not in VLM_QUANTIZATIONS:
            raise ValueError(f"Unsupported VLM quantization: {quantization!r}")
        if type(max_visual_tokens) is not int or max_visual_tokens < 1:
            raise ValueError("max_visual_tokens must be a positive integer")
        self._local_options: dict[str, Any] | None = None
        if model is None and processor is None:
            if model_dir is None:
                raise ValueError("VLM backend needs a local model directory")
            model_dir = Path(model_dir)
            if not model_dir.is_dir():
                raise FileNotFoundError(f"Local VLM mount unavailable: {model_dir}")
            self._local_options = {
                "model_dir": str(model_dir.resolve()), "model_family": model_family,
                "quantization": quantization, "max_visual_tokens": max_visual_tokens,
                "use_three_shot": use_three_shot, "enable_repair": enable_repair,
                "device": str(device) if device is not None else None,
            }
        elif processor is None or model is None:
            raise ValueError("Provide both processor and model when injecting a VLM")
        self._processor = processor
        self._model = model
        self._torch = torch_module
        self._device = device
        self._model_family = model_family
        self._use_three_shot = bool(use_three_shot)
        self._enable_repair = bool(enable_repair)
        self._max_visual_tokens = max_visual_tokens
        if prefer_policy_v2 is None:
            self._prefer_policy_v2 = os.environ.get("GGC_VLM_POLICY_V2", "1") != "0"
        else:
            self._prefer_policy_v2 = bool(prefer_policy_v2)
        if self._local_options is not None:
            self._local_options["prefer_policy_v2"] = self._prefer_policy_v2
        if model is not None:
            self._set_model(processor, model, torch_module)
        elif os.environ.get("GGC_VLM_SUBPROCESS") != "1":
            self._load_local_model()

    def _set_model(self, processor: Any, model: Any, torch_module: Any) -> None:
        self._model_family = resolve_model_family(model, self._model_family)
        self._device = self._device if self._device is not None else model.get_input_embeddings().weight.device
        self._processor, self._model, self._torch = processor, model, torch_module

    def _load_local_model(self) -> None:
        import torch

        assert self._local_options is not None
        processor, model, _ = _load_offline_vlm(
            Path(self._local_options["model_dir"]), torch, quantization=self._local_options["quantization"],
        )
        self._set_model(processor, model, torch)

    def as_subprocess(self) -> SubprocessVLMCompilerBackend | None:
        if self._local_options is not None:
            return SubprocessVLMCompilerBackend(self._local_options)
        return None

    def _apply_template(self, messages: list[dict[str, Any]]) -> str:
        return apply_native_template(self._processor, messages, self._model_family)

    def compile(self, request: CompileRequest) -> BackendOutput:
        if self._model is None:
            self._load_local_model()
        started = time.perf_counter()
        images, fallback_count = _visual_inputs(request)
        messages = compiler_messages(
            request, len(images), three_shot=self._use_three_shot, policy_v2=self._prefer_policy_v2,
        )
        prompt = self._apply_template(messages)
        inputs, visual = _encode_visual_prompt(self._processor, self._model, prompt, images, self._max_visual_tokens)
        inputs = inputs.to(self._device)
        clock = _TokenClock()
        gen_args = {"max_new_tokens": MAX_OUTPUT_TOKENS, "do_sample": False, "streamer": clock}
        gpu_seconds = 0.0
        if self._torch is None:
            output = self._model.generate(**inputs, **gen_args)
        else:
            event_start = self._torch.cuda.Event(enable_timing=True)
            event_end = self._torch.cuda.Event(enable_timing=True)
            with self._torch.inference_mode():
                event_start.record()
                output = self._model.generate(**inputs, **gen_args)
                event_end.record()
            event_end.synchronize()
            gpu_seconds = event_start.elapsed_time(event_end) / 1000
        tokens = output[:, inputs["input_ids"].shape[1]:]
        output_tokens = int(tokens.shape[1])
        if (
            clock.first is None or clock.last is None or clock.count != output_tokens
            or not 1 <= output_tokens <= MAX_OUTPUT_TOKENS
        ):
            raise RuntimeError("VLM token stream is missing or does not match the output cap")
        raw = decode_generated_output(self._processor, self._model, tokens)
        decode_span = clock.last - clock.first
        return BackendOutput(
            raw, gpu_seconds=gpu_seconds, ttft_ms=(clock.first - started) * 1000,
            tokens_per_second=(output_tokens - 1) / decode_span if decode_span > 0 else None,
            output_tokens=output_tokens, fallback_crops=fallback_count,
            input_tokens=visual.input_tokens, visual_tokens=visual.visual_tokens, crop_sizes=visual.crop_sizes,
            visual_resolution_retried=visual.retried,
            telemetry={
                "gpu_time_source": "cuda_event_span" if self._torch is not None else "request_wall",
                "raw_output_chars": len(raw),
                "input_contract": {
                    "schema": POLICY_SCHEMA_VERSION if self._prefer_policy_v2 else SCHEMA_VERSION,
                    "three_shot": self._use_three_shot, "image_count": len(images),
                    "max_output_tokens": MAX_OUTPUT_TOKENS, "temperature": 0, "top_p": 1,
                    "enable_thinking": False,
                },
                "runtime_profile": {
                    **getattr(self, "runtime_profile", {}), "model_family": self._model_family,
                    "actual_model_type": getattr(getattr(self._model, "config", None), "model_type", None),
                },
            },
            allow_repair=self._enable_repair,
        )
