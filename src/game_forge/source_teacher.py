"""Evaluator-only source supervision and paired, receipt-driven replay."""
from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import io
import json
import math
import re
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from PIL import Image

SCHEMA = "causal_roles_v1"
ROLES = frozenset({"hero", "hazard", "reward", "interactable", "neutral", "ui_button"})
EFFECTS = (
    "translation", "orientation", "vertical_impulse", "charge", "release",
    "selection", "placement_commit", "UI_transition",
)
DEFAULT_HORIZONS = (1, 4, 12, 40)
_RISK_HORIZONS = (4, 12, 40, 80, 160)
_MAX_HORIZON = 160
_NAMESPACE = uuid.UUID("98796637-9a83-4fb9-8b15-83db55832737")
_BUTTONS = {"left", "middle", "right"}


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _opaque(*parts: Any) -> str:
    return uuid.uuid5(_NAMESPACE, _digest(parts)).hex


def _fields(value: Any, allowed: set[str]) -> None:
    if not isinstance(value, dict) or set(value) != allowed:
        raise ValueError("unexpected or private student fields")


def _integer(value: Any, lower: int, upper: int) -> bool:
    return type(value) is int and lower <= value <= upper


def _unit(values: Any, size: int) -> bool:
    return (isinstance(values, (tuple, list)) and len(values) == size
            and all(type(v) in (int, float) and 0 <= v <= 1 for v in values))


def _box(values: Any) -> bool:
    return (_unit(values, 4) and values[2] > 0 and values[3] > 0
            and values[0] + values[2] <= 1.000000001 and values[1] + values[3] <= 1.000000001)


def _input_controls(keys: Any, buttons: Any, pointer: Any) -> bool:
    if (not isinstance(keys, (tuple, list)) or len(keys) > 8 or not isinstance(buttons, (tuple, list))
            or len(buttons) > 3 or not all(isinstance(button, str) and button in _BUTTONS for button in buttons)
            or (pointer is not None and not _unit(pointer, 2))):
        return False
    if keys:
        from gga.protocol import valid_key

        return all(isinstance(key, str) and 0 < len(key) <= 32 and valid_key(key) for key in keys)
    return True


@dataclass(frozen=True)
class PublicFrame:
    frame: int
    image: bytes


@dataclass(frozen=True)
class PublicExposure:
    start_frame: int
    end_frame: int
    keys: tuple[str, ...] = ()
    buttons: tuple[str, ...] = ()
    pointer_norm: tuple[float, float] | None = None
    receipt_ok: bool = True
    dropped: bool = False


def public_frame_from_lockstep(obs: Any, stamp: Mapping[str, Any]) -> PublicFrame:
    """Project a captured _play observation with its _TruthRecorder pre stamp."""
    if (type(obs.frame) is not int or obs.frame < 0 or stamp.get("episode_frame") != obs.frame
            or stamp.get("sample_phase") != "pre" or type(stamp.get("document_epoch")) is not int):
        raise ValueError("observation needs its same-frame pre-input truth stamp")
    if not isinstance(obs.image, bytes) or not obs.image:
        raise ValueError("missing official picture")
    return PublicFrame(obs.frame, obs.image)


def install_lockstep_source_observer(
    stack: ExitStack, recorder: Any, adapter: SourceTeacherAdapter,
    witness_at: Callable[[Any, Mapping[str, Any]], Any],
) -> dict[tuple[int, int, str], TeacherState]:
    """Attach a private observer to the official recorder's serialized driver loop.

    Install before the recorder's episode starts. The evaluator's async
    witness callback receives the browser and recorder stamp and returns
    (RNGWitness, replay_state). The returned map belongs to the evaluator.
    """
    from .lockstep_adapter import _scoped_attribute

    sample = recorder.sample
    private = {}

    async def sample_source(phase: str) -> None:
        browser = recorder.browser
        frame, page = browser.episode_frame, browser.page
        await sample(phase)
        stamp = recorder.by_frame.get((frame, phase))
        if stamp is None or recorder._document is None or recorder._document[0] is not page:
            return
        key = (stamp["document_epoch"], frame, phase)
        if key in private:
            return
        try:
            rng, replay_state = await asyncio.wait_for(witness_at(browser, stamp), timeout=2)
            source_stamp = {**stamp, "rng": rng, "replay_state": replay_state,
                            "document_time_origin": recorder._document[1]}
            state = await asyncio.wait_for(adapter.observe_privileged(page, source_stamp), timeout=2)
            if browser.episode_frame != frame or browser.page is not page or state.frame != frame:
                raise ValueError("source observation crossed the lockstep boundary")
            private[key] = state
        except Exception as exc:
            recorder.errors.append(f"{phase} source truth frame {frame}: {type(exc).__name__}")

    stack.enter_context(_scoped_attribute(recorder, "sample", sample_source))
    return private


def _rgb_png(image: bytes, size: Sequence[int]) -> bytes:
    """Copy public pixels to a uniform representation without container metadata."""
    try:
        with Image.open(io.BytesIO(image), formats=("PNG", "JPEG")) as original:
            if list(original.size) != list(size):
                raise ValueError("RGB frame does not match the viewport")
            pixels = Image.new("RGB", original.size)
            pixels.paste(original.convert("RGB"))
            encoded = io.BytesIO()
            pixels.save(encoded, format="PNG")
            return encoded.getvalue()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("invalid public RGB frame") from exc


def build_student_window(
    window_id: str, sample_id: str, frames: Sequence[PublicFrame], *, anchor_frame: int,
    viewport_wh: Sequence[int], fps: int, exposures: Sequence[PublicExposure] = (),
    official_control_text: str = "", candidate_geometry: Sequence[Mapping[str, Any]] = (),
) -> dict:
    """Snapshot public inputs before any oracle or future branches are evaluated."""
    if not _integer(anchor_frame, 0, 2**63 - 1) or any(
        not _integer(item.frame, 0, anchor_frame) for item in frames
    ) or any(
        not _integer(item.start_frame, 0, anchor_frame) or not _integer(item.end_frame, 0, anchor_frame)
        for item in exposures
    ):
        raise ValueError("invalid or future public frame/exposure")
    if any(not isinstance(item.image, bytes) or not item.image for item in frames):
        raise ValueError("missing public frame bytes")
    row = {
        "window_id": window_id,
        "sample_id": sample_id,
        "frame_blobs": [base64.b64encode(_rgb_png(item.image, viewport_wh)).decode("ascii") for item in frames],
        "student_input": {
            "rgb_frames": list(range(len(frames))),
            "frame_offsets": [item.frame - anchor_frame for item in frames],
            "viewport_wh": list(viewport_wh),
            "fps": fps,
            "actual_exposure": [{
                "start_frame_offset": item.start_frame - anchor_frame,
                "end_frame_offset": item.end_frame - anchor_frame,
                "keys": list(item.keys),
                "buttons": list(item.buttons),
                "pointer_norm": list(item.pointer_norm) if item.pointer_norm is not None else None,
                "receipt_ok": item.receipt_ok,
                "dropped": item.dropped,
            } for item in exposures],
            "official_control_text": official_control_text,
            "candidate_geometry": [dict(box) for box in candidate_geometry],
        },
    }
    validate_student_window(row)
    return row


def validate_student_window(row: dict) -> None:
    """Fail closed on unknown fields, identity metadata and future offsets."""
    _fields(row, {"window_id", "sample_id", "student_input", "frame_blobs"})
    for key in ("window_id", "sample_id"):
        if not isinstance(row[key], str) or re.fullmatch(r"[a-f0-9]{32}", row[key]) is None:
            raise ValueError("student shard join ID must be opaque")
    student = row["student_input"]
    _fields(student, {"rgb_frames", "frame_offsets", "viewport_wh", "fps", "actual_exposure",
                      "official_control_text", "candidate_geometry"})
    offsets, refs, blobs = student["frame_offsets"], student["rgb_frames"], row["frame_blobs"]
    if (not isinstance(offsets, list) or not offsets
            or not all(_integer(n, -(2**63), 0) for n in offsets) or offsets[-1] != 0
            or any(a >= b for a, b in zip(offsets, offsets[1:]))):
        raise ValueError("expected ordered, non-future frame offsets ending at the anchor")
    if (not isinstance(refs, list) or not isinstance(blobs, list) or len(refs) != len(offsets)
            or not blobs or not all(_integer(ref, 0, len(blobs) - 1) for ref in refs)
            or set(refs) != set(range(len(blobs)))):
        raise ValueError("invalid or unreferenced public frame offsets")
    size = student["viewport_wh"]
    controls = student["official_control_text"]
    if (not isinstance(size, list) or len(size) != 2 or not all(_integer(n, 1, 65535) for n in size)
            or not _integer(student["fps"], 1, 1000) or not isinstance(controls, str)
            or re.search(r"(?i)(?:[a-z]:[\\/]|://|(?:^|\s)(?:\.{0,2}/|\\\\)[\w.-]"
                         r"|<\/?[a-z]|\b(?:game_id|title|(?:source_)?path|dom)\s*[:=])", controls)):
        raise ValueError("invalid viewport, FPS or public control text")
    for blob in blobs:
        try:
            pixels = base64.b64decode(blob, validate=True) if isinstance(blob, str) else b""
        except (binascii.Error, ValueError) as exc:
            raise ValueError("invalid RGB frame encoding") from exc
        if not pixels or _rgb_png(pixels, size) != pixels:
            raise ValueError("student frame must contain canonical RGB pixels")
    exposures = student["actual_exposure"]
    if not isinstance(exposures, list):
        raise ValueError("invalid actual exposure")
    last = -(2**63)
    for exposure in exposures:
        _fields(exposure, {"start_frame_offset", "end_frame_offset", "keys", "buttons",
                           "pointer_norm", "receipt_ok", "dropped"})
        start, end = exposure["start_frame_offset"], exposure["end_frame_offset"]
        if (not _integer(start, last, -1) or not _integer(end, start + 1, 0)
                or not _input_controls(exposure["keys"], exposure["buttons"], exposure["pointer_norm"])
                or any(type(exposure[key]) is not bool for key in ("receipt_ok", "dropped"))):
            raise ValueError("invalid or future action exposure")
        last = end
    geometry = student["candidate_geometry"]
    if not isinstance(geometry, list):
        raise ValueError("invalid public candidate geometry")
    for box in geometry:
        _fields(box, {"bbox_norm"})
        if not _box(box["bbox_norm"]):
            raise ValueError("invalid public candidate box")


def student_model_input(row: dict) -> dict:
    validate_student_window(row)
    public = json.loads(canonical_json(row["student_input"]))
    public["rgb_frames"] = [row["frame_blobs"][ref] for ref in public["rgb_frames"]]
    return public


@dataclass(frozen=True)
class ActionStep:
    duration_frames: int
    keys: tuple[str, ...] = ()
    buttons: tuple[str, ...] = ()
    pointer_norm: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not _integer(self.duration_frames, 0, 200) or not _input_controls(
            self.keys, self.buttons, self.pointer_norm
        ):
            raise ValueError("invalid action step")
        object.__setattr__(self, "keys", tuple(self.keys))
        object.__setattr__(self, "buttons", tuple(self.buttons))
        if self.pointer_norm is not None:
            object.__setattr__(self, "pointer_norm", tuple(self.pointer_norm))


@dataclass(frozen=True)
class ActionProgram:
    steps: tuple[ActionStep, ...] = ()

    def __post_init__(self) -> None:
        if (not isinstance(self.steps, tuple) or len(self.steps) > 200
                or any(not isinstance(step, ActionStep) for step in self.steps)
                or any(step.duration_frames == 0 for step in self.steps[:-1])
                or sum(step.duration_frames for step in self.steps) > 200):
            raise ValueError("invalid action program")

    def to_tool(self, viewport_wh: tuple[int, int]) -> tuple[str, dict]:
        """Translate to the normal GGA API 1.3 tool payload."""
        if not self.steps:
            return "skip", {}
        steps = []
        width, height = viewport_wh
        for step in self.steps:
            values = {"duration_frames": step.duration_frames, "keys": list(step.keys),
                      "buttons": list(step.buttons)}
            if step.pointer_norm is not None:
                x, y = step.pointer_norm
                values.update(x=round(x * (width - 1)), y=round(y * (height - 1)))
            steps.append(values)
        return "sequence", {"steps": steps}


NOOP = ActionProgram()


def run_student_policy(row: dict, policy: Callable[[dict], ActionProgram]) -> ActionProgram:
    action = policy(student_model_input(row))
    if not isinstance(action, ActionProgram):
        raise TypeError("policy must return an ActionProgram")
    return action


@dataclass(frozen=True)
class ActionReceipt:
    program: ActionProgram
    frame: int
    ok: bool = True
    dropped: bool = False

    def matches(self, program: ActionProgram, frame: int) -> bool:
        return (self.ok is True and self.dropped is False and type(self.frame) is int
                and self.frame == frame and self.program == program)

    @classmethod
    def from_lockstep(cls, program: ActionProgram, receipt: Mapping[str, Any]) -> ActionReceipt:
        """Read the effect frame and the actual dispatch status from a GGA receipt."""
        frame = receipt.get("frame")
        expected_tool = "sequence" if program.steps else "skip"
        return cls(program, frame if type(frame) is int else -1,
                   receipt.get("ok") is True and receipt.get("tool") == expected_tool,
                   bool(receipt.get("dropped") or receipt.get("notice")))


@dataclass(frozen=True)
class RNGWitness:
    """Full RNG transcript from reset, including render calls and their ordering."""

    state_digest: str
    calls: tuple[tuple[int, str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.state_digest or any(
            type(frame) is not int or frame < 0 or not site or not value for frame, site, value in self.calls
        ) or any(a[0] > b[0] for a, b in zip(self.calls, self.calls[1:])):
            raise ValueError("invalid RNG witness")

    def extends(self, checkpoint: RNGWitness) -> bool:
        """Detect missing, reordered or silently advanced RNG instrumentation."""
        return (self.calls[:len(checkpoint.calls)] == checkpoint.calls
                and (len(self.calls) > len(checkpoint.calls) or self.state_digest == checkpoint.state_digest))


@dataclass(frozen=True)
class EntityState:
    instance_id: int
    role: str
    bbox_norm: tuple[float, float, float, float]
    visible: bool = True
    occlusion: float = 0.0
    camera_velocity_per_frame: tuple[float, float] = (0.0, 0.0)
    label_observable: bool = True

    def __post_init__(self) -> None:
        if (type(self.instance_id) is not int or self.role not in ROLES or not _unit([self.occlusion], 1)
                or type(self.visible) is not bool or type(self.label_observable) is not bool
                or len(self.bbox_norm) != 4 or (self.visible and not _box(self.bbox_norm))
                or len(self.camera_velocity_per_frame) != 2
                or not all(math.isfinite(value) for value in (*self.bbox_norm, *self.camera_velocity_per_frame))):
            raise ValueError("invalid teacher entity")


@dataclass(frozen=True)
class TeacherState:
    frame: int
    phase: str
    score: float
    entities: tuple[EntityState, ...]
    effects: Mapping[str, Any]
    rng: RNGWitness
    replay_state: Mapping[str, Any]
    failure_events: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (type(self.frame) is not int or self.frame < 0 or not math.isfinite(self.score)
                or self.phase not in {"loading", "menu", "playing", "gameover"}
                or not self.replay_state or set(self.effects) - set(EFFECTS)
                or any(call[0] > self.frame for call in self.rng.calls)
                or len({entity.instance_id for entity in self.entities}) != len(self.entities)):
            raise ValueError("invalid teacher state")

    @property
    def digest(self) -> str:
        return _digest((self.frame, self.phase, self.score, [asdict(e) for e in self.entities],
                        self.effects, self.replay_state, self.failure_events,
                        self.rng.state_digest, self.rng.calls))


@dataclass(frozen=True)
class Checkpoint:
    seed: int
    state: TeacherState
    history: tuple[ActionReceipt, ...] = ()
    trigger: str = "decision"
    episode_uuid: str = ""

    def __post_init__(self) -> None:
        if not _integer(self.seed, 0, 2**32 - 1) or self.trigger not in {"decision", "failure", "stall"}:
            raise ValueError("invalid checkpoint seed or trigger")
        frames = [receipt.frame for receipt in self.history]
        if (any(not _integer(frame, 0, self.state.frame - 1) for frame in frames)
                or any(a >= b for a, b in zip(frames, frames[1:]))):
            raise ValueError("checkpoint history must be an ordered prefix of executed input")


class ReplaySession(Protocol):
    def state(self) -> TeacherState: ...
    def step(self, program: ActionProgram | None) -> ActionReceipt | None: ...


_Factory = Callable[[int], AbstractContextManager[ReplaySession]]


class SourceTeacherAdapter(ABC):
    """The evaluator owns the page, checkpoint state and normal action gateway."""

    def __init__(self, factory: _Factory):
        self._factory = factory

    @abstractmethod
    async def observe_privileged(self, page: Any, stamp: Mapping[str, Any]) -> TeacherState:
        """Read evaluator-owned source structures at a lockstep stamp."""

    @abstractmethod
    def legal_candidate_programs(self, state: TeacherState) -> tuple[ActionProgram, ...]:
        """Propose recovery programs accepted by the replay gateway."""

    @contextmanager
    def restore_or_replay(self, checkpoint: Checkpoint):
        """Yield the normal action gateway and its checked reset/replay prefix."""
        history = {receipt.frame: receipt for receipt in checkpoint.history}
        with self._factory(checkpoint.seed) as session:
            state = session.state()
            prefix = [state]
            reason = None if state.frame == 0 else "reset_frame_mismatch"
            for frame in range(checkpoint.state.frame if reason is None else 0):
                expected = history.get(frame)
                receipt = session.step(expected.program if expected is not None else None)
                if receipt != expected or (expected is not None and not expected.matches(expected.program, frame)):
                    reason = "checkpoint_receipt_mismatch"
                    break
                after = session.state()
                if after.frame != frame + 1 or not after.rng.extends(state.rng):
                    reason = "checkpoint_clock_or_rng_mismatch"
                    break
                state = after
                prefix.append(state)
            yield session, prefix, reason

    def label_transition(
        self, before: TeacherState, actual_receipt: ActionReceipt, after: TeacherState,
        *, noop_after: TeacherState | None = None,
    ) -> dict:
        if (noop_after is None or after.frame != noop_after.frame or after.frame <= before.frame
                or not actual_receipt.matches(actual_receipt.program, before.frame)
                or not after.rng.extends(before.rng) or after.rng != noop_after.rng):
            return _empty_effect("unverified_paired_transition")
        result = _empty_effect("matched_checkpoint_and_receipt", eligible=True)
        if actual_receipt.program == NOOP:
            return result
        for kind in EFFECTS:
            actual, reference = after.effects.get(kind), noop_after.effects.get(kind)
            if kind in after.effects and kind in noop_after.effects and actual != reference:
                delta = _effect_delta(actual, reference)
                if delta is not None:
                    result["effect_deltas"][kind] = delta
                    result["kind_multihot"].append(kind)
        result["delta_vs_noop"] = result["effect_deltas"].get("translation", [0.0, 0.0])
        result["controllable"] = bool(result["kind_multihot"])
        if result["controllable"]:
            result["latency_frames"] = after.frame - before.frame
        return result


def _effect_delta(actual: Any, reference: Any) -> Any:
    if type(actual) in (int, float) and type(reference) in (int, float):
        return actual - reference if not math.isclose(actual, reference, abs_tol=1e-9) else None
    if (isinstance(actual, (list, tuple)) and isinstance(reference, (list, tuple))
            and len(actual) == len(reference) == 2
            and all(type(v) in (int, float) for v in (*actual, *reference))):
        delta = [_effect_delta(a, b) or 0.0 for a, b in zip(actual, reference)]
        return delta if any(delta) else None
    return {"noop": reference, "action": actual}


def _empty_effect(reason: str, *, eligible: bool = False) -> dict:
    return {"kind_multihot": [], "latency_frames": None, "delta_vs_noop": [0.0, 0.0],
            "effect_deltas": {}, "latency_by_kind": {}, "causal_confidence": float(eligible),
            "eligible": eligible, "controllable": False, "reason": reason}


def _center(entity: EntityState) -> tuple[float, float]:
    x, y, w, h = entity.bbox_norm
    return x + w / 2, y + h / 2


# Append to the official seed init script (after the lockstep clock is installed)
# before navigation. The pinned PULSE bundle uses the Math.random stream only.
PULSE_RNG_WITNESS_JS = r"""
(() => {
    if (!Number.isInteger(window.__ggaSeed)) throw Error('source RNG requires the official seed script');
    const next = Math.random;
    const calls = [];
    const random = function () {
        const value = next();
        const site = new Error().stack?.split('\n')[2]?.match(/\/([^/()\s]+:\d+:\d+)\)?$/)?.[1];
        calls.push([window.__ggaLockstep?.frames() ?? 0, site, value.toString(16)]);
        return value;
    };
    Math.random = random;
    Object.defineProperty(window, '__sourceTeacherRng', {value: () => {
        if (Math.random !== random || calls.some(call => !call[1])) throw Error('unwitnessed RNG call');
        return {seed: window.__ggaSeed, calls};
    }});
})();
"""


async def capture_pulse_rng(page: Any, document_origin_frame: int) -> RNGWitness:
    """Read the official seeded stream cursor and ordered source call sites."""
    raw = await page.evaluate("() => window.__sourceTeacherRng()")
    calls = tuple((max(0, frame - document_origin_frame), site, value) for frame, site, value in raw["calls"])
    return RNGWitness(_digest((raw["seed"], len(calls))), calls)


# Read-only projection of Player, Swarm and Scene from the versioned game source.
# The driver supplies the full timer/input/storage state and RNG call transcript.
_PULSE_SOURCE_JS = """() => {
    const root = window.$, scene = window.game, bench = window.__GGA_BENCH__;
    if (!root || !scene || !bench) throw Error('missing source hooks');
    const canvas = root.ctx.canvas, rect = canvas.getBoundingClientRect();
    const active = root.scenes[root.activeScene];
    const entities = [], effects = {UI_transition: bench.getPhase()};
    const trackBase = (scene.startTime || 0) % 4294967296 * 1024;
    function box(id, role, x, y, w, h, painted) {
        let left = (rect.left + (x - w / 2) * rect.width / canvas.width) / innerWidth;
        let top = (rect.top + (y - h / 2) * rect.height / canvas.height) / innerHeight;
        let right = left + w * rect.width / canvas.width / innerWidth;
        let bottom = top + h * rect.height / canvas.height / innerHeight;
        const rawArea = (right - left) * (bottom - top);
        left = Math.max(0, left); right = Math.min(1, right);
        top = Math.max(0, top); bottom = Math.min(1, bottom);
        const visible = painted && right > left && bottom > top;
        entities.push({
            instance_id: id, role,
            bbox_norm: visible ? [left, top, right - left, bottom - top] : [0, 0, 0, 0],
            visible, occlusion: visible ? Math.max(0, 1 - (right - left) * (bottom - top) / rawArea) : 1,
            label_observable: visible
        });
    }
    const swarm = active?.entities.find(entity => entity instanceof window.Swarm);
    const player = active?.entities.find(entity => entity instanceof window.Player);
    if (player && active === scene) {
        box(trackBase, 'hero', player.position.x, player.position.y,
            player.dimension.w * 2, player.dimension.w * 2, !player.dying && !player.idle);
        effects.translation = [player.position.x / canvas.width, player.position.y / canvas.height];
        effects.orientation = player.angle;
        effects.charge = player.empState === 1 ? player.emp.radius : 0;
        effects.release = [player.empState === 2, scene.pulsesCount];
    }
    for (const [index, boid] of (swarm?.boids || []).entries()) {
        // Glitch boids erase a pulse's score and do not damage the player.
        const tailX = Math.cos(boid.heading + Math.PI) * boid.radius * 2.5;
        const tailY = Math.sin(boid.heading + Math.PI) * boid.radius * 2.5;
        const left = Math.min(-boid.radius, tailX), right = Math.max(boid.radius, tailX);
        const top = Math.min(-boid.radius, tailY), bottom = Math.max(boid.radius, tailY);
        box(trackBase + index + 1, boid.type === 'alt' ? 'interactable' : 'hazard',
            boid.x + (left + right) / 2, boid.y + (top + bottom) / 2, right - left, bottom - top, true);
    }
    return {
        document_frame: window.__ggaLockstep?.frames(),
        document_time_origin: performance.timeOrigin,
        phase: effects.UI_transition, score: bench.getScore(), entities, effects,
        source_state: {
            activeScene: root.activeScene, lastDelta: root.lastDelta, time: root.t,
            listeners: root.eventListeners.map(listener => listener.type),
            boids: swarm?.boids.map(({parent, ...boid}) => boid),
            player: player && {
                position: player.position, target: player.moveTo, angle: player.angle, lives: player.lives,
                timer: player.timer, empState: player.empState, empTimer: player.empTimer, emp: player.emp,
                explosionTimer: player.explosionTimer, spawning: player.spawning, dying: player.dying,
                moving: player.moving, canMove: player.canMove, isMouseDown: player.isMouseDown,
                colliding: player.colliding, kills: player.kills, hitGlitch: player.hitGlitch
            },
            score: scene.score, kills: scene.kills, maxKills: scene.maxKills,
            maxScore: scene.maxScore, gameOver: scene.gameOver, timer: scene.timer,
            boidsCounter: scene.boidsCounter, pulsesCount: scene.pulsesCount, startTime: scene.startTime,
            endTime: scene.endTime
        },
        failure_events: effects.UI_transition === 'gameover' ? ['death'] :
            player?.dying ? ['damage'] : []
    };
}"""


class PulseTeacherAdapter(SourceTeacherAdapter):
    """PULSE pointer, hold/release and delayed score reference adapter."""

    async def observe_privileged(self, page: Any, stamp: Mapping[str, Any]) -> TeacherState:
        if (not _integer(stamp.get("episode_frame"), 0, 2**63 - 1)
                or not _integer(stamp.get("document_frame"), 0, 2**63 - 1)
                or type(stamp.get("document_epoch")) is not int
                or stamp.get("sample_phase") not in {"pre", "post"}):
            raise ValueError("source truth needs a lockstep pre/post stamp")
        rng, witness = stamp.get("rng"), stamp.get("replay_state")
        if not isinstance(rng, RNGWitness) or not isinstance(witness, Mapping) or not {
            "timers", "held", "storage", "clock", "render",
        } <= witness.keys():
            raise ValueError("source truth needs the evaluator's complete replay witness")
        raw = await page.evaluate(_PULSE_SOURCE_JS)
        if (raw["document_frame"] != stamp["document_frame"] or raw["phase"] != stamp.get("phase")
                or raw["score"] != stamp.get("score")
                or ("document_time_origin" in stamp
                    and raw["document_time_origin"] != stamp["document_time_origin"])):
            raise ValueError("source truth does not match the lockstep stamp")
        entities = tuple(EntityState(**{**row, "bbox_norm": tuple(row["bbox_norm"])})
                         for row in raw["entities"])
        return TeacherState(stamp["episode_frame"], raw["phase"], raw["score"], entities, raw["effects"], rng,
                            {**witness, "document_epoch": stamp["document_epoch"], "source": raw["source_state"]},
                            tuple(raw["failure_events"]))

    def legal_candidate_programs(self, state: TeacherState) -> tuple[ActionProgram, ...]:
        if state.phase == "loading":
            return (NOOP,)
        center = (0.5, 0.5)
        if state.phase in {"menu", "gameover"}:
            return NOOP, ActionProgram((ActionStep(1, buttons=("left",), pointer_norm=center), ActionStep(0)))
        hero = next((entity for entity in state.entities if entity.role == "hero" and entity.visible), None)
        if hero is None:
            return (NOOP,)
        center = _center(hero)
        hazards = [_center(entity) for entity in state.entities if entity.role == "hazard" and entity.visible]
        nearest = min(hazards, key=lambda point: math.dist(point, center), default=(0.0, center[1]))
        length = math.dist(nearest, center)
        away = tuple(max(0.02, min(0.98, a + 0.24 * (a - b) / length))
                     for a, b in zip(center, nearest)) if length else (0.1, center[1])
        steer = ActionProgram((ActionStep(0, pointer_norm=away),))
        pulse = state.replay_state.get("source", {}).get("player") or {}
        if state.effects.get("charge") or pulse.get("empState") == 1:
            return NOOP, ActionProgram((ActionStep(0),)), steer
        hold = ActionProgram((ActionStep(8, buttons=("left",), pointer_norm=center), ActionStep(0)))
        return NOOP, steer, hold


def _death(state: TeacherState) -> bool:
    return state.phase == "gameover" or "death" in state.failure_events


def _trigger_verified(checkpoint: Checkpoint, replay: list[TeacherState]) -> bool:
    end = replay[-1]
    if checkpoint.trigger == "decision":
        return end.phase in {"menu", "playing", "gameover"}
    if checkpoint.trigger == "failure":
        return _death(end) or bool({"damage", "failed_action"} & set(end.failure_events))
    # Demand a sustained, executed attempt with no progress in the playing scene.
    for receipt in reversed(checkpoint.history):
        if receipt.program == NOOP:
            continue
        span = replay[receipt.frame:]
        if len(span) < 5:
            return False
        return all(state.phase == "playing" and state.effects == end.effects and state.score == end.score
                   for state in span)
    return False


@dataclass
class _Rollout:
    states: list[TeacherState]
    reason: str = "matched_checkpoint_and_receipt"
    checkpoint_verified: bool = False
    receipt: ActionReceipt | None = None
    prefix_digests: tuple[str, ...] = ()


def _rollout(adapter: SourceTeacherAdapter, checkpoint: Checkpoint,
             program: ActionProgram, limit: int, expected_digest: str, *, verify_roles: bool) -> _Rollout:
    run = _Rollout([])
    with adapter.restore_or_replay(checkpoint) as (session, replay, reason):
        if reason is not None:
            run.reason = reason
            return run
        state = replay[-1]
        if state.digest != expected_digest:
            run.reason = ("checkpoint_rng_mismatch" if state.rng != checkpoint.state.rng
                          else "checkpoint_state_mismatch")
            return run
        if not _trigger_verified(checkpoint, replay):
            run.reason = "unverified_checkpoint_trigger"
            return run
        run.checkpoint_verified = True
        if verify_roles:
            run.prefix_digests = tuple(item.digest for item in replay)
        for offset in range(limit):
            receipt = session.step(program if offset == 0 else None)
            if offset == 0:
                run.receipt = receipt
                if receipt is None or not receipt.matches(program, state.frame):
                    run.reason = "branch_receipt_mismatch"
                    break
            elif receipt is not None:
                run.reason = "unexpected_branch_receipt"
                break
            after = session.state()
            if after.frame != state.frame + 1 or not after.rng.extends(state.rng):
                run.reason = "branch_clock_or_rng_mismatch"
                break
            run.states.append(after)
            state = after
    return run


def _pair_reason(run: _Rollout, repeat: _Rollout, noop: _Rollout, noop_repeat: _Rollout,
                 horizon: int, common_rng: bool) -> str | None:
    if not common_rng:
        return "common_rng_disabled"
    for trace in (run, repeat, noop, noop_repeat):
        if len(trace.states) < horizon:
            return trace.reason
    for actual, repeated, reference, reference_repeat in zip(
        run.states[:horizon], repeat.states[:horizon], noop.states[:horizon], noop_repeat.states[:horizon],
    ):
        if not (actual.rng == reference.rng == repeated.rng == reference_repeat.rng):
            return "paired_rng_mismatch"
        if actual.digest != repeated.digest or reference.digest != reference_repeat.digest:
            return "paired_state_mismatch"
    return None


def _trace_effect(adapter: SourceTeacherAdapter, start: TeacherState, run: _Rollout,
                  noop: _Rollout, horizon: int) -> dict:
    effect = _empty_effect("matched_checkpoint_and_receipt", eligible=True)
    first_deltas = effect["effect_deltas"]
    for actual, reference in zip(run.states[:horizon], noop.states[:horizon]):
        change = adapter.label_transition(start, run.receipt, actual, noop_after=reference)
        for kind, delta in change["effect_deltas"].items():
            if kind not in first_deltas:
                first_deltas[kind] = delta
                effect["latency_by_kind"][kind] = actual.frame - start.frame
    effect["kind_multihot"] = [kind for kind in EFFECTS if kind in first_deltas]
    effect["latency_frames"] = min(effect["latency_by_kind"].values(), default=None)
    effect["delta_vs_noop"] = first_deltas.get("translation", [0.0, 0.0])
    effect["controllable"] = bool(first_deltas)
    return effect


@dataclass(frozen=True)
class CounterfactualBatch:
    sibling_group_id: str
    records: tuple[dict, ...]
    effect: dict
    failure_events: tuple[str, ...]
    recovery_program: dict | None
    recovery_subgoal: str | None
    risk_by_horizon: dict[str, int | None]
    label_integrity: dict
    _anchor_frame: int
    _checkpoint_digest: str
    _prefix_digests: tuple[str, ...]

    def private_target(self, states: Sequence[TeacherState], anchor_frame: int) -> dict:
        if anchor_frame != self._anchor_frame or not states or states[-1].digest != self._checkpoint_digest:
            raise ValueError("role window anchor must match the collection checkpoint")
        entities = []
        previous: dict[int, tuple[int, EntityState, bool]] = {}
        last_frame = -1
        for state in states:
            if not last_frame < state.frame <= anchor_frame:
                raise ValueError("role windows require ordered states through the anchor")
            verified = bool(self._prefix_digests and self._prefix_digests[state.frame] == state.digest)
            last_frame = state.frame
            for entity in state.entities:
                track = previous.get(entity.instance_id)
                if track is not None and track[1].role != entity.role:
                    raise ValueError("teacher track changed role")
                velocity = [0.0, 0.0]
                if track is not None and track[2] and verified and entity.visible and track[1].visible:
                    velocity = [(a - b) / (state.frame - track[0])
                                for a, b in zip(_center(entity), _center(track[1]))]
                entities.append({
                    "frame_offset": state.frame - anchor_frame, "teacher_instance_id": entity.instance_id,
                    "bbox_norm": entity.bbox_norm, "visible": entity.visible, "occlusion": entity.occlusion,
                    "role": entity.role, "screen_velocity_per_frame": velocity,
                    "camera_velocity_per_frame": entity.camera_velocity_per_frame,
                    "role_verified": verified,
                    "label_observable": verified and entity.visible and entity.label_observable and entity.occlusion < 1,
                })
                previous[entity.instance_id] = state.frame, entity, verified
        if last_frame != anchor_frame:
            raise ValueError("role window needs its anchor state")
        return {
            "entities": entities, "effect": self.effect, "counterfactuals": self.records,
            "failure_events": self.failure_events, "recovery_program": self.recovery_program,
            "recovery_subgoal": self.recovery_subgoal, "risk_by_horizon": self.risk_by_horizon,
            "annotation_confidence": self.effect["causal_confidence"],
        }


def _rank(record: dict, stall: bool) -> tuple:
    progress = stall and (record["phase_changed"] or bool(
        {"translation", "vertical_impulse", "placement_commit"} & set(record["effect"]["kind_multihot"])
    ))
    return not record["death"], record["damage_avoided"], record["delta_raw_score"], progress


def collect_counterfactuals(
    adapter: SourceTeacherAdapter, checkpoint: Checkpoint, actions: Sequence[ActionProgram] | None = None,
    horizons: Sequence[int] = DEFAULT_HORIZONS, *, common_rng: bool = True,
) -> CounterfactualBatch:
    """Collect no more than four sibling branches with bounded, reproducible rollouts."""
    if not horizons or any(not _integer(horizon, 1, _MAX_HORIZON) for horizon in horizons):
        raise ValueError("counterfactual horizons must be between 1 and 160")
    horizons = sorted(set(horizons))
    start = checkpoint.state
    expected_digest = start.digest
    legal = adapter.legal_candidate_programs(start)
    programs = list(dict.fromkeys((NOOP, *(legal if actions is None else actions))))
    if len(programs) > 4 or any(not isinstance(program, ActionProgram) for program in programs):
        raise ValueError("collect at most four distinct action programs including noop")
    group = _opaque(checkpoint.episode_uuid or checkpoint.seed, start.frame)
    traces = {}
    for program in programs:
        if program in legal:
            traces[program] = tuple(
                _rollout(adapter, checkpoint, program, horizons[-1], expected_digest, verify_roles=program == NOOP)
                for _ in range(2)
            )
    records = []
    failure_events = set(start.failure_events) - {"stall"}
    if _death(start):
        failure_events.add("death")
    if checkpoint.trigger == "stall" and any(run.checkpoint_verified for pair in traces.values() for run in pair):
        failure_events.add("stall")
    for index, program in enumerate(programs):
        for horizon in horizons:
            matched = False
            reason = "illegal_program"
            if program in traces and NOOP in traces:
                run, repeat = traces[program]
                noop, noop_repeat = traces[NOOP]
                reason = _pair_reason(run, repeat, noop, noop_repeat, horizon, common_rng)
                matched = reason is None
            reason = reason or "matched_checkpoint_and_receipt"
            effect = _empty_effect(reason)
            death = score = phase_changed = damage_avoided = reward_latency = None
            if matched:
                state, baseline = run.states[horizon - 1], noop.states[horizon - 1]
                death = any(_death(item) for item in run.states[:horizon])
                score = state.score - start.score
                phase_changed = any(item.phase != start.phase for item in run.states[:horizon])
                damage_avoided = (any("damage" in item.failure_events for item in noop.states[:horizon])
                                  and not any("damage" in item.failure_events for item in run.states[:horizon]))
                reward_latency = next((a.frame - start.frame for a, b in zip(
                    run.states[:horizon], noop.states[:horizon]) if a.score > b.score), None)
                effect = _trace_effect(adapter, start, run, noop, horizon)
                effect["delta_score_vs_noop"] = state.score - baseline.score
            records.append({
                "sibling_group_id": group, "sample_id": _opaque(group, index, horizon),
                "action_program": asdict(program), "horizon_frames": horizon, "death": death,
                "delta_raw_score": score, "phase_changed": phase_changed, "damage_avoided": damage_avoided,
                "reward_latency_frames": reward_latency, "legal": program in legal,
                "state_match": matched, "effect": effect, "reason": reason,
            })
    assessments = [trace for pair in traces.values() for trace in pair]
    integrity = {
        "checkpoints_verified": sum(trace.checkpoint_verified for trace in assessments),
        "checkpoints_total": len(assessments),
        "receipts_verified": sum(trace.receipt is not None and trace.receipt.matches(program, start.frame)
                                 for program, pair in traces.items() for trace in pair),
        "receipts_total": len(assessments),
        "paired_records": sum(row["state_match"] for row in records), "total_records": len(records),
    }
    noop_by_horizon = {row["horizon_frames"]: row for row in records[:len(horizons)] if row["state_match"]}
    risk = {str(h): int(noop_by_horizon[h]["death"]) if h in noop_by_horizon else None for h in _RISK_HORIZONS}
    risk.update({str(h): int(row["death"]) for h, row in noop_by_horizon.items()})
    terminal = [row for row in records[len(horizons):] if row["state_match"]
                and row["horizon_frames"] == horizons[-1]]
    baseline = noop_by_horizon.get(horizons[-1])
    stall = checkpoint.trigger == "stall"
    best = max(terminal, key=lambda row: _rank(row, stall), default=None)
    recovery = subgoal = None
    if best is not None and baseline is not None and _rank(best, stall) > _rank(baseline, stall):
        recovery = best["action_program"]
        if _death(start) and not best["death"]:
            subgoal = "restart"
        elif baseline["death"] and not best["death"]:
            subgoal = "avoid_death"
        elif best["damage_avoided"]:
            subgoal = "avoid_damage"
        else:
            subgoal = "restore_progress" if stall else "gain_reward"
    effect = records[len(horizons) * min(2, len(programs)) - 1]["effect"]
    prefix = ()
    if NOOP in traces:
        prefix = tuple(a if a == b else "" for a, b in zip(
            traces[NOOP][0].prefix_digests, traces[NOOP][1].prefix_digests,
        ))
    return CounterfactualBatch(group, tuple(records), effect, tuple(sorted(failure_events)),
                               recovery, subgoal, risk, integrity, start.frame, expected_digest, prefix)


def compare_upper_bounds(
    adapter: SourceTeacherAdapter, checkpoint: Checkpoint, student_window: dict, *,
    baseline: Callable[[dict], ActionProgram], executor: Callable[[dict, TeacherState], ActionProgram],
    student: Callable[[dict], ActionProgram], executor_programs: Sequence[ActionProgram],
    horizon: int = 40, normalize: Callable[[float], float],
) -> dict:
    """Evaluate B, O1, O2 and S with a common checkpoint, horizon and gateway.

    O1 supplies current teacher truth to the current executor. O2 searches the
    adapter's broader official programs. Its restricted counterpart searches
    with the same truth and horizon over only the executor's programs.
    """
    base = run_student_policy(student_window, baseline)
    current = executor(student_model_input(student_window), checkpoint.state)
    learned = run_student_policy(student_window, student)
    legal = adapter.legal_candidate_programs(checkpoint.state)
    if current not in executor_programs or any(program not in legal for program in executor_programs):
        raise ValueError("O1 must use the declared executor programs from the legal action space")
    if base not in legal or learned not in legal:
        raise ValueError("B and S must use legal programs for the paired comparison")
    batch = collect_counterfactuals(adapter, checkpoint, legal, horizons=(horizon,))
    scores_by_program = {}
    for program, row in zip(dict.fromkeys((NOOP, *legal)), batch.records, strict=True):
        if row["state_match"]:
            score = normalize(checkpoint.state.score + row["delta_raw_score"])
            if not math.isfinite(score):
                raise ValueError("normalization returned a non-finite score")
            scores_by_program[program] = score
    scores = {
        "B": scores_by_program.get(base), "O1": scores_by_program.get(current),
        "O2": max(scores_by_program.values(), default=None), "S": scores_by_program.get(learned),
    }
    restricted = max((scores_by_program[program] for program in executor_programs
                      if program in scores_by_program), default=None)
    report = {
        "scores": scores, "restricted_oracle_score": restricted, "label_integrity": batch.label_integrity,
        "checkpoint_id": batch.sibling_group_id, "noop_score": scores_by_program.get(NOOP),
    }
    return {**report, **upper_bound_stop_gate((report,))}


def upper_bound_stop_gate(
    trials: Sequence[Mapping[str, Any]], *, replay_audit: tuple[int, int] | None = None,
    box_audit: tuple[int, int] = (0, 0),
    effect_audit: tuple[int, int] = (0, 0),
) -> dict:
    """Apply the R14 single-mechanism gates over paired normalized trials."""
    if not trials:
        raise ValueError("the stop gate needs paired trials")
    valid = [trial for trial in trials if trial.get("noop_score") is not None and all(
        trial["scores"].get(arm) is not None for arm in ("B", "O1", "O2", "S")
    )]
    scores = {arm: sum(trial["scores"][arm] for trial in valid) / len(valid) if valid else None
              for arm in ("B", "O1", "O2", "S")}
    counts = {key: sum(trial["label_integrity"][key] for trial in trials) for key in (
        "checkpoints_verified", "checkpoints_total", "receipts_verified", "receipts_total",
        "paired_records", "total_records",
    )}
    lifts = {
        "oracle_lift": scores["O2"] - scores["B"] if valid else None,
        "perception_lift": scores["O1"] - scores["B"] if valid else None,
        "executor_gap": scores["O2"] - scores["O1"] if valid else None,
    }
    restricted = [trial.get("restricted_oracle_score") for trial in valid]
    expression_gap = (scores["O2"] - sum(restricted) / len(valid)
                      if valid and all(score is not None for score in restricted) else None)
    distinct = {trial["checkpoint_id"] for trial in trials}
    if replay_audit is None:
        verified = {trial["checkpoint_id"] for trial in trials if
                    trial["label_integrity"]["checkpoints_verified"] == trial["label_integrity"]["checkpoints_total"] > 0}
        replay_audit = (len(verified), len(distinct))
    noop_lift = scores["O2"] - sum(trial["noop_score"] for trial in valid) / len(valid) if valid else None
    score_pass = (len(valid) == len(distinct) == len(trials) >= 20 and lifts["oracle_lift"] >= 0.15 - 1e-9
                  and lifts["perception_lift"] >= 0.05 - 1e-9 and noop_lift > 1e-9)
    for passed, total in (replay_audit, box_audit, effect_audit):
        if not 0 <= passed <= total:
            raise ValueError("invalid label-audit counts")
    integrity_pass = (
        counts["checkpoints_verified"] == counts["checkpoints_total"] > 0
        and replay_audit[0] == replay_audit[1] >= 200
        and counts["receipts_verified"] == counts["receipts_total"] > 0
        and counts["paired_records"] == counts["total_records"] > 0
        and box_audit[1] >= 200 and box_audit[0] / box_audit[1] >= 0.95
        and effect_audit[1] >= 500 and effect_audit[0] / effect_audit[1] >= 0.95
    )
    integrity = {**counts, "replay_audit": replay_audit, "box_audit": box_audit,
                 "effect_audit": effect_audit, "passed": integrity_pass}
    return {**lifts, "oracle_lift_vs_noop": noop_lift, "executor_expression_gap": expression_gap, "label_integrity": integrity,
            "score_gate_passed": score_pass, "continue_collection": score_pass and integrity_pass}
