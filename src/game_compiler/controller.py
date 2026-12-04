"""Coordinate live compiler proposals without moving inference onto Agent.step()."""
from __future__ import annotations

import math
import os
import re
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from .compiler import (
    AsyncCompilerWorker, CompiledPolicyArtifact, CompileResult, CompilerBackend, HeuristicCompilerBackend,
    SemanticRoleBinding, VLMCompilerBackend, resolve_semantic_entities,
)
from .contracts import ActionProposal, FrameStamp, FrameView, TargetHandle, TriState
from .control_metrics import ControlMetrics
from .event_evidence import EventEvidenceBuffer
from .tracking import CameraCompensatedTracker
from .queue_context import CommittedQueueContext
from .coach_context import CoachContext
from .program_runtime import ProgramRuntime, is_release_proposal
from .competition_orchestrator import CompileGrant, PolicyAvailability
from .evidence import current_record, evidence_record
from .evidence_extractor import BackgroundFlow, OnlineEvidenceExtractor, _Calibration, _candidate_keys, launch_keys
from .flow_tracker import AsyncFlowWorker, SparseFlowTracker
from .frame_view import FrameViewBuilder, playfield_click_candidates
from .macro import MacroRuntime
from .memory import GameMemory
from .policy_engine import SCHEMA_VERSION as POLICY_SCHEMA_VERSION
from .policy_engine import (
    _OPTION_PLAN_VALIDATION, PolicyExecutor, PolicySpec, PolicyWorldState, compile_heuristic_policy,
)
from .progress import NumericHUDTracker, ProgressLedger, SkillPortfolioBandit
from .router import UUBRRouter
from .safety_shield import (
    VLM_POLICY_EVIDENCE, SafetyShield, click_target, clickable_targets, collect_contact_tracks,
)
from .skill_cards import MechanismSignature, SkillCardStore, SkillOutcome, mechanism_signature
from .skills import (
    GRID_KEYS, SKILL_CATALOG, SkillExecutor, can_preserve_inputs, next_grid_frame,
    program_lease, program_timing, release_inputs,
)
from .ui_state import UIStateSnapshot, UIStateTracker
from .visual_reward import VisualRewardDetector

if TYPE_CHECKING:
    from .learned_evidence import LearnedEvidenceWorker
    from .option_executor import OptionExecutor, OptionSpec, OptionStepOutput, PointerTransaction

try:
    from ..ui_bootstrap import TERMINAL_UI, _dialogue_controls, _submenu_visible
except ImportError:
    from ui_bootstrap import TERMINAL_UI, _dialogue_controls, _submenu_visible

_LAYOUT_CACHE_SIZE = 32
_MAX_VERIFIED_CONTROLS = 32
_MAX_GRID_EDGES = 512
_MODALS = {"modal_dialog", "upgrade_choice", "game_over_overlay"}
_COMMIT_CONTROLS = {"primary_button", "upgrade_card", "dialog_confirm"}
_UI_CONTROLS = _COMMIT_CONTROLS | {"close_icon"}
_UI_KEYS = ("Space", "Enter", "Escape")
_UI_NO_EXECUTION = "unexecuted"
_UI_HANDOFF_WINDOW_GRIDS = 6
# Fresh grids of non-blocking live gameplay that end an unverified (uncertain) bootstrap.
_LIVE_HANDOFF_GRIDS = 10
_UI_HANDOFF_MENU_LABEL = re.compile(
    r"(?:play|start|begin|enter|continue|resume|demo(?: mode)?|attract mode|"
    r"(?:press|click|tap)\b.*\bto (?:start|play|begin)|(?:choose|select|pick|draft)\s+.+)",
    re.I,
)
_LAUNCH_LABEL = re.compile(r"(?:launch|serve)(?: ball| again)?", re.I)
_RECOVERY_COUNTERS = (
    "ui_escape_proposed", "ui_escape_dispatched", "ui_modal_frames", "launch_probe_dispatched",
    "ui_recovery_handoff_confirmed",
)
_FLOW_MAX_AGE = 8
_VISUAL_EFFECT_FRAMES = 8
_VISUAL_ACTION_TOOLS = frozenset({"sequence", "press_key", "hold_keys", "key_down", "click", "move", "drag", "scroll"})
_VISUAL_EVENT_COUNTERS = {
    "pickup_vanish": "visual_reward_pickup_events",
    "hud_tick": "visual_reward_hud_events",
    "screen_flash_harm": "visual_reward_flash_events",
    "novelty_progress": "visual_reward_novelty_events",
}
_PERCEPTION_COUNTERS = (
    "flow_offers", "flow_accepted", "flow_stale_dropped", "flow_bg_augmented",
    "visual_reward_events", "visual_reward_progress_signals", "visual_reward_matched_pickup_events",
    *_VISUAL_EVENT_COUNTERS.values(),
)
_LayoutFingerprint = tuple[tuple[int, int], str]


class _OptionCompilerWorker(AsyncCompilerWorker):
    def _compile(self, work):
        token = _OPTION_PLAN_VALIDATION.set(True)
        try:
            return super()._compile(work)
        finally:
            _OPTION_PLAN_VALIDATION.reset(token)


@dataclass(slots=True)
class _OptionDispatch:
    output: OptionStepOutput
    source: FrameStamp
    effect_kind: str
    effect_handle: str | None = None
    previous_handle: str | None = None
    decision_id: int | None = None
    accepted: bool = False


@dataclass(slots=True)
class _PlanInbox:
    """Persist completed plans across transient early returns (HIGH urgency, modal, macro)."""

    plan: Any = None
    expires_at_frame: int | None = None
    episode_epoch: int = -1
    scene_epoch: int = -1
    received_frame: int = -1

    def clear(self) -> None:
        self.plan = None
        self.expires_at_frame = None
        self.episode_epoch = -1
        self.scene_epoch = -1
        self.received_frame = -1

    def take(self, stamp: FrameStamp) -> tuple[Any, str]:
        p = self.plan
        exp = self.expires_at_frame
        ep = self.episode_epoch
        sc = self.scene_epoch
        self.clear()
        if p is None:
            return None, "empty"
        if stamp.episode_epoch != ep or stamp.scene_epoch != sc:
            return None, "epoch_mismatch"
        if exp is not None and stamp.frame > exp:
            return None, "expired"
        return p, "ok"


@dataclass(slots=True)
class _ClickTrial:
    samples: int = 0
    score_gain: float = 0.0
    failures: int = 0
    cooldown_until: int = 0


@dataclass(slots=True)
class _ClickOutcome:
    target: str
    deadline: int
    effect: bool = False


@dataclass(frozen=True, slots=True)
class _UIEscapeReceipt:
    decision: int
    frame: int
    tool: str
    evidence: str
    generation: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class _UIHandoff:
    escape: _UIEscapeReceipt
    applied_frame: int
    ready_frame: int
    layout: UIStateSnapshot
    gray: np.ndarray
    viewport: tuple[int, int]


@dataclass(frozen=True, slots=True)
class _GridPosition:
    node: int
    x: float
    y: float


@dataclass(slots=True)
class _GridMove:
    origin: _GridPosition
    direction: str
    decision_id: int
    deadline: int
    accepted: bool = False


def _verified_controls(view: FrameView, *, through_frame: int | None = None) -> dict[str, Mapping[str, Any]]:
    envelope = current_record(
        view.input_state.get("verified_controls"), "verified_controls", view.stamp, through_frame=through_frame,
    )
    controls = envelope.get("controls", {})
    if not isinstance(controls, Mapping):
        return {}
    verified = {}
    for role, raw in controls.items():
        witness = current_record(raw, "verified_controls", view.stamp, through_frame=through_frame)
        if isinstance(role, str) and isinstance(witness.get("key"), str) and witness["key"]:
            verified[role] = witness
    return verified


def _execution_witness_reason(
    view: FrameView, proposal: ActionProposal, target: TargetHandle | None, through_frame: int,
) -> str | None:
    """R14 #5: target and control witnesses must stay current through the last executed frame."""
    if target is not None and not target.is_current(replace(view.stamp, frame=through_frame)):
        return "target_witness_expired"
    raw = view.input_state.get("verified_controls")
    raw = raw.get("controls", {}) if isinstance(raw, Mapping) else {}
    claimed = {entry["key"] for entry in raw.values() if isinstance(entry, Mapping)
               and isinstance(entry.get("key"), str)} if isinstance(raw, Mapping) else set()
    if not claimed:
        return None
    # Expired, future-dated or cross-epoch witnesses all fail current_record at the execution frame.
    live = {entry["key"] for entry in _verified_controls(view, through_frame=through_frame).values()}
    stale = claimed - live
    if any(key in stale for step in proposal.params.get("steps", ()) for key in step.get("keys", ())):
        return "control_witness_expired"
    return None


def _target_frame_velocity(target: TargetHandle, width: float, height: float, fps: float) -> tuple[float, float]:
    rate = float(fps) if fps else 20.0
    if rate <= 0:
        rate = 20.0
    vx = 0.0 if target.vx is None else float(target.vx) * width / rate
    vy = 0.0 if target.vy is None else float(target.vy) * height / rate
    if not (math.isfinite(vx) and math.isfinite(vy)):
        return 0.0, 0.0
    return vx, vy


def _tracked_role_targets(view: FrameView, state: Any, stamp: FrameStamp) -> tuple[TargetHandle, ...]:
    """Add live tracks that the current view listing dropped, without inventing controls."""
    targets = list(view.targets)
    seen = {target.handle_id for target in targets}
    cadence = max(1, int(view.input_state.get("grid_frames", 4) or 4))
    for entity in getattr(state, "entities", ()) or ():
        handle = f"track_{getattr(entity, 'eid', '')}"
        if handle in seen or getattr(entity, "missed", 0):
            continue
        coords = [getattr(entity, name, None) for name in ("x", "y", "w", "h")]
        if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                   for value in coords):
            continue
        x, y, width, height = (float(value) for value in coords)
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
            continue
        vx, vy = getattr(entity, "vx", None), getattr(entity, "vy", None)
        targets.append(TargetHandle(
            handle, "entity", handle, x, y, width, height, 0.75, stamp.frame + 3 * cadence,
            stamp.scene_epoch, stamp.episode_epoch, source_frame=stamp.frame,
            vx=float(vx) if isinstance(vx, (int, float)) and not isinstance(vx, bool) and math.isfinite(vx) else None,
            vy=float(vy) if isinstance(vy, (int, float)) and not isinstance(vy, bool) and math.isfinite(vy) else None,
        ))
        seen.add(handle)
    return tuple(targets)


def _without_points(rows: np.ndarray, points: list[tuple[float, float]], tol: float = 1.5) -> np.ndarray:
    if rows.size == 0 or not points:
        return rows
    pts = np.asarray(points, dtype=float)
    keep = [
        row for row in rows
        if not np.any((np.abs(pts[:, 0] - row[0]) <= tol) & (np.abs(pts[:, 1] - row[1]) <= tol))
    ]
    width = rows.shape[1]
    if not keep:
        return np.empty((0, width))
    return np.asarray(keep, dtype=float).reshape(-1, width)


def _apply_semantic_roles(
    bindings: Mapping[str, SemanticRoleBinding], view: FrameView, state: Any, stamp: FrameStamp, fps: float,
    hero_xy: np.ndarray, hero_vel: np.ndarray, threats: np.ndarray, rewards: np.ndarray, *, hero_locked: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    entities = resolve_semantic_entities(
        bindings, stamp, _tracked_role_targets(view, state, stamp), view.viewport, fps,
    )
    if not entities:
        return hero_xy, hero_vel, threats, rewards
    if not hero_locked:
        heroes = [entity for entity in entities if entity.role == "hero"]
        if heroes:
            best = max(heroes, key=lambda entity: (entity.confidence, entity.mark_id))
            hero_xy = np.array([best.x, best.y], dtype=float)
            hero_vel = np.array([best.vx, best.vy], dtype=float)
    hazards = [entity for entity in entities if entity.role == "hazard"]
    picked = [entity for entity in entities if entity.role == "reward"]
    threats = _without_points(threats, [(entity.x, entity.y) for entity in picked])
    rewards = _without_points(rewards, [(entity.x, entity.y) for entity in hazards])
    if hazards:
        extra = np.array([
            (entity.x, entity.y, entity.vx, entity.vy, max(entity.radius, 1.0)) for entity in hazards
        ], dtype=float)
        threats = extra if threats.size == 0 else np.vstack((threats, extra))
    if picked:
        extra = np.array([(entity.x, entity.y, entity.confidence) for entity in picked], dtype=float)
        rewards = extra if rewards.size == 0 else np.vstack((rewards, extra))
    return hero_xy, hero_vel, threats, rewards


def _brief_policy_controls(view: FrameView) -> dict[str, Mapping[str, Any]]:
    """Opt-in brief-derived controls for a live mounted VLM policy before causal lock."""
    if view.input_state.get("brief_no_keyboard"):
        return {}
    brief = str(view.input_state.get("brief_controls") or "")
    allowed = tuple(view.input_state.get("allowed_move_keys") or ())
    candidates = _candidate_keys(brief, allowed, brief_fallback=True)
    move_dirs = view.input_state.get("move_key_directions", {})
    for direction in GRID_KEYS:
        keys = tuple(key for key in move_dirs.get(direction, ()) if key in allowed)
        if keys:
            candidates.setdefault(f"move_{direction}", keys)
    controls = {role: {"key": keys[0], "confidence": .65, "provenance": ("brief_controls_fallback",)}
                for role, keys in candidates.items()}
    if "action_btn" in controls:
        controls["primary_action"] = controls["action_btn"]
    return controls


def _live_policy_controls(view: FrameView, verified: dict[str, Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    controls = _brief_policy_controls(view) | verified
    primary = verified.get("primary_action") or verified.get("action_btn")
    if primary is not None:
        controls["primary_action"] = primary
    return controls


class _RestartEvidenceExtractor(OnlineEvidenceExtractor):
    """Reuse game-level calibration in the first playable scene after a retry."""

    def __init__(
        self, game_memory: GameMemory, *,
        background_velocity: Callable[[FrameStamp, tuple[int, int]], BackgroundFlow | None] | None = None,
        hero_discovery: str | bool | None = None,
    ) -> None:
        super().__init__(background_velocity=background_velocity, hero_discovery=hero_discovery)
        self._game_memory = game_memory
        self.reset_game()

    def reset_game(self) -> None:
        self.reset()
        self._inherit_next_scene = False
        self._inherited_stamp: FrameStamp | None = None

    def on_restart(self) -> int:
        self.reset_game()
        controls = self._game_memory.verified_controls
        for role, witness in tuple(controls.items()):
            if (not isinstance(role, str) or not isinstance(witness.get("key"), str) or not witness["key"]
                    or witness.get("contradicted") or type(witness.get("verified_frame")) is not int
                    or witness["verified_frame"] < 0 or type(witness.get("confidence")) not in (int, float)
                    or not .60 <= witness["confidence"] <= 1.):
                del controls[role]
        while len(controls) > _MAX_VERIFIED_CONTROLS:
            del controls[next(iter(controls))]
        self._inherit_next_scene = bool(controls)
        return len(controls)

    def _key_effect(self, action, current, frame):
        # The base extractor removes a calibration when motion contradicts it.
        role = next((name for name, keys in self._candidates.items() if action.key in keys), None)
        pair = role, action.key
        calibrated = pair in self._calibration
        effect = super()._key_effect(action, current, frame)
        if calibrated and pair not in self._calibration:
            controls = self._game_memory.verified_controls
            if controls.get(role, {}).get("key") == action.key:
                del controls[role]
        return effect

    def _verified(self, stamp: FrameStamp) -> tuple[dict, dict]:
        keys, live = super()._verified(stamp)
        controls = self._game_memory.verified_controls
        for role, witness in live.items():
            cal = self._calibration[role, witness["key"]]
            controls.pop(role, None)
            controls[role] = {
                "key": witness["key"], "verified_frame": witness["source_frame"],
                "confidence": witness["confidence"], "provenance": witness["provenance"],
                "latency_frames": cal.latency, "samples": tuple(cal.samples),
                "camera_compensated": cal.camera_compensated,
            }
        while len(controls) > _MAX_VERIFIED_CONTROLS:
            del controls[next(iter(controls))]
        if self._inherit_next_scene:
            self._inherit_next_scene = False
            self._inherited_stamp = stamp
            for role, proof in controls.items():
                key = proof["key"]
                if role not in live and key in self._candidates.get(role, ()):
                    # Retain grid pitch samples, while requiring fresh exposure counts for new proof.
                    cal = _Calibration(frame=stamp.frame, latency=proof.get("latency_frames", 0),
                                       camera_compensated=proof.get("camera_compensated", False))
                    cal.samples.extend(proof.get("samples", ()))
                    self._calibration[role, key] = cal
        if self._inherited_stamp is not None and self._inherited_stamp.same_generation(stamp):
            for role, proof in controls.items():
                key = proof["key"]
                if role not in live and key in self._candidates.get(role, ()):
                    keys[role] = key
                    live[role] = evidence_record(
                        "verified_controls", stamp,
                        {"key": key, "latency_frames": proof.get("latency_frames", 0),
                         "verified_frame": proof["verified_frame"]},
                        confidence=proof["confidence"],
                        provenance=(*proof.get("provenance", ("causal_control_probe",)), "same_game_restart"),
                    )
        return keys, live


@dataclass(frozen=True, slots=True)
class _VisualAction:
    applied: int
    controls: frozenset[tuple[tuple[str, ...], tuple[str, ...]]]
    pointer_targets: frozenset[tuple[int, int]]


class _V11Perception:
    def __init__(self) -> None:
        self.visual = VisualRewardDetector()
        self.flow = AsyncFlowWorker(SparseFlowTracker(fps=20.0))
        self.counts: Counter[str] = Counter()
        self.flow_allowed = True
        self.reset(new_game=True)

    def _reset_flow(self) -> None:
        self.flow.invalidate_epoch()
        self._flow_scope = None
        self._flow_sources: OrderedDict[int, tuple[FrameStamp, tuple[int, int], float]] = OrderedDict()
        self._flow_result: tuple[int, int] | None = None
        self._flow_estimate: BackgroundFlow | None = None
        self._flow_result_stale = False

    def set_optical_flow_allowed(self, allowed: bool) -> None:
        if not allowed and self.flow_allowed:
            self._reset_flow()
        self.flow_allowed = allowed

    def reset(self, *, new_game: bool = False) -> None:
        self._reset_flow()
        self._visual_scope = None
        self._clear_visual_window()
        if new_game:
            self.visual.reset_game()
            self.counts.clear()
        else:
            self.visual.on_restart()

    def _clear_visual_window(self) -> None:
        self._visual_tick = -1
        self._visual_frame = -1
        self._visual_hero: str | None = None
        self._visual_entities: tuple[dict, ...] | None = None
        self._visual_action: _VisualAction | None = None

    def _poll_flow(self, stamp: FrameStamp, viewport: tuple[int, int]) -> BackgroundFlow | None:
        if not self.flow_allowed:
            return None
        scope = stamp.episode_epoch, stamp.scene_epoch, viewport
        if self._flow_scope != scope:
            if self._flow_scope is not None and not self._flow_result_stale:
                previous = self.flow.poll(stamp.frame, self._flow_scope[0], max_age_frames=stamp.frame)
                if previous is not None:
                    self.counts["flow_stale_dropped"] += 1
            self.flow.invalidate_epoch(stamp.episode_epoch)
            self._flow_scope = scope
            self._flow_sources.clear()
            self._flow_result = self._flow_estimate = None
            self._flow_result_stale = False
        # Let the controller enforce the shorter deadline so expired results are counted.
        snapshot = self.flow.poll(stamp.frame, stamp.episode_epoch, max_age_frames=max(_FLOW_MAX_AGE, stamp.frame))
        if snapshot is None:
            return None
        key = snapshot.episode_epoch, snapshot.source_frame
        if key != self._flow_result:
            self._flow_result = key
            self._flow_estimate = None
            self._flow_result_stale = False
        source = self._flow_sources.get(snapshot.source_frame)
        if (source is None or snapshot.episode_epoch != stamp.episode_epoch
                or not source[0].same_generation(stamp) or source[1] != viewport
                or not 0 <= stamp.frame - snapshot.source_frame <= _FLOW_MAX_AGE):
            if not self._flow_result_stale:
                self.counts["flow_stale_dropped"] += 1
                self._flow_result_stale = True
            self._flow_estimate = None
            return None
        if self._flow_result_stale:
            return None
        if self._flow_estimate is None:
            camera = snapshot.camera
            if (snapshot.is_3d_perspective or camera.confidence < .55 or camera.inlier_ratio < .60
                    or abs(camera.zoom) > .012 or abs(camera.rotation_rad) > .025
                    or not all(map(math.isfinite, (camera.dx, camera.dy, camera.confidence,
                                                  camera.inlier_ratio, camera.zoom, camera.rotation_rad)))):
                return None
            # SparseFlowTracker already divides the image displacement by the source-frame gap.
            fps = source[2]
            previous = snapshot.previous_frame
            previous_source = self._flow_sources.get(previous) if type(previous) is int else None
            if (previous_source is None or not previous_source[0].same_generation(stamp)
                    or previous_source[1] != viewport or previous_source[2] != fps
                    or previous >= snapshot.source_frame):
                previous = None
            self._flow_estimate = BackgroundFlow((camera.dx * fps, camera.dy * fps), previous, snapshot.source_frame)
            self.counts["flow_accepted"] += 1
        return self._flow_estimate

    def background_velocity(self, stamp: FrameStamp, viewport: tuple[int, int]) -> BackgroundFlow | None:
        flow = self._poll_flow(stamp, viewport)
        if flow is not None:
            self.counts["flow_bg_augmented"] += 1
        return flow

    def observe_flow(self, view: FrameView, picture: np.ndarray | None, fps: float) -> None:
        if not self.flow_allowed:
            return
        stamp, viewport = view.stamp, view.viewport
        self._poll_flow(stamp, viewport)
        if picture is None or stamp.frame <= next(reversed(self._flow_sources), -1):
            return
        self._flow_sources[stamp.frame] = stamp, viewport, fps if math.isfinite(fps) and fps > 0 else 20.0
        while len(self._flow_sources) > _FLOW_MAX_AGE + 1:
            self._flow_sources.popitem(last=False)
        self.flow.offer(stamp.frame, stamp.episode_epoch, picture.copy())
        self.counts["flow_offers"] += 1

    def observe_visual(self, view: FrameView, state: Any, picture: np.ndarray | None, ledger: Any,
                       *, gameplay: bool, active: bool) -> None:
        stamp = view.stamp
        frame = stamp.frame
        scope = stamp.episode_epoch, stamp.scene_epoch, view.viewport
        if self._visual_scope != scope or (picture is not None and frame - self._visual_frame > _VISUAL_EFFECT_FRAMES):
            # A flagged cut can still be classified as a flash for telemetry. Its action and entity windows end here.
            if not (state.scene_cut and self._visual_scope is not None
                    and self._visual_scope[0] == stamp.episode_epoch and self._visual_scope[2] == view.viewport):
                self.visual.on_restart()
            self._clear_visual_window()
            self._visual_scope = scope
        if frame <= self._visual_tick:
            return
        previous_tick, self._visual_tick = self._visual_tick, frame
        receipt = ledger.last_receipt
        tool, target = receipt.get("matched_tool"), receipt.get("target_frame")
        if (not (active and gameplay) or receipt.get("dropped") or receipt.get("ok") is False or receipt.get("replaced")
                or receipt.get("invalid_reason") or (receipt.get("has_receipt") and not receipt.get("matched"))
                or (tool not in (None, "skip") and target != frame)):
            self._visual_action = None
        action = self._visual_action
        if picture is not None:
            hero = next((t for t in view.targets if gameplay and t.kind == "hero" and t.conf >= .75), None)
            hero_xy = (hero.cx, hero.cy) if hero is not None and self._visual_hero in (None, hero.handle_id) else None
            hazards = {alert[0] for alert in state.ttc_alerts}
            entities = tuple({
                "eid": entity.eid, "x": entity.x, "y": entity.y,
                "is_hero": entity.eid == state.hero_id,
                "is_hazard": entity.eid in hazards or getattr(entity, "is_hazard_candidate", False),
            } for entity in state.entities if gameplay and entity.age >= 2 and not entity.missed)
            summary = self.visual.update(frame, picture, hero_xy, self._visual_entities, entities if gameplay else None)
            self._visual_hero = hero.handle_id if hero is not None else None
            self._visual_entities = entities if gameplay else None
            self._visual_frame = frame
            for event in summary.events:
                if event.kind == "no_effect":
                    continue
                self.counts["visual_reward_events"] += 1
                counter = _VISUAL_EVENT_COUNTERS.get(event.kind)
                if counter is not None:
                    self.counts[counter] += 1
                if (active and action is not None and event.kind == "pickup_vanish"
                        and event.polarity == 1 and event.confidence >= .8):
                    onset = event.details["disappearance_frame"]
                    if (action.applied < onset <= frame <= action.applied + _VISUAL_EFFECT_FRAMES
                            and self._has_visual_exposure(ledger, action, onset)):
                        self.counts["visual_reward_matched_pickup_events"] += 1
                        self._visual_action = None
        if active and gameplay and tool not in (None, "skip"):
            self._note_visual_action(view, ledger, previous_tick)

    def _note_visual_action(self, view: FrameView, ledger: Any, previous_tick: int) -> None:
        self._visual_action = None
        receipt = ledger.last_receipt
        frame, source = view.stamp.frame, receipt.get("source_frame")
        tool, decision_id = receipt.get("matched_tool"), receipt.get("matched_decision_id")
        params = receipt.get("matched_params")
        if (tool not in _VISUAL_ACTION_TOOLS or receipt.get("matched") is not True
                or receipt.get("ok") is not True or receipt.get("dropped") or receipt.get("replaced")
                or receipt.get("target_frame") != frame or type(source) is not int or source != previous_tick
                or not 0 < frame - source <= min(view.input_state["grid_frames"], _VISUAL_EFFECT_FRAMES)
                or type(decision_id) is not int or not isinstance(params, Mapping)):
            return
        baseline = tuple(ledger.pre_input(f) for f in range(source + 1, frame + 1))
        if not all(row.keys_known and row.buttons_known and not row.keys and not row.buttons for row in baseline):
            return
        steps = params.get("steps", ()) if tool == "sequence" else (params,)
        neutral = baseline[-1]
        controls, pointers = set(), set()
        for step in steps:
            keys, buttons = step.get("keys") or (), step.get("buttons") or ()
            if tool in ("press_key", "key_down") and isinstance(step.get("key"), str):
                keys = (step["key"],)
            if tool in ("click", "drag"):
                buttons = (step.get("button", "left"),)
            if keys or buttons:
                controls.add((tuple(sorted(keys)), tuple(sorted(buttons))))
            x, y = step.get("x"), step.get("y")
            if neutral.pointer_known and type(x) is int and type(y) is int and (x, y) != neutral.pointer:
                pointers.add((x, y))
        if controls or pointers:
            self._visual_action = _VisualAction(frame, frozenset(controls), frozenset(pointers))

    @staticmethod
    def _has_visual_exposure(ledger: Any, action: _VisualAction, onset: int) -> bool:
        exposure = tuple(ledger.pre_input(f) for f in range(action.applied + 1, onset + 1))
        if not all(row.keys_known and row.buttons_known for row in exposure):
            return False
        pressed = {(row.keys, row.buttons) for row in exposure if row.keys or row.buttons}
        if not pressed <= action.controls:
            return False
        return bool(pressed) or any(row.pointer_known and row.pointer in action.pointer_targets for row in exposure)


class CompilerController:
    """Use the same verification and guarded executor for live and shadow modes."""

    def __init__(self, backend: CompilerBackend | None, route_policy: str = "uubr",
                 skill_cards: SkillCardStore | None = None, *, shadow: bool = False,
                 evidence_enabled: bool = True, bandit_mode: str = "active",
                 max_consults_per_episode: int = 16, max_gpu_seconds_per_episode: float = 6.0,
                 consult_emergency_reserve: float = .25, inference_accounting_mode: str = "backend_reported",
                 compile_cooldown_frames: int = 60, game_memory: GameMemory | None = None,
                 v11_perception: str | bool | None = None, hero_discovery: str | bool | None = None,
                 option_executor_enabled: bool | None = None, learned_evidence_shadow: bool | None = None,
                 learned_evidence_worker: LearnedEvidenceWorker | None = None) -> None:
        if type(compile_cooldown_frames) is not int or compile_cooldown_frames < 0:
            raise ValueError("compile_cooldown_frames must be a non-negative integer")
        backend = backend if backend is not None else HeuristicCompilerBackend()
        self._heuristic = isinstance(backend, HeuristicCompilerBackend)
        self._online_heuristic = self._heuristic and not backend.fixed_grid_direction and evidence_enabled
        is_vlm = (isinstance(VLMCompilerBackend, type) and isinstance(backend, VLMCompilerBackend)) or bool(getattr(backend, "is_vlm", False))
        self._is_vlm = is_vlm
        self._allow_vlm_policy = evidence_enabled and not shadow
        self.compile_cooldown_frames = compile_cooldown_frames
        self._cpg_enabled = bool(
            evidence_enabled and not shadow
            and (self._heuristic or is_vlm)
            and not getattr(backend, "fixed_grid_direction", False)
        )
        self._local_backend = backend if type(backend) is HeuristicCompilerBackend and self._online_heuristic and not shadow else None
        self._shadow = shadow
        self._game_memory = game_memory if game_memory is not None else GameMemory()
        self.bandit = SkillPortfolioBandit(mode=bandit_mode)
        self.router = UUBRRouter(
            policy=route_policy, max_gpu_seconds_per_episode=max_gpu_seconds_per_episode,
            cooldown_frames=8 if self._online_heuristic else 24,
            max_consults_per_episode=max_consults_per_episode,
            emergency_reserve=consult_emergency_reserve,
        )
        perception = os.environ.get("GGC_V11_PERCEPTION") if v11_perception is None else v11_perception
        self._perception_mode = "active" if perception is True or perception == "1" else (
            "shadow" if perception == "shadow" else "off"
        )
        self._perception = None if self._perception_mode == "off" else _V11Perception()
        background = self._perception.background_velocity if self._perception_mode == "active" else None
        self.builder = FrameViewBuilder(evidence_enabled=False)
        self._restart_evidence = (
            _RestartEvidenceExtractor(self._game_memory, background_velocity=background, hero_discovery=hero_discovery)
            if evidence_enabled and not shadow else None
        )
        if self._restart_evidence is not None:
            self.builder.evidence = self._restart_evidence
        elif evidence_enabled:
            self.builder.evidence = OnlineEvidenceExtractor(background_velocity=background, hero_discovery=hero_discovery)
        self.progress = ProgressLedger()
        self.skills = SkillExecutor(require_online_evidence=self._online_heuristic)
        self.macro = MacroRuntime(self.skills)
        self.skill_cards = skill_cards
        self._offered_card_signature: MechanismSignature | None = None
        self._pending_card: tuple[int, str, MechanismSignature] | None = None
        self._card_backoff_until = 0
        self._option_enabled = (os.environ.get("GGC_OPTION_EXECUTOR") == "1"
                                if option_executor_enabled is None else option_executor_enabled)
        self._learned_shadow_enabled = (os.environ.get("GGC_LEARNED_EVIDENCE_SHADOW") == "1"
                                        if learned_evidence_shadow is None else learned_evidence_shadow)
        self._control_recovery = os.environ.get("GGC_CONTROL_RECOVERY") == "1"
        self._temporal_enabled = os.environ.get("GGC_TEMPORAL_EVIDENCE") == "1"
        self._memory_enabled = os.environ.get("GGC_EPISODE_MEMORY") == "1"
        self._program_enabled = os.environ.get("GGC_PROGRAM_RUNTIME") == "1" and not shadow
        self._effect_audit = os.environ.get("GGC_CONSULT_EFFECT_AUDIT") == "1"
        self._queue_enabled = os.environ.get("GGC_QUEUE_CONTEXT") == "1"
        self._binding_requery_enabled = os.environ.get("GGC_BINDING_REQUERY") == "1"
        self._temporal_motion = os.environ.get("GGC_TEMPORAL_MOTION") == "1"
        self._typed_facts = os.environ.get("GGC_TYPED_FACT_MEMORY") == "1"
        self._causal_tracking = os.environ.get("GGC_CAUSAL_TRACKING") == "1"
        if self._temporal_motion and not self._temporal_enabled:
            raise ValueError("GGC_TEMPORAL_MOTION requires GGC_TEMPORAL_EVIDENCE")
        if self._typed_facts and not self._memory_enabled:
            raise ValueError("GGC_TYPED_FACT_MEMORY requires GGC_EPISODE_MEMORY")
        self._events = EventEvidenceBuffer(causal_timing=self._temporal_motion) if self._temporal_enabled else None
        self._coach = CoachContext(typed_facts=self._typed_facts) if self._memory_enabled else None
        self._tracking = (CameraCompensatedTracker(enabled=True)
                          if self._temporal_motion or self._causal_tracking else None)
        self._queue_context = CommittedQueueContext() if self._queue_enabled else None
        self._queue_snapshot: dict = {}
        self._deferred_policy: CompileResult | None = None
        self._policy_request_id: str | None = None
        self._program = ProgramRuntime() if self._program_enabled else None
        self._program_release: ActionProposal | None = None
        self._document_epoch = 0
        self._control_metrics = ControlMetrics(audit_enabled=self._effect_audit)
        self._option: OptionExecutor | PointerTransaction | None = None
        self._option_dispatch: _OptionDispatch | None = None
        self._option_deadline: int | None = None
        self._option_release: str | None = None
        self._option_source: tuple[PolicySpec, int] | None = None
        self._option_queue: deque[OptionSpec] = deque()
        self._option_attempted: set[tuple] = set()
        self._option_counts: Counter[str] = Counter()
        self._option_abort_reasons: Counter[str] = Counter()
        self._learned_worker = None
        self._learned_previous: tuple[FrameStamp, np.ndarray] | None = None
        self._learned_offer: FrameStamp | None = None
        self._learned_prediction: FrameStamp | None = None
        self._learned_stale_stamp: FrameStamp | None = None
        self._learned_risk: float | None = None
        self._learned_reset_pending = False
        self._learned_counts: Counter[str] = Counter()
        if self._learned_shadow_enabled:
            if learned_evidence_worker is None:
                import torch

                from .learned_evidence import LearnedEvidenceWorker, RoleControllabilityRiskNet

                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(17)
                    model = RoleControllabilityRiskNet()
                learned_evidence_worker = LearnedEvidenceWorker(
                    model, device="cpu", model_manifest_sha="untrained",
                )
            self._learned_worker = learned_evidence_worker
        self.worker = (_OptionCompilerWorker if self._option_enabled else AsyncCompilerWorker)(
            backend, accounting_mode=inference_accounting_mode, preserve_active=self._control_recovery,
            allow_coach=self._memory_enabled or self._program_enabled,
        )
        self._effective_budget = {
            "max_consults": max_consults_per_episode, "max_inference_s": max_gpu_seconds_per_episode,
            "emergency_reserve": consult_emergency_reserve, "accounting_mode": inference_accounting_mode,
        }
        self._turn_counts: Counter[str] = Counter()
        self._completions: deque[dict[str, Any]] = deque(maxlen=64)
        self._last_stamp: FrameStamp | None = None
        self._last_viewport: tuple[int, int] | None = None
        self._high_urgency = False
        self._plan_failed = False
        self._skill_backoff: dict[str, int] = {}
        self._bandit_context: str | None = None
        self._inbox = _PlanInbox()
        self._policy_executor = PolicyExecutor()
        self._active_policy: PolicySpec | None = None
        self._policy_installed_frame: int = -1
        self._policy_generation: tuple[int, int] | None = None
        self._vlm_policy: CompiledPolicyArtifact | None = None
        self._vlm_policy_cache: OrderedDict[_LayoutFingerprint, PolicySpec] = OrderedDict()
        self._vlm_role_cache: OrderedDict[_LayoutFingerprint, Mapping[str, SemanticRoleBinding]] = OrderedDict()
        self._layout_fingerprint: _LayoutFingerprint | None = None
        self._compile_layout: tuple[FrameStamp, _LayoutFingerprint | None] | None = None
        self._last_compile_frame: int | None = None
        self._click_generation: tuple[int, int] | None = None
        self._click_trials: dict[str, _ClickTrial] = {}
        self._pending_clicks: dict[int, _ClickOutcome] = {}
        self._offered_click: tuple[ActionProposal, str, int] | None = None
        self._grid_edges: dict[int, dict[str, int | None]] = {}
        self._restart_grid_edges: dict[int, dict[str, int | None]] = {}
        self._awaiting_restart_gameplay = False
        self._restart_release: ActionProposal | None = None
        self._offered_grid: tuple[ActionProposal, _GridPosition, str] | None = None
        self._pending_grid: _GridMove | None = None
        self._first_verified_control_frame: int | None = None
        self._first_verified_control_emitted_frame: int | None = None
        self._ui_tracker = None if shadow else UIStateTracker(downsample_hw=(100, 180))
        self._reset_recovery()

    def reset_episode(self) -> None:
        self.reset_for_new_game()

    def reset_for_new_game(self, game_epoch: int | None = None) -> None:
        if self._program is not None:
            self._program.reset()
        if self._events is not None:
            self._events.reset()
        if self._coach is not None:
            self._coach.reset()
        if self._tracking is not None:
            self._tracking.reset()
        if self._queue_context is not None:
            self._queue_context.reset()
        self._queue_snapshot = {}
        self._deferred_policy = None
        self._policy_request_id = None
        self._program_release = None
        self._control_metrics.reset()
        self._reset_option("episode_reset")
        self._reset_learned_shadow()
        self._finish_pending_card(failure_mode="interrupted")
        self.worker.reset_for_new_game()
        if self._perception is not None:
            self._perception.reset(new_game=True)
        self._game_memory.on_new_game(self._game_memory.game_epoch + 1 if game_epoch is None else game_epoch)
        self.builder.reset()
        if self._restart_evidence is not None:
            self._restart_evidence.reset_game()
        if self.builder.evidence is not None:
            self.builder.evidence.reset_hero_discovery(new_game=True)
        self.progress.reset()
        self.bandit.reset()
        self.router.reset()
        self.macro = MacroRuntime(self.skills)
        self._last_stamp = None
        self._last_viewport = None
        self._high_urgency = False
        self._plan_failed = False
        self._completions.clear()
        self._turn_counts.clear()
        self._offered_card_signature = None
        self._card_backoff_until = 0
        self._skill_backoff.clear()
        self._bandit_context = None
        self._inbox.clear()
        self._active_policy = None
        self._policy_installed_frame = -1
        self._policy_generation = None
        self._policy_executor = PolicyExecutor()
        self._reset_vlm_game()
        self._reset_action_trials()
        self._grid_edges.clear()
        self._restart_grid_edges.clear()
        self._awaiting_restart_gameplay = False
        self._restart_release = None
        self._first_verified_control_frame = None
        self._first_verified_control_emitted_frame = None
        if self._ui_tracker is not None:
            self._ui_tracker.on_new_game()
        self._reset_recovery()

    def on_restart(self, frame: int) -> None:
        self._revoke_program("same_game_restart")
        self._reset_option("same_game_restart")
        self._reset_learned_shadow()
        self._game_memory.on_restart(frame)
        if self._perception is not None:
            self._perception.reset()
        if self._ui_tracker is not None:
            self._ui_tracker.on_restart()
        self._reset_recovery()
        if self._restart_evidence is not None:
            self._turn_counts["cross_restart_controls_inherited"] += self._restart_evidence.on_restart()
        elif self.builder.evidence is not None:
            self.builder.evidence.reset_hero_discovery()
        self._grid_edges = self._grid_edges or self._restart_grid_edges
        self._awaiting_restart_gameplay = True
        self.worker.invalidate_epoch()
        self.router.discard_pending(new_scene=True)
        self._restart_release = self.macro.invalidate("same_game_restart")
        self._finish_pending_card(failure_mode="interrupted")
        self.progress.reset()
        self.bandit.discard_pending()
        self._offered_card_signature = None
        self._card_backoff_until = 0
        self._skill_backoff.clear()
        self._inbox.clear()
        self._last_stamp = None
        self._plan_failed = self._high_urgency = False
        self._active_policy = None
        self._policy_installed_frame = -1
        self._policy_generation = None
        self._policy_executor = PolicyExecutor()
        self._vlm_policy = None
        self._layout_fingerprint = self._compile_layout = self._last_compile_frame = None
        self._reset_action_trials()

    def _reset_action_trials(self) -> None:
        self._click_generation = None
        self._click_trials.clear()
        self._pending_clicks.clear()
        self._offered_click = None
        self._offered_grid = None
        self._pending_grid = None

    def _reset_recovery(self) -> None:
        self._ui_snapshot = None
        self._ui_generation: tuple[int, int, int] | None = None
        self._ui_receipt: _UIEscapeReceipt | None = None
        self._ui_effect: tuple[int, str] | None = None
        self._ui_handoff: _UIHandoff | None = None
        self._ui_handoff_confirmation: dict[str, Any] | None = None
        self._recovery_available_frame = 0
        self._launch_available_frame = 0
        self._quiet_launch_grids = 0
        self._uncertain_live_grids = 0
        self._static_hud = {}
        self._static_board_text = None
        self._previous_ui_hero: TargetHandle | None = None

    def _reset_vlm_game(self) -> None:
        self._vlm_policy = None
        self._vlm_policy_cache.clear()
        self._vlm_role_cache.clear()
        self._layout_fingerprint = None
        self._compile_layout = None
        self._last_compile_frame = None

    def finish_episode(self) -> None:
        """Cancel action authority and pending inference at a terminal observation."""
        self._revoke_program("episode_terminal")
        self._reset_option("episode_terminal")
        self._reset_learned_shadow()
        self.worker.invalidate_epoch()
        if self._perception is not None:
            self._perception.reset()
        self._vlm_policy = None
        self.router.discard_pending()
        self.macro.invalidate("episode_terminal")
        self.bandit.discard_pending()
        self._finish_pending_card(failure_mode="interrupted")

    def close(self) -> None:
        self._revoke_program("controller_closed")
        self._reset_option("controller_closed")
        try:
            learned, self._learned_worker = self._learned_worker, None
            if learned is not None:
                self._reset_learned_shadow()
                learned.close(timeout=1.0)
            if self._perception is not None:
                self._perception.flow.close()
        finally:
            self.worker.close(timeout=5.0)

    def _signature(self, view: FrameView, obs: Any, bootstrap: Any) -> MechanismSignature:
        return mechanism_signature(view.capabilities, str((obs.info or {}).get("controls", "")), view.facts,
                                   multi_step_menu=bool(bootstrap._dialogue_steps),
                                   preconditions=self.macro.precondition_names)

    def _finish_pending_card(self, *, effect: bool | None = None, failure_mode: str | None = None) -> None:
        if self._pending_card is not None:
            _, skill_id, signature = self._pending_card
            self.skill_cards.record(SkillOutcome(signature, skill_id, effect_observed=effect,
                                                 failure_mode=failure_mode))
            self._pending_card = None

    def _reflex(self, view: FrameView) -> ActionProposal:
        candidate = self.skills.propose("reactive_move", view, max_frames=2)
        if candidate is not None and not candidate.abstained:
            return candidate
        if can_preserve_inputs(view):
            return ActionProposal("skip", {}, 1, "high_urgency:observe", "reactive_move")
        return release_inputs("high_urgency:release", "reactive_move")

    def set_optical_flow_allowed(self, allowed: bool) -> None:
        if self._perception is not None:
            self._perception.set_optical_flow_allowed(allowed)

    def _revoke_program(self, reason: str) -> None:
        if self._program is not None and self._program.active:
            self._program_release = self._program.revoke(reason).proposal
            self._retire_program_policy()

    def _retire_program_policy(self) -> None:
        """A stopped program cannot keep its enclosing policy available for reuse."""
        if self._vlm_policy is not None and "program_v1" in self._vlm_policy.spec.params:
            self._vlm_policy = None
            self._policy_request_id = None
        self._policy_executable_stamp = None
        self._plan_failed = True

    def _take_program_release(self) -> ActionProposal | None:
        proposal, self._program_release = self._program_release, None
        return proposal

    def take_program_release(self) -> ActionProposal | None:
        """Drain cancellation generated after packet housekeeping, before arbitration."""
        return self._take_program_release()

    def prepare_selected_action(self, tool: str, reason: str) -> ActionProposal | None:
        """Neutralize the outgoing owner before a different owner takes input."""
        if (self._program is not None and self._program.active
                and tool != "skip" and not reason.startswith("program:")):
            self._revoke_program("ownership_changed")
        return self._take_program_release()

    def program_housekeeping(self, ledger: Any, frame: int, *, terminal: bool = False) -> ActionProposal | None:
        """Process receipt/expiry independently of image freshness and planning.

        Called for every packet, including repeated images, terminal packets and
        orchestrator emergency tiers. It never evaluates new visual decisions.
        """
        self._document_epoch = ledger.epoch
        self._control_metrics.observe(ledger, frame)
        if terminal:
            self._revoke_program("episode_terminal")
            self._discard_deferred("EPISODE_TERMINAL", frame)
        view = getattr(self, "_policy_availability_view", None)
        if view is not None and (self._program is not None or self._events is not None or self._coach is not None):
            maintenance = replace(
                view, stamp=FrameStamp(ledger.episode_epoch, view.stamp.scene_epoch, frame),
                input_state={**view.input_state, "observation_freshness": {
                    "source_advanced": False, "observed_frame": frame,
                    "picture_source_frame": view.stamp.frame,
                }},
            )
            bundle = None
            if self._events is not None:
                self._events.observe(maintenance, None, ledger, document_epoch=ledger.epoch, elapsed_s=None)
                bundle = self._events.build(maintenance.stamp, document_epoch=ledger.epoch)
            if self._coach is not None:
                self._coach.observe(maintenance, document_epoch=ledger.epoch,
                                    receipt=ledger.last_receipt, event_bundle=bundle)
            if self._program is not None and self._program.active:
                tick = self._program.tick(maintenance, ledger.epoch, receipt=ledger.last_receipt)
                if not self._program.active:
                    self._retire_program_policy()
                if tick.release_requested:
                    self._program_release = tick.proposal
        return self._take_program_release()

    def note_selected_action(self, action: Any, decision_id: int, frame: int, cadence: int,
                             proposal: ActionProposal | None = None, *, shadow: bool = False) -> None:
        """Observe the final arbiter output, including actions from other owners."""
        if shadow:
            return
        reason = str(action.meta.get("reason", ""))
        exact = proposal is not None and proposal.tool == action.tool and proposal.action_params() == action.params
        if not exact and proposal is not None and proposal.tool == action.tool:
            try:
                from gga.protocol import validate

                exact = (self._last_viewport is not None
                         and validate(proposal.tool, proposal.action_params(), *self._last_viewport) == action.params)
            except (ImportError, TypeError, ValueError):
                exact = False
        owned = (proposal is not None and reason == proposal.evidence
                 and exact
                 and action.tool != "skip" and not is_release_proposal(proposal)
                 and not action.meta.get("validated_fallback")
                 and (reason.startswith(VLM_POLICY_EVIDENCE) or reason.startswith("program:")))
        if (self._program is not None and self._program.active
                and action.tool != "skip" and not reason.startswith("program:")):
            # A caller outside Chimera may already have committed a replacement.
            # It now owns input; a delayed release must not erase its next action.
            self._program.revoke("ownership_changed_after_dispatch")
            self._retire_program_policy()
        self._control_metrics.dispatched(action, decision_id, frame, cadence, model_owned=owned,
                                         lease_frames=proposal.lease_frames if owned else 0,
                                         request_id=self._policy_request_id if owned else None)

    def note_compile_lifecycle(self, event: Mapping[str, Any]) -> None:
        self._control_metrics.worker_event(event)

    def _discard_deferred(self, reason: str, frame: int) -> None:
        pending, self._deferred_policy = self._deferred_policy, None
        if pending is not None:
            self._control_metrics.policy(pending.request_id, reason, frame, reason=reason)
            self._turn_counts["queue_policy_rejected:" + reason] += 1

    def _advance_deferred(self, stamp: FrameStamp) -> None:
        pending = self._deferred_policy
        if pending is None:
            return
        artifact = pending.compiled_policy
        if artifact is None or not artifact.is_current(stamp):
            self._discard_deferred("STALE_SCENE" if not pending.stamp.same_generation(stamp) else "STALE_OBS", stamp.frame)
            return
        status, reason = self._queue_context.evaluate(
            (pending.telemetry or {}).get("queue_context", {}), self._queue_snapshot,
        )
        if status == "wait":
            return
        self._deferred_policy = None
        if status == "reject":
            self._control_metrics.policy(pending.request_id, "QUEUE_REJECTED", stamp.frame, reason=reason)
            self._turn_counts["queue_policy_rejected:" + reason] += 1
            return
        self._accept_policy_result(pending, stamp, queue_ready=True)

    def control_recovery_signals(self, stamp: FrameStamp, cadence: int) -> tuple[bool, bool]:
        view = getattr(self, "_policy_availability_view", None)
        valid = (view is not None and view.stamp.same_generation(stamp)
                 and 0 <= stamp.frame - view.stamp.frame <= max(1, cadence)
                 and view.facts.get("gameplay_confirmed") == TriState.TRUE
                 and view.facts.get("scene_changed") == TriState.FALSE)
        return bool(valid), bool(valid and _verified_controls(view, through_frame=stamp.frame))

    def tick(
        self, obs: Any, ledger: Any, state: Any, ocr_result: Any, bootstrap: Any,
        small_bgr: Any, *, can_control: bool, track_frames: tuple = (),
        fallback: ActionProposal | None = None, allow_recovery: bool = True,
        compile_grant: CompileGrant | None = None,
        compile_event_sink: Callable[..., bool] | None = None,
        exploit_refresh_remaining: int | None = None,
    ) -> ActionProposal | None:
        if self._last_stamp is not None and self._last_stamp.episode_epoch != ledger.episode_epoch:
            self.reset_for_new_game()
        if self._effect_audit and isinstance(self.worker, AsyncCompilerWorker):
            for event in self.worker.poll_events(only_ungranted=True):
                self._control_metrics.worker_event(event)
        view = self.builder.build(obs, ledger, state, ocr_result, bootstrap, small_bgr,
                                  plan_failed=self._plan_failed, track_frames=track_frames)
        stamp = view.stamp
        self._document_epoch = ledger.epoch
        # These ephemeral values are refreshed before every exit from tick;
        # their stamp also prevents a previous episode from being counted.
        self._policy_availability_view = view
        self._policy_executable_stamp = None
        envelope = view.input_state.get("verified_controls", {})
        if self._first_verified_control_emitted_frame is None and isinstance(envelope, Mapping) and envelope.get("controls"):
            self._first_verified_control_emitted_frame = stamp.frame
        source_fps = float((obs.info or {}).get("fps", 20) or 20)
        fps = max(1.0, source_fps)
        if fps != 20.0:
            view = replace(view, metrics={**view.metrics, "fps": fps})
        self._last_viewport = view.viewport
        self._offered_card_signature = None
        self._offered_click = None
        self._offered_grid = None
        cancelled, self._restart_release = self._restart_release, None
        if self._last_stamp is not None and not self._last_stamp.same_generation(stamp):
            self._discard_deferred("STALE_SCENE", stamp.frame)
            self._policy_request_id = None
            self._revoke_program("scene_changed")
            self._reset_option("scene_changed")
            self._reset_learned_shadow()
            self._vlm_policy = None
            self._layout_fingerprint = None
            self._compile_layout = None
            self.worker.invalidate_epoch()
            self.router.discard_pending(new_scene=True)
            cancelled = self.macro.invalidate("scene_changed") or cancelled
            self._finish_pending_card(failure_mode="interrupted")
            self.bandit.discard_pending()
            self._card_backoff_until = 0
            self._plan_failed = False
            self._high_urgency = False
            self._skill_backoff.clear()
            if not self._awaiting_restart_gameplay:
                if self._grid_edges:
                    self._restart_grid_edges = self._grid_edges
                self._grid_edges = {}
            self._pending_grid = None
            if self._inbox.plan is not None:
                self._turn_counts["plan_drop:scene_changed"] += 1
                self._inbox.clear()
        self._last_stamp = stamp
        self._bandit_context = "+".join(sorted(view.capabilities)) or "unmapped"
        receipt = ledger.last_receipt
        if self._queue_context is not None:
            self._queue_snapshot = self._queue_context.observe(view, document_epoch=ledger.epoch, receipt=receipt)
        motion_context = {}
        if self._tracking is not None:
            if self._causal_tracking:
                # The generic motion detector's hero guess is not a causal
                # anchor. Only the discovery path's fresh, verified actor is.
                controls = _verified_controls(view)
                causal_anchor = any("action_hero_discovery" in row.get("provenance", ())
                                    for row in controls.values())
                anchor = next((target for target in view.targets if causal_anchor
                               and target.handle_id == "pixel_actor" and target.source_frame == stamp.frame
                               and target.is_current(stamp)), None)
                tracking = self._tracking.observe(view, small_bgr, document_epoch=ledger.epoch, hero_anchor=anchor)
            else:
                tracking = self._tracking.measure_camera(view, small_bgr, document_epoch=ledger.epoch)
            if tracking is not None:
                motion_context = tracking.to_wire()
                view = replace(view, input_state={**view.input_state, "advisory_tracking": motion_context})
                self._policy_availability_view = view
        if _verified_controls(view) and self._first_verified_control_frame is None:
            self._first_verified_control_frame = stamp.frame
        event_bundle = None
        if self._events is not None:
            self._events.observe(view, getattr(obs, "image", None), ledger,
                                 document_epoch=ledger.epoch, elapsed_s=getattr(obs, "elapsed_s", None),
                                 motion_context=motion_context)
            event_bundle = self._events.build(stamp, document_epoch=ledger.epoch)
        if self._coach is not None:
            self._coach.observe(view, document_epoch=ledger.epoch, receipt=receipt, event_bundle=event_bundle)
        if self._program_release is not None:
            return self._guard_proposal(view, state, self._take_program_release(), fps)
        if self._learned_worker is not None:
            self._observe_learned_shadow(view, ledger, small_bgr)
        progress = self.progress.observe(view, receipt, effect=self.builder.observed_effect, ocr_result=ocr_result)
        self._control_metrics.observe_view(view, ledger, progress, controls_verified=bool(_verified_controls(view)))
        if self._coach is not None:
            self._coach.observe_progress(view, progress, document_epoch=ledger.epoch)
        if self._ui_tracker is not None:
            view = self._observe_recovery(view, state, small_bgr, ledger, bootstrap, ocr_result, progress)
        self._observe_perception(view, state, small_bgr, ledger, source_fps, can_control=can_control)
        self._observe_clicks(stamp, progress)
        self._observe_grid(view, progress)
        self.bandit.observe(progress, stamp.frame)
        effects = frozenset(event.decision_id for event in progress if event.decision_id is not None and (
            event.channel == "effect_observed"
            or event.channel == "score_delta" and event.after > event.before
        ))
        if effects:
            self._turn_counts["action_effect"] += len(effects)
            view = replace(view, facts={**view.facts, "input_effect_seen": TriState.TRUE})
        may_act = can_control and view.facts["gameplay_confirmed"] == TriState.TRUE
        if self._option_enabled:
            harmed = (getattr(state, "death_suspected", False) or view.facts.get("harmed") == TriState.TRUE
                      or any(event.channel in {"health_delta", "lives_delta"} and event.after < event.before
                             for event in progress))
            paused = (not may_act or getattr(state, "paused", False) or view.facts.get("paused") == TriState.TRUE
                      or bool(view.input_state.get("modal_open") or view.input_state.get("awaiting_commit")))
            if self._option is not None and os.environ.get("GGC_DISABLE_CPG") == "1":
                self._cancel_option("policy_disabled")
            if self._option is not None and (view.facts.get("scene_changed") == TriState.TRUE or harmed or paused):
                self._advance_option(view, receipt, progress, harmed=harmed, paused=paused)
            if self._option_release is not None:
                return self._guard_proposal(view, state, self._take_option_release(), fps)
        if may_act and not state.respawn_suspected:
            self._awaiting_restart_gameplay = False
        if self._vlm_policy is not None and not self._vlm_policy.is_current(stamp):
            self._vlm_policy = None
        freshness = view.input_state.get("observation_freshness")
        fresh_source = (bool(freshness.get("source_advanced"))
                        and freshness.get("picture_source_frame") == stamp.frame
                        and freshness.get("observed_frame") == stamp.frame
                        if isinstance(freshness, Mapping) else not state.reused_picture)
        if (self._allow_vlm_policy and not self._heuristic and self._layout_fingerprint is None
                and (view.facts["gameplay_confirmed"] == TriState.TRUE or state.scene_cut)
                and state.picture_frame == stamp.frame and fresh_source):
            self._identify_layout(obs, view, state, small_bgr)
        completed = self.worker.poll_result(stamp)
        if self._queue_context is not None:
            self._advance_deferred(stamp)
        plan = None
        acquisition_deadline = None
        if completed is not None:
            self._control_metrics.completion(completed, stamp.frame)
            self._completions.append({
                "request_id": completed.request_id, "issued_frame": completed.stamp.frame,
                "request_kind": completed.request_kind,
                "observed_frame": stamp.frame, "status": completed.status, "schema_valid": completed.schema_valid,
                "output_schema": completed.output_schema,
                "ttft_ms": completed.ttft_ms, "total_ms": completed.total_ms,
                "output_tokens": completed.output_tokens, "gpu_s": completed.gpu_s,
                "input_tokens": completed.input_tokens, "visual_tokens": completed.visual_tokens,
                "crop_sizes": getattr(completed, "crop_sizes", ()),
                "visual_resolution_retried": getattr(completed, "visual_resolution_retried", False),
                "error_code": getattr(completed, "error_code", None),
                "error": completed.error,
                "telemetry": dict(completed.telemetry or {}),
            })
            accepted = self.router.mark_finished(completed.stamp, stamp, completed.gpu_s)
            if not accepted:
                self._turn_counts["plan_router_mismatch"] += 1
            if completed.output_schema == POLICY_SCHEMA_VERSION:
                self._accept_policy_result(completed, stamp)
            if self._compile_layout is not None and self._compile_layout[0] == completed.stamp:
                self._compile_layout = None
            if completed.plan is not None and (accepted or completed.stamp.same_generation(stamp)):
                if self._inbox.plan is not None:
                    self._turn_counts["plan_drop:superseded"] += 1
                self._inbox = _PlanInbox(
                    plan=completed.plan,
                    expires_at_frame=completed.expires_at_frame,
                    episode_epoch=stamp.episode_epoch,
                    scene_epoch=stamp.scene_epoch,
                    received_frame=stamp.frame,
                )
        has_queued_plan = (self._inbox.plan is not None or self._deferred_policy is not None) and may_act
        artifact = self._vlm_policy
        has_vlm_policy = artifact is not None and os.environ.get("GGC_DISABLE_CPG") != "1"
        reusable_vlm_policy = has_vlm_policy
        # An installed policy can lose its semantic targets between frames. Reuse the
        # executor's target resolution here without running the stateful executor.
        if (self._binding_requery_enabled and artifact is not None and has_vlm_policy
                and (self._program is None or not self._program.active)
                and any(binding.role in {"hero", "hazard", "reward"}
                        for binding in artifact.role_bindings.values())):
            reusable_vlm_policy = bool(resolve_semantic_entities(
                artifact.role_bindings, stamp, _tracked_role_targets(view, state, stamp), view.viewport, fps,
            ))
            if not reusable_vlm_policy:
                self._turn_counts["vlm_reuse_binding_unresolved"] += 1
        estimate, cost_kind = self.worker.estimate_cost()
        route = self.router.route(view, progress,
                                  has_valid_macro=(self.macro.active or self._option is not None
                                                   or has_queued_plan or reusable_vlm_policy),
                                  inflight=self.worker.inflight,
                                  measured_cost_by_kind=self.worker.costs_for(stamp.episode_epoch),
                                  cost_kind=cost_kind, estimated_next_gpu_s=estimate,
                                  compile_grant=compile_grant, exploit_refresh_remaining=exploit_refresh_remaining,
                                  hold_consult=stamp.frame < self._card_backoff_until, stalled=self.bandit.stalled)
        self._turn_counts[route.mode.lower()] += 1
        if route.urgency == "HIGH":
            # Do NOT wipe worker epoch or pending inbox on transient hazard reflex!
            self._high_urgency = True
            high_cancel = self.macro.invalidate("high_urgency")
            self._finish_pending_card(failure_mode="interrupted")
            if self._option is not None:
                self._cancel_option("high_urgency")
                return self._guard_proposal(view, state, self._take_option_release(), fps)
            if can_control:
                self._turn_counts["local_reflex"] += 1
                return self._guard_proposal(view, state, self._reflex(view), fps)
            if allow_recovery and view.input_state.get("modal_open") and bootstrap.bootstrap_uncertain:
                return self._guard_proposal(view, state, None, fps)
            if not can_preserve_inputs(view):
                return cancelled or high_cancel
            return None
        self._high_urgency = False

        if cancelled is not None and not can_preserve_inputs(view):
            return cancelled
        if (allow_recovery and self._ui_snapshot is not None and not bootstrap.active
                and (may_act or bootstrap.bootstrap_uncertain)):
            recovery = self._recovery_proposal(view, may_act)
            if recovery is not None:
                if self._option is not None:
                    self._cancel_option("ui_recovery")
                    return self._guard_proposal(view, state, self._take_option_release(), fps)
                self.macro.invalidate("ui_recovery")
                self._finish_pending_card(failure_mode="interrupted")
                return self._guard_proposal(view, state, recovery, fps)
        wants_compile = (self._local_backend is None and route.mode == "REQUEST_COMPILE"
                         and self._deferred_policy is None
                         and state.picture_frame == stamp.frame
                         and (not isinstance(freshness, Mapping) or fresh_source)
                         and (not reusable_vlm_policy or compile_grant is not None))
        if (wants_compile and self._is_vlm and self._last_compile_frame is not None
                and stamp.frame - self._last_compile_frame < self.compile_cooldown_frames):
            self._turn_counts["compile_cooldown_suppressed"] += 1
            wants_compile = False
        if wants_compile and not (self._is_vlm and state.scene_cut):
            progress_context = self.progress.recent()
            preferences = self.bandit.preferences(stamp.frame, context=self._bandit_context)
            priors = {}
            if self.skill_cards is not None:
                signature = self._signature(view, obs, bootstrap)
                priors = self.skill_cards.ranking_prior(signature)
            if priors:
                self._turn_counts["skill_card_reranks"] += 1
            ordered = tuple(sorted(SKILL_CATALOG, key=lambda skill: -(
                priors.get(skill, 0.) + preferences.get(skill, 0.)
            )))
            request_created_at = time.perf_counter()
            request = self.builder.request(obs, view, small_bgr, progress_context, allowed_skills=ordered,
                                           option_preferences=preferences, include_crops=not self._heuristic)
            if request is not None:
                request = replace(
                    request, document_epoch=ledger.epoch,
                    request_kind="coach" if self._memory_enabled or self._program_enabled else "compile",
                    temporal_evidence_enabled=self._temporal_enabled,
                    event_frames=event_bundle.request_frames() if event_bundle is not None else (),
                    event_evidence=event_bundle.metadata() if event_bundle is not None else {},
                    memory_enabled=self._memory_enabled,
                    coach_context=self._coach.snapshot(stamp, document_epoch=ledger.epoch) if self._coach else {},
                    program_enabled=self._program_enabled,
                    consult_effect_audit=self._effect_audit,
                    queue_context_enabled=self._queue_enabled, queue_context=self._queue_snapshot,
                    temporal_motion_enabled=self._temporal_motion,
                    typed_fact_memory_enabled=self._typed_facts,
                    causal_tracking_enabled=self._causal_tracking, motion_context=motion_context,
                )
            if request is not None and compile_grant is not None and compile_event_sink is not None:
                compile_event_sink(compile_grant.grant_id, request.request_id, "offered")
            accepted_offer = (request is not None and self.worker.offer(request, compile_grant=compile_grant))
            if request is not None:
                self._control_metrics.request(request, accepted_offer, created_at=request_created_at)
            if request is not None and compile_grant is not None and compile_event_sink is not None:
                compile_event_sink(compile_grant.grant_id, request.request_id,
                                   "accepted" if accepted_offer else "rejected", reason=None if accepted_offer else "worker_busy_or_stale")
            if accepted_offer:
                self._last_compile_frame = stamp.frame
                self._compile_layout = stamp, self._layout_fingerprint
                self.router.mark_dispatched(stamp.frame, grant_id=getattr(compile_grant, "grant_id", None))
                if route.reason in {"skill_stall", "exploit_refresh:stalled"}:
                    self.bandit.clear_stall()
                    self._turn_counts["stall_recompiles"] += 1
                    cancelled = self.macro.invalidate("skill_stall")
                    if cancelled is not None and not can_preserve_inputs(view):
                        return cancelled
        if not may_act:
            self._discard_deferred("CONTROL_UNAVAILABLE", stamp.frame)
            self._revoke_program("control_unavailable")
            if self._program_release is not None:
                return self._guard_proposal(view, state, self._take_program_release(), fps)
            cancelled = self.macro.invalidate("control_unavailable") if self.macro.active else None
            self._finish_pending_card(failure_mode="interrupted")
            return cancelled if not can_preserve_inputs(view) else None

        if self._deferred_policy is not None:
            self._turn_counts["queue_deferred_turns"] += 1
            hold = ActionProposal("skip", {}, 1, "queue_context:await_committed_tail", "queue_context")
            guarded = self._guard_proposal(view, state, hold, fps)
            if guarded is not hold:
                self._discard_deferred("QUEUE_GUARD_ABORT", stamp.frame)
            return guarded
        if (not has_vlm_policy and not has_queued_plan and not self.macro.active and self._option is None
                and route.urgency == "LOW" and self._keep_quiet_consult_queue(view)):
            self._turn_counts["quiet_consult_queue_preserved"] += 1
            return self._guard_proposal(view, state, ActionProposal("skip", {}, 1, "quiet_consult:preserve_queue"), fps)
        if self._program is not None and self._program.active:
            if os.environ.get("GGC_DISABLE_CPG") == "1" or state.respawn_suspected:
                self._revoke_program("policy_disabled_or_respawn")
                return self._guard_proposal(view, state, self._take_program_release(), fps)
            result = self._program.tick(view, ledger.epoch, receipt=receipt,
                                        elapsed_s=getattr(obs, "elapsed_s", None))
            if not self._program.active:
                self._retire_program_policy()
            if result.request_consult:
                self._plan_failed = True
            proposal = result.proposal
            if proposal is None and result.reason in {"await_receipt", "no_new_observation"}:
                proposal = ActionProposal("skip", {}, 1, f"program:{self._program.spec.program_hash}:hold", "program")
            if proposal is not None:
                guarded = self._guard_proposal(view, state, proposal, fps)
                if guarded is not proposal and self._program.active:
                    self._revoke_program("guard_rejected")
                    guarded = self._guard_proposal(view, state, self._take_program_release(), fps)
                self._turn_counts["program_proposed"] += 1
                return guarded

        if (self._option_enabled and not harmed and not paused and not self.macro.active
                and (self._cpg_enabled or has_vlm_policy) and os.environ.get("GGC_DISABLE_CPG") != "1"):
            option = self._step_cpg_policy(view, state, stamp, option_context=(receipt, progress))
            if option is not None:
                guarded = self._guard_proposal(view, state, option, fps)
                if guarded is not option and self._option is not None:
                    reason = getattr(guarded, "evidence", "")
                    self._cancel_option(reason if reason.startswith("lease_reject:") else "safety_shield")
                    guarded = self._guard_proposal(view, state, self._take_option_release(), fps)
                if guarded is not None:
                    self._turn_counts["proposals"] += 1
                return guarded

        if not self.macro.active and self._inbox.plan is not None:
            inbox_exp = self._inbox.expires_at_frame
            plan, why = self._inbox.take(stamp)
            if plan is None:
                self._turn_counts[f"plan_drop:{why}"] += 1
            else:
                acquisition_deadline = inbox_exp
        if (plan is None and self._local_backend is not None and not self.macro.active and route.urgency == "LOW"
                and view.facts["scene_changed"] == TriState.FALSE):
            allowed = tuple(skill for skill in SKILL_CATALOG if stamp.frame >= self._skill_backoff.get(skill, 0))
            request = self.builder.request(
                obs, view, small_bgr, self.progress.recent(), allowed_skills=allowed,
                option_preferences=self.bandit.preferences(stamp.frame, context=self._bandit_context),
                include_crops=False,
            )
            if request is not None:
                plan = self._local_backend.compile_action(request)
                self._turn_counts["local_action_plans" if plan is not None else "no_actionable_evidence"] += 1
                if self.bandit.stalled and plan is not None:
                    self.bandit.clear_stall()
                    self._turn_counts["stall_recompiles"] += 1
        if plan is not None and not self.macro.active:
            if getattr(plan.primary, "option_id", None) == "observe_scene":
                self._turn_counts["plan_observe"] += 1
            if self.macro.start(plan, view, expires_at_frame=acquisition_deadline):
                self._turn_counts["plans_started"] += 1
                self._plan_failed = False
            else:
                self._turn_counts["plans_abstained"] += 1
                self._plan_failed = True
        proposal = self.macro.tick(view, receipt, effect_decisions=effects)
        if self.macro.effect_outcome is not None and self.macro.effect_outcome[1]:
            self._turn_counts["effect_macro_completions"] += 1
        if self.macro.abstained_skill is not None:
            self._turn_counts["skill_abstentions"] += 1
            self._skill_backoff[self.macro.abstained_skill] = stamp.frame + 8
        if (proposal is None and not self.macro.active
                and (self._online_heuristic or (self._is_vlm and self._cpg_enabled))
                and view.facts.get("hazard_imminent") != TriState.TRUE):
            key = view.input_state.get("probe_key")
            if key:
                cadence = max(1, int(view.input_state["grid_frames"]))
                hold = max(1, min(3, cadence - 1))
                steps = [{"keys": [key], "duration_frames": hold}, {"keys": [], "duration_frames": 0}]
                proposal = ActionProposal("sequence", {"steps": steps}, hold, f"evidence_probe:{key}")
        if (proposal is None and not self.macro.active and (self._cpg_enabled or has_vlm_policy)
                and os.environ.get("GGC_DISABLE_CPG") != "1"):
            if may_act and has_vlm_policy and os.environ.get("GGC_VLM_BRIEF_CONTROLS") == "1":
                view = self._live_policy_view(view, state, small_bgr, str((obs.info or {}).get("controls", ""))[:1024])
            proposal = self._step_cpg_policy(view, state, stamp)
        if proposal is None and not self.macro.active:
            proposal = fallback
        proposal = self._guard_proposal(view, state, proposal, fps)
        self._policy_availability_view = view
        if self.skill_cards is not None:
            outcome = self.macro.effect_outcome
            if outcome is not None and self._pending_card is not None and outcome[0] == self._pending_card[0]:
                self._finish_pending_card(effect=outcome[1])
            elif self._pending_card is not None and not self.macro.active:
                self._finish_pending_card(failure_mode="interrupted")
            if self.macro.abstained_skill is not None:
                signature = self._signature(view, obs, bootstrap)
                self.skill_cards.record(SkillOutcome(signature, self.macro.abstained_skill, abstained=True))
                frames = self.skill_cards.failure_backoff(signature, self.macro.abstained_skill)
                if frames:
                    self._card_backoff_until = max(self._card_backoff_until, stamp.frame + frames + self.router.cooldown_frames)
                    self._turn_counts["skill_card_backoffs"] += 1
            if proposal is not None and proposal.skill_id and proposal.tool in {"click", "sequence", "scroll"}:
                self._offered_card_signature = self._signature(view, obs, bootstrap)
        if proposal is not None:
            self._turn_counts["proposals"] += 1
        if self.macro.last_reason.startswith("invalidated:") and proposal is not None:
            self._plan_failed = True
        return proposal

    def _keep_quiet_consult_queue(self, view: FrameView) -> bool:
        """Keep a short existing tail without replacing the coach's input context."""
        return (
            self._queue_context is not None and self.worker.inflight and self._last_compile_frame is not None
            and 0 <= view.stamp.frame - self._last_compile_frame < 40
            and view.facts.get("gameplay_confirmed") == TriState.TRUE
            and view.facts.get("animation_active") == TriState.FALSE
            and view.facts.get("scene_changed") == TriState.FALSE
            and view.facts.get("hazard_imminent") == TriState.FALSE
            and not (view.input_state.get("modal_open") or view.input_state.get("awaiting_commit"))
            and can_preserve_inputs(view)
        )

    def recovery_ocr_min_frame(self, ledger: Any, menu_generation: int, frame: int, cadence: int) -> int | None:
        handoff = self._ui_handoff
        if (
            handoff is not None
            and handoff.escape.generation == (ledger.episode_epoch, ledger.epoch, menu_generation)
            and handoff.ready_frame <= frame <= handoff.ready_frame + _UI_HANDOFF_WINDOW_GRIDS * cadence
        ):
            return max(handoff.ready_frame, frame - cadence)
        return None

    def take_recovery_handoff(self) -> dict[str, Any] | None:
        handoff, self._ui_handoff_confirmation = self._ui_handoff_confirmation, None
        return handoff

    def _observe_recovery(self, view: FrameView, state: Any, picture: np.ndarray | None,
                          ledger: Any, bootstrap: Any, ocr_result: Any, progress: tuple) -> FrameView:
        stamp = view.stamp
        menu_generation = getattr(bootstrap, "menu_generation", None)
        if type(menu_generation) is not int:
            self._reset_recovery()
            return view
        generation = (ledger.episode_epoch, ledger.epoch, menu_generation)
        tracker = self._ui_tracker
        if self._ui_generation is not None and self._ui_generation != generation:
            self._reset_recovery()
            tracker.on_restart()
        self._ui_generation = generation

        receipt = ledger.last_receipt
        pending, self._ui_receipt = self._ui_receipt, None
        target_frame = receipt.get("target_frame")
        if (receipt.get("dropped") or receipt.get("ok") is False or (
                receipt.get("matched") is True and receipt.get("matched_tool") not in (None, "skip")
                and type(target_frame) is int and target_frame < stamp.frame)):
            self._ui_effect = None
            self._ui_handoff = None
        if pending is not None and pending.generation == generation:
            if (receipt.get("matched") is True and receipt.get("ok") is True and not receipt.get("dropped")
                    and receipt.get("next_grid_hit") is True and receipt.get("source_frame") == pending.frame
                    and receipt.get("matched_decision_id") == pending.decision and receipt.get("matched_tool") == pending.tool
                    and type(target_frame) is int and pending.frame < target_frame <= stamp.frame):
                ready_frame = target_frame + (2 if pending.tool == "click" else 1)
                self._ui_effect = ready_frame, pending.evidence
                if (bootstrap.bootstrap_uncertain and self._ui_snapshot is not None
                        and self._ui_snapshot.frame == pending.frame and tracker._gray is not None):
                    self._ui_handoff = _UIHandoff(
                        pending, target_frame, ready_frame, self._ui_snapshot, tracker._gray, tracker._viewport,
                    )

        previous, self._ui_snapshot = self._ui_snapshot, None
        freshness = view.input_state.get("observation_freshness", {})
        if (state.picture_frame != stamp.frame or picture is None or not picture.size
                or freshness.get("source_advanced", not state.reused_picture) is not True):
            self._quiet_launch_grids = 0
            self._previous_ui_hero = None
            return view
        score_changed = any(event.channel in {"score_delta", "best_score_delta"} for event in progress)
        hero = next((target for target in view.targets if target.kind == "hero" and target.conf >= .75), None)
        old_hero, self._previous_ui_hero = self._previous_ui_hero, hero
        hero_moved = bool(hero and old_hero and old_hero.is_current(stamp) and hero.handle_id == old_hero.handle_id
                          and max(abs(hero.cx - old_hero.cx), abs(hero.cy - old_hero.cy)) >= .008)
        cadence = view.input_state["grid_frames"]
        if self._ui_handoff is not None and stamp.frame > self._ui_handoff.ready_frame + _UI_HANDOFF_WINDOW_GRIDS * cadence:
            self._ui_handoff = None
        ready_frame, action_taken = self._ui_effect or (stamp.frame, _UI_NO_EXECUTION)
        defer_feedback = stamp.frame < ready_frame
        # A grid picture is drawn before its input takes effect. Retain the offer until a post-input picture.
        # The tracker treats None as implicit execution and otherwise settles its pending offer on observe().
        reserved = tracker._pending if defer_feedback else None
        if defer_feedback:
            tracker._pending = None
        else:
            self._ui_effect = None
        try:
            snapshot = tracker.observe(
                stamp.frame, picture, action_taken=action_taken if ready_frame <= stamp.frame <= ready_frame + 2 * cadence
                else _UI_NO_EXECUTION, score_changed=score_changed, hero_moved=hero_moved,
                ocr_targets=tuple(target for target in view.targets if target.kind in {"ocr_text", "ocr_button"}),
                # A static board can look like a title canvas after bootstrap has confirmed play.
                allow_title=bootstrap.active or bootstrap.bootstrap_uncertain,
            )
        finally:
            if defer_feedback:
                tracker._pending = reserved
        self._ui_snapshot = snapshot
        if bootstrap.bootstrap_uncertain:
            self._confirm_recovery_picture(state, ledger, menu_generation, stamp.frame, cadence, ocr_result)
            self._confirm_live_gameplay(snapshot, state, menu_generation, stamp.frame, ocr_result)
            if not (state.death_suspected or state.respawn_suspected):
                self._confirm_static_gameplay(snapshot, view, bootstrap, cadence, ocr_result)
            else:
                self._static_hud.clear()
                self._static_board_text = None
        else:
            self._uncertain_live_grids = 0
            self._static_hud.clear()
            self._static_board_text = None

        effect_frame = next_grid_frame(view)
        targets = ()
        blocking_ui = (snapshot.is_blocking_ui and snapshot.confidence >= .8
                       and snapshot.state in _MODALS | {"title_or_menu"})
        if (effect_frame is not None and snapshot.is_blocking_ui and snapshot.confidence >= .8
                and snapshot.state in _MODALS | {"title_or_menu"}):
            height, width = picture.shape[:2]
            targets = tuple(
                TargetHandle(f"ui_state:{c.candidate_id}", "ui_region", c.kind,
                             *c.norm_xy, c.bbox[2] / width, c.bbox[3] / height, c.score, effect_frame,
                             stamp.scene_epoch, stamp.episode_epoch, source_frame=stamp.frame)
                for c in snapshot.candidates if c.kind in _UI_CONTROLS and c.score >= .75
            )
        if targets:
            self._turn_counts["ui_modal_frames"] += 1

        quiet = (not targets and not score_changed and not hero_moved and previous is not None
                 and not snapshot.is_blocking_ui and snapshot.static_streak >= 1
                 and state.motion_ratio <= .012 and 0 < stamp.frame - previous.frame <= 2 * cadence
                 and view.facts["gameplay_confirmed"] == TriState.TRUE and view.facts["scene_changed"] == TriState.FALSE
                 and view.facts["hazard_imminent"] != TriState.TRUE)
        self._quiet_launch_grids = min(3, self._quiet_launch_grids + 1) if quiet else 0
        ready_keys, launch_target = (), None
        no_keyboard = view.input_state.get("brief_no_keyboard", False)
        if self._quiet_launch_grids == 3 and effect_frame is not None:
            keys = list(view.input_state.get("brief_launch_keys", ()))
            for target in view.targets:
                if (target.kind in {"ocr_text", "ocr_button"} and target.conf >= .8
                        and target.source_frame == stamp.frame):
                    keys.extend(launch_keys(target.label))
            ready_keys = () if no_keyboard else tuple(dict.fromkeys(keys))
            launch_target = next((target for target in clickable_targets(view, effect_frame=effect_frame)
                                  if target.kind == "ocr_button" and target.conf >= .8
                                  and _LAUNCH_LABEL.fullmatch(target.label)), None)
        if not (blocking_ui or targets or ready_keys or launch_target):
            return view
        return replace(view, targets=(*view.targets, *targets), input_state={
            **view.input_state, "modal_open": blocking_ui,
            "awaiting_commit": bool(ready_keys or launch_target or any(t.label in _COMMIT_CONTROLS for t in targets)),
            "ui_escape_keys": () if no_keyboard else tuple(dict.fromkeys((*snapshot.resume_keys, *_UI_KEYS))),
            "launch_probe_keys": ready_keys,
            "launch_probe_target": launch_target.handle_id if launch_target else None,
        })

    def _confirm_recovery_picture(self, state: Any, ledger: Any, menu_generation: int, frame: int,
                                  cadence: int, ocr_result: Any) -> None:
        """Require more than animation or a successful input receipt to leave bootstrap."""
        minimum = self.recovery_ocr_min_frame(ledger, menu_generation, frame, cadence)
        handoff, snapshot = self._ui_handoff, self._ui_snapshot
        freshness = getattr(state, "freshness", None)
        source_current = (freshness.is_current(frame, ledger.episode_epoch, ledger.epoch)
                          if freshness is not None else state.picture_frame == frame and not state.reused_picture)
        if minimum is None or handoff is None or snapshot.is_blocking_ui or ocr_result is None or (
                not source_current or state.scene_cut or state.death_suspected or state.respawn_suspected):
            return
        source = ocr_result.stamp
        if (source.episode_epoch != ledger.episode_epoch or source.menu_epoch != menu_generation
                or not minimum <= source.source_frame <= frame):
            return
        boxes = ocr_result.boxes[:48]
        if _submenu_visible(boxes) or _dialogue_controls(boxes)[0] or any(
                box.conf >= .65 and (
                    TERMINAL_UI.search(box.text.lower())
                    or _UI_HANDOFF_MENU_LABEL.fullmatch(box.text.strip().rstrip("!."))
                ) for box in boxes):
            return
        hud = NumericHUDTracker._locate(boxes, source.source_frame)
        if not (hud.keys() - {"best_score_delta"}) or any(
                hud[name].value <= 0 for name in ("health_delta", "lives_delta") if name in hud):
            return

        tracker = self._ui_tracker
        gray = tracker._gray
        if (tracker._viewport != handoff.viewport or gray.shape != handoff.gray.shape
                or float(np.mean(np.abs(gray - handoff.gray) >= 16)) < .04):
            return
        # An attract loop can animate outside its persistent start controls.
        # Check the old controls even when the current tracker calls the picture gameplay.
        h, w = gray.shape
        old_h, old_w = handoff.viewport
        for candidate in handoff.layout.candidates:
            x, y, width, height = candidate.bbox
            left, top = x * w / old_w, y * h / old_h
            right, bottom = (x + width) * w / old_w, (y + height) * h / old_h
            if any(abs(rect.left - left) <= w * .025 and abs(rect.right - right) <= w * .025
                   and abs(rect.top - top) <= h * .025 and abs(rect.bottom - bottom) <= h * .025
                   for rect in tracker._rects):
                return
        self._ui_handoff = None
        self._ui_handoff_confirmation = {
            "frame": frame, "menu_gen": menu_generation, "state": "CONFIRMED",
            "reason": "verified_recovery_handoff", "issued_frame": handoff.escape.frame,
            "applied_frame": handoff.applied_frame, "ocr_src_frame": source.source_frame,
            "gameplay_signal": "recovery_hud",
        }
        self._turn_counts["ui_recovery_handoff_confirmed"] += 1

    def _confirm_live_gameplay(self, snapshot: Any, state: Any, menu_generation: int, frame: int,
                               ocr_result: Any) -> None:
        """End an uncertain bootstrap whose picture has stayed live, non-blocking gameplay.

        The bootstrap hands off as uncertain when it cannot verify the start transition. A UI
        escape receipt confirms a menu exit, but a game that already plays shows no menu to
        escape, so the agent would observe forever. Require consecutive fresh grids that the UI
        tracker reads as live gameplay, and no terminal, menu, dialogue or submenu text in OCR.
        """
        if self._ui_handoff_confirmation is not None:
            return
        live = (snapshot.state == "gameplay" and not snapshot.is_blocking_ui and snapshot.confidence >= .86
                and not (state.reused_picture or state.scene_cut or state.death_suspected
                         or state.respawn_suspected))
        if live and ocr_result is not None:
            boxes = tuple(ocr_result.boxes[:48])
            if any(box.conf >= .65 and (
                    TERMINAL_UI.search(box.text.lower())
                    or _UI_HANDOFF_MENU_LABEL.fullmatch(box.text.strip().rstrip("!."))
            ) for box in boxes) or _submenu_visible(boxes) or _dialogue_controls(boxes)[0]:
                live = False
        self._uncertain_live_grids = self._uncertain_live_grids + 1 if live else 0
        if self._uncertain_live_grids < _LIVE_HANDOFF_GRIDS:
            return
        self._uncertain_live_grids = 0
        self._ui_handoff = None
        source = getattr(ocr_result, "stamp", None)
        self._ui_handoff_confirmation = {
            "frame": frame, "menu_gen": menu_generation, "state": "CONFIRMED",
            "reason": "live_gameplay_handoff", "issued_frame": frame, "applied_frame": frame,
            "ocr_src_frame": getattr(source, "source_frame", None), "gameplay_signal": "ui_tracker_live",
        }
        self._turn_counts["ui_live_gameplay_handoffs"] += 1

    def _confirm_static_gameplay(self, snapshot: Any, view: FrameView, bootstrap: Any,
                                 cadence: int, ocr_result: Any) -> None:
        """Complete a witnessed opening after two fresh HUD samples of a quiet board."""
        if self._ui_handoff_confirmation is not None:
            return
        trace = getattr(bootstrap, "handoff_trace", ())
        opening = trace[-1] if trace else {}
        frame = view.stamp.frame
        issued, applied = opening.get("issued_frame"), opening.get("applied_frame")
        transition = opening.get("frame")
        if (opening.get("reason") != "unverified_scene_change"
                or opening.get("menu_gen") != bootstrap.menu_generation
                or opening.get("control_exit") is not True
                or any(opening.get(flag) for flag in ("menu_visible", "seen_menu_after_apply",
                                                      "centered_submenu", "dialogue_continuation"))
                or not all(type(value) is int for value in (issued, applied, transition))
                or not issued < applied <= transition <= frame <= transition + 20 * cadence
                or snapshot.is_blocking_ui or snapshot.state not in {"unknown", "gameplay"}
                or view.facts.get("scene_changed") != TriState.FALSE
                or view.input_state.get("observation_freshness", {}).get("source_advanced") is not True):
            self._static_hud.clear()
            self._static_board_text = None
            return
        if ocr_result is None:
            return
        source = ocr_result.stamp
        if (source.episode_epoch != view.stamp.episode_epoch or source.menu_epoch != bootstrap.menu_generation
                or not max(applied + 1, frame - 8 * cadence) <= source.source_frame <= frame):
            return
        boxes = ocr_result.boxes[:48]
        hud = NumericHUDTracker._locate(boxes, source.source_frame)
        if (_submenu_visible(boxes) or _dialogue_controls(boxes)[0]
                or any(box.conf >= .65 and (TERMINAL_UI.search(box.text.lower())
                       or _UI_HANDOFF_MENU_LABEL.fullmatch(box.text.strip().rstrip("!."))) for box in boxes)
                or any(hud[name].value <= 0 for name in ("health_delta", "lives_delta") if name in hud)):
            self._static_hud.clear()
            self._static_board_text = None
            return
        corroborated = any(
            0 < reading.frame - prior.frame <= 8 * cadence and reading.same_region(prior)
            for name, reading in hud.items() if name != "best_score_delta"
            and (prior := self._static_hud.get(name)) is not None
        )
        self._static_hud = hud
        # Some boards expose a turn control or step count instead of numeric score HUD.
        board_text = tuple((box.text.strip().casefold(), box.cx, box.cy) for box in boxes
                           if box.conf >= .82 and re.fullmatch(
                               r"(?:end\s+turn|(?:steps?|moves?)\s*[:=]?\s*\d+)",
                               box.text.strip(), re.I))
        prior = self._static_board_text
        self._static_board_text = (source.source_frame, board_text)
        same_board_text = (prior is not None and 0 < source.source_frame - prior[0] <= 8 * cadence
                           and any(label == previous and abs(x - ox) < .03 and abs(y - oy) < .03
                                   for label, x, y in board_text for previous, ox, oy in prior[1]))
        if not (corroborated or same_board_text):
            return
        self._ui_handoff = None
        self._ui_handoff_confirmation = {
            "frame": frame, "menu_gen": bootstrap.menu_generation, "state": "CONFIRMED",
            "reason": "static_gameplay_handoff", "issued_frame": issued, "applied_frame": applied,
            "ocr_src_frame": source.source_frame, "gameplay_signal": "repeated_post_opening_hud",
        }
        self._turn_counts["ui_static_gameplay_handoffs"] += 1

    @staticmethod
    def _recovery_click(view: FrameView, target: TargetHandle, evidence: str, skill: str) -> ActionProposal:
        width, height = view.viewport
        return ActionProposal("click", {"x": min(width - 1, round(target.cx * width)),
                                        "y": min(height - 1, round(target.cy * height)), "button": "left"},
                              2, evidence, skill)

    @staticmethod
    def _recovery_pulse(key: str, evidence: str, skill: str) -> ActionProposal:
        return ActionProposal("sequence", {"steps": [{"keys": [key], "duration_frames": 1},
                                                     {"keys": [], "duration_frames": 0}]}, 1, evidence, skill)

    def _recovery_proposal(self, view: FrameView, gameplay: bool) -> ActionProposal | None:
        frame, inputs = view.stamp.frame, view.input_state
        if (self._ui_tracker is None or self._ui_snapshot is None or frame < self._recovery_available_frame
                or view.facts["hazard_imminent"] == TriState.TRUE or view.facts["scene_changed"] != TriState.FALSE):
            return None
        if inputs.get("modal_open"):
            snapshot = self._ui_snapshot
            if snapshot.static_streak < 1 or (gameplay and snapshot.state not in _MODALS):
                return None
            offer = self._ui_tracker.propose_escape(snapshot, allowed_keys=inputs["ui_escape_keys"])
            if offer is None:
                return None
            if offer.tool == "mouse_click":
                handle = f"ui_state:{offer.evidence.rsplit(':', 1)[-1]}"
                target = next((t for t in view.targets if t.handle_id == handle), None)
                if target is None:
                    return None
                proposal = self._recovery_click(view, target, offer.evidence, "ui_escape")
            else:
                proposal = self._recovery_pulse(offer.params["key"], offer.evidence, "ui_escape")
            self._turn_counts["ui_escape_proposed"] += 1
            return proposal
        if gameplay and frame >= self._launch_available_frame:
            if keys := inputs.get("launch_probe_keys"):
                return self._recovery_pulse(keys[0], f"launch_probe:{keys[0]}", "launch_probe")
            target = next((t for t in view.targets if t.handle_id == inputs.get("launch_probe_target")), None)
            if target is not None:
                return self._recovery_click(view, target, f"launch_probe:{target.handle_id}", "launch_probe")
        return None

    def _identify_layout(self, obs: Any, view: FrameView, state: Any, small_bgr: Any) -> None:
        # Freeze the perception fingerprint at layout entry so animated frames do not
        # turn a single scene into a stream of cache keys.
        visual_hash = getattr(state, "scene_hash", "")
        if not visual_hash or visual_hash in {"0000000000000000", "ffffffffffffffff"}:
            if not getattr(obs, "image", None) and (small_bgr is None or not small_bgr.size):
                return
            visual_hash = self.builder._stamp_hash(obs, small_bgr)
        fingerprint = view.viewport, visual_hash
        spec = self._vlm_policy_cache.get(fingerprint)
        if spec is not None or view.facts["gameplay_confirmed"] == TriState.TRUE:
            self._layout_fingerprint = fingerprint
        if spec is not None:
            self._vlm_policy_cache.move_to_end(fingerprint)
            bindings = self._vlm_role_cache.get(fingerprint, {})
            if fingerprint in self._vlm_role_cache:
                self._vlm_role_cache.move_to_end(fingerprint)
            self._mount_vlm_policy(CompiledPolicyArtifact(spec, view.stamp, bindings))
            self._turn_counts["vlm_policy_cache_hits"] += 1

    def _mount_vlm_policy(self, artifact: CompiledPolicyArtifact, *, request_id: str | None = None) -> None:
        self._vlm_policy = artifact
        self._policy_request_id = request_id
        self._turn_counts["vlm_policy_v2_mounted"] += 1

    def _accept_policy_result(self, result: CompileResult, stamp: FrameStamp, *, queue_ready: bool = False) -> None:
        artifact = result.compiled_policy
        if result.status != "ready" or not result.schema_valid or artifact is None or not artifact.is_current(stamp):
            self._turn_counts["vlm_policy_v2_rejected"] += 1
            rejection = ("STALE_SCENE" if not result.stamp.same_generation(stamp)
                         else "STALE_OBS" if result.status == "expired" or artifact is not None and not artifact.is_current(stamp)
                         else "POLICY_REJECTED")
            self._control_metrics.policy(result.request_id, rejection, stamp.frame, reason=result.status)
            return
        if not self._allow_vlm_policy:
            self._control_metrics.policy(result.request_id, "POLICY_DISABLED", stamp.frame, reason="policy_disabled")
            return
        if self._queue_context is not None and not queue_ready:
            status, reason = self._queue_context.evaluate(
                (result.telemetry or {}).get("queue_context", {}), self._queue_snapshot,
            )
            if status == "reject":
                self._control_metrics.policy(result.request_id, "QUEUE_REJECTED", stamp.frame, reason=reason)
                self._turn_counts["queue_policy_rejected:" + reason] += 1
                return
            if status == "wait":
                self._discard_deferred("SUPERSEDED_DEFERRED", stamp.frame)
                self._deferred_policy = result
                self._control_metrics.policy(result.request_id, "QUEUE_DEFERRED", stamp.frame, reason=reason)
                return
        program = artifact.spec.params.get("program_v1")
        if program is not None:
            source_doc = (result.telemetry or {}).get("document_epoch")
            if (self._program is None or source_doc != self._document_epoch
                    or not self._program.install(program, artifact.stamp, stamp, self._document_epoch,
                                                 result.request_id, source_document_epoch=source_doc)):
                self._turn_counts["program_install_rejected"] += 1
                self._control_metrics.policy(result.request_id, "PROGRAM_REJECTED", stamp.frame, reason="stale_or_invalid_program")
                return
            self._turn_counts["program_mounted"] += 1
            self.macro.invalidate("program_installed")
            self._reset_option("program_installed")
            self._option_release = None
            self._inbox.clear()
            self._program.require_handoff_release()
            self._finish_pending_card(failure_mode="interrupted")
        elif self._program is not None and self._program.active:
            self._revoke_program("policy_replaced")
        self._is_vlm = self._cpg_enabled = True
        self._mount_vlm_policy(artifact, request_id=result.request_id)
        self._control_metrics.policy(result.request_id, "POLICY_ACCEPTED", stamp.frame)
        if self._compile_layout is not None and self._compile_layout[0] == artifact.stamp:
            fingerprint = self._compile_layout[1]
            if fingerprint is not None and program is None:
                self._vlm_policy_cache[fingerprint] = artifact.spec
                self._vlm_policy_cache.move_to_end(fingerprint)
                self._vlm_role_cache[fingerprint] = artifact.role_bindings
                self._vlm_role_cache.move_to_end(fingerprint)
                while len(self._vlm_policy_cache) > _LAYOUT_CACHE_SIZE:
                    expired, _ = self._vlm_policy_cache.popitem(last=False)
                    self._vlm_role_cache.pop(expired, None)

    def _observe_clicks(self, stamp: FrameStamp, progress: tuple) -> None:
        generation = stamp.episode_epoch, stamp.scene_epoch
        if generation != self._click_generation:
            self._click_generation = generation
            self._click_trials.clear()
            self._pending_clicks.clear()
        for event in progress:
            pending = self._pending_clicks.get(event.decision_id)
            if pending is None or event.channel not in {"effect_observed", "score_delta"}:
                continue
            trial = self._click_trials[pending.target]
            if event.channel == "score_delta":
                trial.score_gain += event.after - event.before
                pending.effect |= event.after > event.before
            else:
                pending.effect = True
        for decision, pending in tuple(self._pending_clicks.items()):
            if stamp.frame >= pending.deadline:
                trial = self._click_trials[pending.target]
                if pending.effect:
                    trial.failures = 0
                else:
                    trial.failures += 1
                    trial.cooldown_until = stamp.frame + (4 << min(4, trial.failures))
                del self._pending_clicks[decision]

    @staticmethod
    def _grid_position(view: FrameView, grid: Mapping, *, require_fresh: bool = False) -> _GridPosition | None:
        actor = next((
            t for t in view.targets if t.kind == "hero" and t.is_current(view.stamp)
            and (not require_fresh or t.source_frame == view.stamp.frame)
        ), None)
        if actor is None:
            return None
        # The extractor confirms available directions but does not emit cell IDs.
        # Use the screen position to recognize revisited nodes in this scene.
        observed_node = round(actor.cx * 64) + 65 * round(actor.cy * 64)
        return _GridPosition(grid.get("node", observed_node), actor.cx, actor.cy)

    def _remember_grid_edge(self, node: int, direction: str, destination: int | None) -> None:
        if direction not in GRID_KEYS:
            return
        if (direction not in self._grid_edges.get(node, {})
                and sum(map(len, self._grid_edges.values())) >= _MAX_GRID_EDGES):
            del self._grid_edges[next(iter(self._grid_edges))]
        edges = self._grid_edges.setdefault(node, {})
        if destination is not None or direction not in edges:
            edges[direction] = destination

    def _observe_grid(self, view: FrameView, progress: tuple) -> None:
        move = self._pending_grid
        if move is None:
            return
        move.accepted |= any(event.decision_id == move.decision_id and event.channel == "action_accepted"
                             for event in progress)
        grid = current_record(view.input_state.get("grid_evidence"), "grid_evidence", view.stamp)
        destination = self._grid_position(view, grid, require_fresh=True) if move.accepted and grid else None
        if destination is not None and destination.node != move.origin.node:
            dx, dy = destination.x - move.origin.x, destination.y - move.origin.y
            forward, lateral = {
                "left": (-dx, dy), "right": (dx, dy), "up": (-dy, dx), "down": (dy, dx),
            }[move.direction]
            if forward >= .012 and abs(lateral) <= .5 * forward:
                self._remember_grid_edge(move.origin.node, move.direction, destination.node)
                self._pending_grid = None
                return
        if view.stamp.frame >= move.deadline:
            settled_pos = self._grid_position(view, grid) if move.accepted and grid else None
            if (move.accepted and settled_pos is not None and settled_pos.node == move.origin.node
                    and view.facts.get("animation_active") == TriState.FALSE):
                self._remember_grid_edge(move.origin.node, move.direction, move.origin.node)
            self._pending_grid = None

    def _reject_cpg_lease(self, reason: str) -> None:
        self._turn_counts["cpg_lease_rejected"] += 1
        self._turn_counts[f"lease_reject:{reason}"] += 1

    @staticmethod
    def _shield_veto_reason(guarded: ActionProposal | None) -> str:
        if guarded is None:
            return "none"
        evidence = guarded.evidence
        if evidence.startswith("safety_shield:"):
            parts = evidence.split(":")
            return parts[1] if len(parts) >= 2 and parts[1] else "unknown"
        return "rewritten"

    def _observe_perception(
        self, view: FrameView, state: Any, small_bgr: Any, ledger: Any, source_fps: float, *, can_control: bool,
    ) -> None:
        perception = self._perception
        if perception is None:
            return
        fresh = (state.picture_frame == view.stamp.frame and not state.reused_picture
                 and isinstance(small_bgr, np.ndarray) and small_bgr.dtype == np.uint8
                 and (small_bgr.ndim == 2 or (small_bgr.ndim == 3 and small_bgr.shape[2] in (3, 4)))
                 and min(small_bgr.shape[:2]) >= 3)
        picture = small_bgr if fresh else None
        perception.observe_flow(view, picture, source_fps)
        ui = self._ui_snapshot
        gameplay = (view.facts["gameplay_confirmed"] == TriState.TRUE
                    and not state.respawn_suspected and not view.input_state.get("modal_open")
                    and not (ui is not None and ui.frame == view.stamp.frame and ui.is_blocking_ui and ui.confidence >= .8))
        perception.observe_visual(
            view, state, picture, ledger, gameplay=gameplay, active=can_control and self._perception_mode == "active",
        )

    def guard_fallback(
        self, obs: Any, ledger: Any, state: Any, ocr_result: Any, bootstrap: Any,
        small_bgr: Any, proposal: ActionProposal,
    ) -> ActionProposal | None:
        """Check a fallback without running the compiler or its planning workers."""
        self.interrupt_macro("orchestrator_rule_shield_only")
        view = self.builder.build(obs, ledger, state, ocr_result, bootstrap, small_bgr)
        source_fps = float((obs.info or {}).get("fps", 20) or 20)
        self._observe_perception(view, state, small_bgr, ledger, source_fps, can_control=True)
        return self._guard_proposal(view, state, self._take_program_release() or proposal, max(1.0, source_fps))

    def interrupt_macro(self, reason: str) -> None:
        self._revoke_program(reason)
        if self.macro.active:
            self.macro.invalidate(reason)
            self._finish_pending_card(failure_mode="interrupted")

    def _guard_proposal(
        self, view: FrameView, state: Any, proposal: ActionProposal | None, fps: float,
    ) -> ActionProposal | None:
        # The canonical empty-input replacement is safe without current visual
        # or control witnesses. All other program outputs use the same shield,
        # lease compilation, witnesses and final official validation as policies.
        if proposal is not None and is_release_proposal(proposal):
            return proposal
        controls = _verified_controls(view)
        if controls and self._first_verified_control_frame is None:
            self._first_verified_control_frame = view.stamp.frame
        if (proposal is not None and proposal.evidence.startswith(VLM_POLICY_EVIDENCE)
                and "brief_controls" in view.input_state and os.environ.get("GGC_VLM_BRIEF_CONTROLS") == "1"):
            controls = _live_policy_controls(view, controls)
        guarded = SafetyShield.filter(view, state, proposal, controls, fps=fps)
        if guarded is not proposal:
            self._turn_counts["safety_shield_interventions"] += 1
            self._turn_counts[f"shield_veto:{self._shield_veto_reason(guarded)}"] += 1
            if self.macro.active:
                self.macro.invalidate("safety_shield")
                self._finish_pending_card(failure_mode="interrupted")
        if guarded is None:
            return None
        if guarded.tool == "skip" and not can_preserve_inputs(view):
            self._turn_counts["safety_shield_interventions"] += 1
            self._turn_counts["shield_veto:unsafe_running_program"] += 1
            return release_inputs("safety_shield:unsafe_running_program")
        if guarded.tool in {"skip", "wait"}:
            return guarded

        cpg = guarded.evidence.startswith("cpg:")
        target = click_target(view, guarded)
        if ((view.input_state.get("modal_open") and guarded.tool in {"click", "drag"}
             and guarded.skill_id != "ui_escape")
                or (target is not None and target.handle_id == view.input_state.get("launch_probe_target")
                    and guarded.skill_id != "launch_probe")):
            return SafetyShield.safe_fallback(view, "ui_recovery_cooldown")
        trial = self._click_trials.get(target.handle_id) if target is not None else None
        if trial is not None and view.stamp.frame < trial.cooldown_until:
            if self.macro.active:
                self.macro.invalidate("click_cooldown")
            return SafetyShield.safe_fallback(view, "click_cooldown")
        effect_frame = next_grid_frame(view)
        reason = None
        if effect_frame is None:
            reason = "invalid_grid_cadence"
        elif guarded.tool not in {"sequence", "click", "scroll", "drag"}:
            reason = "unsupported_tool"
        else:
            timing = program_timing(view, guarded.tool, guarded.action_params(), effect_frame)
            if timing is None:
                reason = "unsafe_or_invalid_program"
            else:
                lease, target_frame = timing
                if lease > guarded.lease_frames:
                    reason = "duration_exceeded"
                else:
                    reason = _execution_witness_reason(view, guarded, target, target_frame)
        if reason is not None:
            if cpg:
                self._reject_cpg_lease(reason)
            if self.macro.active:
                self.macro.invalidate(f"lease_reject:{reason}")
            return SafetyShield.safe_fallback(view, f"lease_reject:{reason}")
        if target is not None:
            self._offered_click = guarded, target.handle_id, max(8, 2 * int(view.input_state["grid_frames"]))
        if cpg and guarded.skill_id == "grid":
            grid = current_record(view.input_state.get("grid_evidence"), "grid_evidence", view.stamp)
            keys = tuple(key for step in guarded.params.get("steps", ()) for key in step.get("keys", ()))
            origin = self._grid_position(view, grid) if grid else None
            if origin is not None and len(keys) == 1:
                for direction in GRID_KEYS:
                    if controls.get(f"move_{direction}", {}).get("key") == keys[0]:
                        self._offered_grid = guarded, origin, direction
                        break
        return guarded

    @staticmethod
    def _live_policy_view(view: FrameView, state: Any, picture: np.ndarray | None, brief: str) -> FrameView:
        if view.input_state.get("modal_open") or view.input_state.get("awaiting_commit"):
            return view
        view = replace(view, input_state={**view.input_state, "brief_controls": brief})
        effect = next_grid_frame(view)
        source_current = view.input_state.get("observation_freshness", {}).get(
            "source_advanced", not state.reused_picture,
        )
        if (effect is None or "mouse" not in view.capabilities or view.facts.get("hazard_imminent") == TriState.TRUE
                or view.facts.get("scene_changed") != TriState.FALSE or state.picture_frame != view.stamp.frame
                or not source_current or state.respawn_suspected or clickable_targets(view, effect_frame=effect)):
            return view
        candidates = playfield_click_candidates(view, picture, effect)
        return replace(view, targets=(*view.targets, *candidates)) if candidates else view

    def _reset_option(self, reason: str) -> None:
        self._cancel_option(reason)
        self._option_source = None
        self._option_attempted.clear()

    def _cancel_option(self, reason: str) -> None:
        if self._option is not None:
            self._option_counts["option_aborts"] += 1
            self._option_abort_reasons[reason] += 1
            self._option_release = reason
        self._option = self._option_dispatch = self._option_deadline = None
        self._option_queue.clear()

    def _take_option_release(self) -> ActionProposal:
        reason, self._option_release = self._option_release, None
        return release_inputs(f"option_abort:{reason}")

    def _start_option(self, view: FrameView) -> None:
        from .option_executor import OptionExecutor, OptionPlanV1, PointerTransaction, resolve_selector

        stamp = view.stamp
        artifact = self._vlm_policy
        if artifact is not None and artifact.is_current(stamp):
            spec, installed, deadline = artifact.spec, artifact.stamp.frame, artifact.expires_at_frame
        elif (self._active_policy is not None and self._policy_generation == (stamp.episode_epoch, stamp.scene_epoch)
              and self._policy_installed_frame <= stamp.frame < self._policy_installed_frame + self._active_policy.ttl_frames):
            spec, installed = self._active_policy, self._policy_installed_frame
            deadline = installed + spec.ttl_frames
        else:
            spec, installed, deadline = None, -1, None
        plan = spec.option_plan_v1 if spec is not None else None
        if isinstance(plan, OptionPlanV1):
            source = self._option_source
            if source is None or source[0] is not spec or source[1] != installed:
                self._option_source = spec, installed
                self._option_queue = deque(plan.options)
            if self._option_queue:
                self._option = OptionExecutor(self._option_queue.popleft())
                self._option_deadline = deadline
            return

        selected = self._policy_executor.select_option(view, self._game_memory)
        if selected is None:
            return
        if isinstance(selected, PointerTransaction):
            source = resolve_selector(selected.source_selector, view)
            target = resolve_selector(selected.target_selector, view)
            if isinstance(source, TriState) or isinstance(target, TriState):
                return
            signature = ("pointer_transaction", source.handle_id, target.handle_id)
            executor = selected
        else:
            signature = (selected,)
            executor = OptionExecutor(selected)
        if signature not in self._option_attempted:
            self._option_attempted.add(signature)
            self._option = executor

    @staticmethod
    def _option_observation(view: FrameView, receipt: Mapping[str, Any], progress: tuple, dispatch: _OptionDispatch):
        from .option_executor import EffectObservation, ExecutionReceipt

        stamp = view.stamp
        output = dispatch.output
        start, end = output.planned_start_frame, output.planned_end_frame
        if stamp.frame <= dispatch.source.frame:
            return None, None
        bad = bool(receipt.get("dropped") or receipt.get("replaced") or receipt.get("ok") is False)
        if not dispatch.accepted:
            # GGA acknowledges program placement at the next grid. Its program
            # shows the actual release edge before that edge is observed.
            program = view.input_state.get("program")
            active_end = max((step["end_frame"] for step in program or ()
                              if step.get("keys") or step.get("buttons")), default=None)
            bad |= not (
                dispatch.decision_id is not None and stamp.frame == start
                and receipt.get("matched") is True and receipt.get("ok") is True
                and receipt.get("next_grid_hit") is True and receipt.get("matched_tool") == "sequence"
                and receipt.get("source_frame") == dispatch.source.frame
                and receipt.get("matched_decision_id") == dispatch.decision_id
                and receipt.get("target_frame") == start and active_end == end
            )
            dispatch.accepted = not bad
        else:
            bad |= receipt.get("matched") is True and receipt.get("matched_tool") not in {"skip", None}
        if bad:
            return ExecutionReceipt(output.action_id, start, end, ok=False), None
        if stamp.frame < end:
            return None, None
        if not all(view.input_state.get(key) == () and view.input_state.get(f"{key}_known", True) is True
                   for key in ("keys", "buttons", "program")):
            return ExecutionReceipt(output.action_id, start, end, ok=False), None

        kind = dispatch.effect_kind
        if dispatch.effect_handle is not None:
            # These handles come from current visible selection/placement evidence.
            # A receipt alone can only establish that pointer inputs ran.
            current = view.input_state.get(f"{kind}_target_handle")
            freshness = view.input_state.get("observation_freshness", {})
            observed = (current == dispatch.effect_handle != dispatch.previous_handle
                        and freshness.get("source_advanced", True))
        else:
            observed = any(event.decision_id == dispatch.decision_id and end <= event.frame_window[1] <= stamp.frame
                           and (event.channel == "effect_observed"
                                or event.channel == "score_delta" and event.after > event.before)
                           for event in progress)
        effect = EffectObservation(output.action_id, kind, stamp) if observed else None
        return ExecutionReceipt(output.action_id, start, end, committed=kind == "committed" and observed), effect

    def _advance_option(self, view: FrameView, receipt: Mapping[str, Any], progress: tuple, *,
                        harmed: bool = False, paused: bool = False) -> ActionProposal | None:
        from .option_executor import PointerTransaction, resolve_selector

        # The harness can expose an idle watchdog tail after the explicit
        # release. Keep all active and future edges for the exact guard check.
        program = view.input_state.get("program")
        if isinstance(program, tuple) and all(
            step["end_frame"] <= view.stamp.frame
            or not (step.get("keys") or step.get("buttons")) and step["start_frame"] <= view.stamp.frame
            for step in program
        ):
            view = replace(view, input_state={**view.input_state, "program": ()})
        executor = self._option
        if self._option_deadline is not None and view.stamp.frame >= self._option_deadline and not (harmed or paused):
            self._cancel_option("policy_expired")
            return None
        dispatch = self._option_dispatch
        ack, effect = self._option_observation(view, receipt, progress, dispatch) if dispatch else (None, None)
        output = executor.advance(view, ack, effect, harmed=harmed, paused=paused)
        if output.termination_reason:
            if output.termination_reason == "completed":
                self._option_counts["option_completions"] += 1
                self._option = self._option_dispatch = self._option_deadline = None
                return ActionProposal("skip", {}, 1, "option_completed")
            self._cancel_option(output.termination_reason)
            return None
        if (self._option_deadline is not None and output.planned_end_frame is not None
                and output.planned_end_frame >= self._option_deadline):
            self._cancel_option("policy_expired")
            return None
        if output.proposal is None:
            return ActionProposal("skip", {}, 1, "option_await_observation")
        if isinstance(executor, PointerTransaction):
            selecting = output.stage == "wait_selected"
            selector = executor.source_selector if selecting else executor.target_selector
            target = resolve_selector(selector, view)
            kind = "selected" if selecting else "committed"
            self._option_dispatch = _OptionDispatch(
                output, view.stamp, kind, target.handle_id, view.input_state.get(f"{kind}_target_handle"),
            )
        else:
            self._option_dispatch = _OptionDispatch(output, view.stamp, output.active_option.required_effect)
        return output.proposal

    def _reset_learned_shadow(self) -> None:
        if self._learned_offer is not None and self._learned_offer != self._learned_prediction:
            self._note_stale_shadow(self._learned_offer)
        self._learned_previous = self._learned_offer = self._learned_prediction = None
        self._learned_risk = None
        self._learned_reset_pending = self._learned_worker is not None
        self._try_reset_learned_worker()

    def _try_reset_learned_worker(self) -> bool:
        if not self._learned_reset_pending:
            return True
        worker = self._learned_worker
        # The worker's Condition is reentrant. If P0 cannot enter it
        # immediately, keep polling and offering fenced until a reset succeeds.
        if not worker._ready.acquire(blocking=False):
            return False
        try:
            worker.reset()
            self._learned_reset_pending = False
            return True
        finally:
            worker._ready.release()

    def _note_stale_shadow(self, stamp: FrameStamp) -> None:
        if stamp != self._learned_stale_stamp:
            self._learned_stale_stamp = stamp
            self._learned_counts["learned_shadow_stale_drops"] += 1

    def _observe_learned_shadow(self, view: FrameView, ledger: Any, picture: np.ndarray | None) -> None:
        from .learned_evidence import ACTION_DIM, ACTION_KEYS

        if not self._try_reset_learned_worker():
            return
        stamp, worker = view.stamp, self._learned_worker
        # Let this consumer see aged results so they are counted before discard.
        pred = worker.poll_latest(stamp, max_age_frames=max(12, stamp.frame))
        if pred is not None and pred.stamp != self._learned_prediction:
            if not pred.stamp.same_generation(stamp) or not 0 <= stamp.frame - pred.stamp.frame <= 12:
                self._note_stale_shadow(pred.stamp)
            elif self._learned_prediction is None or pred.stamp.frame > self._learned_prediction.frame:
                self._learned_prediction = pred.stamp
                self._learned_risk = float(pred.risk_score)
                self._learned_counts["learned_shadow_predictions"] += 1
        freshness = view.input_state.get("observation_freshness", {})
        if (not isinstance(picture, np.ndarray) or picture.ndim != 3 or picture.shape[2] != 3
                or not freshness.get("source_advanced", True)
                or self._learned_offer is not None and stamp.frame <= self._learned_offer.frame):
            return
        height, width = worker._model.input_hw
        stride = max(1, math.ceil(picture.shape[0] / height), math.ceil(picture.shape[1] / width))
        rgb = picture[::stride, ::stride, ::-1].copy()
        previous = self._learned_previous
        prev_rgb = (previous[1] if previous is not None and previous[0].same_generation(stamp)
                    and previous[1].shape == rgb.shape else None)
        boxes = np.asarray([
            (target.cx - target.w / 2, target.cy - target.h / 2, target.w, target.h,
             target.vx or 0., target.vy or 0.)
            for target in view.targets[:min(32, worker._max_candidates)] if target.is_current(stamp)
        ], dtype=np.float32)
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        action[-4:-2] = -1
        exposure = ledger.pre_input(stamp.frame)
        if exposure.keys_known and exposure.buttons_known:
            action[:len(ACTION_KEYS)] = [key in exposure.keys for key in ACTION_KEYS]
            action[-2:] = bool(exposure.buttons), 1
            if exposure.pointer_known and exposure.pointer is not None:
                action[-4:-2] = np.asarray(exposure.pointer) / view.viewport
        if worker.offer_observation(stamp, prev_rgb, rgb, boxes, action):
            self._learned_previous = stamp, rgb
            self._learned_offer = stamp
            self._learned_counts["learned_shadow_offers"] += 1

    def _step_cpg_policy(
        self, view: FrameView, state: Any, stamp: FrameStamp, *,
        option_context: tuple[Mapping[str, Any], tuple] | None = None,
    ) -> ActionProposal | None:
        """Offer a CPG action for the shared safety and lease checks."""
        if option_context is not None and self._option_enabled:
            freshness = view.input_state.get("observation_freshness", {})
            if self._option is None and view.facts.get("scene_changed") == TriState.FALSE and (
                view.facts.get("animation_active") == TriState.FALSE
                and view.facts.get("hazard_imminent") == TriState.FALSE
                and freshness.get("source_advanced", True)
                and can_preserve_inputs(view)
            ):
                self._start_option(view)
            proposal = self._advance_option(view, *option_context) if self._option is not None else None
            return self._take_option_release() if self._option_release is not None else proposal
        w, h = view.viewport
        cadence = max(1, int(view.input_state.get("grid_frames", 4) or 4))
        fps = view.metrics.get("fps", 20.0)
        contacts = collect_contact_tracks(state, view.viewport)
        tracked_hero = None
        if contacts.hero_xy is not None:
            hero_xy = contacts.hero_xy
            hero_vel = contacts.hero_velocity / fps
        else:
            tracked_hero = next(
                (target for target in view.targets if target.kind == "hero" and target.is_current(stamp)), None,
            )
            if tracked_hero is None:
                hero_xy = np.zeros(2)
                hero_vel = contacts.hero_velocity / fps
            else:
                hero_xy = np.array([tracked_hero.cx * w, tracked_hero.cy * h], dtype=float)
                hero_vel = np.array(_target_frame_velocity(tracked_hero, w, h, fps), dtype=float)
        threats = contacts.threats.copy()
        threats[:, 2:4] /= fps
        threat_handles = {f"track_{eid}" for eid in contacts.threat_ids}
        rewards = np.array([
            (target.cx * w, target.cy * h, target.conf)
            for target in view.targets if target.kind == "pickup" and target.is_current(stamp)
            and target.handle_id not in threat_handles
        ], dtype=float).reshape(-1, 3)
        mouse_allowed = "mouse" in view.capabilities
        modal_open = view.input_state.get("modal_open", False)
        artifact = self._vlm_policy
        vlm_active = artifact is not None and artifact.is_current(stamp)
        live_exploration = (vlm_active and "brief_controls" in view.input_state
                            and os.environ.get("GGC_VLM_BRIEF_CONTROLS") == "1")
        static_targets = []
        effect_frame = next_grid_frame(view)
        if (mouse_allowed or modal_open) and effect_frame is not None:
            for tgt in clickable_targets(view, effect_frame=effect_frame, allow_playfield=live_exploration):
                if modal_open and not tgt.handle_id.startswith("ui_state:"):
                    continue
                trial = self._click_trials.get(tgt.handle_id)
                static_targets.append({
                    "id": tgt.handle_id,
                    "x": min(w - 1, tgt.cx * w),
                    "y": min(h - 1, tgt.cy * h),
                    "w": tgt.w * w,
                    "h": tgt.h * h,
                    "clickable": True,
                    "contrast": tgt.conf,
                    "cost": 1.0,
                    "delta_score": trial.score_gain / trial.samples if trial and trial.samples else 0.0,
                    "samples": trial.samples if trial else 0,
                    "cooldown_until": trial.cooldown_until if trial else 0,
                    "track_trials": True,
                    "playfield": tgt.kind == "playfield_region",
                    "commit": tgt.label in _COMMIT_CONTROLS or tgt.handle_id == view.input_state.get("launch_probe_target"),
                })
        if static_targets and static_targets[0]["playfield"]:
            static_targets.sort(key=lambda target: (target["cooldown_until"] > stamp.frame, target["samples"]))
        verified_controls = _verified_controls(view)
        if verified_controls and self._first_verified_control_frame is None:
            self._first_verified_control_frame = stamp.frame
        if live_exploration:
            verified_controls = _live_policy_controls(view, verified_controls)
        if not verified_controls and not static_targets:
            return None
        alerts = getattr(state, "ttc_alerts", ()) or ()
        min_ttc_frames = min((float(a[1]) * fps for a in alerts), default=float("inf"))
        scene_hash_hex = getattr(state, "scene_hash", "") or "0"
        try:
            scene_hash_int = int(scene_hash_hex, 16)
        except (TypeError, ValueError):
            scene_hash_int = 0
        grid = current_record(view.input_state.get("grid_evidence"), "grid_evidence", stamp)
        position = self._grid_position(view, grid) if grid else None
        grid_hash = grid.get("node", position.node if position is not None else scene_hash_int)
        grid_dirs = grid.get("neighbors")
        if not isinstance(grid_dirs, Mapping):
            known_edges = self._grid_edges.get(grid_hash, {})
            grid_dirs = {direction: known_edges.get(direction) for direction in grid.get("directions", ())}
        grid_adjacency = grid.get("adjacency")
        if grid_dirs:
            for direction, dest in grid_dirs.items():
                self._remember_grid_edge(grid_hash, direction, dest)
        recent_scores = [ev for ev in self.progress.recent(4) if ev.channel == "score_delta"]
        hud_slope = 0.0
        if recent_scores:
            last_ev = recent_scores[-1]
            span = max(1, last_ev.frame_window[1] - last_ev.frame_window[0])
            hud_slope = (last_ev.after - last_ev.before) / span
        if vlm_active and artifact.role_bindings:
            # Role labels may move semantic targets. They never enter verified_controls.
            hero_xy, hero_vel, threats, rewards = _apply_semantic_roles(
                artifact.role_bindings, view, state, stamp, fps, hero_xy, hero_vel, threats, rewards,
                hero_locked=contacts.hero_xy is not None or tracked_hero is not None,
            )
        policy_facts = view.facts if mouse_allowed else {**view.facts, "mouse_capable": TriState.FALSE}
        ws = PolicyWorldState(
            frame=stamp.frame,
            cadence=float(cadence),
            viewport_wh=(w, h),
            hero_xy=hero_xy,
            hero_vel=hero_vel,
            verified_controls=verified_controls,
            threats=threats,
            rewards=rewards,
            static_targets=tuple(static_targets[:16]),
            hud_slope=hud_slope,
            min_ttc_frames=min_ttc_frames,
            modal_open=modal_open,
            awaiting_commit=view.input_state.get("awaiting_commit", False),
            grid_hash=grid_hash,
            grid_valid_dirs=grid_dirs,
            grid_adjacency=grid_adjacency if isinstance(grid_adjacency, Mapping) else self._grid_edges,
            scene_hash=stamp.scene_epoch,
            facts=policy_facts,
            allow_live_exploration=live_exploration,
        )
        if vlm_active:
            spec = artifact.spec
            evidence_prefix = VLM_POLICY_EVIDENCE
        else:
            generation = stamp.episode_epoch, stamp.scene_epoch
            if (self._active_policy is None or self._policy_generation != generation
                    or stamp.frame - self._policy_installed_frame >= self._active_policy.ttl_frames
                    or modal_open != (self._active_policy.model_class == "ui_stack")
                    or (not modal_open and bool(grid_dirs) and self._active_policy.model_class != "grid")
                    or (not modal_open and bool(verified_controls) and self._active_policy.model_class == "turn_based"
                        and not mouse_allowed)):
                self._active_policy = compile_heuristic_policy(ws)
                self._policy_installed_frame = stamp.frame
                self._policy_generation = generation
                self._turn_counts["cpg_compiles"] += 1
            spec = self._active_policy
            evidence_prefix = "cpg:"
        decision = self._policy_executor.step(ws, spec)
        if decision is not None and decision.executor_kind == "grid" and self._pending_grid is not None:
            return ActionProposal("skip", {}, 1, "grid:await_observation")
        if decision is None or decision.tool == "skip":
            return None
        if decision.tool in {"click", "drag"} and not (mouse_allowed or modal_open):
            return None
        lease = min(max(4, cadence), max(1, sum(
            step.get("duration_frames", 0) for step in decision.params.get("steps", ())
        ))) if decision.tool == "sequence" else (4 if decision.tool == "drag" else 3)
        self._turn_counts["policy_engine_proposals"] += 1
        return ActionProposal(
            decision.tool,
            decision.params,
            lease,
            f"{evidence_prefix}{decision.executor_kind}:{decision.reason}",
            skill_id=decision.executor_kind,
        )

    def orchestrator_refresh_signals(
        self, frame: int, episode_epoch: int,
    ) -> dict[str, bool]:
        """Report compiler policy expiry, scene transition, and stall signals for EXPLOIT refresh."""
        artifact = self._vlm_policy
        last = self._last_stamp
        current_scene = (
            last.scene_epoch
            if (last is not None and last.episode_epoch == episode_epoch)
            else (artifact.stamp.scene_epoch if artifact is not None else 0)
        )
        stamp = FrameStamp(episode_epoch, current_scene, frame)
        expired_active = artifact is not None and not artifact.is_current(stamp)
        missing_after_mount = (
            artifact is None
            and self._turn_counts["vlm_policy_v2_mounted"] > 0
            and not self.worker.inflight
        )
        scene_shift = (
            artifact is not None
            and artifact.stamp.episode_epoch == episode_epoch
            and artifact.stamp.scene_epoch != current_scene
        )
        return {
            "policy_expired": bool(expired_active or missing_after_mount),
            "scene_shift": bool(scene_shift),
            "stalled": bool(self.bandit.stalled),
            "harmed": any(ev.channel in {"health_delta", "lives_delta"} and ev.after < ev.before
                          and 0 <= frame - ev.frame_window[1] <= 8 for ev in self.progress.recent(16)),
        }

    def active_vlm_policy_mount(self, fps: float) -> PolicyAvailability | None:
        """Expose source expiry and evidence-backed executability, never mount-time TTL."""
        artifact = self._vlm_policy
        stamp = self._last_stamp
        if artifact is None or stamp is None:
            return None
        view = getattr(self, "_policy_availability_view", None)
        current = view is not None and view.stamp == stamp and artifact.is_current(stamp)
        roles_resolved = not artifact.role_bindings
        if current and artifact.role_bindings:
            roles_resolved = any(
                binding.is_active(stamp) and any(
                    target.is_current(stamp)
                    and (target.handle_id in {binding.mark_id, binding.handle_id} or target.label == binding.mark_id)
                    for target in view.targets
                ) for binding in artifact.role_bindings.values()
            )
        executable = (current and roles_resolved and getattr(self, "_policy_executable_stamp", None) == stamp
                      and os.environ.get("GGC_DISABLE_CPG") != "1")
        return PolicyAvailability(artifact.stamp, artifact.expires_at_frame, roles_resolved,
                                  bool(executable), stamp, int(self._turn_counts["vlm_policy_v2_mounted"]))

    def record_action(self, proposal: ActionProposal, action: Any, decision_id: int, *, shadow: bool) -> None:
        cpg = proposal.evidence.startswith("cpg:")
        selected = action.meta.get("reason", proposal.evidence) == proposal.evidence
        exact = (proposal.tool == action.tool and proposal.action_params() == action.params
                 and not action.meta.get("validated_fallback"))
        if selected and not exact and not action.meta.get("validated_fallback") and proposal.tool == action.tool:
            try:
                from gga.protocol import validate

                if self._last_viewport is not None:
                    exact = validate(proposal.tool, proposal.action_params(), *self._last_viewport) == action.params
            except (ImportError, TypeError, ValueError):
                pass
        if shadow:
            self._turn_counts["shadow_only_proposals"] += 1
            self._turn_counts["shadow_agreements"] += int(exact)
            return
        if proposal.evidence.startswith("program:") and self._program is not None:
            dispatched = self._program.mark_dispatched(
                proposal, decision_id, accepted_exact=exact and selected, dispatched_params=action.params,
            )
            if dispatched:
                self._turn_counts["program_dispatched"] += 1
                self._turn_counts["proposals_dispatched"] += 1
                if proposal.tool != "skip" and not is_release_proposal(proposal):
                    self._turn_counts["vlm_policy_v2_dispatched"] += 1
                    self._policy_executable_stamp = self._last_stamp
        dispatch = self._option_dispatch
        if dispatch is not None and dispatch.output.proposal is proposal and dispatch.decision_id is None:
            if exact and selected:
                dispatch.decision_id = decision_id
                self._option_counts["option_steps_dispatched"] += 1
                self._turn_counts["proposals_dispatched"] += 1
                artifact = self._vlm_policy
                source = self._option_source
                if (artifact is not None and source is not None and artifact.spec is source[0]
                        and artifact.stamp.frame == source[1]):
                    self._turn_counts["vlm_policy_v2_dispatched"] += 1
                    self._policy_executable_stamp = dispatch.source
            else:
                self._cancel_option("action_rejected")
        if exact and selected and self._last_stamp is not None:
            source = self._last_stamp.frame
            if proposal.skill_id == "ui_escape":
                self._turn_counts["ui_escape_dispatched"] += 1
                if self._ui_generation is not None:
                    self._ui_receipt = _UIEscapeReceipt(
                        decision_id, source, proposal.tool, proposal.evidence, self._ui_generation,
                    )
                self._ui_handoff = None
                self._recovery_available_frame = source + 8
            elif proposal.skill_id == "launch_probe":
                self._turn_counts["launch_probe_dispatched"] += 1
                self._launch_available_frame = source + 120
        if cpg and selected:
            if exact:
                self._turn_counts["cpg_dispatched"] += 1
                self._turn_counts["proposals_dispatched"] += 1
                if proposal.evidence.startswith(VLM_POLICY_EVIDENCE):
                    self._turn_counts["vlm_policy_v2_dispatched"] += 1
                    self._policy_executable_stamp = self._last_stamp
                actionable = proposal.tool in {"click", "drag", "scroll", "press_key", "hold_keys", "key_down"}
                if proposal.tool == "sequence":
                    actionable = any((step.get("keys") or step.get("buttons"))
                                     and int(step.get("duration_frames", 0)) > 0
                                     for step in proposal.params.get("steps", ()))
                if self._last_stamp is not None:
                    self.bandit.record_action(decision_id, proposal.skill_id or "cpg", self._last_stamp.frame,
                                              option_id="cpg", context=self._bandit_context, actionable=bool(actionable))
                if self._offered_grid is not None and self._last_stamp is not None:
                    offered, origin, direction = self._offered_grid
                    if offered is proposal:
                        self._pending_grid = _GridMove(origin, direction, decision_id, self._last_stamp.frame + 12)
                        self._offered_grid = None
            else:
                self._reject_cpg_lease("protocol_validation")
        if exact and selected and self._offered_click is not None and self._last_stamp is not None:
            offered, target, window = self._offered_click
            if offered is proposal:
                trial = self._click_trials.setdefault(target, _ClickTrial())
                trial.samples += 1
                trial.cooldown_until = self._last_stamp.frame + window
                self._pending_clicks[decision_id] = _ClickOutcome(target, trial.cooldown_until)
                self._offered_click = None
        if exact and proposal.evidence.startswith("evidence_probe:") and self._last_stamp is not None:
            key = proposal.evidence.removeprefix("evidence_probe:")
            self.builder.evidence.note_probe(key, self._last_stamp.frame)
            self._turn_counts["evidence_probes"] += 1
        elif exact and self.macro.mark_dispatched(proposal, decision_id):
            self._turn_counts["proposals_dispatched"] += 1
            if proposal.tool in {"click", "sequence", "scroll"} and self._last_stamp is not None:
                self.bandit.record_action(decision_id, proposal.skill_id, self._last_stamp.frame,
                                          option_id=self.macro.option_id, context=self._bandit_context)
            if self._offered_card_signature is not None:
                self._finish_pending_card(failure_mode="interrupted")
                self._pending_card = decision_id, proposal.skill_id, self._offered_card_signature

    def stats(self) -> dict[str, Any]:
        worker_stats = self.worker.stats()
        evidence_stats = self.builder.evidence.reject_stats() if self.builder.evidence is not None else {}
        discovery_stats = self.builder.evidence.hero_discovery_stats() if self.builder.evidence is not None else {
            "hero_discovery_mode": "off", "hero_discovery_transitions": 0,
            "hero_discovery_heroes_promoted": 0, "hero_discovery_controls_promoted": 0,
        }
        perception_counts = self._perception.counts if self._perception is not None else {}
        option_stats = ({
            **{key: self._option_counts[key] for key in ("option_steps_dispatched", "option_completions", "option_aborts")},
            "option_abort_reasons": dict(self._option_abort_reasons),
        } if self._option_enabled else {})
        learned_stats = ({
            **{key: self._learned_counts[key] for key in (
                "learned_shadow_offers", "learned_shadow_predictions", "learned_shadow_stale_drops",
            )},
            "learned_shadow_last_risk": self._learned_risk,
        } if self._learned_shadow_enabled else {})
        return {**worker_stats, **self._turn_counts, **evidence_stats, **discovery_stats, **option_stats, **learned_stats,
                **{name: perception_counts.get(name, 0) for name in _PERCEPTION_COUNTERS},
                "v11_perception_mode": self._perception_mode,
                **{name: self._turn_counts[name] for name in _RECOVERY_COUNTERS},
                "vlm_subprocess_enabled": worker_stats.get("vlm_subprocess_enabled", False),
                "vlm_subprocess_restarts": worker_stats.get("vlm_subprocess_restarts", 0),
                "vlm_subprocess_drops": worker_stats.get("vlm_subprocess_drops", 0),
                "cross_restart_controls_inherited": self._turn_counts["cross_restart_controls_inherited"],
                "vlm_policy_v2_mounted": self._turn_counts["vlm_policy_v2_mounted"],
                "vlm_policy_v2_dispatched": self._turn_counts["vlm_policy_v2_dispatched"],
                "vlm_policy_v2_rejected": (self._turn_counts["vlm_policy_v2_rejected"]
                                           + worker_stats["discarded_policy_v2_results"]),
                "vlm_policy_cache_hits": self._turn_counts["vlm_policy_cache_hits"],
                "compile_cooldown_suppressed": self._turn_counts["compile_cooldown_suppressed"],
                "consults": self.router.consult_count, "macro_aborts": self.macro.abort_count,
                "macro_completions": self.macro.complete_count, "bandit_shadow_stalled": self.bandit.shadow_stalled,
                "first_verified_control_frame": self._first_verified_control_frame,
                "first_verified_control_emitted_frame": self._first_verified_control_emitted_frame,
                "recent_completions": list(self._completions),
                "router_rejections": self.router.rejection_counts(),
                "router_cost_by_kind": dict(self.router.cost_by_kind),
                "effective_budget": dict(self._effective_budget),
                "r18_features": {"control_recovery": self._control_recovery,
                                 "temporal_evidence": self._temporal_enabled,
                                 "episode_memory": self._memory_enabled,
                                 "program_runtime": self._program_enabled},
                "r19_features": {"consult_effect_audit": self._effect_audit, "queue_context": self._queue_enabled,
                                 "temporal_motion": self._temporal_motion, "typed_fact_memory": self._typed_facts,
                                 "causal_tracking": self._causal_tracking},
                "tracking_stats": self._tracking.stats() if self._tracking is not None else {},
                "queue_deferred_turns": self._turn_counts["queue_deferred_turns"],
                "queue_policy_reject_reasons": {key.split(":", 1)[1]: value for key, value in self._turn_counts.items()
                                                if key.startswith("queue_policy_rejected:")},
                "control_metrics": self._control_metrics.stats(),
                "event_evidence_stats": self._events.stats() if self._events is not None else {},
                "coach_context_stats": self._coach.stats() if self._coach is not None else {},
                "program_runtime_stats": self._program.stats() if self._program is not None else {},
                "program_mounted": self._turn_counts["program_mounted"],
                "program_proposed": self._turn_counts["program_proposed"],
                "program_dispatched": self._turn_counts["program_dispatched"],
                "program_install_rejected": self._turn_counts["program_install_rejected"],
                "policy_availability": (
                    {"source": {"episode_epoch": available.source.episode_epoch,
                                "scene_epoch": available.source.scene_epoch, "frame": available.source.frame},
                     "expiry": available.expiry, "roles_resolved": available.roles_resolved,
                     "executable": available.executable, "available": available.available}
                    if (available := self.active_vlm_policy_mount(20.0)) is not None else None)}


class RuleEvidenceController:
    """Direct evidence-guided rule arm with the same input safety checks and no compiler."""

    def __init__(self) -> None:
        self.builder = FrameViewBuilder(legacy_controls=True)
        self.skills = SkillExecutor(require_online_evidence=True)
        self.progress = ProgressLedger()
        self._counts: Counter[str] = Counter()

    def reset_episode(self) -> None:
        self.builder.reset()
        self.progress.reset()
        self._counts.clear()

    def finish_episode(self) -> None:
        self.builder.reset()
        self.progress.reset()

    def close(self) -> None:
        pass

    def record_action(self, proposal, action, decision_id, *, shadow) -> None:
        if not shadow and proposal.tool == action.tool and proposal.action_params() == action.params:
            self._counts["proposals_dispatched"] += 1

    def tick(self, obs, ledger, state, ocr_result, bootstrap, small_bgr, *, can_control, track_frames=()):
        view = self.builder.build(obs, ledger, state, ocr_result, bootstrap, small_bgr, track_frames=track_frames)
        events = self.progress.observe(view, ledger.last_receipt, effect=self.builder.observed_effect, ocr_result=ocr_result)
        self._counts["action_effect"] += sum(event.channel == "effect_observed" for event in events)
        if not can_control or view.facts["gameplay_confirmed"] != TriState.TRUE or view.facts["hazard_imminent"] != TriState.FALSE:
            return None
        frame = next_grid_frame(view)
        if frame is None:
            return None
        state = view.input_state
        grid = current_record(state.get("grid_evidence"), "grid_evidence", view.stamp).get("directions", ())
        offers = [("grid_step", {"direction": grid[0], "lockout_safe": True}, 1)] if grid else []
        if state.get("observed_move_key"):
            offers.append(("reactive_move", {}, 2))
        for skill, args, limit in offers:
            proposal = self.skills.propose(skill, view, args, max_frames=limit)
            if proposal is not None and not proposal.abstained:
                lease = program_lease(view, proposal.tool, proposal.action_params(), frame)
                if lease is not None and lease <= proposal.lease_frames:
                    return proposal
            self._counts["skill_abstentions"] += 1
        return None

    def stats(self) -> dict[str, Any]:
        return {"consults": 0, "gpu_s": 0., **self._counts}
