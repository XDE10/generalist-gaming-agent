"""Bounded, scene-local visual and input evidence from already decoded observations."""
from __future__ import annotations

import math
import os
import re
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any

import cv2
import numpy as np

from .contracts import FrameStamp, TargetHandle, TriState
from .evidence import EVIDENCE_TTL, current_record, evidence_record
from .flow_tracker import SparseFlowTracker
from .hero_discovery import ActionHeroDiscoverer
from .progress import ObservedEffect
from .skills import GRID_KEYS, _predict_phase

_DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
_KEY = r"(Space(?:bar)?|Enter|Return|Arrow(?:Left|Right|Up|Down)|Shift|Control|Ctrl|[a-z0-9])"
_PURPOSES = {
    "jump_btn": r"jump|hop",
    "timing_btn": r"time|timing|beat|rhythm|release at|hit (?:the )?(?:window|mark|target)",
    "action_btn": r"fire|shoot|attack|interact|activate|launch|serve",
    "steer_left": r"steer left|turn left|rotate left|rotate counterclockwise",
    "steer_right": r"steer right|turn right|rotate right|rotate clockwise",
}
_KEY_HINTS = {
    control: (
        re.compile(rf"\b(?:press|tap|hold|use)\s+{_KEY}\b\s+(?:to |for )?(?:{verb})\b", re.I),
        re.compile(rf"\b(?:{verb})\b\s*(?:with|using|[:=—–-])\s*{_KEY}\b", re.I),
        re.compile(rf"\b{_KEY}\b\s+(?:{verb})\b", re.I),
    ) for control, verb in _PURPOSES.items()
}
_MENU = re.compile(r"\b(?:start|begin|restart|retry|play again|game over)\b", re.I)
_STEER = re.compile(r"\b(?:steer|steering|turn left|turn right)\b", re.I)
_FIRE = re.compile(r"\b(?:fire|shoot|attack)\b", re.I)
_POINTER = re.compile(r"\b(?:mouse|click|pointer|left button)\b", re.I)
_AIM_LABEL = re.compile(r"(?:enemy|hostile|target|opponent)(?:\s+\d+)?", re.I)
_DRAG = re.compile(r"\b(?:drag|pull and release|slingshot)\b", re.I)
_SCROLL = re.compile(r"\b(?:scroll|wheel)\b", re.I)
_NORMAL_KEYS = {"spacebar": "Space", "space": "Space", "return": "Enter", "enter": "Enter",
                "shift": "Shift", "ctrl": "Control", "control": "Control",
                **{key.lower(): key for key, _ in GRID_KEYS.values()}}
_CLAUSE_BREAK = re.compile(
    r"[.!?;\n]+|(?<!\b\w),|,(?!\s*\w\b)|\b(?:but|however|instead|whereas)\b"
    r"|\b(?:and|or)\s+(?=(?:use|press|tap|hold|move|click|drag|without|no)\b)", re.I,
)
_NEGATED = re.compile(
    r"\b(?:no|without|never)\b|\b(?:does|do|is|are|was|were)\s+not\b"
    r"|\b(?:doesn|don|isn|aren|can)['’]t\b|\b(?:does|do)\s+nothing\b|\b(?:not used|disabled)\b", re.I,
)
_GROUP_SEPARATOR = r"(?:\s*[/,]\s*|\s+(?:(?:and|or)\s+)?)"
_MOVE_GROUP = re.compile(rf"\b(?:wasd|ijkl)\b|\b([a-z](?:{_GROUP_SEPARATOR}[a-z]){{1,3}})\b", re.I)
_MOVE_PURPOSE = re.compile(r"\b(?:mov(?:e|es|ement)|steer|slide|turn|navigate|walk)\b", re.I)
_MOVE_LAYOUTS = {
    "wasd": ("up", "left", "down", "right"),
    "ijkl": ("up", "left", "down", "right"),
    **{pair: ("left", "right") for pair in ("ad", "jl", "zx")},
}
_ARROWS = re.compile(r"\b(?:arrow\s*keys?|arrows)\b", re.I)
_DIRECTION_NAMES = r"up|down|left|right"
_RESTRICTED_ARROWS = re.compile(
    rf"\b((?:{_DIRECTION_NAMES})(?:\s*(?:[/,]|and|or)\s*(?:{_DIRECTION_NAMES}))*)\s+"
    r"(?:arrows?|keys?|move|steer|slide|turn)\b", re.I,
)
_GROUP_KEY = _KEY[1:-1]
_KEY_GROUP = rf"(?:{_GROUP_KEY})(?:{_GROUP_SEPARATOR}(?:{_GROUP_KEY}))*"
_BRIEF_KEY = rf"(?:{_GROUP_KEY}|{_DIRECTION_NAMES}|Space\s+bar)"
_BRIEF_KEY_GROUP = rf"{_BRIEF_KEY}(?:{_GROUP_SEPARATOR}{_BRIEF_KEY})*"
_DECLARED_KEYS = re.compile(rf"\b(?:press|tap|hold)\s+({_BRIEF_KEY_GROUP})\b(?:\s+keys?)?\s*(?=$|to\b|for\b)", re.I)
_BRIEF_ACTION = r"toggle|flap|dash|boost|brake|accelerate|confirm|select|drop|place|rotate|flip|swap|act"
_BRIEF_UI = re.compile(r"\b(?:paus(?:e|ing)|unpause|resume|menu|settings|instructions)\b", re.I)
_LAUNCH = r"launch|serve"
_SIZE = (96, 72)
_EDGE_KERNEL = np.ones((3, 3), np.uint8)
_MAX_TARGETS = 12
_MIN_MOVE = .009
_SCROLL_NOISE = .006
_STILL_CAMERA_SPEED = .045
_REJECT_LIMIT = 65535
_REJECT_REASONS = (
    "gameplay_unconfirmed", "stale_picture", "unstable_scene", "duplicate_sample",
    "no_hero", "low_hero_conf", "camera_moving_uncomp", "no_pending_action", "action_expired",
    "invalid_receipt", "unknown_exposure", "concurrent_buttons", "concurrent_keys", "no_key_exposure",
    "pointer_unverified", "pointer_no_effect", "unmapped_key", "below_baseline", "single_sample_only",
)
_CONTROL_PROVENANCE = ("matched_input", "repeated_visual_response")
_SCROLL_PROVENANCE = (*_CONTROL_PROVENANCE, "camera_compensated", "neutral_baseline")
_DISCOVERY_PROVENANCE = "action_hero_discovery"
_DISCOVERY_ACTOR = "pixel_actor"
_DISCOVERY_COUNTERS = ("transitions", "heroes_promoted", "controls_promoted")
_VISUAL_PROVENANCE = {
    "grid_evidence": ("matched_direction_pulses", "grid_pitch", "clear_neighbor"),
    "drive_evidence": ("tracked_actor", "lane_edges", "matched_steering"),
    "jump_evidence": ("ground_contact", "matched_jump", "observed_landing"),
    "phase_evidence": ("track_history", "matched_timing_control"),
    "hover_evidence": ("known_pointer", "interior_ui_geometry"),
    "aim_evidence": ("visible_target", "tracked_velocity", "pointer_fire_affordance"),
    "drag_evidence": ("matched_pointer_exposure", "tracked_displacement"),
}


@dataclass
class EvidenceSnapshot:
    inputs: dict[str, Any] = field(default_factory=dict)
    facts: dict[str, TriState] = field(default_factory=dict)
    targets: tuple[TargetHandle, ...] = ()
    effect: ObservedEffect | None = None


@dataclass(frozen=True)
class _DiscoveryAnchor:
    frame: int
    picture: np.ndarray
    key: str | None
    trace: ActionEffectTrace | None = None


@dataclass(frozen=True, slots=True)
class BackgroundFlow:
    velocity: tuple[float, float]
    previous_frame: int | None
    source_frame: int

    def covers(self, start: int, end: int) -> bool:
        return self.previous_frame == start and self.source_frame == end


@dataclass
class _Sample:
    frame: int
    actor: TargetHandle | None
    camera_still: bool
    gray: np.ndarray | None
    ground: tuple[int, int, int] | None
    motion: float
    reused_picture: bool
    elapsed_s: float
    background_velocity: tuple[float, float] | None
    background_flow: BackgroundFlow | None = None

    def offset(self, before: _Sample | None) -> tuple[float, float] | None:
        if before is None or not self.camera_still or not before.camera_still or not self.actor or not before.actor:
            return None
        if self.actor.handle_id != before.actor.handle_id:
            return None
        return self.actor.cx - before.actor.cx, self.actor.cy - before.actor.cy

    def scroll_offset(self, before: _Sample | None) -> tuple[float, float] | None:
        if (before is None or self.reused_picture or before.reused_picture or not self.actor or not before.actor
                or self.actor.handle_id != before.actor.handle_id):
            return None
        dt = self.elapsed_s - before.elapsed_s
        if not math.isfinite(dt) or dt <= 0:
            return None
        if self.camera_still:
            return self.offset(before)
        if self.background_velocity is None:
            return None
        vx, vy = self.background_velocity
        # Optical flow maps previous background pixels into the current image, in screen axes.
        bg_dx, bg_dy = vx * dt, vy * dt
        old_vx, old_vy = before.background_velocity or (0., 0.)
        flow = self.background_flow
        uncovered = ((flow is not None or before.background_flow is not None)
                     and (flow is None or not flow.covers(before.frame, self.frame)))
        if (uncovered or before.background_velocity is None
                or dt * math.hypot(vx - old_vx, vy - old_vy) > _SCROLL_NOISE):
            # Agreement between cached velocities cannot cover a later input interval.
            if before.gray is None or self.gray is None:
                return None
            (sx, sy), response = cv2.phaseCorrelate(before.gray.astype(np.float32), self.gray.astype(np.float32))
            dx, dy = sx / _SIZE[0], sy / _SIZE[1]
            if not (response >= .7 and math.hypot(dx - bg_dx, dy - bg_dy) <= _SCROLL_NOISE):
                return None
            bg_dx, bg_dy = dx, dy
        return self.actor.cx - before.actor.cx - bg_dx, self.actor.cy - before.actor.cy - bg_dy


@dataclass
class _Action:
    owner: int
    frame: int
    latency: int
    tool: str
    params: dict[str, Any]
    before: _Sample
    drift: tuple[float, float] | None
    point: tuple[float, float] | None
    duration: int | None
    key: str | None
    drag_end: tuple[float, float] | None
    anchor: TargetHandle | None
    viewport: tuple[int, int]
    neutral_scroll: tuple[float, float, float] | None = None
    neutral_rotation: float | None = None
    trace: ActionEffectTrace | None = None
    neutral_change: float | None = None


@dataclass
class ActionEffectTrace:
    """Bounded, receipt-owned causal window; no pixels or game identifiers."""

    decision_id: int
    applied_frame: int
    key: str | None
    deadline_frame: int
    release_frame: int | None = None
    effect_frame: int | None = None
    effect_type: str = "unknown"
    status: str = "pending"
    observed_frames: tuple[int, ...] = ()

    def note_observation(self, frame: int) -> None:
        if not self.observed_frames or frame > self.observed_frames[-1]:
            self.observed_frames = (*self.observed_frames[-15:], frame)


@dataclass(frozen=True)
class ControlBinding:
    control_id: str
    key: str
    effect_type: str
    trials: int
    source_frame: int
    expires_at_frame: int
    episode_epoch: int
    scene_epoch: int
    provenance: str
    samples: tuple[float, ...] = ()


@dataclass(frozen=True)
class TargetWitness:
    handle_id: str
    source_frame: int
    measurement_frame: int | None
    episode_epoch: int
    scene_epoch: int
    visible: bool
    motion_measured: bool


def _fresh_source(state: Any, frame: int, ledger: Any) -> bool:
    freshness = getattr(state, "freshness", None)
    if freshness is not None:
        return freshness.is_current(frame, ledger.episode_epoch, ledger.epoch)
    return not bool(getattr(state, "reused_picture", False))


def _rotation(before: _Sample, after: _Sample) -> float | None:
    """Orientation of an anisotropic, persistent local silhouette (modulo pi)."""
    if (before.gray is None or after.gray is None or before.actor is None or after.actor is None
            or before.actor.handle_id != after.actor.handle_id
            or math.hypot(after.actor.cx - before.actor.cx, after.actor.cy - before.actor.cy) > .012):
        return None
    measurements = []
    for sample in (before, after):
        actor, gray = sample.actor, sample.gray
        h, w = gray.shape
        radius = max(4, int(math.ceil(max(actor.w * w, actor.h * h) * .75)))
        x, y = round(actor.cx * w), round(actor.cy * h)
        patch = gray[max(0, y-radius):min(h, y+radius+1), max(0, x-radius):min(w, x+radius+1)]
        if min(patch.shape) < 5:
            return None
        border = np.concatenate((patch[0], patch[-1], patch[:, 0], patch[:, -1]))
        mask = np.abs(patch.astype(np.float32) - float(np.median(border))) >= 28
        yy, xx = np.nonzero(mask)
        if not 8 <= len(xx) <= .6 * patch.size:
            return None
        covariance = np.cov(np.stack((xx, yy)).astype(np.float32))
        values, vectors = np.linalg.eigh(covariance)
        if values[1] < 2.5 * max(.25, values[0]):
            return None
        vector = vectors[:, 1]
        measurements.append((math.atan2(float(vector[1]), float(vector[0])), len(xx)))
    (a, mass_a), (b, mass_b) = measurements
    if min(mass_a, mass_b) < .75 * max(mass_a, mass_b):
        return None
    return (b - a + math.pi / 2) % math.pi - math.pi / 2


@dataclass
class _Calibration:
    count: int = 0
    frame: int = 0
    latency: int = 0
    samples: deque[float] = field(default_factory=lambda: deque(maxlen=4))
    camera_compensated: bool = False


def _inside(x: float, y: float) -> bool:
    return .06 <= x <= .94 and .06 <= y <= .94


def _bounds(target: TargetHandle, padding: float = 0.) -> tuple[float, float, float, float]:
    return (target.cx - target.w / 2 - padding, target.cy - target.h / 2 - padding,
            target.cx + target.w / 2 + padding, target.cy + target.h / 2 + padding)


def _covers(target: TargetHandle, x: float, y: float, padding: float = 0.) -> bool:
    left, top, right, bottom = _bounds(target, padding)
    return left <= x <= right and top <= y <= bottom


def control_clauses(brief: str, *, gameplay: bool = False) -> tuple[str, ...]:
    return tuple(clause.strip() for clause in _CLAUSE_BREAK.split(brief)
                 if clause.strip() and not _NEGATED.search(clause) and not (gameplay and _MENU.search(clause)))


def movement_groups(brief: str) -> dict[str, tuple[str, ...]]:
    directions: dict[str, list[str]] = {}
    for clause in control_clauses(brief):
        for match in _MOVE_GROUP.finditer(clause):
            letters = "".join(re.findall(r"\b[a-z]\b", match[0], re.I)).lower() if match[1] else match[0].lower()
            standalone = re.fullmatch(r"(?:use\s+|controls?\s*:\s*)?" + re.escape(match[0]), clause, re.I)
            if letters in _MOVE_LAYOUTS and (not match[1] or standalone or _MOVE_PURPOSE.search(clause)):
                for direction, key in zip(_MOVE_LAYOUTS[letters], letters):
                    directions.setdefault(direction, []).append(key)
    return {direction: tuple(dict.fromkeys(keys)) for direction, keys in directions.items()}


def arrow_directions(brief: str) -> set[str]:
    restricted = _RESTRICTED_ARROWS.findall(brief)
    arrows = {key.lower() for group in restricted for key in re.findall(_DIRECTION_NAMES, group, re.I)}
    arrows.update(key.lower() for key in re.findall(r"\bArrow(Up|Down|Left|Right)\b", brief, re.I))
    return set(_DIRECTIONS) if not arrows and _ARROWS.search(brief) else arrows


@lru_cache(maxsize=32)
def movement_keys(brief: str, *, gameplay: bool = False) -> tuple[tuple[str, tuple[str, ...]], ...]:
    text = ". ".join(control_clauses(brief, gameplay=gameplay))
    groups, arrows = movement_groups(text), arrow_directions(text)
    return tuple((direction, groups.get(direction, ()) + ((f"Arrow{direction.title()}",) if direction in arrows else ()))
                 for direction in GRID_KEYS if direction in groups or direction in arrows)


@lru_cache(maxsize=16)
def _purpose_patterns(verb: str, *, brief_fallback: bool = False) -> tuple[re.Pattern, ...]:
    keys = _BRIEF_KEY_GROUP if brief_fallback else _KEY_GROUP
    return tuple(re.compile(pattern, re.I) for pattern in (
        rf"\b({keys})\b\s+to\s+(?:{verb})\b",
        rf"\b(?:press|tap|hold|use)\s+({keys})\b\s+(?:for\s+)?(?:{verb})\b",
        rf"\b(?:{verb})\b\s*(?:with|using|[:=—–-])\s*({keys})\b",
        rf"\b({keys})\b\s+(?:{verb})\b",
    ))


def _key_names(group: str, *, brief_fallback: bool = False) -> list[str]:
    token = rf"\b({_BRIEF_KEY})\b" if brief_fallback else _KEY
    keys = []
    for key in re.findall(token, group, re.I):
        name = key.lower().replace(" ", "")
        keys.append(f"Arrow{name.title()}" if name in _DIRECTIONS else _NORMAL_KEYS.get(name, name))
    return keys


def _purpose_keys(clause: str, verb: str, *, brief_fallback: bool = False) -> tuple[str, ...]:
    keys = []
    for index, pattern in enumerate(_purpose_patterns(verb, brief_fallback=brief_fallback)):
        for group in pattern.findall(clause):
            if index == 3 and len(group) == 1 and group.islower():
                continue
            keys.extend(_key_names(group, brief_fallback=brief_fallback))
    return tuple(dict.fromkeys(keys))


def launch_keys(brief: str) -> tuple[str, ...]:
    clauses = control_clauses(brief, gameplay=True)
    return tuple(dict.fromkeys(key for clause in clauses for key in _purpose_keys(clause, _LAUNCH)))


def has_negated_keyboard(brief: str) -> bool:
    return any(_NEGATED.search(clause) and re.search(r"\bkeyboard\b", clause, re.I)
               for clause in _CLAUSE_BREAK.split(brief))


def _candidate_keys(
    brief: str, move_keys: tuple[str, ...], *, legacy: bool = False, brief_fallback: bool = False,
) -> dict[str, tuple[str, ...]]:
    clauses = ([clause for clause in re.split(r"[.!?;\n]", brief.lower()) if not _MENU.search(clause)]
               if legacy else control_clauses(brief, gameplay=True))
    if brief_fallback:
        clauses = tuple(clause for clause in clauses if not _BRIEF_UI.search(clause))
    directions = " ".join(clauses)
    steering = bool(_STEER.search(directions))
    layouts = GRID_KEYS if legacy else dict(movement_keys(brief, gameplay=True))
    found = {f"move_{direction}": tuple(key for key in keys if key in move_keys)
             for direction, keys in layouts.items() if not steering or direction in ("up", "down")}
    if steering:
        for direction in ("left", "right"):
            found[f"steer_{direction}"] = tuple(key for key in layouts.get(direction, ()) if key in move_keys)
    for control, patterns in _KEY_HINTS.items():
        if legacy:
            mentions = [match.group(1).lower() for clause in clauses for index, reg in enumerate(patterns)
                        for match in reg.finditer(clause) if index < 2 or len(match.group(1)) > 1]
        else:
            verb = _PURPOSES[control] if control != "action_btn" else _PURPOSES[control] + "|bombs?"
            if brief_fallback and control == "action_btn":
                verb += "|" + _BRIEF_ACTION
            mentions = [key for clause in clauses for key in _purpose_keys(clause, verb, brief_fallback=brief_fallback)]
        if mentions:
            found[control] = tuple(dict.fromkeys(_NORMAL_KEYS.get(key, key) for key in mentions))
    if brief_fallback:
        # A declared key can serve several gameplay roles even before any effect is measured.
        assigned = {key for keys in found.values() for key in keys}
        unassigned = tuple(dict.fromkeys(key for clause in clauses for group in _DECLARED_KEYS.findall(clause)
                                         for key in _key_names(group, brief_fallback=True) if key not in assigned))
        if unassigned:
            found["action_btn"] = (*found.get("action_btn", ()), *unassigned)
        return {role: keys for role, keys in found.items() if keys}
    # A key with conflicting semantics is ambiguous even if one effect looks plausible.
    count = Counter(key for keys in found.values() for key in keys)
    return {control: usable for control, keys in found.items()
            if (usable := tuple(key for key in keys if count[key] == 1))}


def _thumbnail(image: np.ndarray | None) -> np.ndarray | None:
    if image is None or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        return None
    stride = max(1, max(image.shape[:2]) // 256)
    small = cv2.resize(image[::stride, ::stride], _SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def _ground(gray: np.ndarray | None, hero: TargetHandle | None) -> tuple[int, int, int] | None:
    if gray is None or hero is None:
        return None
    w, h = _SIZE
    x, feet = round(hero.cx * w), round((hero.cy + hero.h / 2) * h)
    if not 5 <= x < w - 5 or not 2 <= feet < h - 4:
        return None
    band = gray[feet - 1:feet + 4].astype(np.int16)
    for row, edge in enumerate(np.abs(np.diff(band, axis=0)) >= 26):
        if np.all(edge[x - 3:x + 4]):
            left, right = x - 3, x + 4
            while left > 0 and edge[left - 1]:
                left -= 1
            while right < w and edge[right]:
                right += 1
            if right - left >= 10:
                return left, right, feet + row
    return None


def _grid_lines(gray: np.ndarray, axis: int) -> tuple[int, ...]:
    signal = (np.abs(np.diff(gray.astype(np.int16), axis=axis)) > 24).mean(axis=1 - axis)
    peaks = np.flatnonzero(signal >= max(.22, float(signal.mean()) * 1.8)) + 1
    if not 4 <= len(peaks) <= 24:
        return ()
    lines = tuple(int(run[0] + (run[-1] - run[0]) // 2)
                  for run in np.split(peaks, np.flatnonzero(np.diff(peaks) > 2) + 1))
    gaps = np.diff(lines)
    if len(lines) < 4 or min(gaps) < 4 or max(gaps) - min(gaps) > 2:
        return ()
    return lines


def _region(handle: str, kind: str, stamp: FrameStamp, cadence: int,
            center: tuple[float, float], size: tuple[float, float]) -> TargetHandle:
    return TargetHandle(handle, kind, kind, *center, *size, .85, stamp.frame + 3 * cadence,
                        stamp.scene_epoch, stamp.episode_epoch, source_frame=stamp.frame)


def _keydown(params: dict[str, Any], tool: str) -> tuple[str | None, int | None]:
    if tool == "sequence":
        steps = params.get("steps", ())
        if not isinstance(steps, (tuple, list)) or len(steps) > 8:
            return None, None
        active = [step for step in steps if step.get("keys") or step.get("buttons")]
        if len(active) == 1 and not active[0].get("buttons") and len(active[0].get("keys", ())) == 1:
            return active[0]["keys"][0], active[0].get("duration_frames")
    elif tool in ("press_key", "key_down"):
        return params.get("key"), None
    elif tool == "hold_keys" and len(params.get("keys", ())) == 1:
        return params["keys"][0], None
    return None, None


def _discovery_background(
    before: np.ndarray, after: np.ndarray, state: Any, gap: int,
) -> tuple[float, float] | None:
    speed = math.hypot(state.bg_vx, state.bg_vy)
    if speed < .045 and (state.camera_confidence >= .25 or state.motion_ratio <= .04):
        # Native velocity can span only the last heavy-frame interval. Confirm
        # low motion across these exact endpoints before assuming zero shift.
        if np.count_nonzero(cv2.absdiff(before, after) >= 16) <= .04 * after.size:
            return 0., 0.
    tracker = SparseFlowTracker()
    tracker.update(0, 0, before)
    flow = tracker.update(gap, 0, after)
    if flow is None:
        return None
    camera = flow.camera
    dx, dy = camera.dx * gap, camera.dy * gap
    if (camera.confidence >= .7 and not flow.is_3d_perspective and max(abs(dx), abs(dy)) <= .5
            and abs(camera.zoom * gap) <= .015 and abs(camera.rotation_rad * gap) <= .015):
        return dx, dy
    return None


class OnlineEvidenceExtractor:
    """Calibrate controls on isolated, receipt-backed exposures inside one scene."""

    def __init__(
        self, *, legacy_controls: bool = False,
        background_velocity: Callable[[FrameStamp, tuple[int, int]], BackgroundFlow | None] | None = None,
        hero_discovery: str | bool | None = None,
    ) -> None:
        self._legacy_controls = legacy_controls
        self._background_velocity = background_velocity
        setting = os.environ.get("GGC_HERO_DISCOVERY") if hero_discovery is None else hero_discovery
        self._hero_discovery_mode = "off" if legacy_controls else (
            "active" if setting is True or setting == "1" else "shadow" if setting == "shadow" else "off"
        )
        self._hero_discovery = None if self._hero_discovery_mode == "off" else ActionHeroDiscoverer()
        self._discovery_counts: Counter[str] = Counter()
        self._reject_counts: Counter[str] = Counter()
        self._brief: tuple[str, tuple[str, ...]] | None = None
        self._candidates: dict[str, tuple[str, ...]] = {}
        self.reset()

    def reset_reject_counts(self) -> None:
        self._reject_counts.clear()

    def reject_stats(self) -> dict[str, int]:
        return {f"evidence_reject:{reason}": self._reject_counts[reason] for reason in _REJECT_REASONS}

    def hero_discovery_stats(self) -> dict[str, str | int]:
        return {"hero_discovery_mode": self._hero_discovery_mode,
                **{f"hero_discovery_{name}": self._discovery_counts[name] for name in _DISCOVERY_COUNTERS}}

    def reset_hero_discovery(self, *, new_game: bool = False) -> None:
        self._discovery_anchor: _DiscoveryAnchor | None = None
        self._discovery_shape: tuple[int, ...] | None = None
        self._discovery_neutral = False
        if new_game:
            self._discovery_counts.clear()
        if self._hero_discovery is not None:
            if new_game:
                self._hero_discovery.on_new_game()
            else:
                self._hero_discovery.on_restart()

    def _reject(self, reason: str) -> None:
        if not self._legacy_controls and self._reject_counts[reason] < _REJECT_LIMIT:
            self._reject_counts[reason] += 1
        return None

    def reset(self) -> None:
        self.reset_hero_discovery()
        self._stamp: FrameStamp | None = None
        self._prev: _Sample | None = None
        self._drift: tuple[float, float] | None = None
        self._pending: _Action | None = None
        self.action_effect_traces: deque[ActionEffectTrace] = deque(maxlen=32)
        self.control_bindings: dict[tuple[str, str], ControlBinding] = {}
        self._calibration: dict[tuple[str, str], _Calibration] = {}
        self._track_history: deque[tuple[int, dict[str, tuple[float, float]]]] = deque(maxlen=8)
        self._quiet = 0
        self._animation = TriState.UNKNOWN
        self._grounded = 0
        self._jump: tuple[_Action, int, float] | None = None
        self._jump_arc: tuple[int, float, float] | None = None
        self._scrolled: dict[tuple[str, str], int] = {}
        self._dragged: dict[str, int] = {}
        self._visits: Counter[tuple[int, int]] = Counter()
        self._probes: dict[str, tuple[int, int]] = {}
        self._sample_frame = -1
        self._proofs: dict[str, dict[str, Any]] = {}
        self._regions: tuple[TargetHandle, ...] = ()

    def _observe_discovery(
        self, stamp: FrameStamp, state: Any, ledger: Any, picture: np.ndarray | None, cadence: int,
    ) -> None:
        before, self._discovery_anchor = self._discovery_anchor, None
        if (getattr(state, "hero_id", None) is not None or not _fresh_source(state, stamp.frame, ledger)
                or not isinstance(picture, np.ndarray) or picture.dtype != np.uint8
                or not (picture.ndim == 2 or picture.ndim == 3 and picture.shape[2] == 3)
                or min(picture.shape[:2]) < 8):
            return
        frame = stamp.frame
        receipt = ledger.last_receipt
        matched = receipt.get("matched") is True
        if (receipt.get("dropped") or receipt.get("replaced") or receipt.get("ok") is False
                or receipt.get("invalid_reason") or receipt.get("has_receipt") and not matched
                or matched and (receipt.get("ok") is not True or receipt.get("target_frame") != frame)):
            return

        if self._discovery_shape is not None and picture.shape != self._discovery_shape:
            self.reset_hero_discovery()
            before = None
        self._discovery_shape = picture.shape
        tool = receipt.get("matched_tool")
        if not matched or tool == "skip":
            self._discovery_anchor = _DiscoveryAnchor(frame, picture.copy(), None)
        else:
            owner, source, params = (receipt.get("matched_decision_id"), receipt.get("source_frame"),
                                     receipt.get("matched_params"))
            if type(owner) is int and type(source) is int and 0 < frame - source <= cadence and isinstance(params, dict):
                key, duration = _keydown(params, tool)
                if isinstance(key, str) and key:
                    hold = min(32, duration) if type(duration) is int and duration >= 0 else 0
                    trace = (self._new_trace(owner, frame, key, duration) if self._hero_discovery_mode == "active"
                             else ActionEffectTrace(owner, frame, key, frame + hold + 8))
                    self._discovery_anchor = _DiscoveryAnchor(frame, picture.copy(), key, trace)

        if before is None or not 0 < frame - before.frame <= 40:
            return
        if before.trace is not None and frame > before.trace.deadline_frame:
            before.trace.status = "expired"
            return
        if before.key is None and frame - before.frame > max(8, 2 * cadence):
            return
        key = before.key
        exposure = tuple(ledger.pre_input(f) for f in range(before.frame + 1, frame + 1))
        expected = (key,) if key is not None else ()
        if (any(not row.keys_known or not row.buttons_known or row.buttons or row.keys not in ((), expected)
                for row in exposure)
                or key is not None and (not self._discovery_neutral or not any(row.keys == expected for row in exposure))):
            if before.trace is not None:
                before.trace.status = "invalid_exposure"
            return
        if before.trace is not None:
            trace = before.trace
            trace.note_observation(frame)
            first = next(index for index, row in enumerate(exposure) if row.keys == expected)
            release = next((index for index in range(first + 1, len(exposure)) if not exposure[index].keys), None)
            if release is not None:
                if any(row.keys for row in exposure[release:]):
                    trace.status = "invalid_exposure"
                    return
                trace.release_frame = before.frame + 1 + release
                trace.deadline_frame = min(before.frame + 40, max(before.frame + 8, trace.release_frame + 8))
                if frame > trace.deadline_frame:
                    trace.status = "expired"
                    return
        background = _discovery_background(before.picture, picture, state, frame - before.frame)
        if background is None:
            return
        discoverer = self._hero_discovery
        previous_hero = discoverer.hero
        previous_controls = {(control.key, control.role) for control in discoverer.controls.values()}
        discoverer.observe_transition(before.picture, picture, key=key, bg_dx_norm=background[0],
                                      bg_dy_norm=background[1], stamp=stamp, is_neutral=key is None)
        if previous_hero is not None and discoverer.hero is None:
            self.control_bindings = {identity: binding for identity, binding in self.control_bindings.items()
                                     if binding.provenance != _DISCOVERY_PROVENANCE}
        if before.trace is not None:
            if discoverer.last_trial_frame == frame:
                before.trace.status, before.trace.effect_frame = "observed", frame
                before.trace.effect_type = discoverer.last_effect_type
            elif tool == "skip" and frame < before.trace.deadline_frame:
                # A neutral picture at +4 is an observation of no effect yet,
                # not the end of a receipted +8/release causal window.
                self._discovery_anchor = before
        self._discovery_neutral |= key is None
        self._discovery_counts["transitions"] += 1
        if previous_hero is None and discoverer.hero is not None and discoverer.hero.confidence >= .75:
            self._discovery_counts["heroes_promoted"] += 1
        self._discovery_counts["controls_promoted"] += sum(
            (control.key, control.role) not in previous_controls for control in discoverer.controls.values()
        )

    def _discovered_actor(self, stamp: FrameStamp, cadence: int) -> TargetHandle | None:
        hero = self._hero_discovery.hero
        if (hero is None or hero.confidence < .75
                or (hero.source_frame != stamp.frame and getattr(self._discovery_anchor, "frame", None) != stamp.frame)
                or (hero.episode_epoch, hero.scene_epoch) != (stamp.episode_epoch, stamp.scene_epoch)
                or not 0 <= stamp.frame - hero.source_frame <= cadence):
            return None
        return TargetHandle(_DISCOVERY_ACTOR, "hero", "hero", hero.cx, hero.cy, hero.w, hero.h,
                            hero.confidence, hero.source_frame + cadence, stamp.scene_epoch, stamp.episode_epoch,
                            source_frame=hero.source_frame)

    def _merge_discovered_controls(self, stamp: FrameStamp, keys: dict, evidence: dict) -> None:
        # Keep native proof when both paths established the same role.
        for control in sorted(self._hero_discovery.controls.values(), key=lambda row: row.verified_frame, reverse=True):
            if (control.role in evidence or control.confidence < .75 or control.trials < 2
                    or not 0 <= stamp.frame - control.verified_frame <= EVIDENCE_TTL["verified_controls"]):
                continue
            keys[control.role] = control.key
            evidence[control.role] = evidence_record(
                "verified_controls", stamp, {"key": control.key, "trials": control.trials},
                confidence=control.confidence, provenance=(_DISCOVERY_PROVENANCE,),
                source_frame=control.verified_frame,
            )
            self._bind_control(stamp, control.role, control.key,
                               "translation" if control.role.startswith("move_") else "local_activation",
                               control.trials, control.verified_frame, _DISCOVERY_PROVENANCE,
                               control.samples)

    def extract(
        self, stamp: FrameStamp, state: Any, ledger: Any, *, brief: str = "",
        move_keys: tuple[str, ...] = (), capabilities: frozenset[str] = frozenset(),
        targets: tuple[TargetHandle, ...] = (), pointer: tuple[int, int] | None = None,
        pointer_known: bool = False, small_bgr: np.ndarray | None = None, cadence: int = 4,
        viewport: tuple[int, int] = (0, 0), gameplay: bool = True, picture_current: bool = True,
        track_frames: tuple = (),
    ) -> EvidenceSnapshot:
        out = EvidenceSnapshot(facts={
            "on_ground": TriState.UNKNOWN, "phase_window_ready": TriState.UNKNOWN,
            "input_effect_seen": TriState.UNKNOWN,
        })
        if self._stamp is None or not stamp.same_generation(self._stamp):
            self.reset()
        elif stamp.frame < self._stamp.frame:
            self._reject("stale_picture")
            return out
        self._stamp = stamp
        if not picture_current or not _fresh_source(state, stamp.frame, ledger):
            self._discovery_anchor = None
            self._reject("stale_picture")
            return out
        if any(getattr(state, field, False) for field in ("scene_cut", "death_suspected", "respawn_suspected")):
            self.reset_hero_discovery()
            self._reject("unstable_scene")
            return out
        if not gameplay:
            self._discovery_anchor = None
            self._reject("gameplay_unconfirmed")
            return out
        if stamp.frame <= self._sample_frame:
            self._reject("duplicate_sample")
            return out
        if self._brief != (brief, move_keys):
            self._brief = brief, move_keys
            self._candidates = _candidate_keys(brief, move_keys, legacy=self._legacy_controls)
            self._calibration.clear()
            self.control_bindings.clear()
            self._pending = None
            self._proofs.clear()
            self._regions = ()
        frame = stamp.frame
        if frame - self._sample_frame > 2 * cadence:
            self._prev = self._drift = self._pending = self._jump = None
            self._quiet = self._grounded = 0
            self._animation = TriState.UNKNOWN
            self._track_history.clear()
            self._proofs.clear()
        self._sample_frame = frame
        gray = _thumbnail(small_bgr)
        native_hero = next((target for target in targets if target.kind == "hero" and target.conf >= .75), None)
        hero = native_hero
        discovered = None
        if self._hero_discovery is not None:
            self._observe_discovery(stamp, state, ledger, small_bgr, cadence)
            if hero is None and self._hero_discovery_mode == "active":
                discovered = self._discovered_actor(stamp, cadence)
                hero = discovered
        if hero is None and not self._legacy_controls:
            self._reject("low_hero_conf" if any(target.kind == "hero" for target in targets) else "no_hero")
        velocity = state.bg_vx, state.bg_vy
        confidence = state.camera_confidence
        flow = None
        if self._background_velocity is not None and confidence < .7:
            estimated = self._background_velocity(stamp, viewport)
            if estimated is not None and (
                math.hypot(*estimated.velocity) >= _STILL_CAMERA_SPEED
                or (self._prev is not None and estimated.covers(self._prev.frame, frame))
            ):
                flow = estimated
                velocity, confidence = flow.velocity, .7
        camera_speed = math.hypot(*velocity)
        still = camera_speed < _STILL_CAMERA_SPEED and (confidence >= .25 or state.motion_ratio <= .04)
        background = velocity if not still and confidence >= .7 and math.isfinite(camera_speed) else None
        scrolling_probe = not still and (self._hero_discovery_mode == "active" or self._background_velocity is not None)
        ground = _ground(gray, hero) if still or (scrolling_probe and background is not None) else None
        current = _Sample(frame, hero, still, gray, ground,
                          state.motion_ratio, False, state.elapsed_s, background, flow)
        previous = self._prev
        displacement = current.offset(previous)
        self._prev = current
        self._quiet = self._quiet + 1 if previous is not None and current.motion <= .012 else 0
        animation = (TriState.TRUE if current.motion >= .025 else TriState.FALSE if self._quiet >= 2
                     else self._animation if self._quiet else TriState.UNKNOWN)
        if displacement is not None and math.hypot(*displacement) >= _MIN_MOVE:
            animation = TriState.TRUE
        out.facts["animation_active"] = animation
        self._animation = animation
        grounded = previous is not None and current.ground is not None and previous.ground is not None and (
            abs(current.ground[2] - previous.ground[2]) <= 1 and displacement is not None
            and abs(displacement[1]) < .012
        )
        if scrolling_probe and previous is not None and current.ground is not None and previous.ground is not None:
            compensated = current.scroll_offset(previous)
            if compensated is not None:
                ground_shift = (current.ground[2] - previous.ground[2]) / _SIZE[1]
                actor_shift = current.actor.cy - previous.actor.cy
                grounded = abs(compensated[1]) < .012 and abs(ground_shift - actor_shift) <= 1 / _SIZE[1]
        self._grounded = self._grounded + 1 if grounded else 0
        if self._grounded and still:
            out.facts["on_ground"] = TriState.TRUE
        self._advance_jump(current)

        nearby = tuple(t for t in targets[:_MAX_TARGETS] if t.is_current(stamp) and t.conf >= .75)
        if "mouse" in capabilities and still:
            panel = self._panel(gray, nearby, stamp, cadence)
            if panel is not None:
                nearby = (*nearby, panel)
                out.targets += (panel,)
            hover = self._hover_target(nearby, pointer, pointer_known, viewport, gray)
            if hover is not None and (type(hover.source_frame) is not int
                    or not 0 <= frame - hover.source_frame <= EVIDENCE_TTL["hover_evidence"]):
                hover = None
        else:
            hover = None
        receipt = ledger.last_receipt
        if previous is not None and gray is not None and previous.gray is not None:
            # This is a fresh baseline after observing a known neutral interval.
            previous_input = ledger.pre_input(frame)
            if (previous_input.keys_known and previous_input.buttons_known and not previous_input.keys
                    and not previous_input.buttons and not receipt.get("dropped") and receipt.get("ok") is not False):
                out.facts["input_effect_seen"] = TriState.FALSE
        out.effect = self._observe_action(stamp, ledger, current, nearby, hover, cadence)
        if out.effect is not None:
            out.facts["input_effect_seen"] = TriState.TRUE
        neutral_scroll = neutral_rotation = neutral_change = None
        if previous is not None and receipt.get("matched_tool") in {"sequence", "press_key", "hold_keys", "key_down"}:
            offset = current.scroll_offset(previous)
            if all(row.keys_known and row.buttons_known and not row.keys and not row.buttons
                   for row in (ledger.pre_input(f) for f in range(previous.frame + 1, frame + 1))):
                if offset is not None:
                    neutral_scroll = *offset, current.elapsed_s - previous.elapsed_s
                neutral_rotation = _rotation(previous, current)
                if previous.gray is not None and current.gray is not None:
                    if hero is not None:
                        neutral_change = self._local_change(previous, current, hero.cx, hero.cy) or 0.
                    else:
                        neutral_change = float(np.mean(cv2.absdiff(previous.gray, current.gray) >= 28))
        self._note_action(receipt, current, viewport, cadence, displacement, nearby, neutral_scroll,
                          neutral_rotation, neutral_change)
        self._drift = displacement

        verified, metadata = self._verified(stamp)
        provenance = (_SCROLL_PROVENANCE if any("camera_compensated" in row["provenance"]
                                               for row in metadata.values()) else _CONTROL_PROVENANCE)
        if self._hero_discovery_mode == "active":
            native_count = len(metadata)
            self._merge_discovered_controls(stamp, verified, metadata)
            if len(metadata) > native_count:
                provenance = (*provenance, _DISCOVERY_PROVENANCE) if native_count else (_DISCOVERY_PROVENANCE,)
        out.inputs["verified_controls"] = {}
        if metadata:
            out.inputs["verified_controls"] = evidence_record(
                "verified_controls", stamp, {"controls": metadata},
                confidence=min(row["confidence"] for row in metadata.values()),
                provenance=provenance,
                source_frame=max(row["source_frame"] for row in metadata.values()),
            )
        self.control_bindings = {key: binding for key, binding in self.control_bindings.items()
                                 if frame <= binding.expires_at_frame}
        out.inputs["control_bindings"] = tuple(asdict(binding) for binding in self.control_bindings.values())
        measured = getattr(getattr(state, "freshness", None), "track_measurement_frame", frame)
        out.inputs["target_witnesses"] = tuple(asdict(TargetWitness(
            target.handle_id, target.source_frame if target.source_frame is not None else frame,
            target.source_frame if target.handle_id == _DISCOVERY_ACTOR else measured
            if target.handle_id.startswith("track_") else None,
            stamp.episode_epoch, stamp.scene_epoch, True,
            target.vx is not None and target.vy is not None and measured == target.source_frame,
        )) for target in (*nearby, *((discovered,) if discovered is not None else ()))[:_MAX_TARGETS])
        out.inputs["action_effect_traces"] = tuple(asdict(trace) for trace in tuple(self.action_effect_traces)[-8:])
        if hover is not None:
            proof = {"source_frame": hover.source_frame, "target_handle": hover.handle_id,
                     "hover_safe": True, "scrollable": False}
            proof["pointer_at_target"] = pointer is not None and min(viewport) > 0 and (
                abs(hover.cx - pointer[0] / viewport[0]) < .015
                and abs(hover.cy - pointer[1] / viewport[1]) < .015
            )
            if _SCROLL.search(brief):
                for direction in ("up", "down"):
                    if self._scrolled.get((hover.handle_id, direction), -100) >= frame - EVIDENCE_TTL["hover_evidence"]:
                        proof.update(scrollable=True, **{f"can_scroll_{direction}": True})
            out.inputs["hover_evidence"] = proof
        if (discovered is not None and discovered.is_current(stamp)
                and all(item.handle_id != discovered.handle_id for item in out.targets)):
            # Same-generation handle. Scene cuts, restarts and expiry stop emitting it.
            out.targets = (*out.targets, discovered)
        if gray is not None and still:
            self._target_evidence(out, stamp, nearby, hero, current, brief, verified, capabilities, cadence)
        if gray is not None and (still or scrolling_probe):
            self._probe_hint(out, current, nearby, verified)
        if still:
            self._phase(out, stamp, nearby, metadata, track_frames, cadence)
        else:
            self._track_history.clear()
        same_geometry = (
            still and previous is not None and previous.camera_still and gray is not None
            and previous.gray is not None and not state.ttc_alerts
            and np.array_equal(gray, previous.gray)
            and (hero is None and previous.actor is None or displacement is not None
                 and math.hypot(*displacement) <= .006)
        )
        self._stamp_visual_proofs(out, stamp, targets, same_geometry, pointer_known, pointer, viewport)
        phase = out.inputs.get("phase_evidence")
        if phase and "timing_btn" in verified:
            effect = (frame // cadence + 1) * cadence
            source = phase["source_frame"]
            measured = phase["latency_frames"] == (source // cadence + 1) * cadence - source
            out.facts["phase_window_ready"] = TriState.TRUE if measured and _predict_phase(
                phase["samples"], phase["target_phase"], phase["source_frame"], effect + 1, 2,
            ) is not None else TriState.FALSE
        return out

    def _stamp_visual_proofs(self, out, stamp, targets, same_geometry, pointer_known, pointer, viewport):
        candidates = {t.handle_id: t for t in (*targets, *out.targets) if t.is_current(stamp)}
        if same_geometry:
            candidates.update({t.handle_id: t for t in self._regions if t.is_current(stamp)
                               and t.handle_id not in candidates})
        for field, provenance in _VISUAL_PROVENANCE.items():
            payload = out.inputs.get(field)
            if payload:
                out.inputs[field] = evidence_record(
                    field, stamp, payload, confidence=payload.get("confidence", .85), provenance=provenance,
                    source_frame=payload.get("source_frame"),
                )
                self._proofs[field] = out.inputs[field]
                continue
            old = current_record(self._proofs.pop(field, None), field, stamp)
            # No reuse after a changed image, an explicit negative, or disappearance of a referenced handle.
            if not same_geometry or field in out.inputs or not old:
                continue
            handles = tuple(old.get(key) for key in (
                "phase_source", "vehicle_handle", "lane_handle", "actor_handle", "platform_handle", "target_handle",
            ) if old.get(key))
            handles += tuple(old.get("handles", ()))
            if any(handle not in candidates for handle in handles):
                continue
            proof = dict(old)
            if field == "hover_evidence":
                if not pointer_known or min(viewport) <= 0:
                    continue
                target = candidates[proof["target_handle"]]
                proof["pointer_at_target"] = pointer is not None and (
                    abs(target.cx - pointer[0] / viewport[0]) < .015
                    and abs(target.cy - pointer[1] / viewport[1]) < .015
                )
            if field == "grid_evidence" and out.facts["animation_active"] != TriState.FALSE:
                continue
            self._proofs[field] = proof
            out.inputs[field] = proof
            for handle in handles:
                target = candidates[handle]
                if target in self._regions and target not in out.targets:
                    out.targets += (target,)
        self._regions = out.targets

    def _verified(self, stamp: FrameStamp) -> tuple[dict, dict]:
        frame = stamp.frame
        keys, evidence = {}, {}
        for (control, key), cal in self._calibration.items():
            if cal.count < 2 or frame - cal.frame > EVIDENCE_TTL["verified_controls"]:
                continue
            if control in evidence and evidence[control]["source_frame"] >= cal.frame:
                continue
            keys[control] = key
            evidence[control] = evidence_record(
                "verified_controls", stamp, {"key": key, "latency_frames": cal.latency},
                confidence=min(.98, .76 + cal.count * .06),
                provenance=_SCROLL_PROVENANCE if cal.camera_compensated else _CONTROL_PROVENANCE,
                source_frame=cal.frame,
            )
        return keys, evidence

    def _bind_control(self, stamp, control, key, effect_type, trials, source, provenance, samples) -> None:
        identity = control, key
        if identity not in self.control_bindings and len(self.control_bindings) >= 32:
            oldest = min(self.control_bindings, key=lambda item: self.control_bindings[item].source_frame)
            del self.control_bindings[oldest]
        self.control_bindings[identity] = ControlBinding(
            control, key, effect_type, trials, source, source + EVIDENCE_TTL["verified_controls"],
            stamp.episode_epoch, stamp.scene_epoch, provenance, tuple(samples)[-4:],
        )

    def _new_trace(self, owner, frame, key, duration) -> ActionEffectTrace:
        for trace in reversed(self.action_effect_traces):
            if trace.decision_id == owner and trace.applied_frame == frame:
                return trace
        hold = min(32, duration) if type(duration) is int and duration >= 0 else 0
        trace = ActionEffectTrace(owner, frame, key, frame + hold + 8)
        self.action_effect_traces.append(trace)
        return trace

    def _end_pending(self, status: str) -> None:
        if self._pending is not None and self._pending.trace is not None:
            self._pending.trace.status = status
        self._pending = None

    def _note_action(self, receipt, current, viewport, cadence, displacement, targets, neutral_scroll,
                     neutral_rotation=None, neutral_change=None) -> None:
        frame = current.frame
        if receipt.get("dropped") or receipt.get("replaced") or receipt.get("ok") is False:
            self._end_pending("invalid_receipt")
            self._jump = None
            return
        tool = receipt.get("matched_tool")
        if tool == "skip":
            return
        if receipt.get("matched") is not True or receipt.get("ok") is not True:
            if receipt.get("invalid_reason") and receipt.get("invalid_reason") != "duplicate_frame":
                self._end_pending("invalid_receipt")
            return
        owner, source = receipt.get("matched_decision_id"), receipt.get("source_frame")
        params = receipt.get("matched_params")
        if (tool not in {"sequence", "press_key", "hold_keys", "key_down", "click", "move", "drag", "scroll"}
                or receipt.get("target_frame") != frame or type(owner) is not int or type(source) is not int
                or not 0 < frame - source <= cadence or not isinstance(params, dict)):
            return
        if self._pending is not None and self._pending.owner == owner and self._pending.frame == frame:
            return
        self._end_pending("superseded")
        key, duration = _keydown(params, tool)
        point = drag_end = anchor = None
        step = params
        if tool == "sequence":
            step = next((s for s in params.get("steps", ()) if "x" in s and "y" in s), {})
        if min(viewport) > 0:
            width, height = viewport
            if type(step.get("x")) is int and type(step.get("y")) is int:
                point = step["x"] / width, step["y"] / height
            end = ()
            if tool == "drag" and params.get("button", "left") == "left":
                end = params.get("x2"), params.get("y2")
            elif tool == "sequence":
                path = [(row.get("x"), row.get("y")) for row in params.get("steps", ())
                        if row.get("buttons") in (["left"], ("left",))]
                if len(path) == 2:
                    end = path[-1]
            if point is not None and len(end) == 2 and all(type(v) is int for v in end):
                drag_end = end[0] / width, end[1] / height
                anchor = next((t for t in targets if t.kind in {"entity", "pickup", "ui_region"}
                               and _covers(t, *point)), None)
        if key or point:
            trace = self._new_trace(owner, frame, key, duration)
            self._pending = _Action(owner, frame, frame - source, tool, params, current,
                                    displacement, point, duration, key, drag_end, anchor, viewport, neutral_scroll,
                                    neutral_rotation, trace, neutral_change)

    def _observe_action(self, stamp, ledger, current, targets, hover, cadence):
        action, frame = self._pending, stamp.frame
        if action is None:
            return self._reject("no_pending_action")
        trace = action.trace
        if trace.status == "observed":
            self._pending = None
            return None
        if not action.frame < frame <= trace.deadline_frame:
            self._end_pending("expired")
            return self._reject("action_expired")
        trace.note_observation(frame)
        receipt = ledger.last_receipt
        if (receipt.get("dropped") or receipt.get("replaced") or receipt.get("ok") is False
                or receipt.get("invalid_reason") not in (None, "duplicate_frame")
                or receipt.get("has_receipt") and not receipt.get("matched")
                or receipt.get("matched") is True and receipt.get("matched_tool") != "skip"
                and receipt.get("target_frame") != frame):
            self._end_pending("invalid_receipt")
            return self._reject("invalid_receipt")
        exposure = tuple(ledger.pre_input(f) for f in range(action.frame + 1, frame + 1))
        if not all(row.keys_known and row.buttons_known for row in exposure):
            self._end_pending("unknown_exposure")
            return self._reject("unknown_exposure")
        if action.key:
            keys = (action.key,)
            if any(row.buttons for row in exposure):
                self._end_pending("concurrent_input")
                return self._reject("concurrent_buttons")
            if any(row.keys not in ((), keys) for row in exposure):
                self._end_pending("concurrent_input")
                return self._reject("concurrent_keys")
            if not any(row.keys == keys for row in exposure):
                return self._reject("no_key_exposure")
            first = next(index for index, row in enumerate(exposure) if row.keys == keys)
            released = next((index for index in range(first + 1, len(exposure)) if not exposure[index].keys), None)
            if released is not None:
                if any(row.keys for row in exposure[released:]):
                    self._end_pending("concurrent_input")
                    return self._reject("concurrent_keys")
                trace.release_frame = action.frame + 1 + released
                trace.deadline_frame = min(action.frame + 40, max(action.frame + 8, trace.release_frame + 8))
                if frame > trace.deadline_frame:
                    self._end_pending("expired")
                    return self._reject("action_expired")
            effect = self._key_effect(action, current, frame)
        else:
            if any(row.keys for row in exposure) or action.point is None or not _inside(*action.point):
                return self._reject("pointer_unverified")
            x, y = action.point
            width, height = action.viewport
            if not any(row.pointer_known and row.pointer is not None
                       and abs(row.pointer[0] / width - x) <= .005
                       and abs(row.pointer[1] / height - y) <= .005 for row in exposure):
                return self._reject("pointer_unverified")
            effect = self._pointer_effect(action, current, targets, hover, exposure)
            if effect is None:
                return self._reject("pointer_no_effect")
        if effect is None:
            return None
        trace.effect_frame = frame
        self._end_pending("observed")
        return ObservedEffect(stamp, action.owner, 0., effect, (action.frame, frame), .90)

    def _key_effect(self, action: _Action, current: _Sample, frame: int) -> float | None:
        # Pixel trials have their own calibration and must not enter the native
        # control cache, which can carry verification across same-game restarts.
        if any(actor is not None and actor.handle_id == _DISCOVERY_ACTOR
               for actor in (action.before.actor, current.actor)):
            return None
        control = next((name for name, keys in self._candidates.items() if action.key in keys), None)
        if control is None:
            return self._reject("unmapped_key")
        before = action.before
        delta = current.offset(before)
        drift = action.drift
        compensated = False
        effect_type = "unknown"
        if delta is not None and action.neutral_scroll is not None:
            neutral_dx, neutral_dy, neutral_dt = action.neutral_scroll
            ratio = (current.elapsed_s - before.elapsed_s) / neutral_dt
            drift = neutral_dx * ratio, neutral_dy * ratio
        scroll_control = control.startswith("move_") or (control == "jump_btn" and before.ground is not None)
        if scroll_control and delta is None and action.neutral_scroll is not None:
            delta = current.scroll_offset(before)
            if delta is not None:
                neutral_dx, neutral_dy, neutral_dt = action.neutral_scroll
                ratio = (current.elapsed_s - before.elapsed_s) / neutral_dt
                drift = neutral_dx * ratio, neutral_dy * ratio
                compensated = True
        effect = None
        if control.startswith("move_") and delta is not None and drift is not None and action.neutral_scroll is not None:
            dx, dy = delta
            ux, uy = _DIRECTIONS[control[5:]]
            along, lateral = dx * ux + dy * uy, dx * uy + dy * ux
            prior = drift[0] * ux + drift[1] * uy
            if along >= _MIN_MOVE and along - abs(prior) >= .006 and abs(lateral) <= along * .5:
                effect = along
                effect_type = "translation"
            elif along < -_MIN_MOVE and along < prior - .006:
                self._calibration.pop((control, action.key), None)
        elif control.startswith("steer_") and delta is not None and action.drift is not None:
            px, py = action.drift
            dx, dy = delta
            norms = math.hypot(px, py) * math.hypot(dx, dy)
            if norms > .00012 and px * dx + py * dy > .55 * norms:
                turn = (px * dy - py * dx) / norms
                if turn * (-1 if control == "steer_left" else 1) >= .22:
                    effect = abs(turn)
                    effect_type = "curvature"
            if (effect is None and action.neutral_rotation is not None and abs(action.neutral_rotation) <= .08
                    and action.neutral_scroll is not None):
                angle = _rotation(before, current)
                ratio = (current.elapsed_s - before.elapsed_s) / action.neutral_scroll[2]
                if (angle is not None and angle * (-1 if control == "steer_left" else 1) >= .18
                        and abs(angle) - abs(action.neutral_rotation) * ratio >= .14):
                    effect = abs(angle)
                    effect_type = "rotation"
        elif (control == "jump_btn" and before.ground is not None and delta is not None
              and action.neutral_scroll is not None):
            if delta[1] < -.014 and abs(delta[0]) <= .18 and (
                drift is not None and abs(drift[1]) <= .01
            ):
                self._jump = (action, frame, -delta[1])
                effect = -delta[1]
                effect_type = "jump_impulse"
        elif control in ("timing_btn", "action_btn") and before.motion <= .012 and current.camera_still:
            if before.actor is not None:
                effect = self._local_change(before, current, before.actor.cx, before.actor.cy)
            elif control == "timing_btn" and before.gray is not None and current.gray is not None:
                # An independently verified change must be local, rather than a full-screen cut.
                fraction = float(np.mean(cv2.absdiff(before.gray, current.gray) >= 28))
                effect = fraction if .018 <= fraction <= .12 else None
            if action.neutral_change is None or effect is not None and effect <= 3 * action.neutral_change:
                effect = None
            if effect is not None:
                effect_type = "local_activation"
        if effect is not None:
            cal = self._calibration.setdefault((control, action.key), _Calibration())
            if (cal.latency != action.latency or cal.camera_compensated != compensated
                    or frame - cal.frame > EVIDENCE_TTL["verified_controls"]):
                cal.count = 0
                cal.samples.clear()
            cal.count = min(8, cal.count + 1)
            cal.frame, cal.latency = frame, action.latency
            cal.camera_compensated = compensated
            cal.samples.append(effect)
            if action.trace is not None:
                action.trace.effect_type = effect_type
            if cal.count >= 2:
                self._bind_control(self._stamp, control, action.key, effect_type, cal.count, frame,
                                   "camera_compensated" if compensated else "receipt_visual", cal.samples)
            if cal.count == 1:
                self._reject("single_sample_only")
        elif not (current.camera_still and before.camera_still) and not compensated:
            self._reject("camera_moving_uncomp")
        else:
            self._reject("below_baseline")
        return effect

    def _advance_jump(self, current: _Sample) -> None:
        if self._jump is None:
            return
        action, last, rise = self._jump
        delta = current.offset(action.before)
        elapsed = current.frame - action.frame
        if delta is None or elapsed > 16 or abs(delta[0]) > .015:
            self._jump = None
        elif (current.frame > last and current.ground is not None and action.before.ground is not None
              and abs(current.ground[2] - action.before.ground[2]) <= 1 and abs(delta[1]) < .012):
            if action.duration == 1:
                self._jump_arc = (elapsed, rise, action.before.actor.w)
            self._jump = None
        else:
            self._jump = (action, last, max(rise, -delta[1]))

    @staticmethod
    def _local_change(before: _Sample, current: _Sample, x: float, y: float) -> float | None:
        if before.gray is None or current.gray is None:
            return None
        w, h = _SIZE
        px, py = round(x * w), round(y * h)
        change = cv2.absdiff(before.gray, current.gray) >= 28
        patch = change[max(0, py - 7):py + 8, max(0, px - 8):px + 9]
        if not patch.size:
            return None
        area = float(patch.mean())
        background = (np.count_nonzero(change) - np.count_nonzero(patch)) / (w * h - patch.size)
        return area if area >= .12 and background <= .06 and area > 3 * background else None

    def _pointer_effect(self, action, current, targets, hover, exposure) -> float | None:
        x, y = action.point
        if not current.camera_still or not action.before.camera_still:
            return None
        if action.tool == "scroll":
            if hover and _covers(hover, x, y, .02):
                delta = action.params.get("dy")
                if type(delta) is int and delta and self._scroll_shift(action.before.gray, current.gray, hover, delta):
                    self._scrolled[hover.handle_id, "down" if delta > 0 else "up"] = current.frame
                    return 1.
            return None
        if not any(row.buttons for row in exposure):
            if hover and _covers(hover, x, y, .02) and any(
                row.pointer_known and row.pointer is not None for row in exposure
            ):
                return self._local_change(action.before, current, x, y)
            return None
        if not any(row.buttons == ("left",) for row in exposure):
            return None
        if any(row.buttons not in ((), ("left",)) for row in exposure):
            return None
        effect = self._local_change(action.before, current, x, y)
        if action.anchor is not None and action.drag_end is not None and _inside(*action.drag_end):
            target = next((t for t in targets if t.handle_id == action.anchor.handle_id), None)
            if target is not None:
                dx, dy = target.cx - action.anchor.cx, target.cy - action.anchor.cy
                planned_x, planned_y = action.drag_end[0] - x, action.drag_end[1] - y
                length = math.hypot(planned_x, planned_y)
                if length >= .018 and abs(dx * planned_y - dy * planned_x) < .015 * length:
                    if dx * planned_x + dy * planned_y >= .012 * length:
                        self._dragged[target.handle_id] = current.frame
                        effect = math.hypot(dx, dy)
        return effect

    @staticmethod
    def _scroll_shift(before, current, target, delta) -> bool:
        if before is None or current is None:
            return False
        w, h = _SIZE
        left, top, right, bottom = _bounds(target)
        a, b = max(0, round(left * w)), min(w, round(right * w))
        c, d = max(0, round(top * h)), min(h, round(bottom * h))
        if b - a < 6 or d - c < 10:
            return False
        old, new = before[c:d, a:b].astype(np.int16), current[c:d, a:b].astype(np.int16)
        unshifted = float(np.abs(old[3:-3] - new[3:-3]).mean())
        diff = cv2.absdiff(before, current)
        outside = int(diff.sum()) - int(diff[c:d, a:b].sum())
        if unshifted < 10 or outside > 5 * (diff.size - old.size):
            return False
        errors = {shift: float(np.abs(old[3 + shift:d - c - 3 + shift] - new[3:-3]).mean())
                  for shift in (-3, -2, -1, 1, 2, 3)}
        best = min(errors, key=errors.get)
        return best * delta > 0 and errors[best] < .55 * unshifted

    @staticmethod
    def _panel(gray, targets, stamp, cadence):
        text = tuple(t for t in targets if t.kind in {"ocr_button", "ocr_text"} and _inside(t.cx, t.cy))
        if gray is None or len(text) < 2:
            return None
        edge = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, _EDGE_KERNEL)
        _, edge = cv2.threshold(edge, 28, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 160:
            return None
        w, h = _SIZE
        regions = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
            x, y, width, height = cv2.boundingRect(contour)
            if not (.15 * w <= width <= .85 * w and .18 * h <= height <= .85 * h
                    and 0 < x < x + width < w and 0 < y < y + height < h
                    and cv2.contourArea(contour) >= .72 * width * height):
                continue
            covered = [t for t in text if x < t.cx * w < x + width and y < t.cy * h < y + height]
            if len(covered) < 2 or max(t.cy for t in covered) - min(t.cy for t in covered) < .08:
                continue
            handle = "online_panel_" + "_".join(str(round(v / 4)) for v in (x, y, width, height))
            regions.append((width * height, _region(handle, "ui_region", stamp, cadence,
                                                    ((x + width / 2) / w, (y + height / 2) / h),
                                                    (width / w, height / h))))
        return min(regions, key=lambda row: row[0])[1] if regions else None

    @staticmethod
    def _hover_target(targets, pointer, known, viewport, gray):
        if not known or gray is None or min(viewport) <= 0:
            return None
        x, y = (.5, .5) if pointer is None else (pointer[0] / viewport[0], pointer[1] / viewport[1])
        candidates = [target for target in targets if target.kind in {"ocr_button", "ocr_text", "ui_region"}
                      and _inside(target.cx, target.cy) and .012 <= target.w <= .75 and .012 <= target.h <= .75]
        return min(candidates, key=lambda t: (
            not _covers(t, x, y), t.kind != "ui_region", t.kind == "ocr_text", (t.cx - x) ** 2 + (t.cy - y) ** 2,
        ), default=None)

    def _probe_hint(self, out, current, targets, verified) -> None:
        if self._pending is not None or out.facts.get("input_effect_seen") != TriState.FALSE:
            return
        if any(t.kind in {"hazard", "ocr_button", "ui_region"} for t in targets):
            return
        for control in ("jump_btn", "timing_btn"):
            keys = self._candidates.get(control, ())
            if len(keys) != 1 or control in verified:
                continue
            key = keys[0]
            count, last = self._probes.get(key, (0, -100))
            if count >= 3 or current.frame - last < 16:
                continue
            if control == "jump_btn":
                if not self._grounded or current.actor is None or current.ground is None:
                    continue
                left, right, height = current.ground
                foot = current.actor.cx * _SIZE[0]
                x = round(foot)
                space = current.gray[max(0, height - 22):max(0, height - 8), x - 4:x + 5]
                if min(foot - left, right - foot) < 8 or not space.size or int(space.max()) - int(space.min()) > 22:
                    continue
            else:
                if current.motion > .012 or not any(t.kind == "entity" for t in targets):
                    continue
            out.inputs["probe_key"] = key
            return

    def note_probe(self, key: str, frame: int) -> None:
        count, _ = self._probes.get(key, (0, -100))
        self._probes[key] = count + 1, frame

    def _phase(self, out, stamp, targets, verified, track_frames, cadence) -> None:
        frame = stamp.frame
        timing = verified.get("timing_btn")
        eligible = tuple(t for t in targets if t.kind == "entity" and t.source_frame == frame)[:6]
        self._track_history.append((frame, {t.handle_id: (t.cx, t.cy) for t in eligible}))
        expected = (frame // cadence + 1) * cadence - frame
        if timing is None or timing["latency_frames"] != expected:
            return
        for target in eligible:
            samples = [(f, positions[target.handle_id]) for f, positions in self._track_history
                       if target.handle_id in positions]
            if track_frames:
                eid = int(target.handle_id[6:]) if target.handle_id.startswith("track_") and target.handle_id[6:].isdigit() else None
                actual = [(row.frame_idx, (x, y)) for row in track_frames[-18:]
                          if self._track_history[0][0] <= row.frame_idx <= frame
                          for entity, x, y, *_ in row.entities if entity == eid]
                if len(actual) >= len(samples) and actual[-1][0] == frame:
                    samples = actual
            if len(samples) < 5 or samples[-1][0] != frame:
                continue
            xs, ys = zip(*(position for _, position in samples))
            if max(xs) - min(xs) >= max(2 * (max(ys) - min(ys)), .035):
                values = xs
            elif max(ys) - min(ys) >= max(2 * (max(xs) - min(xs)), .035):
                values = ys
            else:
                continue
            low, high = min(values), max(values)
            for phase, sign in (("peak", 1), ("trough", -1)):
                extrema = [i for i in range(1, len(values) - 1)
                           if sign * (values[i] - values[i - 1]) >= .003
                           and sign * (values[i] - values[i + 1]) >= .003]
                if len(extrema) < 2 or abs(values[extrema[-1]] - values[extrema[-2]]) > .20 * (high - low):
                    continue
                relevant = {i + offset for i in extrema[-2:] for offset in (-1, 0, 1)}
                relevant.add(len(samples) - 1)
                indices = sorted(relevant)
                normalized = tuple((samples[i][0], min(1., max(-1., 2 * (values[i] - low) / (high - low) - 1)))
                                   for i in indices)
                if normalized[-1][0] - normalized[0][0] > 8 * cadence:
                    continue
                ready = _predict_phase(normalized, phase, frame, frame + expected + 1, 2) is not None
                out.facts["phase_window_ready"] = TriState.TRUE if ready else TriState.FALSE
                out.inputs["phase_evidence"] = {"source_frame": frame, "phase_source": target.handle_id,
                                                "action_control_id": "timing_btn", "latency_frames": expected,
                                                "samples": normalized, "target_phase": phase}
                if ready:
                    return

    def _target_evidence(self, out, stamp, targets, hero, current, brief, verified, capabilities, cadence):
        frame = stamp.frame
        nearby = tuple(t for t in targets if t.kind in {"entity", "hazard", "pickup", "ui_region"}
                       and t.source_frame == frame and _inside(t.cx, t.cy))
        if "mouse" in capabilities:
            clauses = re.split(r"[.!?;\n]", brief)
            if any(_FIRE.search(clause) and _POINTER.search(clause) and not _MENU.search(clause) for clause in clauses):
                labels = tuple(t for t in targets if t.kind == "ocr_text" and _AIM_LABEL.fullmatch(t.label.strip()))
                aim = tuple(
                    t.handle_id for t in nearby if t.vx is not None and t.vy is not None and (
                        t.kind == "hazard" or t.kind == "entity" and any(
                            abs(label.cx - t.cx) <= t.w / 2 + .025
                            and .0 <= t.cy - label.cy <= t.h / 2 + .035 for label in labels
                        )
                    )
                )
                if aim:
                    out.inputs["aim_evidence"] = {"handles": aim}
                elif not current.reused_picture:
                    out.inputs["aim_evidence"] = {}
            if _DRAG.search(brief):
                dragged = tuple(t.handle_id for t in nearby
                                if self._dragged.get(t.handle_id, -100) >= frame - EVIDENCE_TTL["drag_evidence"])
                if dragged:
                    source = min(self._dragged[handle] for handle in dragged)
                    out.inputs["drag_evidence"] = {"handles": dragged, "source_frame": source}
        if hero is None:
            return
        self._visits[int(hero.cx * 10), int(hero.cy * 10)] += 1
        self._movement(out, nearby, hero, verified)
        if out.facts.get("animation_active") == TriState.FALSE:
            grid = self._grid_directions(current.gray, nearby, hero, verified)
            if grid:
                out.inputs["grid_evidence"] = {"directions": grid, "actor_handle": hero.handle_id}
            else:
                self._proofs.pop("grid_evidence", None)
        self._platform(out, stamp, hero, current, verified, cadence, nearby)
        self._drive(out, stamp, hero, current.gray, verified, cadence)

    def _movement(self, out, targets, hero, verified) -> None:
        hazards = tuple(t for t in targets if t.kind == "hazard")
        goals = tuple(t for t in targets if t.kind in {"pickup", "entity"}
                      and .045 <= math.hypot(t.cx - hero.cx, t.cy - hero.cy) <= .45
                      and all(math.hypot(t.cx - h.cx, t.cy - h.cy) >= .12 for h in hazards))
        goal = min(goals, key=lambda t: (t.kind != "pickup", math.hypot(t.cx - hero.cx, t.cy - hero.cy)), default=None)
        options = []
        for direction, (dx, dy) in _DIRECTIONS.items():
            key = verified.get(f"move_{direction}")
            x, y = hero.cx + .075 * dx, hero.cy + .075 * dy
            if (key is None or not _inside(x, y) or any(
                math.hypot(x - h.cx, y - h.cy) < .14
                and math.hypot(x - h.cx, y - h.cy) < math.hypot(hero.cx - h.cx, hero.cy - h.cy)
                for h in hazards
            )):
                continue
            gain = 0. if goal is None else dx * (goal.cx - hero.cx) + dy * (goal.cy - hero.cy)
            options.append((gain - .025 * self._visits[int(x * 10), int(y * 10)], direction, key))
        if options:
            _, direction, key = max(options)
            out.inputs.update(observed_move_key=key, move_direction=direction)

    def _grid_directions(self, gray, targets, hero, verified) -> tuple[str, ...]:
        cols, rows = _grid_lines(gray, 1), _grid_lines(gray, 0)
        if not cols or not rows:
            return ()
        w, h = _SIZE
        x, y = hero.cx * w, hero.cy * h
        col = next((i for i in range(len(cols) - 1) if cols[i] < x < cols[i + 1]), None)
        row = next((i for i in range(len(rows) - 1) if rows[i] < y < rows[i + 1]), None)
        if col is None or row is None:
            return ()
        cells = []
        for r in range(max(0, row - 2), min(row + 3, len(rows) - 1)):
            for c in range(max(0, col - 2), min(col + 3, len(cols) - 1)):
                mx, my = (cols[c] + cols[c + 1]) / (2 * w), (rows[r] + rows[r + 1]) / (2 * h)
                if (r, c) == (row, col) or any(_covers(t, mx, my, .015) for t in targets):
                    continue
                patch = gray[rows[r] + 2:rows[r + 1] - 1, cols[c] + 2:cols[c + 1] - 1]
                if patch.size and int(patch.max()) - int(patch.min()) <= 14:
                    cells.append((r, c, mx, my, int(patch.flat[0])))
        if not cells:
            return ()
        common, frequency = Counter(cell[-1] // 8 for cell in cells).most_common(1)[0]
        if frequency < 3:
            return ()
        available = {(r, c): (mx, my) for r, c, mx, my, tone in cells if tone // 8 == common}
        choices = []
        for direction, (dx, dy) in _DIRECTIONS.items():
            key = verified.get(f"move_{direction}")
            cal = self._calibration.get((f"move_{direction}", key))
            binding = self.control_bindings.get((f"move_{direction}", key))
            distances = (tuple(cal.samples) if cal is not None else binding.samples
                         if binding is not None and binding.effect_type == "translation" else ())
            pitch = (cols[col + 1] - cols[col]) / w if dx else (rows[row + 1] - rows[row]) / h
            destination = available.get((row + dy, col + dx))
            if (destination is not None and len(distances) >= 2
                    and all(abs(distance - pitch) <= .25 * pitch for distance in distances)):
                mx, my = destination
                choices.append((self._visits[int(mx * 10), int(my * 10)], direction))
        return tuple(direction for _, direction in sorted(choices))

    def _platform(self, out, stamp, hero, current, verified, cadence, nearby) -> None:
        if (self._grounded < 1 or self._jump_arc is None or "jump_btn" not in verified or current.ground is None
                or current.gray is None or any(t.kind == "hazard" for t in nearby)):
            return
        air_frames, rise, actor_width = self._jump_arc
        x0, x1, y = current.ground
        w, h = _SIZE
        foot = hero.cx * w
        if (min(foot - x0, x1 - foot) < max(4, hero.w * w) or abs(hero.w - actor_width) > .25 * actor_width
                or hero.cy - rise - hero.h / 2 < .06):
            return
        top, bottom = round((hero.cy - rise - hero.h / 2) * h), round((hero.cy - hero.h / 2) * h)
        left, right = round((hero.cx - hero.w / 2) * w), round((hero.cx + hero.w / 2) * w)
        sky = current.gray[top:bottom, left:right + 1]
        if not sky.size or int(sky.max()) - int(sky.min()) > 22:
            return
        platform = _region("online_platform", "region", stamp, cadence,
                           ((x0 + x1) / (2 * w), y / h), ((x1 - x0) / w, 2 / h))
        out.targets += (platform,)
        out.inputs["jump_evidence"] = {"source_frame": stamp.frame, "actor_handle": hero.handle_id,
                                      "platform_handle": platform.handle_id, "jump_control_id": "jump_btn",
                                      "reachable": True, "landing_safe": True, "air_frames": air_frames,
                                      "hold_frames": {"tap": 1}}

    def _drive(self, out, stamp, hero, gray, verified, cadence) -> None:
        if not {"steer_left", "steer_right"} <= verified.keys() or self._drift is None:
            return
        dx, dy = self._drift
        if math.hypot(dx, dy) < .01 or abs(dx) > .60 * abs(dy):
            return
        w, h = _SIZE
        x, y = round(hero.cx * w), round(hero.cy * h)
        ahead = y + (-8 if dy < 0 else 8)
        if not (2 <= min(ahead, y) and max(ahead, y) < h - 2 and 4 <= x < w - 4):
            return
        walls = []
        for row in (y, ahead):
            signal = np.abs(np.diff(gray[row - 1:row + 2].astype(np.int16), axis=1)).min(axis=0)
            edges = np.flatnonzero(signal >= 28) + 1
            left = max((int(edge) for edge in edges if edge < x - 3), default=0)
            right = min((int(edge) for edge in edges if edge > x + 3), default=w)
            if not 0 < left < right < w or not max(14, 3 * hero.w * w) <= right - left <= w * .55:
                return
            walls.append((left, right))
        (left, right), (front_left, front_right) = walls
        if abs((right - left) - (front_right - front_left)) > 5:
            return
        midpoint, front = (left + right) / 2, (front_left + front_right) / 2
        if min(x - left, right - x, x - front_left, front_right - x) <= max(4, hero.w * w):
            return
        lane = _region("online_lane", "region", stamp, cadence, (midpoint / w, (y + ahead) / (2 * h)),
                       ((right - left) / w, abs(ahead - y) / h))
        sign = 1 if dy < 0 else -1
        out.targets += (lane,)
        out.inputs["drive_evidence"] = {
            "source_frame": stamp.frame, "vehicle_handle": hero.handle_id, "lane_handle": lane.handle_id,
            "steering_confirmed": True, "steer_sign": sign, "safe_frames": 1,
            "lane_error": max(-1., min(1., (midpoint - x) / ((right - left) / 2))),
            "heading_error": max(-1., min(1., ((front - midpoint) / 8 - dx / abs(dy)) / 2)),
            "left_control_id": "steer_left", "right_control_id": "steer_right",
        }
