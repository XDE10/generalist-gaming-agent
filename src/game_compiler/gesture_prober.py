"""Bounded, receipt-calibrated gesture proposals for the GGA input protocol."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal

from gga.inputs import drag_moves
from gga.lockstep import FPS
from gga.protocol import BUTTONS, MAX_STEPS, valid_key

from .contracts import ActionProposal

GestureKind = Literal[
    "hold_release_mouse",
    "hold_release_key",
    "throttle_sustain",
    "drag_vector",
    "aim_hold_fire",
]

_HOLD_LADDER = (3, 6, 10, 14)
_MAX_HOLD_FRAMES = 24
_MAX_THROTTLE_FRAMES = 16
_GROWTH_ALPHA = 0.25


@dataclass(frozen=True)
class GestureOutcome:
    kind: GestureKind
    duration_frames: int
    visual_delta: float
    score_delta: float
    receipt_ok: bool
    frame: int


def _valid_key(key: str) -> bool:
    return valid_key(key) and len(key) <= 32


def _point(
    xy: tuple[float, float], viewport: tuple[int, int], *, inset: int = 0,
) -> tuple[int, int] | None:
    x, y = xy
    width, height = viewport
    if width <= 2 * inset or height <= 2 * inset or not (isfinite(x) and isfinite(y)):
        return None
    return (
        round(min(max(x, inset), width - 1 - inset)),
        round(min(max(y, inset), height - 1 - inset)),
    )


def _hold_sequence(
    kind: GestureKind,
    duration: int,
    *,
    keys: tuple[str, ...] = (),
    buttons: tuple[str, ...] = (),
    point: tuple[int, int] | None = None,
) -> ActionProposal:
    hold: dict[str, Any] = {"keys": keys, "buttons": buttons, "duration_frames": duration}
    if point is not None:
        hold["x"], hold["y"] = point
    release = {"keys": [], "buttons": [], "duration_frames": 0}
    return ActionProposal("sequence", {"steps": [hold, release]}, duration, kind)


class GeneralistGestureController:
    """Plan finite inputs and learn growth from caller-supplied measurements."""

    def __init__(self, *, max_hold_frames: int = 20, max_history: int = 128):
        self._max_hold_frames = min(_MAX_HOLD_FRAMES, max(1, int(max_hold_frames)))
        self._hold_ladder = tuple(dict.fromkeys(
            min(frames, self._max_hold_frames) for frames in _HOLD_LADDER
        ))
        self._history: deque[GestureOutcome] = deque(maxlen=max(0, int(max_history)))
        self._probe_indices: dict[GestureKind, int] = {}
        self.growth_rate_px_per_frame: float | None = None

    def on_new_game(self) -> None:
        self.growth_rate_px_per_frame = None
        self._probe_indices.clear()
        self._history.clear()

    def on_restart(self) -> None:
        """Preserve same-game calibration and probe progress. GGA owns program timing."""

    def propose_hold_release(
        self,
        *,
        key: str | None = None,
        mouse_xy: tuple[float, float] | None = None,
        target_distance_px: float | None = None,
        viewport: tuple[int, int] = (1280, 720),
        hazard_imminent: bool = False,
    ) -> ActionProposal | None:
        if hazard_imminent or (key is None) == (mouse_xy is None):
            return None

        if mouse_xy is not None:
            point = _point(mouse_xy, viewport)
            if point is None:
                return None
            kind: GestureKind = "hold_release_mouse"
        elif key is not None and _valid_key(key):
            point = None
            kind = "hold_release_key"
        else:
            return None

        rate = self.growth_rate_px_per_frame
        if rate is not None and target_distance_px is not None and isfinite(target_distance_px):
            duration = round(min(self._max_hold_frames, max(2, target_distance_px / rate)))
        else:
            index = self._probe_indices.get(kind, 0)
            if index >= len(self._hold_ladder):
                return None
            duration = self._hold_ladder[index]
            self._probe_indices[kind] = index + 1

        return _hold_sequence(
            kind, duration, keys=(key,) if key is not None else (),
            buttons=("left",) if point is not None else (), point=point,
        )

    def propose_throttle_sustain(
        self,
        *,
        throttle_key: str,
        steer_key: str | None = None,
        hold_frames: int = 8,
        hazard_imminent: bool = False,
    ) -> ActionProposal | None:
        if hazard_imminent:
            return None
        keys = (throttle_key,) if steer_key is None else (throttle_key, steer_key)
        if not all(_valid_key(key) for key in keys):
            return None
        duration = min(self._max_hold_frames, _MAX_THROTTLE_FRAMES, max(4, int(hold_frames)))
        return _hold_sequence("throttle_sustain", duration, keys=keys)

    def propose_drag_vector(
        self,
        *,
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
        viewport: tuple[int, int],
        steps: int = 4,
        hazard_imminent: bool = False,
    ) -> ActionProposal | None:
        """Fit the native drag to the requested frame horizon when possible."""
        if hazard_imminent:
            return None
        start = _point(start_xy, viewport, inset=1)
        end = _point(end_xy, viewport, inset=1)
        if start is None or end is None:
            return None
        x, y = start
        x2, y2 = end
        move_frames = 0 if start == end else drag_moves(x, y, x2, y2)
        if move_frames + 2 > MAX_STEPS:  # The gateway adds a press and release.
            return None
        hold_frames = min(self._max_hold_frames, max(1, int(steps) - move_frames))
        return ActionProposal(
            "drag", {"x": x, "y": y, "x2": x2, "y2": y2, "hold_ms": round(1000 * hold_frames / FPS)},
            hold_frames + move_frames, "drag_vector",
        )

    def propose_aim_hold_fire(
        self,
        *,
        target_xy: tuple[float, float],
        target_vxy: tuple[float, float] = (0.0, 0.0),
        move_key: str | None = None,
        fire_button: str = "left",
        hold_frames: int = 4,
        lead_frames: float = 2.0,
        viewport: tuple[int, int] = (1280, 720),
        hazard_imminent: bool = False,
    ) -> ActionProposal | None:
        """Aim using a target velocity measured in pixels per GGA frame."""
        if hazard_imminent or fire_button not in BUTTONS or (move_key is not None and not _valid_key(move_key)):
            return None
        x, y = target_xy
        vx, vy = target_vxy
        point = _point((x + vx * lead_frames, y + vy * lead_frames), viewport)
        if point is None:
            return None
        return _hold_sequence(
            "aim_hold_fire", min(self._max_hold_frames, max(1, int(hold_frames))),
            keys=(move_key,) if move_key is not None else (), buttons=(fire_button,), point=point,
        )

    def record_outcome(self, outcome: GestureOutcome, *, measured_extent_px: float | None = None) -> None:
        """Record one outcome. Supply an extent when it measures growth over the hold."""
        self._history.append(outcome)
        if (
            outcome.receipt_ok is True and outcome.duration_frames > 0
            and measured_extent_px is not None and isfinite(measured_extent_px) and measured_extent_px > 1.0
        ):
            sample = measured_extent_px / outcome.duration_frames
            rate = self.growth_rate_px_per_frame
            self.growth_rate_px_per_frame = sample if rate is None else rate + _GROWTH_ALPHA * (sample - rate)

    def stats(self) -> dict[str, Any]:
        """Summarize recent receipts and receipt-backed visual and score progress."""
        by_kind: dict[GestureKind, dict[str, int]] = {}
        for outcome in self._history:
            counts = by_kind.setdefault(outcome.kind, {
                "count": 0, "receipts_ok": 0, "visual_progress": 0, "score_progress": 0,
            })
            counts["count"] += 1
            if outcome.receipt_ok is True:
                counts["receipts_ok"] += 1
                counts["visual_progress"] += int(outcome.visual_delta > 0)
                counts["score_progress"] += int(outcome.score_delta > 0)
        return {
            "history_size": len(self._history),
            "growth_rate_px_per_frame": self.growth_rate_px_per_frame,
            "outcomes_by_kind": by_kind,
        }
