"""Multi-channel Progress Ledger — separates `action_accepted` from `effect_observed`."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Mapping

from .contracts import FrameStamp, FrameView


@dataclass(frozen=True)
class ProgressEvent:
    channel: str
    before: float
    after: float
    frame_window: tuple[int, int]
    decision_id: int | None
    confidence: float


@dataclass(frozen=True)
class ObservedEffect:
    """An independently measured response to known input within one scene."""

    stamp: FrameStamp
    decision_id: int
    before: float
    after: float
    frame_window: tuple[int, int]
    confidence: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "frame_window", tuple(self.frame_window))


class ProgressLedger:
    """Bounded per-episode progress event log attributed strictly to matched non-skip actions."""

    def __init__(self, max_events: int = 256) -> None:
        self._events: deque[ProgressEvent] = deque(maxlen=max_events)
        self._prev_view: FrameView | None = None
        self._pending_effect: tuple[int, int] | None = None

    def reset(self) -> None:
        self._events.clear()
        self._prev_view = None
        self._pending_effect = None

    def observe(
        self, view: FrameView, receipt: Mapping[str, Any], *, effect: ObservedEffect | None = None,
    ) -> tuple[ProgressEvent, ...]:
        emitted: list[ProgressEvent] = []
        prev = self._prev_view
        self._prev_view = view

        if prev is None:
            return ()
        if prev.stamp.episode_epoch != view.stamp.episode_epoch:
            self.reset()
            self._prev_view = view
            return ()
        if view.stamp.frame <= prev.stamp.frame:
            self._prev_view = prev
            return ()

        same_scene = prev.stamp.same_generation(view.stamp)
        if not same_scene or receipt.get("dropped") or receipt.get("ok") is False:
            self._pending_effect = None
        fw = (prev.stamp.frame, view.stamp.frame)
        target = receipt.get("target_frame")
        source = receipt.get("source_frame")
        decision_id = receipt.get("matched_decision_id")
        matched_tool = receipt.get("matched_tool")
        accepted = (
            same_scene
            and receipt.get("matched") is True
            and receipt.get("ok") is True
            and not receipt.get("dropped")
            and type(target) is int and type(source) is int and source == fw[0] < target <= fw[1]
            and type(decision_id) is int
            and isinstance(matched_tool, str)
        )
        if accepted:
            emitted.append(
                ProgressEvent("action_accepted", 0.0, 1.0, (source, target), decision_id, 1.0)
            )

        if self._pending_effect is not None:
            owner, applied = self._pending_effect
            # Inputs taking effect at this frame run after its image was drawn.
            # Earlier replacements make the intervening exposure ambiguous.
            overlaps = accepted and matched_tool != "skip" and target < view.stamp.frame
            if effect is not None and (
                not overlaps
                and len(effect.frame_window) == 2
                and effect.stamp == view.stamp and effect.decision_id == owner
                and applied <= effect.frame_window[0] < effect.frame_window[1] == view.stamp.frame <= applied + 8
                and math.isfinite(effect.before) and math.isfinite(effect.after) and effect.before != effect.after
                and 0.0 < effect.confidence <= 1.0
            ):
                emitted.append(ProgressEvent(
                    "effect_observed", effect.before, effect.after, effect.frame_window, owner, effect.confidence,
                ))
                self._pending_effect = None
            elif view.stamp.frame >= applied + 8:
                self._pending_effect = None
        if accepted and matched_tool != "skip":
            self._pending_effect = None if matched_tool == "wait" else (decision_id, target)

        if same_scene:
            for channel, key, threshold in (
                ("motion", "motion_ratio", 0.015),
                ("hazard", "ttc_alert_count", 1.0),
                ("timer", "elapsed_s", 0.001),
                ("resource", "resource_count", 1.0),
            ):
                before = prev.metrics.get(key)
                after = view.metrics.get(key)
                if before is not None and after is not None and math.isfinite(before) and math.isfinite(after):
                    if abs(after - before) >= threshold:
                        emitted.append(ProgressEvent(channel, before, after, fw, None, 0.8))
        else:
            emitted.append(
                ProgressEvent(
                    channel="scene_transition",
                    before=float(prev.stamp.scene_epoch),
                    after=float(view.stamp.scene_epoch),
                    frame_window=fw,
                    decision_id=None,
                    confidence=0.90,
                )
            )

        self._events.extend(emitted)
        return tuple(emitted)

    def recent(self, limit: int = 8) -> tuple[ProgressEvent, ...]:
        if limit <= 0:
            return ()
        return tuple(list(self._events)[-limit:])
