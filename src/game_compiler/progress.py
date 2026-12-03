"""Multi-channel Progress Ledger — separates `action_accepted` from `effect_observed`."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
import hashlib
import math
import re
from typing import Any, Mapping

from .contracts import FrameStamp, FrameView, TriState


_HUD_AGE = 16
_HUD_SAMPLE_GAP = 40
_EFFECT_FRAMES = 8
_HUD_LABELS = {
    "score_delta": r"(?:score|points?|pts)",
    "best_score_delta": r"(?:best(?:\s+score)?|hi(?:gh)?[\s-]*score|record\s+score)",
    "resource_delta": r"(?:resource(?:s)?|coins?|gold|cash|credits?|energy|ammo|fuel|gems?|mana)",
    "health_delta": r"(?:health|hp|hearts?)",
    "lives_delta": r"(?:life|lives)",
    "wave_delta": r"(?:wave|round)",
    "level_delta": r"(?:level|stage)",
    "objective_count_delta": r"(?:objectives?(?:\s+(?:cleared|completed))?|goals?\s+(?:cleared|completed))",
}
_HUD_INTEGER = r"([0-9]{1,12}|[0-9]{1,3}(?:,[0-9]{3}){1,3})"
_HUD_NUMBER = re.compile(rf"^{_HUD_INTEGER}$")
_HUD_PATTERNS = {
    channel: re.compile(rf"^({label})\s*[:=]?\s*(?:{_HUD_INTEGER})?(?:\s*/\s*[0-9]+)?$", re.I)
    for channel, label in _HUD_LABELS.items()
}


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


@dataclass(frozen=True)
class HUDReading:
    label: str
    value: int
    frame: int
    x: float
    y: float
    w: float
    h: float
    confidence: float
    anchor_id: str
    raw_text_hash: str
    monotonicity: str

    def same_region(self, other: HUDReading) -> bool:
        return (
            self.label == other.label
            and abs(self.x - other.x) <= min(.025, (self.w + other.w) / 3)
            and abs(self.y - other.y) <= min(.018, (self.h + other.h) / 3)
            and .55 <= self.h / other.h <= 1.8
        )


class NumericHUDTracker:
    """Read explicitly labeled edge counters from distinct, current OCR snapshots."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._episode: int | None = None
        self.best_score: int | None = None
        self.reset_scene()

    def reset_scene(self, first_frame: int = -1) -> None:
        self._generation: tuple[int, int, int] | None = None
        self._scene_start = first_frame
        self._last_frame = -1
        self._readings: dict[str, HUDReading] = {}
        self._current: dict[str, HUDReading] = {}

    @property
    def readings(self) -> Mapping[str, HUDReading]:
        """Fresh, uniquely labeled counters keyed by semantic name."""
        return {channel.removesuffix("_delta"): item for channel, item in self._current.items()}

    @property
    def known(self) -> dict[str, TriState]:
        return {channel: TriState.TRUE if channel in self._current else TriState.UNKNOWN
                for channel in _HUD_LABELS}

    @property
    def source_stamp(self) -> tuple[tuple[int, int, int] | None, int]:
        return self._generation, self._last_frame

    def observe(self, stamp: FrameStamp, ocr_result: Any) -> tuple[ProgressEvent, ...]:
        """Return same-region comparisons, including unchanged readings for drift checks."""
        if self._episode != stamp.episode_epoch:
            self.reset()
            self._episode = stamp.episode_epoch
        if self._generation is not None and self._generation[:2] != (stamp.episode_epoch, stamp.scene_epoch):
            self.reset_scene(stamp.frame)
        self._current = {key: item for key, item in self._current.items() if stamp.frame - item.frame <= _HUD_AGE}
        if ocr_result is None:
            return ()
        source = ocr_result.stamp
        if (source.episode_epoch != stamp.episode_epoch or source.source_frame < self._scene_start
                or not 0 <= stamp.frame - source.source_frame <= _HUD_AGE):
            return ()
        generation = stamp.episode_epoch, stamp.scene_epoch, source.menu_epoch
        if generation != self._generation:
            if self._generation is not None and source.menu_epoch < self._generation[2]:
                return ()
            self._readings.clear()
            self._current.clear()
            self._last_frame = -1
            self._generation = generation
        frame = source.source_frame
        if frame <= self._last_frame:
            return ()
        self._last_frame = frame
        found = self._locate(ocr_result.boxes, frame)
        previous = self._readings
        for channel, item in found.items():
            old = previous.get(channel)
            if old is not None and old.same_region(item) and 0 < frame - old.frame <= _HUD_SAMPLE_GAP:
                found[channel] = replace(item, anchor_id=old.anchor_id)
        self._readings = found
        self._current = found
        observed = [found[channel].value for channel in ("score_delta", "best_score_delta") if channel in found]
        if observed:
            self.best_score = max(observed if self.best_score is None else (*observed, self.best_score))
        return tuple(
            ProgressEvent(channel, old.value, item.value, (old.frame, frame), None,
                          min(old.confidence, item.confidence))
            for channel, item in found.items()
            if (old := previous.get(channel)) is not None and old.same_region(item)
            and 0 < frame - old.frame <= _HUD_SAMPLE_GAP
        )

    @staticmethod
    def _locate(boxes: Any, frame: int) -> dict[str, HUDReading]:
        boxes = tuple(
            box for box in boxes[:48]
            if .82 <= box.conf <= 1 and 0 <= box.cx <= 1 and 0 <= box.cy <= 1
            and 0 < box.w <= .42 and 0 < box.h <= .10
            and (box.cy <= .22 or box.cy >= .83 or box.cx <= .15 or box.cx >= .85)
        )
        nearby_numbers = [(box, match[1]) for box in boxes if (match := _HUD_NUMBER.fullmatch(box.text.strip()))]
        found: dict[str, list[HUDReading]] = defaultdict(list)
        for box in boxes:
            label = box.text.strip()
            if len(label) > 40:
                continue
            for channel, pattern in _HUD_PATTERNS.items():
                match = pattern.fullmatch(label)
                if match is None:
                    continue
                value = match[2]
                numeric = box
                if value is None:
                    right = box.cx + box.w / 2
                    neighbors = [(digit, text) for digit, text in nearby_numbers
                                 if -.01 <= digit.cx - digit.w / 2 - right <= .065
                                 and abs(digit.cy - box.cy) <= min(.018, max(digit.h, box.h) / 2)]
                    if len(neighbors) != 1:
                        continue
                    numeric, value = neighbors[0]
                semantic = channel.removesuffix("_delta")
                normalized_label = re.sub(r"[\s-]+", "_", match[1].lower())
                anchor = f"{semantic}:{round(numeric.cx * 40)}:{round(numeric.cy * 50)}"
                digest = hashlib.blake2s(f"{label}|{value}".encode("utf-8"), digest_size=6).hexdigest()
                found[channel].append(HUDReading(
                    normalized_label, int(value.replace(",", "")), frame, numeric.cx, numeric.cy,
                    numeric.w, numeric.h, min(numeric.conf, box.conf), anchor, digest,
                    "monotone_up" if semantic == "best_score" else "non_monotone",
                ))
                break
        # Multiple simultaneously visible counters of a channel have ambiguous ownership.
        return {channel: readings[0] for channel, readings in found.items() if len(readings) == 1}


@dataclass
class _Attempt:
    skill: str
    option: str | None
    context: str | None
    issued: int
    accepted: bool = False
    effect: bool = False
    scored: bool = False
    harm: bool = False


@dataclass
class _Credit:
    successes: float = 0.
    failures: float = 0.
    updated_frame: int = 0
    blocked_until: int = -1

    def discounted(self, frame: int) -> tuple[float, float]:
        weight = 0.5 ** (max(0, frame - self.updated_frame) / 240)
        return self.successes * weight, self.failures * weight


class SkillPortfolioBandit:
    """Discounted Beta-Bernoulli credit with a skeptical prior and a shadow arm."""

    def __init__(self, *, mode: str = "active", stall_attempts: int = 3, outcome_frames: int = 72) -> None:
        if stall_attempts < 1 or outcome_frames < 1:
            raise ValueError("bandit windows must be positive")
        if mode not in {"shadow", "active"}:
            raise ValueError("bandit mode must be shadow or active")
        self.mode = mode
        self._stall_attempts = stall_attempts
        self._outcome_frames = outcome_frames
        self.reset()

    def reset(self) -> None:
        self._pending: dict[int, _Attempt] = {}
        self._credits: dict[tuple[str | None, str], _Credit] = {}
        self.clear_stall()

    @property
    def stalled(self) -> bool:
        return self.mode == "active" and self.shadow_stalled

    @property
    def shadow_stalled(self) -> bool:
        return self._dry_trials >= self._stall_attempts

    def discard_pending(self) -> None:
        self._pending.clear()
        self.clear_stall()

    def clear_stall(self) -> None:
        self._dry_trials = 0

    def record_action(
        self, decision_id: int, skill_id: str, frame: int, *,
        option_id: str | None = None, context: str | None = None, actionable: bool = True,
    ) -> None:
        # Waiting, release-only safety actions and repeated receipts are not
        # failed attempts. Acceptance still requires a matched progress receipt.
        if not actionable or decision_id in self._pending:
            return
        if len(self._pending) >= 32:
            self._pending.pop(next(iter(self._pending)))
        self._pending.setdefault(decision_id, _Attempt(skill_id, option_id, context, frame))

    def observe(self, events: tuple[ProgressEvent, ...], frame: int) -> None:
        for event in events:
            attempt = self._pending.get(event.decision_id)
            if attempt is None:
                continue
            if event.channel == "action_accepted":
                attempt.accepted = True
            elif event.channel in ("effect_observed", "action_effect") and event.before != event.after:
                attempt.effect = True
            elif event.channel == "score_delta" and event.after > event.before:
                attempt.scored = True
            elif event.channel in ("health_delta", "lives_delta") and event.after < event.before:
                attempt.harm = True
        for decision_id, attempt in tuple(self._pending.items()):
            if not attempt.scored and frame - attempt.issued < self._outcome_frames:
                continue
            del self._pending[decision_id]
            if not attempt.accepted:
                continue
            success = attempt.scored and not attempt.harm
            self._dry_trials = 0 if success else self._dry_trials + 1
            # Only receipt-bound scoring is a full success. A mechanical response
            # without gain is neutral with respect to the prior mean of 0.4.
            positive, negative = ((1., 0.) if success else (0., 1.) if attempt.harm
                                  else (.2, .3) if attempt.effect else (0., .5))
            for name in dict.fromkeys((attempt.skill, attempt.option)):
                if name is None:
                    continue
                key = attempt.context, name
                if key not in self._credits and len(self._credits) >= 64:
                    self._credits.pop(next(iter(self._credits)))
                credit = self._credits.setdefault(key, _Credit())
                successes, failures = credit.discounted(frame)
                credit.successes, credit.failures = successes + positive, failures + negative
                credit.updated_frame = frame
                if success:
                    credit.blocked_until = -1
                elif self.shadow_stalled:
                    credit.blocked_until = frame + 48

    def preferences(self, frame: int, *, context: str | None = None) -> dict[str, float]:
        """Expose posterior credit to the policy only in active mode."""
        return self.shadow_preferences(frame, context=context) if self.mode == "active" else {}

    def shadow_preferences(self, frame: int, *, context: str | None = None) -> dict[str, float]:
        """Report posterior uplift from Beta(4, 6), plus bounded stall backoff."""
        scores = {}
        for (bucket, name), credit in self._credits.items():
            if bucket != context:
                continue
            successes, failures = credit.discounted(frame)
            uplift = (4. + successes) / (10. + successes + failures) - .4
            scores[name] = uplift - (1.5 if frame < credit.blocked_until else 0.)
        return scores


class ProgressLedger:
    """Bounded per-episode progress event log attributed strictly to matched non-skip actions."""

    def __init__(self, max_events: int = 256) -> None:
        self._events: deque[ProgressEvent] = deque(maxlen=max_events)
        self.hud = NumericHUDTracker()
        self._hud_exposure: deque[tuple[int, int, int | None, int | None, bool]] = deque(maxlen=32)
        self._hud_quiet: dict[str, int] = {}
        self._hud_drift: set[str] = set()
        self._pending_score: ProgressEvent | None = None
        self._scene_start = -1
        self._prev_view: FrameView | None = None
        self._pending_effect: tuple[int, int] | None = None

    def reset(self) -> None:
        self._events.clear()
        self._prev_view = None
        self._pending_effect = None
        self.hud.reset()
        self._reset_hud()

    def _reset_hud(self, first_frame: int = -1) -> None:
        self.hud.reset_scene(first_frame)
        self._hud_exposure.clear()
        self._hud_quiet.clear()
        self._hud_drift.clear()
        self._pending_score = None
        self._scene_start = first_frame

    def _numeric_events(self, stamp: FrameStamp, ocr_result: Any, emitted: list[ProgressEvent]) -> None:
        if ocr_result is not None and ocr_result.stamp.source_frame < self._scene_start:
            ocr_result = None
        previous_source = self.hud.source_stamp
        deltas = self.hud.observe(stamp, ocr_result)
        if self.hud.source_stamp != previous_source:
            continuous = {event.channel for event in deltas}
            for channel in _HUD_LABELS.keys() - continuous:
                self._hud_quiet.pop(channel, None)
            if "score_delta" not in continuous:
                self._pending_score = None
        for delta in deltas:
            before, after = delta.frame_window
            spans = tuple(row for row in self._hud_exposure if row[0] < after and row[1] > before)
            # The input applied after drawing the image at `after` belongs to the next image interval.
            actions = tuple((applied, owner) for _, _, applied, owner, _ in self._hud_exposure
                            if applied is not None and before <= applied < after)
            older = any(applied is not None and before - _EFFECT_FRAMES < applied < before
                        for _, _, applied, _, _ in self._hud_exposure)
            trusted = bool(spans) and spans[0][0] <= before and spans[-1][1] >= after and all(row[4] for row in spans)
            channel = delta.channel
            if trusted and not actions and not older:
                if delta.after == delta.before:
                    self._hud_quiet[channel] = after
                else:
                    self._hud_drift.add(channel)
            if channel == "score_delta" and self._pending_score is not None:
                candidate, self._pending_score = self._pending_score, None
                if delta.before == candidate.after and delta.after >= delta.before and channel not in self._hud_drift:
                    emitted.append(candidate)
                elif delta.after < delta.before:
                    self._hud_quiet.pop(channel, None)
            if delta.after == delta.before:
                continue
            owner = None
            if trusted and len(actions) == 1 and not older and channel not in self._hud_drift:
                applied, candidate = actions[0]
                tight_window = after - applied <= _EFFECT_FRAMES
                if channel == "score_delta" and delta.after > delta.before:
                    quiet = before - _HUD_SAMPLE_GAP <= self._hud_quiet.get(channel, -100) <= before
                    local_effect = any(
                        event.channel == "effect_observed" and event.decision_id == candidate
                        and applied <= event.frame_window[0] < event.frame_window[1] <= min(after, applied + _EFFECT_FRAMES)
                        for group in (emitted, self._events) for event in group
                    )
                    if local_effect or (quiet and tight_window):
                        owner = candidate
                elif tight_window and channel in ("health_delta", "lives_delta", "resource_delta"):
                    owner = candidate
            observed = ProgressEvent(channel, delta.before, delta.after, delta.frame_window, owner, delta.confidence)
            if channel == "score_delta" and owner is not None:
                # Confirm the OCR gain in the next distinct reading before crediting the action.
                self._pending_score = observed
            else:
                emitted.append(observed)

    def observe(
        self, view: FrameView, receipt: Mapping[str, Any], *, effect: ObservedEffect | None = None,
        ocr_result: Any = None,
    ) -> tuple[ProgressEvent, ...]:
        emitted: list[ProgressEvent] = []
        prev = self._prev_view
        self._prev_view = view
        if view.facts.get("gameplay_confirmed") != TriState.TRUE:
            ocr_result = None

        if prev is None:
            self._scene_start = view.stamp.frame
            self._numeric_events(view.stamp, ocr_result, emitted)
            return ()
        if prev.stamp.episode_epoch != view.stamp.episode_epoch:
            self.reset()
            self._prev_view = view
            self._scene_start = view.stamp.frame
            self._numeric_events(view.stamp, ocr_result, emitted)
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

        if not same_scene:
            self._reset_hud(view.stamp.frame)
        else:
            starts_action = accepted and matched_tool not in ("skip", "wait")
            self._hud_exposure.append((*fw, target if starts_action else None,
                                       decision_id if starts_action else None, accepted))
        self._numeric_events(view.stamp, ocr_result, emitted)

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
