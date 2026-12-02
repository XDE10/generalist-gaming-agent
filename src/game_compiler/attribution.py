"""Online attribution of observed outcomes to mechanism-independent entity classes."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from json import dumps
from math import comb, isfinite
from numbers import Integral
from types import MappingProxyType


_EPSILON = 1e-9


@dataclass(frozen=True)
class EntitySignature:
    """Stable key derived upstream from appearance and motion buckets."""

    sig_key: str

    def __post_init__(self) -> None:
        if not isinstance(self.sig_key, str) or not self.sig_key.strip():
            raise ValueError("sig_key must be a nonempty string")

    @classmethod
    def from_buckets(cls, appearance_bucket: str, dynamics_bucket: str) -> EntitySignature:
        """Compose pre-bucketed appearance and dynamics into a stable key."""
        buckets = (appearance_bucket, dynamics_bucket)
        if not all(isinstance(bucket, str) and bucket.strip() for bucket in buckets):
            raise ValueError("appearance and dynamics buckets must be nonempty strings")
        return cls(dumps(buckets, separators=(",", ":")))


@dataclass(frozen=True)
class RoleBelief:
    p_reward: float = 0.5
    p_hazard: float = 0.5
    confidence: float = 0.0
    exposure_count: int = 0
    noop_baseline_count: int = 0
    role: str = "unknown"


def _validate_window(start_frame: int, end_frame: int, score_delta: float, health_delta: float) -> None:
    if not isinstance(start_frame, Integral) or not isinstance(end_frame, Integral):
        raise ValueError("outcome windows require integral frame timestamps")
    if start_frame < 0 or end_frame <= start_frame:
        raise ValueError("outcome windows must span at least one frame")
    if not isfinite(score_delta) or not isfinite(health_delta):
        raise ValueError("outcome deltas must be finite")


@dataclass(frozen=True)
class ExposureEvent:
    """Outcome measured during a half-open window following an entity exposure."""

    signature: EntitySignature | str
    start_frame: int
    end_frame: int
    score_delta: float = 0.0
    health_delta: float = 0.0
    terminal: bool = False
    kind: str = "contact"

    def __post_init__(self) -> None:
        _validate_window(self.start_frame, self.end_frame, self.score_delta, self.health_delta)
        if not isinstance(self.signature, EntitySignature):
            object.__setattr__(self, "signature", EntitySignature(self.signature))
        if self.kind not in {"contact", "click", "action"}:
            raise ValueError("kind must be contact, click, or action")


@dataclass(frozen=True)
class NoOpInterval:
    """Outcome over a half-open window verified to contain no action or contact."""

    start_frame: int
    end_frame: int
    score_delta: float = 0.0
    health_delta: float = 0.0
    terminal: bool = False

    def __post_init__(self) -> None:
        _validate_window(self.start_frame, self.end_frame, self.score_delta, self.health_delta)


@dataclass(frozen=True)
class _Counts:
    observed: int = 0
    compared: int = 0
    controls: int = 0
    compared_controls: int = 0
    rewards: int = 0
    hazards: int = 0
    damage_hits: int = 0
    control_hazards: int = 0

    def __add__(self, other: _Counts) -> _Counts:
        return _Counts(
            observed=self.observed + other.observed,
            compared=self.compared + other.compared,
            controls=self.controls + other.controls,
            compared_controls=self.compared_controls + other.compared_controls,
            rewards=self.rewards + other.rewards,
            hazards=self.hazards + other.hazards,
            damage_hits=self.damage_hits + other.damage_hits,
            control_hazards=self.control_hazards + other.control_hazards,
        )


@dataclass(frozen=True)
class _RunEvidence:
    counts: dict[str, _Counts]
    control_count: int
    baseline_score_rate: float
    time_driven_score: bool


def _enrichment_probability(exposed: int, hits: int, controls: int, control_hits: int) -> float:
    """One-sided Fisher exact probability for enrichment in exposure windows."""
    total_hits = hits + control_hits
    return sum(
        comb(exposed, count) * comb(controls, total_hits - count)
        for count in range(hits, min(exposed, total_hits) + 1)
    ) / comb(exposed + controls, total_hits)


class RewardAttributor:
    """Compare independent exposure windows with uncontaminated no-op controls.

    Each window contains score/health changes measured on that interval. Lower
    health is damage, and ``terminal`` records a transition into the terminal
    state. Replayed observations are idempotent. Overlapping measurements cannot
    disambiguate causes and are excluded, even if they arrive out of order.
    """

    def __init__(self, min_samples: int = 3, *, min_baseline_samples: int | None = None) -> None:
        self.min_samples = min_samples
        self.min_baseline_samples = min_samples if min_baseline_samples is None else min_baseline_samples
        if self.min_samples < 1 or self.min_baseline_samples < 1:
            raise ValueError("minimum sample counts must be positive")
        self.reset_game()

    def reset_game(self) -> None:
        """Discard evidence from the previous game, including background behavior."""
        self._prior: dict[str, _Counts] = {}
        self._prior_baseline: tuple[float, bool] = (0.0, False)
        self._clear_windows()

    def on_restart(self) -> None:
        """Keep game evidence and release the completed run's timestamped windows."""
        current = self._run_evidence
        self._prior = self._combined_counts()
        if current.control_count:
            self._prior_baseline = current.baseline_score_rate, current.time_driven_score
        self._clear_windows()

    def _clear_windows(self) -> None:
        self._windows: set[ExposureEvent | NoOpInterval] = set()
        self.__dict__.pop("_run_evidence", None)

    def record_exposure(self, event: ExposureEvent) -> None:
        self._record(event)

    def record_noop(self, interval: NoOpInterval) -> None:
        self._record(interval)

    def _record(self, window: ExposureEvent | NoOpInterval) -> None:
        if window not in self._windows:
            self._windows.add(window)
            self.__dict__.pop("_run_evidence", None)

    @property
    def baseline_score_rate(self) -> float:
        current = self._run_evidence
        return current.baseline_score_rate if current.control_count else self._prior_baseline[0]

    @property
    def time_driven_score(self) -> bool:
        current = self._run_evidence
        return current.time_driven_score if current.control_count else self._prior_baseline[1]

    @property
    def beliefs(self) -> Mapping[str, RoleBelief]:
        return MappingProxyType({key: self._belief(counts) for key, counts in self._combined_counts().items()})

    def belief_for(self, signature: EntitySignature | str) -> RoleBelief:
        key = signature.sig_key if isinstance(signature, EntitySignature) else signature
        return self._belief(self._prior.get(key, _Counts()) + self._run_evidence.counts.get(key, _Counts()))

    def _combined_counts(self) -> dict[str, _Counts]:
        combined = dict(self._prior)
        for key, counts in self._run_evidence.counts.items():
            combined[key] = combined.get(key, _Counts()) + counts
        return combined

    def _independent_windows(self) -> list[ExposureEvent | NoOpInterval]:
        windows = sorted(self._windows, key=lambda item: (item.start_frame, item.end_frame))
        overlapping = set()
        furthest = None
        for index, window in enumerate(windows):
            if furthest is not None and window.start_frame < windows[furthest].end_frame:
                overlapping.update((furthest, index))
            if furthest is None or window.end_frame > windows[furthest].end_frame:
                furthest = index
        return [window for index, window in enumerate(windows) if index not in overlapping]

    @cached_property
    def _run_evidence(self) -> _RunEvidence:
        observed = Counter(window.signature.sig_key for window in self._windows if isinstance(window, ExposureEvent))
        clean = self._independent_windows()
        controls = [window for window in clean if isinstance(window, NoOpInterval)]
        counts = {key: _Counts(observed=count, controls=len(controls)) for key, count in observed.items()}
        if not controls:
            return _RunEvidence(counts, 0, 0.0, False)

        total_frames = sum(window.end_frame - window.start_frame for window in controls)
        score_rate = max(0.0, sum(window.score_delta for window in controls) / total_frames)
        time_driven = score_rate > _EPSILON and all(window.score_delta >= -_EPSILON for window in controls)
        if len(controls) < self.min_baseline_samples:
            return _RunEvidence(counts, len(controls), score_rate, time_driven)

        # Use the largest observed background residual as a noise floor. For a
        # shorter exposure, a discrete timer can contribute the entire observed
        # gain from a covering control window, even when its mean rate is low.
        score_noise_rate = 0.0
        damage_rate = 0.0
        control_hazards = 0
        control_scores: dict[int, float] = {}
        control_damage: dict[int, float] = {}
        score_floor_rate = max(0.0, min(window.score_delta / (window.end_frame - window.start_frame)
                                        for window in controls))
        damage_floor_rate = max(0.0, min(-window.health_delta / (window.end_frame - window.start_frame)
                                         for window in controls))
        score_impulse = damage_impulse = 0.0
        for window in controls:
            frames = window.end_frame - window.start_frame
            score_noise_rate = max(score_noise_rate, window.score_delta / frames - score_rate)
            damage_rate = max(damage_rate, -window.health_delta / frames)
            control_hazards += bool(window.terminal)
            control_scores[frames] = max(control_scores.get(frames, 0.0), window.score_delta)
            control_damage[frames] = max(control_damage.get(frames, 0.0), -window.health_delta)
            score_impulse = max(score_impulse, window.score_delta - score_floor_rate * frames)
            damage_impulse = max(damage_impulse, -window.health_delta - damage_floor_rate * frames)
        control_lengths = sorted(control_scores)

        comparisons: dict[str, list[tuple[bool, bool, bool]]] = defaultdict(list)
        for window in clean:
            if isinstance(window, ExposureEvent):
                frames = window.end_frame - window.start_frame
                score_drift = score_rate * frames
                score_noise = max(score_noise_rate * frames, score_floor_rate * frames + score_impulse - score_drift)
                damage_noise = max(damage_rate * frames, damage_floor_rate * frames + damage_impulse)
                covering_index = bisect_left(control_lengths, frames)
                if covering_index < len(control_lengths):
                    covering = control_lengths[covering_index]
                    score_noise = max(score_noise, control_scores[covering] - score_drift)
                    damage_noise = max(damage_noise, control_damage[covering])
                reward = window.score_delta - score_drift > score_noise + _EPSILON
                damage = -window.health_delta > damage_noise + _EPSILON
                hazard = bool(window.terminal) or damage
                comparisons[window.signature.sig_key].append((reward, hazard, damage))

        for key, outcomes in comparisons.items():
            counts[key] = _Counts(
                observed=observed[key], compared=len(outcomes), controls=len(controls),
                compared_controls=len(controls), rewards=sum(reward for reward, _, _ in outcomes),
                hazards=sum(hazard for _, hazard, _ in outcomes),
                damage_hits=sum(damage for _, _, damage in outcomes), control_hazards=control_hazards,
            )
        return _RunEvidence(counts, len(controls), score_rate, time_driven)

    def _belief(self, counts: _Counts) -> RoleBelief:
        reward_p = hazard_p = 1.0
        if counts.rewards >= self.min_samples:
            reward_p = _enrichment_probability(counts.compared, counts.rewards, counts.compared_controls, 0)
        if counts.hazards >= self.min_samples:
            hazard_p = _enrichment_probability(
                counts.compared, counts.hazards, counts.compared_controls, counts.control_hazards,
            )
        role, confidence = "unknown", 0.0
        excess_hazard = (counts.damage_hits > 0
                         or counts.hazards * counts.compared_controls > counts.control_hazards * counts.compared)
        if reward_p <= 0.05 and not excess_hazard:
            role, confidence = "reward", 1.0 - reward_p
        elif hazard_p <= 0.05 and counts.rewards == 0:
            role, confidence = "hazard", 1.0 - hazard_p
        return RoleBelief(
            p_reward=(1 + counts.rewards) / (2 + counts.compared),
            p_hazard=(1 + counts.hazards) / (2 + counts.compared),
            confidence=confidence, exposure_count=counts.observed,
            noop_baseline_count=counts.controls, role=role,
        )
