"""Online, conservative game-dynamics identification for CHIMERA v3.1.

This module classifies response regimes from observed probes. It does not issue
inputs: the caller owns safety and only supplies actions that were already sent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import hypot
from statistics import median
from typing import Iterable


class DynamicsRegime(str, Enum):
    UNKNOWN = "unknown"
    INSTANTANEOUS = "instantaneous_velocity"
    INERTIAL = "inertial_acceleration"
    DISCRETE = "discrete_grid"
    POINTER = "pointer_driven"


@dataclass(frozen=True)
class ProbeSample:
    """One frame-aligned probe result in normalized screen coordinates."""
    dt_s: float
    action: tuple[float, float] = (0.0, 0.0)
    displacement: tuple[float, float] = (0.0, 0.0)
    release_displacement: tuple[float, float] = (0.0, 0.0)
    pointer_delta: tuple[float, float] | None = None
    inferred_grid_step: tuple[float, float] | None = None
    valid_alignment: bool = True


@dataclass
class DynamicsEstimate:
    regime: DynamicsRegime = DynamicsRegime.UNKNOWN
    confidence: float = 0.0
    samples: int = 0
    median_active_speed: float = 0.0
    median_release_ratio: float = 0.0
    median_grid_error: float = 1.0
    reasons: list[str] = field(default_factory=list)


class DynamicsIdentifier:
    """Classify motion only when several temporally aligned probes agree."""

    def __init__(self, min_samples: int = 3) -> None:
        self.min_samples = max(3, int(min_samples))
        self._samples: list[ProbeSample] = []

    def reset(self) -> None:
        self._samples.clear()

    def add(self, sample: ProbeSample) -> DynamicsEstimate:
        if sample.dt_s <= 0 or not sample.valid_alignment:
            return self.estimate()
        self._samples.append(sample)
        # Bound memory; recent samples matter more than stale dynamics.
        self._samples = self._samples[-24:]
        return self.estimate()

    def estimate(self) -> DynamicsEstimate:
        samples = self._samples
        valid = [s for s in samples if s.dt_s > 0 and s.valid_alignment]
        if len(valid) < self.min_samples:
            return DynamicsEstimate(samples=len(valid), reasons=["insufficient_aligned_probes"])

        active = [hypot(*s.displacement) / s.dt_s for s in valid if hypot(*s.action) > 0.1]
        release = [hypot(*s.release_displacement) for s in valid if hypot(*s.action) > 0.1]
        active_dist = [hypot(*s.displacement) for s in valid if hypot(*s.action) > 0.1]
        active_med = median(active) if active else 0.0
        active_dist_med = median(active_dist) if active_dist else 0.0
        release_med = median(release) if release else 0.0
        release_ratio = release_med / max(active_dist_med, 1e-6)

        grid_errors: list[float] = []
        for s in valid:
            if s.inferred_grid_step is None:
                continue
            gx, gy = s.inferred_grid_step
            d = hypot(*s.displacement)
            step = hypot(gx, gy)
            if step > 1e-5:
                grid_errors.append(abs(d - step) / step)
        grid_error = median(grid_errors) if grid_errors else 1.0

        pointer_pairs = [
            (s.pointer_delta, s.displacement)
            for s in valid if s.pointer_delta is not None and hypot(*s.pointer_delta) > 1e-4
        ]
        pointer_agreement = 0.0
        if pointer_pairs:
            agreements = []
            for p, d in pointer_pairs:
                pn, dn = hypot(*p), hypot(*d)
                agreements.append(max(-1.0, min(1.0, (p[0]*d[0]+p[1]*d[1])/(pn*dn+1e-8))))
            pointer_agreement = median(agreements)

        reasons: list[str] = []
        # Pointer regime requires multiple pointer-linked observations, not a single click.
        if len(pointer_pairs) >= self.min_samples and pointer_agreement > 0.75:
            return DynamicsEstimate(DynamicsRegime.POINTER, min(0.95, 0.55 + 0.1*len(pointer_pairs)),
                                    len(valid), active_med, release_ratio, grid_error,
                                    ["repeated_pointer_motion_alignment"])

        # Discrete motion is characterized by near-zero or quantized jumps at a stable step.
        if len(grid_errors) >= self.min_samples and grid_error < 0.18:
            reasons.append("displacement_matches_repeated_grid_step")
            return DynamicsEstimate(DynamicsRegime.DISCRETE, min(0.95, 0.60 + 0.08*len(grid_errors)),
                                    len(valid), active_med, release_ratio, grid_error, reasons)

        if release_ratio > 0.18:
            reasons.append("measurable_motion_after_release")
            return DynamicsEstimate(DynamicsRegime.INERTIAL, min(0.92, 0.55 + 0.1*len(release)),
                                    len(valid), active_med, release_ratio, grid_error, reasons)

        if active_med > 0.01 and release_ratio <= 0.18:
            reasons.append("movement_stops_or_nearly_stops_after_release")
            return DynamicsEstimate(DynamicsRegime.INSTANTANEOUS, min(0.90, 0.50 + 0.08*len(active)),
                                    len(valid), active_med, release_ratio, grid_error, reasons)

        return DynamicsEstimate(samples=len(valid), median_active_speed=active_med,
                                median_release_ratio=release_ratio, median_grid_error=grid_error,
                                reasons=["motion_model_not_identifiable_yet"])
