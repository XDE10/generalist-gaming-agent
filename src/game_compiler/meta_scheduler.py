"""Ten-minute (12,000 frame) ``bestScore`` meta scheduler.

Answers the statistical-confounding defects in
``collab/reviews/R09_6pro_w9_audit_and_moonshot.md`` A12:

* A12.7 (order and compounding time-trend bias in arm comparison):
  :class:`DetrendedArmEvaluator` schedules arms in mirrored ABBA / BAAB blocks and fits an ANCOVA
  model ``y = alpha_arm + beta * (t - mean_t)``. The shared slope is estimated within arms, so an arm
  that merely ran later on a rising trend does not win. ``log_outcomes`` handles compounding
  (multiplicative) trends. The report includes the arm order and a carry-over diagnostic.
* Budget and safety: :class:`BestScoreMetaScheduler` splits the virtual 600 s budget into four
  phases (Bootstrap/System-ID, Mechanism Discovery, Policy Search/Adaptation, Exploit) with explicit
  early-exit conditions, and forbids active restarts in the final 45 s.
  An empty arm catalog is not a singleton: policy search still runs until ``search_end_s``.
  A named singleton may leave search on the entry tick. EXPLOIT freezes broad arm search;
  budgeted compile refreshes belong to the competition orchestrator.
* Score-mode discrimination (``SHORT_RUN`` / ``CUMULATIVE`` / ``TERMINAL_ONLY`` / ``UNKNOWN``)
  requires repeated reopen evidence and monotonicity evidence. Only ``SHORT_RUN`` games with at
  least three completed runs may ever be actively restarted, so a ``CUMULATIVE`` game is never
  restarted.

``reset_game`` wipes all game-scoped state (F13 cross-game isolation); ``on_run_end`` keeps
within-game run statistics for the expected-``bestScore`` restart decision.
Deterministic, CPU-only, no I/O.
"""
from __future__ import annotations

from dataclasses import replace as dataclass_replace

import math
import random
from dataclasses import dataclass
from enum import Enum
from statistics import fmean, median, stdev
from typing import Any, Sequence

import numpy as np

__all__ = [
    "ArmDecision",
    "ArmSegment",
    "BestScoreMetaScheduler",
    "DetrendedArmEvaluator",
    "MetaSchedulerConfig",
    "Phase",
    "PHASE_ORDER",
    "RestartDecision",
    "ScoreMode",
    "ScoreModeClassifier",
    "expected_best",
]


class Phase(str, Enum):
    BOOTSTRAP = "BOOTSTRAP"
    DISCOVERY = "DISCOVERY"
    POLICY_SEARCH = "POLICY_SEARCH"
    EXPLOIT = "EXPLOIT"


PHASE_ORDER: tuple[Phase, ...] = (Phase.BOOTSTRAP, Phase.DISCOVERY, Phase.POLICY_SEARCH, Phase.EXPLOIT)


class ScoreMode(str, Enum):
    SHORT_RUN = "SHORT_RUN"
    CUMULATIVE = "CUMULATIVE"
    TERMINAL_ONLY = "TERMINAL_ONLY"
    UNKNOWN = "UNKNOWN"


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


@dataclass(frozen=True)
class MetaSchedulerConfig:
    fps: int = 20
    total_frames: int = 12_000
    # Phase deadlines in virtual seconds (absolute; early exits only move earlier).
    bootstrap_end_s: float = 35.0
    discovery_end_s: float = 100.0
    search_end_s: float = 240.0
    min_bootstrap_s: float = 8.0
    min_discovery_dwell_s: float = 15.0
    min_search_dwell_s: float = 20.0
    # Restart policy.
    tail_lock_s: float = 45.0
    min_completed_runs_for_restart: int = 3
    restart_overhead_s: float = 3.0
    min_run_age_s: float = 5.0
    restart_gain_sigma: float = 0.05
    # Score-mode evidence.
    min_inplay_reads: int = 3
    reset_probe_window_s: float = 8.0
    reset_probe_reads: int = 3
    reset_frac: float = 0.5
    carry_frac: float = 0.9
    score_abs_tol: float = 1e-6
    score_rel_tol: float = 0.02
    min_resets_for_short_run: int = 2
    min_terminal_runs: int = 2
    cumulative_min_window_s: float = 40.0
    cumulative_min_increments: int = 3
    cumulative_min_monotone_frac: float = 0.9
    # Arm evaluator.
    arm_z_threshold: float = 2.0
    arm_min_segments: int = 2
    arm_seed: int | None = None

    def __post_init__(self) -> None:
        if self.fps <= 0 or self.total_frames <= 0:
            raise ValueError("fps and total_frames must be positive")
        if not (0.0 < self.bootstrap_end_s < self.discovery_end_s < self.search_end_s < self.total_s):
            raise ValueError("phase deadlines must satisfy 0 < bootstrap < discovery < search < total")
        if self.tail_lock_s < 0.0 or self.min_completed_runs_for_restart < 1:
            raise ValueError("tail_lock_s must be >= 0 and min_completed_runs_for_restart >= 1")
        if not (0.0 < self.reset_frac < self.carry_frac <= 1.0):
            raise ValueError("score thresholds must satisfy 0 < reset_frac < carry_frac <= 1")

    @property
    def total_s(self) -> float:
        return self.total_frames / float(self.fps)


# Schedule durations that shrink with a shorter observed episode. Restart costs,
# reset probes and score tolerances describe the game, not the episode length.
_BUDGET_SCALED_FIELDS = (
    "bootstrap_end_s", "discovery_end_s", "search_end_s", "min_bootstrap_s",
    "min_discovery_dwell_s", "min_search_dwell_s", "tail_lock_s", "cumulative_min_window_s",
)


def fit_config_to_budget(config: MetaSchedulerConfig, budget_s: float | None) -> MetaSchedulerConfig:
    """Keep the phase proportions for an episode shorter than ``config.total_s``.

    The default deadlines assume a ``total_s`` second game. When the observed budget
    (elapsed plus remaining seconds at the first observation) is shorter, the phase
    schedule is compressed by the same factor so discovery and policy search still
    happen. Unknown, invalid or longer budgets return ``config`` unchanged.
    """
    if budget_s is None or not math.isfinite(budget_s) or budget_s <= 0.0:
        return config
    total_frames = int(round(budget_s * config.fps))
    if total_frames < 1 or total_frames >= config.total_frames:
        return config
    factor = total_frames / config.total_frames
    scaled = {name: getattr(config, name) * factor for name in _BUDGET_SCALED_FIELDS}
    return dataclass_replace(config, total_frames=total_frames, **scaled)


# ---------------------------------------------------------------------------
# Online score-mode discrimination
# ---------------------------------------------------------------------------


class ScoreModeClassifier:
    """Online SHORT_RUN / CUMULATIVE / TERMINAL_ONLY / UNKNOWN judgement from score evidence.

    * SHORT_RUN needs ``min_resets_for_short_run`` (default 2) reopen boundaries where the
      in-play score fell back toward the baseline, and no contradicting carry-over.
    * CUMULATIVE needs either a carry-over across a reopen, or a monotone in-play window of at
      least ``cumulative_min_window_s`` seconds with repeated increments and no observed reset.
    * TERMINAL_ONLY needs ``min_terminal_runs`` run ends whose score was only shown on the
      terminal screen.
    Reset/carry-over is judged on the median of the first reads after a reopen, so a single
    transient OCR read cannot fake a reset.
    """

    def __init__(self, config: MetaSchedulerConfig) -> None:
        self._cfg = config
        self.reset()

    def reset(self) -> None:
        self.in_play_reads = 0
        self.terminal_reads = 0
        self.baseline: float | None = None
        self.first_inplay_s: float | None = None
        self.last_inplay_s: float | None = None
        self.ups = 0
        self.downs = 0
        self.run_ends = 0
        self.resets = 0
        self.carryovers = 0
        self.uninformative = 0
        self.terminal_only_run_ends = 0
        self._run_start_s = 0.0
        self._run_inplay_reads = 0
        self._last_read: float | None = None
        self._probe_active = False
        self._probe_prev: float | None = None
        self._probe_reads: list[float] = []

    def observe(self, t: float, score: Any, *, in_play: bool = True, terminal: bool = False) -> None:
        s = _finite(score)
        if s is None:
            return
        if terminal:
            self.terminal_reads += 1
            return
        if not in_play:
            return
        cfg = self._cfg
        self.in_play_reads += 1
        self._run_inplay_reads += 1
        if self.baseline is None:
            self.baseline = s
        if self.first_inplay_s is None:
            self.first_inplay_s = float(t)
        self.last_inplay_s = float(t)
        if self._probe_active:
            if float(t) - self._run_start_s <= cfg.reset_probe_window_s:
                self._probe_reads.append(s)
                if len(self._probe_reads) >= cfg.reset_probe_reads:
                    self._resolve_probe()
            else:
                self._resolve_probe()
        if self._last_read is not None:
            tol = max(cfg.score_abs_tol, cfg.score_rel_tol * abs(self._last_read))
            delta = s - self._last_read
            if delta > tol:
                self.ups += 1
            elif delta < -tol:
                self.downs += 1
        self._last_read = s

    def tick(self, t: float) -> None:
        if self._probe_active and self._probe_reads and float(t) - self._run_start_s > self._cfg.reset_probe_window_s:
            self._resolve_probe()

    def on_run_end(self, t: float, final_score: Any = None) -> None:
        if self._probe_active:
            self._resolve_probe()
        fs = _finite(final_score)
        self.run_ends += 1
        if self._run_inplay_reads == 0 and fs is not None:
            self.terminal_only_run_ends += 1
        self._probe_prev = fs if fs is not None else self._last_read
        self._probe_active = True
        self._probe_reads = []
        self._run_start_s = float(t)
        self._run_inplay_reads = 0
        self._last_read = None

    def _resolve_probe(self) -> None:
        reads, prev = self._probe_reads, self._probe_prev
        self._probe_active = False
        self._probe_reads = []
        self._probe_prev = None
        if prev is None or not reads:
            self.uninformative += 1
            return
        cfg = self._cfg
        base = self.baseline if self.baseline is not None else 0.0
        span = prev - base
        if span <= max(cfg.score_abs_tol, cfg.score_rel_tol * abs(base)):
            self.uninformative += 1  # previous run never left the baseline: no evidence either way
            return
        mid = median(reads)
        if mid <= base + cfg.reset_frac * span:
            self.resets += 1
        elif mid >= base + cfg.carry_frac * span:
            self.carryovers += 1
        else:
            self.uninformative += 1

    @property
    def monotone_fraction(self) -> float:
        total = self.ups + self.downs
        return self.ups / total if total else 0.0

    @property
    def mode(self) -> ScoreMode:
        cfg = self._cfg
        if self.in_play_reads < cfg.min_inplay_reads:
            if self.terminal_only_run_ends >= cfg.min_terminal_runs:
                return ScoreMode.TERMINAL_ONLY
            return ScoreMode.UNKNOWN
        if self.resets >= cfg.min_resets_for_short_run and self.carryovers == 0:
            return ScoreMode.SHORT_RUN
        if self.resets == 0:
            if self.carryovers >= 1:
                return ScoreMode.CUMULATIVE
            window = (self.last_inplay_s or 0.0) - (self.first_inplay_s or 0.0)
            if (
                window >= cfg.cumulative_min_window_s
                and self.ups >= cfg.cumulative_min_increments
                and self.monotone_fraction >= cfg.cumulative_min_monotone_frac
            ):
                return ScoreMode.CUMULATIVE
        return ScoreMode.UNKNOWN

    def snapshot(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "in_play_reads": self.in_play_reads,
            "terminal_reads": self.terminal_reads,
            "baseline": self.baseline,
            "first_inplay_s": self.first_inplay_s,
            "last_inplay_s": self.last_inplay_s,
            "ups": self.ups,
            "downs": self.downs,
            "run_ends": self.run_ends,
            "resets": self.resets,
            "carryovers": self.carryovers,
            "uninformative": self.uninformative,
            "terminal_only_run_ends": self.terminal_only_run_ends,
            "run_start_s": self._run_start_s,
            "run_inplay_reads": self._run_inplay_reads,
            "last_read": self._last_read,
            "probe_active": self._probe_active,
            "probe_prev": self._probe_prev,
            "probe_reads": list(self._probe_reads),
        }


# ---------------------------------------------------------------------------
# A12.7: ABBA + common linear trend arm comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmSegment:
    arm: str
    t_mid: float
    value: float
    prev_arm: str | None


@dataclass(frozen=True)
class ArmDecision:
    winner: str | None
    runner_up: str | None
    effect: float
    se: float
    z: float
    confident: bool
    trend: float
    trend_identifiable: bool
    effects: dict[str, float]
    counts: dict[str, int]
    reason: str


class DetrendedArmEvaluator:
    """Online arm comparator with mirrored ABBA scheduling and common-trend ANCOVA."""

    def __init__(
        self,
        arms: Sequence[str],
        *,
        z_threshold: float = 2.0,
        min_segments: int = 2,
        seed: int | None = None,
        log_outcomes: bool = False,
    ) -> None:
        self.arms: tuple[str, ...] = tuple(dict.fromkeys(str(a) for a in arms))
        self.z_threshold = float(z_threshold)
        self.min_segments = int(min_segments)
        self.seed = seed
        self.log_outcomes = bool(log_outcomes)
        self.reset()

    def reset(self) -> None:
        self._segments: list[ArmSegment] = []
        base = list(self.arms)
        if self.seed is not None:
            random.Random(self.seed).shuffle(base)  # randomised first block across seeds
        self._base_order: tuple[str, ...] = tuple(base)

    @property
    def n_segments(self) -> int:
        return len(self._segments)

    @property
    def segments(self) -> tuple[ArmSegment, ...]:
        return tuple(self._segments)

    def scheduled_arm(self, index: int) -> str | None:
        """Arm for segment ``index``: blocks are ``perm + reversed(perm)``, perm rotating per block."""
        k = len(self._base_order)
        if k == 0:
            return None
        block, pos = divmod(int(index), 2 * k)
        r = block % k
        perm = self._base_order[r:] + self._base_order[:r]
        return (perm + perm[::-1])[pos]

    def next_arm(self) -> str | None:
        return self.scheduled_arm(len(self._segments))

    def record(self, arm: str, value: float, t_mid: float) -> None:
        name = str(arm)
        if name not in self.arms:
            raise KeyError(f"unknown arm {name!r}")
        v, t = _finite(value), _finite(t_mid)
        if v is None or t is None:
            raise ValueError("segment value and t_mid must be finite")
        prev = self._segments[-1].arm if self._segments else None
        self._segments.append(ArmSegment(name, t, v, prev))

    def _y(self, v: float) -> float:
        return math.copysign(math.log1p(abs(v)), v) if self.log_outcomes else v

    def naive_means(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for arm in self.arms:
            vals = [s.value for s in self._segments if s.arm == arm]
            if vals:
                out[arm] = fmean(vals)
        return out

    def _fit(self) -> dict[str, Any] | None:
        segs = self._segments
        present = [a for a in self.arms if any(s.arm == a for s in segs)]
        if not present:
            return None
        n, k = len(segs), len(present)
        col = {a: i for i, a in enumerate(present)}
        y = np.array([self._y(s.value) for s in segs], dtype=float)
        t = np.array([s.t_mid for s in segs], dtype=float)
        X = np.zeros((n, k + 1), dtype=float)
        for r, s in enumerate(segs):
            X[r, col[s.arm]] = 1.0
        X[:, k] = t - t.mean()
        identifiable = int(np.linalg.matrix_rank(X)) == k + 1
        if not identifiable:
            X = X[:, :k]
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        dof = n - X.shape[1]
        rss = float(resid @ resid)
        sigma2 = rss / dof if dof > 0 else math.inf
        return {
            "present": present,
            "beta": beta,
            "xtx_inv": np.linalg.pinv(X.T @ X),
            "sigma2": sigma2,
            "dof": dof,
            "identifiable": identifiable,
            "resid": resid,
        }

    def decision(self) -> ArmDecision:
        counts = {a: sum(1 for s in self._segments if s.arm == a) for a in self.arms}
        fit = self._fit()
        if fit is None:
            return ArmDecision(None, None, 0.0, math.inf, 0.0, False, 0.0, False, {}, counts, "no_data")
        present, beta = fit["present"], fit["beta"]
        k = len(present)
        effects = {a: float(beta[i]) for i, a in enumerate(present)}
        identifiable = bool(fit["identifiable"])
        trend = float(beta[k]) if identifiable else 0.0
        order = sorted(range(k), key=lambda i: (-float(beta[i]), i))
        best = order[0]
        if k < 2:
            return ArmDecision(present[best], None, 0.0, math.inf, 0.0, False, trend, identifiable,
                               effects, counts, "single_arm_observed")
        runner = order[1]
        effect = float(beta[best] - beta[runner])
        c = np.zeros(fit["xtx_inv"].shape[0])
        c[best], c[runner] = 1.0, -1.0
        quad = float(c @ fit["xtx_inv"] @ c)
        sigma2 = fit["sigma2"]
        se = math.inf if math.isinf(sigma2) else math.sqrt(max(0.0, sigma2 * quad))
        if math.isinf(se):
            z = 0.0
        elif se == 0.0:
            z = math.inf if effect > 0.0 else 0.0
        else:
            z = effect / se
        enough = len(self._segments) >= 2 * len(self.arms) and all(
            counts[a] >= self.min_segments for a in self.arms
        )
        confident = bool(identifiable and enough and k == len(self.arms) and z >= self.z_threshold)
        if confident:
            reason = "confident"
        elif not identifiable:
            reason = "trend_not_identifiable"
        elif not enough:
            reason = "insufficient_segments"
        else:
            reason = "effect_not_significant"
        return ArmDecision(present[best], present[runner], effect, se, z, confident, trend, identifiable,
                           effects, counts, reason)

    def report(self) -> dict[str, Any]:
        """Decision plus arm order, schedule adherence and a carry-over (switch) diagnostic."""
        d = self.decision()
        fit = self._fit()
        switch_effect = None
        if fit is not None and fit["identifiable"]:
            resid = fit["resid"]
            switch = [float(resid[i]) for i, s in enumerate(self._segments) if s.prev_arm is not None and s.prev_arm != s.arm]
            stay = [float(resid[i]) for i, s in enumerate(self._segments) if s.prev_arm == s.arm]
            if switch and stay:
                switch_effect = fmean(switch) - fmean(stay)
        n = len(self._segments)
        adherence = (
            sum(1 for i, s in enumerate(self._segments) if s.arm == self.scheduled_arm(i)) / n if n else 1.0
        )
        return {
            "winner": d.winner,
            "runner_up": d.runner_up,
            "effect": d.effect,
            "se": d.se,
            "z": d.z,
            "confident": d.confident,
            "reason": d.reason,
            "trend": d.trend,
            "effects": dict(d.effects),
            "naive_means": self.naive_means(),
            "counts": dict(d.counts),
            "order": [s.arm for s in self._segments],
            "schedule_adherence": adherence,
            "carryover_switch_effect": switch_effect,
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "arms": list(self.arms),
            "base_order": list(self._base_order),
            "segments": [[s.arm, s.t_mid, s.value, s.prev_arm] for s in self._segments],
        }


# ---------------------------------------------------------------------------
# Expected bestScore helper
# ---------------------------------------------------------------------------


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def expected_best(best: float, components: Sequence[tuple[float, float, int]], steps: int = 512) -> float:
    """E[max(best, X_1..X_n)] for independent normals given as ``(mean, sd, count)`` groups."""
    comps = [(float(m), max(float(s), 1e-9), int(c)) for m, s, c in components if int(c) > 0]
    if not comps:
        return float(best)
    upper = max(float(best), max(m + 8.0 * s for m, s, _ in comps))
    if upper <= best:
        return float(best)
    h = (upper - best) / steps

    def survival(x: float) -> float:
        cdf = 1.0
        for m, s, c in comps:
            cdf *= _norm_cdf((x - m) / s) ** c
        return 1.0 - cdf

    total = 0.5 * (survival(best) + survival(upper))
    for i in range(1, steps):
        total += survival(best + i * h)
    return float(best) + total * h


@dataclass(frozen=True)
class RestartDecision:
    restart: bool
    reason: str
    gain: float = 0.0
    ev_continue: float | None = None
    ev_restart: float | None = None

    def __bool__(self) -> bool:
        return self.restart


# ---------------------------------------------------------------------------
# Meta scheduler
# ---------------------------------------------------------------------------


class BestScoreMetaScheduler:
    """Four-phase virtual-time budget plus expected-``bestScore`` restart policy for one game."""

    def __init__(
        self,
        config: MetaSchedulerConfig | None = None,
        arms: Sequence[str] = (),
        *,
        log_arm_outcomes: bool = False,
    ) -> None:
        self.config = config or MetaSchedulerConfig()
        self._arm_names: tuple[str, ...] = tuple(dict.fromkeys(str(a) for a in arms))
        self._log_arm_outcomes = bool(log_arm_outcomes)
        self.reset_game()

    # -- lifecycle -----------------------------------------------------------

    def reset_game(self) -> None:
        """F13 isolation: drop every game-scoped statistic (config and arm names are kept)."""
        cfg = self.config
        self.elapsed_s = 0.0
        self.phase = Phase.BOOTSTRAP
        self.phase_entered_s = 0.0
        self.phase_history: list[tuple[str, float, str]] = [(Phase.BOOTSTRAP.value, 0.0, "game_start")]
        self.classifier = ScoreModeClassifier(cfg)
        self.evaluator = DetrendedArmEvaluator(
            self._arm_names,
            z_threshold=cfg.arm_z_threshold,
            min_segments=cfg.arm_min_segments,
            seed=cfg.arm_seed,
            log_outcomes=self._log_arm_outcomes,
        )
        self.best_score: float | None = None
        self.run_finals: list[float] = []
        self.run_durations: list[float] = []
        self.unscored_runs = 0
        self.active_restarts = 0
        self.run_start_s = 0.0
        self.run_max_score: float | None = None
        self.controls_verified = False
        self.mechanism_stable = False
        self.last_restart: RestartDecision | None = None

    @property
    def completed_runs(self) -> int:
        """Naturally ended runs with a known final score (active restarts are censored)."""
        return len(self.run_finals)

    @property
    def score_mode(self) -> ScoreMode:
        return self.classifier.mode

    def remaining_s(self, elapsed_s: float | None = None) -> float:
        t = self.elapsed_s if elapsed_s is None else float(elapsed_s)
        return self.config.total_s - t

    def _advance_clock(self, elapsed_s: float) -> float:
        t = _finite(elapsed_s)
        if t is not None and t > self.elapsed_s:
            self.elapsed_s = t  # virtual time never runs backwards
        return self.elapsed_s

    # -- phases --------------------------------------------------------------

    def tick(
        self,
        elapsed_s: float,
        *,
        controls_verified: bool | None = None,
        mechanism_stable: bool | None = None,
        allow_single_arm_exit: bool = True,
    ) -> Phase:
        t = self._advance_clock(elapsed_s)
        if controls_verified is not None:
            self.controls_verified = bool(controls_verified)
        if mechanism_stable is not None:
            self.mechanism_stable = bool(mechanism_stable)
        self.classifier.tick(t)
        for _ in range(len(PHASE_ORDER)):
            nxt, reason, at = self._transition(t, allow_single_arm_exit=allow_single_arm_exit)
            if nxt is None:
                break
            self.phase = nxt
            self.phase_entered_s = at
            self.phase_history.append((nxt.value, round(at, 6), reason))
        return self.phase

    def _transition(self, t: float, *, allow_single_arm_exit: bool) -> tuple[Phase | None, str, float]:
        cfg = self.config
        dwell = t - self.phase_entered_s
        if self.phase is Phase.BOOTSTRAP:
            if t >= cfg.bootstrap_end_s:
                return Phase.DISCOVERY, "deadline", cfg.bootstrap_end_s
            if t >= cfg.min_bootstrap_s and self.controls_verified:
                return Phase.DISCOVERY, "early_exit:system_id_complete", t
        elif self.phase is Phase.DISCOVERY:
            if t >= cfg.discovery_end_s:
                return Phase.POLICY_SEARCH, "deadline", cfg.discovery_end_s
            if (
                dwell >= cfg.min_discovery_dwell_s
                and self.mechanism_stable
                and self.classifier.mode is not ScoreMode.UNKNOWN
            ):
                return Phase.POLICY_SEARCH, "early_exit:mechanism_resolved", t
        elif self.phase is Phase.POLICY_SEARCH:
            if t >= cfg.search_end_s:
                return Phase.EXPLOIT, "deadline", cfg.search_end_s
            # A named singleton has nothing to compare, so search may end on the
            # same tick that entered it. An empty catalog is not that decision:
            # this tick often just crossed discovery_end_s, and hopping on into
            # EXPLOIT would erase the protected search window.
            if allow_single_arm_exit and len(self._arm_names) == 1:
                return Phase.EXPLOIT, "early_exit:single_arm", t
            if dwell >= cfg.min_search_dwell_s:
                decision = self.evaluator.decision()
                if decision.confident:
                    return Phase.EXPLOIT, f"early_exit:arm_decided:{decision.winner}", t
        return None, "", t

    # -- score and run evidence ----------------------------------------------

    def observe_score(self, elapsed_s: float, score: Any, *, in_play: bool = True, terminal: bool = False) -> None:
        t = self._advance_clock(elapsed_s)
        s = _finite(score)
        if s is None:
            return
        self.classifier.observe(t, s, in_play=in_play, terminal=terminal)
        if in_play or terminal:
            self.run_max_score = s if self.run_max_score is None else max(self.run_max_score, s)
            self.best_score = s if self.best_score is None else max(self.best_score, s)

    def on_run_end(self, elapsed_s: float, final_score: Any = None, *, active_restart: bool = False) -> None:
        """Close one run inside the current game; statistics are kept for later decisions."""
        t = self._advance_clock(elapsed_s)
        fs = _finite(final_score)
        if fs is None:
            fs = self.run_max_score
        duration = max(0.0, t - self.run_start_s)
        if active_restart:
            self.active_restarts += 1  # censored: excluded from the natural-run distribution
        elif fs is not None:
            self.run_finals.append(fs)
            self.run_durations.append(duration)
        else:
            self.unscored_runs += 1
        if fs is not None:
            self.best_score = fs if self.best_score is None else max(self.best_score, fs)
        self.classifier.on_run_end(t, fs)
        self.run_start_s = t
        self.run_max_score = None

    # -- restart decision ----------------------------------------------------

    def _decide(self, restart: bool, reason: str, gain: float = 0.0, ev_continue: float | None = None,
                ev_restart: float | None = None) -> RestartDecision:
        decision = RestartDecision(restart, reason, gain, ev_continue, ev_restart)
        self.last_restart = decision
        return decision

    def should_restart(
        self,
        elapsed_s: float,
        current_score: Any,
        best_score: Any,
        run_elapsed_s: float,
        hp_ratio: float | None = None,
    ) -> RestartDecision:
        """Expected-``bestScore`` active-restart decision.

        Hard gates, in order: tail lock (remaining < ``tail_lock_s``), SHORT_RUN mode only, at least
        ``min_completed_runs_for_restart`` completed runs, current run not beating best, minimum run
        age. Then it compares E[max(best, future runs)] for continuing vs restarting, using the
        completed-run mean/variance, the current run's projected final and the remaining time.
        """
        cfg = self.config
        remaining = cfg.total_s - float(elapsed_s)
        if remaining < cfg.tail_lock_s:
            return self._decide(False, "tail_lock")
        mode = self.classifier.mode
        if mode is not ScoreMode.SHORT_RUN:
            return self._decide(False, f"mode_{mode.value.lower()}")
        if self.completed_runs < cfg.min_completed_runs_for_restart:
            return self._decide(False, "insufficient_completed_runs")
        cur = _finite(current_score)
        if cur is None:
            return self._decide(False, "no_current_score")
        best = _finite(best_score)
        if best is None:
            best = self.best_score if self.best_score is not None else cur
        if cur >= best:
            return self._decide(False, "beating_best")
        age = max(0.0, float(run_elapsed_s))
        mean_dur = max(1.0, fmean(self.run_durations))
        if age < max(cfg.min_run_age_s, 0.25 * mean_dur):
            return self._decide(False, "run_too_young")

        mu = fmean(self.run_finals)
        sd = stdev(self.run_finals) if len(self.run_finals) >= 2 else 0.0
        sigma = max(sd, 0.05 * abs(mu), 0.05 * abs(best), 1e-6)
        rate_hist = max(0.0, mu) / mean_dur
        rate_cur = max(0.0, cur) / max(age, 1e-6)
        w = age / (age + 20.0)  # shrink the current pace toward the historical pace
        rate = w * rate_cur + (1.0 - w) * rate_hist
        rem_life = max(0.25 * mean_dur, mean_dur - age)
        hp = _finite(hp_ratio)
        if hp is not None:
            rem_life *= min(1.0, max(0.05, hp))
        rem_life = min(rem_life, remaining)
        projected = cur + rate * rem_life
        projected_sd = sigma * math.sqrt(max(rem_life, 1e-6) / mean_dur)
        cycle = mean_dur + cfg.restart_overhead_s

        def fresh_runs(time_avail: float) -> list[tuple[float, float, int]]:
            comps: list[tuple[float, float, int]] = []
            n_full = int(max(0.0, time_avail) // cycle)
            if n_full:
                comps.append((mu, sigma, n_full))
            partial = time_avail - n_full * cycle - cfg.restart_overhead_s
            if partial > 1.0:
                frac = partial / mean_dur
                comps.append((mu * frac, sigma * math.sqrt(frac), 1))
            return comps

        ev_continue = expected_best(best, [(projected, projected_sd, 1)] + fresh_runs(remaining - rem_life))
        ev_restart = expected_best(best, fresh_runs(remaining))
        gain = ev_restart - ev_continue
        if gain > cfg.restart_gain_sigma * sigma:
            return self._decide(True, "expected_best_gain", gain, ev_continue, ev_restart)
        return self._decide(False, "continue_expected_better", gain, ev_continue, ev_restart)

    def should_retry_after_terminal(self, elapsed_s: float) -> bool:
        """After a natural game over, replaying can only raise bestScore while time remains."""
        return self.config.total_s - float(elapsed_s) > 1.0

    # -- policy arms ---------------------------------------------------------

    def record_arm_segment(self, arm: str, start_s: float, end_s: float, score_gain: float) -> None:
        """Record one fixed-window arm segment; the outcome is the score rate over the window."""
        s0, s1 = float(start_s), float(end_s)
        if not s1 > s0:
            raise ValueError("end_s must be greater than start_s")
        self.evaluator.record(arm, float(score_gain) / (s1 - s0), 0.5 * (s0 + s1))

    @property
    def arm_names(self) -> tuple[str, ...]:
        return self._arm_names

    def allows_broad_arm_search(self) -> bool:
        """True only while POLICY_SEARCH is still rotating two or more named arms.

        EXPLOIT freezes the arm choice. An empty catalog never rotates arms, and it
        also does not skip the search window.
        """
        return self.phase is Phase.POLICY_SEARCH and len(self._arm_names) >= 2

    def exploit_arm(self) -> str | None:
        if not self._arm_names:
            return None
        winner = self.evaluator.decision().winner
        return winner if winner is not None else self._arm_names[0]

    def current_arm(self) -> str | None:
        if not self._arm_names:
            return None
        if self.phase is Phase.POLICY_SEARCH:
            return self.evaluator.next_arm()
        if self.phase is Phase.EXPLOIT:
            return self.exploit_arm()
        return self._arm_names[0]

    # -- telemetry -----------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        last = self.last_restart
        return {
            "elapsed_s": self.elapsed_s,
            "phase": self.phase.value,
            "phase_entered_s": self.phase_entered_s,
            "phase_history": [list(h) for h in self.phase_history],
            "classifier": self.classifier.snapshot(),
            "evaluator": self.evaluator.snapshot(),
            "best_score": self.best_score,
            "run_finals": list(self.run_finals),
            "run_durations": list(self.run_durations),
            "unscored_runs": self.unscored_runs,
            "active_restarts": self.active_restarts,
            "run_start_s": self.run_start_s,
            "run_max_score": self.run_max_score,
            "controls_verified": self.controls_verified,
            "mechanism_stable": self.mechanism_stable,
            "last_restart": None if last is None else [last.restart, last.reason, last.gain],
            "arm_count": len(self._arm_names),
            "broad_arm_search": self.allows_broad_arm_search(),
        }
