"""Coordinate the wall-clock watchdog and virtual-time bestScore scheduler."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .meta_scheduler import BestScoreMetaScheduler, MetaSchedulerConfig, Phase, ScoreMode
from .runtime_guard import DegradeTier, GameBoundaryReport, RuntimeGuard, RuntimeGuardConfig, StepDirective


__all__ = ["CompetitionOrchestrator", "OrchestratorConfig", "OrchestratorStepPlan"]

_VLM_PHASES = frozenset((Phase.DISCOVERY, Phase.POLICY_SEARCH))
# Expected-best integration is useful on the scale of seconds. Space full
# evaluations apart while continuing to observe scores every step.
_RESTART_EVALUATION_INTERVAL_S = 2.0


@dataclass(frozen=True)
class OrchestratorConfig:
    """Competition wall budget and per-game virtual budget with a shared frame cap."""

    runtime_guard: RuntimeGuardConfig = field(default_factory=RuntimeGuardConfig)
    meta_scheduler: MetaSchedulerConfig = field(default_factory=MetaSchedulerConfig)
    enable_meta_restarts: bool = True
    enable_abba_search: bool = True

    def __post_init__(self) -> None:
        if self.runtime_guard.frames_per_game != self.meta_scheduler.total_frames:
            raise ValueError("runtime_guard.frames_per_game must match meta_scheduler.total_frames")


@dataclass(frozen=True)
class OrchestratorStepPlan:
    step_directive: StepDirective
    selected_arm: str | None
    request_restart: bool
    allow_vlm_compile: bool
    phase: str
    reason: str


@dataclass(frozen=True)
class _ArmTrial:
    arm: str
    started_s: float
    initial_score: float | None


class CompetitionOrchestrator:
    """Sequential governor. The caller applies each plan and reports run boundaries.

    Frames and optional elapsed seconds are relative to the current game and
    continue across its retries. The clock injected into RuntimeGuard measures
    real wall time independently of that virtual timeline.
    """

    def __init__(
        self,
        config: OrchestratorConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        rss_provider: Callable[[], float | None] | None = None,
        vram_provider: Callable[[], float | None] | None = None,
    ) -> None:
        self.config = OrchestratorConfig() if config is None else config
        self._guard = RuntimeGuard(
            self.config.runtime_guard, clock=clock, rss_provider=rss_provider, vram_provider=vram_provider,
        )
        self._reset_game(())

    def _reset_game(self, candidate_arms: Sequence[str]) -> None:
        arms = tuple(candidate_arms)
        if not self.config.enable_abba_search:
            arms = arms[:1]
        # The scheduler constructor calls reset_game. Its arm names are fixed
        # at construction, so a new game gets its own scheduler and evidence.
        self._scheduler = BestScoreMetaScheduler(self.config.meta_scheduler, arms)
        self._trial: _ArmTrial | None = None
        self._trial_interrupted = False
        self._new_arm_evidence = False
        self._exploit_arm: str | None = None
        self._exploit_arm_cached = False
        self._next_restart_check_s = 0.0

    def register_cache_probe(self, name: str, size_fn: Callable[[], int]) -> None:
        self._guard.register_cache_probe(name, size_fn)

    def on_new_game(
        self, game_id: str | None = None, *, candidate_arms: Sequence[str] = (),
    ) -> GameBoundaryReport | None:
        report = self._guard.on_new_game(game_id)
        self._reset_game(candidate_arms)
        return report

    def _game_time(self, frame: int, elapsed_s: float | None) -> float:
        if elapsed_s is None or not math.isfinite(elapsed_s):
            return frame / self.config.meta_scheduler.fps
        return elapsed_s

    def on_run_end(self, frame: int, *, final_score: float, terminal: bool, elapsed_s: float) -> None:
        """Close a run. Natural terminals score clean ABBA trials and active restarts are censored."""
        scheduler = self._scheduler
        elapsed = max(scheduler.elapsed_s, self._game_time(frame, elapsed_s))
        trial = self._trial
        if terminal:
            scheduler.observe_score(elapsed, final_score, in_play=False, terminal=True)
        scheduler.on_run_end(elapsed, final_score, active_restart=not terminal)

        if terminal and trial is not None and elapsed > trial.started_s and math.isfinite(final_score):
            baseline = trial.initial_score
            # Score gained before the arm was assigned belongs to an earlier trial.
            gain = final_score - baseline if baseline is not None else final_score
            has_comparable_score = baseline is not None or scheduler.score_mode is not ScoreMode.CUMULATIVE
            if has_comparable_score and math.isfinite(gain):
                scheduler.record_arm_segment(trial.arm, trial.started_s, elapsed, gain)
                self._new_arm_evidence = True

        self._trial = None
        self._trial_interrupted = False
        self._next_restart_check_s = 0.0

    def _advance_phase(self, elapsed: float, advanced: bool) -> Phase:
        scheduler = self._scheduler
        cfg = scheduler.config
        # The test for early convergence fits a model. Recheck it after new
        # outcomes and the minimum dwell, while ticking score probes every step.
        if scheduler.phase is Phase.POLICY_SEARCH and elapsed < cfg.search_end_s:
            can_converge = elapsed - scheduler.phase_entered_s >= cfg.min_search_dwell_s
            if not (advanced and can_converge and self._new_arm_evidence):
                scheduler.classifier.tick(elapsed)
                return Phase.POLICY_SEARCH
            self._new_arm_evidence = False
        return scheduler.tick(elapsed)

    def _select_arm(self, phase: Phase, advanced: bool, score: float | None) -> str | None:
        scheduler = self._scheduler
        if not advanced:
            arm = "baseline"
        elif phase is Phase.EXPLOIT:
            if not self._exploit_arm_cached:
                self._exploit_arm = scheduler.current_arm()
                self._exploit_arm_cached = True
            arm = self._exploit_arm
        else:
            arm = scheduler.current_arm()

        if not advanced or phase is not Phase.POLICY_SEARCH or arm is None:
            if self._trial is not None:
                self._trial = None
                self._trial_interrupted = True
        elif self._trial is None and not self._trial_interrupted:
            initial_score = score if score is not None and math.isfinite(score) else None
            self._trial = _ArmTrial(arm, scheduler.elapsed_s, initial_score)
        return arm

    def _restart_plan(
        self,
        directive: StepDirective,
        elapsed: float,
        score: float | None,
        best_score: float | None,
        hp_ratio: float | None,
    ) -> tuple[bool, str]:
        if directive.tier > DegradeTier.FAST_NO_FLOW:
            return False, directive.reason
        if not self.config.enable_meta_restarts:
            return False, "meta_restarts_disabled"
        scheduler = self._scheduler
        mode = scheduler.score_mode
        if mode is not ScoreMode.SHORT_RUN:
            return False, f"mode_{mode.value.lower()}"
        cfg = scheduler.config
        wall_reserve_s = cfg.tail_lock_s + cfg.restart_overhead_s
        if directive.remaining_game_budget_s <= wall_reserve_s or directive.reason == "game_wall_budget_warning":
            return False, "restart_wall_budget_low"
        if elapsed < self._next_restart_check_s:
            return False, "restart_evaluation_interval"
        decision = scheduler.should_restart(elapsed, score, best_score, elapsed - scheduler.run_start_s, hp_ratio)
        if decision.ev_restart is not None:
            self._next_restart_check_s = elapsed + _RESTART_EVALUATION_INTERVAL_S
        assert not decision.restart or mode is ScoreMode.SHORT_RUN
        return decision.restart, decision.reason

    def begin_step(
        self,
        frame: int,
        *,
        score: float | None = None,
        hp_ratio: float | None = None,
        elapsed_s: float | None = None,
        best_score: float | None = None,
    ) -> OrchestratorStepPlan:
        directive = self._guard.begin_step(frame)
        advanced = directive.tier <= DegradeTier.FAST_NO_FLOW
        scheduler = self._scheduler
        scheduler.observe_score(self._game_time(frame, elapsed_s), score)
        elapsed = scheduler.elapsed_s
        phase = self._advance_phase(elapsed, advanced)
        arm = self._select_arm(phase, advanced, score)
        restart, reason = self._restart_plan(directive, elapsed, score, best_score, hp_ratio)
        return OrchestratorStepPlan(
            step_directive=directive,
            selected_arm=arm,
            request_restart=restart,
            allow_vlm_compile=advanced and directive.allow_vlm_dispatch and phase in _VLM_PHASES,
            phase=phase.value,
            reason=reason,
        )

    def end_step(self, elapsed_ms: float | None = None) -> float:
        return self._guard.end_step(elapsed_ms)

    def detect_memory_leaks(self, growth_threshold: int = 100) -> list[str]:
        return self._guard.detect_memory_leaks(growth_threshold=growth_threshold)

    def summary(self) -> dict[str, Any]:
        return {"runtime_guard": self._guard.summary(), "meta_scheduler": self._scheduler.snapshot()}
