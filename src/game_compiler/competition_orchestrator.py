"""Coordinate the wall-clock watchdog and virtual-time bestScore scheduler.

EXPLOIT freezes broad arm search. It does not zero the compile budget for the
rest of the episode: policy expiry, a scene or mechanism shift, harm, or a
stall may grant a cooldown-limited refresh.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .meta_scheduler import BestScoreMetaScheduler, MetaSchedulerConfig, Phase, ScoreMode, fit_config_to_budget
from .runtime_guard import DegradeTier, GameBoundaryReport, RuntimeGuard, RuntimeGuardConfig, StepDirective


__all__ = ["CompetitionOrchestrator", "OrchestratorConfig", "OrchestratorStepPlan"]

_VLM_PHASES = frozenset((Phase.DISCOVERY, Phase.POLICY_SEARCH))
# Expected-best integration is useful on the scale of seconds. Space full
# evaluations apart while continuing to observe scores every step.
_RESTART_EVALUATION_INTERVAL_S = 2.0
# One refresh reason per grant, in this priority order.
_REFRESH_REASONS = (
    "policy_expired",
    "scene_shift",
    "mechanism_shift",
    "harmed",
    "stalled",
)


@dataclass(frozen=True)
class OrchestratorConfig:
    """Competition wall budget and per-game virtual budget with a shared frame cap."""

    runtime_guard: RuntimeGuardConfig = field(default_factory=RuntimeGuardConfig)
    meta_scheduler: MetaSchedulerConfig = field(default_factory=MetaSchedulerConfig)
    enable_meta_restarts: bool = True
    enable_abba_search: bool = True
    # Per-episode cap on EXPLOIT refreshes. Search-phase compiles do not spend it.
    # 16 grants * a 30 s policy TTL cover the post-search remainder of a 600 s episode.
    exploit_refresh_budget: int = 16
    exploit_refresh_cooldown_s: float = 20.0

    def __post_init__(self) -> None:
        if self.runtime_guard.frames_per_game != self.meta_scheduler.total_frames:
            raise ValueError("runtime_guard.frames_per_game must match meta_scheduler.total_frames")
        if type(self.exploit_refresh_budget) is not int or self.exploit_refresh_budget < 0:
            raise ValueError("exploit_refresh_budget must be a non-negative integer")
        if not math.isfinite(self.exploit_refresh_cooldown_s) or self.exploit_refresh_cooldown_s < 0.0:
            raise ValueError("exploit_refresh_cooldown_s must be finite and non-negative")


@dataclass(frozen=True)
class OrchestratorStepPlan:
    step_directive: StepDirective
    selected_arm: str | None
    request_restart: bool
    allow_vlm_compile: bool
    phase: str
    reason: str
    vlm_compile_kind: str = "none"  # "none" | "broad" | "exploit_refresh"
    exploit_refresh_reason: str | None = None
    exploit_refresh_remaining: int | None = None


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

    def _reset_game(self, candidate_arms: Sequence[str], episode_budget_s: float | None = None) -> None:
        arms = tuple(candidate_arms)
        if not self.config.enable_abba_search:
            arms = arms[:1]
        # The scheduler constructor calls reset_game. Its arm names are fixed
        # at construction, so a new game gets its own scheduler and evidence.
        schedule = fit_config_to_budget(self.config.meta_scheduler, episode_budget_s)
        self._scheduler = BestScoreMetaScheduler(schedule, arms)
        self._trial: _ArmTrial | None = None
        self._trial_interrupted = False
        self._new_arm_evidence = False
        self._exploit_arm: str | None = None
        self._exploit_arm_cached = False
        self._next_restart_check_s = 0.0
        self._refresh_remaining = self.config.exploit_refresh_budget
        self._refresh_count = 0
        self._refresh_by_reason = {name: 0 for name in _REFRESH_REASONS}
        self._last_refresh_s: float | None = None
        self._next_refresh_s = 0.0
        self._policy_valid_until_s: float | None = None
        self._policy_installs = 0
        self._covered_s = 0.0
        self._coverage_mark_s = 0.0

    def register_cache_probe(self, name: str, size_fn: Callable[[], int]) -> None:
        self._guard.register_cache_probe(name, size_fn)

    def on_new_game(
        self, game_id: str | None = None, *, candidate_arms: Sequence[str] = (),
        episode_budget_s: float | None = None,
    ) -> GameBoundaryReport | None:
        """Start a game. A known shorter episode budget compresses the phase schedule."""
        report = self._guard.on_new_game(game_id)
        self._reset_game(candidate_arms, episode_budget_s)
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
        # The 240 s hold above only applies once POLICY_SEARCH is already the
        # entry phase. An empty catalog must not also take early_exit:single_arm
        # on the tick that crosses discovery_end_s. Named singletons still may.
        return scheduler.tick(elapsed, allow_single_arm_exit=bool(scheduler.arm_names))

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

    def _sample_coverage(self, elapsed: float) -> None:
        previous = self._coverage_mark_s
        if elapsed < previous:
            return
        valid_until = self._policy_valid_until_s
        if valid_until is not None and previous < valid_until:
            self._covered_s += min(elapsed, valid_until) - previous
        self._coverage_mark_s = elapsed

    def note_policy_install(self, ttl_s: float, *, at_s: float | None = None) -> float:
        """Record a policy bound. Later ``begin_step`` calls sample its coverage.

        The bound applies from ``at_s`` forward. Intervals already sampled stay as they were.
        """
        ttl = float(ttl_s)
        if not math.isfinite(ttl) or ttl < 0.0:
            raise ValueError("ttl_s must be finite and non-negative")
        at = self._scheduler.elapsed_s if at_s is None else float(at_s)
        if not math.isfinite(at):
            raise ValueError("at_s must be finite")
        until = at + ttl
        current = self._policy_valid_until_s
        self._policy_valid_until_s = until if current is None else max(current, until)
        self._policy_installs += 1
        return self._policy_valid_until_s

    def effective_policy_coverage(self) -> float:
        """Fraction of sampled virtual time during which an installed policy was still bound."""
        observed = self._coverage_mark_s
        if observed <= 0.0:
            return 0.0
        ratio = self._covered_s / observed
        if ratio < 0.0:
            return 0.0
        if ratio > 1.0:
            return 1.0
        return ratio

    @property
    def exploit_refresh_count(self) -> int:
        return self._refresh_count

    def coverage_snapshot(self) -> dict[str, Any]:
        return {
            "effective_policy_coverage": self.effective_policy_coverage(),
            "covered_s": self._covered_s,
            "observed_s": self._coverage_mark_s,
            "policy_valid_until_s": self._policy_valid_until_s,
            "policy_installs": self._policy_installs,
            "exploit_refresh_count": self._refresh_count,
            "exploit_refresh_remaining": self._refresh_remaining,
            "exploit_refresh_budget": self.config.exploit_refresh_budget,
            "exploit_refresh_by_reason": dict(self._refresh_by_reason),
        }

    def _refresh_trigger(
        self,
        *,
        policy_expired: bool,
        scene_shift: bool,
        mechanism_shift: bool,
        harmed: bool,
        stalled: bool,
    ) -> str | None:
        if policy_expired:
            return "policy_expired"
        if scene_shift:
            return "scene_shift"
        if mechanism_shift:
            return "mechanism_shift"
        if harmed:
            return "harmed"
        if stalled:
            return "stalled"
        return None

    def _compile_gate(
        self,
        phase: Phase,
        advanced: bool,
        allow_vlm_dispatch: bool,
        elapsed: float,
        *,
        policy_expired: bool,
        scene_shift: bool,
        mechanism_shift: bool,
        harmed: bool,
        stalled: bool,
    ) -> tuple[bool, str, str | None, int | None]:
        """Return allow, kind, refresh reason, and exploit refresh remaining.

        Discovery and policy search may compile (``broad``). EXPLOIT freezes arm
        search but can grant one cooldown-limited refresh. Remaining is ``None``
        outside EXPLOIT so a router does not apply the exploit cap during search.
        """
        if phase is not Phase.EXPLOIT:
            if advanced and allow_vlm_dispatch and phase in _VLM_PHASES:
                return True, "broad", None, None
            return False, "none", None, None
        remaining = self._refresh_remaining
        if not advanced or not allow_vlm_dispatch:
            return False, "none", None, remaining
        reason = self._refresh_trigger(
            policy_expired=policy_expired,
            scene_shift=scene_shift,
            mechanism_shift=mechanism_shift,
            harmed=harmed,
            stalled=stalled,
        )
        if reason is None or remaining <= 0:
            return False, "none", None, remaining
        if self._last_refresh_s is not None and elapsed <= self._last_refresh_s:
            return False, "none", None, remaining
        if elapsed < self._next_refresh_s:
            return False, "none", None, remaining
        self._refresh_remaining = remaining - 1
        self._refresh_count += 1
        self._refresh_by_reason[reason] += 1
        self._last_refresh_s = elapsed
        self._next_refresh_s = elapsed + self.config.exploit_refresh_cooldown_s
        return True, "exploit_refresh", reason, self._refresh_remaining

    def begin_step(
        self,
        frame: int,
        *,
        score: float | None = None,
        hp_ratio: float | None = None,
        elapsed_s: float | None = None,
        best_score: float | None = None,
        policy_expired: bool = False,
        scene_shift: bool = False,
        mechanism_shift: bool = False,
        harmed: bool = False,
        stalled: bool = False,
    ) -> OrchestratorStepPlan:
        directive = self._guard.begin_step(frame)
        advanced = directive.tier <= DegradeTier.FAST_NO_FLOW
        scheduler = self._scheduler
        scheduler.observe_score(self._game_time(frame, elapsed_s), score)
        elapsed = scheduler.elapsed_s
        self._sample_coverage(elapsed)
        phase = self._advance_phase(elapsed, advanced)
        arm = self._select_arm(phase, advanced, score)
        restart, reason = self._restart_plan(directive, elapsed, score, best_score, hp_ratio)
        allow, kind, refresh_reason, refresh_remaining = self._compile_gate(
            phase,
            advanced,
            directive.allow_vlm_dispatch,
            elapsed,
            policy_expired=bool(policy_expired),
            scene_shift=bool(scene_shift),
            mechanism_shift=bool(mechanism_shift),
            harmed=bool(harmed),
            stalled=bool(stalled),
        )
        return OrchestratorStepPlan(
            step_directive=directive,
            selected_arm=arm,
            request_restart=restart,
            allow_vlm_compile=allow,
            phase=phase.value,
            reason=reason,
            vlm_compile_kind=kind,
            exploit_refresh_reason=refresh_reason,
            exploit_refresh_remaining=refresh_remaining,
        )

    def end_step(self, elapsed_ms: float | None = None) -> float:
        return self._guard.end_step(elapsed_ms)

    def detect_memory_leaks(self, growth_threshold: int = 100) -> list[str]:
        return self._guard.detect_memory_leaks(growth_threshold=growth_threshold)

    def summary(self) -> dict[str, Any]:
        return {
            "runtime_guard": self._guard.summary(),
            "meta_scheduler": self._scheduler.snapshot(),
            "policy_coverage": self.coverage_snapshot(),
        }
