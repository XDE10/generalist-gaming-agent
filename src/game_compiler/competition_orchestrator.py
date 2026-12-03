"""Coordinate the wall-clock watchdog and virtual-time bestScore scheduler.

EXPLOIT freezes broad arm search. It does not zero the compile budget for the
rest of the episode: policy expiry, a scene or mechanism shift, harm, or a
stall may grant a cooldown-limited refresh.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .contracts import FrameStamp
from .meta_scheduler import BestScoreMetaScheduler, MetaSchedulerConfig, Phase, ScoreMode, fit_config_to_budget
from .runtime_guard import DegradeTier, GameBoundaryReport, RuntimeGuard, RuntimeGuardConfig, StepDirective


__all__ = ["CompileGrant", "PolicyAvailability", "CompetitionOrchestrator", "OrchestratorConfig", "OrchestratorStepPlan"]

_VLM_PHASES = frozenset((Phase.DISCOVERY, Phase.POLICY_SEARCH))
# Expected-best integration is useful on the scale of seconds. Space full
# evaluations apart while continuing to observe scores every step.
_RESTART_EVALUATION_INTERVAL_S = 2.0
# Early assistance shares the existing router's ordinary budget. It never
# grants control authority or spends the EXPLOIT/emergency refresh reserve.
_CONTROL_RECOVERY_MAX_CONSULTS = 2
_HOST_REQUEST_KIND = object()
# One refresh reason per grant, in this priority order.
_REFRESH_REASONS = (
    "policy_expired",
    "scene_shift",
    "mechanism_shift",
    "harmed",
    "stalled",
)


_COST_KINDS = frozenset({"cuda_event_span", "server_inference_wall", "request_wall"})
_COMPILE_EVENTS = frozenset({"offered", "accepted", "started", "completed", "consumed", "rejected",
                             "superseded", "failed", "timed_out", "cancelled", "expired"})


@dataclass(frozen=True)
class CompileGrant:
    grant_id: str
    stamp: FrameStamp
    reason: str
    estimated_cost_s: float
    cost_kind: str
    expires_at_frame: int

    def __post_init__(self) -> None:
        if (not isinstance(self.grant_id, str) or not 0 < len(self.grant_id) <= 128
                or self.cost_kind not in _COST_KINDS or self.reason not in _REFRESH_REASONS):
            raise ValueError("Invalid compile grant identity, reason or cost kind")
        if (type(self.estimated_cost_s) not in (int, float)
                or not math.isfinite(self.estimated_cost_s) or self.estimated_cost_s < 0):
            raise ValueError("Invalid compile estimate")
        if self.expires_at_frame < self.stamp.frame:
            raise ValueError("Invalid grant lifetime")


@dataclass(frozen=True)
class PolicyAvailability:
    source: FrameStamp
    expiry: int
    roles_resolved: bool
    executable: bool
    observed: FrameStamp
    mount_count: int = 0

    @property
    def available(self) -> bool:
        return (self.source.same_generation(self.observed)
                and self.source.frame <= self.observed.frame < self.expiry
                and self.roles_resolved and self.executable)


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
    compile_grant: CompileGrant | None = None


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
        self._control_recovery_enabled = os.environ.get("GGC_CONTROL_RECOVERY", "0") == "1"
        self._compile_request_kind = ("coach" if any(os.environ.get(name, "0") == "1" for name in
                                      ("GGC_EPISODE_MEMORY", "GGC_PROGRAM_RUNTIME")) else "compile")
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
        self._game_generation = getattr(self, "_game_generation", 0) + 1
        self._grant_sequence = getattr(self, "_grant_sequence", 0)
        self._compile_records = getattr(self, "_compile_records", {})
        self._settled_by_kind = getattr(self, "_settled_by_kind", {})
        self._all_settlements = getattr(self, "_all_settlements", 0)
        self._game_cost_by_kind = {}
        self._current_grant = None
        self._availability = None
        self._refresh_remaining = self.config.exploit_refresh_budget
        self._refresh_count = 0
        self._refresh_by_reason = {name: 0 for name in _REFRESH_REASONS}
        self._last_refresh_s: float | None = None
        self._next_refresh_s = 0.0
        self._policy_valid_until_s: float | None = None
        self._policy_installs = 0
        self._covered_s = 0.0
        self._coverage_mark_s = 0.0
        self._control_recovery_ready = False
        self._control_recovery_accepted_start: int | None = None

    def register_cache_probe(self, name: str, size_fn: Callable[[], int]) -> None:
        self._guard.register_cache_probe(name, size_fn)

    def on_new_game(
        self, game_id: str | None = None, *, candidate_arms: Sequence[str] = (),
        episode_budget_s: float | None = None,
    ) -> GameBoundaryReport | None:
        """Start a game. A known shorter episode budget compresses the phase schedule."""
        self._drain_compile_events()
        # Unoffered reservations have no worker owner. Accepted work (including
        # a start event still queued on the worker) stays alive until its event.
        for key, record in tuple(self._compile_records.items()):
            if record["terminal"] is None and not record["accepted"]:
                self.note_compile_event(key, None, "cancelled", reason="game_boundary_before_acceptance")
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
        """Compatibility for callers without source metadata; new runtime uses availability."""
        ttl = float(ttl_s)
        at = self._scheduler.elapsed_s if at_s is None else float(at_s)
        if not math.isfinite(ttl) or ttl < 0 or not math.isfinite(at):
            raise ValueError("Invalid policy lifetime")
        self._sample_coverage(at)
        self._policy_valid_until_s = at + ttl
        self._policy_installs += 1
        return self._policy_valid_until_s

    def note_policy_availability(self, availability: PolicyAvailability | None, *, at_s: float) -> None:
        if not math.isfinite(at_s):
            raise ValueError("Invalid coverage clock")
        self._sample_coverage(at_s)
        previous = self._availability
        self._availability = availability
        if availability is None or not availability.available:
            self._policy_valid_until_s = None
            return
        if previous is None or previous.mount_count != availability.mount_count:
            self._policy_installs += 1
        # Expiry is anchored to the source, not to asynchronous mount time.
        self._policy_valid_until_s = at_s + (availability.expiry - availability.observed.frame) / self.config.meta_scheduler.fps

    def bind_compile_worker(self, worker: Any, *, audit_sink: Any = None) -> None:
        self._compile_worker = worker
        self._compile_audit_sink = audit_sink
        if self._control_recovery_accepted_start is None and hasattr(worker, "stats"):
            accepted = worker.stats().get("accepted")
            if type(accepted) is int and accepted >= 0:
                self._control_recovery_accepted_start = accepted

    def _control_recovery_consults(self) -> int | None:
        """Count only worker-accepted requests, never failed offers or grants."""
        worker = getattr(self, "_compile_worker", None)
        baseline = self._control_recovery_accepted_start
        if worker is None or baseline is None or not hasattr(worker, "stats"):
            return None
        accepted = worker.stats().get("accepted")
        if type(accepted) is not int or accepted < baseline:
            return None
        return accepted - baseline

    def _drain_compile_events(self) -> None:
        worker = getattr(self, "_compile_worker", None)
        if worker is not None and hasattr(worker, "poll_events"):
            for event in worker.poll_events():
                audit_event = dict(event)
                event.pop("audit", None)
                grant_id = event.pop("grant_id", None)
                accepted = True
                if grant_id is not None:
                    accepted = self.note_compile_event(grant_id, **event)
                sink = getattr(self, "_compile_audit_sink", None)
                if accepted and sink is not None:
                    sink(audit_event)

    def reserve_refresh(self, signals: dict[str, bool], stamp: FrameStamp, *,
                        estimated_cost_s: float = 0.25, cost_kind: str = "request_wall") -> CompileGrant | None:
        reason = self._refresh_trigger(**{name: bool(signals.get(name, False)) for name in _REFRESH_REASONS})
        elapsed = self._scheduler.elapsed_s
        if reason is None or self._refresh_remaining <= 0 or elapsed < self._next_refresh_s:
            return None
        for record in self._compile_records.values():
            if record["game"] != self._game_generation or record["terminal"] is not None:
                continue
            grant = record["grant"]
            if not record["started"] and not record["accepted"] and stamp.frame > grant.expires_at_frame:
                self.note_compile_event(grant.grant_id, None, "expired", reason="reservation_expired")
            else:
                return None
        self._grant_sequence += 1
        grant = CompileGrant(f"refresh-{self._game_generation}-{self._grant_sequence}", stamp, reason,
                             estimated_cost_s, cost_kind, stamp.frame + 4)
        self._compile_records[grant.grant_id] = {
            "grant": grant, "game": self._game_generation, "request_id": None,
            "accepted": False, "started": False, "settled": False, "terminal": None,
            "consumed": False, "events": [], "previous_next": self._next_refresh_s,
            "previous_last": self._last_refresh_s,
        }
        # Only terminal audit rows may be pruned. Active liabilities are never discarded.
        terminal = [key for key, value in self._compile_records.items() if value["terminal"] is not None]
        for key in terminal[:-64]:
            del self._compile_records[key]
        return grant

    def note_compile_event(self, grant_id: str, request_id: str | None, event: str, *,
                           charged_inference_s: float | None = None, measurement_kind: str | None = None,
                           reason: str | None = None, request_kind: str | object = _HOST_REQUEST_KIND) -> bool:
        """Apply an idempotent event after validating its entire transition.

        A reservation spends no quota. Acceptance reserves a slot; an unstarted
        terminal refunds it. Actual starts are liabilities until a measured
        terminal event settles them once, in their own measurement currency.
        """
        # Worker events carry an explicit channel. Host-only reservation
        # cancellation has no request yet and uses the configured channel.
        if request_kind is _HOST_REQUEST_KIND:
            request_kind = self._compile_request_kind
        if type(request_kind) is not str or request_kind != self._compile_request_kind:
            return False
        if event not in _COMPILE_EVENTS:
            raise ValueError("Unknown compile event")
        record = self._compile_records.get(grant_id)
        if record is None or event in record["events"]:
            return False
        if request_id is not None and record["request_id"] not in (None, request_id):
            return False
        if request_id is None and record["accepted"]:
            return False
        terminal_events = {"completed", "rejected", "superseded", "failed", "timed_out", "cancelled", "expired"}
        if record["terminal"] is not None:
            # A result may complete and subsequently expire before consumption.
            # Preserve that audit transition without charging its inference twice.
            if record["terminal"] != "completed" or event not in {"consumed", "expired", "superseded", "cancelled"}:
                return False
            if event == "consumed" and record.get("result_disposition") in {"expired", "superseded", "cancelled"}:
                return False
            record["events"].append(event)
            record["result_disposition"] = event
            record["consumed"] = event == "consumed"
            return True
        if event == "accepted" and request_id is None:
            raise ValueError("Accepted grant requires a request identity")
        if event == "started" and not record["accepted"]:
            raise ValueError("A compile cannot start before acceptance")
        if event == "completed" and not record["started"]:
            raise ValueError("Completion without a started request")
        if event == "consumed":
            return False
        cost, kind = None, None
        if event in terminal_events and record["started"]:
            # Unknown cost remains an outstanding liability; do not falsely
            # settle it using the cold .25 s estimate or release a new grant.
            if charged_inference_s is None or measurement_kind is None:
                raise ValueError("Started work requires a measured terminal charge and cost kind")
            if measurement_kind not in _COST_KINDS:
                raise ValueError("Unknown cost measurement kind")
            if isinstance(charged_inference_s, bool):
                raise ValueError("Invalid inference charge")
            cost = float(charged_inference_s)
            if not math.isfinite(cost) or cost < 0:
                raise ValueError("Invalid inference charge")
            kind = measurement_kind
        # No mutations above this point. A rejected malformed event can be
        # retried with evidence without leaving a half-settled record.
        if request_id is not None:
            record["request_id"] = request_id
        grant = record["grant"]
        current_game = record["game"] == self._game_generation
        if event == "accepted":
            record["accepted"] = True
            if current_game:
                self._refresh_remaining -= 1
                self._refresh_count += 1
                self._refresh_by_reason[grant.reason] += 1
                self._last_refresh_s = self._scheduler.elapsed_s
                self._next_refresh_s = self._last_refresh_s + self.config.exploit_refresh_cooldown_s
        elif event == "started":
            record["started"] = True
        elif event in terminal_events:
            record["terminal"] = event
            record["reason"] = reason
            if record["started"]:
                record.update(settled=True, charged_inference_s=cost, measurement_kind=kind)
                self._all_settlements += 1
                self._settled_by_kind[kind] = self._settled_by_kind.get(kind, 0.0) + cost
                if current_game:
                    self._game_cost_by_kind[kind] = self._game_cost_by_kind.get(kind, 0.0) + cost
            elif record["accepted"] and current_game:
                self._refresh_remaining += 1
                self._refresh_count -= 1
                self._refresh_by_reason[grant.reason] -= 1
                self._next_refresh_s = record["previous_next"]
                self._last_refresh_s = record["previous_last"]
        record["events"].append(event)
        return True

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
            "charged_inference_s_by_kind": dict(self._game_cost_by_kind),
            "all_games_charged_by_kind": dict(self._settled_by_kind),
            "settlements": self._all_settlements,
            "compile_grants": [{**{k: v for k, v in row.items() if k != "grant"},
                                "grant_id": key, "reason": row["grant"].reason}
                               for key, row in self._compile_records.items()],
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
            if (self._control_recovery_enabled and phase is Phase.BOOTSTRAP
                    and advanced and allow_vlm_dispatch and self._control_recovery_ready
                    and not self._scheduler.controls_verified
                    and elapsed >= self._scheduler.config.min_bootstrap_s):
                accepted = self._control_recovery_consults()
                if accepted is not None and accepted < _CONTROL_RECOVERY_MAX_CONSULTS:
                    # A normal compile, not a refresh grant: router urgency,
                    # in-flight, cooldown and ordinary reserve gates still apply.
                    return True, "control_recovery", None, None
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
        stamp = self._step_stamp
        grant = self.reserve_refresh(
            {"policy_expired": policy_expired, "scene_shift": scene_shift,
             "mechanism_shift": mechanism_shift, "harmed": harmed, "stalled": stalled},
            stamp, estimated_cost_s=self._step_estimate, cost_kind=self._step_cost_kind,
        )
        self._current_grant = grant
        return (grant is not None, "exploit_refresh" if grant is not None else "none",
                reason if grant is not None else None, self._refresh_remaining)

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
        stamp: FrameStamp | None = None,
        estimated_cost_s: float = 0.25, cost_kind: str = "request_wall",
        control_recovery_ready: bool = False,
        controls_verified: bool | None = None,
    ) -> OrchestratorStepPlan:
        if type(control_recovery_ready) is not bool or (controls_verified is not None and type(controls_verified) is not bool):
            raise ValueError("Control recovery signals must be booleans")
        self._drain_compile_events()
        self._current_grant = None
        self._step_stamp = stamp or FrameStamp(self._game_generation, 0, frame)
        self._step_estimate, self._step_cost_kind = estimated_cost_s, cost_kind
        directive = self._guard.begin_step(frame)
        advanced = directive.tier <= DegradeTier.FAST_NO_FLOW
        scheduler = self._scheduler
        self._control_recovery_ready = control_recovery_ready
        if self._control_recovery_enabled and controls_verified is not None:
            # Only the caller's existing receipt-backed evidence can activate
            # the scheduler's already-defined system-identification early exit.
            scheduler.controls_verified = controls_verified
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
            compile_grant=self._current_grant,
        )

    def end_step(self, elapsed_ms: float | None = None) -> float:
        return self._guard.end_step(elapsed_ms)

    def detect_memory_leaks(self, growth_threshold: int = 100) -> list[str]:
        return self._guard.detect_memory_leaks(growth_threshold=growth_threshold)

    def summary(self) -> dict[str, Any]:
        self._drain_compile_events()
        return {
            "runtime_guard": self._guard.summary(),
            "meta_scheduler": self._scheduler.snapshot(),
            "policy_coverage": self.coverage_snapshot(),
            "control_recovery": {"enabled": self._control_recovery_enabled,
                                 "compile_request_kind": self._compile_request_kind,
                                 "accepted_since_game_start": self._control_recovery_consults(),
                                 "bootstrap_consult_cap": _CONTROL_RECOVERY_MAX_CONSULTS},
        }
