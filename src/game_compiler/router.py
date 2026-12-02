"""UUBR (Urgency / Uncertainty / Branching) event-driven consultation router (<1ms)."""
from __future__ import annotations

from dataclasses import dataclass
import math

from .contracts import FrameStamp, FrameView, TriState
from .progress import ProgressEvent


@dataclass(frozen=True)
class RouteDecision:
    mode: str  # "REACTIVE" | "REUSE" | "REQUEST_COMPILE"
    urgency: str  # "HIGH" | "MED" | "LOW"
    uncertainty: str  # "HIGH" | "LOW"
    branching: str  # "HIGH" | "LOW"
    reason: str


class UUBRRouter:
    """Discrete 3-level U/H/B router with explicit dispatch accounting and clean periodic/event arms."""

    def __init__(
        self,
        *,
        policy: str = "uubr",  # "periodic" | "event" | "uubr"
        cooldown_frames: int = 24,
        max_consults_per_episode: int = 16,
        max_gpu_seconds_per_episode: float = 6.0,
        emergency_reserve: float = .25,
    ) -> None:
        if policy not in ("periodic", "event", "uubr"):
            raise ValueError(f"Unknown router policy: {policy!r}")
        if (type(max_consults_per_episode) is not int or max_consults_per_episode < 0
                or max_gpu_seconds_per_episode < 0 or math.isnan(max_gpu_seconds_per_episode)
                or not 0 <= emergency_reserve < 1):
            raise ValueError("Invalid consultation limits or emergency reserve")
        self.policy = policy
        self.cooldown_frames = cooldown_frames
        self.max_consults_per_episode = max_consults_per_episode
        self.max_gpu_seconds_per_episode = max_gpu_seconds_per_episode
        self.normal_consult_limit = max_consults_per_episode - int(max_consults_per_episode * emergency_reserve)
        self.normal_gpu_limit = max_gpu_seconds_per_episode * (1 - emergency_reserve)
        self.reset()

    def reset(self) -> None:
        self._episode: int | None = None
        self._offered: FrameStamp | None = None
        self._outstanding: FrameStamp | None = None
        self._last_consult_frame: int | None = None
        self.consult_count: int = 0
        self.stale_discarded: int = 0
        self.gpu_seconds: float = 0.0

    def mark_dispatched(self, frame: int, *, accepted: bool = True) -> bool:
        """Record the queue outcome for the most recent consultation offer."""
        offered = self._offered
        self._offered = None
        if accepted is not True or offered is None or frame != offered.frame:
            return False
        self._outstanding = offered
        self._last_consult_frame = frame
        self.consult_count += 1
        return True

    def mark_finished(self, request: FrameStamp, current: FrameStamp, gpu_seconds: float) -> bool:
        """Consume the worker's cost exactly once and reject results from another generation."""
        if request != self._outstanding:
            return False
        if not math.isfinite(gpu_seconds) or gpu_seconds < 0:
            raise ValueError("gpu_seconds must be finite and non-negative")
        self._outstanding = None
        self.gpu_seconds += gpu_seconds
        if not request.same_generation(current) or current.frame < request.frame:
            self.stale_discarded += 1
            return False
        return True

    def discard_pending(self, *, new_scene: bool = False) -> None:
        """Invalidate queued work without refunding a dispatched consultation."""
        if self._outstanding is not None:
            self.stale_discarded += 1
        self._outstanding = self._offered = None
        if new_scene:
            self._last_consult_frame = None

    def route(
        self,
        view: FrameView,
        progress: tuple[ProgressEvent, ...],
        *,
        has_valid_macro: bool,
        inflight: bool = False,
        measured_gpu_seconds: float | None = None,
        hold_consult: bool = False,
        stalled: bool = False,
    ) -> RouteDecision:
        frame = view.stamp.frame
        if self._episode != view.stamp.episode_epoch:
            self.reset()
            self._episode = view.stamp.episode_epoch
        if measured_gpu_seconds is not None:
            self.gpu_seconds = measured_gpu_seconds
        self._offered = None
        hazard_fact = view.facts.get("hazard_imminent", TriState.UNKNOWN)
        ttc_s = view.metrics.get("nearest_ttc_s")
        has_ttc = type(ttc_s) in (int, float) and 0 <= ttc_s < math.inf

        if hazard_fact == TriState.TRUE or (has_ttc and ttc_s <= 0.45):
            urgency = "HIGH"
        elif hazard_fact != TriState.FALSE or (has_ttc and ttc_s <= 0.90):
            urgency = "MED"
        else:
            urgency = "LOW"

        had_scene_shift = any(ev.channel == "scene_transition" and ev.frame_window[1] == frame for ev in progress)
        unexplained = (
            view.facts.get("gameplay_confirmed", TriState.UNKNOWN) == TriState.UNKNOWN
            or view.facts.get("plan_failed") == TriState.TRUE
            or had_scene_shift
            or stalled
            or not has_valid_macro
        )
        uncertainty = "HIGH" if unexplained else "LOW"
        branching = "HIGH" if sum(target.is_current(view.stamp) for target in view.targets) >= 3 else "LOW"

        # Hard real-time invariant: HIGH urgency NEVER waits for VLM consultation!
        if urgency == "HIGH":
            return RouteDecision("REACTIVE", urgency, uncertainty, branching, "high_urgency_local_skill")

        emergency = (
            self.policy == "uubr" and not has_valid_macro
            and view.facts.get("gameplay_confirmed") == TriState.TRUE
            and (view.facts.get("plan_failed") == TriState.TRUE or any(
                event.channel in {"health_delta", "lives_delta"} and event.after < event.before
                for event in progress
            ))
        )
        urgent_budget = emergency and urgency == "LOW"
        consult_limit = self.max_consults_per_episode if urgent_budget else self.normal_consult_limit
        gpu_limit = self.max_gpu_seconds_per_episode if urgent_budget else self.normal_gpu_limit
        budget_ok = (
            not inflight
            and not hold_consult
            and self._outstanding is None
            and self.consult_count < consult_limit
            and self.gpu_seconds < gpu_limit
            and (self._last_consult_frame is None or frame - self._last_consult_frame >= self.cooldown_frames)
        )

        # Clean periodic control arm: consults on schedule regardless of `has_valid_macro`!
        if self.policy == "periodic":
            if budget_ok:
                self._offered = view.stamp
                return RouteDecision("REQUEST_COMPILE", urgency, uncertainty, branching, "periodic_consult")
            return RouteDecision("REUSE" if has_valid_macro else "REACTIVE", urgency, uncertainty, branching, "periodic_between_ticks")

        if stalled and urgency == "LOW" and budget_ok and view.facts.get("gameplay_confirmed") == TriState.TRUE:
            self._offered = view.stamp
            return RouteDecision("REQUEST_COMPILE", urgency, uncertainty, branching, "skill_stall")

        if urgent_budget and budget_ok:
            self._offered = view.stamp
            return RouteDecision("REQUEST_COMPILE", urgency, uncertainty, branching, "emergency_consult")

        if has_valid_macro and uncertainty == "LOW":
            return RouteDecision("REUSE", urgency, uncertainty, branching, "reuse_verified_macro")

        if not budget_ok:
            return RouteDecision("REACTIVE", urgency, uncertainty, branching, "consult_budget_or_cooldown")

        if self.policy == "event":
            if uncertainty == "HIGH":
                self._offered = view.stamp
                return RouteDecision("REQUEST_COMPILE", urgency, uncertainty, branching, "event_uncertainty")
            return RouteDecision("REACTIVE", urgency, uncertainty, branching, "event_idle")

        # Full UUBR: consult when U is LOW and (H is HIGH or B is HIGH without valid macro)
        if urgency == "LOW" and (uncertainty == "HIGH" or (branching == "HIGH" and not has_valid_macro)):
            self._offered = view.stamp
            return RouteDecision("REQUEST_COMPILE", urgency, uncertainty, branching, "uubr_low_u_high_hb")

        return RouteDecision("REACTIVE", urgency, uncertainty, branching, "uubr_local_fallback")
