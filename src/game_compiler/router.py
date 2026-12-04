"""UUBR (Urgency / Uncertainty / Branching) event-driven consultation router (<1ms)."""
from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from typing import Any, Mapping
import math

from .contracts import FrameStamp, FrameView, TriState
from .progress import ProgressEvent


_REJECTION_REASONS = (
    "budget_exhausted",
    "consult_cap",
    "cooldown",
    "inflight",
    "exploit_refresh_cap",
)


@dataclass(frozen=True)
class RouteDecision:
    mode: str  # "REACTIVE" | "REUSE" | "REQUEST_COMPILE"
    urgency: str  # "HIGH" | "MED" | "LOW"
    uncertainty: str  # "HIGH" | "LOW"
    branching: str  # "HIGH" | "LOW"
    reason: str
    rejection_reason: str | None = None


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
        self._rejection_counts = {name: 0 for name in _REJECTION_REASONS}
        self.last_rejection_reason: str | None = None
        self.reserved_next_gpu_s: float | None = None
        self.cost_kind: str = "cuda_event_span"
        self.cost_by_kind: dict[str, float] = {}
        self._dispatched_grants: deque[str] = deque(maxlen=64)

    def rejection_counts(self) -> dict[str, int]:
        """Copy of per-episode consult refusals, keyed by the blocking gate."""
        return dict(self._rejection_counts)

    def mark_dispatched(self, frame: int, *, accepted: bool = True, grant_id: str | None = None) -> bool:
        """Record the queue outcome for the most recent consultation offer."""
        offered = self._offered
        self._offered = None
        if (accepted is not True or offered is None or frame != offered.frame
                or grant_id is not None and grant_id in self._dispatched_grants):
            return False
        if grant_id is not None:
            self._dispatched_grants.append(grant_id)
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

    def _note_block(self, reason: str | None) -> None:
        if reason is None:
            return
        self._rejection_counts[reason] = self._rejection_counts.get(reason, 0) + 1
        self.last_rejection_reason = reason

    def _offer(self, stamp: FrameStamp, estimated_next_gpu_s: float | None) -> None:
        self._offered = stamp
        self.reserved_next_gpu_s = None if estimated_next_gpu_s is None else float(estimated_next_gpu_s)

    @staticmethod
    def _check_estimate(estimated_next_gpu_s: float | None) -> None:
        if estimated_next_gpu_s is None:
            return
        if (isinstance(estimated_next_gpu_s, bool) or not isinstance(estimated_next_gpu_s, (int, float))
                or not math.isfinite(estimated_next_gpu_s) or estimated_next_gpu_s < 0):
            raise ValueError("estimated_next_gpu_s must be finite and non-negative")

    @staticmethod
    def _check_refresh_remaining(exploit_refresh_remaining: int | None) -> None:
        if exploit_refresh_remaining is None:
            return
        if type(exploit_refresh_remaining) is not int or exploit_refresh_remaining < 0:
            raise ValueError("exploit_refresh_remaining must be a non-negative int or None")

    def _gpu_budget_allows(self, gpu_limit: float, estimated_next_gpu_s: float | None) -> bool:
        # Spent cost must stay strictly under the limit. A provided estimate additionally
        # reserves the next compile so a request that would cross the limit is not started.
        if not self.gpu_seconds < gpu_limit or any(value >= gpu_limit for value in self.cost_by_kind.values()):
            return False
        if estimated_next_gpu_s is None:
            return True
        return self.gpu_seconds + float(estimated_next_gpu_s) <= gpu_limit

    def _consult_block_reason(
        self,
        frame: int,
        *,
        inflight: bool,
        hold_consult: bool,
        consult_limit: int,
        gpu_limit: float,
        estimated_next_gpu_s: float | None,
        exploit_refresh_remaining: int | None,
    ) -> str | None:
        if inflight or hold_consult or self._outstanding is not None:
            return "inflight"
        if exploit_refresh_remaining is not None and exploit_refresh_remaining <= 0:
            return "exploit_refresh_cap"
        if self.consult_count >= consult_limit:
            return "consult_cap"
        if not self._gpu_budget_allows(gpu_limit, estimated_next_gpu_s):
            return "budget_exhausted"
        if self._last_consult_frame is not None and frame - self._last_consult_frame < self.cooldown_frames:
            return "cooldown"
        return None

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
        estimated_next_gpu_s: float | None = None,
        exploit_refresh_remaining: int | None = None,
        compile_grant: Any = None,
        measured_cost_by_kind: Mapping[str, float] | None = None,
        cost_kind: str = "cuda_event_span",
    ) -> RouteDecision:
        self._check_estimate(estimated_next_gpu_s)
        self._check_refresh_remaining(exploit_refresh_remaining)
        frame = view.stamp.frame
        if self._episode != view.stamp.episode_epoch:
            self.reset()
            self._episode = view.stamp.episode_epoch
        if measured_cost_by_kind is not None:
            if cost_kind not in {"cuda_event_span", "server_inference_wall", "request_wall"}:
                raise ValueError("Unknown cost measurement kind")
            if any(key not in {"cuda_event_span", "server_inference_wall", "request_wall"}
                   or isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or value < 0 for key, value in measured_cost_by_kind.items()):
                raise ValueError("Invalid measured cost ledger")
            self.cost_by_kind = dict(measured_cost_by_kind)
            self.cost_kind = cost_kind
            self.gpu_seconds = self.cost_by_kind.get(cost_kind, 0.0)
        elif measured_gpu_seconds is not None:
            if not math.isfinite(measured_gpu_seconds) or measured_gpu_seconds < 0:
                raise ValueError("Invalid measured cost")
            self.gpu_seconds = measured_gpu_seconds
        self._offered = None
        self.reserved_next_gpu_s = None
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
        refresh = compile_grant is not None
        if refresh:
            valid = (compile_grant.stamp.same_generation(view.stamp)
                     and compile_grant.stamp.frame <= frame <= compile_grant.expires_at_frame)
            why = "invalid_grant" if not valid else (
                "duplicate_grant" if compile_grant.grant_id in self._dispatched_grants else
                "missing_estimate" if estimated_next_gpu_s is None else None)
            if why is not None:
                self._note_block(why)
                return RouteDecision("REUSE" if has_valid_macro else "REACTIVE", urgency, "HIGH", "LOW", why, why)
        unexplained = (
            refresh
            or view.facts.get("gameplay_confirmed", TriState.UNKNOWN) == TriState.UNKNOWN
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
        urgent_budget = (emergency and urgency == "LOW") or refresh
        consult_limit = self.max_consults_per_episode if urgent_budget else self.normal_consult_limit
        gpu_limit = self.max_gpu_seconds_per_episode if urgent_budget else self.normal_gpu_limit
        block = self._consult_block_reason(
            frame,
            inflight=inflight,
            hold_consult=hold_consult,
            consult_limit=consult_limit,
            gpu_limit=gpu_limit,
            estimated_next_gpu_s=estimated_next_gpu_s,
            exploit_refresh_remaining=exploit_refresh_remaining,
        )
        budget_ok = block is None

        if refresh and budget_ok:
            self._offer(view.stamp, estimated_next_gpu_s)
            return RouteDecision("REQUEST_COMPILE", urgency, uncertainty, branching,
                                 f"exploit_refresh:{compile_grant.reason}")

        # Clean periodic control arm: consults on schedule regardless of `has_valid_macro`!
        if self.policy == "periodic":
            if budget_ok:
                self._offer(view.stamp, estimated_next_gpu_s)
                return RouteDecision("REQUEST_COMPILE", urgency, uncertainty, branching, "periodic_consult")
            self._note_block(block)
            return RouteDecision(
                "REUSE" if has_valid_macro else "REACTIVE", urgency, uncertainty, branching,
                "periodic_between_ticks", block,
            )

        if stalled and urgency == "LOW" and budget_ok and view.facts.get("gameplay_confirmed") == TriState.TRUE:
            self._offer(view.stamp, estimated_next_gpu_s)
            return RouteDecision("REQUEST_COMPILE", urgency, uncertainty, branching, "skill_stall")

        if urgent_budget and budget_ok:
            self._offer(view.stamp, estimated_next_gpu_s)
            return RouteDecision("REQUEST_COMPILE", urgency, uncertainty, branching, "emergency_consult")

        if has_valid_macro and uncertainty == "LOW":
            return RouteDecision("REUSE", urgency, uncertainty, branching, "reuse_verified_macro")

        if not budget_ok:
            self._note_block(block)
            return RouteDecision("REACTIVE", urgency, uncertainty, branching, "consult_budget_or_cooldown", block)

        if self.policy == "event":
            if uncertainty == "HIGH":
                self._offer(view.stamp, estimated_next_gpu_s)
                return RouteDecision("REQUEST_COMPILE", urgency, uncertainty, branching, "event_uncertainty")
            return RouteDecision("REACTIVE", urgency, uncertainty, branching, "event_idle")

        # Full UUBR: consult when U is LOW and (H is HIGH or B is HIGH without valid macro)
        # A confirmed pointer-driven board may animate its UI indefinitely
        # without yielding a hero or a collision estimate. Read the frame
        # asynchronously under the normal budget while the shield stays live.
        pointer_consult = (
            urgency == "MED" and not has_ttc and not has_valid_macro
            and view.facts.get("gameplay_confirmed") == TriState.TRUE
            and view.facts.get("scene_changed") == TriState.FALSE
            and "mouse" in view.capabilities and not view.input_state.get("allowed_move_keys")
            and not view.input_state.get("modal_open") and not view.input_state.get("awaiting_commit")
        )
        if pointer_consult:
            self._offer(view.stamp, estimated_next_gpu_s)
            return RouteDecision("REQUEST_COMPILE", urgency, uncertainty, branching, "pointer_board_consult")
        if urgency == "LOW" and (uncertainty == "HIGH" or (branching == "HIGH" and not has_valid_macro)):
            self._offer(view.stamp, estimated_next_gpu_s)
            return RouteDecision("REQUEST_COMPILE", urgency, uncertainty, branching, "uubr_low_u_high_hb")

        return RouteDecision("REACTIVE", urgency, uncertainty, branching, "uubr_local_fallback")
