"""Coordinate live compiler proposals without moving inference onto Agent.step()."""
from __future__ import annotations

from collections import Counter, deque
from typing import Any

from .compiler import AsyncCompilerWorker, CompilerBackend, HeuristicCompilerBackend
from .contracts import ActionProposal, FrameStamp, FrameView, TriState
from .frame_view import FrameViewBuilder
from .macro import MacroRuntime
from .progress import ProgressLedger
from .router import UUBRRouter
from .skills import SkillExecutor, can_preserve_inputs, program_lease, release_inputs


class CompilerController:
    """Use the same verification and guarded executor for live and shadow modes."""

    def __init__(self, backend: CompilerBackend | None, route_policy: str = "uubr") -> None:
        self.builder = FrameViewBuilder()
        self.progress = ProgressLedger()
        self.router = UUBRRouter(policy=route_policy, max_gpu_seconds_per_episode=8.0)
        self.skills = SkillExecutor()
        self.macro = MacroRuntime(self.skills)
        self.worker = AsyncCompilerWorker(backend if backend is not None else HeuristicCompilerBackend())
        self._turn_counts: Counter[str] = Counter()
        self._completions: deque[dict[str, Any]] = deque(maxlen=64)
        self._last_stamp: FrameStamp | None = None
        self._high_urgency = False
        self._plan_failed = False

    def reset_episode(self) -> None:
        self.worker.invalidate_epoch()
        self.builder.reset()
        self.progress.reset()
        self.router.reset()
        self.macro = MacroRuntime(self.skills)
        self._last_stamp = None
        self._high_urgency = False
        self._plan_failed = False
        self._completions.clear()
        self._turn_counts.clear()

    def finish_episode(self) -> None:
        """Cancel action authority and pending inference at a terminal observation."""
        self.worker.invalidate_epoch()
        self.router.discard_pending()
        self.macro.invalidate("episode_terminal")

    def close(self) -> None:
        self.worker.close(timeout=5.0)

    def _reflex(self, view: FrameView) -> ActionProposal:
        candidate = self.skills.propose("reactive_move", view, max_frames=2)
        cadence = view.input_state["grid_frames"]
        effect_frame = (view.stamp.frame // cadence + 1) * cadence
        if candidate is not None and not candidate.abstained:
            compiled = program_lease(view, candidate.tool, candidate.action_params(), effect_frame)
            if compiled is not None and compiled <= candidate.lease_frames:
                return candidate
        if can_preserve_inputs(view):
            return ActionProposal("skip", {}, 1, "high_urgency:observe", "reactive_move")
        return release_inputs("high_urgency:release", "reactive_move")

    def tick(
        self, obs: Any, ledger: Any, state: Any, ocr_result: Any, bootstrap: Any,
        small_bgr: Any, *, can_control: bool,
    ) -> ActionProposal | None:
        view = self.builder.build(obs, ledger, state, ocr_result, bootstrap, small_bgr,
                                  plan_failed=self._plan_failed)
        stamp = view.stamp
        cancelled = None
        if self._last_stamp is not None and not self._last_stamp.same_generation(stamp):
            self.worker.invalidate_epoch()
            self.router.discard_pending(new_scene=True)
            cancelled = self.macro.invalidate("scene_changed")
            self._plan_failed = False
            self._high_urgency = False
        self._last_stamp = stamp
        receipt = ledger.last_receipt
        progress = self.progress.observe(view, receipt)
        may_act = can_control and view.facts["gameplay_confirmed"] == TriState.TRUE
        completed = self.worker.poll_result(stamp)
        plan = None
        if completed is not None:
            self._completions.append({
                "request_id": completed.request_id, "issued_frame": completed.stamp.frame,
                "observed_frame": stamp.frame, "status": completed.status, "schema_valid": completed.schema_valid,
                "ttft_ms": completed.ttft_ms, "total_ms": completed.total_ms,
                "output_tokens": completed.output_tokens, "gpu_s": completed.gpu_s,
            })
            if self.router.mark_finished(completed.stamp, stamp, completed.gpu_s):
                plan = completed.plan
        route = self.router.route(view, progress, has_valid_macro=self.macro.active or (plan is not None and may_act),
                                  inflight=self.worker.inflight,
                                  measured_gpu_seconds=self.worker.gpu_seconds_for(stamp.episode_epoch))
        self._turn_counts[route.mode.lower()] += 1
        if route.urgency == "HIGH":
            if not self._high_urgency:
                self.worker.invalidate_epoch()
                self.router.discard_pending()
            self._high_urgency = True
            high_cancel = self.macro.invalidate("high_urgency")
            if can_control:
                self._turn_counts["local_reflex"] += 1
                return self._reflex(view)
            if not can_preserve_inputs(view):
                return cancelled or high_cancel
            return None
        self._high_urgency = False

        if cancelled is not None and not can_preserve_inputs(view):
            return cancelled
        if route.mode == "REQUEST_COMPILE" and state.picture_frame == stamp.frame:
            request = self.builder.request(obs, view, small_bgr, self.progress.recent())
            if request is not None and self.worker.offer(request):
                self.router.mark_dispatched(stamp.frame)
        if not may_act:
            cancelled = self.macro.invalidate("control_unavailable") if self.macro.active else None
            return cancelled if not can_preserve_inputs(view) else None

        if plan is not None and not self.macro.active:
            if self.macro.start(plan, view, expires_at_frame=completed.expires_at_frame):
                self._turn_counts["plans_started"] += 1
                self._plan_failed = False
            else:
                self._turn_counts["plans_abstained"] += 1
                self._plan_failed = True
        proposal = self.macro.tick(view, receipt)
        if proposal is not None:
            self._turn_counts["proposals"] += 1
        if self.macro.last_reason.startswith("invalidated:") and proposal is not None:
            self._plan_failed = True
        return proposal

    def record_action(self, proposal: ActionProposal, action: Any, decision_id: int, *, shadow: bool) -> None:
        exact = (proposal.tool == action.tool and proposal.action_params() == action.params
                 and not action.meta.get("validated_fallback"))
        if shadow:
            self._turn_counts["shadow_only_proposals"] += 1
            self._turn_counts["shadow_agreements"] += int(exact)
        elif exact and self.macro.mark_dispatched(proposal, decision_id):
            self._turn_counts["proposals_dispatched"] += 1

    def stats(self) -> dict[str, Any]:
        return {**self.worker.stats(), **self._turn_counts,
                "consults": self.router.consult_count, "macro_aborts": self.macro.abort_count,
                "macro_completions": self.macro.complete_count, "recent_completions": list(self._completions)}
