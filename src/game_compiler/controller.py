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
from .skill_cards import MechanismSignature, SkillCardStore, SkillOutcome, mechanism_signature
from .skills import SKILL_CATALOG, SkillExecutor, can_preserve_inputs, program_lease, release_inputs


class CompilerController:
    """Use the same verification and guarded executor for live and shadow modes."""

    def __init__(self, backend: CompilerBackend | None, route_policy: str = "uubr",
                 skill_cards: SkillCardStore | None = None) -> None:
        self.builder = FrameViewBuilder()
        self.progress = ProgressLedger()
        self.router = UUBRRouter(policy=route_policy, max_gpu_seconds_per_episode=8.0)
        self.skills = SkillExecutor()
        self.macro = MacroRuntime(self.skills)
        self.skill_cards = skill_cards
        self._offered_card_signature: MechanismSignature | None = None
        self._pending_card: tuple[int, str, MechanismSignature] | None = None
        self._card_backoff_until = 0
        self.worker = AsyncCompilerWorker(backend if backend is not None else HeuristicCompilerBackend())
        self._turn_counts: Counter[str] = Counter()
        self._completions: deque[dict[str, Any]] = deque(maxlen=64)
        self._last_stamp: FrameStamp | None = None
        self._high_urgency = False
        self._plan_failed = False

    def reset_episode(self) -> None:
        self._finish_pending_card(failure_mode="interrupted")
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
        self._offered_card_signature = None
        self._card_backoff_until = 0

    def finish_episode(self) -> None:
        """Cancel action authority and pending inference at a terminal observation."""
        self.worker.invalidate_epoch()
        self.router.discard_pending()
        self.macro.invalidate("episode_terminal")
        self._finish_pending_card(failure_mode="interrupted")

    def close(self) -> None:
        self.worker.close(timeout=5.0)

    def _signature(self, view: FrameView, obs: Any, bootstrap: Any) -> MechanismSignature:
        return mechanism_signature(view.capabilities, str((obs.info or {}).get("controls", "")), view.facts,
                                   multi_step_menu=bool(bootstrap._dialogue_steps),
                                   preconditions=self.macro.precondition_names)

    def _finish_pending_card(self, *, effect: bool | None = None, failure_mode: str | None = None) -> None:
        if self._pending_card is not None:
            _, skill_id, signature = self._pending_card
            self.skill_cards.record(SkillOutcome(signature, skill_id, effect_observed=effect,
                                                 failure_mode=failure_mode))
            self._pending_card = None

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
        self._offered_card_signature = None
        cancelled = None
        if self._last_stamp is not None and not self._last_stamp.same_generation(stamp):
            self.worker.invalidate_epoch()
            self.router.discard_pending(new_scene=True)
            cancelled = self.macro.invalidate("scene_changed")
            self._finish_pending_card(failure_mode="interrupted")
            self._card_backoff_until = 0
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
                                  measured_gpu_seconds=self.worker.gpu_seconds_for(stamp.episode_epoch),
                                  hold_consult=stamp.frame < self._card_backoff_until)
        self._turn_counts[route.mode.lower()] += 1
        if route.urgency == "HIGH":
            if not self._high_urgency:
                self.worker.invalidate_epoch()
                self.router.discard_pending()
            self._high_urgency = True
            high_cancel = self.macro.invalidate("high_urgency")
            self._finish_pending_card(failure_mode="interrupted")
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
            progress_context = self.progress.recent()
            if self.skill_cards is None:
                request = self.builder.request(obs, view, small_bgr, progress_context)
            else:
                signature = self._signature(view, obs, bootstrap)
                priors = self.skill_cards.ranking_prior(signature)
                ordered = tuple(sorted(SKILL_CATALOG, key=lambda skill: -priors.get(skill, 0.0)))
                if ordered != SKILL_CATALOG:
                    self._turn_counts["skill_card_reranks"] += 1
                request = self.builder.request(obs, view, small_bgr, progress_context, allowed_skills=ordered)
            if request is not None and self.worker.offer(request):
                self.router.mark_dispatched(stamp.frame)
        if not may_act:
            cancelled = self.macro.invalidate("control_unavailable") if self.macro.active else None
            self._finish_pending_card(failure_mode="interrupted")
            return cancelled if not can_preserve_inputs(view) else None

        if plan is not None and not self.macro.active:
            if self.macro.start(plan, view, expires_at_frame=completed.expires_at_frame):
                self._turn_counts["plans_started"] += 1
                self._plan_failed = False
            else:
                self._turn_counts["plans_abstained"] += 1
                self._plan_failed = True
        proposal = self.macro.tick(view, receipt)
        if self.skill_cards is not None:
            outcome = self.macro.effect_outcome
            if outcome is not None and self._pending_card is not None and outcome[0] == self._pending_card[0]:
                self._finish_pending_card(effect=outcome[1])
            elif self._pending_card is not None and not self.macro.active:
                self._finish_pending_card(failure_mode="interrupted")
            if self.macro.abstained_skill is not None:
                signature = self._signature(view, obs, bootstrap)
                self.skill_cards.record(SkillOutcome(signature, self.macro.abstained_skill, abstained=True))
                frames = self.skill_cards.failure_backoff(signature, self.macro.abstained_skill)
                if frames:
                    self._card_backoff_until = max(self._card_backoff_until, stamp.frame + frames + self.router.cooldown_frames)
                    self._turn_counts["skill_card_backoffs"] += 1
            if proposal is not None and proposal.skill_id and proposal.tool in {"click", "sequence", "scroll"}:
                self._offered_card_signature = self._signature(view, obs, bootstrap)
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
            if self._offered_card_signature is not None:
                self._finish_pending_card(failure_mode="interrupted")
                self._pending_card = decision_id, proposal.skill_id, self._offered_card_signature

    def stats(self) -> dict[str, Any]:
        return {**self.worker.stats(), **self._turn_counts,
                "consults": self.router.consult_count, "macro_aborts": self.macro.abort_count,
                "macro_completions": self.macro.complete_count, "recent_completions": list(self._completions)}
