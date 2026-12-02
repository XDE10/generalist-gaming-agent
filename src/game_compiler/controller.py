"""Coordinate live compiler proposals without moving inference onto Agent.step()."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import replace
from typing import Any

from .compiler import AsyncCompilerWorker, CompilerBackend, HeuristicCompilerBackend
from .contracts import ActionProposal, FrameStamp, FrameView, TriState
from .frame_view import FrameViewBuilder
from .macro import MacroRuntime
from .progress import ProgressLedger, SkillPortfolioBandit
from .router import UUBRRouter
from .skill_cards import MechanismSignature, SkillCardStore, SkillOutcome, mechanism_signature
from .skills import SKILL_CATALOG, SkillExecutor, can_preserve_inputs, program_lease, release_inputs


class CompilerController:
    """Use the same verification and guarded executor for live and shadow modes."""

    def __init__(self, backend: CompilerBackend | None, route_policy: str = "uubr",
                 skill_cards: SkillCardStore | None = None, *, shadow: bool = False) -> None:
        backend = backend if backend is not None else HeuristicCompilerBackend()
        self._heuristic = isinstance(backend, HeuristicCompilerBackend)
        self._online_heuristic = self._heuristic and not backend.fixed_grid_direction
        self._shadow = shadow
        self.builder = FrameViewBuilder()
        self.progress = ProgressLedger()
        self.bandit = SkillPortfolioBandit()
        self.router = UUBRRouter(
            policy=route_policy, max_gpu_seconds_per_episode=8.0,
            cooldown_frames=8 if self._online_heuristic else 24,
            max_consults_per_episode=1500 if self._online_heuristic else 24,
        )
        self.skills = SkillExecutor(require_online_evidence=self._online_heuristic)
        self.macro = MacroRuntime(self.skills)
        self.skill_cards = skill_cards
        self._offered_card_signature: MechanismSignature | None = None
        self._pending_card: tuple[int, str, MechanismSignature] | None = None
        self._card_backoff_until = 0
        self.worker = AsyncCompilerWorker(backend)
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
        self.bandit.reset()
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
        self.bandit.discard_pending()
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
        small_bgr: Any, *, can_control: bool, track_frames: tuple = (),
    ) -> ActionProposal | None:
        view = self.builder.build(obs, ledger, state, ocr_result, bootstrap, small_bgr,
                                  plan_failed=self._plan_failed, track_frames=track_frames)
        stamp = view.stamp
        self._offered_card_signature = None
        cancelled = None
        if self._last_stamp is not None and not self._last_stamp.same_generation(stamp):
            self.worker.invalidate_epoch()
            self.router.discard_pending(new_scene=True)
            cancelled = self.macro.invalidate("scene_changed")
            self._finish_pending_card(failure_mode="interrupted")
            self.bandit.discard_pending()
            self._card_backoff_until = 0
            self._plan_failed = False
            self._high_urgency = False
        self._last_stamp = stamp
        receipt = ledger.last_receipt
        progress = self.progress.observe(view, receipt, effect=self.builder.observed_effect, ocr_result=ocr_result)
        self.bandit.observe(progress, stamp.frame)
        effects = frozenset(event.decision_id for event in progress if event.decision_id is not None and (
            event.channel == "effect_observed" or event.channel == "score_delta" and event.after > event.before
        ))
        if effects:
            view = replace(view, facts={**view.facts, "input_effect_seen": TriState.TRUE})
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
                                  hold_consult=stamp.frame < self._card_backoff_until, stalled=self.bandit.stalled)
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
            preferences = self.bandit.preferences(stamp.frame)
            priors = {}
            if self.skill_cards is not None:
                signature = self._signature(view, obs, bootstrap)
                priors = self.skill_cards.ranking_prior(signature)
            if priors:
                self._turn_counts["skill_card_reranks"] += 1
            ordered = tuple(sorted(SKILL_CATALOG, key=lambda skill: -(
                priors.get(skill, 0.) + preferences.get(skill, 0.)
            )))
            request = self.builder.request(obs, view, small_bgr, progress_context, allowed_skills=ordered,
                                           option_preferences=preferences, include_crops=not self._heuristic)
            if request is not None and self.worker.offer(request):
                self.router.mark_dispatched(stamp.frame)
                if route.reason == "skill_stall":
                    self.bandit.clear_stall()
                    self._turn_counts["stall_recompiles"] += 1
                    cancelled = self.macro.invalidate("skill_stall")
                    if cancelled is not None and not can_preserve_inputs(view):
                        return cancelled
        if not may_act:
            cancelled = self.macro.invalidate("control_unavailable") if self.macro.active else None
            self._finish_pending_card(failure_mode="interrupted")
            return cancelled if not can_preserve_inputs(view) else None

        if (plan is not None and self._online_heuristic and not self._shadow
                and plan.primary.option_id == "observe_scene"):
            plan = None
        if plan is not None and not self.macro.active:
            if self.macro.start(plan, view, expires_at_frame=completed.expires_at_frame):
                self._turn_counts["plans_started"] += 1
                self._plan_failed = False
            else:
                self._turn_counts["plans_abstained"] += 1
                self._plan_failed = True
        proposal = self.macro.tick(view, receipt, effect_decisions=effects)
        if (proposal is None and not self.macro.active and self._online_heuristic
                and view.facts.get("hazard_imminent") == TriState.FALSE):
            key = view.input_state.get("probe_key")
            if key:
                steps = [{"keys": [key], "duration_frames": 1}, {"keys": [], "duration_frames": 0}]
                cadence = view.input_state["grid_frames"]
                upcoming = (stamp.frame // cadence + 1) * cadence
                if program_lease(view, "sequence", {"steps": steps}, upcoming) == 1:
                    proposal = ActionProposal("sequence", {"steps": steps}, 1, f"evidence_probe:{key}")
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
        elif exact and proposal.evidence.startswith("evidence_probe:") and self._last_stamp is not None:
            key = proposal.evidence.removeprefix("evidence_probe:")
            self.builder.evidence.note_probe(key, self._last_stamp.frame)
            self._turn_counts["evidence_probes"] += 1
        elif exact and self.macro.mark_dispatched(proposal, decision_id):
            self._turn_counts["proposals_dispatched"] += 1
            if proposal.tool in {"click", "sequence", "scroll"} and self._last_stamp is not None:
                self.bandit.record_action(decision_id, proposal.skill_id, self._last_stamp.frame,
                                          option_id=self.macro.option_id)
            if self._offered_card_signature is not None:
                self._finish_pending_card(failure_mode="interrupted")
                self._pending_card = decision_id, proposal.skill_id, self._offered_card_signature

    def stats(self) -> dict[str, Any]:
        return {**self.worker.stats(), **self._turn_counts,
                "consults": self.router.consult_count, "macro_aborts": self.macro.abort_count,
                "macro_completions": self.macro.complete_count, "recent_completions": list(self._completions)}
