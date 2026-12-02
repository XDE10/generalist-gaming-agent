"""Run verified short macros with bounded input leases and receipt-based advancement."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

from .contracts import ActionProposal, FrameStamp, FrameView, OptionSpec, PredicateSpec, PrimitiveSpec, TriState, VerifiedPlan
from .dsl import SCHEMA_VERSION
from .skills import SkillExecutor, can_preserve_inputs, next_grid_frame, program_lease, release_inputs


@dataclass(frozen=True)
class MacroSpec:
    plan_stamp: FrameStamp
    option: OptionSpec
    started_frame: int
    expires_at_frame: int
    verify_until_frame: int


@dataclass(frozen=True)
class _Dispatch:
    proposal: ActionProposal
    frame: int
    effect_frame: int
    post_before: TriState
    replacing_tool: str | None


class MacroRuntime:
    """Guarded runtime monitor executing one verified `VerifiedPlan.primary` at a time."""

    def __init__(self, skills: SkillExecutor | None = None) -> None:
        self._skills = skills or SkillExecutor()
        self._active: MacroSpec | None = None
        self._last_reason: str = "idle"
        self.abort_count: int = 0
        self.complete_count: int = 0
        self.effect_outcome: tuple[int, bool] | None = None
        self.abstained_skill: str | None = None
        self._reset_steps()

    def _reset_steps(self) -> None:
        self._step_idx = 0
        self._calls_made = 0
        self._observe_started_frame: int | None = None
        self._offer: _Dispatch | None = None
        self._pending: tuple[_Dispatch, int] | None = None
        self._effect_frame: int | None = None
        self._effect_decision_id: int | None = None

    @property
    def active(self) -> bool:
        return self._active is not None

    @property
    def last_reason(self) -> str:
        return self._last_reason

    @property
    def option_id(self) -> str | None:
        return self._active.option.option_id if self._active else None

    @property
    def precondition_names(self) -> tuple[str, ...]:
        return tuple(pred.fact for pred in self._active.option.preconditions) if self._active else ()

    def invalidate(self, reason: str) -> ActionProposal | None:
        was_active = self._active is not None
        if was_active:
            self.abort_count += 1
        self._active = None
        self._reset_steps()
        self._last_reason = f"invalidated:{reason}"
        if was_active:
            return release_inputs(f"macro_abort_release:{reason}")
        return None

    @staticmethod
    def _eval_all(preds: tuple[PredicateSpec, ...], facts: Mapping[str, TriState]) -> TriState:
        if not preds:
            return TriState.TRUE
        has_unknown = False
        for p in preds:
            actual = facts.get(p.fact, TriState.UNKNOWN)
            if actual == TriState.UNKNOWN:
                has_unknown = True
            elif actual != p.expected:
                return TriState.FALSE
        return TriState.UNKNOWN if has_unknown else TriState.TRUE

    @staticmethod
    def _eval_any_true(preds: tuple[PredicateSpec, ...], facts: Mapping[str, TriState]) -> bool:
        return any(facts.get(p.fact, TriState.UNKNOWN) == p.expected for p in preds)

    def start(self, plan: VerifiedPlan, view: FrameView, *, expires_at_frame: int | None = None) -> bool:
        """Start a verified plan only if epoch matches, plan is unexpired, and all preconditions are TRUE."""
        if self._active is not None:
            return False
        if not isinstance(plan, VerifiedPlan) or not plan._validated or plan.schema_version != SCHEMA_VERSION:
            self._last_reason = "unverified_plan"
            return False
        if not plan.issued_stamp.same_generation(view.stamp):
            self._last_reason = "plan_epoch_mismatch"
            return False
        if view.stamp.frame < plan.issued_stamp.frame:
            self._last_reason = "plan_from_future"
            return False
        deadline = plan.expires_at_frame if expires_at_frame is None else min(plan.expires_at_frame, expires_at_frame)
        if view.stamp.frame >= deadline:
            self._last_reason = "plan_expired_before_start"
            return False
        for opt in (plan.primary, *plan.fallbacks):
            if self._eval_all(opt.preconditions, view.facts) != TriState.TRUE:
                self._last_reason = "precondition_not_true"
            elif self._eval_any_true(opt.abort_conditions, view.facts):
                self._last_reason = "abort_active_on_start"
            elif self._eval_all(opt.invariants, view.facts) != TriState.TRUE:
                self._last_reason = "invariant_not_true_on_start"
            else:
                break
        else:
            return False

        self._active = MacroSpec(
            plan_stamp=plan.issued_stamp,
            option=opt,
            started_frame=view.stamp.frame,
            expires_at_frame=min(deadline, view.stamp.frame + opt.ttl_frames),
            verify_until_frame=min(plan.expires_at_frame, view.stamp.frame + opt.ttl_frames),
        )
        self._reset_steps()
        self._last_reason = f"started:{opt.option_id}"
        return True

    def mark_dispatched(self, proposal: ActionProposal, decision_id: int) -> bool:
        """Commit a proposal only after its exact action is returned at the Agent boundary."""
        if self._offer is None or self._offer.proposal is not proposal or type(decision_id) is not int:
            return False
        self._pending = (self._offer, decision_id)
        self._offer = None
        if proposal.tool in ("click", "sequence", "scroll"):
            self._effect_frame = None
            self._effect_decision_id = None
        self._calls_made += 1
        return True

    @staticmethod
    def _safe_wait(view: FrameView, reason: str) -> ActionProposal:
        if can_preserve_inputs(view):
            return ActionProposal("skip", {}, 1, reason)
        return release_inputs(reason)

    def _complete(self, option: OptionSpec) -> None:
        if self._effect_decision_id is not None:
            self.effect_outcome = self._effect_decision_id, True
        self._active = None
        self._reset_steps()
        self._last_reason = f"completed:{option.option_id}"
        self.complete_count += 1

    def tick(
        self, view: FrameView, receipt: Mapping[str, Any], *, effect_decisions: frozenset[int] = frozenset(),
    ) -> ActionProposal | None:
        self.effect_outcome = None
        self.abstained_skill = None
        if self._active is None:
            return None
        self._offer = None
        opt = self._active.option
        frame = view.stamp.frame

        if not self._active.plan_stamp.same_generation(view.stamp):
            return self.invalidate("epoch_changed")
        if receipt.get("ok") is False or receipt.get("dropped"):
            return self.invalidate("receipt_error_or_dropped")
        action_scoped = len(opt.postconditions) == 1 and (
            opt.postconditions[0].fact == "input_effect_seen" and opt.postconditions[0].expected == TriState.TRUE
        )
        # After target expiry, keep only the observation window for an already
        # sent pulse. No more skill primitives gain authority from that plan.
        verifying = action_scoped and (self._pending is not None or self._effect_decision_id is not None) and all(
            step.op == "observe_until" for step in opt.steps[self._step_idx + int(self._pending is not None):]
        )
        deadline = self._active.verify_until_frame if verifying else self._active.expires_at_frame
        if frame < self._active.started_frame or frame >= deadline:
            return self.invalidate("ttl_expired")

        if self._eval_any_true(opt.abort_conditions, view.facts):
            return self.invalidate("abort_triggered")
        inv_state = self._eval_all(opt.invariants, view.facts)
        if inv_state != TriState.TRUE:
            return self.invalidate(f"invariant_{inv_state.value.lower()}")

        if self._pending is not None:
            dispatch, decision_id = self._pending
            if (
                receipt.get("matched") is True
                and receipt.get("ok") is True
                and receipt.get("matched_decision_id") == decision_id
                and receipt.get("matched_tool") == dispatch.proposal.tool
                and receipt.get("source_frame") == dispatch.frame
            ):
                if receipt.get("target_frame") != dispatch.effect_frame or frame < dispatch.effect_frame:
                    return self.invalidate("unexpected_effect_frame")
                replacement = receipt.get("replaced")
                if replacement and (
                    dispatch.replacing_tool is None
                    or dispatch.proposal.tool == "skip"
                    or (isinstance(replacement, Mapping) and replacement.get("tool") != dispatch.replacing_tool)
                ):
                    return self.invalidate("unexpected_replacement")
                self._pending = None
                self._step_idx += 1
                if dispatch.proposal.tool in ("click", "sequence", "scroll") and (
                    dispatch.post_before == TriState.FALSE or action_scoped
                ):
                    self._effect_frame = dispatch.effect_frame
                    self._effect_decision_id = decision_id
            elif frame >= dispatch.effect_frame * 2 - dispatch.frame:
                return self.invalidate("receipt_timeout")
            else:
                return self._safe_wait(view, f"macro:await_receipt:{opt.option_id}")

        if self._effect_frame is not None and frame <= self._effect_frame:
            return self._safe_wait(view, f"macro:await_effect:{opt.option_id}")
        effect_required = any(pred.fact == "input_effect_seen" and pred.expected == TriState.TRUE
                              for pred in opt.postconditions)
        own_effect = self._effect_decision_id in effect_decisions
        if (
            self._effect_frame is not None and opt.postconditions
            and self._eval_all(opt.postconditions, view.facts) == TriState.TRUE
            and (not effect_required or own_effect)
        ):
            self._complete(opt)
            return None

        while self._step_idx < len(opt.steps):
            prim = opt.steps[self._step_idx]
            if prim.op != "observe_until":
                if self._calls_made >= opt.max_calls:
                    return self.invalidate("max_calls_reached")
                return self._offer_skill(view, opt, prim)
            if self._observe_started_frame is None:
                self._observe_started_frame = frame
            elapsed = frame - self._observe_started_frame
            wait_fact = prim.args["wait_fact"]
            if (elapsed <= prim.max_frames and view.facts.get(wait_fact) == TriState.TRUE
                    and (wait_fact != "input_effect_seen" or self._effect_frame is None or own_effect)):
                self._step_idx += 1
                self._observe_started_frame = None
                continue
            if elapsed >= prim.max_frames:
                return self.invalidate(f"observe_until_timeout:{wait_fact}")
            return self._safe_wait(view, f"macro:observe_until:{wait_fact}")
        if (opt.postconditions and all(prim.op == "observe_until" or prim.skill_id == "observe" for prim in opt.steps)
                and self._eval_all(opt.postconditions, view.facts) == TriState.TRUE):
            self._complete(opt)
            return None
        if self._effect_decision_id is not None and self._eval_all(opt.postconditions, view.facts) == TriState.FALSE:
            self.effect_outcome = self._effect_decision_id, False
        reason = "max_calls_reached" if self._calls_made >= opt.max_calls else "postcondition_not_met"
        return self.invalidate(reason)

    def _offer_skill(self, view: FrameView, opt: OptionSpec, prim: PrimitiveSpec) -> ActionProposal | None:
        prop = self._skills.propose(
            prim.skill_id or "",
            view,
            prim.args,
            target_handle=prim.target_handle,
            max_frames=prim.max_frames,
        )
        if prop is None or prop.abstained:
            self.abstained_skill = prim.skill_id
            return self.invalidate(f"skill_abstained:{prim.skill_id}")

        effect_frame = next_grid_frame(view)
        if effect_frame is None:
            return self.invalidate("invalid_grid_cadence")
        frame = view.stamp.frame
        assert self._active is not None
        high_risk = view.facts.get("hazard_imminent") != TriState.FALSE
        max_lease = min(prim.max_frames, 4 if high_risk else 8, self._active.expires_at_frame - effect_frame)
        if prim.target_handle and not any(
            t.handle_id == prim.target_handle and t.is_current(replace(view.stamp, frame=effect_frame))
            for t in view.targets
        ):
            return self.invalidate("target_expires_before_dispatch")
        if not 1 <= prop.lease_frames <= max_lease or not self._prefix_fits(view, prop, effect_frame):
            return self.invalidate("irrevocable_prefix_exceeded")

        self._offer = _Dispatch(
            prop, frame, effect_frame, self._eval_all(opt.postconditions, view.facts),
            view.input_state.get("running_tool"),
        )
        return prop

    @staticmethod
    def _prefix_fits(view: FrameView, prop: ActionProposal, effect_frame: int) -> bool:
        if prop.tool == "skip":
            return not prop.params and can_preserve_inputs(view)
        if prop.tool == "wait":
            return prop.params == {"duration_ms": 50, "release_inputs": True}
        lease = program_lease(view, prop.tool, prop.action_params(), effect_frame)
        return lease is not None and 0 <= lease <= prop.lease_frames
