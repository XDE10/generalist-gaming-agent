"""Transactional evaluator for ``ggc_program_v1`` over public FrameView data.

All outputs are proposals. The controller still owns guard, arbitration,
protocol validation and dispatch. Only ``mark_dispatched`` followed by a matching
ledger receipt can commit an action-dependent transition. An accepted receipt
proves acceptance, not a visual effect; effect rules must inspect fresh facts.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping

from .contracts import ActionProposal, FrameStamp, FrameView, TargetHandle, TriState, _to_wire, finite_number
from .evidence import current_record, verified_control
from .program_ir import MAX_OPERATIONS, MAX_TARGETS, Expression, IntentSpec, ProgramSpec, Selector


@dataclass(frozen=True)
class ActionIntent:
    kind: str
    control: str | None = None
    frames: int = 0
    target_handle: str | None = None


@dataclass(frozen=True)
class ProgramTick:
    intent: ActionIntent | None = None
    proposal: ActionProposal | None = None
    release_requested: bool = False
    reason: str = "inactive"
    operations: int = 0
    request_consult: bool = False


@dataclass
class _Pending:
    proposal: ActionProposal
    source: FrameStamp
    press_frame: int
    end_frame: int
    accepted_set: dict[str, float | bool]
    next_state: str | None
    decision_id: int | None = None
    dispatched_params: dict[str, Any] | None = None
    source_pointer: tuple[int, int] | None = None
    source_pointer_known: bool = False


class _EvaluationError(ValueError):
    pass


def release_proposal(reason: str, program_hash: str = "none") -> ActionProposal:
    """Exact neutral input replacement, safe even when control witnesses expired."""
    return ActionProposal("sequence", {"steps": [{"keys": [], "buttons": [], "duration_frames": 0}]},
                          1, f"program:{program_hash}:release:{reason}", "program_release")


def is_release_proposal(proposal: ActionProposal) -> bool:
    return (proposal.skill_id == "program_release" and proposal.evidence.startswith("program:")
            and proposal.tool == "sequence" and proposal.action_params() == {
                "steps": [{"keys": [], "buttons": [], "duration_frames": 0}],
            })


def _fresh(view: FrameView) -> bool:
    freshness = view.input_state.get("observation_freshness")
    return (isinstance(freshness, Mapping) and freshness.get("source_advanced") is True
            and freshness.get("picture_source_frame") == view.stamp.frame
            and freshness.get("observed_frame") == view.stamp.frame)


def _live_targets(view: FrameView) -> tuple[TargetHandle, ...]:
    return tuple(target for target in view.targets[:MAX_TARGETS]
                 if target.is_current(view.stamp) and target.source_frame == view.stamp.frame
                 and finite_number(target.conf) is not None and target.conf >= .60
                 and all(finite_number(value) is not None and 0 <= value <= 1
                         for value in (target.cx, target.cy, target.w, target.h)))


def resolve_target(selector: Selector, view: FrameView) -> TargetHandle | None:
    targets = _live_targets(view)
    candidates = [target for target in targets if target.kind == selector.kind]
    if selector.order == "nearest_hero":
        heroes = [target for target in targets if target.kind == "hero"]
        if len(heroes) != 1:
            return None
        hero = heroes[0]
        key = lambda target: (math.hypot(target.cx - hero.cx, target.cy - hero.cy), target.handle_id)
    elif selector.order == "left":
        key = lambda target: (target.cx, target.handle_id)
    elif selector.order == "right":
        key = lambda target: (-target.cx, target.handle_id)
    else:
        key = lambda target: (-target.conf, target.handle_id)
    candidates.sort(key=key)
    return candidates[selector.rank] if len(candidates) > selector.rank else None


class _Evaluator:
    def __init__(self, view: FrameView, registers: Mapping[str, Any], clock: Callable[[], float],
                 max_operations: int, max_tick_s: float) -> None:
        self.view, self.registers, self.clock = view, registers, clock
        self.remaining, self.operations = max_operations, 0
        self.deadline = clock() + max_tick_s

    def evaluate(self, expression: Expression) -> Any:
        self.operations += 1
        self.remaining -= 1
        if self.remaining < 0 or self.clock() > self.deadline:
            raise _EvaluationError("evaluation_budget")
        kind, value = expression.kind, expression.value
        if kind == "constant":
            return value
        if kind == "register":
            return self.registers[value]
        if kind == "fact":
            fact = self.view.facts.get(value)
            return True if fact is TriState.TRUE else False if fact is TriState.FALSE else None
        if kind == "metric":
            return finite_number(self.view.metrics.get(value))
        if kind == "target":
            target = resolve_target(value[0], self.view)
            return finite_number(getattr(target, value[1], None)) if target is not None else None
        args = tuple(self.evaluate(arg) for arg in expression.args)
        if value == "and":
            return False if False in args else None if None in args else True
        if value == "or":
            return True if True in args else None if None in args else False
        if any(arg is None for arg in args):
            return None
        if value == "not":
            return not args[0]
        operations = {
            "add": lambda a, b: a + b, "sub": lambda a, b: a - b,
            "mul": lambda a, b: a * b, "div": lambda a, b: a / b,
            "min": min, "max": max, "abs": abs,
            "clamp": lambda x, lo, hi: max(lo, min(hi, x)) if lo <= hi else None,
            "distance": lambda x1, y1, x2, y2: math.hypot(x2 - x1, y2 - y1),
            "lt": lambda a, b: a < b, "le": lambda a, b: a <= b,
            "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b,
            "eq": lambda a, b: a == b, "ne": lambda a, b: a != b,
        }
        try:
            result = operations[value](*args)
        except (ArithmeticError, ValueError, KeyError):
            raise _EvaluationError("invalid_arithmetic") from None
        if result is None or type(result) is not bool and finite_number(result) is None:
            raise _EvaluationError("nonfinite_expression")
        return result


class ProgramRuntime:
    def __init__(self, *, clock: Callable[[], float] = time.monotonic,
                 max_operations: int = MAX_OPERATIONS, max_tick_s: float = .005) -> None:
        if type(max_operations) is not int or not 1 <= max_operations <= MAX_OPERATIONS:
            raise ValueError("max_operations must be within the fixed host cap")
        if not .0001 <= max_tick_s <= .01:
            raise ValueError("max_tick_s must be 0.1..10 milliseconds")
        self.clock, self.max_operations, self.max_tick_s = clock, max_operations, max_tick_s
        self.counts: Counter = Counter()
        self.reset()

    def reset(self, *, clear_counts: bool = True) -> None:
        """Called at episode boundaries after the controller releases owned input."""
        if clear_counts:
            self.counts.clear()
        self.spec: ProgramSpec | None = None
        self.source_stamp: FrameStamp | None = None
        self.document_epoch: int | None = None
        self.request_id = ""
        self.state = ""
        self._registers: dict[str, float | bool] = {}
        self._pending: _Pending | None = None
        self._last_frame: int | None = None
        self._last_observed_frame: int | None = None
        self._last_elapsed_s: float | None = None
        self._deadline = 0.0
        self._owns_input = False
        self._owned_keys: tuple[str, ...] = ()
        self._owned_buttons: tuple[str, ...] = ()
        self._owned_pointer: tuple[int, int] | None = None
        self._owned_pointer_known = False
        self._owned_receipt: tuple[int, int, int] | None = None
        self._lease_until = -1
        self._release_pending: str | None = None
        self._release_retains_program = False
        self._accepted_source: tuple[int, int, int, int] | None = None

    @property
    def registers(self) -> Mapping[str, float | bool]:
        return MappingProxyType(dict(self._registers))

    @property
    def active(self) -> bool:
        return self.spec is not None

    def install(self, spec: ProgramSpec, source_stamp: FrameStamp, current_stamp: FrameStamp,
                document_epoch: int, request_id: str, *, source_document_epoch: int | None = None) -> bool:
        """Atomic candidate install. Rejected old replies leave the current program intact."""
        source_doc = document_epoch if source_document_epoch is None else source_document_epoch
        identity = (source_stamp.episode_epoch, source_stamp.scene_epoch, source_doc, source_stamp.frame)
        valid = (isinstance(spec, ProgramSpec) and spec._validated
                 and type(document_epoch) is int and document_epoch >= 0
                 and source_doc == document_epoch and source_stamp.same_generation(current_stamp)
                 and 0 <= source_stamp.frame <= current_stamp.frame < source_stamp.frame + spec.ttl_frames
                 and type(request_id) is str and 1 <= len(request_id) <= 256)
        if valid and self._accepted_source is not None and identity[:3] == self._accepted_source[:3]:
            valid = identity[3] > self._accepted_source[3]
        if not valid:
            self.counts["install_rejected"] += 1
            return False
        replacement = self._owns_input or self._pending is not None
        self.reset(clear_counts=False)
        self.spec, self.source_stamp, self.document_epoch = spec, source_stamp, document_epoch
        self.request_id, self.state = request_id, spec.initial_state
        self._registers = {name: reg.initial for name, reg in spec.registers.items()}
        self._deadline = self.clock() + spec.max_wall_s
        self._accepted_source = identity
        self._release_pending = "replacement" if replacement else None
        self._release_retains_program = replacement
        self.counts["installed"] += 1
        return True

    def require_handoff_release(self, reason: str = "owner_handoff") -> bool:
        """Release the previous owner before evaluating this installed program.

        The single pending release replaces any install-time replacement release.
        It cannot commit a rule transition or revive an inactive program.
        """
        if not self.active:
            return False
        if type(reason) is not str or not reason or len(reason) > 80:
            raise ValueError("handoff reason must be a nonempty string of at most 80 characters")
        self._pending = None
        self._owns_input = False
        self._owned_keys = self._owned_buttons = ()
        self._owned_pointer, self._owned_pointer_known = None, False
        self._owned_receipt = None
        self._lease_until = -1
        self._release_pending = reason
        self._release_retains_program = True
        return True

    def revoke(self, reason: str = "revoked") -> ProgramTick:
        program_hash = self.spec.program_hash if self.spec else "none"
        self.spec = None
        self._pending = None
        self._owns_input = False
        self._owned_keys = self._owned_buttons = ()
        self._owned_pointer, self._owned_pointer_known = None, False
        self._owned_receipt = None
        self._lease_until = -1
        self._release_pending = None
        self._release_retains_program = False
        self.counts[f"stopped:{reason}"] += 1
        return ProgramTick(ActionIntent("release"), release_proposal(reason, program_hash), True, reason)

    def mark_dispatched(self, proposal: ActionProposal, decision_id: int, accepted_exact: bool, *,
                        dispatched_params: Mapping[str, Any] | None = None) -> bool:
        """Bind the actual protocol-normalized parameters after the host checks equivalence.

        ``accepted_exact`` is the controller's authority; supplying a parameter
        snapshot cannot turn a rejected/changed action into an accepted dispatch.
        """
        pending = self._pending
        if pending is None or pending.proposal is not proposal or pending.decision_id is not None:
            return False
        if (accepted_exact is not True or type(decision_id) is not int
                or dispatched_params is not None and not isinstance(dispatched_params, Mapping)):
            self._pending = None
            self._release_pending = "action_rejected"
            self._release_retains_program = False
            self.counts["dispatch_rejected"] += 1
            return False
        pending.decision_id = decision_id
        pending.dispatched_params = deepcopy(
            _to_wire(dispatched_params) if dispatched_params is not None else proposal.action_params(),
        )
        steps = pending.dispatched_params.get("steps", ())
        first = steps[0] if steps else {}
        self._owned_keys = tuple(sorted(first.get("keys", ())))
        self._owned_buttons = tuple(sorted(first.get("buttons", ())))
        if type(first.get("x")) is int and type(first.get("y")) is int:
            self._owned_pointer, self._owned_pointer_known = (first["x"], first["y"]), True
        else:
            self._owned_pointer, self._owned_pointer_known = pending.source_pointer, pending.source_pointer_known
        self._owns_input = bool(self._owned_keys or self._owned_buttons or first.get("x") is not None)
        self._owned_receipt = None
        self._lease_until = pending.end_frame
        self.counts["dispatched"] += 1
        return True

    def _receipt(self, view: FrameView, receipt: Mapping[str, Any] | None) -> str | None:
        pending = self._pending
        if not isinstance(receipt, Mapping):
            return None
        if pending is None:
            if not self._owns_input:
                return None
            if receipt.get("dropped") or receipt.get("notice"):
                return "owned_input_lost"
            # Acceptance does not grant ownership forever. A fresh matched
            # non-skip receipt transfers ownership even if the held keys match.
            # Replayed verdicts for earlier grid boundaries cannot revoke it.
            owner = self._owned_receipt
            if owner is not None and self._foreign_owner(receipt, owner, view.stamp.frame):
                return "ownership_changed_after_dispatch"
            return None
        if pending.decision_id is None:
            return None
        if type(receipt.get("matched_decision_id")) is not int or receipt.get("matched_decision_id") != pending.decision_id:
            if receipt.get("dropped") or receipt.get("notice"):
                return "receipt_failed"
            if self._foreign_owner(receipt, (pending.decision_id, pending.source.frame, pending.press_frame),
                                   view.stamp.frame):
                return "ownership_changed_after_dispatch"
            # A repeated picture/packet can repeat the *previous* action's
            # replaced/refused receipt while this action is still awaiting its
            # first grid. Do not assign that historical verdict to this dispatch.
            target = receipt.get("target_frame")
            newer_target = type(target) is int and target > pending.source.frame
            if ((receipt.get("ok") is False and (newer_target
                    or target is None and view.stamp.frame > pending.source.frame))
                    or newer_target and target <= view.stamp.frame and receipt.get("tool") != "skip"
                    and (receipt.get("replaced") or receipt.get("matched") is True)):
                return "receipt_failed"
            return None
        valid = (receipt.get("matched") is True and receipt.get("ok") is True
                 and receipt.get("matched_tool") == pending.proposal.tool
                 and receipt.get("source_frame") == pending.source.frame
                 and receipt.get("target_frame") == pending.press_frame <= view.stamp.frame
                 and type(receipt.get("received_frame")) is int
                 and pending.source.frame <= receipt["received_frame"] < pending.press_frame
                 and not receipt.get("dropped")
                 and not receipt.get("notice") and not receipt.get("invalid_reason")
                 and _to_wire(receipt.get("matched_params")) == pending.dispatched_params)
        if not valid:
            return "receipt_mismatch"
        self._registers.update(pending.accepted_set)
        if pending.next_state is not None:
            self.state = pending.next_state
        self._pending = None
        if self._owns_input:
            self._owned_receipt = pending.decision_id, pending.source.frame, pending.press_frame
        self.counts["receipts_accepted"] += 1
        return None

    @staticmethod
    def _foreign_owner(receipt: Mapping[str, Any], owner: tuple[int, int, int], frame: int) -> bool:
        decision, source, target, received = (receipt.get(field) for field in (
            "matched_decision_id", "source_frame", "target_frame", "received_frame"))
        return bool(receipt.get("matched") is True and receipt.get("ok") is True
                    and receipt.get("tool") == receipt.get("matched_tool")
                    and receipt.get("tool") not in (None, "skip")
                    and isinstance(receipt.get("matched_params"), Mapping)
                    and not receipt.get("invalid_reason")
                    and all(type(value) is int for value in (decision, source, target, received))
                    and decision != owner[0] and source >= owner[1]
                    and owner[2] <= target <= frame and source <= received < target)

    def _updates(self, expressions: Mapping[str, Expression], evaluator: _Evaluator) -> dict[str, float | bool]:
        updated = {}
        for name, expression in expressions.items():
            value = evaluator.evaluate(expression)
            register = self.spec.registers[name]
            if value is None or register.kind == "bool" and type(value) is not bool:
                raise _EvaluationError("unknown_register_update")
            if register.kind == "number":
                number = finite_number(value)
                if number is None or not register.minimum <= number <= register.maximum:
                    raise _EvaluationError("register_bounds")
                value = number
            updated[name] = value
        return updated

    def _keep_schedule_current(self, view: FrameView) -> bool:
        """A skip preserves every future step, not just the currently held keys.

        Typed programs dispatch one authorized active input followed by neutral
        release. A reported tail may shorten that input, but cannot introduce a
        different key/button/pointer, extend its lease, or restart after release.
        Pointer coordinates that merely retain the same location in a neutral
        watchdog do not extend a button/key hold or add a new pointer movement.
        """
        inputs, frame = view.input_state, view.stamp.frame
        if (inputs.get("program_known") is not True or inputs.get("pointer_known") is not True
                or not self._owned_pointer_known):
            return False
        pointer = inputs.get("pointer")
        if pointer is not None:
            if (not isinstance(pointer, (tuple, list)) or len(pointer) != 2
                    or any(type(value) is not int for value in pointer)):
                return False
            pointer = tuple(pointer)
        if pointer != self._owned_pointer:
            return False
        program = inputs.get("program")
        if not isinstance(program, (tuple, list)) or len(program) > 16:
            return False
        previous_end, cursor, neutral, covers_current = -1, frame, False, False
        for step in program:
            if not isinstance(step, Mapping):
                return False
            start, end = step.get("start_frame"), step.get("end_frame")
            if (type(start) is not int or type(end) is not int
                    or not 0 <= start <= end or start < previous_end):
                return False
            previous_end = end
            keys, buttons = step.get("keys"), step.get("buttons")
            if any(not isinstance(values, (tuple, list)) or len(values) > limit
                   or any(type(value) is not str for value in values)
                   or len(values) != len(set(values))
                   for values, limit in ((keys, 16), (buttons, 8))):
                return False
            keys, buttons = tuple(sorted(keys)), tuple(sorted(buttons))
            if end <= frame:
                # A visible release cannot be followed by another active block,
                # including when the released prefix was consumed since dispatch.
                neutral |= not (keys or buttons)
                continue
            x, y = step.get("x"), step.get("y")
            if ((x is not None or y is not None)
                    and (type(x) is not int or type(y) is not int or (x, y) != self._owned_pointer)):
                return False
            if start > cursor:
                return False
            covers_current |= start <= frame < end
            cursor = end
            if keys or buttons:
                if (neutral or keys != self._owned_keys or buttons != self._owned_buttons
                        or end > self._lease_until
                        or self._owned_receipt is None or start < self._owned_receipt[2]):
                    return False
            else:
                neutral = True
        return covers_current or not (self._owned_keys or self._owned_buttons)

    def _proposal(self, intent: IntentSpec, view: FrameView) -> tuple[ActionIntent, ActionProposal]:
        digest = self.spec.program_hash
        if intent.kind == "release":
            return ActionIntent("release"), release_proposal("requested", digest)
        if intent.kind == "keep":
            known = view.input_state.get("keys_known") is True and view.input_state.get("buttons_known") is True
            exact = (tuple(sorted(view.input_state.get("keys", ()))) == self._owned_keys
                     and tuple(sorted(view.input_state.get("buttons", ()))) == self._owned_buttons)
            if not self._owns_input or not known or not exact or view.stamp.frame >= self._lease_until:
                raise _EvaluationError("keep_without_owned_lease")
            if not self._keep_schedule_current(view):
                raise _EvaluationError("keep_without_owned_schedule")
            return ActionIntent("keep"), ActionProposal("skip", {}, 1, f"program:{digest}:keep", "program")
        cadence = view.input_state.get("grid_frames")
        if type(cadence) is not int or not 1 <= cadence <= 120:
            raise _EvaluationError("unknown_execution_grid")
        press = (view.stamp.frame // cadence + 1) * cadence
        first = {"keys": [], "buttons": [], "duration_frames": intent.frames}
        target_handle = None
        target = None
        if intent.kind == "control":
            key = verified_control(view.input_state, view.stamp, intent.control, through_frame=press)
            if "keyboard" not in view.capabilities or key is None:
                raise _EvaluationError("control_unverified")
            allowed = view.input_state.get("allowed_move_keys")
            if allowed is not None and intent.control.startswith("move_") and key not in allowed:
                raise _EvaluationError("control_disallowed")
            first["keys"] = [key]
        elif intent.kind in {"click", "point"}:
            envelope = current_record(view.input_state.get("verified_controls"), "verified_controls",
                                      view.stamp, through_frame=press)
            controls = envelope.get("controls", {})
            witness = current_record(controls.get(intent.control) if isinstance(controls, Mapping) else None,
                                     "verified_controls", view.stamp, through_frame=press)
            button = witness.get("button")
            allowed = view.input_state.get("allowed_click_buttons", ())
            target = resolve_target(intent.target, view)
            if "mouse" not in view.capabilities or target is None:
                raise _EvaluationError("pointer_unverified")
            # Current producers mainly emit keyboard controls. Reuse their
            # grounded UI/aim/hover authority instead of inventing button proof.
            ui = intent.control == "pointer_select" and target.kind in {"ocr_button", "ui_region"}
            aim = current_record(view.input_state.get("aim_evidence"), "aim_evidence", view.stamp,
                                 through_frame=press)
            hover = current_record(view.input_state.get("hover_evidence"), "hover_evidence", view.stamp,
                                   through_frame=press)
            aim_ok = intent.control in {"fire", "aim"} and target.handle_id in aim.get("handles", ())
            hover_ok = (intent.kind == "point" and intent.control == "hover"
                        and hover.get("target_handle") == target.handle_id and hover.get("hover_safe") is True)
            if button not in {"left", "middle", "right"}:
                if not (ui or aim_ok or hover_ok):
                    raise _EvaluationError("pointer_unverified")
                button = "left"
            if button not in allowed:
                raise _EvaluationError("pointer_disallowed")
            if type(view.viewport[0]) is not int or type(view.viewport[1]) is not int or min(view.viewport) < 1:
                raise _EvaluationError("invalid_viewport")
            first.update(x=min(view.viewport[0] - 1, round(target.cx * view.viewport[0])),
                         y=min(view.viewport[1] - 1, round(target.cy * view.viewport[1])))
            first["buttons"] = [button] if intent.kind == "click" else []
            target_handle = target.handle_id
        tool, params = "sequence", {"steps": [first, {"keys": [], "buttons": [], "duration_frames": 0}]}
        if intent.kind == "click":
            # The click tool preserves the existing target/affordance guard.
            # Button duration is protocol-defined, not a model-controlled hold.
            if intent.frames != 1:
                raise _EvaluationError("click_requires_single_pulse")
            tool, params = "click", {"x": first["x"], "y": first["y"], "button": button}
        from .skills import program_timing

        timing = program_timing(view, tool, params, press)
        if timing is None:
            raise _EvaluationError("unverified_action_schedule")
        lease, target_frame = timing
        end = press + lease
        if not 0 <= lease <= 10 or end >= self.source_stamp.frame + self.spec.ttl_frames:
            raise _EvaluationError("action_outlives_program")
        if intent.kind == "control" and verified_control(
            view.input_state, view.stamp, intent.control, through_frame=end,
        ) is None:
            raise _EvaluationError("control_expires_during_action")
        if target is not None and not target.is_current(FrameStamp(
            view.stamp.episode_epoch, view.stamp.scene_epoch, target_frame,
        )):
            raise _EvaluationError("target_expires_during_action")
        proposal = ActionProposal(tool, params, max(1, lease), f"program:{digest}:{intent.kind}", "program")
        return ActionIntent(intent.kind, intent.control, lease, target_handle), proposal

    def tick(self, view: FrameView, document_epoch: int, receipt: Mapping[str, Any] | None = None,
             elapsed_s: float | None = None) -> ProgramTick:
        """Control/receipt deadlines run even when the image did not advance."""
        if self.spec is None:
            return ProgramTick()
        if not self.source_stamp.same_generation(view.stamp) or document_epoch != self.document_epoch:
            return self.revoke("generation_changed")
        if self._last_frame is not None and view.stamp.frame < self._last_frame:
            return self.revoke("frame_regression")
        self._last_frame = view.stamp.frame
        elapsed = finite_number(view.metrics.get("elapsed_s") if elapsed_s is None else elapsed_s)
        if elapsed is not None:
            if elapsed < 0 or self._last_elapsed_s is not None and elapsed < self._last_elapsed_s:
                return self.revoke("time_regression")
            self._last_elapsed_s = elapsed
        if view.facts.get("scene_changed") is TriState.TRUE:
            return self.revoke("scene_changed")
        if view.stamp.frame >= self.source_stamp.frame + self.spec.ttl_frames or self.clock() >= self._deadline:
            return self.revoke("timeout")
        if self._release_pending is not None:
            reason, self._release_pending = self._release_pending, None
            retains_program, self._release_retains_program = self._release_retains_program, False
            if not retains_program:
                return self.revoke(reason)
            # Even if the caller repeats a fresh=True view, a release and a new
            # rule cannot both take ownership from the same picture.
            self._last_observed_frame = view.stamp.frame
            return ProgramTick(ActionIntent("release"), release_proposal(reason, self.spec.program_hash), True, reason)
        failure = self._receipt(view, receipt)
        if failure is not None:
            stopped = self.revoke(failure)
            if failure == "ownership_changed_after_dispatch":
                # The successor is already applied. A delayed release here
                # would erase that owner's action; controller callback handoffs
                # similarly retire the outgoing program without a new dispatch.
                return ProgramTick(reason=failure)
            return stopped
        pending = self._pending
        if pending is not None:
            if view.stamp.frame > pending.end_frame + max(1, pending.press_frame - pending.source.frame):
                return self.revoke("receipt_timeout")
            self.counts["await_receipt"] += 1
            return ProgramTick(reason="await_receipt")
        if not _fresh(view) or view.stamp.frame == self._last_observed_frame:
            self.counts["duplicate_or_stale_observation"] += 1
            return ProgramTick(reason="no_new_observation")
        evaluator = _Evaluator(view, self._registers, self.clock, self.max_operations, self.max_tick_s)
        try:
            for rule in self.spec.states[self.state]:
                if evaluator.evaluate(rule.when) is not True:
                    continue
                observation = self._updates(rule.observe_set, evaluator)
                evaluator.registers = {**self._registers, **observation}
                accepted = self._updates(rule.accepted_set, evaluator)
                if rule.intent.kind == "consult":
                    output = self.revoke("consult_requested")
                    return ProgramTick(output.intent, output.proposal, True, output.reason,
                                       evaluator.operations, True)
                intent, proposal = self._proposal(rule.intent, view)
                pending = None
                if rule.intent.kind != "keep":
                    cadence = view.input_state.get("grid_frames")
                    if type(cadence) is not int or cadence < 1:
                        raise _EvaluationError("unknown_execution_grid")
                    press = (view.stamp.frame // cadence + 1) * cadence
                    pending = _Pending(proposal, view.stamp, press,
                                       press + intent.frames, accepted, rule.next_state)
                    pointer = view.input_state.get("pointer")
                    if (view.input_state.get("pointer_known") is True
                            and (pointer is None or isinstance(pointer, (tuple, list)) and len(pointer) == 2
                                 and all(type(value) is int for value in pointer))):
                        pending.source_pointer = tuple(pointer) if pointer is not None else None
                        pending.source_pointer_known = True
                self._registers.update(observation)
                self._last_observed_frame = view.stamp.frame
                self._pending = pending
                self.counts["evaluated"] += 1
                return ProgramTick(intent, proposal, intent.kind == "release", "proposed", evaluator.operations)
            self._last_observed_frame = view.stamp.frame
            self.counts["no_matching_rule"] += 1
            return self.revoke("no_matching_rule") if self._owns_input else ProgramTick(reason="no_matching_rule")
        except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
            output = self.revoke(str(exc)[:80])
            return ProgramTick(output.intent, output.proposal, True, output.reason, evaluator.operations)

    def stats(self) -> dict[str, Any]:
        return {"active": self.active, "state": self.state, "register_count": len(self._registers),
                "pending_dispatch": self._pending is not None, "counters": dict(self.counts),
                "program_hash": self.spec.program_hash if self.spec else None}
