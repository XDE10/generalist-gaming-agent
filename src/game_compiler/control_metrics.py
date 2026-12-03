"""Episode counters for receipt-confirmed model input exposure.

This is deliberately separate from policy availability and task success. A
mounted policy, a valid JSON response and a proposed action are not exposure.
Only an exact matched receipt and known ActionLedger pre-input states count.
Late receipts which ActionLedger cannot match remain unconfirmed; this module
does not reconstruct acceptance from raw protocol fields.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping

from .contracts import _to_wire


@dataclass
class _Dispatch:
    decision_id: int
    source_frame: int
    tool: str
    params: dict
    model_owned: bool
    lease_frames: int
    earliest_frame: int
    target_frame: int | None = None


class ControlMetrics:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.episode = None
        self.document = None
        self.last_frame = None
        self.pending: _Dispatch | None = None
        self.active: _Dispatch | None = None
        self.counts: Counter = Counter()
        self.completion_status: Counter = Counter()
        self.reply_age_frames: Counter = Counter()

    def completion(self, result: Any, observed_frame: int) -> None:
        self.completion_status[result.status] += 1
        age = max(0, observed_frame - result.stamp.frame)
        bucket = next((str(n) for n in (4, 12, 40, 120, 600) if age <= n), "over_600")
        self.reply_age_frames[bucket] += 1
        self.counts["reply_age_frames_total"] += age

    def dispatched(self, action: Any, decision_id: int, source_frame: int,
                   cadence: int, *, model_owned: bool, lease_frames: int = 0) -> None:
        # skip preserves an existing input program; it never opens a new lease.
        if action.tool == "skip":
            return
        if self.pending is not None:
            self.counts["model_receipts_unconfirmed"] += int(self.pending.model_owned)
        self.pending = _Dispatch(decision_id, source_frame, action.tool, deepcopy(_to_wire(action.params)),
                                 model_owned, max(0, min(600, lease_frames)),
                                 (source_frame // max(1, cadence) + 1) * max(1, cadence))
        self.counts["model_dispatched"] += int(model_owned)

    @staticmethod
    def _matches_input(dispatch: _Dispatch, actual: Any) -> bool:
        if not actual.keys_known or not actual.buttons_known:
            return False
        params = dispatch.params
        if dispatch.tool == "sequence":
            for step in params.get("steps", ()):
                keys, buttons = tuple(sorted(step.get("keys", ()))), tuple(sorted(step.get("buttons", ())))
                pointer = (step["x"], step["y"]) if "x" in step and "y" in step else None
                active = keys or buttons or pointer is not None
                if (active and tuple(actual.keys) == keys and tuple(actual.buttons) == buttons
                        and (pointer is None or actual.pointer_known and actual.pointer == pointer)):
                    return True
            return False
        if dispatch.tool in {"click", "drag", "move"}:
            return (actual.pointer_known and actual.pointer == (params.get("x"), params.get("y"))
                    and (dispatch.tool == "move" or params.get("button", "left") in actual.buttons))
        return False

    @staticmethod
    def _owned_span(owner: _Dispatch | None, first: int, last: int) -> int:
        """Count a model lease interval arithmetically, including evicted frames."""
        if owner is None or owner.target_frame is None:
            return 0
        start = max(first, owner.target_frame + 1)
        end = min(last, owner.target_frame + owner.lease_frames)
        return max(0, end - start + 1)

    def observe(self, ledger: Any, frame: int) -> None:
        if self.episode != ledger.episode_epoch:
            self.reset()
            self.episode = ledger.episode_epoch
        if self.document != ledger.epoch:
            # A reload invalidates ownership, but the unobserved interval remains
            # in the episode denominator. Do not improve coverage by deleting it.
            if self.last_frame is not None and frame > self.last_frame:
                self.counts["observed_episode_frames"] += frame - self.last_frame
                self.counts["model_exposure_unknown_frames"] += self._owned_span(
                    self.active, self.last_frame + 1, frame,
                )
            self.document = ledger.epoch
            self.active = self.pending = None
            self.last_frame = frame
            return
        if self.last_frame is None or frame < self.last_frame:
            return
        # Packet receipts and input-loss events can change authority even when
        # the picture/frame did not advance. Only the interval loop below adds
        # exposure or denominator frames, so repeated packets cannot double count.
        receipt: Mapping = ledger.last_receipt
        old, replacement = self.active, None
        pending = self.pending
        boundary = None
        if pending is not None:
            matched = (receipt.get("matched") is True and receipt.get("ok") is True
                       and receipt.get("matched_decision_id") == pending.decision_id
                       and receipt.get("matched_tool") == pending.tool
                       and receipt.get("source_frame") == pending.source_frame
                       and _to_wire(receipt.get("matched_params")) == pending.params
                       and not receipt.get("dropped") and not receipt.get("notice")
                       and not receipt.get("invalid_reason"))
            target = receipt.get("target_frame")
            if matched and type(target) is int and pending.source_frame < target <= frame:
                boundary = target
                pending.target_frame = target
                replacement = pending if pending.model_owned else None
                self.counts["model_receipts_accepted"] += int(pending.model_owned)
                self.pending = None
            else:
                same_dispatch = (type(receipt.get("matched_decision_id")) is int
                                 and receipt.get("matched_decision_id") == pending.decision_id)
                current_target = type(target) is int and pending.source_frame < target <= frame
                failed = (receipt.get("dropped") or receipt.get("notice") or same_dispatch
                          or current_target and (receipt.get("ok") is False
                              or receipt.get("matched") is True
                              or receipt.get("tool") not in (None, pending.tool)))
                # Do not assign an old repeated verdict to the next dispatch or
                # discard it on the first target packet merely for no receipt.
                # A possible replacement still ends the old owner's authority
                # at its first execution boundary. It never grants new ownership.
                if frame >= pending.earliest_frame:
                    boundary = pending.earliest_frame
                if failed or frame > pending.earliest_frame:
                    boundary = pending.earliest_frame
                    self.counts["model_receipts_unconfirmed"] += int(pending.model_owned)
                    self.pending = None
        elif receipt.get("has_receipt") and receipt.get("tool") != "skip":
            # An action from an untracked owner can use identical inputs. Pixels
            # and key equality alone cannot extend the old model's ownership.
            target = receipt.get("target_frame")
            if type(target) is int and self.last_frame < target <= frame:
                boundary = target
                self.counts["untracked_owner_changes"] += 1
            elif type(target) is not int or target > frame:
                boundary = self.last_frame
                self.counts["untracked_owner_changes"] += 1
            # A receipt repeated after its already observed target is a duplicate,
            # not another owner change and not another accepted model action.
        invalidated = bool(receipt.get("dropped") or receipt.get("notice"))
        if invalidated:
            boundary, replacement = None, None
        self.counts["observed_episode_frames"] += frame - self.last_frame
        retained_start = max(self.last_frame + 1, frame - min(600, ledger.max_frames) + 1)
        missed_end = retained_start - 1
        split = missed_end if boundary is None else boundary
        self.counts["model_exposure_unknown_frames"] += self._owned_span(
            old, self.last_frame + 1, min(missed_end, split),
        ) + (self._owned_span(replacement, max(self.last_frame + 1, split + 1), missed_end)
             if boundary is not None else 0)
        for source in range(retained_start, frame + 1):
            owner = old if boundary is None or source <= boundary else replacement
            if (owner is None or owner.target_frame is None
                    or not owner.target_frame < source <= owner.target_frame + owner.lease_frames):
                continue
            actual = ledger.pre_input(source, epoch=ledger.epoch)
            if not invalidated and self._matches_input(owner, actual):
                self.counts["receipt_confirmed_model_frames"] += 1
            else:
                self.counts["model_exposure_unknown_frames"] += 1
        self.active = None if invalidated else old if boundary is None else replacement
        if (self.active is not None and self.active.target_frame is not None
                and frame >= self.active.target_frame + self.active.lease_frames):
            self.active = None
        self.last_frame = frame

    def stats(self) -> dict[str, Any]:
        denominator = self.counts["observed_episode_frames"]
        counters = {name: self.counts[name] for name in (
            "observed_episode_frames", "receipt_confirmed_model_frames",
            "model_exposure_unknown_frames", "model_dispatched",
            "model_receipts_accepted", "model_receipts_unconfirmed",
            "untracked_owner_changes", "reply_age_frames_total",
        )}
        return {**counters, **self.counts,
                "receipt_confirmed_input_coverage": (
                    self.counts["receipt_confirmed_model_frames"] / denominator if denominator else 0.0),
                "coverage_definition": "known_model_input_frames/observed_episode_frames",
                "completion_status_counts": dict(self.completion_status),
                "reply_age_frame_bins": dict(self.reply_age_frames)}
