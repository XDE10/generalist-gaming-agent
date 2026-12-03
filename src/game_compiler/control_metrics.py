"""Episode counters for receipt-confirmed model input exposure.

This is deliberately separate from policy availability and task success. A
mounted policy, a valid JSON response and a proposed action are not exposure.
Only an exact matched receipt and known ActionLedger pre-input states count.
Late receipts which ActionLedger cannot match remain unconfirmed; this module
does not reconstruct acceptance from raw protocol fields.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from copy import deepcopy
from dataclasses import dataclass
import time
from typing import Any, Mapping

from .contracts import FrameStamp, TriState, _to_wire, finite_number
from .progress import ProgressEvent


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
    def __init__(self, *, audit_enabled: bool = False, clock=time.perf_counter) -> None:
        self.audit_enabled = bool(audit_enabled)
        self._clock = clock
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
        self._requests: OrderedDict[str, dict] = OrderedDict()
        self._decisions: OrderedDict[int, dict] = OrderedDict()
        self._effect_counts: Counter = Counter()
        self._effect_status: Counter = Counter()
        self._audit_stamp: FrameStamp | None = None
        self._audit_elapsed: float | None = None
        self._audit_scene_start: int | None = None
        self._first_non_skip = self._first_control = self._first_effect = None
        self._first_effect_wall = None
        self._last_sample: tuple | None = None
        self._seen_progress: OrderedDict[tuple, None] = OrderedDict()

    def request(self, request: Any, accepted: bool, *, created_at: float | None = None) -> None:
        """Annotate the existing worker offer, without changing admission or cost."""
        if not self.audit_enabled:
            return
        now = self._clock()
        row = {
            "request_id": request.request_id, "episode_epoch": request.stamp.episode_epoch,
            "scene_epoch": request.stamp.scene_epoch, "document_epoch": request.document_epoch,
            "obs_frame_id": request.stamp.frame, "obs_timestamp_s": request.source_timestamp_s,
            "request_created_mono_s": now if created_at is None else created_at,
            "worker_offer_mono_s": now, "server_admit_mono_s": None,
            "backend_start_mono_s": None, "first_token_mono_s": None,
            "reply_complete_mono_s": None, "epoch_check_mono_s": None,
            "policy_accept_mono_s": None, "first_non_skip_mono_s": None,
            "first_effect_mono_s": None, "first_accepted_non_skip_frame": None,
            "first_verified_control_frame": None, "first_effect_receipt_frame": None,
            "control_available_at_first_effect_frame": None,
            "first_verified_effect_frame": None, "effect_confidence": None,
            "queue_len_at_request": len(getattr(request, "queue_context", {}).get("steps", ())),
            "status": "HOST_QUEUED" if accepted else "OFFER_REJECTED",
            "reject_reason": None if accepted else "worker_busy_or_stale",
            "worker_events": [], "model_decision_ids": [],
        }
        self._requests[request.request_id] = row
        while len(self._requests) > 64:
            self._requests.popitem(last=False)
            self._effect_counts["request_trace_evictions"] += 1

    def worker_event(self, event: Mapping[str, Any]) -> None:
        """Receive a copy of the already-drained grant event on the P0 thread."""
        if not self.audit_enabled:
            return
        row = self._requests.get(event.get("request_id"))
        if row is None:
            return  # A prior episode's liability belongs to its original ledger.
        name = event.get("event")
        if name not in row["worker_events"] and len(row["worker_events"]) < 12:
            row["worker_events"].append(name)
        audit = event.get("audit")
        if isinstance(audit, Mapping):
            self._merge_timing(row, audit)
        if name in {"superseded", "expired", "cancelled", "failed", "timed_out"}:
            row["worker_disposition"] = name
            if row["policy_accept_mono_s"] is None:
                row["status"] = "UNCONSUMED_" + str(name).upper()
                row["reject_reason"] = str(event.get("reason") or name)[:120]

    @staticmethod
    def _merge_timing(row: dict, telemetry: Mapping) -> None:
        timing = telemetry.get("lifecycle", telemetry)
        if not isinstance(timing, Mapping):
            return
        for name in ("worker_offer_mono_s", "backend_start_mono_s", "reply_complete_mono_s",
                     "first_token_mono_s", "validation_end_mono_s"):
            value = finite_number(timing.get(name))
            if value is not None and value >= 0:
                row[name] = value
        # Server and client monotonic clocks are not interchangeable. An HTTP
        # start/TTFT/queue duration never fabricates a server-admission timestamp.
        row["server_admit_mono_s"] = None

    def policy(self, request_id: str, status: str, frame: int, *, reason: str | None = None) -> None:
        if not self.audit_enabled:
            return
        row = self._requests.get(request_id)
        if row is None:
            return
        now = self._clock()
        row.update(status=status, reject_reason=reason, policy_checked_frame=frame)
        if status == "POLICY_ACCEPTED":
            row["policy_accept_mono_s"] = now
            row["policy_accept_frame"] = frame

    def _audit_completion(self, result: Any, observed_frame: int) -> None:
        row = self._requests.get(result.request_id)
        if row is None:
            return
        self._merge_timing(row, result.telemetry or {})
        row.update(epoch_check_mono_s=self._clock(), reply_observed_frame=observed_frame,
                   queue_ms=finite_number(result.queue_ms), ttft_ms=finite_number(result.ttft_ms),
                   full_latency_ms=finite_number(result.total_ms), completion_status=result.status,
                   reply_age_frames=max(0, observed_frame - result.stamp.frame))
        elapsed = self._audit_elapsed
        source = finite_number(row["obs_timestamp_s"])
        row["observation_age_game_ms"] = ((elapsed - source) * 1000
            if elapsed is not None and source is not None and elapsed >= source else None)
        row["scene_age_frames"] = (observed_frame - self._audit_scene_start
                                   if self._audit_scene_start is not None else None)
        if result.status != "ready":
            status = {"stale": "STALE_SCENE", "expired": "STALE_OBS"}.get(result.status, "INVALID_POLICY")
            self.policy(result.request_id, status, observed_frame, reason=result.status)

    @staticmethod
    def _effect_eligible(action: Any) -> bool:
        if action.tool in {"skip", "wait", "key_up"}:
            return False
        if action.tool == "sequence":
            return any(step.get("keys") or step.get("buttons") or "x" in step or "y" in step
                       for step in action.params.get("steps", ()))
        return True

    def _audit_dispatch(self, action: Any, decision_id: int, source_frame: int,
                        request_id: str | None) -> None:
        now = self._clock()
        self._decisions[decision_id] = {
            "decision_id": decision_id, "request_id": request_id, "source_frame": source_frame,
            "stamp": self._audit_stamp, "document_epoch": self.document,
            "dispatch_mono_s": now, "eligible": self._effect_eligible(action),
            "accepted": False, "effect": False, "closed": False, "target_frame": None,
        }
        while len(self._decisions) > 128:
            self._decisions.popitem(last=False)
            self._effect_counts["decision_trace_evictions"] += 1
        row = self._requests.get(request_id)
        if row is not None:
            if len(row["model_decision_ids"]) < 8:
                row["model_decision_ids"].append(decision_id)
            if row["first_non_skip_mono_s"] is None:
                row["first_non_skip_mono_s"] = now
                row["first_non_skip_dispatch_frame"] = source_frame
            row["policy_age_frames"] = source_frame - row["obs_frame_id"]

    def _audit_receipt(self, pending: _Dispatch, matched: bool, frame: int) -> None:
        row = self._decisions.get(pending.decision_id)
        if row is None or row["accepted"] or row["closed"]:
            return
        if not matched:
            row["closed"] = True
            self._effect_status["RECEIPT_UNCONFIRMED"] += 1
            return
        row.update(accepted=True, target_frame=pending.target_frame, receipt_mono_s=self._clock())
        self._effect_counts["accepted_non_skip_count"] += 1
        self._effect_counts["effect_eligible_accepted_count"] += int(row["eligible"])
        if self._first_non_skip is None:
            self._first_non_skip = pending.target_frame
        request = self._requests.get(row["request_id"])
        if request is not None and request["first_accepted_non_skip_frame"] is None:
            request["first_accepted_non_skip_frame"] = pending.target_frame
            request["first_accepted_receipt_observed_frame"] = frame
        if not row["eligible"]:
            row["closed"] = True
            self._effect_status["ACCEPTED_NEUTRAL"] += 1

    def _invalidate_effects(self, status: str) -> None:
        for row in self._decisions.values():
            if row["accepted"] and row["eligible"] and not row["closed"]:
                row["closed"] = True
                self._effect_status[status] += 1

    def observe_view(self, view: Any, ledger: Any, progress: tuple = (), *,
                     controls_verified: bool = False) -> None:
        """Consume real ProgressLedger events; proposed/model text is never proof."""
        if not self.audit_enabled:
            return
        previous = self._audit_stamp
        changed = previous is not None and not previous.same_generation(view.stamp)
        if changed:
            self._invalidate_effects("EFFECT_UNOBSERVABLE_SCENE")
            for row in self._requests.values():
                if (row["episode_epoch"], row["scene_epoch"]) != (view.stamp.episode_epoch, view.stamp.scene_epoch):
                    if row["policy_accept_mono_s"] is None:
                        row["status"], row["reject_reason"] = "STALE_SCENE", "scene_changed_before_policy_acceptance"
        if previous is None or changed:
            self._audit_scene_start = view.stamp.frame
        self._audit_stamp = view.stamp
        self._audit_elapsed = finite_number(view.metrics.get("elapsed_s"))
        fresh = view.input_state.get("observation_freshness", {})
        fresh = (fresh.get("source_advanced") is True
                 and fresh.get("picture_source_frame") == view.stamp.frame
                 and fresh.get("observed_frame") == view.stamp.frame)
        if not fresh:
            return
        if controls_verified and self._first_control is None:
            self._first_control = view.stamp.frame
        now = self._clock()
        for event in progress:
            if (not isinstance(event, ProgressEvent) or type(event.channel) is not str
                    or type(event.decision_id) is not int
                    or not isinstance(event.frame_window, tuple) or len(event.frame_window) != 2
                    or any(type(frame) is not int or frame < 0 for frame in event.frame_window)
                    or any(finite_number(value) is None for value in (event.before, event.after, event.confidence))):
                continue
            key = (view.stamp.episode_epoch, view.stamp.scene_epoch, event.channel,
                   event.frame_window, event.decision_id, event.before, event.after)
            if key in self._seen_progress:
                continue
            self._seen_progress[key] = None
            while len(self._seen_progress) > 128:
                self._seen_progress.popitem(last=False)
            row = self._decisions.get(event.decision_id)
            if (event.channel != "effect_observed" or row is None or not row["accepted"]
                    or row["closed"] or not row["eligible"] or row["stamp"] is None
                    or not row["stamp"].same_generation(view.stamp)
                    or row["document_epoch"] != ledger.epoch
                    or len(event.frame_window) != 2
                    or not row["target_frame"] <= event.frame_window[0] < event.frame_window[1] == view.stamp.frame
                    or view.stamp.frame > row["target_frame"] + 8
                    or row.get("effect_owner_end_frame") is not None
                    and view.stamp.frame > row["effect_owner_end_frame"]
                    or event.before == event.after or not .5 <= event.confidence <= 1):
                continue
            row.update(effect=True, closed=True, effect_frame=view.stamp.frame,
                       effect_confidence=event.confidence)
            self._effect_counts["verified_effect_count"] += 1
            self._effect_status["ACCEPTED_EFFECT"] += 1
            if self._first_effect is None:
                self._first_effect, self._first_effect_wall = view.stamp.frame, now
            request = self._requests.get(row["request_id"])
            if request is not None and request["first_verified_effect_frame"] is None:
                request.update(status="ACCEPTED_EFFECT", first_verified_effect_frame=view.stamp.frame,
                               first_effect_receipt_frame=row["target_frame"], first_effect_mono_s=now,
                               effect_confidence=event.confidence)
                # An effect and a current binding can co-occur; this does not
                # assert that the consultation discovered that binding.
                if controls_verified:
                    request["control_available_at_first_effect_frame"] = view.stamp.frame
        for row in self._decisions.values():
            if (row["accepted"] and row["eligible"] and not row["closed"]
                    and row.get("effect_owner_end_frame") is not None
                    and view.stamp.frame >= row["effect_owner_end_frame"]):
                row["closed"] = True
                self._effect_status["EFFECT_UNOBSERVABLE_REPLACED"] += 1
                continue
            if (row["accepted"] and row["eligible"] and not row["closed"]
                    and view.stamp.frame >= row["target_frame"] + 8):
                row["closed"] = True
                self._effect_counts["accepted_no_effect_count"] += 1
                self._effect_status["ACCEPTED_NO_EFFECT"] += 1
                request = self._requests.get(row["request_id"])
                if request is not None and request["first_verified_effect_frame"] is None:
                    request["status"] = "ACCEPTED_NO_EFFECT"
        # Idle is known neutral keyboard/button exposure during two confirmed
        # gameplay observations. Unknown or evicted inputs never become zero.
        last = self._last_sample
        eligible = view.facts.get("gameplay_confirmed") == TriState.TRUE
        if (last is not None and last[0].same_generation(view.stamp) and last[1] == ledger.epoch
                and last[2] and eligible and view.stamp.frame > last[0].frame):
            gap = view.stamp.frame - last[0].frame
            self._effect_counts["eligible_observed_frames"] += gap
            start = max(last[0].frame + 1, view.stamp.frame - min(600, ledger.max_frames) + 1)
            self._effect_counts["idle_unknown_frames"] += start - last[0].frame - 1
            for frame in range(start, view.stamp.frame + 1):
                actual = ledger.pre_input(frame, epoch=ledger.epoch)
                if not actual.keys_known or not actual.buttons_known or not actual.pointer_known:
                    self._effect_counts["idle_unknown_frames"] += 1
                else:
                    self._effect_counts["idle_known_frames"] += 1
                    self._effect_counts["idle_observed_frames"] += int(not actual.keys and not actual.buttons)
        self._last_sample = (view.stamp, ledger.epoch, eligible)

    def _audit_stats(self) -> dict:
        traces = deepcopy(list(self._requests.values()))
        chains = []
        for row in traces:
            chain = {"request_id": row["request_id"]}
            for name, start, end in (
                ("request_to_backend", "request_created_mono_s", "backend_start_mono_s"),
                ("backend_to_first_token", "backend_start_mono_s", "first_token_mono_s"),
                ("reply_to_policy", "reply_complete_mono_s", "policy_accept_mono_s"),
                ("policy_to_first_non_skip", "policy_accept_mono_s", "first_non_skip_mono_s"),
                ("first_non_skip_to_effect", "first_non_skip_mono_s", "first_effect_mono_s"),
                ("request_to_effect", "request_created_mono_s", "first_effect_mono_s"),
            ):
                a, b = finite_number(row.get(start)), finite_number(row.get(end))
                chain[name] = (b - a) * 1000 if a is not None and b is not None and b >= a else None
            chains.append(chain)
        counts = {name: self._effect_counts[name] for name in (
            "accepted_non_skip_count", "effect_eligible_accepted_count", "verified_effect_count",
            "accepted_no_effect_count", "eligible_observed_frames", "idle_observed_frames",
            "idle_known_frames", "idle_unknown_frames", "request_trace_evictions", "decision_trace_evictions",
        )}
        denominator = counts["effect_eligible_accepted_count"]
        idle_total = counts["eligible_observed_frames"]
        return {**counts, "audit_enabled": True, "effect_unit": "decision_id",
                "idle_eligible_frames": counts["eligible_observed_frames"],
                "effective_action_rate": counts["verified_effect_count"] / denominator if denominator else None,
                "effect_definition": "receipt_matched_and_ProgressLedger_effect_observed_within_8_frames_confidence_ge_0.5",
                "no_effect_definition": "no_verified_effect_observed_in_deadline_not_proof_of_zero_effect",
                "first_accepted_non_skip_frame": self._first_non_skip,
                "first_verified_control_frame": self._first_control,
                "first_verified_effect_frame": self._first_effect,
                "idle_fraction": (counts["idle_observed_frames"] / idle_total
                                  if idle_total and not counts["idle_unknown_frames"] else None),
                "idle_definition": "known_neutral_keys_and_buttons_during_confirmed_gameplay",
                "observed_death_count": None, "death_observed_frames": None,
                "stuck_observed_frames": None, "stuck_eligible_frames": None,
                "tail_measurement_status": "unavailable_no_verified_death_or_stuck_denominator",
                "consultation_effect_trace": traces, "effect_status_counts": dict(self._effect_status),
                "latency_chain_ms": chains}

    def completion(self, result: Any, observed_frame: int) -> None:
        self.completion_status[result.status] += 1
        age = max(0, observed_frame - result.stamp.frame)
        bucket = next((str(n) for n in (4, 12, 40, 120, 600) if age <= n), "over_600")
        self.reply_age_frames[bucket] += 1
        self.counts["reply_age_frames_total"] += age
        if self.audit_enabled:
            self._audit_completion(result, observed_frame)

    def dispatched(self, action: Any, decision_id: int, source_frame: int,
                   cadence: int, *, model_owned: bool, lease_frames: int = 0,
                   request_id: str | None = None) -> None:
        # skip preserves an existing input program; it never opens a new lease.
        if action.tool == "skip":
            return
        if self.audit_enabled:
            self._audit_dispatch(action, decision_id, source_frame, request_id if model_owned else None)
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
            if self.audit_enabled:
                self._invalidate_effects("EFFECT_UNOBSERVABLE_DOCUMENT")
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
                if self.audit_enabled:
                    self._audit_receipt(pending, True, frame)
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
                    if self.audit_enabled:
                        self._audit_receipt(pending, False, frame)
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
        if self.audit_enabled and boundary is not None:
            # The screenshot at the replacement frame still precedes its new
            # input. Permit a genuine effect ending at that boundary, then mark
            # any unfinished old window unobservable rather than a failure.
            incoming = pending.decision_id if pending is not None and pending.target_frame is not None else None
            for row in self._decisions.values():
                if (row["accepted"] and not row["closed"] and row["decision_id"] != incoming
                        and row["target_frame"] <= boundary):
                    previous_end = row.get("effect_owner_end_frame")
                    row["effect_owner_end_frame"] = boundary if previous_end is None else min(previous_end, boundary)
        if invalidated:
            if self.audit_enabled:
                self._invalidate_effects("EFFECT_UNOBSERVABLE_INPUT_LOSS")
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
                "reply_age_frame_bins": dict(self.reply_age_frames),
                **(self._audit_stats() if self.audit_enabled else {})}
