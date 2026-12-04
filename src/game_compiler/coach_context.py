"""Bounded episode memory with host evidence and model hypotheses kept separate.

This is prompt context, never an authority for action guards.  A previously
verified binding becomes historical when its original witness expires or the
scene/document changes; execution must obtain a current host witness again.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from itertools import islice
from typing import Any
import hashlib
import json

from .contracts import FrameStamp, FrameView, finite_number
from .evidence import current_record, verified_control
from .progress import ProgressEvent


_FAILURES = frozenset({
    "dropped", "refused_or_unknown_ok", "tool_mismatch", "missing_frame", "stale_or_source_frame",
    "unobserved_target_frame", "invalid_frame_order", "harness_notice", "input_failed", "release_failed",
})
_DROP_CODES = frozenset({"reload", "relaunch", "input_failed", "release_failed"})
# Match the host HUD evidence window; an old counter delta is not a new failure.
_PROGRESS_SOURCE_AGE = 16
_PROGRESS_SAMPLE_GAP = 40
_ACTION_EFFECT_FRAMES = 8
_FACT_TOOLS = frozenset({"skip", "wait", "press_key", "hold_keys", "key_down", "key_up", "click",
                         "move", "scroll", "drag", "sequence"})
_FACT_PREDICATES = frozenset({"control_binding", "receipt_outcome", "observed_harm", "observed_action_effect"})
_FACT_EVENT_LIMIT = 8


def _clean(value: Any, limit: int) -> str:
    return " ".join(value[:limit * 2].split())[:limit] if isinstance(value, str) else ""


def _encoded(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class CoachContext:
    """Single-episode, byte- and entry-bounded archive of evidence.

    No arbitrary state or model-produced ``verified`` flag is admitted.  The only
    verified rule producer is the existing host ``verified_controls`` envelope.
    Refused/invalid receipts describe execution failures, not game-level failure.
    Host health/lives declines are observations, never causal action verdicts.
    The snapshot omits game identifiers, evaluator scores and hidden labels.
    """

    def __init__(
        self, *, max_entries: int = 24, max_bytes: int = 8192, max_text_chars: int = 512,
        typed_facts: bool = False, max_facts: int = 32, max_fact_bytes: int = 16384,
    ) -> None:
        for name, value, low, high in (
            ("max_entries", max_entries, 1, 128), ("max_bytes", max_bytes, 512, 65536),
            ("max_text_chars", max_text_chars, 32, 2048),
            ("max_facts", max_facts, 1, 32), ("max_fact_bytes", max_fact_bytes, 1024, 16384),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in {low}..{high}")
        self.max_entries, self.max_bytes, self.max_text_chars = max_entries, max_bytes, max_text_chars
        if type(typed_facts) is not bool:
            raise TypeError("typed_facts must be an explicit boolean")
        self.typed_facts, self.max_facts, self.max_fact_bytes = typed_facts, max_facts, max_fact_bytes
        self.reset()

    def reset(self) -> None:
        self._generation: tuple[int, int, int] | None = None
        self._entries: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._trimmed_entries = 0
        self._rejected_entries = 0
        self._revision = 0
        self._last_frame = -1
        self._last_unknown_count = 0
        self._generation_start_frame = -1
        self._facts: dict[str, dict[str, Any]] = {}
        self._fact_counters = {name: 0 for name in ("insert", "merge", "contradict", "evict")}
        self._action_effect_rejections: dict[str, int] = {}
        self._fact_clocks: OrderedDict[int, float] = OrderedDict()
        self._fact_source_guards: OrderedDict[tuple, tuple[int, list[str]]] = OrderedDict()

    def _synchronize(self, stamp: FrameStamp, document_epoch: int) -> bool:
        if (not isinstance(stamp, FrameStamp) or any(type(v) is not int or v < 0 for v in (
                stamp.episode_epoch, stamp.scene_epoch, stamp.frame, document_epoch))):
            return False
        generation = stamp.episode_epoch, stamp.scene_epoch, document_epoch
        if self.typed_facts and self._generation is not None:
            # A late host callback must not reset R19 facts to an earlier episode
            # or revive an older document/scene. R18's default path is unchanged.
            current = self._generation
            if (stamp.episode_epoch, document_epoch, stamp.scene_epoch) < (current[0], current[2], current[1]):
                return False
        if self._generation is None or self._generation[0] != stamp.episode_epoch:
            self.reset()
        if generation != self._generation:
            # Historical host observations remain useful counterexamples.  Model
            # interpretations and action/geometry assumptions do not survive cuts.
            for key in tuple(self._entries):
                if key[0] == "hypothesis":
                    del self._entries[key]
            self._generation = generation
            self._generation_start_frame = stamp.frame
            self._last_frame = -1
            self._last_unknown_count = 0
            self._fact_clocks.clear()
            self._fact_source_guards.clear()
            self._revision += 1
        if stamp.frame < self._last_frame:
            return False
        self._last_frame = stamp.frame
        return True

    def _remember(self, identity: str) -> bool:
        if identity in self._seen:
            return False
        self._seen[identity] = None
        while len(self._seen) > 128:
            self._seen.popitem(last=False)
        return True

    def _size(self) -> int:
        return len(_encoded(list(self._entries.values())))

    def _put(self, key: tuple, entry: dict[str, Any]) -> None:
        if len(_encoded(entry)) > self.max_bytes - 2:
            self._rejected_entries += 1
            return
        if self._entries.get(key) == entry:
            return
        self._entries[key] = entry
        self._entries.move_to_end(key)
        self._revision += 1
        while len(self._entries) > self.max_entries or self._size() > self.max_bytes:
            self._entries.popitem(last=False)
            self._trimmed_entries += 1

    @staticmethod
    def _source(stamp: FrameStamp, document_epoch: int, source_frame: int | None = None) -> dict[str, int]:
        return {"episode_epoch": stamp.episode_epoch, "scene_epoch": stamp.scene_epoch,
                "document_epoch": document_epoch,
                "source_frame": stamp.frame if source_frame is None else source_frame}

    def _fact_clock(self, view: FrameView) -> None:
        """Capture real fresh-picture time only, never maintenance's old metrics."""
        if not self.typed_facts:
            return
        freshness = view.input_state.get("observation_freshness", {})
        elapsed = finite_number(view.metrics.get("elapsed_s"))
        frame = view.stamp.frame
        if (not isinstance(freshness, Mapping) or freshness.get("source_advanced") is not True
                or type(freshness.get("picture_source_frame")) is not int
                or type(freshness.get("observed_frame")) is not int
                or freshness["picture_source_frame"] != frame or freshness["observed_frame"] != frame
                or elapsed is None or elapsed < 0):
            return
        if self._fact_clocks:
            previous_frame = next(reversed(self._fact_clocks))
            if frame <= previous_frame or elapsed <= self._fact_clocks[previous_frame]:
                return
        self._fact_clocks[frame] = elapsed
        while len(self._fact_clocks) > 64:
            self._fact_clocks.popitem(last=False)

    @staticmethod
    def _fact_group(fact: Mapping[str, Any]) -> tuple:
        epoch = fact["created_epoch"]
        return (epoch["episode_epoch"], epoch["scene_epoch"], epoch["document_epoch"],
                fact["predicate"], _encoded(fact["subject"]))

    def _fact_active(self, fact: Mapping[str, Any], stamp: FrameStamp, document_epoch: int) -> bool:
        epoch = fact["created_epoch"]
        return (epoch == {"episode_epoch": stamp.episode_epoch, "scene_epoch": stamp.scene_epoch,
                          "document_epoch": document_epoch}
                and fact["last_confirmed_timestamp"]["source_frame"] <= stamp.frame <= fact["valid_until_frame"])

    def _fact_wire(self, fact: Mapping[str, Any], stamp: FrameStamp, document_epoch: int) -> dict:
        row = json.loads(_encoded(fact))
        active = self._fact_active(fact, stamp, document_epoch)
        row["status"] = ("contradicted" if row["contradiction_event_ids"] else "current_host_observation")
        if not active:
            row["status"] = "inactive_requires_revalidation"
        row["requires_new_probe"] = row["predicate"] == "control_binding" and (
            not active or bool(row["contradiction_event_ids"]))
        return row

    def _typed_payload(self, stamp: FrameStamp, document_epoch: int) -> dict:
        """One bounded context, not a second telemetry stream.

        Typed facts replace the duplicated legacy control-rule arrays. A small
        tail of execution counterexamples preserves failures without sufficient
        frame anchors for a typed fact. Hypotheses remain explicitly unverified.
        """
        hypotheses, failures = [], []
        for entry in self._entries.values():
            if entry["kind"] == "model_hypothesis" and all(entry.get(name) == value for name, value in (
                    ("episode_epoch", stamp.episode_epoch), ("scene_epoch", stamp.scene_epoch),
                    ("document_epoch", document_epoch))):
                hypotheses.append(json.loads(_encoded(entry)))
            elif entry["kind"] == "counterexample":
                failures.append(json.loads(_encoded(entry)))
        hypotheses, failures = hypotheses[-4:], failures[-4:]
        # Auxiliary prose cannot use the fact store's entire budget or evict
        # every host observation. The default R18 archive is left untouched.
        auxiliary_budget = min(2048, self.max_fact_bytes // 4)
        while len(_encoded([hypotheses, failures])) > auxiliary_budget:
            if hypotheses:
                hypotheses.pop(0)
            elif failures:
                failures.pop(0)
            else:
                break
        return {
            "schema": "ggc_coach_context_v2", "verified_rules": [], "archived_rules": [],
            "hypotheses": hypotheses, "counterexamples": failures,
            "use": "host_observations_only_not_execution_authority_or_causal_task_rules",
            "revision": self._revision, "trimmed_entries": self._trimmed_entries,
            "typed_fact_memory": {
                "schema": "ggc_typed_fact_memory_v1", "facts": [
                    self._fact_wire(self._facts[key], stamp, document_epoch) for key in sorted(self._facts)
                ], "counters": dict(self._fact_counters),
                "max_facts": self.max_facts, "max_context_bytes": self.max_fact_bytes,
                "event_ids_per_polarity": _FACT_EVENT_LIMIT,
                "timestamp_semantics": "actual_source_elapsed_s_or_null; no frame_rate_inference",
                "use_count_semantics": "prompt_snapshot_inclusions_not_execution_count",
            },
        }

    def _bound_facts(self, stamp: FrameStamp, document_epoch: int) -> None:
        if not self.typed_facts:
            return
        while self._facts and (len(self._facts) > self.max_facts
                               or len(_encoded(self._typed_payload(stamp, document_epoch))) > self.max_fact_bytes):
            victim = min(self._facts.values(), key=lambda row: (
                self._fact_active(row, stamp, document_epoch), row["confidence"],
                row["last_confirmed_timestamp"]["source_frame"], -len(row["contradiction_event_ids"]),
                row["use_count"], row["fact_id"],
            ))
            # Do not leave one value looking settled after silently discarding
            # its conflicting peer. Conflicting assertions are evicted together.
            group = self._fact_group(victim)
            victims = [key for key, row in self._facts.items() if self._fact_group(row) == group]
            for key in victims:
                del self._facts[key]
                self._fact_counters["evict"] += 1
                self._revision += 1

    @staticmethod
    def _event_ids(existing: list[str], added: list[str]) -> list[str]:
        result = list(existing)
        for event_id in added:
            if event_id not in result:
                result.append(event_id)
        return result[-_FACT_EVENT_LIMIT:]

    def _ingest_fact(
        self, predicate: str, subject: dict, value: Any, *, producer: str, source_frame: int,
        confidence: float, valid_until_frame: int, stamp: FrameStamp, document_epoch: int,
        source_guard: tuple,
    ) -> None:
        # Private producers below construct fixed typed shapes from
        # host evidence. There is deliberately no public arbitrary-fact API.
        if (not self.typed_facts or predicate not in _FACT_PREDICATES
                or not self._generation_start_frame <= source_frame <= stamp.frame <= valid_until_frame):
            return
        epoch = {"episode_epoch": stamp.episode_epoch, "scene_epoch": stamp.scene_epoch,
                 "document_epoch": document_epoch}
        signature = [epoch, predicate, subject, value]
        fact_id = "fact:" + hashlib.sha256(_encoded(signature)).hexdigest()[:24]
        event_id = "host:" + hashlib.sha256(_encoded([producer, *signature, source_frame])).hexdigest()[:24]
        latest = self._fact_source_guards.get(source_guard)
        if latest is not None and (source_frame < latest[0] or (
                source_frame == latest[0] and (event_id in latest[1] or len(latest[1]) >= _FACT_EVENT_LIMIT))):
            # Fill missing time when a fresh image arrives after receipt-only
            # housekeeping. This adds no evidence, confidence or lifetime.
            row = self._facts.get(fact_id)
            if row is not None and event_id in row["support_event_ids"]:
                timestamp = row["last_confirmed_timestamp"]
                if timestamp["source_frame"] == source_frame and timestamp["elapsed_s"] is None:
                    timestamp["elapsed_s"] = self._fact_clocks.get(source_frame)
            return
        event_ids = [*latest[1], event_id] if latest is not None and source_frame == latest[0] else [event_id]
        self._fact_source_guards[source_guard] = source_frame, event_ids
        self._fact_source_guards.move_to_end(source_guard)
        while len(self._fact_source_guards) > 64:
            self._fact_source_guards.popitem(last=False)
        row = self._facts.get(fact_id)
        if row is None:
            row = {
                "fact_id": fact_id, "predicate": predicate, "subject": subject, "value": value,
                "scope": "scene_local", "created_epoch": epoch, "created_frame": stamp.frame,
                "last_confirmed_timestamp": {"source_frame": source_frame,
                                             "elapsed_s": self._fact_clocks.get(source_frame)},
                "valid_until_frame": valid_until_frame, "support_event_ids": [event_id],
                "contradiction_event_ids": [], "confidence": round(confidence, 4),
                "host_confidence": round(confidence, 4), "producer": producer, "use_count": 0,
            }
            self._facts[fact_id] = row
            self._fact_counters["insert"] += 1
        else:
            row["support_event_ids"] = self._event_ids(row["support_event_ids"], [event_id])
            row["host_confidence"] = max(row["host_confidence"], round(confidence, 4))
            row["last_confirmed_timestamp"] = {"source_frame": source_frame,
                                               "elapsed_s": self._fact_clocks.get(source_frame)}
            row["valid_until_frame"] = valid_until_frame
            self._fact_counters["merge"] += 1
        peers = [peer for peer in self._facts.values() if peer is not row
                 and self._fact_group(peer) == self._fact_group(row)]
        for peer in peers:
            row["contradiction_event_ids"] = self._event_ids(row["contradiction_event_ids"], peer["support_event_ids"])
            peer["contradiction_event_ids"] = self._event_ids(peer["contradiction_event_ids"], [event_id])
            peer["confidence"] = round(min(.5, peer["host_confidence"] * .5), 4)
        if peers:
            self._fact_counters["contradict"] += 1
        row["confidence"] = (round(min(.5, row["host_confidence"] * .5), 4)
                             if row["contradiction_event_ids"] else row["host_confidence"])
        self._revision += 1
        self._bound_facts(stamp, document_epoch)

    def _control_fact(self, view: FrameView, document_epoch: int, control_id: str, record: Mapping[str, Any], expiry: int) -> None:
        provenance = set(record["provenance"])
        fresh_probe = ({"matched_input", "repeated_visual_response"} <= provenance or (
            "action_hero_discovery" in provenance and type(record.get("trials")) is int and record["trials"] >= 2))
        if not self.typed_facts or not fresh_probe or "same_game_restart" in provenance:
            return
        self._ingest_fact("control_binding", {"control_id": control_id}, {"key": record["key"]},
                          producer="host_verified_control_probe", source_frame=record["source_frame"],
                          confidence=float(record["confidence"]), valid_until_frame=expiry,
                          stamp=view.stamp, document_epoch=document_epoch, source_guard=("control", control_id))

    def _receipt_fact(self, receipt: Any, stamp: FrameStamp, document_epoch: int) -> None:
        if not self.typed_facts or not isinstance(receipt, Mapping) or receipt.get("has_receipt") is not True:
            return
        tool, target, received = receipt.get("tool"), receipt.get("target_frame"), receipt.get("received_frame")
        if (not isinstance(tool, str) or tool not in _FACT_TOOLS or type(target) is not int
                or not self._generation_start_frame <= target <= stamp.frame
                or (received is not None and (type(received) is not int or not 0 <= received <= target))):
            return
        source, decision = receipt.get("source_frame"), receipt.get("matched_decision_id")
        if receipt.get("ok") is False:
            outcome = "refused"
        elif ((isinstance(receipt.get("invalid_reason"), str) and receipt["invalid_reason"] in _FAILURES)
              or (isinstance(receipt.get("dropped"), (tuple, list)) and any(
                  isinstance(drop, Mapping) and isinstance(drop.get("code"), str) and drop["code"] in _DROP_CODES
                  for drop in islice(receipt["dropped"], 16)))):
            outcome = "unusable_receipt"
        elif (receipt.get("ok") is True and receipt.get("matched") is True and receipt.get("invalid_reason") is None
              and not receipt.get("dropped")
              and receipt.get("matched_tool") == tool and type(source) is int
              and self._generation_start_frame <= source < target
              and type(decision) is int and decision >= 0):
            outcome = "accepted"
        else:
            return
        subject = {"tool": tool, "target_frame": target, "received_frame": received}
        self._ingest_fact("receipt_outcome", subject,
                          {"outcome": outcome}, producer="host_action_receipt", source_frame=target,
                          confidence=1., valid_until_frame=target + 40, stamp=stamp, document_epoch=document_epoch,
                          source_guard=("receipt", tool))
        if outcome == "accepted":
            # Reuse the retained receipt fact as the only action-effect anchor.
            # Requested params are never copied, even when the receipt matched.
            epoch = {"episode_epoch": stamp.episode_epoch, "scene_epoch": stamp.scene_epoch,
                     "document_epoch": document_epoch}
            row = next((row for row in self._facts.values()
                        if row["predicate"] == "receipt_outcome" and row["created_epoch"] == epoch
                        and row["subject"] == subject and row["value"] == {"outcome": "accepted"}), None)
            if row is not None:
                eligible = (tool not in {"skip", "wait"} and type(received) is int
                            and source <= received < target and not receipt.get("notice"))
                identity = {"decision_id": decision, "dispatch_source_frame": source,
                            "effect_deadline_frame": target + _ACTION_EFFECT_FRAMES}
                binding = row.get("receipt_binding")
                if binding is None:
                    row["receipt_binding"] = {**identity, "effect_eligible": eligible,
                                              "invalid_reason": None if eligible else "neutral_or_incomplete_receipt"}
                    self._revision += 1
                elif any(binding.get(key) != value for key, value in identity.items()):
                    binding.update(effect_eligible=False, invalid_reason="ambiguous_receipt_identity")
                    self._revision += 1
                # A duplicate receipt cannot resurrect a binding invalidated by
                # dropped/unknown input or grant another effect deadline.
                self._bound_facts(stamp, document_epoch)

    def _reject_action_effect(self, reason: str) -> None:
        self._action_effect_rejections[reason] = min(1000000, self._action_effect_rejections.get(reason, 0) + 1)

    def _invalidate_effect_bindings(self, stamp: FrameStamp, document_epoch: int, reason: str) -> None:
        if not self.typed_facts:
            return
        epoch = {"episode_epoch": stamp.episode_epoch, "scene_epoch": stamp.scene_epoch,
                 "document_epoch": document_epoch}
        for row in self._facts.values():
            if row["created_epoch"] != epoch:
                continue
            binding = row.get("receipt_binding")
            if binding is not None and binding["effect_eligible"]:
                binding.update(effect_eligible=False, invalid_reason=reason)
                self._revision += 1
            if (row["predicate"] == "observed_action_effect"
                    and row["subject"]["frame_window"][1] >= stamp.frame):
                event_id = "host:" + hashlib.sha256(_encoded(["input_loss", epoch, stamp.frame, reason])).hexdigest()[:24]
                if event_id not in row["contradiction_event_ids"]:
                    row["contradiction_event_ids"] = self._event_ids(row["contradiction_event_ids"], [event_id])
                    row["confidence"] = round(min(.5, row["host_confidence"] * .5), 4)
                    self._fact_counters["contradict"] += 1
                    self._revision += 1

    def _action_effect_fact(self, event: ProgressEvent, stamp: FrameStamp, document_epoch: int) -> None:
        before, after, confidence = (finite_number(value) for value in (event.before, event.after, event.confidence))
        window, decision = event.frame_window, event.decision_id
        if (before is None or after is None or before == after or confidence is None or not .8 <= confidence <= 1
                or type(decision) is not int or decision < 0 or not isinstance(window, (tuple, list))
                or len(window) != 2 or any(type(frame) is not int for frame in window)):
            self._reject_action_effect("invalid_or_low_confidence_effect")
            return
        start, end = window
        if not self._generation_start_frame <= start < end == stamp.frame:
            self._reject_action_effect("stale_or_noncurrent_effect_window")
            return
        epoch = {"episode_epoch": stamp.episode_epoch, "scene_epoch": stamp.scene_epoch,
                 "document_epoch": document_epoch}
        receipts = [row for row in self._facts.values()
                    if row["predicate"] == "receipt_outcome" and row["created_epoch"] == epoch
                    and row.get("receipt_binding", {}).get("decision_id") == decision]
        if len(receipts) != 1:
            self._reject_action_effect("receipt_missing_or_evicted" if not receipts else "ambiguous_receipt_identity")
            return
        receipt = receipts[0]
        anchor, binding = receipt["subject"], receipt["receipt_binding"]
        if (receipt["value"] != {"outcome": "accepted"} or receipt["contradiction_event_ids"]
                or not binding["effect_eligible"]):
            self._reject_action_effect("receipt_unconfirmed_conflicted_or_input_lost")
            return
        if not (receipt["created_frame"] <= start and anchor["target_frame"] <= start < end
                <= binding["effect_deadline_frame"]):
            self._reject_action_effect("outside_receipted_effect_deadline")
            return
        # Inputs at the drawn frame run after its pixels. A new accepted input
        # strictly inside this image window makes the older exposure ambiguous.
        if any(row["predicate"] == "receipt_outcome" and row["created_epoch"] == epoch
               and row["value"] == {"outcome": "accepted"} and row["subject"]["tool"] != "skip"
               and anchor["target_frame"] < row["subject"]["target_frame"] < end
               for row in self._facts.values()):
            self._reject_action_effect("intervening_input_receipt")
            return
        if binding.get("observed_effect_window", [start, end]) != [start, end]:
            self._reject_action_effect("decision_effect_already_bound")
            return
        binding["observed_effect_window"] = [start, end]
        self._ingest_fact(
            "observed_action_effect", {"decision_id": decision, "frame_window": [start, end]},
            {"tool": anchor["tool"], "receipt_fact_id": receipt["fact_id"],
             "receipt_support_event_ids": list(receipt["support_event_ids"]),
             "dispatch_source_frame": binding["dispatch_source_frame"], "received_frame": anchor["received_frame"],
             "effective_frame": anchor["target_frame"], "before": before, "after": after,
             "non_authorizing": True, "not_task_success": True,
             "interpretation": "this_receipted_action_and_host_observed_response_only_not_a_general_rule"},
            producer="host_progress_ledger_receipted_effect", source_frame=end,
            confidence=min(confidence, receipt["confidence"]), valid_until_frame=end + _PROGRESS_SOURCE_AGE,
            stamp=stamp, document_epoch=document_epoch, source_guard=("effect", decision, start, end),
        )

    def _progress_fact(self, event: ProgressEvent, stamp: FrameStamp, document_epoch: int) -> None:
        self._ingest_fact("observed_harm", {"channel": event.channel, "frame_window": list(event.frame_window)},
                          {"before": float(event.before), "after": float(event.after),
                           "decision_id": event.decision_id, "followed_action": event.decision_id is not None},
                          producer="host_progress_ledger_temporal_not_causal", source_frame=event.frame_window[1],
                          confidence=float(event.confidence), valid_until_frame=event.frame_window[1] + _PROGRESS_SOURCE_AGE,
                          stamp=stamp, document_epoch=document_epoch, source_guard=("progress", event.channel))

    def _rules(self, view: FrameView, document_epoch: int) -> None:
        stamp = view.stamp
        envelope = current_record(view.input_state.get("verified_controls"), "verified_controls", stamp)
        controls = envelope.get("controls", {})
        if not isinstance(controls, Mapping):
            return
        for control_id in islice(controls, 32):
            if not isinstance(control_id, str) or not 1 <= len(control_id) <= 96:
                continue
            key = verified_control(view.input_state, stamp, control_id)
            if key is None or len(key) > 64:
                continue
            record = current_record(controls[control_id], "verified_controls", stamp)
            source = record["source_frame"]
            entry = {
                "kind": "verified_control_rule", "control_id": control_id, "key": key,
                **self._source(stamp, document_epoch, source),
                "valid_until_frame": min(record["valid_until_frame"], envelope["valid_until_frame"]),
                "confidence": round(float(record["confidence"]), 4),
                "provenance": [_clean(part, 80) for part in record["provenance"][:8]],
            }
            self._put(("rule", stamp.scene_epoch, document_epoch, control_id), entry)
            self._control_fact(view, document_epoch, control_id, record, entry["valid_until_frame"])

    def _receipt_failure(self, receipt: Any, stamp: FrameStamp, document_epoch: int) -> None:
        if not isinstance(receipt, Mapping) or receipt.get("has_receipt") is not True:
            return
        drops = receipt.get("dropped") or ()
        drop_codes = sorted({row.get("code") for row in islice(drops, 16) if isinstance(row, Mapping)
                             and isinstance(row.get("code"), str)
                             and row.get("code") in _DROP_CODES}) if isinstance(drops, (list, tuple)) else []
        reason = receipt.get("invalid_reason")
        if receipt.get("ok") is False:
            category = "action_refused"
        elif drop_codes:
            category = "input_or_document_drop"
        elif isinstance(reason, str) and reason in _FAILURES:
            category = "unusable_action_receipt"
        else:
            return
        entry = {"kind": "counterexample", "category": category,
                 "reason": reason if isinstance(reason, str) and reason in _FAILURES else category,
                 "drop_codes": drop_codes, "tool": _clean(receipt.get("tool"), 32),
                 **self._source(stamp, document_epoch),
                 "interpretation": "execution_evidence_only_not_task_outcome"}
        for field in ("target_frame", "received_frame", "matched_decision_id"):
            value = receipt.get(field)
            if type(value) is int and value >= 0:
                entry[field] = value
        source = receipt.get("source_frame")
        if type(source) is int and source >= 0:
            entry["dispatch_source_frame"] = source
        # Observation time is not receipt identity: a repeated packet must not
        # become a repeated failure merely because a later callback sees it.
        identity_payload = {key: value for key, value in entry.items() if key != "source_frame"}
        identity = hashlib.sha256(_encoded(identity_payload)).hexdigest()
        if self._remember(identity):
            self._put(("failure", identity), entry)

    def observe(
        self, view: FrameView, *, document_epoch: int, receipt: Mapping[str, Any] | None = None,
        event_bundle: Any = None,
    ) -> None:
        stamp = view.stamp
        if not self._synchronize(stamp, document_epoch):
            return
        self._fact_clock(view)
        freshness = view.input_state.get("observation_freshness", {})
        if (isinstance(freshness, Mapping) and freshness.get("source_advanced") is True
                and type(freshness.get("picture_source_frame")) is int
                and type(freshness.get("observed_frame")) is int
                and freshness.get("picture_source_frame") == stamp.frame
                and freshness.get("observed_frame") == stamp.frame):
            self._rules(view, document_epoch)
        # Failure handling is deliberately independent of visual deduplication.
        self._receipt_failure(receipt, stamp, document_epoch)
        if self.typed_facts and isinstance(receipt, Mapping) and (
                receipt.get("dropped") or receipt.get("notice") or receipt.get("ok") is False
                or receipt.get("has_receipt") is True and (receipt.get("matched") is not True or receipt.get("ok") is not True)
                or receipt.get("invalid_reason") not in (None, "duplicate_frame")):
            self._invalidate_effect_bindings(stamp, document_epoch, "input_receipt_lost_or_refused")
        self._receipt_fact(receipt, stamp, document_epoch)
        rejected = getattr(event_bundle, "rejected_pairs", {}) if event_bundle is not None else {}
        count = rejected.get("unknown_actual_input", 0) if isinstance(rejected, Mapping) else 0
        if type(count) is int and count > self._last_unknown_count:
            self._invalidate_effect_bindings(stamp, document_epoch, "unknown_actual_input")
            self._put(("failure", "unknown_exposure", stamp.scene_epoch, document_epoch), {
                "kind": "counterexample", "category": "unverified_input_exposure",
                "reason": "unknown_actual_input", "count": count,
                **self._source(stamp, document_epoch), "interpretation": "no_action_effect_can_be_inferred",
            })
            self._last_unknown_count = count
        self._bound_facts(stamp, document_epoch)

    def observe_progress(
        self, view: FrameView, progress: tuple[ProgressEvent, ...], *, document_epoch: int,
    ) -> None:
        """Keep bounded negative HUD and gated receipted effect observations.

        ``decision_id`` is the ledger's unique matched-input attribution.  A
        decline following that input is not proof that the input caused it.
        Unattributed declines remain useful counterexamples with a null owner.
        Model dictionaries, gains, scene changes and evaluator scores are not
        accepted as failure evidence.  There is no inferred death event: the
        current host ledger supplies health/lives deltas, not a death verdict.
        """
        stamp = view.stamp
        if not self._synchronize(stamp, document_epoch) or not isinstance(progress, (tuple, list)):
            return
        self._fact_clock(view)
        freshness = view.input_state.get("observation_freshness", {})
        if (not isinstance(freshness, Mapping) or freshness.get("source_advanced") is not True
                or type(freshness.get("picture_source_frame")) is not int
                or type(freshness.get("observed_frame")) is not int
                or freshness.get("picture_source_frame") != stamp.frame
                or freshness.get("observed_frame") != stamp.frame):
            return
        for event in islice(progress, 32):
            if self.typed_facts and isinstance(event, Mapping) and event.get("channel") == "effect_observed":
                self._reject_action_effect("not_host_progress_event")
            if self.typed_facts and isinstance(event, ProgressEvent) and event.channel == "effect_observed":
                self._action_effect_fact(event, stamp, document_epoch)
                continue
            if not isinstance(event, ProgressEvent) or event.channel not in {"health_delta", "lives_delta"}:
                continue
            before, after = finite_number(event.before), finite_number(event.after)
            confidence = finite_number(event.confidence)
            window = event.frame_window
            if (before is None or after is None or not 0 <= after < before
                    or confidence is None or not .8 <= confidence <= 1
                    or not isinstance(window, (tuple, list)) or len(window) != 2
                    or any(type(frame) is not int for frame in window)):
                continue
            before_frame, after_frame = window
            if (not self._generation_start_frame <= before_frame < after_frame <= stamp.frame
                    or after_frame - before_frame > _PROGRESS_SAMPLE_GAP
                    or stamp.frame - after_frame > _PROGRESS_SOURCE_AGE
                    or (event.decision_id is not None
                        and (type(event.decision_id) is not int or event.decision_id < 0))):
                continue
            self._progress_fact(event, stamp, document_epoch)
            # Source/channel identity is independent of callback time or later
            # confidence/ownership changes; one pair cannot accumulate copies.
            identity = hashlib.sha256(_encoded([
                "host_progress", *self._generation, event.channel, before_frame, after_frame,
            ])).hexdigest()
            if not self._remember(identity):
                continue
            self._put(("failure", identity), {
                "kind": "counterexample", "category": "observed_harm",
                "channel": event.channel, "before": before, "after": after,
                "frame_window": [before_frame, after_frame],
                **self._source(stamp, document_epoch, after_frame), "observed_frame": stamp.frame,
                "decision_id": event.decision_id, "followed_action": event.decision_id is not None,
                "confidence": round(confidence, 4), "producer": "host_progress_ledger",
                "interpretation": "temporal_association_only_not_causal_or_task_outcome",
            })
        self._bound_facts(stamp, document_epoch)

    def record_hypothesis(
        self, text: str, stamp: FrameStamp, *, document_epoch: int, request_id: str,
    ) -> bool:
        """Admit model text only as an explicitly unverified same-generation idea."""
        if (self._generation != (stamp.episode_epoch, stamp.scene_epoch, document_epoch)
                or stamp.frame < self._last_frame or not isinstance(request_id, str)
                or not 1 <= len(request_id) <= 256):
            return False
        cleaned = _clean(text, self.max_text_chars)
        if not cleaned:
            return False
        identity = hashlib.sha256(request_id.encode()).hexdigest()[:24]
        self._put(("hypothesis", identity), {
            "kind": "model_hypothesis", "text": cleaned, "verified": False,
            "request_id": request_id, **self._source(stamp, document_epoch),
        })
        self._bound_facts(stamp, document_epoch)
        return True

    def snapshot(self, stamp: FrameStamp, *, document_epoch: int) -> dict[str, Any]:
        same = self._generation == (stamp.episode_epoch, stamp.scene_epoch, document_epoch)
        if self.typed_facts:
            if not same or stamp.frame < self._last_frame:
                return {"schema": "ggc_coach_context_v2", "stale_context": True,
                        "typed_fact_memory": {"schema": "ggc_typed_fact_memory_v1", "facts": [],
                                              "counters": dict(self._fact_counters)}, "hypotheses": []}
            self._bound_facts(stamp, document_epoch)
            for fact in self._facts.values():
                fact["use_count"] = min(1000000, fact["use_count"] + 1)
            self._bound_facts(stamp, document_epoch)
            result = self._typed_payload(stamp, document_epoch)
            # A long unverified hypothesis must never force the whole context
            # beyond the typed-mode cap, even when no facts remain to evict.
            while len(_encoded(result)) > self.max_fact_bytes:
                group = next((name for name in ("hypotheses", "counterexamples") if result[name]), None)
                if group is None:
                    break
                result[group].pop(0)
            return result
        result: dict[str, Any] = {
            "schema": "ggc_coach_context_v1", "verified_rules": [], "archived_rules": [],
            "counterexamples": [], "hypotheses": [],
            "use": "historical_context_only_current_host_witnesses_still_required",
            "revision": self._revision, "trimmed_entries": self._trimmed_entries,
        }
        if not same or stamp.frame < self._last_frame:
            result["stale_context"] = True
            return result
        for entry in self._entries.values():
            # Copy using JSON so callers cannot mutate the archive or nested lists.
            row = json.loads(_encoded(entry))
            current_generation = all(row.get(key) == value for key, value in (
                ("episode_epoch", stamp.episode_epoch), ("scene_epoch", stamp.scene_epoch),
                ("document_epoch", document_epoch)))
            if row["kind"] == "verified_control_rule":
                current = current_generation and row["source_frame"] <= stamp.frame <= row["valid_until_frame"]
                row["status"] = "current_host_witness" if current else "historical_requires_revalidation"
                result["verified_rules" if current else "archived_rules"].append(row)
            elif row["kind"] == "counterexample":
                row["current_generation"] = current_generation
                result["counterexamples"].append(row)
            elif current_generation:
                result["hypotheses"].append(row)
        # Envelope/status fields also count towards the promised prompt byte cap.
        # Removing oldest entries from a snapshot leaves archived memory immutable.
        while len(_encoded(result)) > self.max_bytes:
            groups = [name for name in ("verified_rules", "archived_rules", "counterexamples", "hypotheses")
                      if result[name]]
            if not groups:
                break
            group = min(groups, key=lambda name: (result[name][0].get("episode_epoch", 0),
                                                   result[name][0].get("source_frame", 0)))
            result[group].pop(0)
        return result

    def stats(self) -> dict[str, int]:
        result = {"retained_entries": len(self._entries), "retained_bytes": self._size(),
                "trimmed_entries": self._trimmed_entries, "rejected_entries": self._rejected_entries,
                "revision": self._revision}
        if self.typed_facts:
            result.update({"typed_fact_" + name: value for name, value in self._fact_counters.items()})
            result["typed_fact_retained"] = len(self._facts)
            result["typed_fact_retained_bytes"] = len(_encoded(list(self._facts.values())))
            result["typed_fact_action_effect_rejections"] = dict(self._action_effect_rejections)
        return result
