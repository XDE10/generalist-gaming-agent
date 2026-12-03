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

    def __init__(self, *, max_entries: int = 24, max_bytes: int = 8192, max_text_chars: int = 512) -> None:
        for name, value, low, high in (
            ("max_entries", max_entries, 1, 128), ("max_bytes", max_bytes, 512, 65536),
            ("max_text_chars", max_text_chars, 32, 2048),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in {low}..{high}")
        self.max_entries, self.max_bytes, self.max_text_chars = max_entries, max_bytes, max_text_chars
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

    def _synchronize(self, stamp: FrameStamp, document_epoch: int) -> bool:
        if (not isinstance(stamp, FrameStamp) or any(type(v) is not int or v < 0 for v in (
                stamp.episode_epoch, stamp.scene_epoch, stamp.frame, document_epoch))):
            return False
        generation = stamp.episode_epoch, stamp.scene_epoch, document_epoch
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

    def _receipt_failure(self, receipt: Any, stamp: FrameStamp, document_epoch: int) -> None:
        if not isinstance(receipt, Mapping) or receipt.get("has_receipt") is not True:
            return
        drops = receipt.get("dropped") or ()
        drop_codes = sorted({row.get("code") for row in islice(drops, 16) if isinstance(row, Mapping)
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
        freshness = view.input_state.get("observation_freshness", {})
        if (isinstance(freshness, Mapping) and freshness.get("source_advanced") is True
                and type(freshness.get("picture_source_frame")) is int
                and type(freshness.get("observed_frame")) is int
                and freshness.get("picture_source_frame") == stamp.frame
                and freshness.get("observed_frame") == stamp.frame):
            self._rules(view, document_epoch)
        # Failure handling is deliberately independent of visual deduplication.
        self._receipt_failure(receipt, stamp, document_epoch)
        rejected = getattr(event_bundle, "rejected_pairs", {}) if event_bundle is not None else {}
        count = rejected.get("unknown_actual_input", 0) if isinstance(rejected, Mapping) else 0
        if type(count) is int and count > self._last_unknown_count:
            self._put(("failure", "unknown_exposure", stamp.scene_epoch, document_epoch), {
                "kind": "counterexample", "category": "unverified_input_exposure",
                "reason": "unknown_actual_input", "count": count,
                **self._source(stamp, document_epoch), "interpretation": "no_action_effect_can_be_inferred",
            })
            self._last_unknown_count = count

    def observe_progress(
        self, view: FrameView, progress: tuple[ProgressEvent, ...], *, document_epoch: int,
    ) -> None:
        """Keep bounded negative HUD observations produced by the host ledger.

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
        freshness = view.input_state.get("observation_freshness", {})
        if (not isinstance(freshness, Mapping) or freshness.get("source_advanced") is not True
                or type(freshness.get("picture_source_frame")) is not int
                or type(freshness.get("observed_frame")) is not int
                or freshness.get("picture_source_frame") != stamp.frame
                or freshness.get("observed_frame") != stamp.frame):
            return
        for event in islice(progress, 32):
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
        return True

    def snapshot(self, stamp: FrameStamp, *, document_epoch: int) -> dict[str, Any]:
        same = self._generation == (stamp.episode_epoch, stamp.scene_epoch, document_epoch)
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
        return {"retained_entries": len(self._entries), "retained_bytes": self._size(),
                "trimmed_entries": self._trimmed_entries, "rejected_entries": self._rejected_entries,
                "revision": self._revision}
