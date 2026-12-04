"""Receipt-owned queue snapshots for conservatively deferring a successor.

The official protocol has no append operation: skip preserves its queue and
every non-skip action replaces it. This helper never emits/replays actions. The
controller's feature gate owns the single deferred policy and still checks
fresh pixels, policy TTL, witnesses, guard and arbitration before dispatch.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from typing import Any, Mapping

from .contracts import FrameStamp, FrameView, TriState, finite_number


SCHEMA_VERSION = "ggc_queue_context_v1"
MAX_QUEUE_STEPS = 16
_TOOLS = frozenset({"sequence", "click", "move", "drag", "scroll", "press_key", "hold_keys",
                    "key_down", "key_up", "wait", "skip"})


def _names(raw: Any, limit: int) -> list[str]:
    if (not isinstance(raw, (tuple, list)) or len(raw) > limit
            or any(type(value) is not str or not 1 <= len(value) <= 64 for value in raw)
            or len(set(raw)) != len(raw)):
        raise ValueError("invalid_input_names")
    return sorted(raw)


def _steps(raw: Any, frame: int, viewport: tuple[int, int]) -> list[dict[str, Any]]:
    if not isinstance(raw, (tuple, list)) or len(raw) > MAX_QUEUE_STEPS:
        raise ValueError("queue_unknown_or_over_budget")
    normalized = []
    previous_end = -1
    for row in raw:
        if not isinstance(row, Mapping):
            raise ValueError("invalid_queue_step")
        start, end = row.get("start_frame"), row.get("end_frame")
        if (type(start) is not int or type(end) is not int or not 0 <= start <= end
                or start < previous_end):
            raise ValueError("invalid_queue_interval")
        previous_end = end
        keys, buttons = _names(row.get("keys"), 8), _names(row.get("buttons"), 3)
        x, y = row.get("x"), row.get("y")
        if ((x is not None or y is not None)
                and (type(x) is not int or type(y) is not int
                     or not 0 <= x < viewport[0] or not 0 <= y < viewport[1])):
            raise ValueError("invalid_queue_pointer")
        if end > frame:
            normalized.append({"start_frame": max(frame, start), "end_frame": end,
                               "keys": keys, "buttons": buttons, "x": x, "y": y})
    return normalized


def _active_end(steps: list[dict], frame: int) -> int:
    end = frame
    for row in steps:
        if row["keys"] or row["buttons"]:
            end = max(end, row["end_frame"])
        elif row["x"] is not None and row["start_frame"] > frame:
            # A future pointer move can matter even without a held button. A
            # pointer already applied at this frame is not a watchdog hold.
            end = max(end, row["start_frame"])
    return end


def _tail(steps: Any, frame: int, viewport: tuple[int, int]) -> list[dict]:
    clipped = _steps(steps, frame, viewport)
    end = _active_end(clipped, frame)
    # Retain neutral gaps before future inputs, but ignore the neutral final
    # watchdog interval. It does not delay a successor by hundreds of frames.
    return [{**row, "end_frame": min(row["end_frame"], end)} for row in clipped
            if row["start_frame"] < end or row["start_frame"] == end and end > frame
            and (row["x"] is not None or row["keys"] or row["buttons"])]


def _stamp(raw: Any) -> FrameStamp | None:
    if (not isinstance(raw, Mapping)
            or any(type(raw.get(name)) is not int or raw[name] < 0
                   for name in ("episode_epoch", "scene_epoch", "frame"))):
        return None
    return FrameStamp(raw["episode_epoch"], raw["scene_epoch"], raw["frame"])


def _viewport(raw: Any) -> tuple[int, int] | None:
    return (tuple(raw) if isinstance(raw, (tuple, list)) and len(raw) == 2
            and all(type(value) is int and value > 0 for value in raw) else None)


def evaluate(source_snapshot: Mapping[str, Any], current_snapshot: Mapping[str, Any]) -> tuple[str, str]:
    """Return ready/wait/reject; this is compatibility, not execution authority."""
    if not all(isinstance(row, Mapping) and row.get("schema_version") == SCHEMA_VERSION
               for row in (source_snapshot, current_snapshot)):
        return "reject", "queue_schema"
    if source_snapshot.get("known") is not True or current_snapshot.get("known") is not True:
        return "reject", "queue_unknown"
    for row in (source_snapshot, current_snapshot):
        if (type(row.get("document_epoch")) is not int or row["document_epoch"] < 0
                or _viewport(row.get("viewport")) is None
                or any(name not in row or row[name] is not None and (type(row[name]) is not int or row[name] < 0)
                       for name in ("owner_decision_id", "owner_source_frame", "owner_applied_frame"))):
            return "reject", "queue_invalid"
    source, current = _stamp(source_snapshot.get("stamp")), _stamp(current_snapshot.get("stamp"))
    if (source is None or current is None or not source.same_generation(current)
            or source_snapshot.get("document_epoch") != current_snapshot.get("document_epoch")
            or source_snapshot.get("viewport") != current_snapshot.get("viewport")):
        return "reject", "queue_generation_changed"
    before_time, after_time = (finite_number(source_snapshot.get("obs_timestamp_s")),
                               finite_number(current_snapshot.get("obs_timestamp_s")))
    if (current.frame < source.frame or before_time is None or after_time is None
            or before_time < 0 or after_time < before_time):
        return "reject", "queue_time_regression"
    for name in ("owner_decision_id", "owner_source_frame", "owner_applied_frame"):
        if source_snapshot.get(name) != current_snapshot.get(name):
            return "reject", "queue_owner_changed"
    try:
        viewport = tuple(source_snapshot["viewport"])
        expected = _tail(source_snapshot["steps"], current.frame, viewport)
        actual = _tail(current_snapshot["steps"], current.frame, viewport)
    except (KeyError, TypeError, ValueError, IndexError):
        return "reject", "queue_invalid"
    if expected != actual:
        return "reject", "queue_tail_changed"
    if _active_end(actual, current.frame) > current.frame:
        if source_snapshot.get("owner_decision_id") is None:
            return "reject", "queue_owner_unknown"
        return "wait", "committed_prefix_active"
    return "ready", "committed_prefix_consumed"


class CommittedQueueContext:
    """Small per-scene host state; instantiate only behind the controller gate.

    Ownership is established only by a real matched ActionLedger receipt. A
    repeated old receipt cannot re-authorize a queue after an input loss. Empty
    known inputs can be described without an owner, but cannot inherit one.
    """

    evaluate = staticmethod(evaluate)

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._stamp: FrameStamp | None = None
        self._document: int | None = None
        self._viewport: tuple[int, int] | None = None
        self._owner: int | None = None
        self._owner_source: int | None = None
        self._owner_applied: int | None = None
        self._receipt_key: tuple | None = None
        self._minimum_source = 0
        self._last_steps: list[dict] | None = None
        self._elapsed: float | None = None

    def _invalidate_owner(self, frame: int) -> None:
        self._owner = self._owner_source = self._owner_applied = None
        self._minimum_source = max(self._minimum_source, frame)
        self._last_steps = None

    def observe(self, view: FrameView, document_epoch: int, receipt: Mapping[str, Any] | None = None) -> dict[str, Any]:
        stamp, viewport = view.stamp, view.viewport
        elapsed = finite_number(view.metrics.get("elapsed_s"))
        elapsed = elapsed if elapsed is not None and elapsed >= 0 else None
        result = {"schema_version": SCHEMA_VERSION, "known": False, "reason": "queue_unknown",
                  "stamp": asdict(stamp), "document_epoch": document_epoch, "viewport": list(viewport),
                  "obs_timestamp_s": elapsed, "owner_decision_id": None, "owner_source_frame": None,
                  "owner_applied_frame": None, "steps": [], "active_end_frame": None,
                  "active_horizon_frames": None}
        if type(document_epoch) is not int or document_epoch < 0:
            result["reason"] = "invalid_document_epoch"
            return result
        if _stamp(result["stamp"]) is None or _viewport(viewport) is None:
            result["reason"] = "invalid_observation_scope"
            return result
        previous = self._stamp
        if previous is not None:
            if (stamp.episode_epoch < previous.episode_epoch or stamp.episode_epoch == previous.episode_epoch
                    and (stamp.scene_epoch < previous.scene_epoch or document_epoch < self._document)):
                result["reason"] = "stale_generation"
                return result
            changed = (not stamp.same_generation(previous) or document_epoch != self._document or viewport != self._viewport
                       or view.facts.get("scene_changed") is TriState.TRUE and stamp.frame > previous.frame)
            if changed or stamp.frame < previous.frame or elapsed is not None and self._elapsed is not None and elapsed < self._elapsed:
                self.reset()
                self._minimum_source = stamp.frame
        self._stamp, self._document, self._viewport, self._elapsed = stamp, document_epoch, viewport, elapsed
        receipt = receipt if isinstance(receipt, Mapping) else {}
        new_owner = False
        failure = None
        if receipt.get("dropped") or receipt.get("notice"):
            failure = "queue_input_loss"
        elif receipt.get("invalid_reason") in {"no_receipt", "missing_frame", "missing_source_frame"}:
            # ActionLedger only emits these while an actual intent is pending.
            # Identical observed keys do not identify an unconfirmed replacement.
            failure = "queue_unmatched_replacement"
        elif receipt.get("has_receipt") is True or receipt.get("matched") is True:
            tool = receipt.get("matched_tool") if receipt.get("matched") is True else receipt.get("tool")
            source, target, received = (receipt.get("source_frame"), receipt.get("target_frame"), receipt.get("received_frame"))
            identity = tool, target, received
            matched = (receipt.get("matched") is True and receipt.get("ok") is True
                       and type(receipt.get("matched_decision_id")) is int and receipt["matched_decision_id"] >= 0
                       and tool in _TOOLS and not receipt.get("invalid_reason")
                       and type(source) is int and type(target) is int and type(received) is int
                       and self._minimum_source <= source <= received < target <= stamp.frame
                       and source < target and isinstance(receipt.get("matched_params"), Mapping))
            if matched and tool != "skip" and identity != self._receipt_key:
                self._owner, self._owner_source, self._owner_applied = receipt["matched_decision_id"], source, target
                self._receipt_key, new_owner = identity, True
            elif tool != "skip" and identity != self._receipt_key:
                # Ignore verdicts older than the already established owner;
                # never attribute a new, unmatched replacement to that owner.
                newer = (type(target) is not int or self._owner_applied is None or target > self._owner_applied)
                if newer:
                    failure = "queue_unmatched_replacement"
        freshness = view.input_state.get("observation_freshness", {})
        current_source = (isinstance(freshness, Mapping) and freshness.get("source_advanced") is True
                          and freshness.get("picture_source_frame") == stamp.frame
                          and freshness.get("observed_frame") == stamp.frame)
        try:
            if (not current_source or elapsed is None
                    or any(view.input_state.get(f"{name}_known") is not True for name in ("program", "keys", "buttons", "pointer"))):
                raise ValueError("queue_observation_unknown")
            steps = _steps(view.input_state.get("program"), stamp.frame, viewport)
            keys = _names(view.input_state.get("keys"), 8)
            buttons = _names(view.input_state.get("buttons"), 3)
            pointer = view.input_state.get("pointer")
            if (pointer is not None and (not isinstance(pointer, (tuple, list)) or len(pointer) != 2
                    or any(type(value) is not int for value in pointer)
                    or not 0 <= pointer[0] < viewport[0] or not 0 <= pointer[1] < viewport[1])):
                raise ValueError("queue_pointer_unknown")
            present = next((row for row in steps if row["start_frame"] <= stamp.frame < row["end_frame"]), None)
            if present is None and (keys or buttons) or present is not None and (present["keys"] != keys or present["buttons"] != buttons):
                raise ValueError("queue_held_mismatch")
            if present is not None and present["x"] is not None and tuple(pointer or ()) != (present["x"], present["y"]):
                raise ValueError("queue_pointer_mismatch")
            if not new_owner and self._last_steps is not None and _tail(self._last_steps, stamp.frame, viewport) != _tail(steps, stamp.frame, viewport):
                raise ValueError("queue_changed_without_receipt")
            active_end = _active_end(steps, stamp.frame)
            if active_end > stamp.frame and self._owner is None:
                raise ValueError("queue_owner_unknown")
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            failure = failure or str(exc)
        if failure is not None:
            if failure == "queue_observation_unknown":
                # A duplicate/stale visual packet supplies no new queue proof,
                # but does not by itself revoke a previously matched owner.
                if new_owner:
                    self._last_steps = None
            else:
                self._invalidate_owner(stamp.frame)
            result["reason"] = failure
            return result
        self._last_steps = deepcopy(steps)
        result.update(known=True, reason="observed_committed_queue", owner_decision_id=self._owner,
                      owner_source_frame=self._owner_source, owner_applied_frame=self._owner_applied,
                      steps=steps, active_end_frame=active_end, active_horizon_frames=active_end - stamp.frame)
        return result
