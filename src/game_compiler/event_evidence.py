"""Bounded, receipt-backed visual history for compiler requests.

GGA draws frame ``f`` before applying inputs scheduled at ``f``.  A successful
receipt at ``f`` therefore cannot turn that image into an after-action image.
This module waits for a later fresh picture and reads *actual* pre-input states
from ActionLedger.  It never infers exposure from the requested action params.
An exposure proves inputs were present; it does not prove task success.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, deque
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .contracts import FrameStamp, FrameView, _freeze, _to_wire, finite_number


_TOOLS = frozenset({"wait", "press_key", "hold_keys", "key_down", "key_up", "click",
                    "move", "scroll", "drag", "sequence"})


@dataclass(frozen=True)
class EvidenceFrame:
    image_jpeg: bytes
    role: str
    stamp: FrameStamp
    source_timestamp_s: float
    viewport: tuple[int, int]
    document_epoch: int

    def metadata(self) -> dict[str, Any]:
        return {
            "role": self.role, "stamp": asdict(self.stamp),
            "source_frame": self.stamp.frame, "observed_frame": self.stamp.frame,
            "source_timestamp_s": self.source_timestamp_s,
            "document_epoch": self.document_epoch, "viewport": list(self.viewport),
            "coordinate_transform": {"kind": "full_frame", "normalized_xyxy": [0., 0., 1., 1.]},
        }

    def to_wire(self) -> dict[str, Any]:
        return {**self.metadata(), "image_jpeg": self.image_jpeg}


@dataclass(frozen=True)
class EventEvidenceBundle:
    frames: tuple[EvidenceFrame, ...] = ()
    event: Mapping[str, Any] | None = None
    rejected_pairs: Mapping[str, int] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "frames", tuple(self.frames))
        object.__setattr__(self, "event", _freeze(self.event or {}))
        object.__setattr__(self, "rejected_pairs", _freeze(self.rejected_pairs or {}))

    def request_frames(self) -> tuple[dict[str, Any], ...]:
        """Independent wire objects, including immutable JPEG bytes, for CompileRequest."""
        return tuple(frame.to_wire() for frame in self.frames)

    def metadata(self) -> dict[str, Any]:
        return {
            "schema": "ggc_event_evidence_v1", "frames": [frame.metadata() for frame in self.frames],
            "event": _to_wire(self.event), "rejected_pairs": _to_wire(self.rejected_pairs),
            "interpretation": "receipt_backed_input_exposure_is_not_task_success",
        }


class EventEvidenceBuffer:
    """Store a small current-generation frame ring and accepted receipt anchors.

    Limits include all images retained by the buffer: events hold frame numbers,
    never additional image references.  Already frozen requests own at most three
    images independently of this cache.  Receipt housekeeping runs on repeated
    pictures; repeated pictures themselves never add visual evidence.
    """

    def __init__(
        self, *, max_frames: int = 12, max_bytes: int = 4 * 1024 * 1024,
        max_events: int = 4, max_segments: int = 16, ttl_frames: int = 80,
    ) -> None:
        for name, value, ceiling in (
            ("max_frames", max_frames, 64), ("max_bytes", max_bytes, 16 * 1024 * 1024),
            ("max_events", max_events, 16), ("max_segments", max_segments, 64),
            ("ttl_frames", ttl_frames, 600),
        ):
            if type(value) is not int or not 1 <= value <= ceiling:
                raise ValueError(f"{name} must be an integer in 1..{ceiling}")
        self.max_frames, self.max_bytes = max_frames, max_bytes
        self.max_events, self.max_segments, self.ttl_frames = max_events, max_segments, ttl_frames
        self.reset()

    def reset(self) -> None:
        self._generation: tuple[int, int, int] | None = None
        self._frames: OrderedDict[int, EvidenceFrame] = OrderedDict()
        self._pending: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        self._seen_receipts: OrderedDict[tuple, None] = OrderedDict()
        self._events: deque[dict[str, Any]] = deque(maxlen=self.max_events)
        self._bytes = 0
        self._latest_source = -1
        self._last_elapsed: float | None = None
        self._rejections: Counter[str] = Counter()
        self._generation_rejections: Counter[str] = Counter()
        self._accepted_frames = 0

    def _clear_generation(self, generation: tuple[int, int, int]) -> None:
        self._generation = generation
        self._frames.clear()
        self._pending.clear()
        self._seen_receipts.clear()
        self._events.clear()
        self._bytes = 0
        self._latest_source = -1
        self._last_elapsed = None
        self._generation_rejections.clear()

    def _reject(self, reason: str) -> None:
        self._rejections[reason] += 1
        self._generation_rejections[reason] += 1

    def _synchronize(self, stamp: FrameStamp, document_epoch: int) -> bool:
        if (not isinstance(stamp, FrameStamp) or any(type(v) is not int or v < 0 for v in (
                stamp.episode_epoch, stamp.scene_epoch, stamp.frame, document_epoch))):
            return False
        generation = stamp.episode_epoch, stamp.scene_epoch, document_epoch
        if self._generation is None or self._generation[0] != stamp.episode_epoch:
            self.reset()
        if generation != self._generation:
            self._clear_generation(generation)
        return True

    def _trim(self, frame: int) -> None:
        while self._frames and (
            len(self._frames) > self.max_frames or self._bytes > self.max_bytes
            or frame - next(iter(self._frames)) > self.ttl_frames
        ):
            _, removed = self._frames.popitem(last=False)
            self._bytes -= len(removed.image_jpeg)
        self._events = deque((event for event in self._events
                              if event["before_frame"] in self._frames and event["after_frame"] in self._frames
                              and frame <= event["expires_at_frame"]), maxlen=self.max_events)
        for key, receipt in tuple(self._pending.items()):
            if receipt["source_frame"] not in self._frames or frame - receipt["source_frame"] > self.ttl_frames:
                del self._pending[key]
                self._reject("missing_or_expired_before_frame")

    def _note_receipt(self, receipt: Any, stamp: FrameStamp) -> None:
        if not isinstance(receipt, Mapping) or receipt.get("has_receipt") is not True:
            return
        if (receipt.get("matched") is not True or receipt.get("ok") is not True
                or receipt.get("dropped") or receipt.get("notice")):
            return
        source, target, received, decision = (receipt.get(field) for field in (
            "source_frame", "target_frame", "received_frame", "matched_decision_id"))
        tool = receipt.get("matched_tool")
        if (tool not in _TOOLS or receipt.get("tool") != tool
                or any(type(v) is not int for v in (source, target, received, decision))
                or not 0 <= source <= received < target <= stamp.frame or decision < 0):
            return
        key = decision, source, target, received, tool
        if key in self._seen_receipts:
            return
        self._seen_receipts[key] = None
        while len(self._seen_receipts) > 64:
            self._seen_receipts.popitem(last=False)
        if source not in self._frames:
            self._reject("missing_or_expired_before_frame")
            return
        self._pending[key] = {
            "dispatch_id": decision, "receipt_id": f"{self._generation}:{decision}:{source}:{target}",
            "tool": tool, "source_frame": source, "effective_frame": target, "received_frame": received,
            "replaced_prior_program": bool(receipt.get("replaced")),
        }
        while len(self._pending) > self.max_events:
            self._pending.popitem(last=False)
            self._reject("pending_capacity")

    def _segments(self, ledger: Any, before: int, after: int, document_epoch: int) -> list[dict] | None:
        rows: list[dict] = []
        for frame in range(before + 1, after + 1):
            state = ledger.pre_input(frame, epoch=document_epoch)
            if (state.epoch != document_epoch or not state.keys_known or not state.buttons_known
                    or not state.pointer_known):
                self._reject("unknown_actual_input")
                return None
            if (len(state.keys) > 16 or len(state.buttons) > 8
                    or any(type(key) is not str or len(key) > 64 for key in (*state.keys, *state.buttons))
                    or state.provenance not in {"program", "held", "reconstructed"}
                    or state.pointer is not None and (
                        not isinstance(state.pointer, (tuple, list)) or len(state.pointer) != 2
                        or any(type(value) is not int or abs(value) > 1_000_000 for value in state.pointer))):
                self._reject("invalid_actual_input")
                return None
            current = {"keys": list(state.keys), "buttons": list(state.buttons),
                       "pointer": list(state.pointer) if state.pointer is not None else None,
                       "provenance": state.provenance}
            if rows and all(rows[-1][key] == value for key, value in current.items()):
                rows[-1]["end_frame_inclusive"] = frame
            else:
                if len(rows) == self.max_segments:
                    self._reject("input_segment_capacity")
                    return None
                rows.append({"start_frame_exclusive": frame - 1, "end_frame_inclusive": frame, **current})
        return rows

    def observe(
        self, view: FrameView, image_jpeg: bytes | None, ledger: Any, *,
        document_epoch: int, elapsed_s: float | None,
    ) -> None:
        stamp = view.stamp
        if (getattr(ledger, "episode_epoch", None) != stamp.episode_epoch
                or getattr(ledger, "epoch", None) != document_epoch):
            return
        if not self._synchronize(stamp, document_epoch):
            return
        self._trim(stamp.frame)
        # Receipts are separate from image freshness, including on repeated packets.
        self._note_receipt(getattr(ledger, "last_receipt", None), stamp)
        freshness = view.input_state.get("observation_freshness", {})
        elapsed = finite_number(elapsed_s)
        if (not isinstance(freshness, Mapping) or freshness.get("source_advanced") is not True
                or type(freshness.get("picture_source_frame")) is not int
                or type(freshness.get("observed_frame")) is not int
                or freshness.get("picture_source_frame") != stamp.frame
                or freshness.get("observed_frame") != stamp.frame
                or stamp.frame <= self._latest_source):
            return
        if (elapsed is None or elapsed < 0 or self._last_elapsed is not None and elapsed <= self._last_elapsed
                or type(image_jpeg) is not bytes or not image_jpeg.startswith(b"\xff\xd8")
                or not image_jpeg.endswith(b"\xff\xd9") or len(image_jpeg) > self.max_bytes
                or len(view.viewport) != 2 or any(type(v) is not int or not 1 <= v <= 8192 for v in view.viewport)):
            self._reject("invalid_or_oversized_frame")
            return
        frame = EvidenceFrame(image_jpeg, "current", stamp, elapsed, view.viewport, document_epoch)
        self._frames[stamp.frame] = frame
        self._bytes += len(image_jpeg)
        self._latest_source, self._last_elapsed = stamp.frame, elapsed
        self._accepted_frames += 1
        self._trim(stamp.frame)
        # A receipt delivered at its source frame is invalid; valid receipts usually
        # arrive at the effective boundary, whose image is still pre-input.
        for key, receipt in tuple(self._pending.items()):
            if stamp.frame <= receipt["effective_frame"]:
                continue
            before = self._frames.get(receipt["source_frame"])
            if before is None:
                continue
            segments = self._segments(ledger, before.stamp.frame, stamp.frame, document_epoch)
            del self._pending[key]
            if segments is None:
                continue
            self._events.append({
                **receipt, "event_id": f"exposure:{receipt['receipt_id']}:{stamp.frame}",
                "episode_epoch": stamp.episode_epoch, "scene_epoch": stamp.scene_epoch,
                "document_epoch": document_epoch, "before_frame": before.stamp.frame,
                "after_frame": stamp.frame, "before_timestamp_s": before.source_timestamp_s,
                "after_timestamp_s": elapsed, "actual_input_segments": segments,
                "input_interval_semantics": "pre_input_on_(start_frame_exclusive,end_frame_inclusive]",
                "expires_at_frame": before.stamp.frame + self.ttl_frames,
                "exposure_verified": True, "effect_verified": False,
            })

    def build(self, stamp: FrameStamp, *, document_epoch: int) -> EventEvidenceBundle:
        # Reading an old result must never reset the cache to its old generation.
        if self._generation != (stamp.episode_epoch, stamp.scene_epoch, document_epoch):
            return EventEvidenceBundle()
        self._trim(stamp.frame)
        current = self._frames.get(stamp.frame)
        if current is None:
            return EventEvidenceBundle(rejected_pairs=dict(self._generation_rejections))
        frames = [current]
        event = next((row for row in reversed(self._events) if row["after_frame"] <= stamp.frame), None)
        if event is not None:
            for role, key in (("before_action", "before_frame"), ("after_action", "after_frame")):
                stored = self._frames[event[key]]
                if any(item.stamp == stored.stamp for item in frames):
                    continue
                frames.append(EvidenceFrame(stored.image_jpeg, role, stored.stamp, stored.source_timestamp_s,
                                            stored.viewport, stored.document_epoch))
        return EventEvidenceBundle(tuple(frames), event, dict(self._generation_rejections))

    def stats(self) -> dict[str, Any]:
        return {"retained_frames": len(self._frames), "retained_bytes": self._bytes,
                "retained_events": len(self._events), "pending_receipts": len(self._pending),
                "accepted_frames": self._accepted_frames, "rejected_pairs": dict(self._rejections)}
