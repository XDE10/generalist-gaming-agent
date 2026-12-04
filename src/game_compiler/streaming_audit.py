"""Bounded streaming-readiness audit that never returns an executable object.

A complete first step inside an unfinished JSON root is only a candidate.
``first_valid_block_ms`` requires the complete root, strict schema and request
identity, and current host witnesses. Even then the worker and actuator must do
their ordinary live-epoch and execution checks; this module dispatches nothing.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
import math
import re
from time import perf_counter as _perf_counter
from typing import Any

from .contracts import CompileRequest, FrameStamp, finite_number
from .dsl import DSLValidationError, _parse_step, parse_validate
from .evidence import current_record, verified_control


AUDIT_ENVELOPE_SCHEMA = "ggc_primitive_audit_v1"
_LOCAL_SKILLS = frozenset({"observe", "activate_target", "reactive_move", "grid_step"})
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z")
_HEX = frozenset("0123456789abcdefABCDEF")
_UNSET = object()


class _Incomplete(Exception):
    pass


class _Invalid(ValueError):
    pass


class _PrefixReader:
    """Small strict JSON prefix reader; incomplete syntax is never repaired."""

    def __init__(self, text: str, closed_object):
        self.text, self.pos, self.closed_object = text, 0, closed_object
        self.nodes = 0

    def space(self):
        while self.pos < len(self.text) and self.text[self.pos] in " \t\r\n":
            self.pos += 1

    def take(self, expected: str):
        self.space()
        if self.pos == len(self.text):
            raise _Incomplete
        if self.text[self.pos] != expected:
            raise _Invalid("json_syntax")
        self.pos += 1

    def string(self) -> str:
        self.take('"')
        start = self.pos - 1
        while self.pos < len(self.text):
            char = self.text[self.pos]
            self.pos += 1
            if char == '"':
                value = json.loads(self.text[start:self.pos])
                value.encode("utf-8", errors="strict")
                return value
            if ord(char) < 32:
                raise _Invalid("json_control_character")
            if char == "\\":
                if self.pos == len(self.text):
                    raise _Incomplete
                escape = self.text[self.pos]
                self.pos += 1
                if escape == "u":
                    part = self.text[self.pos:self.pos + 4]
                    if any(value not in _HEX for value in part):
                        raise _Invalid("json_unicode_escape")
                    if len(part) < 4:
                        raise _Incomplete
                    self.pos += 4
                elif escape not in '\\"/bfnrt':
                    raise _Invalid("json_escape")
        raise _Incomplete

    def value(self, path: tuple = (), depth: int = 0):
        if depth > 24:
            raise _Invalid("json_depth_limit")
        self.nodes += 1
        if self.nodes > 1024:
            raise _Invalid("json_node_limit")
        self.space()
        if self.pos == len(self.text):
            raise _Incomplete
        char = self.text[self.pos]
        if char == "{":
            self.pos += 1
            obj = {}
            self.space()
            if self.pos == len(self.text):
                raise _Incomplete
            if self.text[self.pos] != "}":
                while True:
                    key = self.string()
                    if key in obj:
                        raise _Invalid("duplicate_json_key")
                    self.take(":")
                    obj[key] = self.value((*path, key), depth + 1)
                    self.space()
                    if self.pos == len(self.text):
                        raise _Incomplete
                    if self.text[self.pos] == "}":
                        break
                    self.take(",")
            self.pos += 1
            self.closed_object(path, obj)
            return obj
        if char == "[":
            self.pos += 1
            items = []
            self.space()
            if self.pos == len(self.text):
                raise _Incomplete
            if self.text[self.pos] != "]":
                while True:
                    items.append(self.value((*path, len(items)), depth + 1))
                    self.space()
                    if self.pos == len(self.text):
                        raise _Incomplete
                    if self.text[self.pos] == "]":
                        break
                    self.take(",")
            self.pos += 1
            return items
        if char == '"':
            return self.string()
        for token, value in (("true", True), ("false", False), ("null", None)):
            if self.text.startswith(token, self.pos):
                self.pos += len(token)
                return value
            if token.startswith(self.text[self.pos:]):
                raise _Incomplete
        if char in "-0123456789":
            start = self.pos
            while self.pos < len(self.text) and self.text[self.pos] not in " \t\r\n,]}":
                self.pos += 1
            token = self.text[start:self.pos]
            if _NUMBER.fullmatch(token) is None:
                if self.pos == len(self.text):
                    raise _Incomplete
                raise _Invalid("json_number")
            value = json.loads(token)
            if type(value) is float and not math.isfinite(value):
                raise _Invalid("json_nonfinite_number")
            return value
        raise _Invalid("json_syntax")

    def read(self) -> dict:
        self.space()
        if self.pos == len(self.text):
            raise _Incomplete
        if self.text[self.pos] != "{":
            raise _Invalid("json_root_must_be_object")
        result = self.value()
        self.space()
        if self.pos != len(self.text):
            raise _Invalid("trailing_json_data")
        return result


class EarlyBlockAudit:
    """Measure parser readiness within one trusted request; never return actions."""

    def __init__(self, request: CompileRequest, started_mono_s: float, *, max_bytes: int = 16384,
                 clock=None):
        if not isinstance(request, CompileRequest) or finite_number(started_mono_s) is None:
            raise ValueError("Audit requires a trusted request and finite monotonic origin")
        if type(max_bytes) is not int or not 256 <= max_bytes <= 16384:
            raise ValueError("Audit byte bound must be within 256..16384")
        if clock is not None and not callable(clock):
            raise TypeError("Audit processing clock must be callable")
        self.request, self.started_mono_s, self.max_bytes = request, float(started_mono_s), max_bytes
        self._clock = _perf_counter if clock is None else clock
        self._text = ""
        self._bytes = self._chunks = 0
        self._last_received = self.started_mono_s
        self._candidate_ms = self._valid_ms = None
        self._root_complete = False
        self._status, self._reason = "pending", None
        self._errors = 0
        self._parser_ms = 0.

    def _reject(self, reason: str):
        if self._status != "invalid":
            self._errors += 1
        self._status, self._reason, self._valid_ms = "invalid", reason[:96], None

    def _identity(self, *, request_id=_UNSET, request_kind=_UNSET, stamp=_UNSET, document_epoch=_UNSET) -> bool:
        request = self.request
        if ((request_id is not _UNSET and (type(request_id) is not str or request_id != request.request_id))
                or (request_kind is not _UNSET and (type(request_kind) is not str or request_kind != request.request_kind))
                or (stamp is not _UNSET and (not isinstance(stamp, FrameStamp) or stamp != request.stamp
                    or any(type(value) is not int for value in (stamp.episode_epoch, stamp.scene_epoch, stamp.frame))))
                or (document_epoch is not _UNSET and (type(document_epoch) is not int or document_epoch != request.document_epoch))):
            self._reject("request_identity_or_generation_mismatch")
            return False
        return True

    def _target(self, handle: str) -> Mapping[str, Any] | None:
        request, stamp = self.request, self.request.stamp
        for target in request.targets[:32]:
            if not isinstance(target, Mapping) or target.get("handle_id") != handle:
                continue
            if (any(type(target.get(name)) is not int or target[name] != expected for name, expected in (
                    ("episode_epoch", stamp.episode_epoch), ("scene_epoch", stamp.scene_epoch), ("source_frame", stamp.frame)))
                    or target.get("visible") is not True or type(target.get("expires_at_frame")) is not int
                    or target["expires_at_frame"] < stamp.frame + 4
                    or finite_number(target.get("conf")) is None or not .6 <= target["conf"] <= 1):
                continue
            coordinates = [finite_number(target.get(name)) for name in ("cx", "cy", "w", "h")]
            if (any(value is None for value in coordinates) or not all(0 <= value <= 1 for value in coordinates)
                    or not all(value > 0 for value in coordinates[2:])):
                continue
            return target
        return None

    def _primitive_valid(self, raw: Any) -> bool:
        if not isinstance(raw, dict) or not {"op", "skill_id", "max_frames"} <= raw.keys():
            return False
        request, stamp = self.request, self.request.stamp
        allowed = set(request.allowed_skills) & _LOCAL_SKILLS
        targets = frozenset(target.get("handle_id") for target in request.targets[:32]
                            if isinstance(target, Mapping) and isinstance(target.get("handle_id"), str))
        try:
            step = _parse_step(raw, 0, allowed, targets)
        except (DSLValidationError, TypeError, ValueError):
            return False
        if step.op != "call_skill" or step.max_frames > 4:
            return False
        if step.skill_id == "observe":
            return True
        if step.skill_id == "activate_target":
            hover = current_record(request.evidence.get("hover_evidence"), "hover_evidence", stamp,
                                   through_frame=stamp.frame + 4)
            return self._target(step.target_handle) is not None and hover.get("target_handle") == step.target_handle
        if request.facts.get("gameplay_confirmed") != "TRUE":
            return False
        if step.skill_id == "grid_step":
            direction = step.args.get("direction")
            return (bool(current_record(request.evidence.get("grid_evidence"), "grid_evidence", stamp,
                                        through_frame=stamp.frame + 4))
                    and verified_control(request.evidence, stamp, "move_" + str(direction),
                                         through_frame=stamp.frame + 4) is not None)
        keys = {key for role in ("move_left", "move_right", "move_up", "move_down")
                if (key := verified_control(request.evidence, stamp, role, through_frame=stamp.frame + 4))}
        return bool(keys) and (step.args.get("key_hint") is None or step.args["key_hint"] in keys)

    def _envelope_identity(self, root: dict) -> bool:
        if set(root) != {"schema_version", "request_id", "request_kind", "stamp", "document_epoch", "primitive"}:
            return False
        stamp = root.get("stamp")
        if (not isinstance(stamp, dict) or set(stamp) != {"episode_epoch", "scene_epoch", "frame"}
                or any(type(value) is not int or value < 0 for value in stamp.values())
                or type(root.get("request_id")) is not str or type(root.get("request_kind")) is not str
                or type(root.get("document_epoch")) is not int):
            return False
        return self._identity(request_id=root.get("request_id"), request_kind=root.get("request_kind"),
                              stamp=FrameStamp(**stamp), document_epoch=root["document_epoch"])

    def feed(self, fragment: str, received_mono_s: float, **identity) -> None:
        if self._status == "invalid":
            return
        parse_started = finite_number(self._clock())

        def processing_ms():
            now = finite_number(self._clock())
            if parse_started is None or now is None or now < parse_started:
                raise _Invalid("invalid_processing_clock")
            return (now - parse_started) * 1000

        try:
            if not self._identity(**identity):
                return
            received = finite_number(received_mono_s)
            if type(fragment) is not str or received is None or received < self._last_received:
                self._reject("invalid_fragment_or_clock")
                return
            size = len(fragment.encode("utf-8", errors="strict"))
            self._chunks += 1
            if self._chunks > 2048:
                self._reject("stream_chunk_limit")
                return
            if self._bytes + size > self.max_bytes:
                self._reject("json_size_limit")
                return
            self._last_received, self._bytes = received, self._bytes + size
            self._text += fragment
            delta_ms = (received - self.started_mono_s) * 1000

            def closed(path, value):
                if path in (("primary", "steps", 0), ("primitive",)) and self._primitive_valid(value):
                    if self._candidate_ms is None:
                        self._candidate_ms = delta_ms + processing_ms()

            try:
                root = _PrefixReader(self._text, closed).read()
            except _Incomplete:
                return
            self._root_complete = True
            schema = root.get("schema_version")
            if schema == "ggc_dsl_v1":
                parse_validate(self._text, self.request.allowed_skills, issued_stamp=self.request.stamp,
                               allowed_targets=[target.get("handle_id") for target in self.request.targets
                                                if isinstance(target, Mapping)])
                raw = root.get("primary", {}).get("steps", [None])[0]
                valid = self._primitive_valid(raw)
            elif schema == AUDIT_ENVELOPE_SCHEMA:
                valid = self._envelope_identity(root) and self._primitive_valid(root.get("primitive"))
            else:
                self._status, self._reason, self._valid_ms = "not_applicable", "output_schema_has_no_short_primitive", None
                return
            if not valid:
                self._reject("primitive_schema_identity_or_witness_rejected")
            else:
                self._status, self._reason = "valid_root_audit_only", None
                self._valid_ms = delta_ms + processing_ms() if self._valid_ms is None else self._valid_ms
        except (ValueError, TypeError, KeyError, IndexError, RecursionError, UnicodeError) as exc:
            self._reject(str(exc) if isinstance(exc, _Invalid) else "strict_schema_or_parser_rejected")
        finally:
            try:
                self._parser_ms += processing_ms()
            except (ValueError, TypeError):
                self._reject("invalid_processing_clock")

    def finish(self, **identity) -> dict[str, Any]:
        try:
            self._identity(**identity)
        except (ValueError, TypeError):
            self._reject("request_identity_or_generation_mismatch")
        if self._status == "pending":
            self._reject("truncated_json_root")
        return {"schema": "ggc_early_block_audit_v1", "audit_only": True, "actuator_dispatch_count": 0,
                "status": self._status, "reason": self._reason, "root_complete": self._root_complete,
                "candidate_ms": self._candidate_ms, "first_valid_block_ms": self._valid_ms,
                "candidate_to_valid_ms": (self._valid_ms - self._candidate_ms)
                if self._valid_ms is not None and self._candidate_ms is not None else None,
                "chunks": self._chunks, "retained_bytes": self._bytes, "max_bytes": self.max_bytes,
                "parser_errors": self._errors, "parser_work_ms": self._parser_ms,
                "timing_source": "chunk_received_plus_measured_parser_and_validation_time",
                "readiness_scope": "complete_schema_and_request_witnesses_not_control_effect_or_early_execution",
                "identity_scope": "bound_request_snapshot; host_worker_live_epoch_and_guards_still_required"}
