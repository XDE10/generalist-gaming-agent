"""Extend the existing G4 decision trace; no scheduler, policy, file writer or HTTP client.

Use begin_observation(obs) immediately before agent.step and extend_row(existing_row)
after the existing runner has assembled its action/receipt row. Install once on the
inner QwenAgent, normally agent.gemma. Missing attribution fields remain null.
Snapshot sinks are optional and must be supplied by the existing runner.
"""
from __future__ import annotations
import functools
import hashlib
import json
import re
import time
from collections import deque


def _copy(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_copy(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _copy(v) for k, v in value.items()}
    return {"unserialized_type": type(value).__name__}


def _fields(raw):
    matches = list(re.finditer(r"(?im)^[ \t*#]*(SCREEN|SCORE|LEARNED|PLAN|ACT|NEXT|CODE)[ \t*]*:[ \t]*", raw))
    return {m.group(1).upper(): raw[m.end():matches[i+1].start() if i+1<len(matches) else len(raw)].rstrip()
            for i, m in enumerate(matches)}


class CoachTraceExtension:
    """Read-only observation of a pinned QwenAgent instance, fail-open to policy."""

    def __init__(self, qwen, source_sha, *, evidence_state="开发对照", snapshot_sink=None, max_events=256):
        if not re.fullmatch(r"[0-9a-f]{40}", source_sha):
            raise ValueError("source_sha must be the exact 40-character evaluated Git SHA")
        self.qwen = qwen
        self.source_sha = source_sha
        self.evidence_state = evidence_state
        self.snapshot_sink = snapshot_sink
        self.events = deque(maxlen=max_events)
        self.lost_events = 0
        self.audit_errors = []
        self.episode = 0
        self.request_seq = 0
        self.event_seq = 0
        self.requests = {}
        self.applying = None
        self.context = {}
        self.obs_image = None
        self.audit_overhead_ms = 0.0
        self.originals = {}
        self._install()

    def _safe(self, fn, *args):
        started = time.perf_counter()
        try:
            return fn(*args)
        except Exception as exc:
            self.audit_errors.append(type(exc).__name__)
            self.audit_errors = self.audit_errors[-8:]
            return None
        finally:
            self.audit_overhead_ms += (time.perf_counter() - started) * 1000

    def _emit(self, kind, payload):
        if len(self.events) == self.events.maxlen:
            self.lost_events += 1
        self.event_seq += 1
        self.events.append(dict(event_seq=self.event_seq, kind=kind, captured_at_perf=time.perf_counter(),
                                source_sha=self.source_sha, audit_episode=self.episode,
                                evidence_state=self.evidence_state, **payload))

    def _controller(self):
        c = getattr(self.qwen, "ctl", None)
        if c is None:
            return {"present": False, "note": _copy(getattr(self.qwen, "ctl_note", None))}
        src = getattr(c, "src", None)
        return dict(present=True, source_sha256=hashlib.sha256(src.encode()).hexdigest() if isinstance(src,str) else None,
                    on=_copy(getattr(c,"on",None)), calls=_copy(getattr(c,"n",None)),
                    errors=_copy(getattr(c,"errors",None)), error=_copy(getattr(c,"err",None)),
                    stopped=_copy(getattr(c,"stopped",None)), last=_copy(getattr(c,"last",None)),
                    renewed=_copy(getattr(c,"renewed",None)), note=_copy(getattr(self.qwen,"ctl_note",None)))

    def _position(self):
        return dict(**self.context, crop_box=_copy(getattr(self.qwen,"fbox",None)))

    def begin_observation(self, obs):
        """The caller must include this measured audit overhead in total wall time."""
        def collect():
            image = getattr(obs, "image", None)
            self.obs_image = bytes(image) if isinstance(image,(bytes,bytearray,memoryview)) else None
            self.context = dict(frame=_copy(getattr(obs,"frame",None)),
                                elapsed_s=_copy(getattr(obs,"elapsed_s",None)),
                                scene_epoch=_copy(getattr(obs,"scene_epoch",None)),
                                document_id=_copy(getattr(obs,"document_id",None)),
                                image_sha256=hashlib.sha256(self.obs_image).hexdigest() if self.obs_image else None)
            self.current_obs = dict(**self.context,
                    last_action=_copy(getattr(obs,"last_action",None)),
                    held=_copy(getattr(obs,"held",None)), program=_copy(getattr(obs,"program",None)),
                    program_left_s=_copy(getattr(obs,"program_left_s",None)))
        self._safe(collect)

    def _request(self, el, request):
        self.request_seq += 1
        rid = f"{self.episode}:{self.request_seq}"
        record = dict(request_id=rid, request_elapsed_s=el, request_created_perf=time.perf_counter(),
                      **self._position())
        self.requests[(self.episode, el)] = record
        if len(self.requests)>64:
            self.requests.pop(next(iter(self.requests)))
        prompt = request[2] if isinstance(request,(tuple,list)) and len(request)>2 else None
        images = request[1] if isinstance(request,(tuple,list)) and len(request)>1 else []
        record["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest() if isinstance(prompt,str) else None
        record["coach_images"] = []
        for i, im in enumerate(images):
            raw = im.tobytes()
            meta = dict(index=i, size=list(im.size), mode=im.mode, pixels_sha256=hashlib.sha256(raw).hexdigest())
            record["coach_images"].append(meta)
            if self.snapshot_sink:
                self.snapshot_sink(f"coach-{rid}-{i}", raw, dict(**meta, encoding="raw-pixels"))
        if self.snapshot_sink and self.obs_image:
            self.snapshot_sink(f"observation-{rid}", self.obs_image, dict(**self.context, encoding="observation-image"))
        self._emit("coach_request", record)

    def _wrap(self, name, wrapper):
        original = getattr(self.qwen, name, None)
        if not callable(original):
            return
        self.originals[name] = original
        setattr(self.qwen, name, functools.wraps(original)(wrapper(original)))

    def _install(self):
        def plan(original):
            def wrapped(info, el, refused):
                request = original(info, el, refused)
                self._safe(self._request, el, request)
                return request
            return wrapped
        self._wrap("_plan_request", plan)

        def advice(original):
            def wrapped(raw, el):
                previous = self.applying
                self.applying = self.requests.get((self.episode,el))
                def before():
                    self._emit("coach_reply_applied", dict(request=_copy(self.applying), position=self._position(),
                              raw_response=raw, fields=_fields(raw),
                              response_sha256=hashlib.sha256(raw.encode()).hexdigest()))
                self._safe(before)
                try:
                    return original(raw, el)
                finally:
                    self.applying = previous
            return wrapped
        self._wrap("_read_advice", advice)

        def lifecycle(name):
            def decorate(original):
                def wrapped(*args, **kwargs):
                    before = self._safe(self._controller)
                    prior = list(getattr(self.qwen, "ctl_events", ()))
                    exception_name = None
                    try:
                        return original(*args, **kwargs)
                    except BaseException as exc:
                        exception_name = type(exc).__name__
                        raise
                    finally:
                        def record():
                            after_events = list(getattr(self.qwen,"ctl_events",()))
                            prefix_matches = after_events[:len(prior)] == prior
                            new_events = after_events[len(prior):] if prefix_matches else after_events
                            self._emit("controller_lifecycle", dict(method=name,
                                    request_id=self.applying.get("request_id") if self.applying else None,
                                    position=self._position(), before=before, after=self._controller(),
                                    events=_copy(new_events), event_list_reset=not prefix_matches,
                                    uncaught_exception=exception_name))
                        self._safe(record)
                return wrapped
            return decorate
        self._wrap("_ctl_advice", lifecycle("_ctl_advice"))
        self._wrap("_ctl_step", lifecycle("_ctl_step"))

        def reset(original):
            def wrapped(*args, **kwargs):
                result = original(*args, **kwargs)
                self.episode += 1
                self.requests.clear()
                self.applying = None
                self._safe(self._emit, "new_game", {"position":self._position()})
                return result
            return wrapped
        self._wrap("_new_game", reset)

    def extend_row(self, row):
        """Mutate only the runner's existing trace row, never observations/actions."""
        def extend():
            row["audit_extension"] = dict(schema_version=1, source_sha=self.source_sha,
                    evidence_state=self.evidence_state, observation=_copy(getattr(self,"current_obs",{})),
                    crop_box=_copy(getattr(self.qwen,"fbox",None)),
                    controller=self._controller(), events=list(self.events),
                    lost_events=self.lost_events, audit_errors=list(self.audit_errors),
                    audit_overhead_ms=self.audit_overhead_ms,
                    visual_response=None, attributable_action_effect="INSUFFICIENT_EVIDENCE",
                    noop_background_baseline=None,
                    attribution_note="Raw collection only; no NO_EFFECT inference or score attribution.")
            self.events.clear()
            self.audit_overhead_ms = 0.0
        self._safe(extend)
        return row

    def close(self):
        for name, original in self.originals.items():
            setattr(self.qwen, name, original)
        self.originals.clear()
