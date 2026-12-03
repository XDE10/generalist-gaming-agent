"""Offline streaming fixtures, including loopback HTTP; no model or actuator."""
from contextlib import contextmanager
from dataclasses import asdict, replace
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import threading
import unittest
from unittest.mock import patch

from src.game_compiler.contracts import CompileRequest, FrameStamp
from src.game_compiler.evidence import evidence_record
from src.game_compiler.streaming_audit import AUDIT_ENVELOPE_SCHEMA, EarlyBlockAudit
from src.game_compiler import vllm_backend as vb


def request(**overrides):
    values = dict(request_id="compile:current", stamp=FrameStamp(1, 2, 4), document_epoch=3,
                  brief_description="", brief_controls="", viewport=(64, 48),
                  facts={"gameplay_confirmed": "TRUE"}, targets=(), recent_progress=(),
                  allowed_skills=("observe", "reactive_move", "activate_target", "grid_step"))
    return CompileRequest(**{**values, **overrides})


def primitive(skill="observe", frames=4, **fields):
    return {"op": "call_skill", "skill_id": skill, "max_frames": frames, **fields}


def plan(step=None, goal="Observe the current frame"):
    return {"schema_version": "ggc_dsl_v1", "ttl_frames": 8, "primary": {
        "option_id": "short_probe", "goal": goal, "steps": [step or primitive()],
        "postconditions": [{"fact": "scene_changed", "expected": "FALSE"}],
    }}


def text(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def split_plan(step=None):
    step = step or primitive()
    prefix = '{"schema_version":"ggc_dsl_v1","ttl_frames":8,"primary":{"option_id":"short_probe","goal":"Observe","steps":['
    tail = '],"postconditions":[{"fact":"scene_changed","expected":"FALSE"}]}}'
    return prefix + text(step), tail


def envelope(req=None, step=None):
    req = req or request()
    return {"schema_version": AUDIT_ENVELOPE_SCHEMA, "request_id": req.request_id,
            "request_kind": req.request_kind, "stamp": asdict(req.stamp), "document_epoch": req.document_epoch,
            "primitive": step or primitive()}


def controls(stamp):
    proof = evidence_record("verified_controls", stamp, {"key": "ArrowRight"}, confidence=.9,
                            provenance=("matched_input", "repeated_visual_response"))
    return evidence_record("verified_controls", stamp, {"controls": {"move_right": proof}}, confidence=.9,
                           provenance=("matched_input", "repeated_visual_response"))


class EarlyBlockParserTests(unittest.TestCase):
    def setUp(self):
        clock = patch("src.game_compiler.streaming_audit._perf_counter", return_value=0.)
        clock.start()
        self.addCleanup(clock.stop)

    def test_candidate_inside_unclosed_root_never_becomes_a_valid_block(self):
        parser = EarlyBlockAudit(request(), 100.)
        prefix, _ = split_plan()
        self.assertIsNone(parser.feed(prefix, 100.02))
        report = parser.finish()
        self.assertAlmostEqual(report["candidate_ms"], 20.)
        self.assertIsNone(report["first_valid_block_ms"])
        self.assertEqual(report["reason"], "truncated_json_root")
        self.assertEqual(report["actuator_dispatch_count"], 0)
        self.assertFalse({"primitive", "action", "plan", "args"} & report.keys())

    def test_complete_root_measures_candidate_and_full_validation_separately(self):
        parser = EarlyBlockAudit(request(), 100.)
        prefix, tail = split_plan()
        parser.feed(prefix, 100.02)
        parser.feed(tail, 100.07)
        report = parser.finish()
        self.assertEqual(report["status"], "valid_root_audit_only")
        self.assertAlmostEqual(report["candidate_ms"], 20.)
        self.assertAlmostEqual(report["first_valid_block_ms"], 70.)
        self.assertAlmostEqual(report["candidate_to_valid_ms"], 50.)
        self.assertTrue(report["audit_only"])

    def test_fragmented_strings_escapes_and_braces_use_real_json_structure(self):
        raw = text(plan(goal='Observe { braces }, "quoted" text and \\ slash'))
        parser = EarlyBlockAudit(request(), 10.)
        for index, char in enumerate(raw):
            parser.feed(char, 10. + (index + 1) / 1000)
        report = parser.finish()
        self.assertEqual(report["status"], "valid_root_audit_only")
        self.assertEqual(report["retained_bytes"], len(raw.encode()))
        self.assertAlmostEqual(report["first_valid_block_ms"], len(raw))

    def test_duplicate_keys_trailing_json_and_invalid_strings_revoke_validity(self):
        raw = text(plan())
        examples = (raw.replace('"max_frames":4', '"max_frames":4,"max_frames":1'),
                    raw[:-1] + ',"primary":{}}', raw + '{}', raw.replace("Observe", "Bad\\q"),
                    raw.replace('"ttl_frames":8', '"ttl_frames":NaN'))
        for candidate in examples:
            with self.subTest(candidate=candidate):
                parser = EarlyBlockAudit(request(), 1.)
                parser.feed(candidate, 1.2)
                report = parser.finish()
                self.assertEqual(report["status"], "invalid")
                self.assertIsNone(report["first_valid_block_ms"])
        parser = EarlyBlockAudit(request(), 1.)
        parser.feed(raw, 1.1)
        parser.feed("garbage", 1.2)
        self.assertIsNone(parser.finish()["first_valid_block_ms"])

    def test_envelope_requires_exact_identity_and_rechecks_late_scene(self):
        for change in ({"request_id": "compile:old"}, {"request_kind": "actor"}, {"document_epoch": 2},
                       {"request_id": None}, {"request_kind": None}, {"document_epoch": True},
                       {"stamp": {"episode_epoch": 1, "scene_epoch": 1, "frame": 4}},
                       {"stamp": {"episode_epoch": True, "scene_epoch": 2, "frame": 4}}):
            with self.subTest(change=change):
                parser = EarlyBlockAudit(request(), 1.)
                parser.feed(text({**envelope(), **change}), 1.1)
                self.assertIsNone(parser.finish()["first_valid_block_ms"])
        parser = EarlyBlockAudit(request(), 1.)
        parser.feed(text(envelope()), 1.1)
        report = parser.finish(stamp=FrameStamp(1, 3, 4))
        self.assertEqual(report["status"], "invalid")
        self.assertIsNone(report["first_valid_block_ms"])

    def test_transport_identity_is_required_to_match_when_provided(self):
        for identity in ({"request_id": "compile:previous"}, {"request_id": None}, {"request_kind": None},
                         {"stamp": None}, {"document_epoch": None}):
            with self.subTest(identity=identity):
                parser = EarlyBlockAudit(request(), 1.)
                parser.feed(text(plan()), 1.1, **identity)
                self.assertEqual(parser.finish()["reason"], "request_identity_or_generation_mismatch")

    def test_readiness_includes_measured_parser_and_validation_work(self):
        clock = iter((1., 1.002, 1.005, 1.006))
        parser = EarlyBlockAudit(request(), 100., clock=lambda: next(clock))
        parser.feed(text(plan()), 100.1)
        report = parser.finish()
        self.assertAlmostEqual(report["candidate_ms"], 102.)
        self.assertAlmostEqual(report["first_valid_block_ms"], 105.)
        self.assertAlmostEqual(report["candidate_to_valid_ms"], 3.)
        self.assertAlmostEqual(report["parser_work_ms"], 6.)

    def test_short_horizon_local_whitelist_and_current_control_witness(self):
        for step in (primitive(frames=5), primitive("unregistered_skill"),
                     primitive("reactive_move", args={"key_hint": "ArrowLeft"})):
            with self.subTest(step=step):
                parser = EarlyBlockAudit(request(), 1.)
                parser.feed(text(plan(step)), 1.1)
                self.assertIsNone(parser.finish()["first_valid_block_ms"])
        current = request(evidence={"verified_controls": controls(FrameStamp(1, 2, 4))})
        step = primitive("reactive_move", args={"key_hint": "ArrowRight", "max_commit_frames": 4})
        parser = EarlyBlockAudit(current, 1.)
        parser.feed(text(plan(step)), 1.1)
        self.assertEqual(parser.finish()["status"], "valid_root_audit_only")
        stale = request(evidence={"verified_controls": controls(FrameStamp(1, 1, 4))})
        parser = EarlyBlockAudit(stale, 1.)
        parser.feed(text(plan(step)), 1.1)
        self.assertIsNone(parser.finish()["first_valid_block_ms"])

    def test_target_and_pointer_witness_must_both_be_current(self):
        target = {"handle_id": "button_0", "episode_epoch": 1, "scene_epoch": 2, "source_frame": 4,
                  "expires_at_frame": 8, "visible": True, "conf": .9, "cx": .4, "cy": .5, "w": .1, "h": .1}
        hover = evidence_record("hover_evidence", FrameStamp(1, 2, 4), {"target_handle": "button_0"},
                                confidence=.9, provenance=("visible_target", "known_pointer"))
        step = primitive("activate_target", target_handle="button_0")
        current = request(targets=(target,), evidence={"hover_evidence": hover})
        for candidate, ready in ((current, True), (replace(current, evidence={}), False),
                                 (replace(current, targets=({**target, "source_frame": 0},)), False)):
            parser = EarlyBlockAudit(candidate, 1.)
            parser.feed(text(plan(step)), 1.1)
            self.assertEqual(parser.finish()["first_valid_block_ms"] is not None, ready)

    def test_whole_root_schema_can_reject_a_previously_valid_candidate(self):
        prefix, tail = split_plan()
        parser = EarlyBlockAudit(request(), 1.)
        parser.feed(prefix, 1.1)
        parser.feed(tail[:-1] + ',"unregistered_root_field":true}', 1.2)
        report = parser.finish()
        self.assertIsNotNone(report["candidate_ms"])
        self.assertIsNone(report["first_valid_block_ms"])
        self.assertEqual(report["status"], "invalid")

    def test_policy_v2_is_not_rewritten_to_a_new_output_contract(self):
        parser = EarlyBlockAudit(request(), 1.)
        parser.feed('{"schema_version":"ggc_policy_v2","ttl_frames":600}', 1.1)
        report = parser.finish()
        self.assertEqual(report["status"], "not_applicable")
        self.assertEqual(report["parser_errors"], 0)
        self.assertIsNone(report["first_valid_block_ms"])

    def test_size_depth_chunk_and_nonmonotonic_clock_bounds_fail_closed(self):
        parser = EarlyBlockAudit(request(), 1., max_bytes=256)
        parser.feed("{" + " " * 300, 1.1)
        self.assertEqual(parser.finish()["reason"], "json_size_limit")
        self.assertLessEqual(parser.finish()["retained_bytes"], 256)
        parser = EarlyBlockAudit(request(), 1.)
        parser.feed('{"value":' + '[' * 26, 1.1)
        self.assertEqual(parser.finish()["reason"], "json_depth_limit")
        parser = EarlyBlockAudit(request(), 1.)
        for _ in range(2050):
            parser.feed("", 1.1)
        self.assertEqual(parser.finish()["reason"], "stream_chunk_limit")
        parser = EarlyBlockAudit(request(), 1.)
        parser.feed("{", .9)
        self.assertEqual(parser.finish()["reason"], "invalid_fragment_or_clock")


class _Response(io.BytesIO):
    def __init__(self, body: bytes, content_type: str):
        super().__init__(body)
        self.headers = Message()
        self.headers["Content-Type"] = content_type


@contextmanager
def response(body: bytes, content_type="text/event-stream"):
    with _Response(body, content_type) as stream:
        yield stream


def events(*chunks):
    return b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks) + b"data: [DONE]\n\n"


def chunk(content, **extra):
    return {"model": "fixture-model", "choices": [{"delta": {"content": content}, "finish_reason": None}], **extra}


@contextmanager
def local_server(*, stream=True, reject_stream=False):
    """Exercise the real allowed loopback transport with explicitly fixture output."""
    calls = []
    prefix, tail = split_plan()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            if reject_stream and body.get("stream"):
                encoded, status, content_type = b'{"error":"stream unsupported"}', 400, "application/json"
            elif stream:
                encoded, status, content_type = events(
                    chunk(prefix), chunk(tail), {"usage": {"prompt_tokens": 80, "completion_tokens": 20}},
                ), 200, "text/event-stream"
            else:
                encoded = json.dumps({"model": "fixture-model", "usage": {"prompt_tokens": 80, "completion_tokens": 20},
                                      "choices": [{"message": {"content": prefix + tail}, "finish_reason": "stop"}]}).encode()
                status, content_type = 200, "application/json"
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            for offset in range(0, len(encoded), 37):
                self.wfile.write(encoded[offset:offset + 37])
                self.wfile.flush()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", calls, prefix + tail
        finally:
            server.shutdown()
            thread.join(timeout=2)


class RealLoopbackTransportTests(unittest.TestCase):
    def test_real_sse_and_json_preserve_wire_and_measured_lifecycle(self):
        for stream in (True, False):
            with self.subTest(stream=stream), local_server(stream=stream) as (endpoint, calls, raw), \
                    patch.dict(os.environ, {"GGC_EARLY_BLOCK_AUDIT": "1"}):
                backend = vb.LocalServerVLMCompilerBackend(endpoint, model="fixture-model", timeout=2,
                                                            strict_model_identity=True)
                output = backend.generate([{"role": "user", "content": "fixture request"}], [], audit_request=request())
            self.assertEqual(output.raw, raw)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["max_tokens"], 384)
            self.assertTrue(calls[0]["stream"])
            self.assertEqual(calls[0]["messages"], [{"role": "user", "content": "fixture request"}])
            life, audit = output.telemetry["lifecycle"], output.telemetry["early_block_audit"]
            self.assertGreaterEqual(life["transport_complete_mono_s"], life["http_request_mono_s"])
            if stream:
                self.assertLessEqual(life["http_request_mono_s"], life["first_token_mono_s"])
                self.assertLessEqual(life["first_token_mono_s"], life["last_token_mono_s"])
                self.assertLessEqual(life["last_token_mono_s"], life["transport_complete_mono_s"])
                self.assertGreaterEqual(audit["first_valid_block_ms"],
                                        (life["last_token_mono_s"] - life["http_request_mono_s"]) * 1000)
            else:
                self.assertIsNone(life["first_token_mono_s"])
                self.assertIsNone(life["last_token_mono_s"])
            self.assertEqual(audit["status"], "valid_root_audit_only")
            self.assertEqual(audit["actuator_dispatch_count"], 0)
            self.assertGreaterEqual(audit["first_valid_block_ms"], audit["candidate_ms"])
            self.assertGreater(audit["parser_work_ms"], 0)
            self.assertIsNone(output.telemetry["serving_counters"]["prompt_cached_tokens"])

    def test_real_stream_rejection_retains_existing_json_fallback(self):
        with local_server(stream=False, reject_stream=True) as (endpoint, calls, raw), \
                patch.dict(os.environ, {"GGC_EARLY_BLOCK_AUDIT": "1"}):
            backend = vb.LocalServerVLMCompilerBackend(endpoint, model="fixture-model", timeout=2)
            output = backend.generate([{"role": "user", "content": "fixture"}], [], audit_request=request())
        self.assertEqual(output.raw, raw)
        self.assertEqual([call["stream"] for call in calls], [True, False])
        self.assertNotIn("stream_options", calls[1])
        self.assertEqual(output.telemetry["early_block_audit"]["transport"], "json")
        self.assertEqual(output.telemetry["early_block_audit"]["status"], "valid_root_audit_only")


class ServingMeasurementTests(unittest.TestCase):
    def setUp(self):
        clock = patch("src.game_compiler.streaming_audit._perf_counter", return_value=0.)
        clock.start()
        self.addCleanup(clock.stop)

    def backend(self, *, audit=False, **options):
        with patch.dict(os.environ, {"GGC_EARLY_BLOCK_AUDIT": "1" if audit else "0"}):
            return vb.LocalServerVLMCompilerBackend("http://127.0.0.1:8001", model="fixture-model", **options)

    def complete(self, backend, body, *, content_type="text/event-stream", req=None, clock=None):
        with patch.object(backend, "_open", return_value=response(body, content_type)):
            if clock is None:
                return backend._complete({"model": "fixture-model"}, True, 2., [], audit_request=req)
            with patch.object(vb.time, "perf_counter", side_effect=clock):
                return backend._complete({"model": "fixture-model"}, True, 2., [], audit_request=req)

    def test_lifecycle_keeps_usage_tail_and_does_not_fabricate_server_admission(self):
        body = events(chunk('{"a":'), chunk('1}'), {"usage": {"prompt_tokens": 12, "completion_tokens": 3}})
        output = self.complete(self.backend(), body, clock=[10., 10.1, 10.3, 10.7, 10.9, 11.])
        life = output.telemetry["lifecycle"]
        self.assertEqual(life, {"http_request_mono_s": 10., "first_token_mono_s": 10.1,
                                "last_token_mono_s": 10.3, "transport_complete_mono_s": 11.})
        self.assertNotIn("server_admit_mono_s", life)
        counters = output.telemetry["serving_counters"]
        self.assertAlmostEqual(counters["request_transport_ms"], 1000.)
        self.assertAlmostEqual(counters["ttft_ms"], 100.)
        self.assertAlmostEqual(counters["decode_ms"], 200.)
        self.assertIsNone(counters["prefill_ms"])
        # Preserve old charging semantics; worker request_wall remains the full cost authority.
        self.assertAlmostEqual(output.gpu_seconds, .3)
        self.assertNotIn("early_block_audit", output.telemetry)

    def test_nonstream_response_is_not_a_measured_first_token(self):
        body = json.dumps({"model": "fixture-model", "choices": [{"message": {"content": "{}"},
                                                                  "finish_reason": "stop"}]}).encode()
        output = self.complete(self.backend(), body, content_type="application/json", clock=[1., 1.3, 1.9])
        self.assertIsNone(output.telemetry["lifecycle"]["first_token_mono_s"])
        self.assertIsNone(output.telemetry["lifecycle"]["last_token_mono_s"])
        for key in ("ttft_ms", "decode_ms", "prefill_ms", "prompt_cached_tokens", "prompt_cached_fraction",
                    "cpu_memory_bytes", "gpu_memory_bytes", "offload_stall_ms"):
            self.assertIsNone(output.telemetry["serving_counters"][key], key)

    def test_explicit_reported_aliases_and_nextn_provenance_are_preserved(self):
        backend = self.backend()
        backend.runtime_profile = {"effective": {"speculative_algorithm": "NEXTN"}}
        body = events(chunk("{}", usage={"prompt_tokens": 128, "completion_tokens": 2,
                                         "prompt_tokens_details": {"cached_tokens": 96}}, metrics={
            "prefill_time_ms": 12.5, "time_to_first_token_ms": 20., "generation_time_ms": 5.,
            "queue_time_ms": 7., "cpu_memory_bytes": 1234, "gpu_memory_usage_bytes": 5678,
            "cpu_offload_stall_ms": 2.5,
        }, sglext={"spec_tokens_details": {"spec_num_proposed_drafts": 20, "spec_num_correct_drafts": 15}}))
        counters = self.complete(backend, body).telemetry["serving_counters"]
        self.assertEqual((counters["prompt_cached_tokens"], counters["prompt_cached_fraction"]), (96, .75))
        self.assertEqual((counters["prefill_ms"], counters["cpu_memory_bytes"], counters["gpu_memory_bytes"],
                          counters["offload_stall_ms"]), (12.5, 1234, 5678, 2.5))
        self.assertEqual((counters["nextn_proposed_tokens"], counters["nextn_accepted_tokens"]), (20, 15))
        self.assertEqual(counters["sources"]["prompt_cached_tokens"], "usage.prompt_tokens_details.cached_tokens")
        self.assertEqual(counters["sources"]["gpu_memory_bytes"], "metrics.gpu_memory_usage_bytes")

    def test_unknown_metrics_do_not_become_cache_prefill_or_memory_measurements(self):
        backend = self.backend(engine_metadata={"gpu_memory_bytes": 99999})
        body = events(chunk("{}", usage={"prompt_tokens": 128}, metrics={
            "cache_hit": 100, "num_cached_tokens": 90, "time_to_first_token_ms": 20., "queue_time_ms": 7.,
            "cpu_memory": 10, "gpu_memory": 20, "speculative_decoding": {"num_draft_tokens": 4, "num_accepted_draft_tokens": 3},
        }))
        counters = self.complete(backend, body).telemetry["serving_counters"]
        for key in ("prompt_cached_tokens", "prompt_cached_fraction", "prefill_ms", "cpu_memory_bytes",
                    "gpu_memory_bytes", "offload_stall_ms", "nextn_proposed_tokens", "nextn_accepted_tokens"):
            self.assertIsNone(counters[key], key)
        self.assertEqual((counters["spec_proposed_tokens"], counters["spec_accepted_tokens"]), (4, 3))

    def test_inconsistent_or_nonfinite_server_counters_are_not_credited(self):
        body = events(chunk("{}", usage={"prompt_tokens": 10, "cached_tokens": 11}, metrics={
            "prefill_ms": float("nan"), "cpu_memory_bytes": True, "gpu_memory_bytes": -1,
            "offload_stall_ms": float("inf"), "speculative_decoding": {"num_draft_tokens": 2, "num_accepted_draft_tokens": 3},
        }))
        counters = self.complete(self.backend(), body).telemetry["serving_counters"]
        self.assertEqual(set(counters["invalid_reported_counters"]), {"cached_tokens_exceed_prompt", "accepted_tokens_exceed_proposed"})
        for key in ("prompt_cached_tokens", "prompt_cached_fraction", "prefill_ms", "cpu_memory_bytes",
                    "gpu_memory_bytes", "offload_stall_ms", "spec_accepted_tokens"):
            self.assertIsNone(counters[key], key)

    def test_stream_audit_adds_measurements_without_changing_returned_output(self):
        prefix, tail = split_plan()
        body = events(chunk(prefix), chunk(tail), {"usage": {"completion_tokens": 30}})
        output = self.complete(self.backend(audit=True), body, req=request(), clock=[10., 10.1, 10.3, 10.7, 10.9, 11.])
        self.assertEqual(output.raw, prefix + tail)
        audit = output.telemetry["early_block_audit"]
        self.assertEqual(audit["status"], "valid_root_audit_only")
        self.assertAlmostEqual(audit["candidate_ms"], 100.)
        self.assertAlmostEqual(audit["first_valid_block_ms"], 300.)
        self.assertEqual(audit["transport"], "sse")
        self.assertEqual(audit["actuator_dispatch_count"], 0)

    def test_audit_parser_failure_never_breaks_a_normal_transport_response(self):
        body = events(chunk(text(plan())))
        with patch("src.game_compiler.streaming_audit.EarlyBlockAudit.feed", side_effect=RuntimeError("fixture parser failure")):
            output = self.complete(self.backend(audit=True), body, req=request())
        self.assertEqual(output.raw, text(plan()))
        self.assertEqual(output.telemetry["early_block_audit"]["status"], "audit_error")
        self.assertEqual(output.telemetry["early_block_audit"]["parser_errors"], 1)

    def test_audit_missing_identity_and_policy_v2_are_explicitly_not_applicable(self):
        backend = self.backend(audit=True)
        output = self.complete(backend, events(chunk("{}")))
        self.assertEqual(output.telemetry["early_block_audit"]["reason"], "no_trusted_request_identity")
        output = self.complete(backend, events(chunk('{"schema_version":"ggc_policy_v2"}')), req=request())
        self.assertEqual(output.telemetry["early_block_audit"]["status"], "not_applicable")


if __name__ == "__main__":
    unittest.main()
