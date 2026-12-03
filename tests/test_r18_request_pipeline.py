"""Pure CPU tests of R18 request, prompt, schema and async-accounting wiring."""
from dataclasses import replace
import base64
import io
import json
import threading
from types import SimpleNamespace
import unittest

from PIL import Image

from src.game_compiler.compiler import (
    AsyncCompilerWorker, BackendOutput, _visual_inputs, compiler_messages, serialize_compact_state,
)
from src.game_compiler.contracts import CompileRequest, FrameStamp
from src.game_compiler.event_evidence import EvidenceFrame, EventEvidenceBundle
from src.game_compiler.policy_engine import validate_policy_spec
from src.game_compiler.vllm_backend import _image_messages


def picture(level, size=(64, 48)):
    output = io.BytesIO()
    Image.new("RGB", size, (level, level, level)).save(output, format="JPEG")
    return output.getvalue()


def request(frame=12, **extra):
    return CompileRequest(f"compile:1:1:{frame}", FrameStamp(1, 1, frame),
                          "Explore the visible scene", "Use the indicated controls", (64, 48),
                          {}, (), (), ("observe",), image_jpeg=picture(130), source_timestamp_s=frame / 20,
                          **extra)


def temporal_request():
    frames = tuple(EvidenceFrame(picture(level), role, FrameStamp(1, 1, frame), frame / 20, (64, 48), 0)
                   for role, frame, level in (("current", 12, 130), ("before_action", 0, 30),
                                               ("after_action", 8, 90)))
    bundle = EventEvidenceBundle(frames, {"before_frame": 0, "after_frame": 8,
                                         "exposure_verified": True, "effect_verified": False})
    return request(temporal_evidence_enabled=True, event_frames=bundle.request_frames(),
                   event_evidence=bundle.metadata())


def observation_plan(ttl=24):
    return json.dumps({"schema_version": "ggc_dsl_v1", "ttl_frames": ttl,
                       "primary": {"option_id": "observe", "goal": "Observe current gameplay",
                                   "steps": [{"op": "call_skill", "skill_id": "observe"}],
                                   "postconditions": [{"fact": "gameplay_confirmed"}]}})


def policy_with_program():
    return {
        "schema_version": "ggc_policy_v2", "ttl_frames": 120, "model_class": "constant_velocity",
        "weights": {"survive": 1., "reward": .8, "progress": .5, "explore": .3}, "rules": [],
        "params": {"ttc_horizon_frames": 8, "dodge_margin_px": 16., "bfs_horizon": 8,
                   "bfs_budget_us": 2000, "roi_min_samples": 2, "stall_frames": 120,
                   "program_v1": {"schema_version": "ggc_program_v1", "ttl_frames": 80,
                                  "max_wall_s": 4., "initial_state": "observe", "registers": {},
                                  "states": {"observe": [{"when": True, "intent": {"kind": "release"}}]}}},
    }


class Backend:
    def __init__(self, raw=None, *, blocked=False):
        self.raw = observation_plan() if raw is None else raw
        self.calls = []
        self.threads = []
        self.entered, self.release = threading.Event(), threading.Event()
        if not blocked:
            self.release.set()

    def compile(self, item):
        self.calls.append(item)
        self.threads.append(threading.get_ident())
        self.entered.set()
        if not self.release.wait(2):
            raise RuntimeError("Test backend was not released")
        return BackendOutput(self.raw, gpu_seconds=.25, output_tokens=12)


class RequestPipelineTests(unittest.TestCase):
    def worker(self, backend, **options):
        worker = AsyncCompilerWorker(backend, **options)
        self.addCleanup(worker.close, 2)
        self.addCleanup(backend.release.set)
        return worker

    def test_real_jpegs_keep_current_before_after_order_and_metadata_has_no_bytes(self):
        item = temporal_request()
        images, fallbacks = _visual_inputs(item)
        self.assertEqual(fallbacks, 0)
        self.assertEqual(len(images), 3)
        for image, expected in zip(images, (130, 30, 90)):
            self.assertAlmostEqual(image.getpixel((12, 12))[0], expected, delta=2)
        data = json.loads(serialize_compact_state(item))
        self.assertEqual(data["source_time_s"], .6)
        self.assertEqual([row["source_frame"] for row in data["event_evidence"]["frames"]], [12, 0, 8])
        self.assertEqual(data["event_evidence"]["event"]["effect_verified"], False)
        self.assertNotIn("image_jpeg", serialize_compact_state(item))
        with self.assertRaises(TypeError):
            item.event_frames[0]["stamp"]["frame"] = 100

    def test_single_current_frame_does_not_fill_missing_history_with_crops(self):
        item = temporal_request()
        images, fallbacks = _visual_inputs(replace(item, event_frames=item.event_frames[:1]))
        self.assertEqual((len(images), fallbacks), (1, 0))
        with self.assertRaises(ValueError):
            _visual_inputs(replace(item, event_frames=()))

    def test_temporal_image_source_generation_time_viewport_and_duplicates_are_checked(self):
        base = temporal_request()
        cases = (
            {"stamp": {"episode_epoch": 2, "scene_epoch": 1, "frame": 0}},
            {"stamp": {"episode_epoch": 1, "scene_epoch": 2, "frame": 0}},
            {"document_epoch": 1},
            {"stamp": {"episode_epoch": 1, "scene_epoch": 1, "frame": 16}},
            {"source_timestamp_s": .7}, {"source_timestamp_s": float("nan")},
            {"source_timestamp_s": -1.}, {"source_timestamp_s": True},
            {"viewport": [65, 48]}, {"image_jpeg": picture(30, (32, 24))},
        )
        for mutation in cases:
            with self.subTest(mutation=mutation):
                frames = list(base.event_frames)
                frames[1] = {**frames[1], **mutation}
                with self.assertRaises(ValueError):
                    _visual_inputs(replace(base, event_frames=tuple(frames)))
        for frames in ((base.event_frames[1], *base.event_frames[1:]),
                       (base.event_frames[0], base.event_frames[1], base.event_frames[1])):
            with self.subTest(case="first_or_duplicate"):
                with self.assertRaises(ValueError):
                    _visual_inputs(replace(base, event_frames=frames))

    def test_request_enforces_image_count_bytes_and_feature_switch_types(self):
        base = temporal_request()
        for extras in ({"event_frames": base.event_frames + base.event_frames[:1]},
                       {"event_frames": ({**base.event_frames[0], "image_jpeg": b"x" * (4 * 1024 * 1024 + 1)},)},
                       {"event_frames": ({**base.event_frames[0], "image_jpeg": bytearray(b"fake")},)},
                       {"document_epoch": True}, {"temporal_evidence_enabled": 1},
                       {"memory_enabled": "1"}, {"program_enabled": "1"}):
            with self.subTest(fields=list(extras)):
                with self.assertRaises((ValueError, TypeError)):
                    replace(base, **extras)

    def test_role_alias_and_source_time_mismatches_fail_closed(self):
        base = temporal_request()
        cases = (
            (1, {"role": "unlabeled_image"}), (1, {"role": "current"}),
            (1, {"source_frame": 4}), (1, {"source_frame": False}),
            (1, {"observed_frame": 4}), (1, {"source_timestamp_s": .5}),
            (1, {"source_timestamp_s": .4}), (0, {"source_timestamp_s": .5}),
        )
        for index, mutation in cases:
            with self.subTest(index=index, mutation=mutation):
                frames = list(base.event_frames)
                frames[index] = {**frames[index], **mutation}
                with self.assertRaises(ValueError):
                    _visual_inputs(replace(base, event_frames=tuple(frames)))
        swapped = (base.event_frames[0], {**base.event_frames[1], "role": "after_action"},
                   {**base.event_frames[2], "role": "before_action"})
        with self.assertRaises(ValueError):
            _visual_inputs(replace(base, event_frames=swapped))
        with self.assertRaises(ValueError):
            _visual_inputs(replace(base, source_timestamp_s=None))

    def test_episode_memory_is_a_real_message_before_current_evidence(self):
        context = {"schema": "ggc_coach_context_v1", "verified_rules": [],
                   "counterexamples": [{"reason": "sentinel_actual_rejection"}],
                   "hypotheses": [{"text": "sentinel_unverified_idea", "verified": False}]}
        item = replace(temporal_request(), memory_enabled=True, coach_context=context)
        messages = compiler_messages(item, 3, three_shot=True, policy_v2=True)
        history = messages[-2]
        self.assertEqual(history["role"], "user")
        self.assertIn("sentinel_actual_rejection", history["content"][0]["text"])
        self.assertIn("sentinel_unverified_idea", history["content"][0]["text"])
        self.assertEqual(sum(part["type"] == "image" for part in messages[-1]["content"]), 3)
        self.assertIn("historical rule requires current control witnesses", messages[0]["content"])

    def test_http_message_conversion_preserves_memory_and_ordered_real_pixels(self):
        item = replace(temporal_request(), memory_enabled=True,
                       coach_context={"hypotheses": [{"text": "wire_memory_sentinel", "verified": False}]})
        images, _ = _visual_inputs(item)
        messages = compiler_messages(item, len(images), three_shot=True, policy_v2=True)
        wire = _image_messages(messages, images)
        self.assertEqual([row["role"] for row in wire], [row["role"] for row in messages])
        self.assertEqual(wire[-2], messages[-2])
        self.assertIn("wire_memory_sentinel", json.dumps(wire[-2]))
        image_parts = [part for part in wire[-1]["content"] if part["type"] == "image_url"]
        self.assertEqual(len(image_parts), 3)
        for part, expected in zip(image_parts, (130, 30, 90)):
            url = part["image_url"]["url"]
            self.assertTrue(url.startswith("data:image/jpeg;base64,"))
            with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as decoded:
                self.assertEqual(decoded.size, (64, 48))
                self.assertAlmostEqual(decoded.getpixel((12, 12))[0], expected, delta=2)
        self.assertEqual(wire[-1]["content"][-1]["text"], serialize_compact_state(item))

    def test_memory_disabled_cannot_send_accidentally_carried_context(self):
        try:
            item = request(memory_enabled=False, coach_context={"hypotheses": ["not_enabled_sentinel"]})
        except (TypeError, ValueError):
            return  # Rejecting an inconsistent request is also fail-closed.
        messages = compiler_messages(item, 1, three_shot=False)
        self.assertNotIn("not_enabled_sentinel", json.dumps(messages))

    def test_program_extension_is_typed_validated_and_feature_gated(self):
        candidate = policy_with_program()
        spec, errors = validate_policy_spec(candidate, program_runtime_enabled=True)
        self.assertEqual(errors, [])
        self.assertTrue(spec.params["program_v1"]._validated)
        closed, errors = validate_policy_spec(candidate, program_runtime_enabled=False)
        self.assertIsNone(closed)
        self.assertIn("program_runtime_disabled", errors)
        candidate["params"]["program_v1"]["states"]["observe"][0]["when"] = {"eval": "arbitrary()"}
        invalid, errors = validate_policy_spec(candidate, program_runtime_enabled=True)
        self.assertIsNone(invalid)
        self.assertTrue(any(error.startswith("program_v1:") for error in errors))

    def test_program_switch_reaches_production_prompt_and_worker_validator(self):
        raw = json.dumps(policy_with_program())
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                backend = Backend(raw)
                worker = self.worker(backend)
                item = request(program_enabled=enabled)
                messages = compiler_messages(item, 1, three_shot=False, policy_v2=True)
                self.assertEqual("params.program_v1" in messages[0]["content"], enabled)
                self.assertTrue(worker.offer(item))
                self.assertTrue(worker.drain(2))
                result = worker.poll_result(item.stamp)
                self.assertEqual(result.status, "ready" if enabled else "invalid")
                self.assertEqual(result.compiled_policy is not None, enabled)
                if enabled:
                    self.assertTrue(result.compiled_policy.spec.params["program_v1"]._validated)

    def test_preserve_active_keeps_paid_result_until_consumed_and_rejects_duplicate_identity(self):
        backend = Backend(blocked=True)
        worker = self.worker(backend, preserve_active=True)
        first, newer = request(4), request(8)
        self.assertTrue(worker.offer(first))
        self.assertTrue(backend.entered.wait(1))
        self.assertFalse(worker.offer(newer))
        backend.release.set()
        self.assertTrue(worker.drain(2))
        self.assertFalse(worker.offer(newer))
        result = worker.poll_result(newer.stamp)
        self.assertEqual(result.request_id, first.request_id)
        self.assertEqual(result.status, "ready")
        self.assertFalse(worker.offer(first))
        self.assertTrue(worker.offer(newer))
        self.assertTrue(worker.drain(2))
        self.assertEqual(worker.poll_result(newer.stamp).request_id, newer.request_id)
        self.assertEqual(worker.stats()["superseded_results"], 0)
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(worker.gpu_s, .5)

    def test_program_output_count_includes_generated_reply_discarded_before_consumption(self):
        backend = Backend(json.dumps(policy_with_program()), blocked=True)
        worker = self.worker(backend, preserve_active=True)
        item = request(program_enabled=True)
        self.assertTrue(worker.offer(item))
        self.assertTrue(backend.entered.wait(1))
        worker.invalidate_epoch(FrameStamp(1, 2, 16))
        backend.release.set()
        self.assertTrue(worker.drain(2))
        self.assertIsNone(worker.poll_result(FrameStamp(1, 2, 16)))
        self.assertEqual(worker.stats()["program_outputs"], 1)
        self.assertEqual(worker.stats()["stale_results"], 1)
        self.assertEqual(worker.stats()["consumed"], 0)

    def test_preserve_active_does_not_extend_ttl_or_cross_scene_episode_and_invalidation(self):
        for target, status in ((FrameStamp(1, 1, 8), "expired"), (FrameStamp(1, 2, 4), "stale"),
                               (FrameStamp(2, 1, 4), "stale"), (FrameStamp(1, 1, 0), "stale")):
            with self.subTest(target=target):
                backend = Backend(observation_plan(ttl=4))
                worker = self.worker(backend, preserve_active=True)
                self.assertTrue(worker.offer(request(4)))
                self.assertTrue(worker.drain(2))
                result = worker.poll_result(target)
                self.assertEqual(result.status, status)
                self.assertIsNone(result.plan)
        backend = Backend(blocked=True)
        worker = self.worker(backend, preserve_active=True)
        self.assertTrue(worker.offer(request(4)))
        self.assertTrue(backend.entered.wait(1))
        barrier = FrameStamp(1, 2, 8)
        worker.invalidate_epoch(barrier)
        self.assertFalse(worker.offer(request(8)))
        next_item = replace(request(8), stamp=barrier)
        self.assertTrue(worker.offer(next_item))
        backend.release.set()
        self.assertTrue(worker.drain(2))
        self.assertEqual(worker.poll_result(barrier).stamp, barrier)

    def test_coach_and_compile_share_worker_accounting_and_identity_filters(self):
        backend = Backend()
        worker = self.worker(backend, allow_coach=True, preserve_active=True, accounting_mode="request_wall")
        kinds = ("compile", "coach")
        result_charges = []
        for index, kind in enumerate(kinds):
            item = replace(request(4 + index * 4), request_id=f"{kind}:episode1:{index}", request_kind=kind)
            grant = SimpleNamespace(stamp=item.stamp, expires_at_frame=item.stamp.frame + 4,
                                    grant_id=f"shared-budget:{index}")
            self.assertTrue(worker.offer(item, compile_grant=grant))
            self.assertTrue(worker.drain(2))
            self.assertIsNone(worker.poll_result(item.stamp, expected_request_kind="actor"))
            result = worker.poll_result(item.stamp, expected_request_kind=kind, expected_request_id=item.request_id)
            self.assertEqual((result.request_kind, result.request_id), (kind, item.request_id))
            result_charges.append(result.charged_seconds)
            self.assertFalse(worker.offer(item, compile_grant=grant))
            self.assertIsNone(worker.poll_result(item.stamp))
        self.assertEqual([item.request_kind for item in backend.calls], list(kinds))
        self.assertEqual(len(set(backend.threads)), 1)
        self.assertAlmostEqual(worker.gpu_s, sum(result_charges))
        events = worker.poll_events()
        charged = [event for event in events if "charged_inference_s" in event]
        self.assertEqual(len(charged), 2)
        self.assertAlmostEqual(sum(event["charged_inference_s"] for event in charged), sum(result_charges))
        self.assertEqual({event["measurement_kind"] for event in charged}, {"request_wall"})
        self.assertEqual({event["request_kind"] for event in charged}, set(kinds))
        self.assertFalse(worker.offer(replace(request(16), request_kind="actor")))

    def test_coach_disabled_is_not_silently_routed_as_compile(self):
        backend = Backend()
        worker = self.worker(backend)
        self.assertFalse(worker.offer(replace(request(), request_kind="coach")))
        self.assertEqual(backend.calls, [])
        self.assertEqual(worker.gpu_s, 0.)

    def test_request_wall_accounting_is_shared_and_measured_not_backend_proxy(self):
        backend = Backend()
        worker = self.worker(backend, allow_coach=True, preserve_active=True, accounting_mode="request_wall")
        charges = []
        for index, kind in enumerate(("compile", "coach")):
            item = replace(request(4 + 4 * index), request_id=f"{kind}:wall:{index}", request_kind=kind)
            self.assertTrue(worker.offer(item))
            self.assertTrue(worker.drain(2))
            result = worker.poll_result(item.stamp)
            charges.append(result.charged_seconds)
            self.assertGreaterEqual(result.charged_seconds, 0.)
            self.assertAlmostEqual(result.charged_seconds * 1000, result.latency_ms, delta=2.)
        self.assertAlmostEqual(worker.gpu_s, sum(charges))
        self.assertEqual(worker.stats()["accounting_mode"], "request_wall")


if __name__ == "__main__":
    unittest.main()
