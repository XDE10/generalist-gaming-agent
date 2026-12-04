"""Causal grid boundary samples, with deliberately nonuniform source times."""
from dataclasses import replace
import json
import unittest

from src.action_ledger import ActionLedger
from src.game_compiler.compiler import ReplayCompilerBackend, _visual_inputs, serialize_compact_state
from src.game_compiler.contracts import CompileRequest, FrameStamp
from src.game_compiler.event_evidence import EventEvidenceBuffer
from test_r18_event_evidence import jpeg, obs, step, view


class Timeline:
    def __init__(self):
        self.ledger = ActionLedger()
        self.buffer = EventEvidenceBuffer(causal_timing=True)

    def observe(self, frame, elapsed, *, steps=(), keys=(), receipt=None, scene=1, motion=None):
        observation = obs(frame, program=steps, keys=keys, receipt=receipt)
        observation.elapsed_s = elapsed
        self.ledger.on_observation(observation)
        current = view(frame, episode=self.ledger.episode_epoch, scene=scene)
        current = replace(current, metrics={"elapsed_s": elapsed},
                          input_state={**current.input_state, "program": steps})
        self.buffer.observe(current, jpeg(frame), self.ledger, document_epoch=self.ledger.epoch,
                            elapsed_s=elapsed, motion_context=motion)
        return self.buffer.build(current.stamp, document_epoch=self.ledger.epoch)

    def start(self):
        self.observe(0, .041)
        self.ledger.record_intent("sequence", {"steps": [{"keys": ["d"], "duration_frames": 4}]},
                                  source_frame=0, decision_id=1)
        self.observe(4, .235, steps=(step(4, 8, ("d",)), step(8, 208)), keys=("d",),
                     receipt={"tool": "sequence", "ok": True, "frame": 4, "received_frame": 1})


class TemporalTimingTests(unittest.TestCase):
    def test_release_boundary_image_is_not_after_completed_action(self):
        timeline = Timeline()
        timeline.start()
        during = timeline.observe(8, .488, steps=(step(8, 208),))
        self.assertEqual(during.event["interval_phase"], "during_or_unknown_action_interval")
        self.assertFalse(during.event["timing_verified"])
        self.assertEqual(during.event["action_end_frame"], 8)
        self.assertEqual(during.event["action_end_timestamp_s"], .488)
        self.assertFalse(during.event["effect_verified"])
        self.assertEqual(timeline.buffer.stats()["pending_receipts"], 1)

    def test_true_pre_action_post_uses_observed_time_not_frame_divided_by_fps(self):
        timeline = Timeline()
        timeline.start()
        timeline.observe(8, .488, steps=(step(8, 208),))
        after = timeline.observe(12, .913, steps=(step(8, 208),))
        event = after.metadata()["event"]
        self.assertTrue(event["timing_verified"])
        self.assertEqual(event["interval_phase"], "after_completed_action")
        a, b, c, d = (event[key] for key in ("before_timestamp_s", "action_start_timestamp_s",
                                            "action_end_timestamp_s", "after_timestamp_s"))
        self.assertEqual((a, b, c, d), (.041, .235, .488, .913))
        self.assertTrue(a < b <= c < d)
        self.assertIsNone(event["actuator_start_monotonic_ns"])
        self.assertIsNone(event["actuator_end_monotonic_ns"])
        self.assertFalse(event["effect_verified"])
        self.assertEqual(timeline.buffer.stats()["pending_receipts"], 0)

    def test_unsampled_end_boundary_stays_unknown_even_with_known_schedule(self):
        timeline = Timeline()
        timeline.start()
        after = timeline.observe(12, .913, steps=(step(8, 208),))
        self.assertFalse(after.event["timing_verified"])
        self.assertIsNone(after.event["action_end_timestamp_s"])
        self.assertEqual(after.event["action_end_frame"], 8)
        self.assertEqual(after.event["interval_phase"], "after_completed_action")

    def test_missing_receipt_or_program_cannot_invent_an_interval(self):
        timeline = Timeline()
        timeline.observe(0, .041)
        result = timeline.observe(4, .235, keys=("d",), steps=(step(4, 8, ("d",)),))
        self.assertFalse(result.event)
        self.assertEqual(len(result.frames), 1)
        timeline = Timeline()
        timeline.observe(0, .041)
        timeline.ledger.record_intent("sequence", {}, source_frame=0, decision_id=1)
        timeline.observe(4, .235, receipt={"tool": "sequence", "ok": True, "frame": 4, "received_frame": 1})
        result = timeline.observe(8, .488)
        # An actually reported empty program is a zero-horizon event; it still
        # does not prove visual effect or synthesize wall-clock actuation time.
        self.assertFalse(result.event["effect_verified"])
        self.assertIsNone(result.event["actuator_start_monotonic_ns"])

    def test_scene_change_discards_pending_and_all_historical_boundaries(self):
        timeline = Timeline()
        timeline.start()
        result = timeline.observe(8, .488, scene=2)
        self.assertFalse(result.event)
        self.assertEqual([item.stamp.frame for item in result.frames], [8])
        self.assertEqual(timeline.buffer.stats()["pending_receipts"], 0)

    def test_camera_evidence_keeps_its_actual_pair_and_never_becomes_effect(self):
        timeline = Timeline()
        timeline.start()
        timeline.observe(8, .488, steps=(step(8, 208),))
        sample = {"schema_version": "ggc_tracking_v1", "advisory_only": True,
                  "stamp": {"episode_epoch": 1, "scene_epoch": 1, "frame": 12}, "document_epoch": 0,
                  "camera": {"previous_stamp": {"episode_epoch": 1, "scene_epoch": 1, "frame": 8},
                             "source_stamp": {"episode_epoch": 1, "scene_epoch": 1, "frame": 12},
                             "previous_timestamp_s": .488, "source_timestamp_s": .913,
                             "reliable": True, "dx": .1, "dy": 0., "measurement_status": "measurement"},
                  "tracks": []}
        result = timeline.observe(12, .913, steps=(step(8, 208),), motion=sample)
        event = result.metadata()["event"]
        self.assertEqual(event["before_frame"], 0)
        self.assertEqual(event["motion_samples"][0]["camera"]["previous_stamp"]["frame"], 8)
        self.assertFalse(event["effect_verified"])

    def test_compiler_receives_actual_images_and_explicit_queue_context(self):
        timeline = Timeline()
        timeline.start()
        timeline.observe(8, .488, steps=(step(8, 208),))
        bundle = timeline.observe(12, .913, steps=(step(8, 208),))
        req = CompileRequest("r", FrameStamp(1, 1, 12), "", "", (64, 48), {}, (), (), (),
                             image_jpeg=jpeg(12), source_timestamp_s=.913, scene_hash="fixture",
                             temporal_evidence_enabled=True, event_frames=bundle.request_frames(),
                             event_evidence=bundle.metadata(), temporal_motion_enabled=True,
                             queue_context_enabled=True, queue_context={"known": True, "steps": []})
        images, fallback = _visual_inputs(req)
        self.assertEqual(len(images), 2)
        self.assertEqual(fallback, 0)
        payload = json.loads(serialize_compact_state(req))
        self.assertTrue(payload["event_evidence"]["event"]["timing_verified"])
        self.assertEqual(payload["committed_queue"]["steps"], [])
        for different in (replace(req, queue_context={"known": False, "steps": []}),
                          replace(req, event_evidence={**bundle.metadata(), "event": {}})):
            self.assertNotEqual(ReplayCompilerBackend.record(req, "")["identity"],
                                ReplayCompilerBackend.record(different, "")["identity"])

    def test_feature_dependencies_and_payload_capacity_are_checked(self):
        req = CompileRequest("r", FrameStamp(1, 1, 0), "", "", (64, 48), {}, (), (), ())
        for changes in ({"temporal_motion_enabled": True}, {"typed_fact_memory_enabled": True},
                        {"queue_context": {"known": True}}, {"motion_context": {"known": True}},
                        {"queue_context_enabled": True, "queue_context": {"text": "x" * 17000}}):
            with self.subTest(changes=list(changes)), self.assertRaises((ValueError, TypeError)):
                replace(req, **changes)

    def test_during_action_role_requires_motion_flag_and_ordered_real_frames(self):
        from test_r18_request_pipeline import temporal_request
        legacy = temporal_request()
        frames = tuple({**frame, "role": "during_action"} if frame["role"] == "after_action" else frame
                       for frame in legacy.event_frames)
        candidate = replace(legacy, event_frames=frames)
        with self.assertRaisesRegex(ValueError, "source/generation/order"):
            _visual_inputs(candidate)
        candidate = replace(candidate, temporal_motion_enabled=True)
        self.assertEqual(len(_visual_inputs(candidate)[0]), 3)
        reversed_roles = tuple({**frame, "role": "during_action" if frame["role"] == "before_action" else "before_action"}
                               if frame["role"] != "current" else frame for frame in frames)
        with self.assertRaisesRegex(ValueError, "source order"):
            _visual_inputs(replace(candidate, event_frames=reversed_roles))


if __name__ == "__main__":
    unittest.main()
