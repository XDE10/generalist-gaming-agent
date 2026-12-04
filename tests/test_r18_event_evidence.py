"""CPU regressions for real-frame/actual-input temporal evidence, without gga mocks."""
from dataclasses import replace
import io
import json
from types import SimpleNamespace
import unittest

from PIL import Image

from src.action_ledger import ActionLedger
from src.game_compiler.contracts import FrameStamp, FrameView
from src.game_compiler.event_evidence import EventEvidenceBuffer


def jpeg(level=30):
    output = io.BytesIO()
    Image.new("RGB", (64, 48), (level, level, level)).save(output, format="JPEG")
    return output.getvalue()


def view(frame, *, episode=1, scene=1, fresh=True):
    return FrameView(FrameStamp(episode, scene, frame), (64, 48), frozenset(), (), {}, {}, {
        "observation_freshness": {"source_advanced": fresh, "picture_source_frame": frame,
                                   "observed_frame": frame},
    })


def obs(frame, *, receipt=None, keys=(), program=None, pointer=None):
    return SimpleNamespace(frame=frame, elapsed_s=frame / 20, info={"grid_frames": 4},
                           held={"keys": list(keys), "buttons": [], "pointer": pointer},
                           program=list(program or []), last_action=dict(receipt or {}), program_left_s=0.)


def step(start, end, keys=()):
    return {"start_frame": start, "end_frame": end, "keys": list(keys), "buttons": []}


class TemporalEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.ledger = ActionLedger()
        self.buffer = EventEvidenceBuffer()

    def record(self, frame, *, observation=None, scene=1, fresh=True):
        if observation is not None:
            self.ledger.on_observation(observation)
        current = view(frame, episode=self.ledger.episode_epoch, scene=scene, fresh=fresh)
        self.buffer.observe(current, jpeg(frame + 30), self.ledger,
                            document_epoch=self.ledger.epoch, elapsed_s=frame / 20)
        return self.buffer.build(current.stamp, document_epoch=self.ledger.epoch)

    def pulse(self, *, source_params_key="ArrowRight"):
        self.record(0, observation=obs(0))
        self.ledger.record_intent("sequence", {"steps": [{"keys": [source_params_key]}]},
                                  source_frame=0, decision_id=1)
        receipt = {"tool": "sequence", "ok": True, "frame": 4, "received_frame": 1}
        boundary = self.record(4, observation=obs(4, receipt=receipt, keys=("ArrowRight",),
                                                 program=[step(4, 8, ("ArrowRight",)), step(8, 208)]))
        return boundary

    def finish_pulse(self):
        self.ledger.record_intent("skip", {}, source_frame=4, decision_id=2)
        return self.record(8, observation=obs(8, program=[step(8, 208)],
                           receipt={"tool": "skip", "ok": True, "frame": 8, "received_frame": 5}))

    def test_effective_boundary_image_is_before_inputs_then_real_later_frame_proves_exposure(self):
        boundary = self.pulse()
        self.assertFalse(boundary.event)
        self.assertEqual(len(boundary.frames), 1)
        after = self.finish_pulse()
        self.assertEqual(after.event["effective_frame"], 4)
        self.assertEqual(after.event["before_frame"], 0)
        self.assertEqual(after.event["after_frame"], 8)
        self.assertTrue(after.event["exposure_verified"])
        self.assertFalse(after.event["effect_verified"])
        segments = after.metadata()["event"]["actual_input_segments"]
        self.assertEqual([(row["start_frame_exclusive"], row["end_frame_inclusive"], row["keys"])
                          for row in segments], [(0, 4, []), (4, 8, ["ArrowRight"])])
        # The current image is also after_action: do not send it twice to reach 3.
        self.assertEqual([row.stamp.frame for row in after.frames], [8, 0])
        self.assertEqual(after.frames[1].image_jpeg, jpeg(30))
        self.assertEqual(after.request_frames()[0]["image_jpeg"], jpeg(38))
        json.dumps(after.metadata())

    def test_actual_ledger_inputs_override_requested_params(self):
        self.pulse(source_params_key="UnexecutedRequestedKey")
        result = self.finish_pulse()
        text = json.dumps(result.metadata())
        self.assertIn("ArrowRight", text)
        self.assertNotIn("UnexecutedRequestedKey", text)

    def test_intended_replacement_with_matched_receipt_keeps_actual_exposure(self):
        self.record(0, observation=obs(0))
        self.ledger.record_intent("sequence", {}, source_frame=0, decision_id=3)
        self.record(4, observation=obs(4, keys=("ArrowRight",),
                    program=[step(4, 8, ("ArrowRight",)), step(8, 208)],
                    receipt={"tool": "sequence", "ok": True, "frame": 4,
                             "received_frame": 1, "replaced": True}))
        result = self.finish_pulse()
        self.assertTrue(result.event["replaced_prior_program"])
        self.assertTrue(result.event["exposure_verified"])

    def test_unknown_gap_does_not_become_verified_pair(self):
        self.pulse()
        # A loss invalidates the exact gap even though the earlier receipt matched.
        result = self.record(8, observation=obs(8, receipt={"tool": "skip", "ok": True,
                            "frame": 8, "received_frame": 5, "dropped": [{"code": "input_failed"}]}))
        self.assertFalse(result.event)
        self.assertEqual(result.rejected_pairs["unknown_actual_input"], 1)
        self.assertEqual(len(result.frames), 1)
        next_scene = self.record(12, observation=obs(12), scene=2)
        self.assertFalse(next_scene.rejected_pairs)
        self.assertEqual(self.buffer.stats()["rejected_pairs"]["unknown_actual_input"], 1)

    def test_mismatched_ledger_episode_or_document_cannot_bind_frames(self):
        self.ledger.on_observation(obs(0))
        wrong = view(0, episode=self.ledger.episode_epoch + 1)
        self.buffer.observe(wrong, jpeg(), self.ledger, document_epoch=0, elapsed_s=0.)
        self.assertEqual(self.buffer.stats()["retained_frames"], 0)
        self.buffer.observe(view(0), jpeg(), self.ledger, document_epoch=1, elapsed_s=0.)
        self.assertEqual(self.buffer.stats()["retained_frames"], 0)

    def test_duplicate_source_and_repeated_receipt_never_multiply_events(self):
        self.pulse()
        before = self.buffer.stats()
        self.record(4, fresh=False)
        self.assertEqual(self.buffer.stats(), before)
        self.finish_pulse()
        self.record(8, fresh=False)
        self.assertEqual(self.buffer.stats()["retained_events"], 1)
        self.assertEqual(self.buffer.stats()["accepted_frames"], 3)

    def test_pending_receipt_housekeeping_is_independent_of_fresh_picture(self):
        self.record(0, observation=obs(0))
        self.ledger.record_intent("sequence", {}, source_frame=0, decision_id=12)
        self.record(4, observation=obs(4, keys=("ArrowRight",),
                    program=[step(4, 8, ("ArrowRight",)), step(8, 208)],
                    receipt={"tool": "sequence", "ok": True, "frame": 4, "received_frame": 1}), fresh=False)
        self.assertEqual(self.buffer.stats()["pending_receipts"], 1)
        self.assertTrue(self.finish_pulse().event)

    def test_fresh_current_plus_distinct_event_before_and_after_are_at_most_three(self):
        self.pulse()
        self.finish_pulse()
        later = self.record(12, observation=obs(12, program=[step(8, 208)]))
        self.assertEqual([row.stamp.frame for row in later.frames], [12, 0, 8])
        self.assertEqual([row.role for row in later.frames], ["current", "before_action", "after_action"])
        with self.assertRaises(TypeError):
            later.event["effect_verified"] = True

    def test_scene_reload_and_new_episode_cannot_reuse_old_evidence(self):
        self.pulse()
        self.finish_pulse()
        scene = self.record(12, observation=obs(12), scene=2)
        self.assertFalse(scene.event)
        self.assertEqual(len(scene.frames), 1)
        old = self.buffer.build(FrameStamp(1, 1, 8), document_epoch=0)
        self.assertFalse(old.frames)
        self.assertEqual(self.buffer.stats()["retained_frames"], 1)
        self.record(16, observation=obs(16, receipt={"dropped": [{"code": "reload"}]}), scene=3)
        self.assertEqual(self.buffer.stats()["retained_frames"], 1)
        self.record(0, observation=obs(0))
        self.assertEqual(self.buffer.stats()["accepted_frames"], 1)
        self.assertEqual(self.buffer.stats()["retained_events"], 0)

    def test_limits_cover_retained_bytes_and_all_referenced_frames(self):
        self.buffer = EventEvidenceBuffer(max_frames=3, max_bytes=len(jpeg()) * 2, ttl_frames=12)
        for frame in range(0, 200, 4):
            result = self.record(frame, observation=obs(frame))
            stats = self.buffer.stats()
            self.assertLessEqual(stats["retained_bytes"], self.buffer.max_bytes)
            self.assertLessEqual(stats["retained_frames"], 3)
            self.assertLessEqual(len(result.frames), 3)
        self.assertLessEqual(stats["retained_frames"], 2)

    def test_oversized_stale_or_false_source_frame_is_not_archived(self):
        self.buffer = EventEvidenceBuffer(max_bytes=20)
        self.record(0, observation=obs(0))
        self.assertEqual(self.buffer.stats()["retained_frames"], 0)
        self.buffer = EventEvidenceBuffer()
        current = view(4)
        bad = replace(current, input_state={"observation_freshness": {
            "source_advanced": True, "picture_source_frame": 0, "observed_frame": 4}})
        self.buffer.observe(bad, jpeg(), self.ledger, document_epoch=0, elapsed_s=.2)
        self.assertEqual(self.buffer.stats()["retained_frames"], 0)


if __name__ == "__main__":
    unittest.main()
