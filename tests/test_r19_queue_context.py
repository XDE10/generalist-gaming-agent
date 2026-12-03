"""Committed queue/defer contracts using the real ActionLedger, without gga.

These are input schedule fixtures, not gameplay or a protocol implementation.
The helper only describes and compares observed schedules; it emits no actions.
"""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from src.action_ledger import ActionLedger
from src.game_compiler.contracts import FrameStamp, FrameView, TriState
from src.game_compiler.queue_context import CommittedQueueContext, evaluate


def segment(start, end, keys=(), buttons=(), pointer=None):
    return {"start_frame": start, "end_frame": end, "keys": list(keys), "buttons": list(buttons),
            "x": pointer[0] if pointer else None, "y": pointer[1] if pointer else None}


def program(start=4, end=12, key="d"):
    return [segment(start, end, (key,)), segment(end, end + 200)]


class Session:
    def __init__(self):
        self.ledger, self.queue = ActionLedger(), CommittedQueueContext()
        self.initial = self.observe(0)

    def dispatch(self, *, decision=1, source=0, tool="sequence", key="d"):
        self.ledger.record_intent(tool, {"steps": [{"keys": [key], "duration_frames": 8},
                                                   {"keys": [], "duration_frames": 0}]} if tool != "skip" else {},
                                  source_frame=source, decision_id=decision)

    def observe(self, frame, *, steps=(), keys=(), buttons=(), pointer=None, verdict=None,
                scene=1, fresh=True, changes=None, elapsed=None):
        obs = SimpleNamespace(frame=frame, elapsed_s=frame / 20 if elapsed is None else elapsed,
                              info={"grid_frames": 4}, held={"keys": list(keys), "buttons": list(buttons),
                                                            "pointer": pointer},
                              program=deepcopy(steps), last_action=deepcopy(verdict or {}), program_left_s=0.)
        self.ledger.on_observation(obs)
        post = self.ledger.post_input(frame)
        current = FrameView(FrameStamp(self.ledger.episode_epoch, scene, frame), (160, 120), frozenset(), (),
                            {"scene_changed": TriState.FALSE}, {"elapsed_s": obs.elapsed_s},
                            {"keys": post.keys, "buttons": post.buttons, "pointer": post.pointer,
                             "keys_known": post.keys_known, "buttons_known": post.buttons_known,
                             "pointer_known": post.pointer_known, "program_known": True, "program": steps,
                             "observation_freshness": {"source_advanced": fresh, "picture_source_frame": frame,
                                                       "observed_frame": frame}, **(changes or {})})
        return self.queue.observe(current, self.ledger.epoch, self.ledger.last_receipt)

    def start(self, *, replaced=False):
        self.dispatch()
        return self.observe(4, steps=program(), keys=("d",), verdict={
            "tool": "sequence", "ok": True, "frame": 4, "received_frame": 1, "replaced": replaced})


class CommittedQueueTests(unittest.TestCase):
    def test_clips_consumed_prefix_and_waits_then_is_ready_at_half_open_end(self):
        session = Session()
        source = session.start()
        self.assertTrue(source["known"])
        self.assertEqual(source["owner_decision_id"], 1)
        self.assertEqual(source["active_horizon_frames"], 8)
        current = session.observe(8, steps=program(), keys=("d",))
        self.assertEqual(current["steps"][0]["start_frame"], 8)
        self.assertEqual(current["active_horizon_frames"], 4)
        self.assertEqual(evaluate(source, current), ("wait", "committed_prefix_active"))
        finished = session.observe(12, steps=program()[1:])
        self.assertEqual(finished["active_horizon_frames"], 0)
        self.assertEqual(finished["steps"][0]["end_frame"], 212)
        self.assertEqual(session.queue.evaluate(source, finished), ("ready", "committed_prefix_consumed"))

    def test_only_neutral_watchdog_tail_can_disappear_without_a_new_owner(self):
        session = Session()
        source = session.start()
        finished = session.observe(12)
        self.assertTrue(finished["known"])
        self.assertEqual(finished["owner_decision_id"], 1)
        self.assertEqual(evaluate(source, finished)[0], "ready")

    def test_neutral_initial_queue_does_not_need_an_invented_owner(self):
        session = Session()
        self.assertTrue(session.initial["known"])
        self.assertIsNone(session.initial["owner_decision_id"])
        current = session.observe(4)
        self.assertEqual(evaluate(session.initial, current)[0], "ready")

    def test_normal_replaced_receipt_is_a_valid_queue_owner(self):
        session = Session()
        source = session.start(replaced=True)
        self.assertTrue(source["known"])
        self.assertEqual(source["owner_decision_id"], 1)

    def test_skip_preserves_owner_and_original_watchdog(self):
        session = Session()
        source = session.start()
        session.dispatch(decision=2, source=4, tool="skip")
        current = session.observe(8, steps=program(), keys=("d",), verdict={
            "tool": "skip", "ok": True, "frame": 8, "received_frame": 5})
        self.assertEqual(current["owner_decision_id"], 1)
        self.assertEqual(current["steps"][-1]["end_frame"], 212)
        self.assertEqual(evaluate(source, current)[0], "wait")

    def test_new_owner_rejects_even_with_identical_remaining_keys(self):
        session = Session()
        source = session.start()
        session.dispatch(decision=2, source=4)
        current = session.observe(8, steps=program(8, 12), keys=("d",), verdict={
            "tool": "sequence", "ok": True, "frame": 8, "received_frame": 5, "replaced": True})
        self.assertTrue(current["known"])
        self.assertEqual(current["owner_decision_id"], 2)
        self.assertEqual(evaluate(source, current), ("reject", "queue_owner_changed"))

    def test_unmatched_or_missing_replacement_is_unknown_even_if_keys_match(self):
        for verdict in (None, {"tool": "sequence", "ok": False, "frame": 8, "received_frame": 5}):
            with self.subTest(verdict=verdict):
                session = Session()
                source = session.start()
                session.dispatch(decision=2, source=4)
                current = session.observe(8, steps=program(8, 12), keys=("d",), verdict=verdict)
                self.assertFalse(current["known"])
                self.assertEqual(evaluate(source, current)[0], "reject")

    def test_unknown_active_queue_cannot_inherit_a_hero_or_control_label(self):
        session = Session()
        current = session.observe(4, steps=program(), keys=("d",), changes={
            "verified_controls": {"move_right": "d"}})
        self.assertFalse(current["known"])
        self.assertIsNone(current["owner_decision_id"])

    def test_input_loss_and_notice_invalidate_owner_without_reauthorizing_old_receipt(self):
        for signal in ({"dropped": [{"code": "input_failed"}]}, {"tool": "sequence", "notice": "reset"}):
            with self.subTest(signal=signal):
                session = Session()
                source = session.start()
                current = session.observe(8, steps=program(), keys=("d",), verdict=signal)
                self.assertFalse(current["known"])
                repeated = session.observe(12, steps=program(12, 16), keys=("d",), verdict={
                    "tool": "sequence", "ok": True, "frame": 4, "received_frame": 1})
                self.assertFalse(repeated["known"])
                self.assertEqual(evaluate(source, repeated)[0], "reject")

    def test_changed_future_tail_without_receipt_is_not_an_append(self):
        session = Session()
        source = session.start()
        changed = [segment(4, 12, ("d",)), segment(12, 16, ("a",)), segment(16, 216)]
        current = session.observe(8, steps=changed, keys=("d",))
        self.assertFalse(current["known"])
        self.assertEqual(current["reason"], "queue_changed_without_receipt")
        self.assertEqual(evaluate(source, current)[0], "reject")

    def test_neutral_gap_before_a_future_input_remains_committed(self):
        session = Session()
        session.dispatch()
        steps = [segment(4, 8), segment(8, 12, ("d",)), segment(12, 212)]
        source = session.observe(4, steps=steps, verdict={
            "tool": "sequence", "ok": True, "frame": 4, "received_frame": 1})
        self.assertEqual(source["active_end_frame"], 12)
        self.assertEqual(evaluate(source, source)[0], "wait")
        changed = session.observe(8, steps=steps, keys=("d",))
        self.assertEqual(evaluate(source, changed)[0], "wait")

    def test_future_pointer_event_counts_but_current_pointer_watchdog_does_not(self):
        session = Session()
        session.dispatch()
        steps = [segment(4, 8), segment(8, 208, pointer=(80, 60))]
        source = session.observe(4, steps=steps, verdict={
            "tool": "sequence", "ok": True, "frame": 4, "received_frame": 1})
        self.assertEqual(source["active_horizon_frames"], 4)
        self.assertEqual(evaluate(source, source)[0], "wait")
        current = session.observe(8, steps=steps[1:], pointer=[80, 60])
        self.assertEqual(current["active_horizon_frames"], 0)
        self.assertEqual(evaluate(source, current)[0], "ready")

    def test_old_duplicate_verdict_and_stale_picture_do_not_assign_new_owner(self):
        session = Session()
        source = session.start()
        duplicate = session.observe(4, steps=program(), keys=("d",), fresh=False, verdict={
            "tool": "sequence", "ok": True, "frame": 4, "received_frame": 1, "replaced": True})
        self.assertFalse(duplicate["known"])
        current = session.observe(8, steps=program(), keys=("d",))
        self.assertTrue(current["known"])
        self.assertEqual(current["owner_decision_id"], 1)
        self.assertEqual(evaluate(source, current)[0], "wait")

    def test_unknown_fields_malformed_or_oversized_queue_fail_closed(self):
        bad = [{"program_known": False}, {"keys_known": False}, {"pointer_known": False},
               {"program": None}, {"program": [segment(4, 12, ("d",))] * 17},
               {"program": [segment(4, 12, ("d",)), segment(8, 16)]},
               {"program": [segment(4, 12, ("a",))]},
               {"program": [{**segment(4, 12, ("d",)), "x": 3, "y": None}]}]
        for changes in bad:
            with self.subTest(changes=changes):
                session = Session()
                session.start()
                result = session.observe(8, steps=program(), keys=("d",), changes=changes)
                self.assertFalse(result["known"])
                self.assertIsNone(result["active_horizon_frames"])

    def test_scene_document_and_episode_boundaries_reject_source_snapshot(self):
        for boundary in ("scene", "document", "episode"):
            with self.subTest(boundary=boundary):
                session = Session()
                source = session.start()
                if boundary == "scene":
                    current = session.observe(8, scene=2)
                elif boundary == "document":
                    current = session.observe(8, verdict={"dropped": [{"code": "reload"}]})
                else:
                    current = session.observe(0)
                self.assertEqual(evaluate(source, current)[0], "reject")
                self.assertIsNone(current["owner_decision_id"])

    def test_returned_snapshot_is_independent_and_does_not_modify_view_or_queue(self):
        session = Session()
        source = session.start()
        source["steps"][0]["keys"] = ["a"]
        current = session.observe(8, steps=program(), keys=("d",))
        self.assertTrue(current["known"])
        self.assertEqual(current["steps"][0]["keys"], ["d"])

    def test_malformed_snapshots_cannot_claim_a_ready_or_owned_queue(self):
        session = Session()
        source = session.start()
        for changes in ({"document_epoch": True}, {"viewport": [160, "120"]},
                        {"owner_decision_id": True}, {"owner_decision_id": None},
                        {"obs_timestamp_s": float("nan")}, {"stamp": {"episode_epoch": 1, "scene_epoch": 1}}):
            with self.subTest(changes=changes):
                malformed = {**source, **changes}
                self.assertEqual(evaluate(malformed, malformed)[0], "reject")
        earlier = deepcopy(source)
        earlier["stamp"]["frame"] = 0
        self.assertEqual(evaluate(source, earlier)[0], "reject")

    def test_explicit_reset_clears_owner_and_queue(self):
        session = Session()
        source = session.start()
        session.queue.reset()
        current = session.observe(8, steps=program(), keys=("d",))
        self.assertFalse(current["known"])
        self.assertEqual(evaluate(source, current)[0], "reject")


if __name__ == "__main__":
    unittest.main()
