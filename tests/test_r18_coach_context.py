"""Evidence provenance, expiration, capacity and isolation tests for episode memory."""
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

from src.game_compiler.coach_context import CoachContext
from src.game_compiler.contracts import FrameStamp, FrameView, TriState
from src.game_compiler.evidence import evidence_record
from src.game_compiler.event_evidence import EventEvidenceBundle
from src.game_compiler.progress import ProgressEvent, ProgressLedger


def view(frame=4, *, episode=1, scene=1, controls=None, fresh=True):
    stamp = FrameStamp(episode, scene, frame)
    return FrameView(stamp, (64, 48), frozenset({"keyboard"}), (), {}, {}, {
        "verified_controls": controls or {},
        "observation_freshness": {"source_advanced": fresh,
                                   "picture_source_frame": frame, "observed_frame": frame},
    })


def controls(stamp, *, control_id="move_right", key="ArrowRight"):
    proof = evidence_record("verified_controls", stamp, {"key": key}, confidence=.9,
                            provenance=("matched_receipt", "tracked_displacement"))
    return evidence_record("verified_controls", stamp, {"controls": {control_id: proof}},
                            confidence=.9, provenance=("matched_receipt", "tracked_displacement"))


class CoachContextTests(unittest.TestCase):
    def setUp(self):
        self.context = CoachContext()

    def test_only_host_witnesses_create_verified_rules_and_unknown_is_not_false(self):
        current = view()
        forged = replace(current, input_state={**current.input_state, "verified_controls": {
            "controls": {"move_right": {"key": "ArrowRight", "verified": True}}}})
        self.context.observe(forged, document_epoch=0)
        self.assertFalse(self.context.snapshot(current.stamp, document_epoch=0)["verified_rules"])
        current = view(controls=controls(current.stamp))
        self.context.observe(current, document_epoch=0)
        result = self.context.snapshot(current.stamp, document_epoch=0)
        self.assertEqual(len(result["verified_rules"]), 1)
        self.assertEqual(result["verified_rules"][0]["control_id"], "move_right")
        self.assertEqual(result["verified_rules"][0]["status"], "current_host_witness")
        self.assertNotIn("score", json.dumps(result))

    def test_reobserving_same_witness_does_not_renew_its_ttl(self):
        proof = controls(FrameStamp(1, 1, 4))
        first = view(4, controls=proof)
        self.context.observe(first, document_epoch=0)
        before = self.context.stats()
        self.context.observe(view(8, controls=proof), document_epoch=0)
        self.assertEqual(self.context.stats(), before)
        expired = self.context.snapshot(FrameStamp(1, 1, 48), document_epoch=0)
        self.assertFalse(expired["verified_rules"])
        self.assertEqual(expired["archived_rules"][0]["valid_until_frame"], 44)
        self.assertEqual(expired["archived_rules"][0]["status"], "historical_requires_revalidation")

    def test_scene_and_document_changes_archive_rules_and_discard_hypotheses(self):
        first = view(controls=controls(FrameStamp(1, 1, 4)))
        self.context.observe(first, document_epoch=0)
        self.assertTrue(self.context.record_hypothesis("perhaps right moves", first.stamp,
                         document_epoch=0, request_id="compile:1"))
        changed = view(8, scene=2)
        self.context.observe(changed, document_epoch=0)
        result = self.context.snapshot(changed.stamp, document_epoch=0)
        self.assertFalse(result["verified_rules"])
        self.assertFalse(result["hypotheses"])
        self.assertEqual(len(result["archived_rules"]), 1)
        self.context.observe(view(12, scene=3), document_epoch=1)
        result = self.context.snapshot(FrameStamp(1, 3, 12), document_epoch=1)
        self.assertFalse(result["verified_rules"])
        self.assertEqual(result["archived_rules"][0]["document_epoch"], 0)
        self.assertFalse(self.context.record_hypothesis("old response", first.stamp,
                         document_epoch=0, request_id="compile:old"))

    def test_model_cannot_promote_itself_to_verified(self):
        current = view()
        self.context.observe(current, document_epoch=0)
        self.context.record_hypothesis('{"verified": true, "controls": {"move_right": "x"}}',
                                        current.stamp, document_epoch=0, request_id="model:4")
        result = self.context.snapshot(current.stamp, document_epoch=0)
        self.assertFalse(result["verified_rules"])
        self.assertEqual(len(result["hypotheses"]), 1)
        self.assertFalse(result["hypotheses"][0]["verified"])

    def test_receipt_failures_are_recorded_on_duplicate_visual_but_deduplicated(self):
        first = view()
        self.context.observe(first, document_epoch=0)
        receipt = {"has_receipt": True, "ok": False, "tool": "sequence", "target_frame": 8,
                   "received_frame": 5, "invalid_reason": "refused_or_unknown_ok"}
        for frame in (8, 8, 12):
            self.context.observe(view(frame, fresh=False), document_epoch=0, receipt=receipt)
        result = self.context.snapshot(FrameStamp(1, 1, 12), document_epoch=0)
        self.assertEqual(len(result["counterexamples"]), 1)
        self.assertEqual(result["counterexamples"][0]["category"], "action_refused")
        self.assertEqual(result["counterexamples"][0]["interpretation"],
                         "execution_evidence_only_not_task_outcome")
        self.context.observe(view(16), document_epoch=0, receipt={"has_receipt": False,
                             "invalid_reason": "no_receipt", "ok": False})
        self.assertEqual(len(self.context.snapshot(FrameStamp(1, 1, 16),
                                                   document_epoch=0)["counterexamples"]), 1)

    def test_unknown_input_is_counterexample_not_verified_action_effect(self):
        current = view()
        bundle = EventEvidenceBundle(rejected_pairs={"unknown_actual_input": 1})
        self.context.observe(current, document_epoch=0, event_bundle=bundle)
        self.context.observe(current, document_epoch=0, event_bundle=bundle)
        result = self.context.snapshot(current.stamp, document_epoch=0)
        self.assertFalse(result["verified_rules"])
        self.assertEqual(len(result["counterexamples"]), 1)
        self.assertEqual(result["counterexamples"][0]["reason"], "unknown_actual_input")

    def test_real_progress_ledger_negative_hud_pairs_keep_attribution_not_causality(self):
        ledger = ProgressLedger()
        for frame, health, lives in ((4, 20, 3), (8, 20, 3), (12, 17, 2)):
            current = replace(view(frame), facts={"gameplay_confirmed": TriState.TRUE})
            ocr = SimpleNamespace(
                stamp=SimpleNamespace(episode_epoch=1, menu_epoch=0, source_frame=frame),
                boxes=tuple(SimpleNamespace(text=text, conf=.95, cx=x, cy=.08, w=.10, h=.03)
                            for text, x in ((f"Health {health}", .12), (f"Lives {lives}", .4))),
            )
            receipt = {"matched": True, "ok": True, "source_frame": frame - 4, "target_frame": frame,
                       "matched_tool": "sequence" if frame == 8 else "skip",
                       "matched_decision_id": 7 if frame == 8 else frame}
            self.context.observe(current, document_epoch=0)
            progress = ledger.observe(current, receipt, ocr_result=ocr)
            self.context.observe_progress(current, progress, document_epoch=0)
        result = self.context.snapshot(current.stamp, document_epoch=0)
        self.assertFalse(result["verified_rules"])
        rows = {row["channel"]: row for row in result["counterexamples"]}
        self.assertEqual(set(rows), {"health_delta", "lives_delta"})
        self.assertEqual((rows["health_delta"]["before"], rows["health_delta"]["after"]), (20, 17))
        for row in rows.values():
            self.assertEqual(row["frame_window"], [8, 12])
            self.assertEqual((row["source_frame"], row["observed_frame"], row["decision_id"]), (12, 12, 7))
            self.assertTrue(row["followed_action"])
            self.assertEqual(row["producer"], "host_progress_ledger")
            self.assertEqual(row["interpretation"], "temporal_association_only_not_causal_or_task_outcome")

    def test_unattributed_harm_remains_an_observation_without_invented_action(self):
        self.context.observe(view(4), document_epoch=0)
        current = view(16)
        self.context.observe_progress(current, (ProgressEvent("lives_delta", 3, 2, (4, 12), None, .91),),
                                      document_epoch=0)
        row = self.context.snapshot(current.stamp, document_epoch=0)["counterexamples"][0]
        self.assertIsNone(row["decision_id"])
        self.assertFalse(row["followed_action"])
        self.assertEqual((row["source_frame"], row["observed_frame"]), (12, 16))

    def test_progress_deduplicates_source_even_if_callback_or_confidence_changes(self):
        self.context.observe(view(4), document_epoch=0)
        event = ProgressEvent("health_delta", 10, 7, (4, 8), 3, .9)
        self.context.observe_progress(view(8), (event,), document_epoch=0)
        before = self.context.stats()
        self.context.observe_progress(view(12), (replace(event, confidence=.99, decision_id=None),), document_epoch=0)
        self.context.observe_progress(view(16), (event,), document_epoch=0)
        self.assertEqual(self.context.stats(), before)
        self.assertEqual(len(self.context.snapshot(FrameStamp(1, 1, 16), document_epoch=0)["counterexamples"]), 1)

    def test_progress_rejects_model_objects_nonharm_and_invalid_numeric_evidence(self):
        self.context.observe(view(4), document_epoch=0)
        valid = ProgressEvent("health_delta", 10, 7, (4, 8), 3, .9)
        events = (
            {"channel": "health_delta", "before": 10, "after": 0, "verified": True},
            replace(valid, channel="score_delta"), replace(valid, channel="resource_delta"),
            replace(valid, channel="scene_transition"), replace(valid, channel="death_suspected"),
            replace(valid, before=1, after=2), replace(valid, before=2, after=2),
            replace(valid, before=float("nan")), replace(valid, after=float("inf")),
            replace(valid, before=True), replace(valid, after=-1),
            replace(valid, confidence=.79), replace(valid, confidence=1.1),
            replace(valid, confidence=float("nan")), replace(valid, decision_id=True),
            replace(valid, decision_id=-1), replace(valid, frame_window=(True, 8)),
            replace(valid, frame_window=(8, 8)), replace(valid, frame_window=(4, 12)),
        )
        self.context.observe_progress(view(8), events, document_epoch=0)
        self.assertFalse(self.context.snapshot(FrameStamp(1, 1, 8), document_epoch=0)["counterexamples"])

    def test_progress_rejects_reused_and_stale_source_windows(self):
        self.context.observe(view(4), document_epoch=0)
        event = ProgressEvent("health_delta", 10, 7, (4, 8), None, .9)
        self.context.observe_progress(view(8, fresh=False), (event,), document_epoch=0)
        self.context.observe_progress(view(28), (event,), document_epoch=0)
        self.context.observe_progress(view(48), (replace(event, frame_window=(4, 48)),), document_epoch=0)
        self.assertFalse(self.context.snapshot(FrameStamp(1, 1, 48), document_epoch=0)["counterexamples"])

    def test_progress_generation_boundaries_archive_then_clear_each_episode(self):
        self.context.observe(view(4), document_epoch=0)
        event = ProgressEvent("lives_delta", 2, 1, (4, 8), 2, .9)
        self.context.observe_progress(view(8), (event,), document_epoch=0)
        changed = view(12, scene=2)
        self.context.observe(changed, document_epoch=1)
        self.context.observe_progress(changed, (event,), document_epoch=1)
        rows = self.context.snapshot(changed.stamp, document_epoch=1)["counterexamples"]
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["current_generation"])
        self.assertEqual((rows[0]["scene_epoch"], rows[0]["document_epoch"]), (1, 0))
        next_game = view(4, episode=2)
        self.context.observe(next_game, document_epoch=0)
        self.assertFalse(self.context.snapshot(next_game.stamp, document_epoch=0)["counterexamples"])

    def test_progress_counterexamples_obey_the_same_entry_and_prompt_limits(self):
        context = CoachContext(max_entries=3, max_bytes=1500)
        context.observe(view(0), document_epoch=0)
        for frame in range(4, 164, 4):
            current = view(frame)
            event = ProgressEvent("health_delta", 10, 9, (frame - 4, frame), frame, .95)
            context.observe_progress(current, (event,), document_epoch=0)
            result = context.snapshot(current.stamp, document_epoch=0)
            self.assertLessEqual(len(json.dumps(result, ensure_ascii=False, sort_keys=True,
                                                separators=(",", ":")).encode()), 1500)
            self.assertLessEqual(context.stats()["retained_entries"], 3)
        self.assertGreater(context.stats()["trimmed_entries"], 0)

    def test_both_entry_and_total_utf8_prompt_byte_bounds_apply(self):
        self.context = CoachContext(max_entries=3, max_bytes=1500, max_text_chars=128)
        for frame in range(1, 200):
            current = view(frame)
            self.context.observe(current, document_epoch=0)
            self.context.record_hypothesis("未经验证的猜测" * 500, current.stamp, document_epoch=0,
                                            request_id=f"compile:{frame}")
            result = self.context.snapshot(current.stamp, document_epoch=0)
            self.assertLessEqual(len(json.dumps(result, ensure_ascii=False, sort_keys=True,
                                                separators=(",", ":")).encode()), 1500)
            self.assertLessEqual(self.context.stats()["retained_entries"], 3)
            self.assertLessEqual(self.context.stats()["retained_bytes"], 1500)
        self.assertGreater(self.context.stats()["trimmed_entries"], 0)

    def test_snapshot_is_an_independent_copy_and_old_read_does_not_reset_memory(self):
        current = view(controls=controls(FrameStamp(1, 1, 4)))
        self.context.observe(current, document_epoch=0)
        result = self.context.snapshot(current.stamp, document_epoch=0)
        result["verified_rules"][0]["provenance"].append("forged")
        next_result = self.context.snapshot(current.stamp, document_epoch=0)
        self.assertNotIn("forged", next_result["verified_rules"][0]["provenance"])
        self.assertTrue(self.context.snapshot(FrameStamp(0, 0, 0), document_epoch=0)["stale_context"])
        self.assertEqual(len(self.context.snapshot(current.stamp, document_epoch=0)["verified_rules"]), 1)

    def test_32_episode_resets_do_not_leak_rules_hypotheses_or_failures(self):
        for episode in range(1, 33):
            current = view(4, episode=episode)
            self.context.observe(current, document_epoch=0)
            result = self.context.snapshot(current.stamp, document_epoch=0)
            self.assertFalse(result["verified_rules"] or result["archived_rules"]
                             or result["hypotheses"] or result["counterexamples"])
            self.context.observe(view(4, episode=episode, controls=controls(current.stamp)), document_epoch=0,
                                 receipt={"has_receipt": True, "ok": False, "tool": "sequence"})
            self.context.record_hypothesis("unverified episode idea", current.stamp,
                                            document_epoch=0, request_id=f"episode:{episode}")


if __name__ == "__main__":
    unittest.main()
