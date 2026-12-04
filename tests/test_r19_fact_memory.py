"""Offline host-evidence tests for gated typed episode facts; no model or GGA substitute."""
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

from src.action_ledger import ActionLedger
from src.game_compiler.coach_context import CoachContext
from src.game_compiler.contracts import FrameStamp, FrameView, TriState
from src.game_compiler.evidence import evidence_record
from src.game_compiler.progress import ObservedEffect, ProgressEvent, ProgressLedger


def view(frame, *, episode=1, scene=1, elapsed=None, controls=None, fresh=True):
    stamp = FrameStamp(episode, scene, frame)
    return FrameView(stamp, (64, 48), frozenset({"keyboard"}), (),
                     {"gameplay_confirmed": TriState.TRUE},
                     {} if elapsed is None else {"elapsed_s": elapsed}, {
                         "verified_controls": controls or {},
                         "observation_freshness": {"source_advanced": fresh,
                                                   "picture_source_frame": frame, "observed_frame": frame},
                     })


def controls(stamp, *, role="move_right", key="ArrowRight", confidence=.9, source=None,
             provenance=("matched_input", "repeated_visual_response"), trials=None):
    payload = {"key": key}
    if trials is not None:
        payload["trials"] = trials
    proof = evidence_record("verified_controls", stamp, payload, confidence=confidence,
                            provenance=provenance, source_frame=source)
    return evidence_record("verified_controls", stamp, {"controls": {role: proof}},
                           confidence=confidence, provenance=provenance)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def observation(frame, *, receipt=None, keys=(), program=()):
    return SimpleNamespace(frame=frame, elapsed_s=frame / 20, info={"grid_frames": 4},
                           held={"keys": list(keys), "buttons": [], "pointer": None},
                           program=list(program), last_action=dict(receipt or {}), program_left_s=0.)


def effect_fixture(*, context=None):
    """Real host ledgers: receipt at 4, pre-input response at 8, no model."""
    context = CoachContext(typed_facts=True) if context is None else context
    actions, progress = ActionLedger(), ProgressLedger()
    actions.on_observation(observation(0))
    first = view(0, elapsed=0.)
    context.observe(first, document_epoch=actions.epoch)
    progress.observe(first, actions.last_receipt)
    actions.record_intent("sequence", {"steps": [{"keys": ["UnexecutedRequestedKey"]}]},
                          source_frame=0, decision_id=7)
    program = ({"start_frame": 4, "end_frame": 8, "keys": ["ArrowRight"], "buttons": []},
               {"start_frame": 8, "end_frame": 12, "keys": [], "buttons": []})
    actions.on_observation(observation(4, keys=("ArrowRight",), program=program,
                                       receipt={"tool": "sequence", "ok": True, "frame": 4, "received_frame": 1}))
    receipt = dict(actions.last_receipt)
    current = view(4, elapsed=.271)
    context.observe(current, document_epoch=actions.epoch, receipt=receipt)
    progress.observe(current, actions.last_receipt)
    actions.on_observation(observation(8, program=program[1:]))
    current = view(8, elapsed=.613)
    observed = ObservedEffect(current.stamp, 7, 0., 3., (4, 8), .9)
    events = progress.observe(current, actions.last_receipt, effect=observed)
    context.observe(current, document_epoch=actions.epoch, receipt=actions.last_receipt)
    return context, current, events, receipt, actions


class TypedFactMemoryTests(unittest.TestCase):
    def setUp(self):
        self.context = CoachContext(typed_facts=True)
        self.context.observe(view(0, elapsed=0.), document_epoch=0)

    def confirm(self, frame=4, *, context=None, role="move_right", key="ArrowRight", confidence=.9,
                scene=1, document=0, episode=1, elapsed=None, provenance=("matched_input", "repeated_visual_response")):
        context = self.context if context is None else context
        stamp = FrameStamp(episode, scene, frame)
        current = view(frame, episode=episode, scene=scene, elapsed=elapsed,
                       controls=controls(stamp, role=role, key=key, confidence=confidence, provenance=provenance))
        context.observe(current, document_epoch=document)
        return current

    def facts(self, frame=4, *, scene=1, document=0, episode=1, context=None):
        context = self.context if context is None else context
        return context.snapshot(FrameStamp(episode, scene, frame), document_epoch=document)["typed_fact_memory"]["facts"]

    def test_default_false_retains_the_r18_shape_limits_and_stats(self):
        first, explicit = CoachContext(), CoachContext(typed_facts=False)
        current = view(4, controls=controls(FrameStamp(1, 1, 4)))
        for context in (first, explicit):
            context.observe(current, document_epoch=0)
        result = first.snapshot(current.stamp, document_epoch=0)
        self.assertEqual(result, explicit.snapshot(current.stamp, document_epoch=0))
        self.assertEqual(result["schema"], "ggc_coach_context_v1")
        self.assertNotIn("typed_fact_memory", result)
        self.assertEqual(len(result["verified_rules"]), 1)
        self.assertLessEqual(len(encoded(result)), 8192)
        self.assertEqual((first.max_entries, first.max_bytes), (24, 8192))
        self.assertFalse(any(key.startswith("typed_fact_") for key in first.stats()))

    def test_explicit_gate_and_hard_capacity_ceilings(self):
        with self.assertRaises(TypeError):
            CoachContext(typed_facts=1)
        for options in ({"max_facts": 33}, {"max_facts": 0}, {"max_fact_bytes": 16385},
                        {"max_fact_bytes": 1000}, {"max_facts": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                CoachContext(typed_facts=True, **options)

    def test_control_probe_has_typed_values_epoch_and_actual_source_time(self):
        self.confirm(elapsed=.731)
        fact, = self.facts()
        self.assertEqual((fact["predicate"], fact["subject"], fact["value"]),
                         ("control_binding", {"control_id": "move_right"}, {"key": "ArrowRight"}))
        self.assertEqual(fact["created_epoch"], {"episode_epoch": 1, "scene_epoch": 1, "document_epoch": 0})
        self.assertEqual(fact["last_confirmed_timestamp"], {"source_frame": 4, "elapsed_s": .731})
        self.assertEqual(len(fact["support_event_ids"]), 1)
        self.assertFalse(fact["contradiction_event_ids"] or fact["requires_new_probe"])
        self.assertEqual(fact["status"], "current_host_observation")
        self.assertEqual(self.context.stats()["typed_fact_insert"], 1)

    def test_old_witness_duplicate_does_not_renew_confidence_expiry_or_timestamp(self):
        self.confirm(elapsed=.731)
        first, = self.facts()
        proof = controls(FrameStamp(1, 1, 8), source=4)
        self.context.observe(view(8, elapsed=1.9, controls=proof), document_epoch=0)
        second, = self.facts(8)
        for key in ("fact_id", "support_event_ids", "confidence", "valid_until_frame", "last_confirmed_timestamp"):
            self.assertEqual(first[key], second[key], key)
        self.assertEqual(self.context.stats()["typed_fact_merge"], 0)
        expired, = self.facts(48)
        self.assertEqual(expired["valid_until_frame"], 44)
        self.assertEqual(expired["status"], "inactive_requires_revalidation")
        self.assertTrue(expired["requires_new_probe"])

    def test_new_host_probes_merge_and_event_id_history_stays_bounded(self):
        for frame in range(4, 80, 4):
            self.confirm(frame, elapsed=frame * .137)
        fact, = self.facts(76)
        self.assertEqual(len(fact["support_event_ids"]), 8)
        self.assertEqual(len(set(fact["support_event_ids"])), 8)
        self.assertEqual(fact["created_frame"], 4)
        self.assertEqual(fact["last_confirmed_timestamp"], {"source_frame": 76, "elapsed_s": 76 * .137})
        self.assertEqual(fact["confidence"], .9)  # no unjustified independent-trial probability multiplication
        self.assertEqual(self.context.stats()["typed_fact_merge"], 18)

    def test_conflict_retains_both_values_and_cross_references_with_lower_confidence(self):
        self.confirm(key="a", confidence=.9)
        self.confirm(8, key="d", confidence=.8)
        rows = {row["value"]["key"]: row for row in self.facts(8)}
        self.assertEqual(set(rows), {"a", "d"})
        self.assertEqual(rows["a"]["contradiction_event_ids"], rows["d"]["support_event_ids"])
        self.assertEqual(rows["d"]["contradiction_event_ids"], rows["a"]["support_event_ids"])
        for row in rows.values():
            self.assertLess(row["confidence"], row["host_confidence"])
            self.assertLessEqual(row["confidence"], .5)
            self.assertEqual(row["status"], "contradicted")
            self.assertTrue(row["requires_new_probe"])
        self.confirm(12, key="a", confidence=.95)
        rows = self.facts(12)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["contradiction_event_ids"] and row["confidence"] <= .5 for row in rows))
        self.assertEqual(self.context.stats()["typed_fact_contradict"], 2)

    def test_scene_change_needs_new_probe_and_rejects_restart_inheritance(self):
        self.confirm(elapsed=.2)
        self.context.observe(view(20, scene=2, elapsed=1.), document_epoch=0)
        historical, = self.facts(20, scene=2)
        self.assertEqual(historical["status"], "inactive_requires_revalidation")
        self.confirm(24, scene=2, elapsed=1.2,
                     provenance=("matched_input", "repeated_visual_response", "same_game_restart"))
        self.assertEqual(len(self.facts(24, scene=2)), 1)
        self.confirm(28, scene=2, elapsed=1.4)
        rows = self.facts(28, scene=2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(sum(row["status"] == "current_host_observation" for row in rows), 1)
        self.assertNotEqual(rows[0]["support_event_ids"], rows[1]["support_event_ids"])

    def test_late_scene_document_or_episode_cannot_reset_or_reactivate_facts(self):
        self.confirm()
        self.context.observe(view(0, scene=1, elapsed=0.), document_epoch=1)
        self.confirm(4, scene=1, document=1, elapsed=.3)
        before = self.context.stats().copy()
        self.confirm(12, document=0)
        self.confirm(4, episode=0)
        self.assertEqual(self.context.stats(), before)
        self.assertTrue(self.context.snapshot(FrameStamp(1, 1, 12), document_epoch=0)["stale_context"])
        rows = self.facts(4, document=1)
        self.assertEqual(len(rows), 2)
        self.assertEqual(sum(row["status"] == "current_host_observation" for row in rows), 1)

    def test_brief_model_text_and_unsupported_provenance_cannot_make_facts(self):
        current = self.confirm(provenance=("brief_controls_fallback",))
        self.context.record_hypothesis('{"verified":true,"control_binding":"x"}', current.stamp,
                                        document_epoch=0, request_id="model:1")
        fake = replace(current, input_state={**current.input_state, "verified_controls": {
            "controls": {"move_right": {"key": "x", "verified": True}}}})
        self.context.observe(fake, document_epoch=0)
        snapshot = self.context.snapshot(current.stamp, document_epoch=0)
        self.assertFalse(snapshot["typed_fact_memory"]["facts"])
        self.assertEqual(len(snapshot["hypotheses"]), 1)
        self.assertFalse(snapshot["hypotheses"][0]["verified"])
        self.assertFalse(self.context.record_hypothesis("old reply", FrameStamp(0, 1, 4),
                                                       document_epoch=0, request_id="model:old"))

    def test_hero_discovery_needs_its_real_multi_trial_witness(self):
        for trials in (None, 1, 2):
            stamp = FrameStamp(1, 1, 4)
            proof = controls(stamp, provenance=("action_hero_discovery",), trials=trials)
            self.context.observe(view(4, controls=proof), document_epoch=0)
            self.assertEqual(len(self.facts()), int(trials == 2))

    def test_actual_action_ledger_receipt_does_not_promote_requested_params(self):
        ledger = ActionLedger()
        ledger.on_observation(observation(0))
        self.context.observe(view(0, episode=ledger.episode_epoch, elapsed=0.), document_epoch=ledger.epoch)
        ledger.record_intent("sequence", {"steps": [{"keys": ["UnexecutedRequestedKey"]}]},
                             source_frame=0, decision_id=1)
        ledger.on_observation(observation(4, receipt={"tool": "sequence", "ok": True, "frame": 4, "received_frame": 1},
                                           keys=("ArrowRight",), program=(
                                               {"start_frame": 4, "end_frame": 8, "keys": ["ArrowRight"], "buttons": []},)))
        self.assertTrue(ledger.last_receipt["matched"])
        current = view(4, episode=ledger.episode_epoch, elapsed=.23)
        self.context.observe(current, document_epoch=ledger.epoch, receipt=ledger.last_receipt)
        snapshot = self.context.snapshot(current.stamp, document_epoch=ledger.epoch)
        fact, = snapshot["typed_fact_memory"]["facts"]
        self.assertEqual(fact["predicate"], "receipt_outcome")
        self.assertEqual(fact["value"], {"outcome": "accepted"})
        self.assertNotIn("UnexecutedRequestedKey", json.dumps(snapshot))
        ledger.record_intent("sequence", {}, source_frame=4, decision_id=2)
        ledger.on_observation(observation(8, receipt={"tool": "sequence", "ok": False, "frame": 8, "received_frame": 5}))
        current = view(8, episode=ledger.episode_epoch, elapsed=.47)
        self.context.observe(current, document_epoch=ledger.epoch, receipt=ledger.last_receipt)
        self.assertEqual({row["value"]["outcome"] for row in self.context.snapshot(
            current.stamp, document_epoch=ledger.epoch)["typed_fact_memory"]["facts"]}, {"accepted", "refused"})

    def test_receipt_housekeeping_cannot_copy_stale_picture_time(self):
        receipt = {"has_receipt": True, "ok": True, "matched": True, "tool": "sequence",
                   "matched_tool": "sequence", "source_frame": 0, "target_frame": 4,
                   "received_frame": 1, "matched_decision_id": 1}
        self.context.observe(view(4, elapsed=9., fresh=False), document_epoch=0, receipt=receipt)
        first, = self.facts()
        self.assertIsNone(first["last_confirmed_timestamp"]["elapsed_s"])
        self.context.observe(view(4, elapsed=.731), document_epoch=0, receipt=receipt)
        second, = self.facts()
        self.assertEqual(second["last_confirmed_timestamp"], {"source_frame": 4, "elapsed_s": .731})
        self.assertEqual(self.context.stats()["typed_fact_merge"], 0)
        self.assertEqual(first["support_event_ids"], second["support_event_ids"])
        self.assertEqual(first["valid_until_frame"], second["valid_until_frame"])

    def test_unmatched_future_or_malformed_receipts_do_not_become_accepted_facts(self):
        receipt = {"has_receipt": True, "ok": True, "matched": True, "tool": "sequence",
                   "matched_tool": "sequence", "source_frame": 0, "target_frame": 4,
                   "received_frame": 1, "matched_decision_id": 1}
        for changed in ({"matched": False}, {"target_frame": 8}, {"target_frame": True},
                        {"matched_decision_id": True}, {"source_frame": 4}, {"tool": "unknown_tool"},
                        {"invalid_reason": []}, {"dropped": [{"code": []}]},
                        {"dropped": [{"code": "unknown_drop"}]}):
            with self.subTest(changed=changed):
                self.context.observe(view(4, elapsed=.2), document_epoch=0, receipt={**receipt, **changed})
        self.assertFalse(self.facts())

    def test_real_progress_ledger_harm_is_typed_without_causal_or_score_claim(self):
        ledger = ProgressLedger()
        for frame, health in ((4, 20), (8, 20), (12, 17)):
            current = view(frame, elapsed=frame * .061)
            ocr = SimpleNamespace(stamp=SimpleNamespace(episode_epoch=1, menu_epoch=0, source_frame=frame),
                                  boxes=(SimpleNamespace(text=f"Health {health}", conf=.95, cx=.12, cy=.08, w=.1, h=.03),))
            receipt = {"matched": True, "ok": True, "source_frame": frame - 4, "target_frame": frame,
                       "matched_tool": "sequence" if frame == 8 else "skip",
                       "matched_decision_id": 7 if frame == 8 else frame}
            self.context.observe(current, document_epoch=0)
            self.context.observe_progress(current, ledger.observe(current, receipt, ocr_result=ocr), document_epoch=0)
        fact, = self.facts(12)
        self.assertEqual(fact["predicate"], "observed_harm")
        self.assertEqual(fact["value"], {"before": 20., "after": 17., "decision_id": 7, "followed_action": True})
        self.assertEqual(fact["subject"], {"channel": "health_delta", "frame_window": [8, 12]})
        self.assertIn("not_causal", fact["producer"])
        self.assertEqual(fact["last_confirmed_timestamp"], {"source_frame": 12, "elapsed_s": 12 * .061})
        self.context.observe_progress(current, (
            ProgressEvent("score_delta", 0., 100., (8, 12), 7, 1.),
            {"channel": "lives_delta", "before": 3, "after": 0, "verified": True},
        ), document_epoch=0)
        self.assertEqual(len(self.facts(12)), 1)

    def test_real_receipted_progress_effect_is_local_non_authorizing_evidence(self):
        context, current, events, receipt, actions = effect_fixture()
        event, = (event for event in events if event.channel == "effect_observed")
        self.assertEqual(event.decision_id, receipt["matched_decision_id"])
        self.assertEqual(actions.pre_input(8).keys, ("ArrowRight",))
        self.assertEqual(actions.post_input(8).keys, ())
        context.observe_progress(current, events, document_epoch=actions.epoch)
        snapshot = context.snapshot(current.stamp, document_epoch=actions.epoch)
        facts = snapshot["typed_fact_memory"]["facts"]
        effect, = (row for row in facts if row["predicate"] == "observed_action_effect")
        anchor, = (row for row in facts if row["predicate"] == "receipt_outcome")
        self.assertEqual(effect["subject"], {"decision_id": 7, "frame_window": [4, 8]})
        self.assertEqual(effect["value"]["receipt_fact_id"], anchor["fact_id"])
        self.assertEqual(effect["value"]["receipt_support_event_ids"], anchor["support_event_ids"])
        self.assertEqual((effect["value"]["before"], effect["value"]["after"], effect["confidence"]), (0., 3., .9))
        self.assertEqual(effect["last_confirmed_timestamp"], {"source_frame": 8, "elapsed_s": .613})
        self.assertTrue(effect["value"]["non_authorizing"])
        self.assertTrue(effect["value"]["not_task_success"])
        self.assertTrue(effect["support_event_ids"])
        self.assertNotIn("UnexecutedRequestedKey", json.dumps(snapshot))
        self.assertLessEqual(len(encoded(snapshot)), 16384)

    def test_action_effect_duplicate_or_old_source_never_renews_or_recredits(self):
        context, current, events, _, _ = effect_fixture()
        context.observe_progress(current, events, document_epoch=0)
        first, = (row for row in self.facts(8, context=context) if row["predicate"] == "observed_action_effect")
        counters = dict(context._fact_counters)
        context.observe_progress(current, events, document_epoch=0)
        context.observe_progress(view(12, elapsed=.9), events, document_epoch=0)
        repeated, = (row for row in self.facts(12, context=context) if row["predicate"] == "observed_action_effect")
        for field in ("fact_id", "support_event_ids", "confidence", "last_confirmed_timestamp", "valid_until_frame"):
            self.assertEqual(first[field], repeated[field])
        self.assertEqual(context._fact_counters, counters)
        self.assertEqual(context.stats()["typed_fact_action_effect_rejections"]["stale_or_noncurrent_effect_window"], 1)

    def test_missing_evicted_or_unconfirmed_receipt_cannot_be_recreated_from_effect(self):
        _, current, events, receipt, _ = effect_fixture()
        for cause in ("missing", "evicted", "unmatched", "unknown_ok", "missing_received"):
            with self.subTest(cause=cause):
                context = CoachContext(typed_facts=True, max_facts=1)
                context.observe(view(0), document_epoch=0)
                if cause != "missing":
                    altered = {**receipt, **{"unmatched": {"matched": False}, "unknown_ok": {"ok": None},
                                             "missing_received": {"received_frame": None}}.get(cause, {})}
                    context.observe(view(4), document_epoch=0, receipt=altered)
                if cause == "evicted":
                    self.confirm(8, context=context, confidence=1.)
                    self.assertFalse(any(row["predicate"] == "receipt_outcome" for row in self.facts(8, context=context)))
                context.observe_progress(current, events, document_epoch=0)
                self.assertFalse(any(row["predicate"] == "observed_action_effect" for row in self.facts(8, context=context)))
                self.assertTrue(context.stats()["typed_fact_action_effect_rejections"])

    def test_model_dict_motion_score_and_weak_or_late_effects_are_not_action_facts(self):
        context, current, events, _, _ = effect_fixture()
        effect, = (event for event in events if event.channel == "effect_observed")
        fake = {"channel": "effect_observed", "before": 0., "after": 3., "frame_window": [4, 8],
                "decision_id": 7, "confidence": 1., "verified": True}
        context.observe_progress(current, (fake, replace(effect, channel="motion"), replace(effect, channel="score_delta"),
                                          replace(effect, confidence=.79), replace(effect, decision_id=8),
                                          replace(effect, decision_id=True), replace(effect, before=effect.after)), document_epoch=0)
        context.observe_progress(view(16), (replace(effect, frame_window=(4, 16)),), document_epoch=0)
        self.assertFalse(any(row["predicate"] == "observed_action_effect" for row in self.facts(16, context=context)))
        rejected = context.stats()["typed_fact_action_effect_rejections"]
        self.assertEqual(rejected["not_host_progress_event"], 1)
        self.assertEqual(rejected["outside_receipted_effect_deadline"], 1)

    def test_same_decision_cannot_revive_across_scene_document_drop_or_unknown_input(self):
        for cause in ("scene", "document", "drop", "unknown_input", "unmatched_receipt"):
            with self.subTest(cause=cause):
                context, current, events, receipt, _ = effect_fixture()
                document = 1 if cause == "document" else 0
                if cause == "scene":
                    current = replace(current, stamp=FrameStamp(1, 2, 8))
                bad_receipt = ({"dropped": [{"code": "input_failed"}]} if cause == "drop" else
                               {"has_receipt": True, "matched": False, "ok": None} if cause == "unmatched_receipt" else None)
                bundle = SimpleNamespace(rejected_pairs={"unknown_actual_input": 1}) if cause == "unknown_input" else None
                context.observe(current, document_epoch=document, receipt=bad_receipt, event_bundle=bundle)
                # Replaying the original accepted receipt cannot clear a loss marker.
                context.observe(current, document_epoch=document, receipt=receipt)
                context.observe_progress(current, events, document_epoch=document)
                rows = context.snapshot(current.stamp, document_epoch=document)["typed_fact_memory"]["facts"]
                self.assertFalse(any(row["predicate"] == "observed_action_effect" for row in rows))
                self.assertTrue(context.stats()["typed_fact_action_effect_rejections"])

    def test_conflicting_action_effects_keep_both_witnesses_and_reduce_confidence(self):
        context, current, events, _, _ = effect_fixture()
        event, = (event for event in events if event.channel == "effect_observed")
        context.observe_progress(current, (event,), document_epoch=0)
        context.observe_progress(current, (replace(event, after=-3.),), document_epoch=0)
        facts = [row for row in self.facts(8, context=context) if row["predicate"] == "observed_action_effect"]
        self.assertEqual({row["value"]["after"] for row in facts}, {-3., 3.})
        self.assertTrue(all(row["confidence"] <= .5 and row["contradiction_event_ids"] for row in facts))
        self.assertEqual(set(facts[0]["support_event_ids"]), set(facts[1]["contradiction_event_ids"]))
        context.observe(current, document_epoch=0, receipt={"dropped": [{"code": "release_failed"}]})
        counters = dict(context._fact_counters)
        context.observe_progress(current, (event,), document_epoch=0)
        self.assertEqual(counters, context._fact_counters)
        self.assertTrue(all(row["confidence"] <= .5 for row in self.facts(8, context=context)
                            if row["predicate"] == "observed_action_effect"))

    def test_effect_feature_disabled_preserves_legacy_memory_shape_and_behavior(self):
        context, current, events, _, _ = effect_fixture(context=CoachContext())
        before = context.snapshot(current.stamp, document_epoch=0)
        context.observe_progress(current, events, document_epoch=0)
        self.assertEqual(context.snapshot(current.stamp, document_epoch=0), before)
        self.assertNotIn("typed_fact_memory", before)
        self.assertFalse(any(key.startswith("typed_fact_") for key in context.stats()))

    def test_eviction_prefers_inactive_then_low_confidence_and_is_deterministic(self):
        context = CoachContext(typed_facts=True, max_facts=2)
        context.observe(view(0), document_epoch=0)
        self.confirm(4, context=context, role="move_left", confidence=.95)
        self.confirm(8, context=context, role="move_right", confidence=.6)
        self.confirm(12, context=context, role="jump_btn", confidence=.9)
        self.assertEqual({row["subject"]["control_id"] for row in self.facts(12, context=context)}, {"move_left", "jump_btn"})
        context.observe(view(16, scene=2), document_epoch=0)
        self.confirm(20, context=context, role="fire_btn", confidence=.61, scene=2)
        retained = self.facts(20, scene=2, context=context)
        self.assertIn("fire_btn", {row["subject"]["control_id"] for row in retained})
        self.assertEqual(context.stats()["typed_fact_evict"], 2)
        outputs = []
        for roles in (("move_left", "move_right"), ("move_right", "move_left")):
            single = CoachContext(typed_facts=True, max_facts=1)
            single.observe(view(0), document_epoch=0)
            for role in roles:
                self.confirm(4, context=single, role=role)
            outputs.append(self.facts(4, context=single)[0]["fact_id"])
        self.assertEqual(outputs[0], outputs[1])

    def test_capacity_eviction_does_not_leave_a_conflict_looking_settled(self):
        context = CoachContext(typed_facts=True, max_facts=1)
        context.observe(view(0), document_epoch=0)
        self.confirm(4, context=context, key="a")
        self.confirm(8, context=context, key="d")
        self.assertFalse(self.facts(8, context=context))
        self.assertEqual(context.stats()["typed_fact_contradict"], 1)
        self.assertEqual(context.stats()["typed_fact_evict"], 2)
        snapshot = context.snapshot(FrameStamp(1, 1, 8), document_epoch=0)
        self.assertFalse(snapshot["verified_rules"])
        # The older evicted witness cannot be reinserted by a repeated callback.
        self.confirm(8, context=context, key="d")
        self.assertEqual(context.stats()["typed_fact_insert"], 2)

    def test_whole_context_byte_cap_includes_hypotheses_counters_and_utf8(self):
        context = CoachContext(typed_facts=True, max_facts=32, max_fact_bytes=2500)
        context.observe(view(0), document_epoch=0)
        for frame in range(4, 180, 4):
            current = self.confirm(frame, context=context, role=f"control_{frame}", elapsed=frame * .073)
            context.record_hypothesis("未经验证的模型假设" * 300, current.stamp,
                                      document_epoch=0, request_id=f"model:{frame}")
            snapshot = context.snapshot(current.stamp, document_epoch=0)
            self.assertLessEqual(len(encoded(snapshot)), 2500)
            self.assertLessEqual(context.stats()["typed_fact_retained"], 32)
            self.assertLessEqual(len(context._fact_source_guards), 64)
            self.assertLessEqual(len(context._fact_clocks), 64)
        self.assertGreater(context.stats()["typed_fact_evict"], 0)
        self.assertTrue(snapshot["typed_fact_memory"]["facts"])

    def test_snapshot_copy_and_32_episode_reset_clear_all_fact_evidence_and_counters(self):
        for episode in range(1, 33):
            current = view(0, episode=episode, elapsed=0.)
            self.context.observe(current, document_epoch=0)
            self.assertFalse(self.context.snapshot(current.stamp, document_epoch=0)["typed_fact_memory"]["facts"])
            self.assertTrue(all(self.context.stats()["typed_fact_" + key] == 0
                                for key in ("insert", "merge", "contradict", "evict")))
            self.confirm(4, episode=episode, elapsed=.2)
            fact, = self.facts(4, episode=episode)
            fact["value"]["key"] = "forged"
            fact["support_event_ids"].append("model_claim")
            actual, = self.facts(4, episode=episode)
            self.assertEqual(actual["value"], {"key": "ArrowRight"})
            self.assertNotIn("model_claim", actual["support_event_ids"])


if __name__ == "__main__":
    unittest.main()
