"""Hand-counted exposure accounting over the real ActionLedger implementation.

The observations below are CPU contract fixtures, not an official game harness,
model inference or scores. No gga substitute is installed or imported.
"""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from src.action_ledger import ActionLedger
from src.game_compiler.control_metrics import ControlMetrics


def action(key="d", duration=4):
    return SimpleNamespace(tool="sequence", params={"steps": [
        {"keys": [key], "buttons": [], "duration_frames": duration},
        {"keys": [], "buttons": [], "duration_frames": 0},
    ]})


def program(start=4, end=8, key="d"):
    return [{"keys": [key], "buttons": [], "start_frame": start, "end_frame": end},
            {"keys": [], "buttons": [], "start_frame": end, "end_frame": end + 200}]


def receipt(target=4, received=1, **changes):
    return {"tool": "sequence", "ok": True, "frame": target, "received_frame": received, **changes}


class Session:
    def __init__(self, max_frames=600):
        self.ledger = ActionLedger(max_frames=max_frames)
        self.metrics = ControlMetrics()
        self.observe(0)

    def observe(self, frame, *, keys=(), steps=(), verdict=None, held=None):
        obs = SimpleNamespace(frame=frame, elapsed_s=frame / 20, info={"grid_frames": 4},
                              held={"keys": list(keys), "buttons": [], "pointer": None} if held is None else held,
                              program=deepcopy(steps), last_action=deepcopy(verdict or {}), program_left_s=0)
        self.ledger.on_observation(obs)
        self.metrics.observe(self.ledger, frame)

    def dispatch(self, action_, *, decision=1, source=0, model=True, lease=4, metrics=True):
        self.ledger.record_intent(action_.tool, action_.params, source_frame=source, decision_id=decision)
        if metrics:
            self.metrics.dispatched(action_, decision, source, 4, model_owned=model, lease_frames=lease)

    def model_start(self, duration=4, *, verdict=None):
        self.dispatch(action(duration=duration), lease=duration)
        self.observe(4, keys=("d",), steps=program(end=4 + duration),
                     verdict=receipt() if verdict is None else verdict)


class ControlMetricsTests(unittest.TestCase):
    def assert_frames(self, session, denominator, confirmed, unknown=0):
        stats = session.metrics.stats()
        self.assertEqual(stats["observed_episode_frames"], denominator)
        self.assertEqual(stats.get("receipt_confirmed_model_frames", 0), confirmed)
        self.assertEqual(stats.get("model_exposure_unknown_frames", 0), unknown)
        self.assertAlmostEqual(stats["receipt_confirmed_input_coverage"], confirmed / denominator if denominator else 0)

    def test_zero_event_report_has_explicit_zero_counters(self):
        for report in (ControlMetrics().stats(), Session().metrics.stats()):
            for name in ("observed_episode_frames", "receipt_confirmed_model_frames",
                         "model_exposure_unknown_frames", "model_dispatched", "model_receipts_accepted",
                         "model_receipts_unconfirmed", "untracked_owner_changes", "reply_age_frames_total"):
                with self.subTest(name=name):
                    self.assertIn(name, report)
                    self.assertIs(type(report[name]), int)
                    self.assertEqual(report[name], 0)
            self.assertEqual(report["receipt_confirmed_input_coverage"], 0.)
            self.assertEqual(report["coverage_definition"], "known_model_input_frames/observed_episode_frames")

    def test_proposal_with_no_accepted_receipt_grants_no_exposure(self):
        session = Session()
        session.dispatch(action())
        session.observe(4, keys=("d",), steps=program())
        session.observe(8, steps=program()[1:])
        self.assert_frames(session, 8, 0)
        self.assertEqual(session.metrics.stats()["model_receipts_unconfirmed"], 1)

    def test_missing_first_target_receipt_waits_until_boundary_has_passed(self):
        session = Session()
        session.dispatch(action())
        session.observe(4, keys=("d",), steps=program())
        self.assertIsNotNone(session.metrics.pending)
        self.assertEqual(session.metrics.stats()["model_receipts_unconfirmed"], 0)
        session.observe(4, keys=("d",), steps=program())
        self.assertIsNotNone(session.metrics.pending)
        self.assert_frames(session, 4, 0)
        session.observe(8, steps=program()[1:])
        self.assertIsNone(session.metrics.pending)
        self.assertEqual(session.metrics.stats()["model_receipts_unconfirmed"], 1)

    def test_duplicate_old_refusal_does_not_consume_a_new_pending_action(self):
        session = Session()
        session.model_start(duration=12)
        session.dispatch(action(duration=8), decision=2, source=4, lease=8)
        session.observe(4, keys=("d",), steps=program(end=16), verdict=receipt(ok=False))
        self.assertEqual(session.metrics.pending.decision_id, 2)
        self.assertEqual(session.metrics.stats()["model_receipts_unconfirmed"], 0)
        session.observe(8, keys=("d",), steps=program(8, 16), verdict=receipt(8, 5, replaced=True))
        session.observe(12, keys=("d",), steps=program(8, 16))
        self.assert_frames(session, 12, 8)
        self.assertEqual(session.metrics.stats()["model_receipts_accepted"], 2)

    def test_duplicate_input_loss_cuts_authority_without_adding_frames(self):
        session = Session()
        session.model_start(duration=12)
        session.observe(4, verdict={"dropped": [{"code": "input_failed"}]})
        self.assertIsNone(session.metrics.active)
        self.assert_frames(session, 4, 0)
        session.observe(8, keys=("d",), steps=program(end=16))
        self.assert_frames(session, 8, 0)
        self.assertEqual(session.metrics.stats()["model_receipts_accepted"], 1)

    def test_late_raw_receipt_without_ledger_match_stays_a_lower_bound(self):
        session = Session()
        session.dispatch(action())
        session.observe(4, keys=("d",), steps=program())
        # The actual ActionLedger has already cleared its intent on the first
        # advancing packet. A raw late receipt cannot establish model ownership.
        session.observe(4, keys=("d",), steps=program(), verdict=receipt())
        self.assertFalse(session.ledger.last_receipt["matched"])
        self.assertIsNotNone(session.metrics.pending)
        session.observe(8, steps=program()[1:])
        self.assert_frames(session, 8, 0)
        self.assertEqual(session.metrics.stats()["model_receipts_accepted"], 0)
        self.assertEqual(session.metrics.stats()["model_receipts_unconfirmed"], 1)

    def test_target_pixel_precedes_input_and_release_pixel_still_counts(self):
        session = Session()
        session.model_start()
        self.assertEqual(session.ledger.pre_input(4).keys, ())
        self.assertEqual(session.ledger.post_input(4).keys, ("d",))
        self.assert_frames(session, 4, 0)
        session.observe(8, steps=program()[1:])
        self.assertEqual(session.ledger.pre_input(8).keys, ("d",))
        self.assertEqual(session.ledger.post_input(8).keys, ())
        # Only f5, f6, f7 and the pre-input drawing of f8 were model-controlled.
        self.assert_frames(session, 8, 4)
        session.observe(12)
        self.assert_frames(session, 12, 4)

    def test_expected_matched_replaced_flag_does_not_discard_real_exposure(self):
        session = Session()
        session.model_start(verdict=receipt(replaced=True))
        session.observe(8, steps=program()[1:])
        self.assert_frames(session, 8, 4)
        self.assertEqual(session.metrics.stats()["model_receipts_accepted"], 1)

    def test_baseline_owner_replacing_same_key_cuts_at_pre_input_boundary(self):
        session = Session()
        session.model_start(duration=12)
        session.dispatch(action(duration=8), decision=2, source=4, model=False, lease=8)
        session.observe(8, keys=("d",), steps=program(8, 16), verdict=receipt(8, 5, replaced=True))
        session.observe(12, keys=("d",), steps=program(8, 16))
        # f5..f8 belong to the old model; f9..f12 use identical keys but a baseline owner.
        self.assert_frames(session, 12, 4)
        self.assertIsNone(session.metrics.active)

    def test_untracked_external_owner_cuts_even_if_its_keys_match(self):
        session = Session()
        session.model_start(duration=12)
        session.dispatch(action(duration=8), decision=2, source=4, lease=8, metrics=False)
        session.observe(8, keys=("d",), steps=program(8, 16), verdict=receipt(8, 5, replaced=True))
        session.observe(12, keys=("d",), steps=program(8, 16))
        self.assert_frames(session, 12, 4)
        self.assertEqual(session.metrics.stats()["untracked_owner_changes"], 1)

    def test_unknown_and_dropped_inputs_never_count_as_model_frames(self):
        session = Session()
        session.dispatch(action())
        session.observe(4, held={}, verdict=receipt())
        session.observe(8)
        self.assert_frames(session, 8, 0, 4)
        for code in ("input_failed", "release_failed"):
            with self.subTest(code=code):
                session = Session()
                session.model_start()
                session.observe(8, verdict={"dropped": [{"code": code}]})
                self.assert_frames(session, 8, 0, 4)
                self.assertIsNone(session.metrics.active)

    def test_duplicate_frames_and_receipts_do_not_double_count(self):
        session = Session()
        session.model_start(duration=8)
        session.observe(4, keys=("d",), steps=program(end=12), verdict=receipt())
        session.observe(8, keys=("d",), steps=program(end=12), verdict=receipt())
        session.observe(8, keys=("d",), steps=program(end=12), verdict=receipt())
        self.assert_frames(session, 8, 4)
        self.assertEqual(session.metrics.stats()["model_receipts_accepted"], 1)
        session.observe(12, steps=program(end=12)[1:])
        self.assert_frames(session, 12, 8)

    def test_gap_beyond_retained_ledger_counts_unknown_and_keeps_full_denominator(self):
        session = Session(max_frames=4)
        session.model_start(duration=20)
        session.observe(24, steps=program(end=24)[1:])
        # The real ledger retains f21..f24. f5..f20 (16 frames) were evicted.
        self.assertEqual(session.ledger.pre_input(20).keys_known, False)
        self.assertEqual(session.ledger.pre_input(21).keys, ("d",))
        self.assert_frames(session, 24, 4, 16)

    def test_reload_invalidates_ownership_without_dropping_interval_denominator(self):
        session = Session()
        session.model_start()
        session.observe(8, verdict={"dropped": [{"code": "reload"}]})
        self.assertEqual(session.ledger.epoch, 1)
        self.assert_frames(session, 8, 0, 4)
        self.assertIsNone(session.metrics.active)
        session.observe(12)
        self.assert_frames(session, 12, 0, 4)

    def test_new_episode_clears_all_counters_and_input_ownership(self):
        session = Session()
        session.model_start()
        session.observe(8, steps=program()[1:])
        session.metrics.completion(SimpleNamespace(status="ready", stamp=SimpleNamespace(frame=0)), 8)
        self.assert_frames(session, 8, 4)
        old_episode = session.ledger.episode_epoch
        session.observe(0)
        self.assertEqual(session.ledger.episode_epoch, old_episode + 1)
        self.assertFalse(session.metrics.active)
        self.assertFalse(session.metrics.pending)
        self.assertEqual(session.metrics.stats()["completion_status_counts"], {})
        session.observe(4)
        self.assert_frames(session, 4, 0)

    def test_chosen_action_parameters_are_snapshotted(self):
        session = Session()
        candidate = action()
        session.dispatch(candidate)
        candidate.params["steps"][0]["keys"] = ["a"]
        session.observe(4, keys=("d",), steps=program(), verdict=receipt())
        session.observe(8, steps=program()[1:])
        self.assert_frames(session, 8, 4)

    def test_skip_preserves_owner_but_cannot_create_a_lease(self):
        session = Session()
        skip = SimpleNamespace(tool="skip", params={})
        session.dispatch(skip, model=True)
        session.observe(4, verdict={"tool": "skip", "ok": True, "frame": 4, "received_frame": 1})
        self.assert_frames(session, 4, 0)
        session.dispatch(action(duration=8), decision=2, source=4, lease=8)
        session.observe(8, keys=("d",), steps=program(8, 16), verdict=receipt(8, 5))
        session.dispatch(skip, decision=3, source=8, model=True)
        session.observe(12, keys=("d",), steps=program(8, 16),
                        verdict={"tool": "skip", "ok": True, "frame": 12, "received_frame": 9})
        self.assert_frames(session, 12, 4)

    def test_completion_histograms_accumulate_beyond_sixty_four_samples(self):
        session = Session()
        for index in range(100):
            session.metrics.completion(SimpleNamespace(status="stale", stamp=SimpleNamespace(frame=0)), index)
        stats = session.metrics.stats()
        self.assertEqual(stats["completion_status_counts"]["stale"], 100)
        self.assertEqual(sum(stats["reply_age_frame_bins"].values()), 100)
        self.assertEqual(stats["reply_age_frames_total"], sum(range(100)))


if __name__ == "__main__":
    unittest.main()
