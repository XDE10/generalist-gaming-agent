from __future__ import annotations

import unittest

from src.game_compiler.contracts import FrameStamp, FrameView, TriState
from src.game_compiler.progress import NumericHUDTracker, ProgressEvent, ProgressLedger, SkillPortfolioBandit
from src.game_compiler.router import UUBRRouter
from src.ocr_helper import OCRBox, OCRResult, OCRStamp


def _view(frame, *, scene=1, episode=1, danger=TriState.FALSE):
    return FrameView(FrameStamp(episode, scene, frame), (800, 480), frozenset(), (), {
        "gameplay_confirmed": TriState.TRUE, "hazard_imminent": danger,
    }, {}, {})


def _box(text, x=.15, y=.1, conf=.96, width=.09):
    return OCRBox(text, conf, x, y, width, .028)


def _ocr(frame, *boxes, episode=1, menu=1):
    return OCRResult(OCRStamp(episode, menu, frame), boxes, .8)


def _receipt(frame, tool="skip", decision=None):
    return {"matched": True, "ok": True, "target_frame": frame, "source_frame": frame - 4,
            "matched_tool": tool, "matched_decision_id": frame if decision is None else decision}


class NumericHUDTrackerTests(unittest.TestCase):
    def test_matches_inline_and_split_edge_counters(self):
        tracker = NumericHUDTracker()
        start = _ocr(4, _box("Score: 1,200"), _box("Energy", .4), _box("12", .475, width=.028),
                     _box("HP 20/30", .8))
        end = _ocr(8, _box("Score: 1,220", .152), _box("Energy", .4), _box("9", .475, width=.028),
                   _box("HP 13/30", .8))
        self.assertFalse(tracker.observe(_view(4).stamp, start))
        changes = tracker.observe(_view(12).stamp, end)
        self.assertEqual({event.channel: event.after - event.before for event in changes},
                         {"score_delta": 20, "resource_delta": -3, "health_delta": -7})
        self.assertTrue(all(event.frame_window == (4, 8) and event.decision_id is None for event in changes))
        self.assertFalse(tracker.observe(_view(16).stamp, end))

    def test_ignores_clock_bare_numbers_low_confidence_and_center_text(self):
        tracker = NumericHUDTracker()
        for frame in (4, 8):
            result = _ocr(frame, _box(f"Time: {frame}"), _box(str(frame), .4),
                          _box(f"Score {frame}", .6, conf=.7), _box(f"HP {frame}", .55, .55))
            self.assertFalse(tracker.observe(_view(frame).stamp, result))
        self.assertTrue(all(status is TriState.UNKNOWN for status in tracker.known.values()))

    def test_relocated_and_duplicate_counters_have_no_delta(self):
        tracker = NumericHUDTracker()
        tracker.observe(_view(4).stamp, _ocr(4, _box("Score 10")))
        self.assertFalse(tracker.observe(_view(8).stamp, _ocr(8, _box("Score 20", .55))))
        self.assertFalse(tracker.observe(_view(12).stamp, _ocr(12, _box("Score 30", .55), _box("Score 20", .8))))
        self.assertEqual(tracker.known["score_delta"], TriState.UNKNOWN)

    def test_stale_and_wrong_episode_ocr_cannot_reseed_counter(self):
        tracker = NumericHUDTracker()
        tracker.observe(_view(4).stamp, _ocr(4, _box("Score 100")))
        tracker.observe(_view(24).stamp, _ocr(4, _box("Score 500")))
        self.assertEqual(tracker.known["score_delta"], TriState.UNKNOWN)
        tracker.observe(_view(4, episode=2).stamp, _ocr(4, _box("Score 90")))
        self.assertEqual(tracker.known["score_delta"], TriState.UNKNOWN)
        self.assertFalse(tracker.observe(_view(8, episode=2).stamp, _ocr(8, _box("Score 1"), episode=2)))


class ProgressScoringTests(unittest.TestCase):
    def _baseline(self, first=0, second=0):
        progress = ProgressLedger()
        progress.observe(_view(4), {}, ocr_result=_ocr(4, _box(f"Score {first}")))
        progress.observe(_view(8), _receipt(8, "click", 71), ocr_result=_ocr(8, _box(f"Score {second}")))
        return progress

    def test_positive_score_waits_for_persistence_and_uses_source_window(self):
        progress = self._baseline()
        self.assertFalse(any(event.channel == "score_delta" for event in progress.observe(_view(12), _receipt(12))))
        self.assertFalse(any(event.channel == "score_delta" for event in progress.observe(
            _view(16), _receipt(16), ocr_result=_ocr(12, _box("Score 10")))))
        events = progress.observe(_view(20), _receipt(20), ocr_result=_ocr(16, _box("Score 10")))
        [score] = [event for event in events if event.channel == "score_delta"]
        self.assertEqual((score.before, score.after, score.frame_window, score.decision_id), (0, 10, (8, 12), 71))

    def test_reversed_ocr_spike_never_credits_action(self):
        progress = self._baseline()
        progress.observe(_view(12), _receipt(12), ocr_result=_ocr(12, _box("Score 80")))
        events = progress.observe(_view(16), _receipt(16), ocr_result=_ocr(16, _box("Score 0")))
        self.assertFalse(any(event.channel == "score_delta" and event.decision_id is not None for event in events))

    def test_score_that_drifts_without_input_never_credits_action(self):
        progress = self._baseline(0, 1)
        events = progress.observe(_view(12), _receipt(12), ocr_result=_ocr(12, _box("Score 2")))
        [score] = [event for event in events if event.channel == "score_delta"]
        self.assertIsNone(score.decision_id)

    def test_multiple_actions_drop_and_scene_cut_clear_attribution(self):
        for scenario in ("multiple", "drop", "scene"):
            with self.subTest(scenario=scenario):
                progress = self._baseline()
                receipt = {"dropped": ["reload"]} if scenario == "drop" else _receipt(12, "click", 72)
                scene = 2 if scenario == "scene" else 1
                progress.observe(_view(12, scene=scene), receipt)
                observed = progress.observe(_view(16, scene=scene), _receipt(16),
                                            ocr_result=_ocr(16, _box("Score 10")))
                verified = progress.observe(_view(20, scene=scene), _receipt(20),
                                            ocr_result=_ocr(20, _box("Score 10")))
                self.assertFalse(any(event.channel == "score_delta" and event.decision_id is not None
                                     for event in (*observed, *verified)))


class SkillPortfolioBanditTests(unittest.TestCase):
    def test_stall_penalizes_skill_and_option_then_routes_to_exploration(self):
        bandit = SkillPortfolioBandit(stall_attempts=2, outcome_frames=8)
        for decision, frame in ((1, 4), (2, 16)):
            bandit.record_action(decision, "grid_step", frame, option_id="grid_right")
            bandit.observe((ProgressEvent("action_accepted", 0, 1, (frame, frame + 4), decision, 1),), frame + 4)
            bandit.observe((), frame + 8)
        self.assertTrue(bandit.stalled)
        self.assertLess(bandit.preferences(24)["grid_step"], 0)
        self.assertLess(bandit.preferences(24)["grid_right"], 0)
        router = UUBRRouter()
        self.assertEqual(router.route(_view(24), (), has_valid_macro=True, stalled=True).reason, "skill_stall")
        self.assertEqual(router.route(_view(24, danger=TriState.TRUE), (), has_valid_macro=True,
                                      stalled=True).reason, "high_urgency_local_skill")
        bandit.clear_stall()
        self.assertFalse(bandit.stalled)
        self.assertLess(bandit.preferences(24)["grid_right"], 0)

    def test_only_matched_trials_receive_effect_or_score_credit(self):
        bandit = SkillPortfolioBandit(outcome_frames=8)
        bandit.record_action(1, "aim_and_fire", 0)
        bandit.record_action(2, "reactive_move", 0)
        bandit.record_action(3, "grid_step", 0)
        bandit.observe((ProgressEvent("action_accepted", 0, 1, (0, 4), 1, 1),
                        ProgressEvent("effect_observed", 0, 1, (4, 8), 1, .9),
                        ProgressEvent("action_accepted", 0, 1, (0, 4), 2, 1),
                        ProgressEvent("score_delta", 0, 10, (4, 8), 2, .95),
                        ProgressEvent("score_delta", 0, 15, (4, 8), 3, .95)), 8)
        scores = bandit.preferences(8)
        self.assertGreater(scores["reactive_move"], scores["aim_and_fire"])
        self.assertNotIn("grid_step", scores)
        bandit.reset()
        self.assertFalse(bandit.preferences(8))


if __name__ == "__main__":
    unittest.main()
