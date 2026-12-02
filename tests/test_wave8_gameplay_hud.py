from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.chimera_agent import ChimeraAgent
from src.game_compiler.contracts import FrameStamp, TriState
from src.game_compiler.progress import NumericHUDTracker, ObservedEffect, ProgressEvent, ProgressLedger, SkillPortfolioBandit
from src.ocr_helper import OCRBox, OfflineOCRHelper
from test_ggc_compiler_integration import GGA_ROOT, make_observation, make_screen, perception
from test_wave7_scoring import _box, _ocr, _receipt, _view


class SparseHUDTests(unittest.TestCase):
    def test_stable_hud_channels_and_episode_best_survive_scene_transition(self):
        tracker = NumericHUDTracker()
        tracker.observe(FrameStamp(1, 1, 4), _ocr(
            4, _box("Score 8"), _box("Best Score 12", .28), _box("Lives 3", .4),
            _box("Health 20", .5), _box("Ammo 8", .6), _box("Wave 3", .7),
            _box("Level 5", .8), _box("Objectives 2", .9),
        ))
        first = tracker.readings["score"]
        tracker.observe(FrameStamp(1, 1, 28), None)
        self.assertEqual(tracker.known["score_delta"], TriState.UNKNOWN)
        changes = tracker.observe(FrameStamp(1, 1, 32), _ocr(
            32, _box("Score 15", .164), _box("Best Score 12", .28), _box("Lives 2", .4),
            _box("Health 17", .5), _box("Ammo 7", .6), _box("Wave 4", .7),
            _box("Level 6", .8), _box("Objectives 3", .9),
        ))
        self.assertEqual(
            {ev.channel: ev.after - ev.before for ev in changes},
            {"score_delta": 7, "best_score_delta": 0, "lives_delta": -1, "health_delta": -3,
             "resource_delta": -1, "wave_delta": 1, "level_delta": 1, "objective_count_delta": 1},
        )
        latest = tracker.readings["score"]
        self.assertEqual(first.anchor_id, latest.anchor_id)
        self.assertNotEqual(first.raw_text_hash, latest.raw_text_hash)
        self.assertEqual(tracker.readings["best_score"].monotonicity, "monotone_up")
        self.assertEqual(tracker.best_score, 15)
        self.assertFalse(tracker.observe(FrameStamp(1, 2, 36), _ocr(32, _box("Score 99"))))
        self.assertEqual(tracker.best_score, 15)
        self.assertFalse(tracker.observe(FrameStamp(2, 1, 4), _ocr(4, _box("Score 1"), episode=2)))
        self.assertEqual(tracker.best_score, 1)

    def test_sparse_score_requires_unique_match_and_independent_effect(self):
        for witness, second_action in ((False, False), (True, True), (True, False)):
            with self.subTest(witness=witness, second_action=second_action):
                ledger = ProgressLedger()
                observations = []
                for frame in range(4, 93, 4):
                    prior = (36 <= frame and frame in (36, 64, 92))
                    value = 0 if frame == 36 else 7
                    effect = ObservedEffect(_view(frame).stamp, 19, 0., 1., (40, 44), .94) if witness and frame == 44 else None
                    if frame == 40:
                        receipt = _receipt(frame, "click", 19)
                    elif frame == 48 and second_action:
                        receipt = _receipt(frame, "click", 20)
                    else:
                        receipt = _receipt(frame)
                    result = _ocr(frame - 4, _box(f"Score {value}")) if prior else None
                    observations.extend(ledger.observe(_view(frame), receipt, ocr_result=result, effect=effect))
                gains = [event for event in observations if event.channel == "score_delta"]
                self.assertEqual(len(gains), 1)
                self.assertEqual(gains[0].decision_id, 19 if witness and not second_action else None)
                self.assertEqual(gains[0].frame_window, (32, 60))


class BoundedOCRTests(unittest.TestCase):
    def test_offer_and_poll_return_under_queue_lock_contention(self):
        worker = OfflineOCRHelper()
        self.addCleanup(worker.close)
        with ThreadPoolExecutor(max_workers=1) as caller, worker._state_lock:
            stamp = _ocr(4).stamp
            self.assertIsNone(caller.submit(worker.poll_stamped, 1, 1).result(timeout=.75))
            self.assertFalse(caller.submit(worker.offer, stamp, b"fixture").result(timeout=.75))

    def test_seven_grid_schedule_and_scene_cut_override(self):
        agent = ChimeraAgent(enable_ocr=False)
        self.addCleanup(agent.close)
        scene_cut = 44
        with (
            patch.object(agent.ocr, "offer", return_value=True) as offer,
            patch.object(agent.ocr, "poll_stamped", return_value=_ocr(40)),
            patch.object(agent.ocr, "detect_sync", side_effect=AssertionError("synchronous gameplay OCR")),
        ):
            for frame in range(4, 57, 4):
                read = agent._poll_gameplay_ocr(SimpleNamespace(image=b"fixture"), perception(frame, scene_cut=frame == scene_cut),
                                                frame, 1, 4)
                if frame >= scene_cut:
                    self.assertIsNone(read)
        self.assertEqual([call.args[0].source_frame for call in offer.call_args_list], [4, 32, scene_cut])
        self.assertEqual(agent.telemetry_summary()["gameplay_ocr_requests"], 3)

    def test_plateau_submits_once_and_refusal_keeps_retry_pending(self):
        agent = ChimeraAgent(enable_ocr=False)
        self.addCleanup(agent.close)
        agent._gameplay_observed_frame = 84
        agent._gameplay_ocr_frame = 84
        agent._gameplay_score_changed_frame = 4
        agent._observe_gameplay_hud(_ocr(84, _box("Score 10")), 84, 1)
        with patch.object(agent.ocr, "offer", side_effect=[False, True]) as offer:
            for frame in (88, 92, 96):
                agent._poll_gameplay_ocr(SimpleNamespace(image=b"fixture"), perception(frame), frame, 1, 4)
        self.assertEqual([call.args[0].source_frame for call in offer.call_args_list], [88, 92])

    @unittest.skipUnless((GGA_ROOT / "gga" / "protocol.py").is_file(), "GGA API 1.3 required")
    def test_life_loss_and_current_record_preserved_then_terminal_reenters(self):
        from gga.protocol import Observation, tools

        agent = ChimeraAgent(enable_ocr=False)
        self.addCleanup(agent.close)
        agent.bootstrap.active = False
        agent.mod._last_small_bgr = make_screen()
        agent.mod.update = lambda obs, **_: perception(obs.frame)
        retry = OCRBox("Retry", .97, .5, .6, .12, .05)
        states = {
            4: (OCRBox("You died", .96, .5, .4, .23, .08), retry, _box("Lives 2")),
            8: (OCRBox("Final Score 15", .96, .5, .4, .23, .08), retry,
                _box("Score 15"), _box("Best Score 10", .3)),
            12: (OCRBox("Game Over", .96, .5, .4, .23, .08), retry),
        }
        agent._poll_gameplay_ocr = lambda obs, state, frame, epoch, cadence: _ocr(frame, *states[frame], episode=epoch)
        previous = None
        for frame in (4, 8, 12):
            obs = Observation(**vars(make_observation(frame, previous, controls="Click Retry after game over.")))
            result = agent.step(obs, tools(320, 180))
            if frame < 12:
                self.assertEqual(agent.bootstrap.reentry_count, 0)
                self.assertFalse(agent.bootstrap.active)
            previous = result
        self.assertEqual(result.tool, "click")
        self.assertEqual(agent.bootstrap.reentry_count, 1)
        self.assertEqual(agent.telemetry_summary()["terminal_reentries"], 1)
        self.assertEqual(agent.telemetry_summary()["hud_best_score"], 15)

    def test_terminal_heading_needs_distinct_current_witnesses(self):
        agent = ChimeraAgent(enable_ocr=False)
        self.addCleanup(agent.close)
        heading = OCRBox("Game Over", .96, .5, .4, .23, .08)
        self.assertFalse(agent._terminal_screen(_ocr(4, heading), 4))
        self.assertFalse(agent._terminal_screen(_ocr(4, heading), 4))
        self.assertTrue(agent._terminal_screen(_ocr(8, heading), 4))


class DiscountedBanditTests(unittest.TestCase):
    def test_shadow_isolated_and_single_reward_shrinks_then_decays(self):
        for mode in ("shadow", "active"):
            with self.subTest(mode=mode):
                bandit = SkillPortfolioBandit(mode=mode)
                bandit.record_action(1, "aim_and_fire", 4, option_id="reward", context="aiming")
                bandit.observe((ProgressEvent("action_accepted", 0., 1., (4, 8), 1, 1.),
                                ProgressEvent("score_delta", 0., 1., (8, 12), 1, .96)), 12)
                learned = bandit.shadow_preferences(12, context="aiming")["reward"]
                self.assertGreater(learned, 0.)
                self.assertLess(learned, .07)
                self.assertLess(bandit.shadow_preferences(252, context="aiming")["reward"], learned)
                self.assertEqual(bandit.preferences(12, context="aiming") != {}, mode == "active")
                self.assertEqual(bandit.shadow_preferences(12, context="grid"), {})

    def test_health_loss_blocks_reward_and_shadow_stall_does_not_drive_policy(self):
        bandit = SkillPortfolioBandit(mode="shadow", stall_attempts=1)
        bandit.record_action(1, "aim_and_fire", 4)
        bandit.observe((ProgressEvent("action_accepted", 0., 1., (4, 8), 1, 1.),
                        ProgressEvent("score_delta", 0., 2., (8, 12), 1, .96),
                        ProgressEvent("lives_delta", 2., 1., (8, 12), 1, .96)), 12)
        self.assertTrue(bandit.shadow_stalled)
        self.assertFalse(bandit.stalled)
        self.assertLess(bandit.shadow_preferences(12)["aim_and_fire"], 0.)


if __name__ == "__main__":
    unittest.main()
