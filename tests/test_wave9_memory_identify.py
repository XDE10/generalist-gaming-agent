"""memory.py + identify.py 单元测试套件。"""

from __future__ import annotations

import unittest

from src.game_compiler.identify import OnlineCausalIdentifier, ProbeObservation
from src.game_compiler.memory import BestScoreRunManager, GameMemory, RunMemory


class CrossGameIsolationTest(unittest.TestCase):
    def test_f13_sentinel_cleared_on_new_game(self) -> None:
        gm = GameMemory()
        gm.on_new_game(0)
        gm.verified_controls["move_action"] = {
            "key": "F13-sentinel",
            "dx": 1.0,
            "dy": 0.0,
            "confidence": 0.99,
            "verified_frame": 10,
            "contradicted": False,
        }
        gm.affordance_roi["btn_a"] = (1.0, 5.0, 3, 100)
        gm.ego_template = {"hue": 42}
        gm.threat_templates.append({"kind": "spike"})
        gm.reward_templates.append({"color": (255, 0, 0)})
        gm.active_policy = {"spec": "ggc_policy_v2", "custom": "sticky"}
        gm.best_score_observed = 999.0
        gm.model_class = "grid"

        gm.on_new_game(1)

        self.assertEqual(gm.game_epoch, 1)
        self.assertEqual(gm.verified_controls, {})
        self.assertEqual(gm.affordance_roi, {})
        self.assertIsNone(gm.ego_template)
        self.assertEqual(gm.threat_templates, [])
        self.assertEqual(gm.reward_templates, [])
        self.assertEqual(gm.best_score_observed, 0.0)
        self.assertEqual(gm.model_class, "unknown")
        self.assertNotIn("F13-sentinel", str(gm.verified_controls))


class InRunRestartTest(unittest.TestCase):
    def test_on_restart_preserves_game_memory(self) -> None:
        gm = GameMemory()
        gm.on_new_game(0)
        gm.verified_controls["move_right"] = {
            "key": "ArrowRight",
            "dx": 1.0,
            "dy": 0.0,
            "confidence": 0.9,
            "verified_frame": 50,
            "contradicted": False,
        }
        gm.affordance_roi["play"] = (1.0, 10.0, 2, 200)
        gm.best_score_observed = 42.0
        gm.run.visited_grid_hashes = frozenset([1, 2, 3])
        gm.run.current_score = 10.0
        gm.run.elapsed_s = 30.0

        gm.on_restart(frame=400)

        self.assertIn("move_right", gm.verified_controls)
        self.assertTrue(gm.verified_controls["move_right"]["needs_quick_recheck"])
        self.assertEqual(gm.affordance_roi["play"], (1.0, 10.0, 2, 200))
        self.assertEqual(gm.best_score_observed, 42.0)
        self.assertEqual(gm.run.visited_grid_hashes, frozenset())
        self.assertEqual(gm.run.current_score, 0.0)
        self.assertEqual(gm.run.elapsed_s, 0.0)
        self.assertEqual(gm.run.run_index, 1)
        self.assertEqual(gm.run.start_frame, 400)


class BestScoreRestartRulesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mgr = BestScoreRunManager()
        self.gm = GameMemory()
        self.gm.on_new_game(0)

    def test_cumulative_never_restarts(self) -> None:
        self.gm.score_mode = "cumulative"
        run = RunMemory(elapsed_s=60.0, current_slope=0.01, current_score=5.0)
        ok, reason = self.mgr.should_active_restart(self.gm, run, time_left_s=300.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "cumulative_no_restart")

    def test_terminal_only_never_active_restart(self) -> None:
        self.gm.score_mode = "terminal_only"
        run = RunMemory(elapsed_s=60.0, current_slope=0.01)
        ok, _ = self.mgr.should_active_restart(self.gm, run, time_left_s=300.0)
        self.assertFalse(ok)

    def test_modal_blocks_restart(self) -> None:
        self.gm.score_mode = "continuous"
        self.gm.completed_runs = 2
        self.gm.best_slope_observed = 10.0
        run = RunMemory(
            elapsed_s=30.0,
            current_slope=1.0,
            current_score=5.0,
            active_modal_transaction=True,
        )
        ok, reason = self.mgr.should_active_restart(self.gm, run, time_left_s=200.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "modal_active")

    def test_beating_best_protected(self) -> None:
        self.gm.score_mode = "continuous"
        self.gm.completed_runs = 2
        self.gm.best_score_observed = 50.0
        self.gm.best_slope_observed = 10.0
        run = RunMemory(elapsed_s=30.0, current_slope=1.0, current_score=55.0)
        ok, reason = self.mgr.should_active_restart(self.gm, run, time_left_s=200.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "beating_best")

    def test_low_slope_triggers_restart(self) -> None:
        self.gm.score_mode = "continuous"
        self.gm.completed_runs = 2
        self.gm.best_score_observed = 50.0
        self.gm.best_slope_observed = 10.0
        run = RunMemory(elapsed_s=25.0, current_slope=2.0, current_score=20.0)
        ok, reason = self.mgr.should_active_restart(self.gm, run, time_left_s=200.0)
        self.assertTrue(ok)
        self.assertEqual(reason, "low_slope_restart")

    def test_terminal_retry_when_time_left(self) -> None:
        self.assertTrue(self.mgr.should_terminal_retry(self.gm, time_left_s=31.0))
        self.assertFalse(self.mgr.should_terminal_retry(self.gm, time_left_s=30.0))

    def test_infer_continuous_mode(self) -> None:
        run = RunMemory(score_visible_in_play=True, baseline_score_on_restart=0.0)
        mode = self.mgr.infer_score_mode(
            self.gm,
            restart_baseline_drop=True,
            in_play_score_visible=True,
            terminal_only_score=False,
            monotonic_no_death=False,
        )
        self.assertEqual(mode, "continuous")
        self.assertEqual(self.gm.score_mode, "continuous")


class CausalIdentifyTreeTest(unittest.TestCase):
    def test_four_frame_probe_writes_verified_control(self) -> None:
        gm = GameMemory()
        gm.on_new_game(0)
        ident = OnlineCausalIdentifier(frame=80)
        silence = [(0.0, 0.0)] * 4
        press = [(4.0, 0.0)] * 4
        ok = ident.apply_four_frame_probe(gm, "ArrowRight", silence, press, verified_frame=80)
        self.assertTrue(ok)
        self.assertIn("move_right", gm.verified_controls)
        self.assertEqual(gm.verified_controls["move_right"]["key"], "ArrowRight")
        self.assertGreater(gm.verified_controls["move_right"]["confidence"], 0.0)

    def test_next_probe_returns_four_frame_sequence(self) -> None:
        gm = GameMemory()
        ident = OnlineCausalIdentifier(frame=20)
        action = ident.next_probe_action(gm, hazard_imminent=False)
        self.assertEqual(action["type"], "sequence")
        self.assertEqual(action["frames"], 4)
        self.assertTrue(action["release_after"])

    def test_hazard_yields_probe(self) -> None:
        gm = GameMemory()
        ident = OnlineCausalIdentifier()
        action = ident.next_probe_action(gm, hazard_imminent=True)
        self.assertEqual(action["type"], "yield")

    def test_causal_reward_tagging(self) -> None:
        gm = GameMemory()
        gm.on_new_game(0)
        ident = OnlineCausalIdentifier(frame=150)
        gm.run.current_score = 10.0
        obs = ProbeObservation(
            frame=150,
            hud_score=15.0,
            entity_vanished=True,
            entity_color=(255, 128, 0),
            entity_area=120.0,
        )
        ident.observe(gm, obs)
        self.assertEqual(len(gm.reward_templates), 1)
        self.assertEqual(gm.reward_templates[0]["color"], (255, 128, 0))

    def test_grid_quantization_classification(self) -> None:
        gm = GameMemory()
        ident = OnlineCausalIdentifier(frame=300)
        for i, d in enumerate([16.0, 16.2, 15.8, 32.0, 32.1, 16.0, 48.0, 16.1]):
            ident.observe(gm, ProbeObservation(frame=120 + i, grid_displacement=d))
        ident.finalize_grid_evidence(gm)
        self.assertEqual(ident.classify_model_class(gm, modal_open=False), "grid")

    def test_incremental_roi_and_ui_stack(self) -> None:
        gm = GameMemory()
        ident = OnlineCausalIdentifier(frame=900)
        obs = ProbeObservation(
            frame=900,
            static_ui_rects=[("upgrade_btn", 10, 20, 40, 20)],
            click_delta_score=3.0,
        )
        ident.observe(gm, obs)
        self.assertIn("upgrade_btn", gm.affordance_roi)
        self.assertEqual(ident.classify_model_class(gm, modal_open=False), "incremental")
        self.assertEqual(ident.classify_model_class(gm, modal_open=True), "ui_stack")


if __name__ == "__main__":
    unittest.main()