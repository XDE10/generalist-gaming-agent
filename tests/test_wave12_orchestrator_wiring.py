"""CPU-only checks for the opt-in competition governor at the agent boundary."""

import json
import os
import unittest
from unittest.mock import Mock, patch

from test_ggc_compiler_integration import make_observation
from gga.protocol import validate

from scripts.build_submission_bundle import RUNTIME_FILES
from src.chimera_agent import ChimeraAgent
from src.game_compiler.competition_orchestrator import CompetitionOrchestrator
from src.ocr_helper import OCRBox, OCRResult, OCRStamp


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class OrchestratorWiringTests(unittest.TestCase):
    def make_agent(self, **kwargs):
        agent = ChimeraAgent(enable_ocr=False, vlm_subprocess=False, **kwargs)
        self.addCleanup(agent.close)
        return agent

    def make_orchestrator(self):
        clock = FakeClock()
        orchestrator = CompetitionOrchestrator(clock=clock, rss_provider=lambda: 0.0, vram_provider=lambda: None)
        return orchestrator, clock

    def test_default_off_and_rule_freeze_even_with_opt_in(self):
        unused = Mock(spec=CompetitionOrchestrator)
        with patch.dict(os.environ):
            os.environ.pop("GGC_ORCHESTRATOR", None)
            compiler = self.make_agent(mode="compiler")
            self.assertIsNone(compiler._orchestrator)
            self.assertIsNone(compiler.orchestrator_summary())
            baseline = self.make_agent(mode="rule")
            os.environ["GGC_ORCHESTRATOR"] = "1"
            opted_rule = self.make_agent(mode="rule", enable_orchestrator=True, orchestrator=unused)
            self.assertIsNone(opted_rule._orchestrator)
            self.assertIsNone(self.make_agent(mode="shadow")._orchestrator)
            self.assertIsNone(self.make_agent(mode="compiler", enable_orchestrator=False)._orchestrator)

        previous = None
        for frame in (4, 8, 12, 4, 8):
            obs = make_observation(frame, previous)
            previous = baseline.step(obs, [])
            opted_action = opted_rule.step(obs, [])
            self.assertEqual((opted_action.tool, opted_action.params), (previous.tool, previous.params))
        self.assertEqual(opted_rule.telemetry_summary()["action_hash"], baseline.telemetry_summary()["action_hash"])
        self.assertEqual(unused.mock_calls, [])

    def test_environment_activation_and_live_cache_probes_over_32_resets(self):
        with patch.dict(os.environ, {"GGC_ORCHESTRATOR": "1"}):
            agent = self.make_agent(mode="compiler")
        orchestrator = agent._orchestrator
        self.assertIsInstance(orchestrator, CompetitionOrchestrator)
        compiler = agent._compiler
        with patch.object(orchestrator, "on_new_game", wraps=orchestrator.on_new_game) as new_game:
            for index in range(33):
                previous = None
                for frame in (4, 8, 12):
                    obs = make_observation(frame, previous)
                    obs.info["game_id"] = f"fixture-{index}"
                    previous = agent.step(obs, [])
                    self.assertEqual(validate(previous.tool, previous.params, 320, 180), previous.params)
                if index < 32:
                    # Seed the actual bounded caches before handing off to the next game.
                    compiler._grid_edges[42] = {"up": 43}
                    compiler._vlm_policy_cache[(320, 180), "fixture"] = object()
                    compiler._ui_tracker._tried[("fixture", "enter")] = 1
            self.assertEqual([call.kwargs["game_id"] for call in new_game.call_args_list],
                             [f"fixture-{index}" for index in range(33)])

        summary = agent.orchestrator_summary()
        self.assertEqual(json.loads(json.dumps(summary, allow_nan=False)), summary)
        guard = summary["runtime_guard"]
        self.assertEqual(guard["completed_games"], 32)
        self.assertEqual(guard["total_steps"], 99)
        self.assertEqual(guard["current_game_id"], "fixture-32")
        self.assertEqual(orchestrator.detect_memory_leaks(), [])
        self.assertTrue(all(report["registered_cache_sizes"] == {
            "grid_edges": 0, "vlm_policy_cache": 0, "ui_tried": 0,
        } for report in guard["boundary_reports"]))

        compiler._grid_edges = {41: {}, 42: {}}
        compiler._vlm_policy_cache[(320, 180), "fixture"] = object()
        compiler._ui_tracker = None
        report = orchestrator.on_new_game(game_id="probe")
        self.assertEqual(report.registered_cache_sizes, {"grid_edges": 2, "vlm_policy_cache": 1, "ui_tried": 0})

    def test_emergency_skip_when_wall_budget_is_exhausted(self):
        orchestrator, clock = self.make_orchestrator()
        agent = self.make_agent(mode="compiler", enable_orchestrator=True, orchestrator=orchestrator)
        clock.now = orchestrator.config.runtime_guard.total_wall_budget_s - 0.01
        with patch.object(agent.mod, "update") as perceive, patch.object(agent._compiler, "tick") as tick:
            action = agent.step(make_observation(), [])
            terminal = make_observation(8)
            terminal.info["remaining_s"] = 0.0
            final_action = agent.step(terminal, [])
        for result in (action, final_action):
            self.assertEqual((result.tool, result.params, result.meta["reason"]),
                             ("skip", {}, "orchestrator_emergency_skip"))
        perceive.assert_not_called()
        tick.assert_not_called()
        guard = agent.orchestrator_summary()["runtime_guard"]
        self.assertEqual((guard["tier"], guard["total_steps"]), ("EMERGENCY_SKIP", 2))

    def test_scheduler_denies_vlm_during_bootstrap_but_allows_discovery(self):
        orchestrator, _ = self.make_orchestrator()
        agent = self.make_agent(mode="compiler", enable_orchestrator=True, orchestrator=orchestrator,
                                compiler_route="periodic", compiler_backend=Mock(spec=["compile"]))
        compiler = agent._compiler
        with patch.object(compiler.worker, "offer", return_value=False) as offer:
            agent.step(make_observation(4), [])
            offer.assert_not_called()
            agent.step(make_observation(720), [])
            offer.assert_called_once()
        self.assertEqual(agent.orchestrator_summary()["meta_scheduler"]["phase"], "DISCOVERY")

    def test_degradation_suppresses_flow_and_keeps_step_accounting_on_error(self):
        orchestrator, clock = self.make_orchestrator()
        agent = self.make_agent(mode="compiler", enable_orchestrator=True, orchestrator=orchestrator,
                                v11_perception=True)
        agent.step(make_observation(4), [])
        clock.now = 300.0
        compiler = agent._compiler
        perception = compiler._perception
        background = compiler.builder.evidence._background_velocity
        consult_limits = compiler.router.normal_consult_limit, compiler.router.max_consults_per_episode

        # Exercise the guarded exception path before the scoped compiler settings can be reused.
        def fail_tick(*args, **kwargs):
            self.assertFalse(agent.mod.allow_optical_flow)
            self.assertIs(compiler._perception, perception)
            self.assertFalse(perception.flow_allowed)
            self.assertIs(compiler.builder.evidence._background_velocity, background)
            self.assertEqual(compiler.router.max_consults_per_episode, 0)
            raise RuntimeError("fixture failure")

        with patch.object(compiler, "tick", side_effect=fail_tick):
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                agent.step(make_observation(8), [])
        self.assertTrue(agent.mod.allow_optical_flow)
        self.assertIs(compiler._perception, perception)
        self.assertIs(compiler.builder.evidence._background_velocity, background)
        self.assertEqual((compiler.router.normal_consult_limit, compiler.router.max_consults_per_episode), consult_limits)
        guard = agent.orchestrator_summary()["runtime_guard"]
        self.assertEqual((guard["tier"], guard["total_steps"]), ("FAST_NO_FLOW", 2))
        clock.now = 600.0
        with patch.object(compiler, "tick") as tick:
            action = agent.step(make_observation(12), [])
        tick.assert_not_called()
        self.assertEqual(validate(action.tool, action.params, 320, 180), action.params)
        self.assertEqual(agent.orchestrator_summary()["runtime_guard"]["tier"], "RULE_SHIELD_ONLY")

    def test_reload_and_terminal_report_run_outcomes_once(self):
        orchestrator, _ = self.make_orchestrator()
        agent = self.make_agent(mode="compiler", enable_orchestrator=True, orchestrator=orchestrator)
        with patch.object(orchestrator, "on_run_end", wraps=orchestrator.on_run_end) as run_end:
            obs = make_observation(4)
            obs.info.update(game_id="first", score=10)
            agent.step(obs, [])
            obs = make_observation(8)
            obs.last_action["dropped"] = [{"code": "reload"}]
            obs.info.update(game_id="first", score=0)
            agent.step(obs, [])
            terminal = make_observation(12)
            terminal.info.update(game_id="first", remaining_s=0.0, score=17)
            agent.step(terminal, [])
            agent.step(terminal, [])
            self.assertEqual([(call.args, call.kwargs) for call in run_end.call_args_list], [
                ((8,), {"final_score": 10.0, "terminal": False, "elapsed_s": 0.4}),
                ((12,), {"final_score": 17.0, "terminal": True, "elapsed_s": 0.6}),
            ])
            summary = agent.orchestrator_summary()
            self.assertEqual(summary["meta_scheduler"]["run_finals"], [17.0])
            self.assertEqual(summary["meta_scheduler"]["active_restarts"], 1)
            self.assertEqual(summary["runtime_guard"]["completed_games"], 0)
            next_game = make_observation(4)
            next_game.info["game_id"] = "second"
            agent.step(next_game, [])
            summary = agent.orchestrator_summary()
            self.assertEqual(summary["meta_scheduler"]["run_finals"], [])
            self.assertIsNone(summary["meta_scheduler"]["best_score"])
            self.assertEqual(summary["runtime_guard"]["current_game_id"], "second")
            self.assertEqual(run_end.call_count, 2)

    def test_close_reports_last_ocr_score_before_another_observation(self):
        orchestrator, _ = self.make_orchestrator()
        agent = self.make_agent(mode="compiler", enable_orchestrator=True, orchestrator=orchestrator)
        agent.bootstrap.active = False
        stamp = OCRStamp(agent.ledger.episode_epoch, agent.bootstrap.menu_generation, 4)
        result = OCRResult(stamp, (OCRBox("Score 23", .98, .12, .08, .18, .04),), .3)
        with patch.object(agent, "_poll_gameplay_ocr", return_value=result):
            agent.step(make_observation(4), [])
        self.assertEqual(agent._hud.readings["score"].value, 23)
        with patch.object(orchestrator, "on_run_end", wraps=orchestrator.on_run_end) as run_end:
            agent.close()
            run_end.assert_called_once_with(4, final_score=23.0, terminal=False, elapsed_s=0.2)

    def test_offline_bundle_includes_orchestrator(self):
        self.assertIn("src/game_compiler/competition_orchestrator.py", RUNTIME_FILES)


if __name__ == "__main__":
    unittest.main()
