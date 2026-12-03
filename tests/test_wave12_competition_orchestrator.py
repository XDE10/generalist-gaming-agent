"""Deterministic competition lifecycle, scheduling, and CPU overhead checks."""

import json
import math
import time
import unittest
from dataclasses import FrozenInstanceError, replace

from src.game_compiler.competition_orchestrator import CompetitionOrchestrator, OrchestratorConfig
from src.game_compiler.meta_scheduler import Phase, ScoreMode
from src.game_compiler.runtime_guard import DegradeTier


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TestWave12CompetitionOrchestrator(unittest.TestCase):
    def make_orchestrator(self, config=None, *, rss_provider=None, vram_provider=None):
        clock = FakeClock()
        orchestrator = CompetitionOrchestrator(
            config,
            clock=clock,
            rss_provider=rss_provider or (lambda: 100.0),
            vram_provider=vram_provider or (lambda: 20.0),
        )
        return orchestrator, clock

    @staticmethod
    def step(orchestrator, frame, **observations):
        plan = orchestrator.begin_step(frame, **observations)
        orchestrator.end_step(1.0)
        return plan

    def seed_short_runs(self, orchestrator):
        for index, final_score in enumerate((500.0, 520.0, 480.0, 510.0)):
            start_s = index * 100
            for offset_s in (0, 1, 2, 50, 99):
                self.step(orchestrator, (start_s + offset_s) * 20, score=final_score * offset_s / 100)
            end_s = start_s + 100
            orchestrator.on_run_end(end_s * 20, final_score=final_score, terminal=True, elapsed_s=end_s)
        for elapsed in (401, 402, 403):
            self.step(orchestrator, elapsed * 20, score=0.0)
        self.assertEqual(orchestrator.summary()["meta_scheduler"]["classifier"]["mode"], ScoreMode.SHORT_RUN)

    def test_default_config_and_provider_forwarding(self):
        config = OrchestratorConfig()
        guard = config.runtime_guard
        self.assertEqual((guard.total_games, guard.frames_per_game, guard.total_wall_budget_s), (32, 12_000, 30_600.0))
        self.assertEqual(guard.step_deadline_ms, 130.0)
        self.assertEqual(config.meta_scheduler.total_frames, guard.frames_per_game)
        self.assertTrue(config.enable_meta_restarts)
        self.assertTrue(config.enable_abba_search)
        with self.assertRaises(FrozenInstanceError):
            config.enable_meta_restarts = False
        with self.assertRaisesRegex(ValueError, "frames_per_game.*total_frames"):
            replace(config, runtime_guard=replace(guard, frames_per_game=11_999))

        orchestrator, clock = self.make_orchestrator(rss_provider=lambda: 132.0, vram_provider=lambda: 27.0)
        self.assertIsNone(orchestrator.on_new_game("first"))
        plan = orchestrator.begin_step(0)
        with self.assertRaises(FrozenInstanceError):
            plan.request_restart = True
        clock.now += 0.015625
        self.assertEqual(orchestrator.end_step(), 15.625)
        report = orchestrator.on_new_game("second")
        self.assertEqual((report.rss_mb_before_gc, report.rss_mb_after_gc, report.vram_mb_after_cleanup), (132, 132, 27))
        self.assertEqual(report.steps, 1)

    def test_full_32_game_endurance_and_cross_game_isolation(self):
        orchestrator, clock = self.make_orchestrator()
        cache = {}
        orchestrator.register_cache_probe("scene_cache", lambda: len(cache))
        modes = (ScoreMode.CUMULATIVE, ScoreMode.SHORT_RUN, ScoreMode.TERMINAL_ONLY)
        step_s = 0.015625
        frames = 12_000
        self.assertIsNone(orchestrator.on_new_game("game-0", candidate_arms=("0-A", "0-B")))

        for game in range(32):
            with self.subTest(game=game):
                mode = modes[game % len(modes)]
                initial = orchestrator.summary()
                guard = initial["runtime_guard"]
                meta = initial["meta_scheduler"]
                self.assertEqual((guard["current_game_id"], guard["current_game_steps"]), (f"game-{game}", 0))
                self.assertEqual(guard["remaining_game_budget_s"], (30_600 - clock.now) / (32 - game))
                self.assertEqual(meta["classifier"]["mode"], ScoreMode.UNKNOWN)
                self.assertEqual(meta["classifier"]["run_ends"], 0)
                self.assertEqual(meta["phase_history"], [["BOOTSTRAP", 0.0, "game_start"]])
                self.assertEqual(meta["evaluator"]["arms"], [f"{game}-A", f"{game}-B"])
                self.assertEqual(meta["evaluator"]["segments"], [])
                self.assertEqual(meta["run_finals"], [])
                self.assertEqual(meta["run_durations"], [])
                self.assertIsNone(meta["best_score"])
                self.assertIsNone(meta["last_restart"])
                self.assertEqual(meta["elapsed_s"], 0.0)

                if mode is ScoreMode.CUMULATIVE:
                    finals = {2_000: 100.0, 4_400: 220.0, 6_600: 330.0}
                elif mode is ScoreMode.SHORT_RUN:
                    finals = {2_000: 500.0, 4_000: 520.0, 6_000: 480.0, 8_000: 510.0}
                else:
                    finals = {600: 50.0, 1_200: 70.0, 2_200: 90.0}

                cache[game] = object()
                self.assertEqual(len(cache), 1)
                for frame in range(frames):
                    if mode is ScoreMode.CUMULATIVE:
                        score = frame // 20
                    elif mode is ScoreMode.SHORT_RUN:
                        score = frame % 2_000 / 4 if frame < 8_000 else 0.0
                    else:
                        score = None
                    plan = orchestrator.begin_step(frame, score=score)
                    if plan.step_directive.tier is not DegradeTier.FULL:
                        self.fail(f"Unexpected watchdog tier at game {game}, frame {frame}: {plan}")
                    if plan.request_restart and mode is not ScoreMode.SHORT_RUN:
                        self.fail(f"Unexpected restart for {mode.value} game {game}, frame {frame}: {plan}")
                    clock.now += step_s
                    orchestrator.end_step()
                    next_frame = frame + 1
                    if next_frame in finals:
                        orchestrator.on_run_end(
                            next_frame, final_score=finals[next_frame], terminal=True, elapsed_s=next_frame / 20,
                        )

                meta = orchestrator.summary()["meta_scheduler"]
                self.assertEqual(meta["classifier"]["mode"], mode)
                self.assertEqual(meta["run_finals"], list(finals.values()))
                self.assertEqual(meta["active_restarts"], 0)
                self.assertEqual(meta["phase"], Phase.EXPLOIT)
                for arm, *_ in meta["evaluator"]["segments"]:
                    self.assertIn(arm, (f"{game}-A", f"{game}-B"))
                cache.clear()
                report = orchestrator.on_new_game(f"game-{game + 1}", candidate_arms=(f"{game + 1}-A", f"{game + 1}-B"))
                self.assertEqual((report.game_index, report.steps, report.deadline_misses), (game + 1, frames, 0))
                self.assertEqual(report.wall_elapsed_s, frames * step_s)
                self.assertEqual(report.registered_cache_sizes, {"scene_cache": 0})

        summary = json.loads(json.dumps(orchestrator.summary(), allow_nan=False))
        guard = summary["runtime_guard"]
        self.assertEqual(guard["completed_games"], 32)
        self.assertEqual(guard["total_steps"], 32 * frames)
        self.assertEqual(guard["total_deadline_misses"], 0)
        self.assertEqual(guard["detected_memory_leaks"], [])
        self.assertEqual(orchestrator.detect_memory_leaks(), [])

    def test_expected_best_restart_under_full_and_fast_tiers(self):
        for rss, tier in ((100.0, DegradeTier.FULL), (30_000.0, DegradeTier.FAST_NO_FLOW)):
            with self.subTest(tier=tier):
                orchestrator, _ = self.make_orchestrator(rss_provider=lambda: rss)
                orchestrator.on_new_game("short-run")
                self.seed_short_runs(orchestrator)
                plan = self.step(orchestrator, 8_600, score=0.0, best_score=520.0)
                self.assertIs(plan.step_directive.tier, tier)
                self.assertTrue(plan.request_restart)
                self.assertEqual(plan.reason, "expected_best_gain")
                self.assertFalse(plan.allow_vlm_compile)
                improving = self.step(orchestrator, 8_601, score=530.0, best_score=520.0)
                self.assertFalse(improving.request_restart)
                orchestrator.on_run_end(8_601, final_score=530.0, terminal=False, elapsed_s=430.05)
                meta = orchestrator.summary()["meta_scheduler"]
                self.assertEqual(meta["run_finals"], [500.0, 520.0, 480.0, 510.0])
                self.assertEqual(meta["active_restarts"], 1)
                self.assertEqual(meta["classifier"]["terminal_reads"], 4)
                tail = self.step(orchestrator, 11_120, score=0.0)
                self.assertFalse(tail.request_restart)
                self.assertEqual(tail.reason, "tail_lock")

    def test_running_low_on_wall_time_suppresses_speculative_restart(self):
        cases = (
            (780.0, DegradeTier.FAST_NO_FLOW, "restart_wall_budget_low", None),
            (900.0, DegradeTier.RULE_SHIELD_ONLY, "game_wall_budget_critical", "baseline"),
            (30_000.0, DegradeTier.RULE_SHIELD_ONLY, "total_wall_budget_warning", "baseline"),
            (30_500.0, DegradeTier.EMERGENCY_SKIP, "total_wall_budget_critical", "baseline"),
        )
        for wall_s, tier, reason, arm in cases:
            with self.subTest(tier=tier, wall_s=wall_s):
                orchestrator, clock = self.make_orchestrator()
                orchestrator.on_new_game("short-run")
                self.seed_short_runs(orchestrator)
                clock.now = wall_s
                plan = self.step(orchestrator, 8_600, score=0.0, best_score=520.0)
                self.assertIs(plan.step_directive.tier, tier)
                self.assertEqual(plan.reason, reason)
                self.assertEqual(plan.selected_arm, arm)
                self.assertFalse(plan.request_restart)
                self.assertFalse(plan.allow_vlm_compile)

    def test_vlm_requires_both_discovery_or_search_and_runtime_permission(self):
        orchestrator, _ = self.make_orchestrator()
        orchestrator.on_new_game("phases", candidate_arms=("A", "B"))
        for elapsed, phase, allowed in (
            (0, Phase.BOOTSTRAP, False), (35, Phase.DISCOVERY, True),
            (100, Phase.POLICY_SEARCH, True), (240, Phase.EXPLOIT, False),
        ):
            plan = self.step(orchestrator, elapsed * 20)
            self.assertTrue(plan.step_directive.allow_vlm_dispatch)
            self.assertEqual(plan.phase, phase)
            self.assertIs(plan.allow_vlm_compile, allowed)

        for wall_s, tier in ((600.0, DegradeTier.RULE_SHIELD_ONLY), (956.25, DegradeTier.EMERGENCY_SKIP)):
            with self.subTest(tier=tier):
                orchestrator, clock = self.make_orchestrator()
                orchestrator.on_new_game("degraded", candidate_arms=("A", "B"))
                clock.now = wall_s
                plan = self.step(orchestrator, 1_000)
                self.assertIs(plan.step_directive.tier, tier)
                self.assertEqual(plan.phase, Phase.DISCOVERY)
                self.assertEqual(plan.selected_arm, "baseline")
                self.assertFalse(plan.allow_vlm_compile)
                self.assertFalse(plan.request_restart)

    def test_optional_restarts_and_abba_are_independently_disabled(self):
        config = OrchestratorConfig(enable_abba_search=False)
        orchestrator, _ = self.make_orchestrator(config)
        orchestrator.on_new_game("fixed", candidate_arms=("first", "alternate"))
        self.seed_short_runs(orchestrator)
        plan = self.step(orchestrator, 8_600, score=0.0, best_score=520.0)
        self.assertEqual(plan.phase, Phase.EXPLOIT)
        self.assertEqual(plan.selected_arm, "first")
        self.assertTrue(plan.request_restart)
        self.assertEqual(orchestrator.summary()["meta_scheduler"]["evaluator"]["segments"], [])

        config = OrchestratorConfig(enable_meta_restarts=False)
        orchestrator, _ = self.make_orchestrator(config)
        orchestrator.on_new_game("search", candidate_arms=("first", "alternate"))
        self.seed_short_runs(orchestrator)
        plan = self.step(orchestrator, 8_600, score=0.0, best_score=520.0)
        self.assertFalse(plan.request_restart)
        self.assertEqual(plan.reason, "meta_restarts_disabled")
        self.assertTrue(orchestrator.summary()["meta_scheduler"]["evaluator"]["segments"])

    def test_abba_switches_after_clean_outcomes_and_converges(self):
        orchestrator, _ = self.make_orchestrator()
        orchestrator.on_new_game("ABBA", candidate_arms=("A", "B"))
        for index, expected in enumerate(("A", "B", "B", "A")):
            start = 100 + index * 5
            plan = self.step(orchestrator, start * 20)
            self.assertEqual(plan.phase, Phase.POLICY_SEARCH)
            self.assertEqual(plan.selected_arm, expected)
            self.assertEqual(self.step(orchestrator, start * 20 + 1).selected_arm, expected)
            final_score = (80 if expected == "B" else 20) + 2 * index
            orchestrator.on_run_end((start + 5) * 20, final_score=final_score, terminal=True, elapsed_s=start + 5)

        for frame in (2_400, 2_401, 4_800, 11_999):
            plan = self.step(orchestrator, frame)
            self.assertEqual((plan.phase, plan.selected_arm), (Phase.EXPLOIT, "B"))
        meta = orchestrator.summary()["meta_scheduler"]
        self.assertEqual(meta["phase_history"][-1], ["EXPLOIT", 120.0, "early_exit:arm_decided:B"])
        self.assertEqual([segment[0] for segment in meta["evaluator"]["segments"]], ["A", "B", "B", "A"])

    def test_abba_uses_cumulative_score_gain_and_discards_degraded_runs(self):
        orchestrator, clock = self.make_orchestrator()
        orchestrator.on_new_game("cumulative", candidate_arms=("A", "B"))
        for elapsed in (0, 10, 20, 40, 100):
            self.step(orchestrator, elapsed * 20, score=elapsed * 10.0)
        orchestrator.on_run_end(2_100, final_score=1_010.0, terminal=True, elapsed_s=105)
        self.assertEqual(self.step(orchestrator, 2_100, score=1_010.0).selected_arm, "B")
        clock.now = 900.0
        self.assertEqual(self.step(orchestrator, 2_120, score=1_020.0).selected_arm, "baseline")
        orchestrator.on_run_end(2_200, final_score=1_030.0, terminal=True, elapsed_s=110)
        meta = orchestrator.summary()["meta_scheduler"]
        self.assertEqual(meta["classifier"]["mode"], ScoreMode.CUMULATIVE)
        self.assertEqual(meta["evaluator"]["segments"], [["A", 102.5, 2.0, None]])
        self.assertEqual(meta["run_finals"], [1_010.0, 1_030.0])

    def test_cache_leak_detection_across_three_boundaries(self):
        orchestrator, _ = self.make_orchestrator()
        clean, leaky = [], []
        orchestrator.register_cache_probe("clean", lambda: len(clean))
        orchestrator.register_cache_probe("leaky", lambda: len(leaky))
        orchestrator.on_new_game("one")
        for boundary in range(1, 4):
            clean.extend(range(60))
            leaky.extend(range(60))
            clean.clear()
            report = orchestrator.on_new_game(str(boundary + 1))
            self.assertEqual(report.registered_cache_sizes, {"clean": 0, "leaky": boundary * 60})
            self.assertEqual(orchestrator.detect_memory_leaks(), ["leaky"] if boundary == 3 else [])
        self.assertEqual(orchestrator.detect_memory_leaks(growth_threshold=121), [])
        self.assertEqual(orchestrator.summary()["runtime_guard"]["detected_memory_leaks"], ["leaky"])

    def test_cpu_overhead_1500_step_pairs(self):
        orchestrator, _ = self.make_orchestrator()
        orchestrator.on_new_game("benchmark", candidate_arms=("A", "B"))
        self.seed_short_runs(orchestrator)
        durations_ms = []
        requests = 0
        for frame in range(8_600, 10_100):
            start_ns = time.perf_counter_ns()
            plan = orchestrator.begin_step(frame, score=0.0, best_score=520.0)
            orchestrator.end_step(1.0)
            durations_ms.append((time.perf_counter_ns() - start_ns) / 1_000_000)
            requests += plan.request_restart
        self.assertGreater(requests, 0)
        durations_ms.sort()
        p50, p95, p99 = (durations_ms[math.ceil(len(durations_ms) * p) - 1] for p in (0.50, 0.95, 0.99))
        print(f"\nCompetitionOrchestrator overhead (1500 pairs) P50={p50:.6f} ms P95={p95:.6f} ms P99={p99:.6f} ms")
        self.assertLess(p95, 0.5)


if __name__ == "__main__":
    unittest.main()
