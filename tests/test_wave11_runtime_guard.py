"""Deterministic endurance and watchdog checks for Wave 11.7."""

import json
import math
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

from src.game_compiler.runtime_guard import DegradeTier, RuntimeGuard, RuntimeGuardConfig


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def percentile(sorted_samples, fraction):
    return sorted_samples[math.ceil(len(sorted_samples) * fraction) - 1]


class TestWave11RuntimeGuard(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.config = RuntimeGuardConfig()

    def make_guard(self, *, config=None, rss_provider=None, vram_provider=None):
        return RuntimeGuard(
            config=config or self.config,
            clock=self.clock,
            rss_provider=rss_provider or (lambda: None),
            vram_provider=vram_provider or (lambda: None),
        )

    def step(self, guard, frame, elapsed_ms):
        directive = guard.begin_step(frame)
        self.clock.advance(elapsed_ms / 1000.0)
        guard.end_step(elapsed_ms)
        return directive

    def test_full_32_game_endurance_and_fair_share_redistribution(self):
        config = replace(self.config, max_boundary_reports=5)
        guard = self.make_guard(config=config)
        elapsed_ms = 15.625  # Exactly representable by the clock and as milliseconds.
        game_elapsed_s = config.frames_per_game * elapsed_ms / 1000.0
        guard.register_cache_probe("clean", lambda: 0)

        with patch("src.game_compiler.runtime_guard.gc.collect", return_value=0):
            self.assertIsNone(guard.on_new_game("game-1"))
            for game in range(config.total_games):
                total_left = config.total_wall_budget_s - game * game_elapsed_s
                expected_share = total_left / (config.total_games - game)

                for frame in range(config.frames_per_game):
                    directive = guard.begin_step(frame)
                    if frame == 0:
                        self.assertEqual(directive.remaining_total_budget_s, total_left)
                        self.assertEqual(directive.remaining_game_budget_s, expected_share)
                        self.assertTrue(directive.allow_vlm_dispatch)
                        self.assertTrue(directive.allow_optical_flow)
                        self.assertTrue(directive.allow_topo_planner)
                        self.assertTrue(directive.allow_cpg_execution)
                    if directive.tier != DegradeTier.FULL:
                        self.fail(f"Unexpected tier in game {game + 1}, frame {frame}: {directive}")
                    self.clock.advance(elapsed_ms / 1000.0)
                    guard.end_step()

                report = guard.on_new_game(f"game-{game + 2}")
                self.assertEqual(report.game_index, game + 1)
                self.assertEqual(report.steps, config.frames_per_game)
                self.assertEqual(report.wall_elapsed_s, game_elapsed_s)
                self.assertEqual((report.p50_ms, report.p95_ms, report.p99_ms), (elapsed_ms,) * 3)
                self.assertEqual(report.deadline_misses, 0)
                self.assertEqual(report.max_tier_reached, DegradeTier.FULL)
                self.assertEqual(report.registered_cache_sizes, {"clean": 0})

        history = guard.summary()["boundary_reports"]
        self.assertEqual(
            [entry["game_index"] for entry in history],
            list(range(config.total_games - config.max_boundary_reports + 1, config.total_games + 1)),
        )
        self.assertTrue(json.dumps(guard.summary(), allow_nan=False))
        self.assertEqual(guard.detect_memory_leaks(), [])

    def test_latency_degradation_and_stepwise_hysteresis(self):
        guard = self.make_guard()
        guard.on_new_game()
        degrade_after = self.config.overrun_streak_to_degrade
        recover_after = self.config.healthy_streak_to_recover
        slow_ms = 110.0
        frame = 0

        for _ in range(degrade_after):
            self.assertEqual(self.step(guard, frame, slow_ms).tier, DegradeTier.FULL)
            frame += 1
        for _ in range(degrade_after):
            directive = self.step(guard, frame, slow_ms)
            self.assertEqual(directive.tier, DegradeTier.FAST_NO_FLOW)
            self.assertFalse(directive.allow_optical_flow)
            self.assertTrue(directive.allow_cpg_execution)
            frame += 1

        for expected_tier in (DegradeTier.RULE_SHIELD_ONLY, DegradeTier.FAST_NO_FLOW):
            for _ in range(recover_after):
                directive = self.step(guard, frame, 20.0)
                self.assertEqual(directive.tier, expected_tier)
                if expected_tier == DegradeTier.RULE_SHIELD_ONLY:
                    self.assertFalse(directive.allow_vlm_dispatch)
                    self.assertFalse(directive.allow_optical_flow)
                    self.assertFalse(directive.allow_topo_planner)
                    self.assertFalse(directive.allow_cpg_execution)
                frame += 1

        self.assertEqual(self.step(guard, frame, 20.0).tier, DegradeTier.FULL)
        report = guard.on_new_game()
        self.assertEqual(report.max_tier_reached, DegradeTier.RULE_SHIELD_ONLY)
        self.assertEqual(report.deadline_misses, 0)

    def test_step_measurement_and_strict_deadline_miss_count(self):
        guard = self.make_guard()
        guard.on_new_game()
        guard.begin_step(0)
        self.clock.advance(0.015625)
        self.assertEqual(guard.end_step(), 15.625)
        self.assertEqual(self.step(guard, 1, self.config.step_deadline_ms).rolling_p95_ms, 15.625)
        self.assertEqual(
            self.step(guard, 2, self.config.step_deadline_ms + 1.0).rolling_p95_ms,
            self.config.step_deadline_ms,
        )
        report = guard.on_new_game()
        self.assertEqual(report.steps, 3)
        self.assertEqual(report.deadline_misses, 1)

    def test_global_wall_time_pressure_blocks_latency_recovery(self):
        guard = self.make_guard()
        # Reach each global threshold before starting a game so its local
        # budget still has headroom on the first frame.
        self.clock.advance(self.config.total_wall_budget_s * 0.95)
        guard.on_new_game("95-percent")

        for frame in range(self.config.healthy_streak_to_recover * 2 + 1):
            directive = self.step(guard, frame, 1.0)
            self.assertEqual(directive.tier, DegradeTier.RULE_SHIELD_ONLY)
            self.assertGreater(directive.remaining_total_budget_s, 0.0)

        self.clock.now = self.config.total_wall_budget_s * 0.992
        guard.on_new_game("99.2-percent")
        for frame in range(self.config.healthy_streak_to_recover + 1):
            directive = self.step(guard, frame, 1.0)
            self.assertEqual(directive.tier, DegradeTier.EMERGENCY_SKIP)
            self.assertGreater(directive.remaining_total_budget_s, 0.0)

        self.clock.now = self.config.total_wall_budget_s + 1.0
        directive = self.step(guard, frame + 1, 1.0)
        self.assertEqual(directive.tier, DegradeTier.EMERGENCY_SKIP)
        self.assertEqual(directive.remaining_total_budget_s, 0.0)

    def test_exhausted_game_budget_skips_with_total_budget_remaining(self):
        guard = self.make_guard()
        guard.on_new_game()
        directive = self.step(guard, 0, 0.0)
        self.clock.advance(directive.remaining_game_budget_s + 0.5)
        directive = self.step(guard, 1, 0.0)
        self.assertEqual(directive.tier, DegradeTier.EMERGENCY_SKIP)
        self.assertEqual(directive.remaining_game_budget_s, 0.0)
        self.assertGreater(directive.remaining_total_budget_s, 0.0)

    def test_periodic_rss_pressure_and_boundary_cleanup(self):
        rss_mb = 512.0
        rss_calls = 0

        def read_rss():
            nonlocal rss_calls
            rss_calls += 1
            return rss_mb

        def collect():
            nonlocal rss_mb
            rss_mb = 256.0
            return 17

        guard = self.make_guard(rss_provider=read_rss, vram_provider=lambda: 64.0)
        guard.on_new_game()
        self.assertEqual(self.step(guard, 0, 1.0).tier, DegradeTier.FULL)
        calls_after_first_step = rss_calls

        rss_mb = self.config.rss_warn_mb + 1.0
        for frame in range(1, 128):
            self.assertEqual(self.step(guard, frame, 1.0).tier, DegradeTier.FULL)
        self.assertEqual(rss_calls, calls_after_first_step)
        self.assertEqual(self.step(guard, 128, 1.0).tier, DegradeTier.FAST_NO_FLOW)

        rss_mb = self.config.rss_critical_mb + 1.0
        for frame in range(129, 256):
            self.assertEqual(self.step(guard, frame, 1.0).tier, DegradeTier.FAST_NO_FLOW)
        self.assertEqual(rss_calls, calls_after_first_step + 1)
        self.assertEqual(self.step(guard, 256, 1.0).tier, DegradeTier.RULE_SHIELD_ONLY)

        with patch("src.game_compiler.runtime_guard.gc.collect", side_effect=collect) as collector:
            report = guard.on_new_game()
        collector.assert_called_once_with()
        self.assertEqual(report.rss_mb_before_gc, self.config.rss_critical_mb + 1.0)
        self.assertEqual(report.rss_mb_after_gc, 256.0)
        self.assertEqual(report.vram_mb_after_cleanup, 64.0)
        self.assertEqual(report.gc_collected_objects, 17)
        self.assertEqual(self.step(guard, 0, 1.0).tier, DegradeTier.FULL)

    def test_cache_leak_detector_uses_consecutive_post_cleanup_growth(self):
        caches = {"clean": 0, "leaky": 0, "uneven": 0}

        def collect():
            caches["clean"] = 0
            return 0

        guard = self.make_guard()
        for name in caches:
            guard.register_cache_probe(name, lambda name=name: caches[name])
        guard.on_new_game()

        with patch("src.game_compiler.runtime_guard.gc.collect", side_effect=collect):
            for game, uneven in enumerate((0, 200, 200, 400, 200), start=1):
                caches["clean"] = game * 300
                caches["leaky"] = game * 200
                caches["uneven"] = uneven
                self.step(guard, 0, 1.0)
                report = guard.on_new_game()
                self.assertEqual(report.registered_cache_sizes_before_cleanup["clean"], game * 300)
                self.assertEqual(report.registered_cache_sizes, caches)
                if game < 3:
                    self.assertEqual(guard.detect_memory_leaks(), [])

        self.assertEqual(guard.detect_memory_leaks(), ["leaky"])
        self.assertEqual(guard.detect_memory_leaks(growth_threshold=1000), [])

    def test_failing_cache_and_memory_probes_do_not_break_boundaries(self):
        def failing_probe():
            raise RuntimeError("probe unavailable")

        guard = self.make_guard(rss_provider=failing_probe, vram_provider=failing_probe)
        guard.register_cache_probe("failed", failing_probe)
        guard.register_cache_probe("working", lambda: 8)
        self.assertIsNone(guard.on_new_game())
        self.step(guard, 0, 1.0)

        with patch("src.game_compiler.runtime_guard.gc.collect", return_value=4) as collector:
            report = guard.on_new_game()
        collector.assert_called_once_with()
        self.assertEqual(report.registered_cache_sizes, {"working": 8})
        self.assertIsNone(report.rss_mb_before_gc)
        self.assertIsNone(report.rss_mb_after_gc)
        self.assertIsNone(report.vram_mb_after_cleanup)
        self.assertEqual(report.gc_collected_objects, 4)
        self.assertEqual(self.step(guard, 0, 1.0).tier, DegradeTier.FULL)

    def test_cpu_overhead_p95_below_half_a_millisecond(self):
        guard = self.make_guard(rss_provider=lambda: 512.0)
        guard.on_new_game()
        for frame in range(self.config.rolling_window):
            guard.begin_step(frame)
            guard.end_step(15.625)

        samples_ms = []
        for frame in range(self.config.rolling_window, self.config.rolling_window + 2000):
            start_ns = time.perf_counter_ns()
            guard.begin_step(frame)
            guard.end_step(15.625)
            samples_ms.append((time.perf_counter_ns() - start_ns) / 1_000_000.0)

        samples_ms.sort()
        p50_ms = percentile(samples_ms, 0.50)
        p95_ms = percentile(samples_ms, 0.95)
        p99_ms = percentile(samples_ms, 0.99)
        print(f"\nRuntimeGuard overhead (2000 pairs) P50={p50_ms:.6f} ms "
              f"P95={p95_ms:.6f} ms P99={p99_ms:.6f} ms", flush=True)
        self.assertLess(p95_ms, 0.5)


if __name__ == "__main__":
    unittest.main()
