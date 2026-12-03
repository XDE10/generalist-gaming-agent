"""Wave 15 hotfix: the orchestrator phase schedule follows the observed episode budget."""
from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

from src.chimera_agent import _episode_budget_s
from src.game_compiler.competition_orchestrator import CompetitionOrchestrator
from src.game_compiler.meta_scheduler import MetaSchedulerConfig, fit_config_to_budget

_SCALED = (
    "bootstrap_end_s", "discovery_end_s", "search_end_s", "min_bootstrap_s",
    "min_discovery_dwell_s", "min_search_dwell_s", "tail_lock_s", "cumulative_min_window_s",
)


def _first_vlm_compile_s(budget_s: float | None, *, horizon_frames: int = 1200) -> float | None:
    orchestrator = CompetitionOrchestrator()
    orchestrator.on_new_game("budget-test", episode_budget_s=budget_s)
    for frame in range(0, horizon_frames, 4):
        elapsed = frame / 20.0
        plan = orchestrator.begin_step(frame, elapsed_s=elapsed, score=0.0)
        orchestrator.end_step(1.0)
        if plan.allow_vlm_compile:
            return elapsed
    return None


class BudgetAwareScheduleTest(unittest.TestCase):
    def test_short_budget_compresses_the_phase_schedule(self) -> None:
        default = MetaSchedulerConfig()
        fitted = fit_config_to_budget(default, 60.0)
        scale = 60.0 / default.total_s
        self.assertEqual(fitted.total_frames, 1200)
        self.assertAlmostEqual(fitted.total_s, 60.0)
        for name in _SCALED:
            self.assertAlmostEqual(getattr(fitted, name), getattr(default, name) * scale)
        self.assertLess(fitted.bootstrap_end_s, fitted.discovery_end_s)
        self.assertLess(fitted.discovery_end_s, fitted.search_end_s)
        self.assertLess(fitted.search_end_s, fitted.total_s)
        for name in ("restart_overhead_s", "min_run_age_s", "reset_probe_window_s", "fps"):
            self.assertEqual(getattr(fitted, name), getattr(default, name))

    def test_unknown_invalid_or_long_budget_keeps_the_default_schedule(self) -> None:
        default = MetaSchedulerConfig()
        for budget in (None, 0.0, -5.0, math.nan, math.inf, 0.01, default.total_s, 2 * default.total_s):
            self.assertIs(fit_config_to_budget(default, budget), default)

    def test_short_game_reaches_vlm_compile_before_the_default_bootstrap_deadline(self) -> None:
        deadline = MetaSchedulerConfig().bootstrap_end_s
        default_first = _first_vlm_compile_s(None)
        short_first = _first_vlm_compile_s(60.0)
        self.assertTrue(default_first is None or default_first >= deadline, default_first)
        self.assertIsNotNone(short_first)
        self.assertLess(short_first, deadline)

    def test_thirty_second_episode_gets_a_vlm_window(self) -> None:
        self.assertIsNone(_first_vlm_compile_s(None, horizon_frames=600))
        self.assertIsNotNone(_first_vlm_compile_s(30.0, horizon_frames=600))

    def test_episode_budget_is_elapsed_plus_remaining(self) -> None:
        self.assertAlmostEqual(_episode_budget_s(SimpleNamespace(elapsed_s=0.2, info={"remaining_s": 59.8})), 60.0)
        self.assertIsNone(_episode_budget_s(SimpleNamespace(elapsed_s=3.0, info={"remaining_s": 0.0})))
        self.assertIsNone(_episode_budget_s(SimpleNamespace(elapsed_s=0.0, info={})))
        self.assertIsNone(_episode_budget_s(SimpleNamespace(elapsed_s=None, info={"remaining_s": "soon"})))
        self.assertIsNone(_episode_budget_s(SimpleNamespace(info=None)))


if __name__ == "__main__":
    unittest.main()
