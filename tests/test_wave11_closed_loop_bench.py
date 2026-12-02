"""Exercise the Wave 11 stack through the shared simulator and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.bench_v11_closed_loop import (
    ARCHETYPES,
    P95_LIMIT_MS,
    SEED,
    SOAK_GAMES,
    run_archetype,
    run_reset_soak,
)
from src.game_compiler.runtime_guard import DegradeTier


class ArchetypeTests(unittest.TestCase):
    def check_archetype(self, name: str) -> dict:
        for seed in (SEED, 412):
            with self.subTest(archetype=name, seed=seed):
                first = run_archetype(name, seed=seed)
                second = run_archetype(name, seed=seed)
                self.assertEqual(first["status"], "PASS", first["errors"])
                self.assertGreater(first["v11_score"], first["idle_score"])
                self.assertGreater(first["step_p95_ms"], 0)
                self.assertEqual(
                    {key: value for key, value in first.items() if key != "step_p95_ms"},
                    {key: value for key, value in second.items() if key != "step_p95_ms"},
                )
        return first

    def test_scrolling_shooter(self) -> None:
        result = self.check_archetype("scrolling_shooter")
        events = result["v11_events"]
        self.assertGreater(events["scrolling_frames"], 0)
        self.assertEqual(events["camera_compensated"], 1)
        self.assertGreater(events["evade"], 0)
        self.assertLess(events.get("hazard_hits", 0), result["idle_events"]["hazard_hits"])
        self.assertGreater(events["reward_roles"], 0)

    def test_maze_sokoban(self) -> None:
        events = self.check_archetype("maze_sokoban")["v11_events"]
        self.assertGreater(events["navigate_topo"], 0)
        self.assertGreater(events["pushes"], 0)
        self.assertEqual(events.get("corner_deadlocks", 0), 0)

    def test_roguelike_modal_upgrade(self) -> None:
        events = self.check_archetype("roguelike_modal_upgrade")["v11_events"]
        self.assertGreater(events["upgrade_choice"], 0)
        self.assertGreater(events["game_over_overlay"], 0)
        self.assertEqual(events["upgrades"], 1)
        self.assertEqual(events["restarts"], 1)

    def test_rhythm_timed_pulse(self) -> None:
        result = self.check_archetype("rhythm_timed_pulse")
        self.assertEqual(result["v11_events"]["50ms_hits"], result["v11_score"])

    def test_moving_pointer_intercept(self) -> None:
        result = self.check_archetype("moving_pointer_intercept")
        self.assertEqual(result["v11_events"]["lead_hits"], result["v11_score"])

    def test_zero_hud_visual_pickup(self) -> None:
        name = "zero_hud_visual_pickup"
        self.assertIsNone(ARCHETYPES[name](SEED).view().score_text)
        result = self.check_archetype(name)
        events = result["v11_events"]
        self.assertGreaterEqual(events["visual_pickups"], 3)
        self.assertGreater(events["reward_roles"], 0)
        self.assertGreater(events["pursue_8way"], 0)


class BenchmarkTests(unittest.TestCase):
    def test_32_game_reset_soak(self) -> None:
        soak = run_reset_soak()
        self.assertEqual(soak["games"], SOAK_GAMES)
        self.assertEqual(soak["crashes"], 0, soak["errors"])
        self.assertEqual(soak["leaks"], [])
        self.assertEqual(soak["dirty_resets"], [])
        self.assertEqual(soak["deadline_misses"], 0)
        self.assertIs(soak["max_tier_reached"], DegradeTier.FULL)
        self.assertGreater(soak["step_p95_ms"], 0)
        self.assertLess(soak["step_p95_ms"], P95_LIMIT_MS)
        self.assertEqual(set(soak["peak_cache_sizes"]), {
            "attribution", "cpg_v3_graph", "flow_tracker", "topo_planner", "ui_state", "visual_reward",
        })
        self.assertTrue(all(soak["peak_cache_sizes"].values()))
        self.assertEqual(soak["status"], "PASS")

    def test_cli_json_and_exit_code(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="wave11-closed-loop-") as directory:
            target = Path(directory) / "benchmark.json"
            process = subprocess.run(
                [sys.executable, "-B", "scripts/bench_v11_closed_loop.py", "--json-out", str(target)],
                cwd=root, capture_output=True, text=True, timeout=60, check=False,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            report = json.loads(target.read_text(encoding="utf-8"))

        self.assertEqual(set(report), {"seed", "passed", "archetypes", "soak"})
        self.assertEqual(report["seed"], SEED)
        self.assertIs(report["passed"], True)
        self.assertEqual([row["archetype"] for row in report["archetypes"]], list(ARCHETYPES))
        for row in report["archetypes"]:
            with self.subTest(archetype=row["archetype"]):
                self.assertEqual(set(row), {
                    "archetype", "idle_score", "v11_score", "delta", "step_p95_ms",
                    "status", "idle_events", "v11_events", "errors",
                })
                self.assertEqual(row["delta"], row["v11_score"] - row["idle_score"])
                self.assertGreater(row["delta"], 0)
                self.assertGreater(row["step_p95_ms"], 0)
                self.assertEqual(row["status"], "PASS")
                self.assertEqual(row["errors"], [])
                self.assertIn(row["archetype"], process.stdout)
        self.assertEqual(set(report["soak"]), {
            "games", "steps", "crashes", "errors", "leaks", "dirty_resets", "peak_cache_sizes",
            "deadline_misses", "max_tier_reached", "step_p95_ms", "status",
        })
        self.assertEqual(report["soak"]["max_tier_reached"], "FULL")
        self.assertEqual(report["soak"]["games"], SOAK_GAMES)
        self.assertLess(report["soak"]["step_p95_ms"], P95_LIMIT_MS)
        self.assertIn("idle_score", process.stdout)
        self.assertIn("32-game soak PASS", process.stdout)


if __name__ == "__main__":
    unittest.main()
