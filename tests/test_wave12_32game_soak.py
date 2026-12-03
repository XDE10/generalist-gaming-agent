"""CPU-only acceptance tests for the Kaggle single-agent soak harness."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import unittest

from scripts.audit_32game_soak import ROOT, run_32game_soak


class Wave1232GameSoakTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline_threads = threading.active_count()
        cls.report = run_32game_soak(games=32, steps_per_game=20)
        cls.ending_threads = threading.active_count()

    def test_all_six_gates_across_32_games(self):
        self.assertTrue(self.report["passed"], self.report)
        self.assertEqual(self.report["gates"], {
            "zero_exceptions": True,
            "zero_protocol_errors": True,
            "zero_cache_leaks": True,
            "zero_thread_leaks": True,
            "p95_under_20_ms": True,
            "deterministic_rule_actions": True,
        })
        self.assertLess(self.report["p95_step_ms"], 20.0)
        self.assertEqual(self.ending_threads, self.baseline_threads)
        self.assertEqual([run["mode"] for run in self.report["runs"]], ["rule", "rule", "compiler"])
        for run in self.report["runs"]:
            with self.subTest(mode=run["mode"]):
                self.assertEqual(run["actions_validated"], 640)
                self.assertEqual(run["restarts_seen"], 32)
                self.assertEqual(run["protocol_errors"], 0)
                self.assertEqual(run["exception_count"], 0)
                self.assertEqual(run["cache_leaks"], [])
                self.assertEqual(run["leaked_threads"], [])
                self.assertEqual(run["thread_delta"], 0)

    def test_rule_action_hash_is_identical_across_two_runs(self):
        first, second, _ = self.report["runs"]
        self.assertRegex(first["action_hash"], r"\A[0-9a-f]{64}\Z")
        self.assertEqual(first["action_hash"], second["action_hash"])

    def test_cli_writes_stable_json_and_exits_zero(self):
        artifacts = Path("D:/Codex/Artifacts") if os.name == "nt" else None
        if artifacts is not None:
            artifacts.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="wave12-32game-soak-", dir=artifacts) as tmp:
            args = [sys.executable, "-B", str(ROOT / "scripts" / "audit_32game_soak.py"),
                    "--games", "6", "--steps-per-game", "24"]
            reports = []
            for attempt in range(2):
                output = Path(tmp) / f"report-{attempt}.json"
                result = subprocess.run([*args, "--json-out", str(output)], cwd=ROOT, capture_output=True,
                                        text=True, timeout=90, check=False)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("compiler P95", result.stdout)
                self.assertEqual(result.stdout.count("thread delta +0"), 3)
                reports.append(output.read_bytes())
            self.assertEqual(*reports)
            certificate = json.loads(reports[0])
            self.assertTrue(certificate["passed"])
            self.assertEqual(certificate["games"], 6)
            self.assertEqual(certificate["steps_per_game"], 24)
            self.assertEqual(len(certificate["gates"]), 6)
            self.assertTrue(all(certificate["gates"].values()))


if __name__ == "__main__":
    unittest.main()
