"""Offline CLI acceptance tests for the Wave 18 validation harnesses."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path("D:/Codex/Artifacts") if os.name == "nt" else Path(tempfile.gettempdir())
FEATURE_FLAGS = {
    "GGC_VLM_BRIEF_CONTROLS",
    "GGC_HERO_DISCOVERY",
    "GGC_ORCHESTRATOR",
    "GGC_OPTION_EXECUTOR",
    "GGC_LEARNED_EVIDENCE_SHADOW",
}
VERDICTS = {
    "PROMOTE_SCORE",
    "PROMOTE_EFFICIENCY",
    "HOLD",
    "REJECT",
    "INCONCLUSIVE_MISSING_EVIDENCE",
}
RUN_FIELDS = {
    "harness_commit",
    "bundle_sha256",
    "flags",
    "route_config_sha",
    "raw_score",
    "normalized_score",
    "p95_ms",
    "vlm_policy_v2_mounted",
    "vlm_policy_v2_dispatched",
    "first_verified_control_frame",
    "first_verified_control_emitted_frame",
    "refresh_funnel",
    "effective_policy_coverage",
    "agent_errors",
}


class Wave18HarnessTests(unittest.TestCase):
    def run_cli(self, script: str, *arguments: str) -> tuple[dict, int]:
        with tempfile.TemporaryDirectory(prefix="wave18-test-", dir=ARTIFACTS) as scratch:
            output = Path(scratch) / "report.json"
            process = subprocess.Popen(
                [sys.executable, "-B", str(ROOT / "scripts" / script), *arguments, "--output", str(output)],
                cwd=ROOT,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
                     "TRANSFORMERS_OFFLINE": "1"},
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
            )
            with process:
                try:
                    stdout, stderr = process.communicate(timeout=180)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                    raise
                if process.returncode != 0:
                    diagnostic = output.read_text(encoding="utf-8") if output.is_file() else stdout
                    self.fail(f"{script} exited {process.returncode}\n{diagnostic[:3500]}\n{stderr[-4000:]}")
                self.assertTrue(output.is_file(), stdout[-2000:])
                return json.loads(output.read_text(encoding="utf-8")), process.pid

    def test_synthetic_ab_cli_records_all_pairs_and_promotion(self):
        from src.game_compiler.promotion_gate import decide

        report, cli_pid = self.run_cli("run_wave16_g4_ab_suite.py", "--dry-run-synthetic")
        self.assertEqual(report["mode"], "synthetic")
        self.assertEqual(report["verdict"], "HOLD")
        self.assertTrue(report["corpus"]["audit"]["shortcut_resistant"])
        self.assertEqual(report["corpus"]["audit"]["samples"], 24)
        self.assertEqual(report["corpus"]["samples"], 24)
        self.assertEqual(report["corpus"]["validation_errors"], [])
        self.assertRegex(report["corpus"]["corpus_sha256"], r"^[0-9a-f]{64}$")
        sizes = {"wild": 14, "forge": 20, "cpg_v3": 24}
        expected_verdicts = {"wild": "PROMOTE_SCORE", "forge": "PROMOTE_SCORE", "cpg_v3": "HOLD"}
        self.assertEqual(set(report["suites"]), set(sizes))
        for name, count in sizes.items():
            with self.subTest(suite=name):
                suite = report["suites"][name]
                baseline, candidate = suite["baseline"], suite["candidate"]
                gate = suite["promotion"]
                self.assertTrue(gate["pairing"]["complete"])
                self.assertEqual(gate["pairing"]["paired_runs"], count)
                self.assertEqual(gate["suite"], name)
                self.assertEqual(gate["verdict"], expected_verdicts[name])
                self.assertEqual(gate["comparison_units"]["relation"], "identical" if name == "cpg_v3" else "distinct")
                self.assertIn(gate["gate_verdict"], VERDICTS | {"KEEP_BASELINE"})
                self.assertTrue(gate["identity_gate"]["pass"], gate["identity_gate"])
                recomputed = decide(baseline, candidate, suite=name)
                self.assertEqual(gate["gate_verdict"], recomputed["verdict"])
                for field in ("pairing", "scores", "hard_gates"):
                    self.assertEqual(gate[field], recomputed[field])
                self.assertEqual([len(arm["runs"]) for arm in (baseline, candidate)], [count, count])
                identifiers = ("pair_id", "game_id", "seed", "run_id", "sample_id", "mutate")
                paired_keys = [
                    [tuple(run.get(field) for field in identifiers) for run in arm["runs"]]
                    for arm in (baseline, candidate)
                ]
                self.assertCountEqual(*paired_keys)
                self.assertEqual(len(set(paired_keys[0])), count)
                self.assertEqual(len({run["harness_commit"] for arm in (baseline, candidate)
                                      for run in arm["runs"]}), 1)
                for arm, flag_value in ((baseline, "0"), (candidate, "1")):
                    for row in arm["runs"]:
                        self.assertLessEqual(RUN_FIELDS, row.keys())
                        self.assertRegex(row["harness_commit"], r"^[0-9a-f]{40,64}$")
                        for field in ("bundle_sha256", "route_config_sha"):
                            self.assertRegex(row[field], r"^[0-9a-f]{64}$")
                        self.assertEqual({flag: row["flags"].get(flag) for flag in FEATURE_FLAGS},
                                         dict.fromkeys(FEATURE_FLAGS, flag_value))
                        for field in ("raw_score", "normalized_score", "p95_ms"):
                            self.assertTrue(math.isfinite(row[field]), field)
                        self.assertGreaterEqual(row["p95_ms"], 0)
                        self.assertEqual(row["agent_errors"], 0)
                        if name == "cpg_v3":
                            self.assertEqual(set(row["pair"]), {"plain", "som"})
                            self.assertEqual({item["sample_id"] for item in row["pair"].values()}, {row["sample_id"]})
        wild = report["suites"]["wild"]
        worker_pids = {wild[arm]["worker_pid"] for arm in ("baseline", "candidate")}
        self.assertEqual(len(worker_pids), 2)
        self.assertNotIn(cli_pid, worker_pids)
        for arm in ("baseline", "candidate"):
            self.assertEqual({run["worker_pid"] for run in wild[arm]["runs"]}, {wild[arm]["worker_pid"]})

    def test_ab_refuses_promotion_when_one_paired_score_is_missing(self):
        from scripts import run_wave16_g4_ab_suite as suite_runner

        suite = "wild"
        count = suite_runner.COUNTS[suite]

        def arm_report(arm, score):
            _, unit, provenance = suite_runner._fixture_inputs(arm)
            identity = {
                **provenance, "harness_commit": "1" * 40, "bundle_source_commit": "2" * 40,
                "bundle_sha256": "3" * 64, "runtime_files_sha256": "4" * 64,
                "seed": 7, "cadence": 4, "flags": suite_runner._flags(arm),
            }
            rows = [
                {"game_id": f"fixture-{index}", "run_id": str(index), "archetype": "fixture", "ok": True,
                 "raw_score": score, "normalized_score": score, "generation_attempts": 1, "step_ms": [10.0]}
                for index in range(count)
            ]
            return suite_runner._suite_report(suite, rows, identity, unit, {"peak_vram_gib": 0.0},
                                              wall=1.0, gameplay_times=[10.0] * count)

        baseline, candidate = arm_report("baseline", 0.25), arm_report("candidate", 0.75)
        self.assertEqual(suite_runner._promotion(suite, baseline, candidate)["verdict"], "PROMOTE_SCORE")
        candidate["runs"][-1]["normalized_score"] = None
        verdict = suite_runner._promotion(suite, baseline, candidate)
        self.assertEqual(verdict["verdict"], "INCONCLUSIVE_MISSING_EVIDENCE")
        self.assertFalse(verdict["pairing"]["complete"])
        self.assertEqual(verdict["pairing"]["paired_runs"], count - 1)
        self.assertIn(f"candidate.normalized_score ({count - 1}/{count})", verdict["missing_evidence"])

    def test_real_chimera_completes_all_32_game_boundaries(self):
        report, _ = self.run_cli("run_32game_soak_check.py", "--games", "32", "--steps-per-game", "20")
        self.assertTrue(report["passed"], report["violations"])
        self.assertEqual(report["games"], 32)
        self.assertEqual(report["steps_per_game"], 20)
        self.assertEqual(report["steps_completed"], 640)
        self.assertEqual(report["agent_instances"], 1)
        self.assertEqual(report["agent_errors"], 0)
        self.assertEqual(report["clean_game_boundaries"], 32)
        self.assertEqual(report["cross_game_state_leaks"], 0)
        self.assertEqual(report["violations"], [])
        self.assertGreaterEqual(report["p95_ms"], 0)
        self.assertLess(report["p95_ms"], 130)
        self.assertEqual(report["valid_actions"], report["steps_completed"] + report.get("terminal_actions", 0))
        self.assertTrue(math.isfinite(report["rss_delta_mb"]))
        self.assertLessEqual(report["rss_delta_mb"], report["rss_limit_mb"])
        high_water, limits = report["cache_high_water"], report["cache_limits"]
        self.assertTrue(high_water)
        self.assertEqual(set(high_water), set(limits))
        self.assertTrue(any(size > 0 for size in high_water.values()))
        for cache, size in high_water.items():
            self.assertLessEqual(size, limits[cache], cache)
        episodes = report["episodes"]
        self.assertEqual([episode["game_index"] for episode in episodes], list(range(1, 33)))
        self.assertEqual([episode["episode_epoch"] for episode in episodes], list(range(1, 33)))
        for episode in episodes:
            checks = episode["boundary_checks"]
            self.assertTrue(episode["clean_boundary"], checks)
            self.assertGreaterEqual(len(checks), 5)
            self.assertTrue(all(checks.values()), checks)
        self.assertEqual(sum(episode["valid_actions"] for episode in episodes), report["valid_actions"])

    def test_soak_rejects_a_control_left_over_at_the_next_boundary(self):
        from scripts import run_32game_soak_check as soak
        from src.chimera_agent import ChimeraAgent

        reset = ChimeraAgent._reset_episode

        def reset_with_stale_key(agent, **options):
            reset(agent, **options)
            agent.bootstrap.tried_keys.add(soak.PROBE_KEY)

        with tempfile.TemporaryDirectory(prefix="wave18-leak-test-", dir=ARTIFACTS) as scratch:
            output = Path(scratch) / "report.json"
            with patch.object(ChimeraAgent, "_reset_episode", reset_with_stale_key):
                code = soak.main(["--games", "2", "--steps-per-game", "2", "--output", str(output)])
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(code, 1)
        self.assertFalse(report["passed"])
        self.assertEqual(report["steps_completed"], 4)
        self.assertEqual(report["agent_errors"], 0)
        self.assertEqual(report["clean_game_boundaries"], 1)
        self.assertEqual(report["cross_game_state_leaks"], 1)
        self.assertFalse(report["episodes"][1]["boundary_checks"]["ui_bootstrap"])


if __name__ == "__main__":
    unittest.main()
