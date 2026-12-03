"""Offline checks for the Wave 12.9 competition release reporter."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
REPORTER = ROOT / "scripts" / "run_v12_ablation_report.py"
ARTIFACTS = Path("D:/Codex/Artifacts")


def _steps(step_ms: float = 10.0) -> list[dict]:
    return [
        {"source_frame": frame, "step_ms": step_ms, "receipt": {"ok": True}}
        for frame in range(4, 404, 4)
    ]


def _forge_rows() -> list[dict]:
    rows = []
    for game, family, mutate, seed, score_delta, gameover_delta in (
        ("alpha", "platform", False, 41, 0.0, 1),
        ("alpha", "platform", False, 42, 0.5, -1),
        ("alpha", "platform", True, 41, 0.5, 2),
        ("beta", "platform", False, 41, 0.0, -1),
        ("gamma", "puzzle", False, 41, -0.0625, 1),
    ):
        for arm in ("rule", "compiler"):
            compiler = arm == "compiler"
            score = 0.25 + (score_delta if compiler else 0.0)
            rows.append({
                "game_id": game,
                "family": family,
                "mode": arm,
                "mutate": mutate,
                "seed": seed,
                "browser_seed": seed,
                "browser_version": "fixture",
                "query": f"seed={seed}",
                "holdout": "main",
                "viewport_expected": [640, 480],
                "episode_frames": 404,
                "frames_run": 404,
                "normalized_score": None if game == "gamma" else score,
                "raw_best": score * 16,
                "scoring": {"metric": "score", "direction": "maximize", "reference": 16, "floor": 0},
                "gameovers": 1 + (gameover_delta if compiler else 0),
                "action_hash": f"{game}-{mutate}-{seed}-{arm}",
                "ok": True,
                "errors": [],
                "next_grid_hits": 99,
                "next_grid_opportunities": 99,
                "decision_trace": _steps(),
            })
    rows[1]["compiler_stats"] = {
        "ui_escape_dispatched": 2,
        "launch_probe_dispatched": 1,
        "first_verified_control_emitted_frame": 0,
        "evidence_reject:stale_picture": 2,
        "evidence_reject:unstable_scene": 3,
        "shield_veto:unknown": 1,
        "shield_veto:collision": 4,
    }
    return rows


def _write_forge(directory: Path, rows: list[dict]) -> Path:
    directory.mkdir(exist_ok=True)
    path = directory / f"synthetic_{directory.name.rsplit('_', 1)[-1]}.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump({"results": rows, "expected_episodes": len(rows), "failures": 0}, stream)
    return directory


def _write_wild(path: Path) -> Path:
    arms: dict[str, dict] = {"rule": {}, "compiler": {}}
    for game, score_delta, gameover_delta in (
        ("tower", 0.125, -1),
        ("orbit", 0.0, 0),
        ("maze", -0.0625, 0),
    ):
        for arm in arms:
            compiler = arm == "compiler"
            arms[arm][game] = {
                "game": game,
                "score": 0.25 + (score_delta if compiler else 0.0),
                "status": "ok",
                "action_errors": [],
                "action_error_count": 0,
                "gameovers": 1 + (gameover_delta if compiler else 0),
            }
    path.write_text(json.dumps({"games": list(arms["rule"]), "arms": arms}), encoding="utf-8")
    return path


class Wave12AblationReportTests(unittest.TestCase):
    def setUp(self) -> None:
        base = ARTIFACTS if os.name == "nt" and ARTIFACTS.is_dir() else None
        self.temp = Path(self.enterContext(
            tempfile.TemporaryDirectory(prefix="wave12-ablation-tests-", dir=base)
        ))

    def run_report(self, forge_dirs: list[Path], wild: Path, *options: str) -> tuple[dict, str]:
        markdown_path = self.temp / "report.md"
        json_path = self.temp / "report.json"
        command = [sys.executable, "-B", str(REPORTER)]
        for directory in forge_dirs:
            command.extend(("--forge-dir", str(directory)))
        command.extend((
            "--wild-json", str(wild), "--out-md", str(markdown_path), "--out-json", str(json_path),
            *options,
        ))
        completed = subprocess.run(
            command, cwd=ROOT, capture_output=True, encoding="utf-8", timeout=30, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr or completed.stdout)
        return json.loads(json_path.read_text(encoding="utf-8")), markdown_path.read_text(encoding="utf-8")

    def test_paired_score_statistics_and_passing_release(self) -> None:
        forge = _write_forge(self.temp / "forge_lockstep_w12", _forge_rows())
        wild = _write_wild(self.temp / "wild25_w10_paired.json")
        report, markdown = self.run_report([forge], wild)
        repeated, _ = self.run_report([forge], wild)
        datasets = {dataset["benchmark"]: dataset for dataset in report["datasets"]}
        forge_scores = datasets["forge"]["metrics"]
        self.assertEqual(
            (forge_scores["pairs"], forge_scores["conditions"], forge_scores["families"]), (5, 4, 2),
        )
        self.assertEqual((forge_scores["wins"], forge_scores["ties"], forge_scores["losses"]), (2, 1, 1))
        self.assertAlmostEqual(forge_scores["mean_normalized_delta"], 0.171875)
        self.assertEqual(forge_scores["ci_95"], [-0.0625, 0.25])
        self.assertEqual(
            [dataset["metrics"] for dataset in report["datasets"]],
            [dataset["metrics"] for dataset in repeated["datasets"]],
        )
        self.assertAlmostEqual(forge_scores["worst_10pct_cvar_delta"], -0.0625)
        self.assertAlmostEqual(forge_scores["gameover_delta"], 0.5)
        wild_scores = datasets["wild"]["metrics"]
        self.assertEqual((wild_scores["wins"], wild_scores["ties"], wild_scores["losses"]), (1, 1, 1))
        self.assertAlmostEqual(wild_scores["mean_normalized_delta"], 0.0625 / 3)
        self.assertAlmostEqual(wild_scores["worst_10pct_cvar_delta"], -0.0625)
        self.assertAlmostEqual(wild_scores["gameover_delta"], -1 / 3)
        telemetry = datasets["forge"]["r11"]
        self.assertEqual((telemetry["ui_escape_dispatched"], telemetry["launch_probe_dispatched"]), (2, 1))
        self.assertEqual(telemetry["first_verified_control_emitted_frame"]["frames"], [0])
        self.assertEqual(
            list(telemetry["top_evidence_reject"].items()),
            [("evidence_reject:unstable_scene", 3), ("evidence_reject:stale_picture", 2)],
        )
        self.assertEqual(
            list(telemetry["top_shield_veto"].items()),
            [("shield_veto:collision", 4), ("shield_veto:unknown", 1)],
        )
        self.assertEqual(report["verdict"], "GO")
        self.assertEqual(report["gates"]["rule_baseline_zero_drift"]["status"], "SKIP")
        self.assertEqual({gate["status"] for gate in report["gates"].values()}, {"PASS", "SKIP"})
        self.assertIn("GO", markdown)

    def test_release_gates_block_errors_deadline_spikes_and_regressions(self) -> None:
        wild = _write_wild(self.temp / "wild25_w10_paired.json")
        forge_dir = self.temp / "forge_lockstep_w12"
        spike = _steps()
        spike[0]["step_ms"] = 131.0
        cases = (
            ("protocol", "zero_crashes_and_protocol_errors", {"errors": ["protocol error: invalid action"]}),
            ("deadline", "p95_step_under_threshold", {"decision_trace": spike}),
            ("p95", "p95_step_under_threshold", {"decision_trace": _steps(65.0)}),
            ("grid", "next_grid_hit_rate_ge_99pct", {"next_grid_hits": 0}),
            ("tail", "worst_10pct_no_severe_regression", {"raw_best": 0}),
        )
        for case, gate, changes in cases:
            with self.subTest(case=case):
                rows = _forge_rows()
                row = next(row for row in rows if row["mode"] == "compiler" and row["game_id"] == "gamma")
                row.update(changes)
                report, markdown = self.run_report([_write_forge(forge_dir, rows)], wild)
                self.assertEqual(report["gates"][gate]["status"], "FAIL")
                self.assertEqual(report["verdict"], "NO-GO")
                self.assertIn("NO-GO", markdown)
                if case == "deadline":
                    forge = next(dataset for dataset in report["datasets"] if dataset["benchmark"] == "forge")
                    self.assertLess(forge["arms"]["compiler"]["p95_step_ms"], 65.0)

    def test_historical_rule_freeze_drift(self) -> None:
        forge_w12 = _write_forge(self.temp / "forge_lockstep_w12", _forge_rows())
        forge_w10 = _write_forge(self.temp / "forge_lockstep_w10", _forge_rows())
        rows = _forge_rows()
        rows[0]["action_hash"] = "drifted"
        forge_w9 = _write_forge(self.temp / "forge_lockstep_w9", rows)
        wild = _write_wild(self.temp / "wild25_w10_paired.json")

        clean, _ = self.run_report([forge_w12, forge_w10], wild, "--check-rule-drift")
        self.assertEqual(clean["gates"]["rule_baseline_zero_drift"]["status"], "PASS")
        drift, _ = self.run_report([forge_w9, forge_w12, forge_w10], wild, "--check-rule-drift")
        self.assertEqual(
            {dataset["wave"] for dataset in drift["datasets"] if dataset["benchmark"] == "forge"},
            {"W9", "W10", "W12"},
        )
        self.assertEqual(drift["gates"]["rule_baseline_zero_drift"]["status"], "FAIL")
        self.assertEqual(drift["verdict"], "NO-GO")

    def test_real_local_captures(self) -> None:
        forge = ROOT / "runs" / "forge_lockstep_w12"
        wild = ROOT / "runs" / "wild_js13k_w10" / "wild25_w10_paired.json"
        if not all(path.is_file() for path in (
            forge / "eight_1200f_w12.json.gz", forge / "blindspot_600f_w12.json.gz", wild,
        )):
            self.skipTest("Wave 12 Forge and Wave 10 Wild captures are unavailable")
        report, markdown = self.run_report([forge], wild)
        datasets = {dataset["benchmark"]: dataset for dataset in report["datasets"]}
        self.assertEqual(datasets["forge"]["metrics"]["pairs"], 28)
        self.assertEqual(datasets["wild"]["metrics"]["pairs"], 25)
        self.assertIn(report["verdict"], ("GO", "NO-GO"))
        self.assertIn(report["verdict"], markdown)


if __name__ == "__main__":
    unittest.main()
