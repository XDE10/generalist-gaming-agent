"""Tests for evaluator-only --bench-truth readout in wild_js13k_runner and notebook JSON validity."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.game_forge.wild_js13k_runner import _read_bench_truth


class WildBenchTruthTests(unittest.TestCase):
    def test_valid_bench_truth_readout_and_normalization(self) -> None:
        game = SimpleNamespace(
            bench_truth=lambda: {
                "phase": "playing",
                "score": 120,
                "best_score": 250,
                "human_reference": 500,
                "seed_id": 42,
            }
        )
        res = _read_bench_truth(game)
        self.assertIsNotNone(res)
        self.assertEqual(res["phase"], "playing")
        self.assertEqual(res["best_score"], 250.0)
        self.assertEqual(res["normalized_score"], 0.5)

    def test_invalid_phase_or_non_finite_score_raises(self) -> None:
        bad_phase = SimpleNamespace(bench_truth=lambda: {"phase": "hacked", "best_score": 10})
        with self.assertRaises(ValueError):
            _read_bench_truth(bad_phase)

        bad_score = SimpleNamespace(bench_truth=lambda: {"phase": "playing", "best_score": float("nan")})
        with self.assertRaises(ValueError):
            _read_bench_truth(bad_score)

    def test_missing_bench_returns_none(self) -> None:
        empty = SimpleNamespace(bench_truth=lambda: None)
        self.assertIsNone(_read_bench_truth(empty))

    def test_blackwell_notebook_valid_json_with_cpg_eval_mode(self) -> None:
        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "ggc_blackwell_bench.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        full_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("run_cpg_benchmarks", full_src)
        self.assertIn("cpg_eval", full_src)


if __name__ == "__main__":
    unittest.main()
