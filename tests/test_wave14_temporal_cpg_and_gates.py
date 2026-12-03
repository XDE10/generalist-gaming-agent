"""Wave 14 temporal CPG corpus, promotion gate, and challenger CLI."""
from __future__ import annotations

import io
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image

from scripts.build_temporal_cpg_eval import CATEGORIES, build_corpus, main as build_main, self_check
from scripts.eval_challenger_promotion import main as eval_main
from src.game_compiler.promotion_gate import decide, paired_improvement, state_age_stats
from src.game_compiler.som import ALLOWED_ROLES


def _run(main, argv):
    with redirect_stdout(io.StringIO()) as stdout:
        code = main(argv)
    return code, stdout.getvalue()


def _unit(model_id, draft="none"):
    return {
        "model_id": model_id,
        "revision": "rev-1",
        "processor": "image-processor",
        "quantization": "bf16",
        "engine_version": "engine-1",
        "kv_dtype": "bf16",
        "draft_model": draft,
        "io_profile": "som-dsl",
    }


_ARCHETYPES = {
    "case-0": "constant_velocity",
    "case-1": "constant_velocity",
    "case-2": "grid",
    "case-3": "kinematic",
}


def _runs(score, latency, seeds=(1, 2), screenshots=0):
    rows = []
    for game, archetype in _ARCHETYPES.items():
        for seed in seeds:
            row = {
                "game_id": game,
                "seed": seed,
                "normalized_score": score,
                "archetype": archetype,
                "valid_dsl_latency_ms": latency,
                "ok": True,
            }
            if screenshots:
                row["screenshot_scores"] = [1.0] * screenshots
            rows.append(row)
    return rows


def _run_identity(model_id):
    fingerprint = hashlib.sha256(model_id.encode()).hexdigest()
    return {"harness_commit": "1" * 40, "bundle_source_commit": fingerprint[:40],
            "bundle_sha256": fingerprint, "runtime_files_sha256": fingerprint,
            "model_revision": fingerprint[:40], "processor_sha": "2" * 64,
            "engine_binary_sha": fingerprint, "wheel_lock_sha": "3" * 64,
            "route_config_sha": fingerprint, "flags": {}, "seed": 1, "cadence": 4}


def _payload(model_id, score, latency, **extra):
    draft = extra.pop("draft", "none")
    body = {
        "comparison_unit": _unit(model_id, draft),
        "run_identity": _run_identity(model_id),
        "p0_max_ms": 90.0, "wall_clock_s": 20000.0,
        "generation_error_rate": extra.pop("generation_error_rate", 0.0),
        "illegal_binding_rate": extra.pop("illegal_binding_rate", 0.0),
        "fatal_runtime_errors": extra.pop("fatal_runtime_errors", 0),
        "hazard_miss_rate": extra.pop("hazard_miss_rate", 0.0),
        "peak_vram_gib": extra.pop("peak_vram_gib", 40.0),
        "peak_host_ram_gib": extra.pop("peak_host_ram_gib", 16.0),
        "cold_start_s": extra.pop("cold_start_s", 8.0),
        "runs": extra.pop("runs", _runs(score, latency)),
    }
    body.update(extra)
    return body


class PromotionGateTests(unittest.TestCase):
    def test_promote_score_keeps_game_level_pairs(self):
        decision = decide(
            _payload("model-base", 0.25, 4000),
            _payload("model-challenger", 0.3125, 5000, draft="assistant", peak_vram_gib=80.0),
            suite="wild",
        )
        self.assertEqual(decision["verdict"], "PROMOTE_SCORE")
        self.assertEqual(decision["pairing"]["games"], 4)
        self.assertEqual(decision["pairing"]["paired_runs"], 8)
        self.assertEqual(decision["scores"]["wins"], 4)
        self.assertEqual(decision["scores"]["mean_normalized_delta"], 0.0625)
        self.assertGreater(decision["scores"]["paired_bootstrap_95_ci"][0], 0.0)
        self.assertEqual(decision["scores"]["wilcoxon"]["statistic"], 10.0)
        self.assertFalse(decision["latency"]["reduction_met"])
        self.assertFalse(decision["stability"]["resource_non_degraded"])
        self.assertEqual(decision["blocked_by"], [])

    def test_promote_efficiency_on_exact_p95_ratio(self):
        decision = decide(
            _payload("model-base", 0.25, 4000),
            _payload("model-challenger", 0.25, 3000, draft="assistant"),
            suite="wild",
        )
        self.assertEqual(decision["verdict"], "PROMOTE_EFFICIENCY")
        self.assertEqual(decision["latency"]["ratio"], 0.75)
        self.assertTrue(decision["latency"]["reduction_met"])
        self.assertTrue(decision["stability"]["resource_non_degraded"])
        self.assertIn("score_delta_below_threshold", decision["score_path"]["failed"])

    def test_keep_baseline_when_score_and_latency_are_mixed(self):
        decision = decide(
            _payload("model-base", 0.25, 4000),
            _payload("model-challenger", 0.26, 3600, draft="assistant"),
            suite="wild",
        )
        self.assertEqual(decision["verdict"], "KEEP_BASELINE")
        self.assertIn("score_delta_below_threshold", decision["blocked_by"])
        self.assertIn("latency_reduction_insufficient", decision["blocked_by"])

    def test_hard_gate_rejects_generation_and_illegal_bindings(self):
        generated = decide(
            _payload("model-base", 0.25, 4000),
            _payload("model-challenger", 0.3125, 2000, draft="assistant", generation_error_rate=0.01),
            suite="wild",
        )
        illegal = decide(
            _payload("model-base", 0.25, 4000),
            _payload("model-challenger", 0.3125, 2000, draft="assistant", illegal_binding_rate=0.01),
            suite="wild",
        )
        self.assertEqual(generated["verdict"], "KEEP_BASELINE")
        self.assertIn("hard_gate_generation_error_rate", generated["blocked_by"])
        self.assertEqual(illegal["verdict"], "KEEP_BASELINE")
        self.assertIn("hard_gate_illegal_binding_rate", illegal["blocked_by"])

    def test_archetype_regression_blocks_both_paths(self):
        def runs(scores):
            rows = []
            archetypes = ("constant_velocity", "constant_velocity", "constant_velocity", "ui_stack")
            for index, (score, archetype) in enumerate(zip(scores, archetypes)):
                rows.append({
                    "game_id": f"case-{index}",
                    "seed": 1,
                    "normalized_score": score,
                    "archetype": archetype,
                    "valid_dsl_latency_ms": 2000,
                    "ok": True,
                })
            return rows

        decision = decide(
            _payload("model-base", 0.5, 4000, runs=runs((0.5, 0.5, 0.5, 0.5))),
            _payload("model-challenger", 0.5, 2000, draft="assistant", runs=runs((0.75, 0.75, 0.75, 0.25))),
            suite="wild",
        )
        self.assertEqual(decision["scores"]["mean_normalized_delta"], 0.125)
        self.assertEqual(decision["archetypes"]["regressed"], ["ui_stack"])
        self.assertEqual(decision["verdict"], "KEEP_BASELINE")
        self.assertIn("archetype_regression", decision["blocked_by"])

    def test_equal_weight_ignores_screenshot_lists(self):
        def side(case0, case1):
            rows = [{
                "game_id": "case-0", "seed": 1, "normalized_score": case0,
                "archetype": "constant_velocity", "ok": True, "screenshot_scores": [1.0] * 30,
            }]
            rows.extend(
                {"game_id": "case-1", "seed": seed, "normalized_score": case1,
                 "archetype": "grid", "ok": True, "screenshot_scores": [1.0] * 30}
                for seed in range(9)
            )
            return _payload("model-base", 0.0, 1, runs=rows)

        challenger = side(0.5, 0.25)
        challenger["comparison_unit"] = _unit("model-challenger", "assistant")
        decision = decide(side(0.0, 0.25), challenger, suite="wild")
        self.assertEqual(decision["pairing"]["games"], 2)
        self.assertEqual(decision["pairing"]["paired_runs"], 10)
        self.assertEqual(decision["pairing"]["screenshot_rows_ignored"], 600)
        self.assertEqual(decision["scores"]["mean_normalized_delta"], 0.25)
        self.assertEqual(decision["scores"]["per_game"][0]["delta"], 0.5)

    def test_identical_comparison_unit_keeps_baseline(self):
        decision = decide(
            _payload("same-model", 0.25, 4000, draft="assistant"),
            _payload("same-model", 0.5, 2000, draft="assistant"),
            suite="wild",
        )
        self.assertEqual(decision["comparison_units"]["relation"], "identical")
        self.assertEqual(decision["verdict"], "KEEP_BASELINE")
        self.assertIn("identical_comparison_unit", decision["blocked_by"])

    def test_paired_improvement_accepts_either_clause(self):
        self.assertTrue(paired_improvement(0.01, False))
        self.assertTrue(paired_improvement(-0.01, True))
        self.assertFalse(paired_improvement(0.0, False))
        self.assertFalse(paired_improvement(None, False))

    def test_state_age_stats_from_controller_completions(self):
        stats = state_age_stats([
            {"request_id": "a", "issued_frame": 10, "observed_frame": 30, "status": "ready", "total_ms": 12.0,
             "crop_sizes": ()},
            {"issued_frame": 40, "observed_frame": 50, "status": "stale"},
            {"issued_frame": 0, "observed_frame": 100, "status": "expired"},
        ])
        self.assertEqual(stats["count"], 3)
        self.assertEqual(stats["state_age_frames"], {"p50": 20.0, "p95": 100.0, "max": 100.0})
        self.assertEqual(stats["stale_count"], 1)
        self.assertEqual(stats["expired_count"], 1)
        self.assertAlmostEqual(stats["stale_rate"], 1 / 3)
        self.assertAlmostEqual(stats["expired_rate"], 1 / 3)
        empty = state_age_stats([])
        self.assertEqual(empty["count"], 0)
        self.assertIsNone(empty["state_age_frames"]["p50"])
        self.assertIsNone(empty["stale_rate"])

    def test_forge_blindspot_shape_collapses_mutates_per_game(self):
        def report(model_id, scores):
            results = []
            for game, mutate, score in (
                ("case-0", False, scores[0]),
                ("case-0", True, scores[1]),
                ("case-1", False, scores[2]),
            ):
                results.append({
                    "game_id": game, "mutate": mutate, "seed": 1, "mode": "compiler", "ok": True,
                    "normalized_score": score, "archetype": "grid" if game == "case-0" else "kinematic",
                    "viewport": [320, 240], "episode_frames": 600, "valid_dsl_latency_ms": 4000,
                })
            return {
                "profile": "stage2_forge_blindspot",
                "selection": {"holdout": "blindspot", "cases": "blindspot"},
                "failures": 0,
                "generation_error_rate": 0.0,
                "illegal_binding_rate": 0.0,
                "fatal_runtime_errors": 0,
                "hazard_miss_rate": 0.0,
                "peak_vram_gib": 10.0,
                "peak_host_ram_gib": 4.0,
                "cold_start_s": 1.0,
                "comparison_unit": _unit(model_id, "none" if model_id == "model-base" else "assistant"),
        "run_identity": _run_identity(model_id), "p0_max_ms": 90.0, "wall_clock_s": 20000.0,
                "results": results,
            }

        decision = decide(
            report("model-base", (0.25, 0.25, 0.25)),
            report("model-challenger", (0.5, 0.25, 0.3125)),
            baseline_name="stage2_forge_blindspot_base.json",
            challenger_name="stage2_forge_blindspot_challenger.json",
        )
        self.assertEqual(decision["suite"], "forge")
        self.assertEqual(decision["pairing"]["games"], 2)
        self.assertEqual(decision["pairing"]["paired_runs"], 3)
        self.assertEqual(decision["scores"]["mean_normalized_delta"], 0.09375)


def _cpg(model_id, full):
    records = []
    for bucket, archetype, sample in (
        ("stress-a", "constant_velocity", "s-a"),
        ("stress-b", "ui_stack", "s-b"),
    ):
        truth = {"M1": "hero", "M2": "hazard"}
        records.append({
            "sample_id": sample,
            "bucket": bucket,
            "expected_model_class": archetype,
            "truth_roles": truth,
            "parsed_roles": truth if full else {"M1": "hero"},
            "post_repair_valid": True,
            "illegal_bindings": 0,
            "generation_error": None,
            "compile_ms": 8000,
        })
    return {
        "status": "completed",
        "generation_error_rate": 0.0,
        "illegal_binding_rate": 0.0,
        "fatal_runtime_errors": 0,
        "peak_vram_gib": 40.0,
        "peak_host_ram_gib": 12.0,
        "cold_start_s": 5.0,
        "comparison_unit": _unit(model_id, "none" if model_id == "model-base" else "assistant"),
        "run_identity": _run_identity(model_id), "p0_max_ms": 90.0, "wall_clock_s": 20000.0,
        "arms": {"plain": {"records": records}, "som": {"records": [dict(row) for row in records]}},
    }


class PromotionCliTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="wave14-promo-")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_cli_reads_wild_and_cpg_v3_reports(self):
        wild_base = self.root / "stage2_wild_js13k_base.json"
        wild_challenger = self.root / "stage2_wild_js13k_challenger.json"
        wild_base.write_text(json.dumps(_payload("model-base", 0.25, 4000, profile="wild_js13k")), encoding="utf-8")
        wild_challenger.write_text(
            json.dumps(_payload("model-challenger", 0.3125, 5000, draft="assistant", profile="wild_js13k")),
            encoding="utf-8",
        )
        wild_out = self.root / "wild_decision.json"
        code, text = _run(eval_main, [
            "--baseline", str(wild_base), "--challenger", str(wild_challenger), "--json-out", str(wild_out),
        ])
        self.assertEqual(code, 0, text)
        self.assertIn("PROMOTE_SCORE", text)
        self.assertIn("mean delta", text)
        self.assertEqual(json.loads(wild_out.read_text(encoding="utf-8"))["verdict"], "PROMOTE_SCORE")

        cpg_base = self.root / "cpg_v3_eval_base.json"
        cpg_challenger = self.root / "cpg_v3_eval_challenger.json"
        cpg_base.write_text(json.dumps(_cpg("model-base", False)), encoding="utf-8")
        cpg_challenger.write_text(json.dumps(_cpg("model-challenger", True)), encoding="utf-8")
        cpg_out = self.root / "cpg_decision.json"
        code, text = _run(eval_main, [
            "--baseline", str(cpg_base), "--challenger", str(cpg_challenger),
            "--suite", "cpg_v3", "--json-out", str(cpg_out),
        ])
        decision = json.loads(cpg_out.read_text(encoding="utf-8"))
        self.assertEqual(code, 0, text)
        self.assertEqual(decision["suite"], "cpg_v3")
        self.assertEqual(decision["verdict"], "PROMOTE_SCORE")
        self.assertEqual(decision["pairing"]["paired_runs"], 2)
        self.assertEqual(decision["scores"]["mean_normalized_delta"], 0.5)
        self.assertEqual(decision["hard_gates"]["hazard_miss_rate"]["challenger"], 0.0)


class TemporalCorpusTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="wave14-cpg-")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_generates_twenty_samples_deterministically(self):
        first = build_corpus(self.root / "a", seed=14)
        second = build_corpus(self.root / "b", seed=14)
        other = build_corpus(self.root / "c", seed=15)
        self.assertEqual(first["samples"], 20)
        self.assertEqual(first["per_category"], {category: 4 for category in CATEGORIES})
        self.assertEqual(first["corpus_sha256"], second["corpus_sha256"])
        self.assertNotEqual(first["corpus_sha256"], other["corpus_sha256"])
        rows = [json.loads(line) for line in Path(first["manifest"]).read_text(encoding="utf-8").splitlines()]
        self.assertEqual(Counter(row["bucket"] for row in rows), Counter({category: 4 for category in CATEGORIES}))
        for row in rows:
            self.assertTrue(set(row["truth_roles"].values()) <= ALLOWED_ROLES)
            self.assertEqual(set(row["truth_roles"]), {mark["mark_id"] for mark in row["marks"]})
            with Image.open(self.root / "a" / row["raw_image"]) as image:
                self.assertEqual(image.format, "PNG")
                self.assertEqual(image.size, (320, 240))
            with Image.open(self.root / "a" / row["som_image"]) as image:
                self.assertEqual(image.format, "PNG")
                self.assertGreater(image.size[0], 0)
        report = self_check(seed=14)
        self.assertTrue(report["ok"], report["problems"])
        self.assertTrue(report["deterministic"])
        self.assertTrue(report["som_boxes_valid"])
        self.assertTrue(report["prompt_compatible"])
        self.assertEqual(report["bench_reader_samples"], 20)
        code, text = _run(build_main, ["--self-check", "--seed", "14"])
        self.assertEqual(code, 0, text)
        self.assertTrue(json.loads(text)["ok"])


if __name__ == "__main__":
    unittest.main()
