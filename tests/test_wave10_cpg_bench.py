"""Wave 10.1 tests for SoM overlay renderer, dual-arm No-SoM vs SoM CPG validator, and 48-sample corpus."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from PIL import Image

from scripts.build_cpg_eval_corpus import build_corpus
from scripts.ggc_blackwell_bench import _cpg_eval_smoke_check, smoke_test, summarize_cpg_arm
from src.game_compiler.som import (
    MarkItem,
    cpg_eval_messages,
    evaluate_role_predictions,
    render_som,
    validate_cpg_eval_response,
)


def _valid_cpg_json(roles: dict[str, str]) -> str:
    return json.dumps({
        "policy": {
            "schema_version": "ggc_policy_v2",
            "ttl_frames": 300,
            "model_class": "constant_velocity",
            "weights": {"survive": 1.1, "reward": 0.8, "progress": 0.5, "explore": 0.3},
            "rules": [
                {"id": "evade", "when": {"fact": "hazard_imminent", "op": "eq", "value": True}, "action_kind": "evade_max_ttc"}
            ],
            "params": {
                "ttc_horizon_frames": 8,
                "dodge_margin_px": 16.0,
                "bfs_horizon": 8,
                "bfs_budget_us": 1500,
                "roi_min_samples": 2,
                "stall_frames": 120,
            },
        },
        "roles": roles,
    })


class WaveTenOneSoMAndBenchTests(unittest.TestCase):
    def test_render_som_keeps_entity_centers_unobstructed_and_fast(self) -> None:
        base = Image.new("RGB", (640, 480), (15, 20, 30))
        marks = [
            MarkItem(mark_id=f"M{i+1}", x=0.15 + (i % 6) * 0.14, y=0.2 + (i // 6) * 0.25,
                     w=0.08, h=0.09, vx=0.1, vy=-0.05, kind_hint="entity")
            for i in range(18)
        ]
        # Warmup + latency check
        som_img, mmap = render_som(base, marks)
        self.assertEqual(len(mmap), 18)
        for m in marks:
            cx, cy = int(round(m.x * 640)), int(round(m.y * 480))
            self.assertEqual(som_img.getpixel((cx, cy)), (15, 20, 30), f"Center obscured for {m.mark_id}")
        t0 = time.perf_counter()
        for _ in range(20):
            render_som(base, marks)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        self.assertLess(avg_ms, 15.0, f"render_som too slow: {avg_ms:.2f}ms")

    def test_dual_arm_prompts_share_identical_output_contract(self) -> None:
        img = Image.new("RGB", (320, 240), (10, 10, 10))
        _, mmap = render_som(img, [MarkItem("M1", 0.3, 0.4, 0.08, 0.08), MarkItem("M2", 0.7, 0.6, 0.08, 0.08)])
        m_no = cpg_eval_messages({"modal_open": False}, mmap, use_som=False)
        m_som = cpg_eval_messages({"modal_open": False}, mmap, use_som=True)
        self.assertEqual(m_no[0]["content"][0]["text"], m_som[0]["content"][0]["text"])
        p_no = json.loads(m_no[1]["content"][1]["text"])
        p_som = json.loads(m_som[1]["content"][1]["text"])
        self.assertIn("box_norm", p_no["marks"]["M1"])
        self.assertNotIn("box_norm", p_som["marks"]["M1"])

    def test_validator_enforces_zero_illegal_bindings_and_valid_policy(self) -> None:
        ok = validate_cpg_eval_response(_valid_cpg_json({"M1": "hero", "M2": "hazard"}), ["M1", "M2"])
        self.assertTrue(ok["schema_valid"])
        self.assertEqual(ok["illegal_bindings"], 0)

        unknown_id = validate_cpg_eval_response(_valid_cpg_json({"M1": "hero", "M9": "hazard"}), ["M1", "M2"])
        self.assertFalse(unknown_id["schema_valid"])
        self.assertEqual(unknown_id["illegal_bindings"], 1)

        bad_role = validate_cpg_eval_response(_valid_cpg_json({"M1": "boss_dragon"}), ["M1", "M2"])
        self.assertFalse(bad_role["schema_valid"])
        self.assertEqual(bad_role["illegal_bindings"], 1)

        extra_key = json.loads(_valid_cpg_json({"M1": "hero"}))
        extra_key["rogue"] = 1
        res_extra = validate_cpg_eval_response(json.dumps(extra_key), ["M1"])
        self.assertFalse(res_extra["schema_valid"])
        self.assertGreaterEqual(res_extra["illegal_bindings"], 1)

    def test_role_metrics_and_arm_summary_gates(self) -> None:
        truths = [
            {"M1": "hero", "M2": "hazard", "M3": "reward"},
            {"M1": "hero", "M2": "hazard", "M3": "ui_button"},
        ]
        preds = [
            {"M1": "hero", "M2": "hazard", "M3": "reward"},
            {"M1": "hero", "M2": "hazard", "M3": "ui_button"},
        ]
        metrics = evaluate_role_predictions(preds, truths)
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["hazard_recall"], 1.0)

        rec = [
            {"schema_valid": True, "illegal_bindings": 0, "parsed_roles": p, "truth_roles": t, "compile_ms": 1200.0}
            for p, t in zip(preds, truths)
        ]
        summary = summarize_cpg_arm(rec)
        self.assertTrue(summary["all_gates_pass"])

    def test_build_48_sample_corpus_and_blackwell_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = build_corpus(Path(td), seed=42, per_bucket=8)
            self.assertEqual(res["samples"], 48)
            lines = Path(res["manifest"]).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 48)
            buckets = {json.loads(l)["bucket"] for l in lines}
            self.assertEqual(len(buckets), 6)
        smoke = smoke_test()
        self.assertEqual(smoke["schema_valid"], 5)
        cpg_smoke = _cpg_eval_smoke_check()
        self.assertTrue(cpg_smoke["no_som_valid"])
        self.assertTrue(cpg_smoke["som_valid"])
        self.assertTrue(cpg_smoke["illegal_binding_rejected"])


if __name__ == "__main__":
    unittest.main()
