"""CPU-only checks for the Wave 12 paired CPG v3 benchmark and bundle."""
from __future__ import annotations

import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from scripts.build_submission_bundle import RUNTIME_FILES, build_bundle
from scripts.ggc_blackwell_bench import evaluate_cpg_v3_sample, run_cpg_v3_eval, smoke_test
from src.game_compiler.cpg_v3_prompt import cpg_v3_few_shot_examples


TRUTH = {"M1": "hero", "M2": "hazard"}
COLOR = (15, 19, 27)


def _response(roles=None):
    return json.dumps({
        "policy": cpg_v3_few_shot_examples()[0].output["policy"],
        "roles": TRUTH if roles is None else roles,
    })


def _scratch():
    if os.name != "nt":
        return tempfile.TemporaryDirectory(prefix="wave12-cpg-v3-")
    root = Path("D:/Codex/Artifacts/wave12-worker-r-tests")
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="wave12-cpg-v3-", dir=root)


class WaveTwelveBlackwellV3Tests(unittest.TestCase):
    def test_clean_response_is_raw_and_post_repair_valid(self):
        score = evaluate_cpg_v3_sample(_response(), TRUTH.keys())
        self.assertTrue(score["raw_json_valid"])
        self.assertTrue(score["raw_schema_valid"])
        self.assertTrue(score["post_repair_valid"])
        self.assertEqual(score["parsed_roles"], TRUTH)
        self.assertEqual(score["illegal_bindings"], 0)
        self.assertEqual(score["repairs"], [])

    def test_dirty_wrappers_and_truncation_repair_to_same_roles(self):
        clean = _response()
        fenced = "```json\n" + clean + "\n```"
        thinking = "<think>inspect</think>\n" + clean
        truncated = clean[:-1]
        combined = "<think>inspect</think>\n```json\n" + truncated + "\n```"
        for raw in (fenced, thinking, truncated, combined):
            with self.subTest(raw=raw):
                score = evaluate_cpg_v3_sample(raw, TRUTH.keys())
                self.assertFalse(score["raw_json_valid"])
                self.assertTrue(score["post_repair_valid"])
                self.assertEqual(score["parsed_roles"], TRUTH)
                self.assertEqual(score["illegal_bindings"], 0)
                self.assertTrue(score["repairs"])

    def test_unrepairable_response_is_rejected_without_roles(self):
        for raw, allowed in (("no usable response", TRUTH.keys()), ("", ()), ('{"policy":null}', ())):
            with self.subTest(raw=raw):
                score = evaluate_cpg_v3_sample(raw, allowed)
                self.assertFalse(score["raw_schema_valid"])
                self.assertFalse(score["post_repair_valid"])
                self.assertEqual(score["parsed_roles"], {})
                self.assertEqual(score["illegal_bindings"], 0)
                self.assertTrue(score["post_repair_errors"])

    def test_repairs_drop_fabricated_marks_and_illegal_roles(self):
        score = evaluate_cpg_v3_sample(
            _response({"M1": "hero", "M2": "dragon", "M404": "hazard"}),
            TRUTH.keys(),
        )
        self.assertTrue(score["raw_json_valid"])
        self.assertFalse(score["raw_schema_valid"])
        self.assertTrue(score["post_repair_valid"])
        self.assertEqual(score["dropped_mark_ids"], ["M404"])
        self.assertEqual(score["dropped_illegal_roles"], ["illegal_role_dropped:M2"])
        self.assertEqual(score["parsed_roles"], {"M1": "hero"})
        self.assertEqual(score["illegal_bindings"], 0)

    def test_paired_archive_run_resumes_completed_models_and_retries_failures(self):
        with _scratch() as temporary:
            root = Path(temporary)
            corpus_dir = root / "cpg_eval_48"
            corpus_dir.mkdir()
            raw = corpus_dir / "raw.png"
            original = Image.new("RGB", (100, 80), COLOR)
            original.save(raw)
            marks = [
                {"mark_id": "M1", "x": 0.25, "y": 0.6, "w": 0.1, "h": 0.1},
                {"mark_id": "M2", "x": 0.7, "y": 0.3, "w": 0.1, "h": 0.1},
            ]
            rows = [
                {
                    "sample_id": tag, "world_summary": {"sample_tag": tag},
                    "raw_image": raw.name, "marks": marks, "truth_roles": TRUTH,
                }
                for tag in ("first", "second")
            ]
            manifest = corpus_dir / "cpg_eval_48.jsonl"
            manifest.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
            archive_path = root / "cpg_eval_48.tar.gz"
            with tarfile.open(archive_path, "w:gz") as archive:
                archive.add(corpus_dir, arcname=corpus_dir.name)

            families = ("qwen3_5", "qwen3_vl", "gemma4")
            models = {family: root / family for family in families}
            report_dir = root / "reports"
            calls = []
            fail_gemma = True

            def stub(family, model_path, messages, image):
                self.assertEqual(model_path, models[family].resolve())
                self.assertEqual(len(messages), 8)
                payload = json.loads(messages[-1]["content"][-1]["text"])
                self.assertEqual(set(payload["marks"]), TRUTH.keys())
                tag = payload["world"]["sample_tag"]
                arm = payload["arm"]
                calls.append((family, tag, arm))
                if fail_gemma and family == "gemma4":
                    raise RuntimeError("synthetic model failure")
                if arm == "no_som":
                    self.assertIn("box_norm", payload["marks"]["M1"])
                    self.assertEqual(image.tobytes(), original.tobytes())
                    return _response() if tag == "first" else _response({"M1": "hero", "M2": "neutral"})
                self.assertNotIn("box_norm", payload["marks"]["M1"])
                self.assertNotEqual(image.tobytes(), original.tobytes())
                if tag == "first":
                    return _response()
                return "```json\n" + _response({**TRUTH, "M404": "hazard"})[:-1] + "\n```"

            with patch("scripts.ggc_blackwell_bench.require_blackwell", side_effect=AssertionError("GPU")):
                report = run_cpg_v3_eval(models, archive_path, report_dir, model_runner=stub)
                self.assertIsNone(report["hardware"])
                self.assertEqual(report["samples"], 2)
                self.assertEqual(report["models"]["gemma4"]["status"], "failed")
                self.assertFalse((report_dir / "cpg_v3_eval_gemma4.complete.json").exists())
                self.assertEqual(
                    calls[:4],
                    [("qwen3_5", tag, arm) for tag, arm in (
                        ("first", "no_som"), ("first", "som"), ("second", "som"), ("second", "no_som"),
                    )],
                )
                entry = report["models"]["qwen3_5"]
                self.assertEqual(entry["status"], "completed")
                plain, som = (entry["arms"][arm] for arm in ("plain", "som"))
                self.assertEqual(plain["raw_json_valid_rate"], 1.0)
                self.assertEqual(som["raw_json_valid_rate"], 0.5)
                self.assertEqual(plain["role_metrics"]["macro_f1"], 0.8333)
                self.assertEqual(plain["role_metrics"]["hazard_recall"], 0.5)
                self.assertEqual(som["role_metrics"]["macro_f1"], 1.0)
                self.assertEqual(som["role_metrics"]["hazard_recall"], 1.0)
                self.assertEqual(som["raw_illegal_mark_rate"], 0.5)
                self.assertEqual(entry["som_macro_f1_delta"], 0.1667)
                for arm in (plain, som):
                    self.assertEqual(arm["post_repair_valid_rate"], 1.0)
                    self.assertEqual(arm["illegal_mark_rate"], 0.0)
                    self.assertEqual(arm["compile_ms"]["count"], 2)
                    self.assertGreaterEqual(arm["compile_ms"]["p95"], 0.0)
                    self.assertEqual([item["sample_id"] for item in arm["records"]], ["first", "second"])

                path = report_dir / "cpg_v3_eval_qwen3_5.json"
                saved = path.read_bytes()
                persisted = json.loads(saved)
                self.assertEqual(persisted, entry)
                json.dumps(persisted, allow_nan=False)
                calls.clear()
                fail_gemma = False
                resumed = run_cpg_v3_eval(models, archive_path, report_dir, model_runner=stub, resume=True)
                self.assertEqual({family for family, _, _ in calls}, {"gemma4"})
                self.assertEqual(len(calls), 4)
                self.assertEqual(resumed["models"]["qwen3_5"], {**entry, "resumed": True})
                self.assertTrue(resumed["models"]["qwen3_vl"]["resumed"])
                self.assertEqual(resumed["models"]["gemma4"]["status"], "completed")
                self.assertEqual(path.read_bytes(), saved)

                calls.clear()
                path.write_bytes(saved + b" ")
                recovered = run_cpg_v3_eval(models, archive_path, report_dir, model_runner=stub, resume=True)
                self.assertEqual({family for family, _, _ in calls}, {"qwen3_5"})
                self.assertEqual(recovered["models"]["qwen3_5"]["status"], "completed")
                self.assertNotIn("resumed", recovered["models"]["qwen3_5"])

                calls.clear()
                updated = run_cpg_v3_eval(
                    models, manifest, report_dir, max_visual_tokens=1234, model_runner=stub, resume=True,
                )
                self.assertEqual(len(calls), 12)
                self.assertTrue(all(item["status"] == "completed" for item in updated["models"].values()))

    def test_cpu_smoke_keeps_exact_legacy_keys(self):
        result = smoke_test()
        self.assertEqual(set(result), {
            "requests", "visual_inputs_per_request", "schema_valid", "wrong_gpu_rejected",
            "cpu_buffer_residency_checked", "family_cpu_smoke_counts",
        })
        self.assertEqual(result["schema_valid"], 5)
        self.assertTrue(result["wrong_gpu_rejected"])
        self.assertTrue(result["cpu_buffer_residency_checked"])

    def test_wave12_modules_are_in_runtime_and_zip(self):
        modules = {"src/game_compiler/cpg_v3_prompt.py", "src/game_compiler/meta_scheduler.py"}
        self.assertLessEqual(modules, set(RUNTIME_FILES))
        with _scratch() as temporary:
            root = Path(temporary)
            zip_path = root / "submission.zip"
            manifest = build_bundle(root / "working", zip_path=zip_path)
            with ZipFile(zip_path) as archive:
                self.assertLessEqual(modules, set(archive.namelist()))
            self.assertLessEqual(modules, set(manifest["files"]))


if __name__ == "__main__":
    unittest.main()
