from __future__ import annotations

import copy
import json
import tarfile
import unittest
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.ggc_blackwell_bench import (
    FIRST_PASS_METRICS,
    OBSERVE_PLAN,
    SAMPLE_DIR,
    SAMPLE_NAME,
    WILD_CATEGORIES,
    WILD_DATASET_VERSION,
    WILD_MANIFEST_NAME,
    _archive_member_path,
    assess_response,
    compile_one,
    read_manifest,
    request_from_row,
    summarize_p0,
    summarize_results,
)
from src.game_compiler.compiler import deterministic_repair


class _Batch(dict):
    def to(self, device):
        if device != "cpu":
            raise AssertionError("Test batch moved to a non-CPU device")
        return self


class _Processor:
    def __init__(self, raw):
        self.raw = raw

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.template_kwargs = kwargs
        return "native template rendered"

    def __call__(self, *, text, images, return_tensors):
        if text != ["native template rendered"] or return_tensors != "pt":
            raise AssertionError("Model inputs did not use the native template")
        self.images = images
        return _Batch(input_ids=np.array([[10, 5, 5, 5]]), pixel_values=np.array([1]))

    def batch_decode(self, tokens, *, skip_special_tokens):
        self.decoded = tokens.tolist(), skip_special_tokens
        # Mimic a thinking marker registered as special in the tokenizer.
        return [self.raw.removeprefix("<think>") if skip_special_tokens else self.raw]


class _Model:
    def __init__(self, model_type):
        self.config = SimpleNamespace(model_type=model_type, image_token_id=5)
        self.generation_config = SimpleNamespace(eos_token_id=[2, 9])

    def generate(self, *, input_ids, pixel_values, max_new_tokens, do_sample, streamer):
        if max_new_tokens != 384 or do_sample:
            raise AssertionError("Benchmark generation must remain bounded and deterministic")
        streamer.put(input_ids)
        for token in (20, 21, 9):
            streamer.put(np.array([token]))
        streamer.end()
        return np.concatenate((input_ids, [[20, 21, 9]]), axis=1)


class BlackwellMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = SAMPLE_DIR / SAMPLE_NAME
        cls.row = read_manifest(cls.manifest, 5)[0]
        cls.request = request_from_row(cls.row)

    def test_each_family_uses_native_template_and_three_pil_inputs(self):
        for model_type, expected in (
            ("qwen3_5_moe", "qwen3_5"), ("qwen3_vl", "qwen3_vl"), ("gemma4", "gemma4"),
        ):
            with self.subTest(family=expected):
                processor = _Processor(json.dumps(OBSERVE_PLAN))
                result = compile_one(self.manifest, self.row, processor, _Model(model_type), device="cpu", three_shot=True)
                self.assertTrue(result["schema_valid"])
                self.assertEqual(result["model_family"], expected)
                self.assertEqual(result["template_profile"], "three_shot")
                self.assertEqual(sum(message["role"] == "assistant" for message in processor.messages), 3)
                self.assertEqual(processor.messages[0]["role"], "system")
                self.assertEqual([item["type"] for item in processor.messages[-1]["content"]], ["image"] * 3 + ["text"])
                self.assertEqual(processor.template_kwargs.get("enable_thinking"), None if expected == "gemma4" else False)
                self.assertTrue(all(isinstance(image, Image.Image) and image.mode == "RGB" for image in processor.images))
                self.assertEqual(processor.decoded, ([[20, 21]], False))
                self.assertEqual(result["output_tokens"], 3)
                self.assertEqual(result["visual_tokens"], 3)
                self.assertGreaterEqual(result["compile_ms"], result["ttft_ms"])
                self.assertGreaterEqual(result["ttft_ms"], result["prefill_to_first_token_ms"])
                self.assertGreaterEqual(result["compile_ms"], result["validation_ms"])
        with self.assertRaisesRegex(ValueError, "does not match"):
            compile_one(self.manifest, self.row, _Processor("{}"), _Model("gemma4"), device="cpu", model_family="qwen3_5")

    def test_reasoning_marker_is_preserved_until_rejection(self):
        processor = _Processor("<think>" + json.dumps(OBSERVE_PLAN))
        result = compile_one(self.manifest, self.row, processor, _Model("qwen3_5"), device="cpu")
        self.assertFalse(result["first_pass"]["raw_json_parse_pass"])
        self.assertFalse(result["repair_attempted"])
        self.assertFalse(result["schema_valid"])

    def test_six_diagnostics_and_combined_gate(self):
        good = assess_response(json.dumps(OBSERVE_PLAN), self.request)
        self.assertEqual(good["first_pass"], dict.fromkeys(FIRST_PASS_METRICS, True))
        self.assertFalse(good["repair_attempted"])
        mutations = {
            "raw_json_parse_pass": lambda _doc: "<think>untrusted</think>{}",
            "dsl_schema_pass": lambda doc: doc.update({"unexpected_header": "invalid"}),
            "skill_parameter_pass": lambda doc: doc["primary"]["steps"][0].update({"max_frames": "four"}),
            "no_coordinate_violation_pass": lambda doc: doc["primary"].update({"debug": {"pixelX": 130}}),
            "fact_whitelist_pass": lambda doc: doc["primary"]["steps"][0]["args"].update({"wait_fact": "all_won"}),
            "postcondition_completeness": self._remove_postcondition,
        }
        for metric, mutate in mutations.items():
            with self.subTest(metric=metric):
                doc = copy.deepcopy(OBSERVE_PLAN)
                raw = mutate(doc) or json.dumps(doc)
                result = assess_response(raw, self.request)
                self.assertFalse(result["first_pass"][metric])
                self.assertFalse(result["first_pass"]["total_first_pass_compliance"])
                self.assertFalse(result["schema_valid"])
                if metric == "postcondition_completeness":
                    self.assertTrue(result["first_pass"]["dsl_schema_pass"])

    @staticmethod
    def _remove_postcondition(doc):
        doc["primary"].pop("postconditions")
        doc["primary"]["abort_conditions"] = [{"fact": "hazard_imminent", "expected": "TRUE"}]

    def test_repair_once_preserves_semantics_and_raw_denominator(self):
        plan = copy.deepcopy(OBSERVE_PLAN)
        plan["note"] = "benign"
        plan["primary"]["invariants"] = [{"fact": "hazard_imminent", "expected": "FALSE"}]
        plan["primary"]["max_calls"] = 1
        plan["primary"]["steps"][0]["op"] = "OBSERVE_UNTIL"
        raw = json.dumps(plan)
        with patch("scripts.ggc_blackwell_bench.deterministic_repair", wraps=deterministic_repair) as repair:
            result = assess_response(raw, self.request)
        repair.assert_called_once_with(raw)
        self.assertFalse(result["first_pass"]["total_first_pass_compliance"])
        self.assertTrue(result["repair_succeeded"])
        repaired = json.loads(deterministic_repair(raw))
        self.assertEqual(repaired["plan_version"], plan["plan_version"])
        self.assertEqual(repaired["primary"]["invariants"], plan["primary"]["invariants"])
        self.assertEqual(repaired["primary"]["max_calls"], plan["primary"]["max_calls"])
        self.assertNotIn("note", repaired)

        for case in ("missing_version", "unknown_fact", "unknown_anchor", "unknown_guard", "duplicates", "overflow"):
            with self.subTest(case=case):
                failed = copy.deepcopy(plan)
                if case == "missing_version":
                    failed.pop("schema_version")
                elif case == "unknown_fact":
                    failed["primary"]["invariants"][0]["expected"] = "unknown"
                elif case == "unknown_anchor":
                    failed["primary"]["steps"] = [{"op": "call_skill", "skill_id": "activate_target", "target_handle": "ghost"}]
                elif case == "unknown_guard":
                    failed["primary"]["when"] = {"not_confirmed": True}
                candidate = json.dumps(failed)
                if case == "duplicates":
                    candidate = candidate.replace('"plan_version": 1', '"plan_version": 1, "plan_version": 2')
                elif case == "overflow":
                    candidate = candidate.replace('"benign"', "1e9999")
                self.assertFalse(assess_response(candidate, self.request)["schema_valid"])

    def test_summary_keeps_repaired_responses_out_of_first_pass_rate(self):
        raw = _Processor(json.dumps(OBSERVE_PLAN))
        noisy = _Processor(json.dumps({**OBSERVE_PLAN, "comment": "benign"}))
        results = [compile_one(self.manifest, self.row, processor, _Model("gemma4"), device="cpu") for processor in (raw, noisy)]
        summary = summarize_results(results)
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["first_pass_rates"]["total_first_pass_compliance"], .5)
        self.assertEqual(summary["schema_valid_rate"], 1.)
        self.assertEqual(summary["repair_succeeded_count"], 1)

    def test_wild_manifest_minimum_and_category_coverage(self):
        # The frozen Colab-C capture covers four categories; no dialog modal was witnessed.
        categories = sorted(WILD_CATEGORIES - {"dialog_modal"})
        rows = [
            {"dataset_version": WILD_DATASET_VERSION, "category": categories[i % len(categories)], "request_id": f"wild{i}"}
            for i in range(301)
        ]
        manifest = Path("compile_requests_v2_multimodal.jsonl")
        with patch.object(Path, "read_text", return_value="\n".join(map(json.dumps, rows))):
            self.assertEqual(len(read_manifest(manifest)), 301)
        missing_core = [row for row in rows if row["category"] != "static_board"]
        missing_core += [
            {**row, "request_id": f"replacement-{row['request_id']}"}
            for row in missing_core[:301 - len(missing_core)]
        ]
        for broken in (rows[:299], [{**row, "category": "unknown"} for row in rows], [*rows[:-1], rows[0]], missing_core):
            with patch.object(Path, "read_text", return_value="\n".join(map(json.dumps, broken))):
                with self.assertRaises(ValueError):
                    read_manifest(manifest)

    def test_archive_members_must_be_regular_manifest_or_addressed_png(self):
        screenshot = f"images/{'a' * 64}.png"
        for relative in (WILD_MANIFEST_NAME, screenshot):
            self.assertEqual(_archive_member_path(tarfile.TarInfo(f"vlm_corpus/{relative}")), PurePosixPath(relative))
        unsafe = (f"../{WILD_MANIFEST_NAME}", f"/vlm_corpus/{screenshot}", "vlm_corpus/do-not-copy.txt")
        for name in unsafe:
            with self.subTest(member=name), self.assertRaises(ValueError):
                _archive_member_path(tarfile.TarInfo(name))
        link = tarfile.TarInfo(f"vlm_corpus/{screenshot}")
        link.type = tarfile.SYMTYPE
        link.linkname = "../outside.png"
        with self.assertRaises(ValueError):
            _archive_member_path(link)

    def test_p0_summary_counts_only_overlapping_steps(self):
        intervals = [(1., 1.01, .99, 0), (2., 2.05, 2., 0), (3., 3.15, 2.99, 2), (4., 4.2, 4., 0)]
        p0 = summarize_p0(intervals, 1.5, 3.5)
        self.assertEqual(p0["step_ms"]["count"], 2)
        self.assertEqual(p0["over_125_ms"], 1)
        self.assertEqual(p0["skipped_replay_slots"], 2)
        self.assertFalse(p0["passes_p99_under_125_ms"])


if __name__ == "__main__":
    unittest.main()
