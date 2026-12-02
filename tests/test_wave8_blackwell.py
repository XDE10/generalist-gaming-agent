from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from scripts import ggc_blackwell_bench as bench
from src.game_compiler import compiler
from test_ggc_blackwell_metrics import _Batch, _Model, _Processor


class _SizingProcessor(_Processor):
    def __init__(self, *, always_large: bool = False, countable: bool = True):
        super().__init__(json.dumps(bench.OBSERVE_PLAN))
        self.always_large = always_large
        self.countable = countable
        self.sizes = []

    def __call__(self, *, text, images, return_tensors):
        self.sizes.append(tuple(image.size for image in images))
        count = 5000 if self.always_large or any(max(image.size) > 384 for image in images) else 2048
        value = 5 if self.countable else 7
        return _Batch(input_ids=np.array([[10, *([value] * count)]]), pixel_values=np.array([1]))


class VisualTokenBudgetTests(unittest.TestCase):
    def setUp(self):
        self.manifest = bench.SAMPLE_DIR / bench.SAMPLE_NAME
        self.row = bench.read_manifest(self.manifest, 5)[0]
        self.images = [Image.new("RGB", size) for size in ((384, 320), (512, 280), (280, 512))]
        self.model = _Model("qwen3_vl")

    def test_benchmark_downsizes_before_generation_and_reports_actual_dimensions(self):
        processor = _SizingProcessor()
        with patch.object(bench, "load_visuals", return_value=self.images), patch.object(
            self.model, "generate", wraps=self.model.generate,
        ) as generate:
            record = bench.compile_one(self.manifest, self.row, processor, self.model, device="cpu")
        generate.assert_called_once()
        self.assertTrue(record["schema_valid"])
        self.assertTrue(record["visual_resolution_retried"])
        self.assertEqual(record["input_tokens"], 2049)
        self.assertEqual(record["visual_tokens"], 2048)
        self.assertEqual(len(processor.sizes), 2)
        self.assertEqual(record["crop_sizes"], [list(size) for size in processor.sizes[-1][1:]])
        self.assertEqual(max(max(size) for size in record["crop_sizes"]), 384)

    def test_benchmark_rejects_over_cap_and_unmeasurable_processor_without_generate(self):
        for countable, reason in ((True, "visual_token_cap_exceeded"), (False, "visual_token_count_unavailable")):
            with self.subTest(countable=countable), patch.object(bench, "load_visuals", return_value=self.images), patch.object(
                self.model, "generate", side_effect=AssertionError("rejected input cannot reach generate"),
            ) as generate:
                record = bench.compile_one(
                    self.manifest, self.row, _SizingProcessor(always_large=True, countable=countable),
                    self.model, device="cpu",
                )
                generate.assert_not_called()
                self.assertEqual(record["compile_error"], reason)
                self.assertFalse(record["schema_valid"])
                self.assertEqual(record["visual_resolution_retried"], countable)
                self.assertEqual(record["input_tokens"], 5001)
                self.assertEqual(record["visual_tokens"], 5000 if countable else None)
                self.assertEqual(bench.summarize_results([record])["compile_errors"], {reason: 1})

    def test_worker_reports_capped_attempt_without_cuda_allocation(self):
        processor = _SizingProcessor(always_large=True)
        backend = compiler.VLMCompilerBackend(processor=processor, model=self.model, device="cpu")
        stream = io.BytesIO()
        Image.new("RGB", (960, 720)).save(stream, "JPEG")
        request = replace(bench.request_from_row(self.row), viewport=(960, 720), image_jpeg=stream.getvalue())
        worker = compiler.AsyncCompilerWorker(backend)
        self.addCleanup(worker.close, 2)
        with patch.object(self.model, "generate") as generate:
            self.assertTrue(worker.offer(request))
            self.assertTrue(worker.drain(2))
        generate.assert_not_called()
        result = worker.poll_result(request.stamp)
        self.assertEqual(result.status, "error")
        self.assertEqual(result.error, "visual_token_cap_exceeded")
        self.assertEqual(result.visual_tokens, 5000)
        self.assertTrue(result.visual_resolution_retried)
        self.assertEqual(worker.stats()["visual_token_cap_exceeded"], 1)

    def test_all_distinct_image_token_ids_are_counted(self):
        batch = {"input_ids": np.array([[5, 5, 6, 10]])}
        model = SimpleNamespace(config=SimpleNamespace(image_token_ids=[5, 6]))
        processor = SimpleNamespace(image_token_id=5)
        self.assertEqual(compiler._visual_token_count(batch, processor, model), 3)


class QuantizationTests(unittest.TestCase):
    def test_explicit_modes_and_prequantized_checkpoint_loading(self):
        fake_torch = SimpleNamespace(bfloat16="torch.bfloat16", cuda=SimpleNamespace(
            is_available=lambda: True, is_bf16_supported=lambda: True, get_device_capability=lambda _index: (12, 0),
        ))
        linear4bit = type("Linear4bit", (), {})()
        model = SimpleNamespace(
            modules=lambda: [linear4bit],
            named_parameters=lambda: [("proj.weight", SimpleNamespace(dtype="torch.float8_e4m3fn"))],
            get_input_embeddings=lambda: SimpleNamespace(weight=SimpleNamespace(dtype=fake_torch.bfloat16)),
        )
        model.eval = lambda: model
        config = SimpleNamespace(quantization_config=None)
        transformers = SimpleNamespace(
            AutoConfig=SimpleNamespace(from_pretrained=Mock(return_value=config)),
            AutoProcessor=SimpleNamespace(from_pretrained=Mock(return_value=object())),
            AutoModelForImageTextToText=SimpleNamespace(from_pretrained=Mock(return_value=model)),
            BitsAndBytesConfig=Mock(side_effect=lambda **fields: SimpleNamespace(to_dict=lambda: fields)),
            FineGrainedFP8Config=Mock(return_value=SimpleNamespace(to_dict=lambda: {"quant_method": "fp8"})),
        )
        with patch.dict(sys.modules, transformers=transformers), patch.dict(os.environ), patch.object(
            compiler, "_check_device_residency", return_value={"input_device": "cuda:0"},
        ):
            for mode in compiler.VLM_QUANTIZATIONS:
                with self.subTest(mode=mode):
                    _, _, diagnostics = compiler._load_offline_vlm(Path(__file__).parent, fake_torch, quantization=mode)
                    params = transformers.AutoModelForImageTextToText.from_pretrained.call_args.kwargs
                    self.assertIs(params["local_files_only"], True)
                    self.assertEqual(params["device_map"], {"": 0})
                    self.assertEqual(params["dtype"], fake_torch.bfloat16)
                    self.assertEqual("quantization_config" in params, mode != "bf16")
                    self.assertEqual(diagnostics["effective_quantization"], mode)
            config.quantization_config = {"quant_method": "fp8"}
            _, _, diagnostics = compiler._load_offline_vlm(Path(__file__).parent, fake_torch, quantization="fp8")
            self.assertEqual(diagnostics["effective_quantization"], "fp8")
            self.assertNotIn("quantization_config", transformers.AutoModelForImageTextToText.from_pretrained.call_args.kwargs)
            with self.assertRaisesRegex(RuntimeError, "requires an unquantized checkpoint"):
                compiler._load_offline_vlm(Path(__file__).parent, fake_torch, quantization="bf16")
            with patch.object(model, "named_parameters", return_value=[("weight", SimpleNamespace(dtype="torch.bfloat16"))]):
                with self.assertRaisesRegex(RuntimeError, "did not retain native FP8"):
                    compiler._load_offline_vlm(Path(__file__).parent, fake_torch, quantization="fp8")
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")


class ModelReportResumeTests(unittest.TestCase):
    def test_missing_model_isolated_and_tampered_report_or_configuration_retries(self):
        manifest = bench.SAMPLE_DIR / bench.SAMPLE_NAME
        row = bench.read_manifest(manifest, 5)[0]
        result = bench.compile_one(manifest, row, _Processor(json.dumps(bench.OBSERVE_PLAN)), _Model("gemma4"), device="cpu")
        fake_torch = SimpleNamespace(__version__="stub", manual_seed=lambda _seed: None,
                                     cuda=SimpleNamespace(is_initialized=lambda: False))
        transformers = SimpleNamespace(__version__="stub")

        def stage(*_args, **_kwargs):
            return {"results": [result], "peak_allocated_gib": 41., "peak_reserved_gib": 43.}

        def p0(_episodes, ready, begin, stop):
            ready.set()
            begin.wait(2)
            start = time.perf_counter()
            stop.wait(2)
            return [(start, start + .001, start, 0)]

        def load(path, _torch, *, quantization):
            return object(), _Model(path.name), {"requested_quantization": quantization}

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            sys.modules, torch=fake_torch, transformers=transformers,
        ), patch.dict(os.environ), patch.multiple(
            bench, require_blackwell=Mock(return_value={"name": "stub"}), _load_gga=Mock(),
            _corpus_rows=Mock(return_value=([row], manifest, [row] * 11, "fixture")),
            _runtime_probes=Mock(return_value={}), _replay_protocols=Mock(return_value=[]),
            _stage=Mock(side_effect=stage), _load_model=Mock(side_effect=load), _p0_loop=p0,
        ):
            output = Path(tmp)
            models = {family: output / family for family in ("qwen3_vl", "qwen3_5", "gemma4")}
            for family in ("qwen3_vl", "gemma4"):
                models[family].mkdir()
                (models[family] / "model.safetensors").write_bytes(family.encode())
            first = bench.run_benchmarks(models, manifest, output)
            self.assertEqual([item["status"] for item in first.values()], ["complete", "failed", "complete"])
            self.assertTrue((output / "report_qwen3_vl.complete.json").is_file())
            self.assertTrue((output / "report_qwen3_5.failed.json").is_file())
            self.assertFalse((output / "report_qwen3_5.complete.json").exists())
            self.assertEqual(bench._load_model.call_count, 2)

            second = bench.run_benchmarks(models, manifest, output, resume=True)
            self.assertEqual([item["status"] for item in second.values()], ["resumed", "failed", "resumed"])
            self.assertEqual(bench._load_model.call_count, 2)
            valid_report = output / "report_qwen3_vl.json"
            valid_report.write_text("corrupted", encoding="utf-8")
            third = bench.run_benchmarks(models, manifest, output, resume=True)
            self.assertEqual([item["status"] for item in third.values()], ["complete", "failed", "resumed"])
            self.assertEqual(bench._load_model.call_count, 3)
            fourth = bench.run_benchmarks(models, manifest, output, resume=True, quantization="fp8")
            self.assertEqual([item["status"] for item in fourth.values()], ["complete", "failed", "complete"])
            self.assertEqual(bench._load_model.call_count, 5)


if __name__ == "__main__":
    unittest.main()
