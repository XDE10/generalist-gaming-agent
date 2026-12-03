"""Wave 13.1 CPG v3 telemetry, completion, and verified upload staging."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from contextlib import nullcontext, redirect_stdout
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from PIL import Image

from scripts import ggc_blackwell_bench as bench
from scripts import prepare_kaggle_uploads as upload
from src.game_compiler.cpg_v3_prompt import cpg_v3_few_shot_examples


def _run_cli(main, argv):
    with redirect_stdout(io.StringIO()) as stdout:
        code = main(argv)
    return code, json.loads(stdout.getvalue())


def _data_snapshot(root):
    return {
        path.relative_to(root): (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
        for path in root.rglob("*") if path.is_file()
    }


class WaveThirteenBlackwellGatesTests(unittest.TestCase):
    def setUp(self):
        artifacts = None
        if os.name == "nt":
            artifacts = Path("D:/Codex/Artifacts/wave13-worker-ae-tests")
            artifacts.mkdir(parents=True, exist_ok=True)
        scratch = tempfile.TemporaryDirectory(prefix="wave13-gates-", dir=artifacts)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def _bench_fixture(self):
        example = cpg_v3_few_shot_examples()[0]
        image = self.root / "raw.png"
        Image.new("RGB", (100, 80)).save(image)
        marks = [
            {"mark_id": mark_id, "x": 0.25, "y": 0.6, "w": 0.1, "h": 0.1}
            for mark_id in example.mark_ids
        ]
        rows = [
            {"sample_id": str(index), "raw_image": image.name, "marks": marks,
             "truth_roles": example.output["roles"], "world_summary": {"index": index}}
            for index in range(3)
        ]
        corpus = self.root / "corpus.jsonl"
        corpus.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        model = self.root / "model"
        model.mkdir()
        (model / "weights.safetensors").write_bytes(b"stub")
        self.report_path = self.root / "reports" / "cpg_v3_eval_qwen3_5.json"
        self.marker_path = self.report_path.with_suffix(".complete.json")
        return example, [
            "--model", f"qwen3_5={model}", "--cpg-v3-eval", str(corpus),
            "--report-dir", str(self.report_path.parent), "--max-samples", "2",
        ]

    def test_garbage_closes_quality_gate_removes_old_marker_and_retries_on_resume(self):
        example, argv = self._bench_fixture()
        stub = Mock(return_value=example.output_text)
        with patch.object(bench, "run_cpg_v3_eval", partial(bench.run_cpg_v3_eval, model_runner=stub)):
            self.assertEqual(_run_cli(bench.main, argv)[0], 0)
            self.assertTrue(self.marker_path.is_file())
            stub.reset_mock()
            stub.return_value = "garbage without any JSON"
            for extra in ([], ["--resume"]):
                code, report = _run_cli(bench.main, [*argv, *extra])
                entry = report["models"]["qwen3_5"]
                self.assertEqual(code, 1)
                self.assertEqual(entry["status"], "failed_quality_gate")
                self.assertNotIn("resumed", entry)
                self.assertFalse(self.marker_path.exists())
                self.assertEqual(json.loads(self.report_path.read_bytes()), entry)
                self.assertEqual([arm["post_repair_valid_rate"] for arm in entry["arms"].values()], [0.0, 0.0])
                self.assertIsNone(entry["peak_vram_gib"])
        self.assertEqual(stub.call_count, 8)

    def test_pair_limit_collects_telemetry_and_half_generation_errors_fail(self):
        example, argv = self._bench_fixture()
        calls = []
        fail_plain = False
        torch = Mock(inference_mode=nullcontext)
        torch.cuda.is_available.return_value = True
        torch.cuda.max_memory_allocated.side_effect = lambda: (22 if calls else 15) * bench.GIB
        torch.cuda.max_memory_reserved.return_value = 24 * bench.GIB

        class Inputs(dict):
            def to(self, device):
                return self

        def encode(_processor, _model, prompt, _images, _max_tokens):
            tokens = 12 if prompt["arm"] == "som" else 8
            return Inputs(input_ids=SimpleNamespace(shape=(1, 1)), request=prompt), SimpleNamespace(visual_tokens=tokens)

        def generate(*, streamer, request, **_kwargs):
            calls.append((request["world"]["index"], request["arm"]))
            if fail_plain and calls[-1][1] == "no_som":
                error = RuntimeError if calls[-1][0] == 0 else ValueError
                raise error("synthetic generation error")
            streamer.put(None)  # Prompt
            streamer.put(None)  # First generated token
            return MagicMock()

        def decode(*_args):
            return example.output_text if calls[-1][1] == "som" else "invalid plain output"

        model = SimpleNamespace(generate=generate, parameters=lambda: iter([SimpleNamespace(device="cuda:0")]))
        with (
            patch.dict(sys.modules, {"torch": torch}),
            patch.object(bench, "require_blackwell", return_value={"name": "Blackwell stub"}),
            patch.object(bench, "_load_offline_vlm", return_value=(object(), model, {})),
            patch.object(bench, "apply_native_template", side_effect=lambda _, m, __: json.loads(m[-1]["content"][-1]["text"])),
            patch.object(bench, "_encode_visual_prompt", side_effect=encode),
            patch.object(bench, "decode_generated_output", side_effect=decode),
        ):
            code, report = _run_cli(bench.main, argv)
            self.assertEqual(code, 0)
            self.assertEqual(calls, [(0, "no_som"), (0, "som"), (1, "som"), (1, "no_som")])
            self.assertEqual(report["samples"], 2)
            entry = report["models"]["qwen3_5"]
            self.assertEqual(entry["status"], "completed")
            self.assertEqual(entry["som_f1_delta"], 1.0)
            self.assertEqual(entry["som_valid_delta"], 1.0)
            self.assertEqual(entry["illegal_binding_rate"], 0.0)
            self.assertEqual(entry["avg_visual_tokens"], 10)
            self.assertEqual(entry["peak_vram_gib"], 22.0)
            self.assertGreater(entry["avg_ttft_ms"], 0.0)
            self.assertGreater(entry["model_load_s"], 0.0)
            self.assertTrue(self.marker_path.is_file())

            calls.clear()
            code, report = _run_cli(bench.main, [*argv[:-2], "--resume"])
            self.assertEqual(code, 0)
            self.assertEqual(report["samples"], 3)
            self.assertEqual(len(calls), 6)
            self.assertNotIn("resumed", report["models"]["qwen3_5"])

            calls.clear()
            fail_plain = True
            code, report = _run_cli(bench.main, argv)
            self.assertEqual(code, 1)
            entry = report["models"]["qwen3_5"]
            self.assertEqual(entry["generation_error_rate"], 0.5)
            self.assertEqual(entry["arms"]["som"]["post_repair_valid_rate"], 1.0)
            self.assertEqual(entry["status"], "failed_quality_gate")
            self.assertFalse(self.marker_path.exists())

    def test_verified_staging_checks_hashes_and_preserves_data(self):
        data = upload.ROOT / "data"
        before = _data_snapshot(data)
        stage, reused, custom_data = (self.root / name for name in ("stage", "reused", "custom-data"))
        custom_data.mkdir()
        with patch.object(upload.bundle_builder, "verify_bundle", return_value={"status": "passed"}) as verify:
            code, report = _run_cli(upload.main, [
                "stage-upload", "--json", "--out-dir", str(stage), "--verify-isolated", "--gga-root", str(custom_data),
            ])
        self.assertEqual(code, 0, report)
        verify.assert_called_once()
        self.assertEqual(verify.call_args.kwargs["gga_root"], custom_data)

        verified_zip = stage / upload.STAGED_ZIP_NAME
        reuse_args = ["stage-upload", "--json", "--out-dir", str(reused), "--verified-zip"]
        with patch.object(upload.bundle_builder, "build_bundle", side_effect=AssertionError("rebuilt verified ZIP")):
            code, report = _run_cli(upload.main, [*reuse_args, str(verified_zip), "--verify-isolated"])
        self.assertEqual(code, 0, report)
        expected_zip_bytes = verified_zip.read_bytes()
        for directory in (stage, reused):
            manifest = json.loads((directory / upload.UPLOAD_MANIFEST_NAME).read_bytes())
            self.assertEqual(manifest["verification"], "passed")
            self.assertEqual((directory / upload.STAGED_ZIP_NAME).read_bytes(), expected_zip_bytes)
            for name, record in manifest["files"].items():
                content = (directory / name).read_bytes()
                self.assertEqual(record, {"sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content)})

        tampered = self.root / "tampered.zip"
        with zipfile.ZipFile(verified_zip) as source, zipfile.ZipFile(tampered, "w") as target:
            for name in source.namelist():
                content = source.read(name)
                target.writestr(name, b"!" + content[1:] if name == "agent.py" else content)
        code, report = _run_cli(upload.main, [
            "stage-upload", "--json", "--out-dir", str(self.root / "rejected"), "--verified-zip", str(tampered),
        ])
        self.assertEqual(code, 1, report)
        self.assertIn("fingerprints", report["error"])
        self.assertFalse((self.root / "rejected").exists())
        self.assertEqual(_data_snapshot(data), before)
        self.assertEqual(list(custom_data.iterdir()), [])

    def test_device_residency_accepts_transformers5_empty_device_map_when_on_cuda(self):
        from src.game_compiler.compiler import _check_device_residency

        gpu_weight = SimpleNamespace(device="cuda:0")
        cpu_weight = SimpleNamespace(device="cpu")
        mod = SimpleNamespace(_non_persistent_buffers_set=set(), named_buffers=lambda recurse: [])
        model_ok = SimpleNamespace(
            hf_device_map={},
            generation_config=SimpleNamespace(),
            get_input_embeddings=lambda: SimpleNamespace(weight=gpu_weight),
            named_parameters=lambda: [("w", gpu_weight)],
            named_modules=lambda: [("m", mod)],
        )
        res = _check_device_residency(model_ok)
        self.assertEqual(res["input_device"], "cuda:0")
        self.assertEqual(res["device_map"], {})

        # Empty map with NO parameters must still fail closed.
        model_empty = SimpleNamespace(
            hf_device_map={},
            generation_config=SimpleNamespace(),
            get_input_embeddings=lambda: SimpleNamespace(weight=gpu_weight),
            named_parameters=lambda: [],
            named_modules=lambda: [("m", mod)],
        )
        with self.assertRaises(RuntimeError):
            _check_device_residency(model_empty)

        # Any CPU parameter must still fail closed.
        model_cpu = SimpleNamespace(
            hf_device_map={},
            generation_config=SimpleNamespace(),
            get_input_embeddings=lambda: SimpleNamespace(weight=gpu_weight),
            named_parameters=lambda: [("w", cpu_weight)],
            named_modules=lambda: [("m", mod)],
        )
        with self.assertRaises(RuntimeError):
            _check_device_residency(model_cpu)

    def test_contracts_freeze_normalizes_numpy_scalars(self):
        import numpy as np
        from src.game_compiler.contracts import _freeze

        frozen = _freeze({"box": (np.float64(0.125), np.float32(0.5), np.int64(4)), "flag": np.bool_(True)})
        self.assertEqual(frozen["box"], (0.125, 0.5, 4))
        self.assertIs(type(frozen["box"][0]), float)
        self.assertIs(type(frozen["box"][2]), int)
        self.assertIs(frozen["flag"], True)
        with self.assertRaises(TypeError):
            _freeze(np.zeros((2, 2)))

    def test_policy_v2_three_shot_examples_all_validate_cleanly(self):
        from src.game_compiler.compiler import (
            POLICY_V2_THREE_SHOT_EXAMPLES,
            _declares_policy,
            _validate_compiled_policy,
        )
        from src.game_compiler.contracts import FrameStamp

        self.assertEqual(len(POLICY_V2_THREE_SHOT_EXAMPLES), 3)
        stamp = FrameStamp(0, 1, 20)
        for _inp, raw in POLICY_V2_THREE_SHOT_EXAMPLES:
            self.assertTrue(_declares_policy(raw))
            artifact = _validate_compiled_policy(raw, stamp)
            self.assertEqual(artifact.spec.ttl_frames, 600)
            self.assertGreaterEqual(len(artifact.spec.rules), 2)

    def test_policy_executor_rule_skip_fallthrough_and_explore_tiebreak(self):
        import numpy as np
        from src.game_compiler.contracts import TriState
        from src.game_compiler.policy_engine import (
            PolicyExecutor,
            PolicyWorldState,
            validate_policy_spec,
        )

        spec, errors = validate_policy_spec({
            "schema_version": "ggc_policy_v2",
            "ttl_frames": 600,
            "model_class": "constant_velocity",
            "weights": {"survive": 1.0, "reward": 0.9, "progress": 0.6, "explore": 0.5},
            "params": {
                "ttc_horizon_frames": 8, "dodge_margin_px": 16.0, "bfs_horizon": 8,
                "bfs_budget_us": 1500, "roi_min_samples": 2, "stall_frames": 120,
            },
            "rules": [
                # Rule 1 matches but skips because grid_valid_dirs is empty
                {"id": "r_grid", "when": {"fact": "gameplay_confirmed", "op": "eq", "value": "TRUE"}, "action_kind": "grid_advance"},
                # Rule 2 must run via fallthrough
                {"id": "r_move", "when": {"fact": "gameplay_confirmed", "op": "eq", "value": "TRUE"}, "action_kind": "chase_reward"},
            ],
        })
        self.assertIsNotNone(spec, errors)
        ws = PolicyWorldState(
            frame=24, cadence=4.0, viewport_wh=(320, 240),
            hero_xy=np.array([160.0, 120.0]), hero_vel=np.zeros(2),
            verified_controls={"move_right": {"key": "ArrowRight"}, "move_left": {"key": "ArrowLeft"}},
            threats=np.empty((0, 5)), rewards=np.empty((0, 3)),
            static_targets=(), hud_slope=0.0, min_ttc_frames=float("inf"),
            modal_open=False, awaiting_commit=False, grid_hash=0, grid_valid_dirs={},
            scene_hash=1, facts={"gameplay_confirmed": TriState.TRUE},
        )
        decision = PolicyExecutor().step(ws, spec)
        self.assertIsNotNone(decision)
        self.assertEqual(decision.tool, "sequence")
        self.assertEqual(decision.rule_id, "r_move")
        self.assertTrue(decision.params["steps"][0]["keys"])


if __name__ == "__main__":
    unittest.main()
