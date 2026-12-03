"""Offline contract tests for the local compiler and Blackwell launch matrix."""
from __future__ import annotations

import base64
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.game_compiler.compiler import (
    POLICY_V2_THREE_SHOT_EXAMPLES,
    AsyncCompilerWorker,
    BackendOutput,
)
from src.game_compiler.contracts import CompileRequest, FrameStamp
from src.game_compiler.cpg_v3_prompt import cpg_v3_few_shot_examples
from src.game_compiler.skills import SKILL_CATALOG
from src.game_compiler.vllm_backend import (
    CHALLENGER_ROUTES,
    LocalServerVLMCompilerBackend,
    build_launch_command,
)
from src.ocr_helper import OfflineOCRHelper
from submission.agent import Agent


ROOT = Path(__file__).resolve().parents[1]
MODEL = "local-test-vlm"
POLICY = POLICY_V2_THREE_SHOT_EXAMPLES[0][1]
DSL = json.dumps({
    "schema_version": "ggc_dsl_v1",
    "ttl_frames": 24,
    "primary": {
        "option_id": "observe",
        "goal": "Observe the current state",
        "steps": [{"op": "call_skill", "skill_id": "observe"}],
        "postconditions": [{"fact": "gameplay_confirmed"}],
    },
})


@contextmanager
def _server(raw, *, stream=True, redirect=False, model=MODEL, sglang=False, reject_stream=False):
    calls = []
    usage = {"prompt_tokens": 100, "completion_tokens": 12, "total_tokens": 112}
    metrics = {"speculative_decoding": {
        "num_accepted_draft_tokens": 6, "num_draft_tokens": 8, "draft_acceptance_rate": 0.75,
    }, "queue_time_ms": 1.25}
    telemetry = (
        {"sglext": {"spec_tokens_details": {"spec_num_proposed_drafts": 9, "spec_num_correct_drafts": 3}}}
        if sglang else {"metrics": metrics}
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _json(self, document, status=200):
            data = json.dumps(document).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            calls.append((self.path, None))
            if self.path == "/v1/models":
                self._json({"data": [{"id": model}]})
            elif self.path == "/version":
                self._json({"version": "mock-engine"})
            else:
                self.send_error(404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            if redirect:
                self.send_response(307)
                self.send_header("Location", "http://8.8.8.8:8000/v1/chat/completions")
                self.end_headers()
                return
            if reject_stream and body.get("stream"):
                self._json({"error": "stream options are unsupported"}, status=400)
                return
            content = raw(body) if callable(raw) else raw
            if not stream:
                self._json({
                    "model": model, "usage": usage, **telemetry,
                    "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                })
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.end_headers()

            def event(value):
                frame = value if isinstance(value, str) else json.dumps(value)
                self.wfile.write(f"data: {frame}\r\n\r\n".encode())
                self.wfile.flush()

            self.wfile.write(b": keepalive\r\n\r\n")
            event({"model": model, "choices": [{"delta": {"role": "assistant"}}]})
            time.sleep(0.025)
            midpoint = len(content) // 2
            event({"choices": [{"delta": {"content": content[:midpoint]}}]})
            time.sleep(0.025)
            event({"choices": [{"delta": {"content": content[midpoint:]}}]})
            event({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            event({"choices": [], "usage": usage, **telemetry})
            event("[DONE]")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", calls
        finally:
            server.shutdown()
            thread.join(timeout=3)


def _request():
    screenshot = io.BytesIO()
    Image.new("RGB", (96, 64), "royalblue").save(screenshot, format="JPEG")
    return CompileRequest(
        "local-test", FrameStamp(1, 1, 8), "Observe the environment", "Use directional controls",
        (96, 64), {}, (), (), tuple(SKILL_CATALOG), image_jpeg=screenshot.getvalue(),
    )


def _scratch():
    artifacts = None
    if os.name == "nt":
        artifacts = Path("D:/Codex/Artifacts/wave14-vllm-tests")
        artifacts.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="wave14-", dir=artifacts)


class LocalServerBackendTests(unittest.TestCase):
    def test_sse_and_json_compile_both_schemas_and_pass_through_worker(self):
        request = _request()
        for raw, schema in ((POLICY, "ggc_policy_v2"), (DSL, "ggc_dsl_v1")):
            for stream in (True, False):
                with self.subTest(schema=schema, stream=stream), _server(raw, stream=stream) as (endpoint, calls):
                    backend = LocalServerVLMCompilerBackend(
                        endpoint, model=MODEL, three_shot=True, policy_v2=(raw == POLICY),
                        stream=stream, timeout=3, engine_metadata={"engine": "mock-vllm"},
                    )
                    self.assertTrue(backend.is_vlm)
                    output = backend.compile(request)
                    self.assertIsInstance(output, BackendOutput)
                    self.assertEqual(output.raw, raw)
                    self.assertEqual(output.input_tokens, 100)
                    self.assertEqual(output.output_tokens, 12)
                    self.assertEqual(output.fallback_crops, 2)
                    telemetry = output.telemetry
                    for metric in ("queue_ms", "image_encode_ms", "ttft_ms", "decode_ms"):
                        self.assertTrue(math.isfinite(telemetry[metric]), metric)
                        self.assertGreaterEqual(telemetry[metric], 0, metric)
                    if stream:
                        self.assertGreaterEqual(telemetry["ttft_ms"], 15)
                        self.assertGreaterEqual(telemetry["decode_ms"], 15)
                        self.assertEqual(telemetry["ttft_source"], "stream")
                    else:
                        self.assertEqual(telemetry["ttft_source"], "response_complete_upper_bound")
                    self.assertEqual(telemetry["spec_draft_tokens"], 8)
                    self.assertEqual(telemetry["spec_accept_rate"], 0.75)
                    self.assertEqual(telemetry["engine_metadata"]["engine"], "mock-vllm")
                    self.assertIsNone(telemetry["validate_ms"])

                    worker = AsyncCompilerWorker(backend)
                    try:
                        self.assertTrue(worker.offer(request))
                        self.assertTrue(worker.drain(3))
                        result = worker.poll_result(request.stamp)
                        self.assertEqual(result.status, "ready", result.error)
                        self.assertTrue(result.schema_valid)
                        self.assertEqual(result.output_schema, schema)
                        self.assertEqual(result.compiled_policy is not None, raw == POLICY)
                        self.assertEqual(result.plan is not None, raw == DSL)
                        self.assertEqual(result.telemetry["spec_accept_rate"], 0.75)
                        self.assertEqual(result.telemetry["server_queue_ms"], 1.25)
                        self.assertEqual(result.telemetry["queue_ms"], result.queue_ms)
                        self.assertTrue(math.isfinite(result.telemetry["validate_ms"]))
                    finally:
                        self.assertTrue(worker.close(3))

                    self.assertEqual([path for path, _ in calls], ["/v1/chat/completions"] * 2)
                    payload = calls[0][1]
                    self.assertEqual(payload["stream"], stream)
                    self.assertEqual(payload["model"], MODEL)
                    messages = payload["messages"]
                    self.assertIn(schema, messages[0]["content"])
                    self.assertEqual([m["role"] for m in messages[1:7]], ["user", "assistant"] * 3)
                    parts = messages[-1]["content"]
                    self.assertEqual([p["type"] for p in parts], ["image_url"] * 3 + ["text"])
                    for part in parts[:3]:
                        media_type, encoded = part["image_url"]["url"].split(",", 1)
                        self.assertEqual(media_type, "data:image/jpeg;base64")
                        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
                            self.assertEqual(image.format, "JPEG")
                            self.assertGreater(image.width, 0)

    def test_json_response_fallback_and_model_discovery(self):
        with _server(DSL, stream=False) as (endpoint, calls):
            backend = LocalServerVLMCompilerBackend(endpoint.replace("127.0.0.1", "localhost") + "/v1", timeout=3)
            output = backend.compile(_request())
        self.assertEqual(output.raw, DSL)
        self.assertEqual(output.telemetry["ttft_source"], "response_complete_upper_bound")
        self.assertEqual([path for path, _ in calls], ["/v1/models", "/v1/chat/completions"])
        self.assertTrue(calls[-1][1]["stream"])
        self.assertEqual(calls[-1][1]["model"], MODEL)

    def test_retries_with_json_only_when_server_rejects_streaming(self):
        with _server(DSL, stream=False, reject_stream=True) as (endpoint, calls):
            backend = LocalServerVLMCompilerBackend(endpoint, model=MODEL, timeout=3)
            output = backend.compile(_request())
        self.assertEqual(output.raw, DSL)
        self.assertEqual([body["stream"] for _, body in calls], [True, False])
        self.assertNotIn("stream_options", calls[1][1])

    def test_remote_image_url_cannot_be_forwarded_to_local_server(self):
        with _server(DSL) as (endpoint, calls):
            backend = LocalServerVLMCompilerBackend(endpoint, model=MODEL, timeout=3)
            messages = [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
            ]}]
            with self.assertRaises(ValueError):
                backend.generate(messages, [])
            self.assertEqual(calls, [])

    def test_remote_and_ambiguous_endpoint_spellings_are_rejected(self):
        for endpoint in (
            "https://api.openai.com", "http://8.8.8.8:8000", "http://127.0.0.2:8000",
            "http://0.0.0.0:8000", "http://127.1:8000", "http://localhost.example:8000",
            "http://localhost.:8000", "http://8.8.8.8@127.0.0.1:8000",
            "http://[::ffff:127.0.0.1]:8000", "http://127.0.0.1:0", "http://127.0.0.1:65536",
        ):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                LocalServerVLMCompilerBackend(endpoint)
        LocalServerVLMCompilerBackend("http://[::1]:8000")

    def test_sglang_speculation_extension_uses_observed_token_counts(self):
        with _server(DSL, sglang=True) as (endpoint, calls):
            backend = LocalServerVLMCompilerBackend(endpoint, model=MODEL, timeout=3,
                                                    engine_metadata={"engine": "sglang"})
            result = backend.compile(_request())
        self.assertTrue(calls[0][1]["return_spec_tokens_details"])
        self.assertEqual(result.telemetry["spec_draft_tokens"], 9)
        self.assertEqual(result.telemetry["spec_accepted_tokens"], 3)
        self.assertAlmostEqual(result.telemetry["spec_accept_rate"], 1 / 3)

    def test_proxy_environment_and_redirects_cannot_route_to_remote_hosts(self):
        with patch.dict(os.environ, {"HTTP_PROXY": "http://8.8.8.8:8000", "NO_PROXY": ""}):
            with _server(DSL, stream=False) as (endpoint, _):
                backend = LocalServerVLMCompilerBackend(endpoint, model=MODEL, stream=False, timeout=3)
                self.assertEqual(backend.compile(_request()).raw, DSL)
            with _server(DSL, redirect=True) as (endpoint, calls):
                backend = LocalServerVLMCompilerBackend(endpoint, model=MODEL, timeout=3)
                with self.assertRaisesRegex(RuntimeError, "307"):
                    backend.compile(_request())
                self.assertEqual([path for path, _ in calls], ["/v1/chat/completions"])

    def test_illegal_binding_stays_invalid_in_worker(self):
        invalid = json.loads(DSL)
        invalid["primary"]["steps"] = [{"op": "call_skill", "skill_id": "activate_target", "target_handle": "missing"}]
        with _server(json.dumps(invalid), stream=False) as (endpoint, _):
            backend = LocalServerVLMCompilerBackend(endpoint, model=MODEL, stream=False, timeout=3)
            request = _request()
            worker = AsyncCompilerWorker(backend)
            try:
                self.assertTrue(worker.offer(request))
                self.assertTrue(worker.drain(3))
                result = worker.poll_result(request.stamp)
                self.assertEqual(result.status, "invalid")
                self.assertIsNone(result.plan)
                self.assertTrue(math.isfinite(result.telemetry["validate_ms"]))
            finally:
                self.assertTrue(worker.close(3))


class ChallengerRoutesTests(unittest.TestCase):
    def test_preflight_loopback_exception_does_not_allow_another_transport(self):
        from scripts import verify_blackwell_preflight as preflight

        relative = Path("src/game_compiler/vllm_backend.py")
        with _scratch() as directory, patch.object(preflight, "_game_terms", return_value=set()):
            root = Path(directory)
            submission = root / "submission" / "agent.py"
            submission.parent.mkdir()
            submission.write_text("pass\n", encoding="utf-8")
            backend = root / relative
            backend.parent.mkdir(parents=True)
            source = (ROOT / relative).read_text(encoding="utf-8")
            backend.write_text(source, encoding="utf-8")
            _, offline = preflight._scan_runtime(root, ())
            self.assertTrue(offline.passed, offline.issues)
            backend.write_text(source + "\nHTTPConnection(runtime_host)\n", encoding="utf-8")
            _, offline = preflight._scan_runtime(root, ())
            self.assertEqual(len(offline.issues), 1)
            self.assertIn("HTTP client call http.client.HTTPConnection", offline.issues[0])

    def test_four_frozen_routes_and_comparison_metadata(self):
        expected = {
            "gemma4_bf16_mtp": ("google/gemma-4-26B-A4B-it", "vllm"),
            "inkling2_mini_dspark": ("thinkingmachines/Inkling-2-Mini", "vllm"),
            "qwen38_27b_fp8_dflash2": ("Qwen/Qwen3.8-27B-FP8", "sglang"),
            "qwen38_flash_next_fp4": ("nvidia/Qwen3.8-Flash-Next-FP4-Local", "vllm"),
        }
        self.assertEqual(set(CHALLENGER_ROUTES), set(expected))
        with self.assertRaises(TypeError):
            CHALLENGER_ROUTES["other"] = None
        with _scratch() as directory:
            model = Path(directory) / "model"
            draft = Path(directory) / "draft"
            model.mkdir()
            draft.mkdir()
            for route, (repository, engine) in expected.items():
                with self.subTest(route=route):
                    external_draft = draft if route in {"gemma4_bf16_mtp", "qwen38_27b_fp8_dflash2"} else None
                    args, manifest = build_launch_command(route, model, draft_dir=external_draft, port=8123)
                    self.assertEqual(manifest["route_id"], route)
                    self.assertEqual(manifest["model"], repository)
                    self.assertEqual(manifest["engine"], engine)
                    self.assertTrue({
                        "engine_version", "weights_revision", "processor", "quantization", "kv_dtype",
                        "draft_model", "input_config", "output_config", "mtp_enabled", "env",
                    } <= set(manifest))
                    self.assertEqual(manifest["env"]["HF_HUB_OFFLINE"], "1")
                    self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
                    self.assertEqual(args[args.index("--port") + 1], "8123")
                    if route == "inkling2_mini_dspark":
                        spec = json.loads(args[args.index("--speculative-config") + 1])
                        self.assertEqual((spec["method"], spec["num_speculative_tokens"]), ("dspark", 7))
                    elif route == "qwen38_27b_fp8_dflash2":
                        self.assertEqual(args[args.index("--speculative-algorithm") + 1], "DFLASH")
                        self.assertEqual(args[args.index("--speculative-draft-model-path") + 1], str(draft))
                        self.assertNotIn("--enable-hierarchical-cache", args)
                    elif route == "qwen38_flash_next_fp4":
                        self.assertIn("ghcr.io/local-inference-lab/vllm:release-10152026", json.dumps(manifest))
                        self.assertEqual(manifest["env"]["VLLM_PLE_CPU_OFFLOAD"], "1")

    def test_gemma_mtp_is_an_isolated_launch_change(self):
        with _scratch() as directory:
            model, draft = Path(directory) / "model", Path(directory) / "draft"
            model.mkdir()
            draft.mkdir()
            off, baseline = build_launch_command("gemma4_bf16_mtp", model, draft_dir=draft, mtp_enabled=False)
            on, accelerated = build_launch_command("gemma4_bf16_mtp", model, draft_dir=draft, mtp_enabled=True)
        index = on.index("--speculative-config")
        self.assertEqual(off, on[:index] + on[index + 2:])
        spec = json.loads(on[index + 1])
        self.assertEqual(spec["method"], "mtp")
        self.assertEqual(spec["model"], str(draft))
        self.assertFalse(baseline["mtp_enabled"])
        self.assertTrue(accelerated["mtp_enabled"])
        self.assertIsNone(baseline["draft_model"])
        self.assertEqual(accelerated["draft_model"], "google/gemma-4-26B-A4B-it-assistant")
        for key in ("model", "weights_revision", "engine_version", "processor", "quantization", "kv_dtype", "env"):
            self.assertEqual(baseline[key], accelerated[key], key)

    def test_submission_engine_requires_explicit_opt_in_and_loopback(self):
        with _server(DSL, stream=False) as (endpoint, calls):
            settings = {"CHIMERA_MODE": "compiler", "GGC_VLM_ENDPOINT": endpoint, "GGC_VLM_MODEL": MODEL}
            with patch.dict(os.environ, settings, clear=True):
                self.assertEqual(Agent._runtime("compiler", ""), ("rule", None, "vlm_mount_missing"))
                self.assertEqual(Agent._runtime("shadow", ""), ("shadow", None, None))
                os.environ["GGC_VLM_ENGINE"] = "vllm"
                self.assertEqual(Agent._runtime("rule", ""), ("rule", None, None))
                mode, backend, reason = Agent._runtime("compiler", "")
                self.assertEqual(mode, "compiler")
                self.assertIsInstance(backend, LocalServerVLMCompilerBackend)
                self.assertIsNone(reason)
                with patch.object(OfflineOCRHelper, "warmup", return_value="none"):
                    agent = Agent()
                try:
                    request = _request()
                    self.assertEqual(agent.mode, "compiler")
                    self.assertTrue(agent._compiler._is_vlm)
                    worker = agent._compiler.worker
                    self.assertTrue(worker.offer(request))
                    self.assertTrue(worker.drain(3))
                    result = worker.poll_result(request.stamp)
                    self.assertEqual(result.status, "ready", result.error)
                finally:
                    agent.close()
                for invalid in ("", "https://api.openai.com", "http://8.8.8.8:8000"):
                    os.environ["GGC_VLM_ENDPOINT"] = invalid
                    mode, backend, reason = Agent._runtime("compiler", "")
                    self.assertEqual(mode, "rule")
                    self.assertIsNone(backend)
                    self.assertIsNotNone(reason)
            self.assertEqual([path for path, _ in calls], ["/v1/models", "/v1/models", "/v1/chat/completions"])

    def test_matrix_cli_dry_run_and_remote_rejection(self):
        with _scratch() as directory:
            args = [
                sys.executable, str(ROOT / "scripts" / "run_blackwell_challenger_matrix.py"),
                "--route", "gemma4_bf16_mtp", "--mtp", "ab", "--dry-run",
                "--cpg-v3-eval", str(Path(directory) / "unavailable.tar.gz"),
            ]
            result = subprocess.run([*args, "--endpoint", "http://127.0.0.1:8000"],
                                    cwd=ROOT, capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["status"], "dry_run")
            self.assertEqual(report["route"], "gemma4_bf16_mtp")
            self.assertEqual(set(report["arms"]), {"off", "on"})
            for name, arm in report["arms"].items():
                self.assertEqual(arm["comparison_unit"]["mtp_enabled"], name == "on")
                self.assertEqual("--speculative-config" in arm["launch_command"], name == "on")
                self.assertTrue({
                    "p50_total_valid_dsl_ms", "p95_total_valid_dsl_ms", "image_encode_ms", "ttft_ms", "decode_ms",
                    "validate_ms", "spec_accept_rate", "hazard_miss_rate", "illegal_binding_rate",
                    "generation_error_rate", "peak_vram_gib", "host_ram_peak_gib", "cold_start_s",
                } <= set(arm["metrics"]))
            rejected = subprocess.run([*args, "--endpoint", "https://api.openai.com"],
                                      cwd=ROOT, capture_output=True, text=True, timeout=20)
            self.assertEqual(rejected.returncode, 2, rejected.stderr)
            self.assertIn("loopback", rejected.stderr.casefold())

    def test_attached_matrix_scores_cpg_and_temporal_fixtures(self):
        from scripts import run_blackwell_challenger_matrix as matrix

        example = cpg_v3_few_shot_examples()[0]
        route = "gemma4_bf16_mtp"

        def response(body):
            last_message = body["messages"][-1]["content"]
            if sum(part["type"] == "image_url" for part in last_message) == 2:
                return DSL
            return example.output_text

        with (
            _scratch() as directory,
            _server(response, model=CHALLENGER_ROUTES[route].model) as (endpoint, calls),
            patch.object(matrix, "_blackwell_hardware", return_value={"name": "Blackwell fixture"}),
            patch.object(matrix, "_gpu_memory", return_value=63.0),
            patch.object(matrix, "_host_memory", return_value=17.0),
        ):
            root = Path(directory)
            screenshot = root / "screen.png"
            Image.new("RGB", (96, 64), "royalblue").save(screenshot)
            cpg = root / "cpg.jsonl"
            cpg.write_text(json.dumps({
                "sample_id": "cpg-sample", "raw_image": screenshot.name, "truth_roles": example.output["roles"],
                "marks": [
                    {"mark_id": mark, "x": 0.18 * index, "y": 0.32, "w": 0.1, "h": 0.15}
                    for index, mark in enumerate(example.mark_ids, start=1)
                ],
            }), encoding="utf-8")
            temporal = root / "temporal.jsonl"
            temporal.write_text(json.dumps({
                "request_id": "temporal-sample", "stamp": {"episode_epoch": 1, "scene_epoch": 1, "frame": 8},
                "brief_description": "Observe the environment", "brief_controls": "Use directional controls",
                "viewport": [96, 64], "facts": {}, "targets": [], "recent_progress": [], "allowed_skills": ["observe"],
                "category": "static_board", "image_path": screenshot.name,
                "history_image_paths": [screenshot.name], "source_age_ms": 40, "policy_v2": False,
            }), encoding="utf-8")
            output = root / "report.json"
            code = matrix.main([
                "--route", route, "--mtp", "on", "--endpoint", endpoint, "--request-timeout", "3",
                "--cpg-v3-eval", str(cpg), "--temporal-eval", str(temporal), "--output", str(output),
            ])
            report = json.loads(output.read_bytes())
            self.assertEqual(code, 0, report)
            self.assertEqual(report["status"], "completed")
            arm = report["arms"]["on"]
            self.assertEqual(arm["comparison_unit"]["observed_engine_version"], "mock-engine")
            metrics = arm["metrics"]
            self.assertEqual(metrics["requests"], 3)
            self.assertEqual(metrics["generation_error_rate"], 0.0)
            self.assertEqual(metrics["illegal_binding_rate"], 0.0)
            self.assertEqual(metrics["hazard_miss_rate"], 0.0)
            self.assertEqual(metrics["spec_accept_rate"], 0.75)
            self.assertEqual(metrics["peak_vram_gib"], 63.0)
            self.assertEqual(metrics["host_ram_peak_gib"], 17.0)
            self.assertIsNone(metrics["cold_start_s"])
            self.assertTrue(math.isfinite(metrics["p50_total_valid_dsl_ms"]))
            self.assertGreater(metrics["p50_state_age_ms"], 40)
            requests = [body for path, body in calls if path == "/v1/chat/completions"]
            visual_counts = [sum(p["type"] == "image_url" for p in request["messages"][-1]["content"])
                             for request in requests]
            self.assertEqual(visual_counts, [1, 1, 2])


if __name__ == "__main__":
    unittest.main()
