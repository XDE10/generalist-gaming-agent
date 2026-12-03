"""CPU counterexamples for C0 transport identity and the shared production budget."""
from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.game_compiler.consultation_budget import ConsultationBudget
from src.game_compiler.gemma_profile import (
    CANONICAL_CONFIG_SHA256, MODEL_REVISION, verify_frozen_gemma_config, verify_loaded_gemma,
)
from src.game_compiler.vllm_backend import BackendRouteSpec, LocalServerContractError, LocalServerVLMCompilerBackend


@contextmanager
def server(*, response_model="expected", stream=False, reasoning=None):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = json.dumps({"data": [{"id": "expected"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            event = {"choices": [{"message": {"content": '{"candidate":1}'}, "finish_reason": "stop"}],
                     "usage": {"completion_tokens": 5}}
            if response_model is not None:
                event["model"] = response_model
            if reasoning is not None:
                event["choices"][0]["message"]["reasoning_content"] = reasoning
            if stream:
                event["choices"][0]["delta"] = event["choices"][0].pop("message")
                body = ("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n").encode()
            else:
                body = json.dumps(event).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", requests
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(2)


class SharedBudgetTests(unittest.TestCase):
    def test_defaults_preserve_old_production(self):
        default = ConsultationBudget.from_environment({})
        self.assertEqual(default.to_dict(), {"max_consults": 16, "max_inference_s": 6.0,
                                            "emergency_reserve": .25, "accounting_mode": "backend_reported"})

    def test_frozen_budget_reaches_real_controller_and_worker(self):
        from src.chimera_agent import ChimeraAgent
        from src.game_compiler.compiler import HeuristicCompilerBackend

        budget = ConsultationBudget.from_environment({
            "GGC_MAX_CONSULTS_PER_EPISODE": "32", "GGC_MAX_INFERENCE_SECONDS_PER_EPISODE": "180",
            "GGC_CONSULT_EMERGENCY_RESERVE": "0.25", "GGC_INFERENCE_ACCOUNTING": "request_wall",
        })
        with patch.dict(os.environ, {"GGC_ORCHESTRATOR": "0", "GGC_OPTION_EXECUTOR": "0",
                                     "GGC_LEARNED_EVIDENCE_SHADOW": "0"}):
            agent = ChimeraAgent(enable_ocr=False, mode="compiler", evidence_enabled=False,
                                 compiler_backend=HeuristicCompilerBackend(), **budget.controller_kwargs())
        try:
            controller = agent._compiler
            self.assertEqual(controller.router.max_consults_per_episode, 32)
            self.assertEqual(controller.router.normal_consult_limit, 24)
            self.assertEqual(controller.router.max_gpu_seconds_per_episode, 180)
            self.assertEqual(controller.router.normal_gpu_limit, 135)
            self.assertEqual(controller.worker._accounting_mode, "request_wall")
            self.assertEqual(controller.stats()["effective_budget"], budget.to_dict())
        finally:
            agent.close()

    def test_bad_budget_is_not_silently_a_default(self):
        for kwargs in ({"max_consults": True}, {"max_inference_s": float("nan")},
                       {"max_inference_s": float("inf")}, {"emergency_reserve": 1},
                       {"emergency_reserve": False}, {"accounting_mode": "gpu-ish"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ConsultationBudget(**kwargs)
        with self.assertRaises(ValueError):
            ConsultationBudget.from_environment({"GGC_INFERENCE_ACCOUNTING": ""})
        self.assertNotEqual(ConsultationBudget().sha256, ConsultationBudget(max_consults=32).sha256)

    def test_submission_passes_shared_limits_without_new_behavior_flags(self):
        from submission.agent import Agent

        env = {"CHIMERA_MODE": "compiler", "GGC_MAX_CONSULTS_PER_EPISODE": "32",
               "GGC_MAX_INFERENCE_SECONDS_PER_EPISODE": "180", "GGC_CONSULT_EMERGENCY_RESERVE": ".25",
               "GGC_INFERENCE_ACCOUNTING": "request_wall"}
        with patch.dict(os.environ, env, clear=True), patch.object(Agent, "_runtime", return_value=("compiler", None, None)), \
                patch("src.chimera_agent.ChimeraAgent.__init__", return_value=None) as init, \
                patch("submission.agent.atexit.register"):
            agent = Agent()
        self.assertEqual(init.call_args.kwargs["max_consults_per_episode"], 32)
        self.assertEqual(init.call_args.kwargs["inference_accounting_mode"], "request_wall")
        self.assertEqual(agent.submission_status["effective_budget"]["max_inference_s"], 180)
        self.assertNotIn("enable_orchestrator", init.call_args.kwargs)


class StrictTransportTests(unittest.TestCase):
    def test_advertised_alias_does_not_excuse_wrong_completion_identity(self):
        for stream in (False, True):
            for actual in (None, "other-model"):
                with self.subTest(stream=stream, actual=actual), server(response_model=actual, stream=stream) as (endpoint, _):
                    backend = LocalServerVLMCompilerBackend(endpoint, model="expected", strict_model_identity=True)
                    self.assertEqual(backend.ensure_ready(), "expected")
                    with self.assertRaisesRegex(RuntimeError, "model|identity"):
                        backend.generate([{"role": "user", "content": "fixture"}], [])

    def test_thinking_cannot_silently_enter_c0(self):
        with server(reasoning="unexpected tokens") as (endpoint, _):
            backend = LocalServerVLMCompilerBackend(endpoint, model="expected", strict_model_identity=True,
                                                    chat_template_kwargs={"enable_thinking": False})
            with self.assertRaises(LocalServerContractError) as raised:
                backend.generate([{"role": "user", "content": "fixture"}], [])
        self.assertEqual(raised.exception.error_code, "unexpected_reasoning")

    def test_actual_output_and_nonthinking_request_are_recorded(self):
        with server() as (endpoint, requests):
            backend = LocalServerVLMCompilerBackend(endpoint, model="expected", strict_model_identity=True,
                                                    chat_template_kwargs={"enable_thinking": False})
            backend.runtime_profile = {"profile_id": "test-profile", "asset_manifest_sha256": "a" * 64}
            output = backend.generate([{"role": "user", "content": "fixture"}], [])
        self.assertEqual(requests[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(requests[0]["temperature"], 0)
        self.assertGreater(output.telemetry["raw_output_chars"], 0)
        self.assertEqual(output.telemetry["runtime_profile"]["served_model"], "expected")
        self.assertEqual(output.telemetry["runtime_profile"]["profile_id"], "test-profile")

    def test_old_unprofiled_transport_remains_compatible(self):
        with server(response_model=None) as (endpoint, _):
            output = LocalServerVLMCompilerBackend(endpoint, model="expected").generate(
                [{"role": "user", "content": "fixture"}], [])
        self.assertIsNone(output.telemetry["runtime_profile"]["served_model"])
        self.assertGreater(output.telemetry["raw_output_chars"], 0)

    def test_frozen_spec_strictness_roundtrips_and_mismatch_is_rejected(self):
        spec = BackendRouteSpec("http://127.0.0.1:8000", model="expected", strict_model_identity=True)
        self.assertTrue(BackendRouteSpec.from_environment(spec.submission_environment()).strict_model_identity)
        self.assertEqual(BackendRouteSpec.from_environment(spec.submission_environment()).sha256, spec.sha256)
        with self.assertRaises(ValueError):
            BackendRouteSpec.from_environment({**spec.submission_environment(), "GGC_VLM_PROFILE": "wrong"})

    def test_attestation_cannot_be_smuggled_into_an_unprofiled_route(self):
        with self.assertRaises(ValueError):
            BackendRouteSpec("http://127.0.0.1:8000", asset_manifest="/tmp/assets.json")


class FrozenGemmaIdentityTests(unittest.TestCase):
    # Official config pinned at MODEL_REVISION; provenance link is in the G4 guide.
    fixture = Path(__file__).parent / "fixtures" / "gemma4_26b_config.json"

    def test_official_config_accepts_whitespace_but_records_actual_file_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_bytes(self.fixture.read_bytes())
            first = verify_frozen_gemma_config(directory)
            path.write_text(json.dumps(json.loads(path.read_text())), encoding="utf-8")
            second = verify_frozen_gemma_config(directory)
        self.assertEqual(first["canonical_config_sha256"], CANONICAL_CONFIG_SHA256)
        self.assertEqual(first["model_revision"], MODEL_REVISION)
        self.assertEqual(first["canonical_config_sha256"], second["canonical_config_sha256"])
        self.assertNotEqual(first["config_sha256"], second["config_sha256"])

    def test_same_family_other_size_and_quantization_are_rejected(self):
        for change in ("size", "quantization", "processor"):
            config = json.loads(self.fixture.read_text())
            if change == "size":
                config["text_config"]["hidden_size"] += 128
            elif change == "quantization":
                config["quantization_config"] = {"quant_method": "nf4"}
            else:
                config["vision_soft_tokens_per_image"] += 1
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "config.json").write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    verify_frozen_gemma_config(directory)

    def test_loaded_model_must_match_structure_and_bf16(self):
        config = json.loads(self.fixture.read_text())
        embeddings = SimpleNamespace(weight=SimpleNamespace(dtype="torch.bfloat16"))
        model = SimpleNamespace(config=SimpleNamespace(to_dict=lambda: config),
                                get_input_embeddings=lambda: embeddings)
        verify_loaded_gemma(model)
        config["text_config"]["num_experts"] = 64
        with self.assertRaisesRegex(ValueError, "num_experts"):
            verify_loaded_gemma(model)
        config["text_config"]["num_experts"] = 128
        embeddings.weight.dtype = "torch.float16"
        with self.assertRaisesRegex(ValueError, "BF16"):
            verify_loaded_gemma(model)


if __name__ == "__main__":
    unittest.main()
