"""Wave 16 PR-1: real process isolation, immutable route and absolute gates.

These CPU fixtures are deliberately small bundles and local HTTP servers. They
exercise the actual loader/worker boundary without pretending to be official
GGA games, CUDA measurements, or a Blackwell promotion run.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
import zipfile
from contextlib import contextmanager, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from scripts import build_submission_bundle as packer
from scripts.ggc_blackwell_bench import TokenClock
from scripts.run_blackwell_challenger_matrix import main as matrix_main
from scripts.unified_eval_entrypoint import (
    EvalFailFastError, EvalRunSpec, load_agent_from_zip, run_bundle_evaluation,
)
from src.game_compiler.compiler import _TokenClock
from src.game_compiler.promotion_gate import ComparisonUnit, decide
from src.game_compiler.vllm_backend import BackendRouteSpec
from submission.agent import Agent


_AGENT = '''import os
from types import SimpleNamespace
from src import ORIGIN
from src.same_name import VALUE
class Runtime:
    def __init__(self): self.calls = 0
    def stats(self): return {"calls": self.calls, "pid": os.getpid()}
class Agent:
    def __init__(self):
        self.runtime = Runtime()
        self.bootstrap = SimpleNamespace(active=False, bootstrap_uncertain=False, handoff_trace=[])
        self._bootstrap_done_frame = 4
        self.mode = "rule"
        self.entry = __file__
        self._step_faults = 0
        self._closed = False
        self.submission_status = {"requested_mode": os.environ.get("CHIMERA_MODE", "rule"),
            "effective_mode": "rule", "fallback_reason": "fixture" if os.environ.get("CHIMERA_MODE") == "compiler" else None,
            "compiler_backend": None}
    def telemetry_summary(self): return {"submission": {"step_faults": self._step_faults}}
    def step(self, obs, tools):
        if self._closed: raise RuntimeError("closed agent was reused")
        if getattr(obs, "failure", False):
            self._step_faults += 1
            raise ValueError("fixture failure")
        self.runtime.calls += 1
        return {"value": VALUE, "package": ORIGIN, "calls": self.runtime.calls,
                "pid": os.getpid(), "payload": getattr(obs, "image", None)}
    def close(self):
        self._closed = True
        if os.environ.get("GGC_TEST_CLOSE_LOG"):
            with open(os.environ["GGC_TEST_CLOSE_LOG"], "a") as stream: stream.write("closed\\n")
'''


def _bundle(path: Path, value: str, *, slow: bool = False) -> Path:
    payload = {"agent.py": (("import time; time.sleep(5)\n" if slow else "") + _AGENT).encode(),
               "src/__init__.py": f"ORIGIN = {('package-' + value)!r}\n".encode(),
               "src/same_name.py": f"VALUE = {value!r}\n".encode()}
    files = {name: {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
             for name, data in sorted(payload.items())}
    canonical = (json.dumps(files, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    manifest = {"format": "ggc_submission_bundle_v1", "files": files,
                "bundle_sha256": hashlib.sha256(canonical).hexdigest(), "file_count": len(files),
                "source_commit": hashlib.sha1(value.encode()).hexdigest()}
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in payload.items():
            archive.writestr(name, data)
        archive.writestr("submission_manifest.json", json.dumps(manifest))
    return path


def _process_has_exited(pid: int) -> bool:
    if os.name == "nt":
        import _winapi

        # os.kill(pid, 0) asks Windows to terminate the process.
        try:
            handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
        except OSError as exc:
            if exc.winerror == 87:  # ERROR_INVALID_PARAMETER: PID no longer exists.
                return True
            raise
        try:
            return _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_OBJECT_0
        finally:
            _winapi.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _identity(marker: str = "a") -> dict:
    return {"harness_commit": "1" * 40, "bundle_source_commit": marker * 40,
            "bundle_sha256": marker * 64, "runtime_files_sha256": marker * 64,
            "model_revision": marker * 40, "processor_sha": "2" * 64,
            "engine_binary_sha": marker * 64, "wheel_lock_sha": "3" * 64,
            "route_config_sha": marker * 64, "flags": {}, "seed": 7, "cadence": 4}


def _report(model: str, score: float) -> dict:
    return {"comparison_unit": {"model_id": model, "revision": "rev-1", "processor": "proc-1",
                "quantization": "bf16", "engine_version": "engine-1", "kv_dtype": "bf16",
                "draft_model": None, "io_profile": {"image_max_side": 640, "max_tokens": 384}},
            "run_identity": _identity("a" if model == "base" else "b"),
            "generation_error_rate": 0.0, "illegal_binding_rate": 0.0, "fatal_runtime_errors": 0,
            "hazard_miss_rate": 0.0, "peak_vram_gib": 49.23, "peak_host_ram_gib": 12.0,
            "cold_start_s": 10.30, "p0_max_ms": 90.0, "p0_p95_ms": 35.0, "wall_clock_s": 20000.0,
            "runs": [{"game_id": f"mechanism-{i}", "seed": 7, "normalized_score": score,
                      "archetype": "grid" if i % 2 else "kinematic", "ok": True,
                      "valid_dsl_latency_ms": 2000} for i in range(4)]}


@contextmanager
def _local_model_server():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            data = json.dumps({"data": [{"id": "local-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


class ProcessIsolationTests(unittest.TestCase):
    def test_a_b_and_b_a_ignore_preimported_host_src_and_package_initialization(self):
        host_src = sys.modules["src"]
        prior = sys.modules.get("src.same_name")
        poisoned = types.ModuleType("src.same_name")
        poisoned.VALUE = "HOST-POISON"
        sys.modules["src.same_name"] = poisoned
        modules_before = {name: module for name, module in sys.modules.items() if name.startswith("torch")}
        try:
            with tempfile.TemporaryDirectory() as folder:
                paths = {key: _bundle(Path(folder) / f"{key}.zip", key) for key in ("A", "B")}
                for order in (("A", "B"), ("B", "A")):
                    for key in order:
                        with load_agent_from_zip(paths[key], fail_fast=True) as loaded:
                            result = loaded.agent.step(types.SimpleNamespace(image=b"jpeg-fixture"), [])
                            self.assertEqual((result["value"], result["package"]), (key, "package-" + key))
                            self.assertNotEqual(result["pid"], os.getpid())
                            self.assertEqual(result["calls"], 1)
                            self.assertEqual(result["payload"], b"jpeg-fixture")
                            self.assertEqual(loaded.agent.runtime.stats()["calls"], 1)
                            self.assertEqual(Path(loaded.agent.entry), loaded.extract_dir / "agent.py")
                            self.assertTrue(loaded.ready)
                            self.assertEqual(loaded.manifest.worker_pid, result["pid"])
                            self.assertEqual(loaded.manifest.bundle_source_commit, hashlib.sha1(key.encode()).hexdigest())
                            self.assertNotEqual(loaded.manifest.harness_commit, loaded.manifest.bundle_source_commit)
                            loaded.agent.close()
                            from src.game_forge.wild_js13k_runner import _bootstrap_summary
                            self.assertEqual(_bootstrap_summary(loaded.agent), ("CONFIRMED", 4))
                            self.assertEqual(loaded.agent.runtime.stats()["calls"], 1)
                        self.assertFalse(loaded.ready)
                        self.assertIs(sys.modules["src"], host_src)
                        self.assertIs(sys.modules["src.same_name"], poisoned)
                self.assertEqual({name: module for name, module in sys.modules.items() if name.startswith("torch")}, modules_before)
        finally:
            if prior is None:
                sys.modules.pop("src.same_name", None)
            else:
                sys.modules["src.same_name"] = prior

    def test_complete_multi_game_evaluator_uses_one_agent_and_serializes_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = _bundle(root / "bundle.zip", "A")
            samples = (({"obs": {"frame": 0}, "tools": []}, {"obs": {"frame": 4}}),
                       ({"obs": {"frame": 0, "info": {"game_id": "next"}}},))
            result = run_bundle_evaluation(EvalRunSpec(path, episodes=samples, seed=11, cadence=4))
            actions = [action for episode in result.results for action in episode]
            self.assertEqual([row["calls"] for row in actions], [1, 2, 3])
            self.assertEqual({row["pid"] for row in actions}, {result.worker_pid})
            document = result.to_dict()
            self.assertEqual((document["seed"], document["cadence"]), (11, 4))
            self.assertEqual(document["bundle_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(len(document["runtime_files_sha256"]), 64)
            self.assertIsNone(document["wheel_lock_sha"])  # no fabricated deployment evidence
            json.dumps(document, allow_nan=False)
            evaluator = root / "harness.py"
            evaluator.write_text("from types import SimpleNamespace\n"
                                 "def evaluate(agent, count):\n"
                                 "    return [agent.step(SimpleNamespace(frame=i), []) for i in range(count)]\n")
            driven = run_bundle_evaluation(EvalRunSpec(path, evaluator=f"{evaluator}:evaluate", evaluator_kwargs={"count": 3}))
            self.assertEqual([row["calls"] for row in driven.results], [1, 2, 3])

    def test_per_game_close_is_borrowed_and_worker_closes_once_even_on_exception(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = _bundle(root / "bundle.zip", "A")
            evaluator, close_log, pid_log = root / "harness.py", root / "close.log", root / "pid.log"
            evaluator.write_text("import os\nfrom pathlib import Path\nfrom types import SimpleNamespace\n"
                "def evaluate(agent, *, pid_path, fail=False):\n"
                "    Path(pid_path).write_text(str(os.getpid()))\n"
                "    results = []\n"
                "    for i in range(3):\n"
                "        results.append(agent.step(SimpleNamespace(frame=i), []))\n"
                "        agent.close()\n"
                "        if fail: raise RuntimeError('harness stopped')\n"
                "    return results\n")
            for fail in (False, True):
                close_log.unlink(missing_ok=True)
                spec = EvalRunSpec(path, evaluator=f"{evaluator}:evaluate",
                    evaluator_kwargs={"pid_path": str(pid_log), "fail": fail},
                    env_overrides={"GGC_TEST_CLOSE_LOG": str(close_log)})
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "harness stopped"):
                        run_bundle_evaluation(spec)
                else:
                    result = run_bundle_evaluation(spec)
                    self.assertEqual([row["calls"] for row in result.results], [1, 2, 3])
                self.assertEqual(close_log.read_text().splitlines(), ["closed"])
                pid = int(pid_log.read_text())
                self.assertTrue(_process_has_exited(pid), f"Worker {pid} still running after teardown")
            close_log.unlink()
            with load_agent_from_zip(path, fail_fast=True,
                    env_overrides={"GGC_TEST_CLOSE_LOG": str(close_log)}) as loaded:
                loaded.agent.close()
                loaded.agent.close()
                self.assertEqual(loaded.agent.runtime.stats()["calls"], 0)
                with self.assertRaises(EvalFailFastError):
                    loaded.agent.step(types.SimpleNamespace(), [])
            loaded.close()
            self.assertEqual(close_log.read_text().splitlines(), ["closed"])

    def test_harness_receives_authoritative_context_and_conflicts_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _bundle(Path(folder) / "bundle.zip", "A")
            evaluator = Path(folder) / "harness.py"
            evaluator.write_text("def evaluate(agent, *, run_context): return run_context\n")
            result = run_bundle_evaluation(EvalRunSpec(path, evaluator=f"{evaluator}:evaluate", seed=23, cadence=8))
            self.assertEqual((result.results["seed"], result.results["cadence"]), (23, 8))
            self.assertIn("environment_seed_unverified", result.results["seed_evidence"])
            with self.assertRaises(ValueError):
                EvalRunSpec(path, evaluator=f"{evaluator}:evaluate", evaluator_kwargs={"seed": 99}, seed=23)
            with self.assertRaisesRegex(ValueError, "cadence"):
                run_bundle_evaluation(EvalRunSpec(path, cadence=4,
                    episodes=(({"obs": {"info": {"grid_frames": 8}}},),)))

    def test_fail_fast_fault_and_mode_mismatch_cross_process(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _bundle(Path(folder) / "bundle.zip", "A")
            with self.assertRaises(EvalFailFastError) as fallback:
                load_agent_from_zip(path, env_overrides={"CHIMERA_MODE": "compiler"}, fail_fast=True)
            self.assertEqual(fallback.exception.manifest.fallback_reason, "fixture")
            with load_agent_from_zip(path, fail_fast=True) as loaded:
                with self.assertRaisesRegex(ValueError, "fixture failure"):
                    loaded.agent.step(types.SimpleNamespace(failure=True), [])
                self.assertEqual(loaded.manifest.step_faults, 1)
                with self.assertRaises(EvalFailFastError):
                    loaded.agent.step(types.SimpleNamespace(), [])
            evaluator = Path(folder) / "harness.py"
            evaluator.write_text("def evaluate(agent): return {'status': 'agent_error'}\n")
            with self.assertRaises(EvalFailFastError):
                run_bundle_evaluation(EvalRunSpec(path, evaluator=f"{evaluator}:evaluate"))

    def test_cold_start_obeys_complete_run_deadline(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _bundle(Path(folder) / "slow.zip", "A", slow=True)
            start = time.monotonic()
            with self.assertRaises(TimeoutError):
                run_bundle_evaluation(EvalRunSpec(path, timeout_s=0.6))
            self.assertLess(time.monotonic() - start, 3.0)

    def test_packer_does_not_label_changed_bytes_as_head(self):
        # The repo source currently differs from its original snapshot; the
        # property is checked directly against a deliberately changed payload.
        payload = {"agent.py": b"# definitely not the committed entry\n"}
        manifest = packer._bundle_manifest(payload)
        self.assertIsNone(manifest["source_commit"])
        self.assertIs(manifest["source_dirty"], True)


class AbsoluteGateTests(unittest.TestCase):
    def test_absolute_limits_override_any_positive_score(self):
        for metric, value in (("peak_vram_gib", 120.0), ("p0_max_ms", 500.0), ("wall_clock_s", 40000.0)):
            with self.subTest(metric=metric):
                base, challenger = _report("base", .2), _report("next", .8)
                challenger[metric] = value
                decision = decide(base, challenger, suite="wild", bootstrap_repetitions=50)
                self.assertEqual(decision["verdict"], "KEEP_BASELINE")
                self.assertIn("absolute_" + metric, decision["blocked_by"])

    def test_missing_metrics_and_provenance_are_inconclusive_not_zero(self):
        for path in (("p0_max_ms",), ("wall_clock_s",), ("peak_vram_gib",),
                     ("comparison_unit", "draft_model"), ("run_identity", "bundle_source_commit"),
                     ("run_identity", "wheel_lock_sha"), ("generation_error_rate",)):
            with self.subTest(path=path):
                base, candidate = _report("base", .2), _report("next", .8)
                container = candidate if len(path) == 1 else candidate[path[0]]
                del container[path[-1]]
                decision = decide(base, candidate, suite="wild", bootstrap_repetitions=50)
                self.assertEqual(decision["verdict"], "INCONCLUSIVE_MISSING_EVIDENCE")
                self.assertTrue(decision["missing_evidence"])
        unobserved = _report("next", .8)
        unobserved.pop("fatal_runtime_errors")
        for row in unobserved["runs"]:
            row.pop("ok")
        self.assertEqual(decide(_report("base", .2), unobserved, suite="wild")["verdict"],
                         "INCONCLUSIVE_MISSING_EVIDENCE")
        candidate = _report("next", .8)
        candidate.pop("p0_max_ms")
        candidate["p0_p95_ms"] = 500.0
        self.assertEqual(decide(_report("base", .2), candidate, suite="wild")["verdict"], "KEEP_BASELINE")

    def test_malformed_hashes_and_unpinned_revisions_are_missing_evidence(self):
        for name, value in (("engine_binary_sha", "not-a-hash"), ("model_revision", " UNPINNED "),
                            ("model_revision", "main"), ("model_revision", "latest"),
                            ("bundle_source_commit", "abc"), ("processor_sha", "z" * 64)):
            with self.subTest(name=name, value=value):
                candidate = _report("next", .8)
                candidate["run_identity"][name] = value
                result = decide(_report("base", .2), candidate, suite="wild", bootstrap_repetitions=20)
                self.assertEqual(result["verdict"], "INCONCLUSIVE_MISSING_EVIDENCE")

    def test_point_eight_gib_with_positive_score_passes_and_85_is_soft(self):
        candidate = _report("next", .25)
        candidate["peak_vram_gib"] += .8
        self.assertEqual(decide(_report("base", .2), candidate, suite="wild")["verdict"], "PROMOTE_SCORE")
        candidate["peak_vram_gib"] = 90.0
        decision = decide(_report("base", .2), candidate, suite="wild")
        self.assertEqual(decision["verdict"], "PROMOTE_SCORE")
        self.assertTrue(decision["absolute_resources"]["challenger"]["warnings"])
        candidate["run_identity"]["cadence"] = 8
        self.assertEqual(decide(_report("base", .2), candidate, suite="wild")["verdict"], "KEEP_BASELINE")

    def test_actual_matrix_identity_shapes_distinguish_absent_and_explicit_no_draft(self):
        raw = {"model": "local-model", "weights_revision": "9" * 40,
               "processor": {"path": "/local/model", "sha256": {"config.json": "a" * 64}},
               "quantization": "bf16", "engine_version": "1", "kv_dtype": "auto", "draft_model": None,
               "input_config": {"image_max_side": 640}, "output_config": {"max_tokens": 384}}
        unit = ComparisonUnit.from_mapping(raw)
        self.assertTrue(unit.complete)
        self.assertEqual(unit.draft_model, "none")
        self.assertEqual(unit.revision, "9" * 40)
        changed_path = copy.deepcopy(raw)
        changed_path["processor"]["path"] = "/different/mount"
        self.assertEqual(ComparisonUnit.from_mapping(changed_path), unit)
        raw.pop("draft_model")
        self.assertFalse(ComparisonUnit.from_mapping(raw).complete)


class RouteAndTokenTests(unittest.TestCase):
    def test_shared_prompt_skip_and_multi_token_contract(self):
        for kind in (_TokenClock, TokenClock):
            with self.subTest(clock=kind.__name__):
                clock = kind()
                clock.put([[9, 8, 7, 6]])
                self.assertEqual(clock.count, 0)
                clock.put([1, 2, 3])
                clock.put([4])
                clock.put([])
                clock.end()
                self.assertEqual(clock.count, 4)
                self.assertIsNotNone(clock.first)
                if isinstance(clock, TokenClock):
                    self.assertEqual(len(clock.token_times), 4)

    def test_matrix_freezes_exact_submission_route_and_rejects_conflicting_flags(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(matrix_main(["--route", "gemma4_bf16_mtp", "--mtp", "off", "--dry-run"]), 0)
        arm = json.loads(output.getvalue())["arms"]["off"]
        frozen = BackendRouteSpec.from_environment(arm["submission_environment"])
        self.assertEqual(frozen.to_dict(), arm["backend_route_spec"])
        self.assertEqual(frozen.sha256, arm["route_config_sha"])
        self.assertTrue(frozen.three_shot and frozen.policy_v2)
        with _local_model_server() as endpoint:
            data = {**frozen.to_dict(), "endpoint": endpoint, "model": "local-model"}
            route = BackendRouteSpec(**data)
            with patch.dict(os.environ, route.submission_environment(), clear=True):
                mode, backend, reason = Agent._runtime("compiler", "")
            self.assertEqual((mode, reason), ("compiler", None))
            self.assertEqual(backend.route_config_sha, route.sha256)
            self.assertEqual((backend._three_shot, backend._policy_v2, backend._max_output_tokens),
                             (route.three_shot, route.policy_v2, route.max_output_tokens))
            self.assertEqual(backend._engine_metadata, route.to_dict()["engine_metadata"])
            self.assertEqual(backend._chat_template_kwargs, route.to_dict()["chat_template_kwargs"])
            bad = {**route.submission_environment(), "GGC_VLM_MODEL": "wrong-model"}
            with self.assertRaises(ValueError):
                BackendRouteSpec.from_environment(bad)
            with self.assertRaises(TypeError):
                route.engine_metadata["input_config"]["max_images"] = 100

    def test_route_validation_and_readiness_fail_closed(self):
        for kwargs in ({"endpoint": "https://remote.example"}, {"endpoint": "http://127.0.0.1", "timeout": 0},
                       {"endpoint": "http://127.0.0.1", "max_output_tokens": True},
                       {"endpoint": "http://127.0.0.1", "policy_v2": "yes"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                BackendRouteSpec(**kwargs)
        with _local_model_server() as endpoint:
            route = BackendRouteSpec(endpoint, model="wrong-model")
            with patch.dict(os.environ, route.submission_environment(), clear=True):
                mode, backend, reason = Agent._runtime("compiler", "")
            self.assertEqual((mode, backend, reason), ("rule", None, "vlm_endpoint_unavailable"))
        with self.assertRaises(ValueError):
            BackendRouteSpec.from_environment({"GGC_BACKEND_ROUTE_SPEC": '{"unknown": 1}'})
        with self.assertRaisesRegex(ValueError, "explicit"):
            BackendRouteSpec.from_environment({"GGC_BACKEND_ROUTE_SPEC": '{"endpoint": "http://127.0.0.1", "model": "alias"}'})


if __name__ == "__main__":
    unittest.main()
