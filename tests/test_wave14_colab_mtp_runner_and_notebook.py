"""Dry-run, mocked loopback lifecycle, and notebook gates for the Colab challenger runner."""
from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from scripts import colab_g4_mtp_and_challengers as colab
from src.game_compiler.vllm_backend import CHALLENGER_ROUTES


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "ggc_blackwell_bench.ipynb"
RUNNER = ROOT / "scripts" / "colab_g4_mtp_and_challengers.py"
ROUTES = (
    "gemma4_bf16_mtp",
    "inkling2_mini_dspark",
    "qwen38_27b_fp8_dflash2",
    "qwen38_flash_next_fp4",
)
MOCK_SERVER = r'''
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

port = int(sys.argv[1])
hit_log = Path(sys.argv[2])

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def _hit(self):
        with hit_log.open("a", encoding="utf-8") as handle:
            handle.write(self.command + " " + self.path.split("?", 1)[0] + "\n")
            handle.flush()

    def _body(self, payload, status=200, content_type="application/json"):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._hit()
        if self.path.split("?", 1)[0] == "/health":
            self._body(b"ok", content_type="text/plain")
        else:
            self._body({"error": "not found"}, status=404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length:
            self.rfile.read(length)
        self._hit()
        if self.path.split("?", 1)[0] == "/v1/chat/completions":
            self._body({"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]})
        else:
            self._body({"error": "not found"}, status=404)

class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

Server(("127.0.0.1", port), Handler).serve_forever()
'''

def _scratch():
    artifacts = None
    if os.name == "nt":
        artifacts = Path("D:/Codex/Artifacts/wave14-colab-runner-tests")
        artifacts.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="wave14-colab-", dir=artifacts)


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(RUNNER), *args],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _port_closed(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) != 0


def _weights(root: Path) -> tuple[Path, Path, Path]:
    model, draft = root / "model", root / "draft"
    for path in (model, draft):
        path.mkdir()
        (path / "config.json").write_text("{}", encoding="utf-8")
    corpus = root / "corpus.jsonl"
    corpus.write_text("{}\n", encoding="utf-8")
    return model, draft, corpus


def _post_chat(port: int) -> None:
    connection = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        body = b"{}"
        connection.request(
            "POST", "/v1/chat/completions", body=body,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
                "Connection": "close",
                "Host": f"127.0.0.1:{port}",
            },
        )
        with connection.getresponse() as response:
            payload = response.read()
            if response.status != 200:
                raise RuntimeError(f"chat status {response.status}: {payload[:200]!r}")
    finally:
        connection.close()


def _matrix_document(arm: str) -> dict:
    metrics = {
        "p50_total_valid_dsl_ms": 1800.0 if arm == "off" else 1000.0,
        "p95_total_valid_dsl_ms": 2400.0 if arm == "off" else 1500.0,
        "spec_accept_rate": None if arm == "off" else 0.62,
        "cold_start_s": None,
        "peak_vram_gib": None,
        "host_ram_peak_gib": None,
        "generation_error_rate": 0.0,
        "illegal_binding_rate": 0.0,
    }
    return {"route": "gemma4_bf16_mtp", "status": "completed", "arms": {arm: {"metrics": metrics}}}


def _clean_env(**updates: str) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GGC_")}
    env.update(updates)
    return env


def _notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _cell_source(cell: dict) -> str:
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(source)
    return source


class DryRunTests(unittest.TestCase):
    def test_four_routes_and_gemma_ab_print_offline_launch_plans(self):
        self.assertEqual(tuple(CHALLENGER_ROUTES), ROUTES)
        with _scratch() as directory:
            root = Path(directory)
            for route in ROUTES:
                with self.subTest(route=route, mtp="on"):
                    report = self._dry(root, route, "on")
                    self._assert_common(report, route, "on", 8123)
                    arm = report["arms"]["on"]
                    command = arm["launch_command"]
                    unit = arm["comparison_unit"]
                    self.assertEqual(unit["model"], CHALLENGER_ROUTES[route].model)
                    self.assertEqual(unit["env"]["HF_HUB_OFFLINE"], "1")
                    self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
                    self.assertEqual(command[command.index("--port") + 1], "8123")
                    if CHALLENGER_ROUTES[route].draft_model:
                        self.assertEqual(Path(unit["draft_dir"]), (root / route / "draft").resolve())
                    else:
                        self.assertIsNone(unit["draft_dir"])
                    if route == "gemma4_bf16_mtp":
                        self.assertEqual(command[0], "vllm")
                        self.assertTrue(unit["mtp_enabled"])
                        self.assertEqual(unit["draft_model"], CHALLENGER_ROUTES[route].draft_model)
                        self.assertEqual(unit["quantization"], "bf16")
                    elif route == "inkling2_mini_dspark":
                        spec = json.loads(command[command.index("--speculative-config") + 1])
                        self.assertEqual((spec["method"], spec["num_speculative_tokens"]), ("dspark", 7))
                    elif route == "qwen38_27b_fp8_dflash2":
                        self.assertEqual(command[command.index("--speculative-algorithm") + 1], "DFLASH")
                        self.assertNotIn("--enable-hierarchical-cache", command)
                    else:
                        self.assertEqual(command[:2], ["docker", "run"])
                        self.assertIn(CHALLENGER_ROUTES[route].container, command)
                        self.assertEqual(unit["env"]["VLLM_PLE_CPU_OFFLOAD"], "1")
                        self.assertNotIn("--cidfile", command)

            report_dir = root / "ab-report"
            ab = self._dry(root, "gemma4_bf16_mtp", "ab", report_dir=report_dir)
            self._assert_common(ab, "gemma4_bf16_mtp", "ab", 8123)
            self.assertEqual(set(ab["arms"]), {"off", "on"})
            off, on = ab["arms"]["off"], ab["arms"]["on"]
            self.assertNotIn("--speculative-config", off["launch_command"])
            index = on["launch_command"].index("--speculative-config")
            self.assertEqual(off["launch_command"], on["launch_command"][:index] + on["launch_command"][index + 2:])
            spec = json.loads(on["launch_command"][index + 1])
            self.assertEqual(spec["method"], "mtp")
            self.assertEqual(off["comparison_unit"]["model"], on["comparison_unit"]["model"])
            self.assertEqual(off["comparison_unit"]["model"], "google/gemma-4-26B-A4B-it")
            self.assertFalse(off["comparison_unit"]["mtp_enabled"])
            self.assertTrue(on["comparison_unit"]["mtp_enabled"])
            self.assertIsNone(off["comparison_unit"]["draft_model"])
            self.assertEqual(on["comparison_unit"]["draft_model"], "google/gemma-4-26B-A4B-it-assistant")
            self.assertEqual(off["comparison_unit"]["model_dir"], on["comparison_unit"]["model_dir"])
            self.assertTrue(ab["isolation"]["isolated"], ab["isolation"])
            self.assertTrue(ab["isolation"]["same_server_binary"])
            self.assertTrue(ab["isolation"]["same_target_weights"])
            self.assertIsNone(ab["isolation"]["spec_accept_rate"])
            self.assertIsNone(ab["isolation"]["p50_latency_speedup"])
            written = json.loads((report_dir / colab.SUMMARY_NAME).read_text(encoding="utf-8"))
            self.assertEqual(written["status"], "dry_run")
            self.assertEqual(set(written["arms"]), {"off", "on"})

    def test_dry_run_does_not_spawn_or_connect(self):
        with (
            patch.object(colab.subprocess, "Popen", side_effect=AssertionError("spawn")),
            patch.object(colab.subprocess, "run", side_effect=AssertionError("run")),
            patch.object(colab, "_health_ok", side_effect=AssertionError("health")),
            redirect_stdout(io.StringIO()) as stdout,
        ):
            code = colab.main(["--route", "gemma4_bf16_mtp", "--mtp", "ab", "--dry-run", "--port", "8123"])
        self.assertEqual(code, 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["status"], "dry_run")
        self.assertTrue(report["isolation"]["isolated"], report["isolation"])
        self.assertTrue(report["health_url"].endswith("/health"))

    def test_rejects_ab_outside_gemma_bad_port_and_data_reports(self):
        rejected = _run(["--route", "inkling2_mini_dspark", "--mtp", "ab", "--dry-run"])
        self.assertEqual(rejected.returncode, 2, rejected.stderr)
        self.assertIn("gemma", rejected.stderr.casefold())
        bad_port = _run(["--route", "qwen38_flash_next_fp4", "--dry-run", "--port", "0"])
        self.assertEqual(bad_port.returncode, 2, bad_port.stderr)
        inside_data = _run([
            "--route", "inkling2_mini_dspark", "--mtp", "on", "--dry-run",
            "--report-dir", str(ROOT / "data" / "not-allowed"),
        ])
        self.assertEqual(inside_data.returncode, 2, inside_data.stderr)
        self.assertIn("data", inside_data.stderr.casefold())

    def test_docker_cidfile_is_spawn_only(self):
        recorded = ["docker", "run", "--rm", "image", "vllm", "serve", "--host", "127.0.0.1"]
        spawned = colab._spawn_command(recorded, Path("container.cid"))
        self.assertEqual(spawned[:4], ["docker", "run", "--cidfile", str(Path("container.cid"))])
        self.assertEqual(recorded, ["docker", "run", "--rm", "image", "vllm", "serve", "--host", "127.0.0.1"])
        vllm = ["vllm", "serve", "--host", "127.0.0.1", "--port", "8000"]
        self.assertEqual(colab._spawn_command(vllm, Path("container.cid")), vllm)

    def _dry(self, root: Path, route: str, mtp: str, report_dir: Path | None = None) -> dict:
        args = [
            "--route", route, "--mtp", mtp, "--dry-run", "--port", "8123",
            "--model-dir", str(root / route / "target"),
            "--draft-dir", str(root / route / "draft"),
            "--cpg-v3-eval", str(root / "missing-cpg.tar.gz"),
            "--temporal-eval", str(root / "missing-temporal.jsonl"),
        ]
        if report_dir is not None:
            args += ["--report-dir", str(report_dir)]
        result = _run(args)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        return json.loads(result.stdout)

    def _assert_common(self, report: dict, route: str, mtp: str, port: int) -> None:
        self.assertEqual(report["schema_version"], colab.SCHEMA_VERSION)
        self.assertEqual(report["status"], "dry_run")
        self.assertEqual(report["route"], route)
        self.assertEqual(report["mtp"], mtp)
        self.assertEqual(report["endpoint"], f"http://127.0.0.1:{port}")
        self.assertEqual(report["health_url"], f"http://127.0.0.1:{port}/health")
        self.assertEqual(report["schedule"], "sequential")
        self.assertIsNone(report["error"])
        names = ("off", "on") if mtp == "ab" else (mtp,)
        self.assertEqual(tuple(report["arms"]), names)
        for arm in report["arms"].values():
            self.assertIsNone(arm["cold_start_s"])
            self.assertIsNone(arm["server_returncode"])
            self.assertIsNone(arm["matrix_report"])
            self.assertTrue(set(colab.SUMMARY_METRIC_KEYS) <= set(arm["metrics"]))
            for key in colab.SUMMARY_METRIC_KEYS:
                self.assertIsNone(arm["metrics"][key], key)
            self.assertIn("comparison_unit", arm)
            self.assertIsInstance(arm["launch_command"], list)
            self.assertTrue(arm["launch_command"])


class LifecycleTests(unittest.TestCase):
    def test_mocked_health_and_chat_record_cold_start_then_shutdown(self):
        with _scratch() as directory:
            root = Path(directory)
            model, draft, corpus = _weights(root)
            report_dir = root / "reports"
            hits = root / "hits.log"
            mock = root / "mock_server.py"
            mock.write_text(MOCK_SERVER, encoding="utf-8")
            port = _free_port()
            launched, procs, matrix_calls = [], [], []
            real_popen, real_run = subprocess.Popen, subprocess.run

            def fake_popen(cmd, *args, **kwargs):
                argv = [str(part) for part in cmd]
                if "--host" in argv and "--port" in argv:
                    launched.append(argv)
                    child = real_popen(
                        [sys.executable, "-B", str(mock), argv[argv.index("--port") + 1], str(hits)],
                        *args, **kwargs,
                    )
                    procs.append(child)
                    return child
                return real_popen(cmd, *args, **kwargs)

            def fake_run(cmd, *args, **kwargs):
                argv = [str(part) for part in cmd] if isinstance(cmd, (list, tuple)) else [str(cmd)]
                if any(part.endswith("run_blackwell_challenger_matrix.py") for part in argv):
                    matrix_calls.append(argv)
                    endpoint = argv[argv.index("--endpoint") + 1]
                    arm = argv[argv.index("--mtp") + 1]
                    _post_chat(int(endpoint.rsplit(":", 1)[1]))
                    output = Path(argv[argv.index("--output") + 1])
                    output.write_text(json.dumps(_matrix_document(arm)), encoding="utf-8")
                    return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
                return real_run(cmd, *args, **kwargs)

            with (
                patch.object(colab.subprocess, "Popen", fake_popen),
                patch.object(colab.subprocess, "run", fake_run),
                redirect_stdout(io.StringIO()) as stdout,
            ):
                code = colab.main([
                    "--route", "gemma4_bf16_mtp", "--mtp", "ab",
                    "--model-dir", str(model), "--draft-dir", str(draft),
                    "--cpg-v3-eval", str(corpus), "--report-dir", str(report_dir),
                    "--port", str(port), "--startup-timeout-s", "20",
                ])
            report = json.loads((report_dir / colab.SUMMARY_NAME).read_text(encoding="utf-8"))
            self.assertEqual(code, 0, report)
            self.assertEqual(stdout.getvalue(), (report_dir / colab.SUMMARY_NAME).read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "completed")
            self.assertEqual([call[call.index("--mtp") + 1] for call in matrix_calls], ["off", "on"])
            self.assertEqual(len(procs), 2)
            for call in matrix_calls:
                self.assertNotIn("--model-dir", call)
                endpoint = call[call.index("--endpoint") + 1]
                self.assertTrue(endpoint.startswith("http://127.0.0.1:"), endpoint)
                self.assertIn(str(RUNNER.name).replace("colab_g4_mtp_and_challengers.py", "run_blackwell_challenger_matrix.py"), " ".join(call))
            hit_text = hits.read_text(encoding="utf-8")
            self.assertGreaterEqual(hit_text.count("GET /health"), 2)
            self.assertGreaterEqual(hit_text.count("POST /v1/chat/completions"), 2)
            self.assertTrue(report["isolation"]["isolated"], report["isolation"])
            self.assertAlmostEqual(report["isolation"]["p50_latency_speedup"], 1.8)
            self.assertAlmostEqual(report["isolation"]["p95_latency_speedup"], 1.6)
            self.assertEqual(report["isolation"]["spec_accept_rate"], 0.62)
            for name, proc, command in zip(("off", "on"), procs, launched, strict=True):
                arm = report["arms"][name]
                self.assertEqual(command, arm["launch_command"])
                self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
                self.assertGreater(arm["cold_start_s"], 0)
                self.assertLess(arm["cold_start_s"], 20)
                self.assertEqual(arm["metrics"]["cold_start_s"], arm["cold_start_s"])
                self.assertEqual(arm["matrix_exit_code"], 0)
                self.assertIsNone(arm["error"])
                self.assertIsNotNone(proc.poll())
                for key in ("peak_vram_gib", "host_ram_peak_gib"):
                    self.assertIn(key, arm["metrics"])
                    if arm["metrics"][key] is not None:
                        self.assertGreaterEqual(arm["metrics"][key], 0)
            self.assertNotIn("--speculative-config", report["arms"]["off"]["launch_command"])
            self.assertIn("--speculative-config", report["arms"]["on"]["launch_command"])
            self.assertEqual(report["arms"]["on"]["metrics"]["spec_accept_rate"], 0.62)
            deadline = time.time() + 3
            while time.time() < deadline and not _port_closed(port):
                time.sleep(0.05)
            self.assertTrue(_port_closed(port))

    def test_engine_exit_is_recorded_and_still_shuts_down(self):
        with _scratch() as directory:
            root = Path(directory)
            model, _draft, corpus = _weights(root)
            report_dir = root / "reports"
            port = _free_port()
            procs = []
            matrix_calls = []
            real_popen, real_run = subprocess.Popen, subprocess.run

            def fake_popen(cmd, *args, **kwargs):
                argv = [str(part) for part in cmd]
                if "--host" in argv and "--port" in argv:
                    child = real_popen([sys.executable, "-c", "import sys; sys.exit(3)"], *args, **kwargs)
                    procs.append(child)
                    return child
                return real_popen(cmd, *args, **kwargs)

            def fake_run(cmd, *args, **kwargs):
                argv = [str(part) for part in cmd] if isinstance(cmd, (list, tuple)) else [str(cmd)]
                if any(part.endswith("run_blackwell_challenger_matrix.py") for part in argv):
                    matrix_calls.append(argv)
                    return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
                return real_run(cmd, *args, **kwargs)

            with (
                patch.object(colab.subprocess, "Popen", fake_popen),
                patch.object(colab.subprocess, "run", fake_run),
                redirect_stdout(io.StringIO()),
            ):
                code = colab.main([
                    "--route", "gemma4_bf16_mtp", "--mtp", "off",
                    "--model-dir", str(model), "--cpg-v3-eval", str(corpus),
                    "--report-dir", str(report_dir), "--port", str(port),
                    "--startup-timeout-s", "8",
                ])
            report = json.loads((report_dir / colab.SUMMARY_NAME).read_text(encoding="utf-8"))
            self.assertEqual(code, 1, report)
            self.assertEqual(report["status"], "failed")
            self.assertIn("exited 3", report["arms"]["off"]["error"])
            self.assertIsNone(report["arms"]["off"]["cold_start_s"])
            self.assertEqual(report["arms"]["off"]["server_returncode"], 3)
            self.assertEqual(matrix_calls, [])
            self.assertEqual(len(procs), 1)
            self.assertIsNotNone(procs[0].poll())
            self.assertTrue(_port_closed(port))


class NotebookTests(unittest.TestCase):
    def test_notebook_json_and_every_code_cell_compiles(self):
        notebook = _notebook()
        self.assertEqual(notebook["nbformat"], 4)
        self.assertIsInstance(notebook["cells"], list)
        self.assertEqual(
            [cell["id"] for cell in notebook["cells"][:5]],
            ["track-c-intro", "track-c-config", "track-c-cpu-smoke", "track-c-corpus-preflight", "track-c-blackwell"],
        )
        self.assertEqual(notebook["cells"][5]["id"], "track-c-challenger-intro")
        self.assertEqual(notebook["cells"][6]["cell_type"], "code")
        self.assertEqual(notebook["cells"][6]["id"], "track-c-challenger-matrix")
        code_count = 0
        joined = []
        for index, cell in enumerate(notebook["cells"], 1):
            self.assertIn(cell.get("cell_type"), {"code", "markdown", "raw"})
            source = _cell_source(cell)
            joined.append(source)
            if cell["cell_type"] == "code":
                compile(source, f"notebooks/ggc_blackwell_bench.ipynb: cell {index}", "exec", dont_inherit=True)
                code_count += 1
        self.assertGreaterEqual(code_count, 5)
        text = "\n".join(joined)
        for route in ROUTES:
            self.assertIn(route, text)
        self.assertIn("HF_HUB_OFFLINE", text)
        self.assertIn("run_cpg_benchmarks", text)
        self.assertIn("cpg_eval", text)
        self.assertIn("colab_g4_mtp_and_challengers.py", text)
        self.assertIn("GGC_CHALLENGER_ROUTE", text)
        self.assertIn("GGC_CHALLENGER_DRY_RUN", text)

    def test_challenger_cell_is_opt_in_and_orders_the_four_routes(self):
        notebook = _notebook()
        source = _cell_source(notebook["cells"][6])
        compiled = compile(source, "<challenger-cell>", "exec")
        with patch.dict(os.environ, _clean_env(), clear=True), patch("subprocess.run") as run:
            exec(compiled, {"__name__": "__main__"})
        run.assert_not_called()

        with _scratch() as directory:
            env = _clean_env(
                GGC_REPO_DIR=str(ROOT),
                GGC_REPORT_DIR=str(directory),
                GGC_CHALLENGER_ROUTE="all",
                GGC_CHALLENGER_DRY_RUN="1",
            )
            with patch.dict(os.environ, env, clear=True), patch("subprocess.run") as run, redirect_stdout(io.StringIO()):
                exec(compiled, {"__name__": "__main__"})
            self.assertEqual(run.call_count, 4)
            for call, route, mtp in zip(
                run.call_args_list, ROUTES, ("ab", "on", "on", "on"), strict=True,
            ):
                command = call.args[0]
                self.assertIn(str(RUNNER), command)
                self.assertEqual(command[command.index("--route") + 1], route)
                self.assertEqual(command[command.index("--mtp") + 1], mtp)
                self.assertIn("--dry-run", command)
                self.assertEqual(Path(command[command.index("--report-dir") + 1]), Path(directory) / "challengers" / route)
                self.assertEqual(call.kwargs["cwd"], ROOT)
                self.assertTrue(call.kwargs["check"])
                self.assertNotIn("playwright", " ".join(command).casefold())
                self.assertNotIn("chromium", " ".join(command).casefold())

        single = _clean_env(
            GGC_REPO_DIR=str(ROOT),
            GGC_REPORT_DIR=str(ROOT / "runs" / "unused-challenger-report"),
            GGC_CHALLENGER_ROUTE="qwen38_27b_fp8_dflash2",
            GGC_CHALLENGER_MTP="off",
            GGC_CHALLENGER_DRY_RUN="1",
        )
        with patch.dict(os.environ, single, clear=True), patch("subprocess.run") as run, redirect_stdout(io.StringIO()):
            exec(compiled, {"__name__": "__main__"})
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--mtp") + 1], "off")
        self.assertEqual(command[command.index("--route") + 1], "qwen38_27b_fp8_dflash2")


if __name__ == "__main__":
    unittest.main()
