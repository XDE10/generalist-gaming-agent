"""Launch one Blackwell challenger on loopback and score it.

This is the Colab/Kaggle entry point for a 95 GiB RTX PRO 6000 VM. It owns the
server from ``build_launch_command``, waits until ``http://127.0.0.1:<port>/health``
returns 200, then attaches ``scripts/run_blackwell_challenger_matrix.py`` to that
endpoint. The child server is torn down in a ``finally`` block.

``gemma4_bf16_mtp --mtp ab`` starts the same vLLM binary and the same BF16
``google/gemma-4-26B-A4B-it`` weights twice: MTP off, then MTP on with
``google/gemma-4-26B-A4B-it-assistant``. That is the only launch difference, so
the speedup and acceptance rate belong to MTP.

``--dry-run`` prints the resolved commands, comparison-unit metadata, and
summary JSON. It does not need a GPU, vLLM, or the network, and it does not
launch a browser.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, suppress
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from threading import Event, Thread

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.game_compiler.vllm_backend import (  # noqa: E402
    CHALLENGER_ROUTES,
    build_launch_command,
    validate_loopback_endpoint,
)

SCHEMA_VERSION = "ggc_challenger_ab_summary_v1"
SUMMARY_NAME = "challenger_ab_summary.json"
GIB = 1024 ** 3
REQUEST_TIMEOUT_S = 180
SUMMARY_METRIC_KEYS = (
    "p50_total_valid_dsl_ms",
    "p95_total_valid_dsl_ms",
    "queue_ms",
    "image_encode_ms",
    "ttft_ms",
    "decode_ms",
    "validate_ms",
    "spec_accept_rate",
    "spec_draft_tokens",
    "hazard_miss_rate",
    "illegal_binding_rate",
    "generation_error_rate",
    "peak_vram_gib",
    "host_ram_peak_gib",
    "cold_start_s",
    "p50_state_age_ms",
    "p95_state_age_ms",
    "game_score",
)
_RESOURCE_KEYS = ("cold_start_s", "peak_vram_gib", "host_ram_peak_gib")
_STATUS_RANK = {"dry_run": 0, "completed": 0, "quality_failed": 1, "failed": 2}
_GEMMA_ROUTE = "gemma4_bf16_mtp"


def _positive(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return parsed


def _port(value: str) -> int:
    if not value.isascii() or not value.isdigit():
        raise argparse.ArgumentTypeError("port must be an integer in 1..65535")
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be an integer in 1..65535")
    return port


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--route", choices=tuple(CHALLENGER_ROUTES), required=True)
    parser.add_argument("--mtp", choices=("off", "on", "ab"), default="on")
    parser.add_argument("--model-dir", type=Path, help="Local target snapshot. Required unless --dry-run.")
    parser.add_argument("--draft-dir", type=Path, help="Local draft snapshot when the route uses a separate draft.")
    parser.add_argument("--cpg-v3-eval", type=Path, default=ROOT / "runs" / "cpg_eval_48.tar.gz")
    parser.add_argument("--temporal-eval", type=Path)
    parser.add_argument("--report-dir", type=Path, help=f"Directory for {SUMMARY_NAME}. Defaults outside data/ on a live run.")
    parser.add_argument("--port", type=_port, default=8000)
    parser.add_argument("--startup-timeout-s", type=_positive, default=900)
    parser.add_argument("--dry-run", action="store_true", help="Print the launch plan and summary schema without starting a server.")
    return parser


def _default_report_dir() -> Path:
    if os.name == "nt":
        return Path("D:/Codex/Artifacts/ggc-challenger-colab")
    return ROOT / "runs" / "challenger_colab"


def _inside_data(path: Path) -> bool:
    data = (ROOT / "data").resolve()
    candidate = path.resolve()
    return candidate == data or candidate.is_relative_to(data)


def _needs_draft(route_id: str, mtp: str) -> bool:
    route = CHALLENGER_ROUTES[route_id]
    if route.draft_model is None:
        return False
    if mtp == "ab":
        return True
    if route.speculative_method != "mtp":
        return True
    return mtp == "on"


def _arm_names(route_id: str, mtp: str) -> tuple[str, ...]:
    if mtp == "ab":
        if route_id != _GEMMA_ROUTE:
            raise ValueError("--mtp ab is reserved for the isolated Gemma comparison")
        return ("off", "on")
    return (mtp,)


def _model_ready(path: Path | None, label: str) -> None:
    if path is None or not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError(f"Expected a local {label} directory with config.json: {path}")


def _validate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        if args.report_dir is not None and _inside_data(args.report_dir):
            raise ValueError("Reports must be outside the repository data directory")
        _arm_names(args.route, args.mtp)
        if args.dry_run:
            return
        _model_ready(args.model_dir, "model")
        if _needs_draft(args.route, args.mtp):
            _model_ready(args.draft_dir, "draft")
        if not args.cpg_v3_eval.exists():
            raise ValueError(f"CPG v3 corpus not found: {args.cpg_v3_eval}")
        if args.temporal_eval is not None and not args.temporal_eval.is_file():
            raise ValueError(f"Temporal manifest not found: {args.temporal_eval}")
    except ValueError as exc:
        parser.error(str(exc))


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _ratio(numerator: object, denominator: object) -> float | None:
    left, right = _finite(numerator), _finite(denominator)
    if left is None or right is None or right <= 0:
        return None
    return left / right


def _same_server_binary(off_cmd: list[str], on_cmd: list[str]) -> bool:
    """True when the on-command adds only one --speculative-config pair."""
    if "--speculative-config" in off_cmd or "--speculative-config" not in on_cmd:
        return False
    index = on_cmd.index("--speculative-config")
    if index + 1 >= len(on_cmd):
        return False
    return off_cmd == on_cmd[:index] + on_cmd[index + 2:]


def _empty_metrics() -> dict[str, object]:
    return {key: None for key in SUMMARY_METRIC_KEYS}


def _blank_arm(command: list[str], unit: dict) -> dict:
    arm = {
        "launch_command": command,
        "comparison_unit": unit,
        "metrics": _empty_metrics(),
        "matrix_report": None,
        "matrix_report_path": None,
        "matrix_exit_code": None,
        "matrix_status": None,
        "server_log": None,
        "server_returncode": None,
        "error": None,
    }
    for key in _RESOURCE_KEYS:
        arm[key] = None
    return arm


def _isolation(route_id: str, arms: dict[str, dict]) -> dict:
    if route_id == _GEMMA_ROUTE and set(arms) == {"off", "on"}:
        route = CHALLENGER_ROUTES[route_id]
        off, on = arms["off"], arms["on"]
        off_unit, on_unit = off["comparison_unit"], on["comparison_unit"]
        same_binary = _same_server_binary(off["launch_command"], on["launch_command"])
        same_weights = (
            off_unit["model"] == on_unit["model"] == route.model
            and off_unit["model_dir"] == on_unit["model_dir"]
            and off_unit["quantization"] == on_unit["quantization"] == route.quantization
            and off_unit["weights_revision"] == on_unit["weights_revision"]
            and off_unit["processor"] == on_unit["processor"]
            and off_unit["engine"] == on_unit["engine"]
            and off_unit["engine_version"] == on_unit["engine_version"]
            and off_unit["kv_dtype"] == on_unit["kv_dtype"]
        )
        same_env = off_unit["env"] == on_unit["env"]
        same_request = off_unit["input_config"] == on_unit["input_config"] and off_unit["output_config"] == on_unit["output_config"]
        spec = on_unit.get("speculative_config") or {}
        mtp_switch = (
            off_unit["mtp_enabled"] is False
            and on_unit["mtp_enabled"] is True
            and off_unit["speculative_config"] is None
            and off_unit["draft_model"] is None
            and spec.get("method") == "mtp"
            and on_unit["draft_model"] == route.draft_model
        )
        return {
            "comparison": "mtp_ab",
            "schedule": "fresh server for MTP off, then a fresh server for MTP on",
            "same_server_binary": same_binary,
            "same_target_weights": same_weights,
            "same_offline_env": same_env,
            "same_request_config": same_request,
            "mtp_switch": mtp_switch,
            "isolated": same_binary and same_weights and same_env and same_request and mtp_switch,
            "target_model": route.model,
            "draft_model": route.draft_model,
            "quantization": route.quantization,
            "speculative_method": "mtp",
            "spec_accept_rate": None,
            "p50_latency_speedup": None,
            "p95_latency_speedup": None,
        }
    unit = next(iter(arms.values()))["comparison_unit"]
    spec = unit.get("speculative_config") or {}
    return {
        "comparison": "single_configuration",
        "schedule": "one server",
        "speculative_method": spec.get("method"),
        "mtp_enabled": unit.get("mtp_enabled"),
        "spec_accept_rate": None,
        "p50_latency_speedup": None,
        "p95_latency_speedup": None,
    }


def _apply_measured_isolation(report: dict) -> None:
    isolation = report["isolation"]
    if isolation["comparison"] != "mtp_ab":
        arm = next(iter(report["arms"].values()))
        isolation["spec_accept_rate"] = _finite(arm["metrics"].get("spec_accept_rate"))
        return
    off, on = report["arms"]["off"]["metrics"], report["arms"]["on"]["metrics"]
    isolation["spec_accept_rate"] = _finite(on.get("spec_accept_rate"))
    isolation["p50_latency_speedup"] = _ratio(off.get("p50_total_valid_dsl_ms"), on.get("p50_total_valid_dsl_ms"))
    isolation["p95_latency_speedup"] = _ratio(off.get("p95_total_valid_dsl_ms"), on.get("p95_total_valid_dsl_ms"))


def _plan(args: argparse.Namespace) -> dict:
    model = args.model_dir if args.model_dir is not None else Path("models/target")
    draft = args.draft_dir
    if draft is None and _needs_draft(args.route, args.mtp):
        draft = Path("models/draft")
    arms = {}
    for name in _arm_names(args.route, args.mtp):
        command, unit = build_launch_command(
            args.route, model, draft_dir=draft, mtp_enabled=name == "on", port=args.port,
        )
        arms[name] = _blank_arm(command, unit)
    endpoint = validate_loopback_endpoint(f"http://127.0.0.1:{args.port}")
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "dry_run" if args.dry_run else "completed",
        "error": None,
        "route": args.route,
        "mtp": args.mtp,
        "schedule": "sequential",
        "endpoint": endpoint,
        "health_url": endpoint + "/health",
        "port": args.port,
        "cpg_v3_eval": str(args.cpg_v3_eval),
        "temporal_eval": str(args.temporal_eval) if args.temporal_eval else None,
        "report_dir": str(args.report_dir.resolve()) if args.report_dir is not None else None,
        "hardware_budget_gib": 95,
        "resource_scope": "peak device-wide GPU memory and host RAM while that arm's server is alive",
        "arms": arms,
        "isolation": _isolation(args.route, arms),
    }


def _bump(report: dict, status: str) -> None:
    if _STATUS_RANK[status] > _STATUS_RANK[report["status"]]:
        report["status"] = status


def _nvidia_smi_used_gib() -> float | None:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=3, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if len(lines) != 1:
        return None
    try:
        used_mib = float(lines[0].split()[0])
    except (ValueError, IndexError):
        return None
    if not math.isfinite(used_mib) or used_mib < 0:
        return None
    return used_mib / 1024


def _torch_used_gib() -> float | None:
    try:
        import torch
    except ImportError:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info()
    except (OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None
    if isinstance(total, bool) or not isinstance(total, (int, float)) or total <= 0:
        return None
    used = (total - free) / GIB
    if not math.isfinite(used) or used < 0:
        return None
    return float(used)


def _host_used_gib() -> float | None:
    meminfo = Path("/proc/meminfo")
    try:
        text = meminfo.read_text(encoding="ascii")
    except OSError:
        text = ""
    if text:
        values = {}
        for line in text.splitlines():
            key, separator, rest = line.partition(":")
            if separator and key in {"MemTotal", "MemAvailable"}:
                try:
                    values[key] = int(rest.split()[0]) * 1024 / GIB
                except (ValueError, IndexError):
                    return None
        if {"MemTotal", "MemAvailable"} <= values.keys():
            used = values["MemTotal"] - values["MemAvailable"]
            if math.isfinite(used) and used >= 0:
                return used
    try:
        import resource
        resident = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        resident += resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    except (ImportError, OSError, ValueError, AttributeError):
        return None
    # Linux reports KiB. Windows and macOS report bytes.
    if sys.platform.startswith("linux"):
        resident *= 1024
    if not isinstance(resident, (int, float)) or isinstance(resident, bool) or resident < 0:
        return None
    return resident / GIB


class _ResourceProbe:
    """Pick the first sampler that returns a reading, then keep using it."""

    def __init__(self) -> None:
        self._gpu = "probe"
        self._host = "probe"

    def gpu_gib(self) -> float | None:
        if self._gpu == "none":
            return None
        if self._gpu in {"probe", "smi"}:
            reading = _nvidia_smi_used_gib()
            if reading is not None:
                self._gpu = "smi"
                return reading
            if self._gpu == "smi":
                return None
        if self._gpu in {"probe", "torch"}:
            reading = _torch_used_gib()
            if reading is not None:
                self._gpu = "torch"
                return reading
        self._gpu = "none"
        return None

    def host_gib(self) -> float | None:
        if self._host == "none":
            return None
        reading = _host_used_gib()
        if reading is None:
            self._host = "none"
            return None
        self._host = "live"
        return reading


@contextmanager
def _sample_peaks():
    peak = {"peak_vram_gib": None, "host_ram_peak_gib": None}
    stop = Event()

    def loop() -> None:
        probe = _ResourceProbe()
        while not stop.is_set():
            for key, read in (("peak_vram_gib", probe.gpu_gib), ("host_ram_peak_gib", probe.host_gib)):
                try:
                    value = read()
                except (OSError, subprocess.SubprocessError, RuntimeError, ValueError, TypeError, ImportError):
                    value = None
                if _finite(value) is not None and value >= 0:
                    current = peak[key]
                    peak[key] = value if current is None else max(current, value)
            stop.wait(0.25)

    thread = Thread(target=loop, name="challenger-resource-sampler", daemon=True)
    thread.start()
    try:
        yield peak
    finally:
        stop.set()
        thread.join(timeout=4)


def _listener_present(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _assert_port_free(port: int) -> None:
    if _listener_present(port):
        raise RuntimeError(f"Managed loopback port {port} is in use")


def _spawn_command(command: list[str], cidfile: Path) -> list[str]:
    """Return the process argv. Docker gets a cidfile; the recorded command stays unchanged."""
    argv = list(command)
    if argv[:2] == ["docker", "run"]:
        return [*argv[:2], "--cidfile", str(cidfile), *argv[2:]]
    return argv


def _terminate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "posix":
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGTERM)
    else:
        with suppress(OSError):
            process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
        else:
            with suppress(OSError):
                process.kill()
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=5)


def _docker_cleanup(cidfile: Path) -> None:
    if not cidfile.is_file():
        return
    try:
        cid = cidfile.read_text(encoding="ascii").strip()
    except OSError:
        cid = ""
    if re.fullmatch(r"[0-9a-f]{64}", cid):
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=20, check=False)
    with suppress(OSError):
        cidfile.unlink()


@contextmanager
def _owned_server(command: list[str], env: dict[str, str], port: int, log_path: Path):
    _assert_port_free(port)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cidfile = log_path.with_suffix(".cid")
    docker = list(command[:2]) == ["docker", "run"]
    with log_path.open("xb") as handle:
        started = time.perf_counter()
        process = subprocess.Popen(
            _spawn_command(command, cidfile),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=os.name == "posix",
        )
        try:
            yield process, started
        finally:
            _terminate(process)
            if docker:
                _docker_cleanup(cidfile)


def _log_tail(path: Path, limit: int = 2000) -> str:
    try:
        data = path.read_bytes()[-limit:]
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace")


def _health_ok(port: int) -> bool:
    connection = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request("GET", "/health", headers={"Connection": "close", "Host": f"127.0.0.1:{port}"})
        with connection.getresponse() as response:
            response.read(1024)
            return response.status == 200
    except (OSError, TimeoutError, HTTPException):
        return False
    finally:
        connection.close()


def _wait_for_health(port: int, process: subprocess.Popen, started: float, timeout: float, log_path: Path) -> float:
    deadline = started + timeout
    while True:
        if process.poll() is not None:
            raise RuntimeError(
                f"Engine exited {process.returncode} before /health; see {log_path}\n{_log_tail(log_path)}"
            )
        if _health_ok(port):
            return time.perf_counter() - started
        if time.perf_counter() >= deadline:
            raise TimeoutError(f"Loopback /health was not ready within {timeout:.0f}s; see {log_path}\n{_log_tail(log_path)}")
        time.sleep(0.25)


def _reject_constant(value: str):
    raise ValueError(f"non-finite number in matrix report: {value}")


def _load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(payload, dict):
        raise ValueError(f"Matrix report must be a JSON object: {path}")
    return payload


def _matrix_command(args: argparse.Namespace, arm_name: str, unit: dict, output: Path) -> list[str]:
    endpoint = validate_loopback_endpoint(f"http://127.0.0.1:{args.port}")
    timeout = args.startup_timeout_s
    timeout_arg = str(int(timeout)) if timeout == int(timeout) else str(timeout)
    command = [
        sys.executable, "-B", str(ROOT / "scripts" / "run_blackwell_challenger_matrix.py"),
        "--route", args.route,
        "--mtp", arm_name,
        "--endpoint", endpoint,
        "--cpg-v3-eval", str(args.cpg_v3_eval),
        "--output", str(output),
        "--startup-timeout", timeout_arg,
        "--request-timeout", str(REQUEST_TIMEOUT_S),
        "--log-dir", str(args.report_dir / "matrix-logs"),
    ]
    if args.temporal_eval is not None:
        command += ["--temporal-eval", str(args.temporal_eval)]
    if unit.get("weights_revision"):
        command += ["--weights-revision", unit["weights_revision"]]
    if unit.get("draft_weights_revision") and unit.get("draft_model"):
        command += ["--draft-revision", unit["draft_weights_revision"]]
    return command


def _invoke_matrix(args: argparse.Namespace, arm_name: str, unit: dict, output: Path) -> tuple[int, dict | None, str]:
    # Attach only. Passing --model-dir would make the matrix start a second server.
    command = _matrix_command(args, arm_name, unit, output)
    env = os.environ.copy()
    env.update(unit.get("env") or {})
    completed = subprocess.run(
        command, cwd=ROOT, env=env, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    detail = "\n".join(part for part in ((completed.stderr or "").strip(), (completed.stdout or "").strip()) if part)
    try:
        report = _load_json(output) if output.is_file() else None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        report = None
        detail = f"{type(exc).__name__}: {exc}\n{detail}"
    return completed.returncode, report, detail[-4000:]


def _merge_matrix_metrics(arm: dict, matrix_report: dict | None, arm_name: str) -> None:
    if not isinstance(matrix_report, dict):
        return
    matrix_arm = (matrix_report.get("arms") or {}).get(arm_name) or {}
    pulled = matrix_arm.get("metrics") if isinstance(matrix_arm, dict) else None
    if not isinstance(pulled, dict):
        return
    metrics = arm["metrics"]
    for key, value in pulled.items():
        if key == "cold_start_s" and metrics.get("cold_start_s") is not None:
            continue
        if key in {"peak_vram_gib", "host_ram_peak_gib"} and value is None and metrics.get(key) is not None:
            continue
        metrics[key] = value


def _note_matrix_status(report: dict, arm: dict, code: int, detail: str) -> None:
    status = arm.get("matrix_status")
    if code == 0 and status == "completed":
        return
    if status == "quality_failed":
        _bump(report, "quality_failed")
        return
    arm["error"] = detail.strip()[-2000:] if detail.strip() else f"matrix exited {code}"
    _bump(report, "failed")


def _publish_resources(arm: dict, peak: dict) -> None:
    metrics = arm["metrics"]
    for key in ("peak_vram_gib", "host_ram_peak_gib"):
        if peak.get(key) is not None:
            metrics[key] = peak[key]
    for key in _RESOURCE_KEYS:
        arm[key] = metrics.get(key)


def _run_arm(args: argparse.Namespace, report: dict, arm_name: str) -> None:
    arm = report["arms"][arm_name]
    unit = arm["comparison_unit"]
    log_path = args.report_dir / "logs" / f"{args.route}-{arm_name}-{time.time_ns()}.log"
    arm["server_log"] = str(log_path)
    output = args.report_dir / f"matrix_{arm_name}.json"
    arm["matrix_report_path"] = str(output)
    env = os.environ.copy()
    env.update(unit.get("env") or {})
    process = None
    peak = {"peak_vram_gib": None, "host_ram_peak_gib": None}
    try:
        with _sample_peaks() as peak:
            with _owned_server(arm["launch_command"], env, args.port, log_path) as (process, started):
                cold = _wait_for_health(args.port, process, started, args.startup_timeout_s, log_path)
                arm["metrics"]["cold_start_s"] = cold
                code, matrix_report, detail = _invoke_matrix(args, arm_name, unit, output)
                arm["matrix_exit_code"] = code
                arm["matrix_report"] = matrix_report
                arm["matrix_status"] = matrix_report.get("status") if isinstance(matrix_report, dict) else None
                _merge_matrix_metrics(arm, matrix_report, arm_name)
                _note_matrix_status(report, arm, code, detail)
    except (OSError, HTTPException, subprocess.SubprocessError, RuntimeError, ValueError, TimeoutError) as exc:
        if arm["error"] is None:
            arm["error"] = f"{type(exc).__name__}: {exc}"
        _bump(report, "failed")
    if process is not None:
        arm["server_returncode"] = process.returncode
    _publish_resources(arm, peak)


def _execute(args: argparse.Namespace, report: dict) -> None:
    args.report_dir.mkdir(parents=True, exist_ok=True)
    for name in report["arms"]:
        _run_arm(args, report, name)
    _apply_measured_isolation(report)


def _encode(report: dict) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False, prefix=f".{path.name}.",
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink(missing_ok=True)


def _emit(args: argparse.Namespace, report: dict, *, write_file: bool) -> None:
    text = _encode(report)
    sys.stdout.write(text)
    sys.stdout.flush()
    if write_file:
        _write_atomic(args.report_dir / SUMMARY_NAME, text)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    explicit_report_dir = args.report_dir is not None
    if args.report_dir is None and not args.dry_run:
        args.report_dir = _default_report_dir()
    _validate(parser, args)
    report = _plan(args)
    if not args.dry_run:
        try:
            _execute(args, report)
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
            report["status"] = "failed"
            report["error"] = f"{type(exc).__name__}: {exc}"
            _apply_measured_isolation(report)
    _emit(args, report, write_file=explicit_report_dir or not args.dry_run)
    return 0 if report["status"] in {"dry_run", "completed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
