"""Evaluate one frozen local VLM route on a Blackwell G4.

Attach to an already started loopback server, or supply --model-dir to own the
server process. Gemma --mtp ab requires locally mounted target and assistant
weights and starts a fresh server per arm. Dry runs need no corpus or CUDA.

Optional temporal JSONL uses the compiler benchmark request fields plus
image_path and up to two history_image_paths (PNG paths relative to the JSONL,
oldest first). Optional source_age_ms is the screenshot age at request entry.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import replace
from http.client import HTTPException
from pathlib import Path
from threading import Event, Thread
from urllib.parse import urlsplit

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ggc_blackwell_bench import (
    CPG_V3_ARMS, CPG_V3_CORPUS, CPG_V3_PROMPT_VERSION, _prepare_cpg_v3_sample, _read_cpg_v3_corpus,
    _stats, _write_json_atomic, build_cpg_v3_messages, evaluate_cpg_v3_sample, request_from_row,
    require_blackwell,
)
from src.game_compiler.compiler import (
    _current_target_expiries, _declares_policy, _validate_compiled_policy, _visual_inputs,
    compiler_messages, reject_thinking_prefix,
)
from src.game_compiler.dsl import DSLValidationError, parse_validate
from src.game_compiler.vllm_backend import (
    BackendRouteSpec, CHALLENGER_ROUTES, LocalServerVLMCompilerBackend, build_launch_command, validate_loopback_endpoint,
)

GIB = 1024 ** 3
FRAME_MAX_SIDE = 640
PHASES = ("queue_ms", "image_encode_ms", "ttft_ms", "decode_ms", "validate_ms")
SPEC_COUNTERS = ("vllm:spec_decode_num_draft_tokens", "vllm:spec_decode_num_accepted_tokens")
REPORT_METRICS = (
    "p50_total_valid_dsl_ms", "p95_total_valid_dsl_ms", *PHASES, "spec_accept_rate",
    "spec_draft_tokens", "hazard_miss_rate", "illegal_binding_rate", "generation_error_rate",
    "peak_vram_gib", "host_ram_peak_gib", "cold_start_s", "p50_state_age_ms", "p95_state_age_ms",
    "game_score",
)


def _positive(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return parsed


def _prepare_cpg(sample):
    row, digest, images, marks = _prepare_cpg_v3_sample(sample)
    for image in images.values():
        image.thumbnail((FRAME_MAX_SIDE, FRAME_MAX_SIDE), Image.Resampling.LANCZOS)
    return row, digest, images, marks


def _cp_case(backend, row, image, marks, arm):
    start = time.perf_counter()
    messages = build_cpg_v3_messages(row.get("world_summary") or {}, marks, use_som=arm == "som")
    allowed = json.loads(messages[-1]["content"][-1]["text"])["marks"]
    telemetry, error, raw = _generate(backend, messages, [image])
    validation_start = time.perf_counter()
    score = evaluate_cpg_v3_sample(raw, allowed)
    done = time.perf_counter()
    elapsed = (done - start) * 1000
    telemetry["validate_ms"] = (done - validation_start) * 1000
    hazards = [mid for mid, role in (row.get("truth_roles") or {}).items() if role == "hazard"]
    predicted = score["parsed_roles"] if error is None else {}
    misses = sum(predicted.get(mid) != "hazard" for mid in hazards)
    illegal = any(
        entry.startswith(("unknown_mark_id:", "invalid_role:", "unexpected_top_keys:"))
        for entry in score["raw_errors"]
    ) or bool(score["illegal_bindings"] or score["dropped_mark_ids"] or score["dropped_illegal_roles"])
    return {
        "sample_id": row["sample_id"], "workload": arm, **telemetry,
        "total_valid_dsl_ms": elapsed if score["post_repair_valid"] and error is None else None,
        "strict_first_pass_valid": score["raw_schema_valid"] and error is None,
        "illegal_binding": illegal,
        "generation_error": error, "hazards": len(hazards), "hazard_misses": misses,
        "validation_errors": score["raw_errors"], "repairs": score["repairs"],
    }


def _generate(backend, messages, images):
    try:
        output = backend.generate(messages, images)
    except (OSError, HTTPException, RuntimeError, ValueError) as exc:
        return {}, f"{type(exc).__name__}: {str(exc)[:240]}", ""
    telemetry = {key: value for key, value in output.telemetry.items() if key != "engine_metadata"}
    reason = telemetry.get("finish_reason")
    error = None
    if reason in {"length", "content_filter", "abort", "error"} or not output.raw.strip():
        error = f"Unusable completion ({reason or 'empty'})"
    return telemetry, error, output.raw


def _temporal_cases(path: Path):
    manifest = path.read_bytes()
    if not (rows := [json.loads(line) for line in manifest.splitlines() if line.strip()]):
        raise ValueError(f"Empty temporal manifest: {path}")
    digest = hashlib.sha256(manifest)
    requests = []
    parent = path.parent.resolve()
    for row in rows:
        request = request_from_row(row)
        history_paths = row.get("history_image_paths", [])
        if not isinstance(history_paths, list) or len(history_paths) > 2:
            raise ValueError("history_image_paths must contain at most two PNG paths")
        images = []
        for name in [*history_paths, row["image_path"]]:
            relative = Path(name)
            source = (parent / relative).resolve()
            if relative.is_absolute() or not source.is_relative_to(parent) or source.suffix.lower() != ".png":
                raise ValueError(f"Invalid temporal image path: {name!r}")
            data = source.read_bytes()
            digest.update(hashlib.sha256(data).digest())
            with Image.open(io.BytesIO(data)) as image:
                if image.format != "PNG":
                    raise ValueError(f"Temporal screenshot must be PNG: {source}")
                rgb = image.convert("RGB")
            rgb.thumbnail((FRAME_MAX_SIDE, FRAME_MAX_SIDE), Image.Resampling.LANCZOS)
            images.append(rgb)
        if not history_paths:
            request = replace(
                request, image_path=str(source),
                crop_boxes=tuple(tuple(box) for box in row.get("crop_boxes", [])),
            )
            images, _ = _visual_inputs(request)
        source_age = row.get("source_age_ms")
        if source_age is not None and (
            type(source_age) not in (int, float) or not math.isfinite(source_age) or source_age < 0
        ):
            raise ValueError("source_age_ms must be a finite nonnegative number")
        requests.append((request, images, len(history_paths), row.get("policy_v2", True), source_age))
    return requests, digest.hexdigest()


def _temporal_case(backend, request, images, history_count, policy_v2, source_age):
    start = time.perf_counter()
    messages = compiler_messages(request, len(images), three_shot=True, policy_v2=policy_v2)
    if history_count:
        messages[-1]["content"].insert(0, {
            "type": "text", "text": (
                f"The first {history_count} image(s) show earlier frames, oldest first. "
                "The last image and compact state describe the current frame."
            ),
        })
    telemetry, generation_error, raw = _generate(backend, messages, images)
    validation_start = time.perf_counter()
    error = None
    if generation_error is None:
        try:
            raw = reject_thinking_prefix(raw)
            if _declares_policy(raw):
                _validate_compiled_policy(raw, request.stamp)
            else:
                parse_validate(raw, request.allowed_skills, issued_stamp=request.stamp,
                               allowed_targets=_current_target_expiries(request))
        except DSLValidationError as exc:
            error = str(exc)
    elapsed = (time.perf_counter() - start) * 1000
    telemetry["validate_ms"] = (time.perf_counter() - validation_start) * 1000
    valid = error is None and generation_error is None
    return {
        "sample_id": request.request_id, "workload": "temporal", **telemetry,
        "total_valid_dsl_ms": elapsed if valid else None,
        "state_age_ms": source_age + elapsed if valid and source_age is not None else None,
        "strict_first_pass_valid": valid, "generation_error": generation_error,
        "illegal_binding": bool(error and any(fragment in error for fragment in (
            "Unknown target handle", "does not accept a target handle", "must not specify target_handle",
        ))),
        "validation_errors": [error] if error else [],
    }


def _gpu_memory():
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=3,
    ).splitlines()
    return int(smi[0]) / 1024 if len(smi) == 1 else None


def _blackwell_hardware():
    import torch

    return require_blackwell(torch)


def _host_memory():
    with Path("/proc/meminfo").open(encoding="ascii") as handle:
        values = {
            key: int(value.split()[0]) * 1024 / GIB
            for key, value in (line.split(":", 1) for line in handle)
            if key in {"MemTotal", "MemAvailable"}
        }
    return values["MemTotal"] - values["MemAvailable"]


@contextmanager
def _sample_resources():
    peak = dict.fromkeys(("peak_vram_gib", "host_ram_peak_gib"))
    stop = Event()

    def sample(key, read):
        while not stop.is_set():
            with suppress(OSError, ValueError, KeyError, subprocess.SubprocessError):
                value = read()
                if value is not None:
                    peak[key] = max(peak[key] or 0.0, value)
            stop.wait(0.25)

    threads = [
        Thread(target=sample, args=(key, read), daemon=True)
        for key, read in zip(peak, (_gpu_memory, _host_memory), strict=True)
    ]
    for thread in threads:
        thread.start()
    try:
        yield peak
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=4)


def _optional_get(backend, path):
    try:
        return backend.get_local(path)
    except (OSError, HTTPException, ValueError, RuntimeError):
        return b""


def _server_version(backend, engine):
    paths = ("/server_info", "/get_server_info") if engine == "sglang" else ("/version",)
    for path in paths:
        data = _optional_get(backend, path)
        with suppress(ValueError, AttributeError):
            if data and (version := json.loads(data).get("version")):
                return version
    return None


def _spec_snapshot(backend):
    data = _optional_get(backend, "/metrics").decode("utf-8", errors="replace")
    counts = {}
    for name in SPEC_COUNTERS:
        regex = rf"^{re.escape(name)}(?:_total)?(?:\{{[^\n]*\}})?[ \t]+([^ \t\r\n]+)"
        try:
            values = [float(match) for match in re.findall(regex, data, re.MULTILINE)]
        except ValueError:
            continue
        if values and all(math.isfinite(value) and value >= 0 for value in values):
            counts[name] = sum(values)
    return counts


def _summarize(records, configured_spec, before, after):
    def distribution(field):
        return _stats([r[field] for r in records if r.get(field) is not None])

    valid = distribution("total_valid_dsl_ms")
    age = distribution("state_age_ms")
    hazards = sum(r.get("hazards", 0) for r in records)
    draft = accepted = None
    provenance = None
    if not configured_spec:
        draft = 0
    elif all(r.get("spec_draft_tokens") is not None and r.get("spec_accepted_tokens") is not None for r in records):
        draft = sum(r["spec_draft_tokens"] for r in records)
        accepted = sum(r["spec_accepted_tokens"] for r in records)
        if 0 <= accepted <= draft:
            provenance = "per_request"
        else:
            draft = accepted = None
    elif all(name in after for name in SPEC_COUNTERS):
        draft, accepted = (after[name] - before.get(name, 0) for name in SPEC_COUNTERS)
        if not 0 <= accepted <= draft:
            draft = accepted = None
        else:
            provenance = "server_counter_delta"
    return {
        **dict.fromkeys(REPORT_METRICS),
        "requests": len(records), "valid_dsl_count": valid["count"], "invalid_dsl_count": len(records) - valid["count"],
        "p50_total_valid_dsl_ms": valid["p50"], "p95_total_valid_dsl_ms": valid["p95"],
        "p50_state_age_ms": age["p50"], "p95_state_age_ms": age["p95"],
        **{field: distribution(field) for field in PHASES},
        "spec_draft_tokens": draft, "spec_accept_rate": accepted / draft if accepted is not None and draft else None,
        "spec_metrics_source": provenance, "hazard_truth_count": hazards,
        "hazard_miss_rate": sum(r.get("hazard_misses", 0) for r in records) / hazards if hazards else None,
        "illegal_binding_rate": sum(r["illegal_binding"] for r in records) / len(records),
        "generation_error_rate": sum(r["generation_error"] is not None for r in records) / len(records),
        "strict_first_pass_valid_rate": sum(r["strict_first_pass_valid"] for r in records) / len(records),
    }


@contextmanager
def _managed_server(command, env, port, log_dir, label):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        if os.name == "posix":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"Managed loopback port {port} is in use") from exc
    log_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{label}-{time.time_ns()}"
    log = log_dir / f"{run_id}.log"
    cidfile = log.with_suffix(".cid")
    docker = command[:2] == ["docker", "run"]
    if docker:
        command = [*command[:2], "--cidfile", str(cidfile), *command[2:]]
    with log.open("xb") as handle:
        started = time.perf_counter()
        process = subprocess.Popen(
            command, env={**os.environ, **env}, stdout=handle, stderr=subprocess.STDOUT,
            start_new_session=os.name == "posix",
        )
        try:
            yield process, started, log
        finally:
            if os.name == "posix":
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
            elif process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            if os.name == "posix":
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            if docker and cidfile.is_file():
                cid = cidfile.read_text(encoding="ascii").strip()
                if re.fullmatch(r"[0-9a-f]{64}", cid):
                    subprocess.run(["docker", "rm", "-f", cid], capture_output=True, timeout=20, check=False)
                cidfile.unlink()


def _ready(backend, model, process, started, log, startup_timeout):
    deadline = None if started is None else started + startup_timeout
    while True:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Engine exited {process.returncode}, see {log}")
        data = _optional_get(backend, "/v1/models")
        if data:
            ids = [item["id"] for item in json.loads(data)["data"]]
            if model not in ids:
                raise ValueError(f"Expected served model {model!r}, got {ids!r}")
            return time.perf_counter() - started if started is not None else None
        if deadline is None or time.perf_counter() >= deadline:
            raise RuntimeError(f"Loopback server is not ready; launch log: {log}" if log else "Loopback server is not ready")
        time.sleep(0.5)


def _evaluate(backend, prepared, temporal, configured_spec):
    before = _spec_snapshot(backend) if configured_spec else {}
    records = []
    for index, (row, _, images, marks) in enumerate(prepared):
        order = CPG_V3_ARMS if index % 2 == 0 else CPG_V3_ARMS[::-1]
        for arm in order:
            records.append(_cp_case(backend, row, images[arm], marks, arm))
    records.extend(_temporal_case(backend, *row) for row in temporal)
    after = _spec_snapshot(backend) if configured_spec else {}
    metrics = _summarize(records, configured_spec, before, after)
    metrics["by_workload"] = {
        name: _summarize(subset, configured_spec, {}, {})
        for name in (*CPG_V3_ARMS, "temporal")
        if (subset := [r for r in records if r["workload"] == name])
    }
    metrics["quality_gates_passed"] = (
        metrics["generation_error_rate"] == metrics["illegal_binding_rate"] == 0
        and metrics["valid_dsl_count"] > 0
    )
    return metrics, records


def _record_backend_route(arm, endpoint, unit, timeout):
    spec = BackendRouteSpec(
        endpoint, model=unit["model"], three_shot=True, policy_v2=True,
        stream=bool(unit["output_config"]["stream"]), timeout=timeout,
        max_output_tokens=int(unit["output_config"]["max_tokens"]), engine_metadata=unit,
        chat_template_kwargs=unit["input_config"].get("chat_template_kwargs") or {},
    )
    arm["backend_route_spec"] = spec.to_dict()
    arm["route_config_sha"] = spec.sha256
    arm["submission_environment"] = spec.submission_environment()
    return spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--route", choices=tuple(CHALLENGER_ROUTES), required=True)
    parser.add_argument("--mtp", choices=("off", "on", "ab"), default="on")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--model-dir", type=Path, help="Launch and clean up the local engine using this weight directory")
    parser.add_argument("--draft-dir", type=Path, help="Local speculative weights directory, required if the route uses a separate draft")
    parser.add_argument("--weights-revision", help="Record the target weights revision when it cannot be inferred")
    parser.add_argument("--draft-revision", help="Record the separate draft weights revision when it cannot be inferred")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--cpg-v3-eval", type=Path, default=CPG_V3_CORPUS)
    parser.add_argument("--temporal-eval", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, help="Write the per-route JSON atomically; defaults to stdout")
    parser.add_argument("--log-dir", type=Path, default=(
        Path("D:/Codex/Artifacts/ggc-challenger-matrix") if os.name == "nt" else ROOT / "runs/challenger_matrix"
    ))
    parser.add_argument("--startup-timeout", type=_positive, default=900)
    parser.add_argument("--request-timeout", type=_positive, default=120)
    args = parser.parse_args(argv)
    try:
        endpoint = validate_loopback_endpoint(args.endpoint)
        parsed = urlsplit(endpoint)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        output_paths = [args.output]
        if args.model_dir is not None and not args.dry_run:
            output_paths.append(args.log_dir)
        if any(path is not None and path.resolve().is_relative_to((ROOT / "data").resolve())
               for path in output_paths):
            raise ValueError("Matrix reports and logs must be outside the repository data directory")
        if args.mtp == "ab" and args.route != "gemma4_bf16_mtp":
            raise ValueError("--mtp ab is reserved for the isolated Gemma comparison")
        if args.mtp == "ab" and not args.dry_run and args.model_dir is None:
            raise ValueError("--mtp ab requires --model-dir and --draft-dir to restart the same engine and weights")
        if args.model_dir is not None and not args.dry_run and (parsed.scheme, parsed.hostname) != ("http", "127.0.0.1"):
            raise ValueError("Managed engines require an HTTP endpoint on 127.0.0.1")
        variant = CHALLENGER_ROUTES[args.route]
        target = (args.model_dir or Path("models/target")).resolve()
        draft = args.draft_dir
        needs_draft = bool(variant.draft_model and (variant.speculative_method != "mtp" or args.mtp != "off"))
        if needs_draft and draft is None:
            if args.model_dir is not None and not args.dry_run:
                raise ValueError("--draft-dir is required for the selected route")
            draft = Path("models/draft")
        if not args.dry_run and args.model_dir is not None:
            for directory in [target, *([draft] if needs_draft else [])]:
                if not directory.is_dir() or not (directory / "config.json").is_file():
                    raise ValueError(f"Expected a local model directory with config.json: {directory}")
        arm_names = ("off", "on") if args.mtp == "ab" else (args.mtp,)
        launches = {
            name: build_launch_command(
                args.route, target, draft_dir=draft, mtp_enabled=name == "on",
                port=port, max_model_len=args.max_model_len,
            ) for name in arm_names
        }
    except ValueError as exc:
        parser.error(str(exc))

    report = {
        "route": args.route, "endpoint": endpoint, "status": "dry_run" if args.dry_run else "completed",
        "cpg_v3_eval": str(args.cpg_v3_eval), "temporal_eval": str(args.temporal_eval) if args.temporal_eval else None,
        "arms": {},
    }
    if not args.dry_run:
        with ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
            hardware = pool.submit(_blackwell_hardware)
            temporal_read = pool.submit(_temporal_cases, args.temporal_eval) if args.temporal_eval else None
            manifest, samples = _read_cpg_v3_corpus(args.cpg_v3_eval.resolve())
            prepared = list(pool.map(_prepare_cpg, samples))
            temporal, temporal_hash = temporal_read.result() if temporal_read else ([], None)
            report["hardware"] = hardware.result()
        fingerprint = hashlib.sha256(manifest)
        for _, image_hash, _, _ in prepared:
            fingerprint.update(bytes.fromhex(image_hash))
        report.update(cpg_v3_sha256=fingerprint.hexdigest(), temporal_sha256=temporal_hash)

    for name, (command, unit) in launches.items():
        if args.weights_revision:
            unit["weights_revision"] = args.weights_revision
        if args.draft_revision and unit.get("draft_model"):
            unit["draft_weights_revision"] = args.draft_revision
        unit["input_config"] = {
            **unit["input_config"], "cpg_v3_prompt_version": CPG_V3_PROMPT_VERSION,
            "cpg_v3_arms": list(CPG_V3_ARMS), "cpg_v3_max_side": FRAME_MAX_SIDE,
            "temporal_history_limit": 2, "request_concurrency": 1, "client_warmup_requests": 0,
        }
        arm = {
            "launch_command": command if args.dry_run or args.model_dir is not None else None,
            "comparison_unit": unit,
            "metrics": dict.fromkeys(REPORT_METRICS),
        }
        report["arms"][name] = arm
        if args.dry_run:
            _record_backend_route(arm, endpoint, unit, args.request_timeout)
            continue
        arm["launch_mode"] = "managed" if args.model_dir is not None else "attached"
        unit["configuration_source"] = "managed_launch" if args.model_dir is not None else "expected_route"
        if args.model_dir is None:
            unit["model_dir"] = None
            unit["processor"]["path"] = None
            unit["draft_dir"] = str(args.draft_dir.resolve()) if args.draft_dir else None
            if unit["speculative_config"] and unit["draft_model"]:
                unit["speculative_config"]["model"] = unit["draft_model"]
        try:
            route_spec = _record_backend_route(arm, endpoint, unit, args.request_timeout)
            backend = route_spec.build(require_ready=False)
            readiness = LocalServerVLMCompilerBackend(endpoint, timeout=min(3.0, args.request_timeout))
            with _sample_resources() as peak:
                server = _managed_server(command, unit["env"], port, args.log_dir.resolve(), f"{args.route}-{name}") \
                    if args.model_dir is not None else nullcontext((None, None, None))
                with server as (process, started, log):
                    arm["server_log"] = str(log) if log is not None else None
                    cold = _ready(readiness, variant.model, process, started, log, args.startup_timeout)
                    unit["observed_model_alias"] = variant.model
                    unit["observed_engine_version"] = _server_version(readiness, variant.engine)
                    metrics, records = _evaluate(backend, prepared, temporal, bool(unit["speculative_config"]))
            arm.update(metrics={**metrics, **peak, "cold_start_s": cold}, records=records)
            arm["resource_scope"] = "sampled device-wide GPU resident memory and whole-VM used RAM"
            if not metrics["quality_gates_passed"] and report["status"] != "failed":
                report["status"] = "quality_failed"
        except (OSError, HTTPException, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            arm["error"] = f"{type(exc).__name__}: {exc}"
            report["status"] = "failed"

    if args.mtp == "ab" and not args.dry_run:
        off_version, on_version = (report["arms"][name]["comparison_unit"].get("observed_engine_version")
                                   for name in arm_names)
        if off_version and on_version and off_version != on_version:
            report.update(status="failed", error=f"Engine version changed during the A/B: {off_version} -> {on_version}")

    if args.output:
        _write_json_atomic(args.output, report)
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return int(report["status"] in {"failed", "quality_failed"})


if __name__ == "__main__":
    raise SystemExit(main())
