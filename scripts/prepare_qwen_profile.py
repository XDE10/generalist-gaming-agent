#!/usr/bin/env python3
"""Verify, prepare, install or launch the pinned offline Qwen C0 runtime.

Supply a deployment manifest AND its independently reviewed SHA256. No command
downloads weights, Python, wheels or JIT caches. The Python 3.12 interpreter and
headers must already be available at the manifest's explicit local paths.
verify/prepare/install never initialize CUDA. launch performs the hardware check.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep verify/prepare/install usable before the agent's OpenCV/PIL dependencies
# are installed. Importing game_compiler.__init__ eagerly imports its controller.
# This is one fixed repository module, never a manifest-supplied code path.
_profile = sys.modules.get("src.game_compiler.qwen_profile")
if _profile is None:
    _spec = importlib.util.spec_from_file_location("_ggc_offline_qwen_profile", ROOT / "src/game_compiler/qwen_profile.py")
    _profile = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _profile
    _spec.loader.exec_module(_profile)
PROOF_SCHEMA = _profile.PROOF_SCHEMA
QwenProfileError = _profile.QwenProfileError
build_qwen_launch = _profile.build_qwen_launch
install_qwen_runtime = _profile.install_qwen_runtime
offline_environment = _profile.offline_environment
prepare_draft_view = _profile.prepare_draft_view
process_identity = _profile.process_identity
verify_live_server_info = _profile.verify_live_server_info
verify_qwen_manifest = _profile.verify_qwen_manifest


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    temporary.chmod(0o600)
    temporary.replace(path)


def _hardware(python: Path, env: dict[str, str], remaining: float) -> dict:
    code = """
import json, pathlib, torch
assert torch.cuda.is_available(), "CUDA unavailable"
assert torch.cuda.device_count() == 1, "C0 requires exactly one visible GPU"
p = torch.cuda.get_device_properties(0)
assert torch.cuda.get_device_capability(0) == (12, 0), "C0 requires SM120"
assert p.total_memory >= 90 * 1024**3, "Expected RTX PRO 6000 memory class"
assert torch.__version__ == "2.13.0+cu130" and torch.version.cuda == "13.0", "Wrong PyTorch/CUDA build"
print(json.dumps({"gpu":p.name,"capability":[p.major,p.minor],"vram_bytes":p.total_memory,
                  "torch":torch.__version__,"cuda":torch.version.cuda,
                  "meminfo":pathlib.Path("/proc/meminfo").read_text()}))
"""
    result = subprocess.run([str(python), "-I", "-c", code], env=env, capture_output=True,
                            text=True, timeout=min(60, remaining), check=False)
    if result.returncode:
        raise QwenProfileError("Hardware preflight failed: " + result.stderr[-1200:])
    return json.loads(result.stdout)


def _stop_owned(process: subprocess.Popen) -> None:
    if process.poll() is None:
        # The launcher created this session; never kill a pre-existing port owner.
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)


def launch(assets, work: Path, python: Path, *, port: int, mtp_enabled: bool,
           deadline: float, started: float) -> dict:
    # Reuse the existing numeric-loopback transport; no urllib/proxy/DNS fallback.
    from src.game_compiler.vllm_backend import LocalServerVLMCompilerBackend

    argv, updates, metadata = build_qwen_launch(
        assets, python_executable=python, work_dir=work, port=port, mtp_enabled=mtp_enabled)
    if time.monotonic() >= deadline:
        raise QwenProfileError("Asset preparation exhausted the startup budget")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise QwenProfileError("Requested port is already occupied; no existing service was reused")
    env = offline_environment()
    env.update(updates)
    hardware = _hardware(python, env, deadline - time.monotonic())
    if time.monotonic() >= deadline:
        raise QwenProfileError("Hardware preflight exhausted the startup budget")
    proof_path = work / "startup-proof.json"
    # Invalidate this launcher's old receipt before a new launch attempt.
    if proof_path.exists() or proof_path.is_symlink():
        if proof_path.is_symlink() or not proof_path.is_file():
            raise QwenProfileError("Unexpected startup proof path")
        proof_path.unlink()
    log_path = work / "serve.log"
    if log_path.is_symlink():
        raise QwenProfileError("Server log must not be a symlink")
    with log_path.open("ab", buffering=0) as log:
        process = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    backend = LocalServerVLMCompilerBackend(metadata["endpoint"], model=assets.served_model, timeout=2)
    try:
        ready = False
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise QwenProfileError(f"SGLang exited before readiness; inspect {log_path}")
            try:
                backend.get_local("/health")
                ready = True
                break
            except (OSError, ValueError, RuntimeError):
                time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
        if not ready:
            raise QwenProfileError(f"SGLang did not become healthy within the startup budget; inspect {log_path}")
        models = json.loads(backend.get_local("/v1/models"))
        ids = [m.get("id") for m in models.get("data", [])]
        if ids != [assets.served_model]:
            raise QwenProfileError("Healthy service did not expose the pinned served-model alias")
        info = json.loads(backend.get_local("/get_server_info"))
        model_info = json.loads(backend.get_local("/get_model_info"))
        observed = verify_live_server_info(info, assets, metadata, model_info=model_info)
        identity = process_identity(process.pid, expected_env=updates)
        if identity["cmdline"] != argv:
            raise QwenProfileError("Started process command line differs from the verified recipe")
        elapsed = time.monotonic() - started
        if time.monotonic() >= deadline:
            raise QwenProfileError("Readiness checks exceeded the total startup budget")
        proof = {
            "schema_version": PROOF_SCHEMA, "status": "ready", "profile_id": assets.verified_metadata["profile_id"],
            "asset_manifest_sha256": assets.manifest_sha256, "model_id": assets.model_id,
            "served_model": assets.served_model, "endpoint": metadata["endpoint"],
            "launch": metadata, "process": identity, "hardware": hardware,
            "observed_model_ids": ids, "observed_server_identity": observed,
            "startup_elapsed_s": elapsed, "created_unix_s": time.time(),
        }
        _atomic_json(proof_path, proof)
        return {
            "status": "ready", "proof": str(proof_path), "pid": process.pid,
            "endpoint": metadata["endpoint"], "served_model": assets.served_model,
            "asset_manifest_sha256": assets.manifest_sha256,
            "launch_fingerprint": metadata["launch_fingerprint"], "startup_elapsed_s": elapsed,
        }
    except BaseException:
        _stop_owned(process)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "prepare", "install", "launch"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True,
                        help="External, reviewed trust root; do not auto-read it from the asset directory")
    parser.add_argument("--readonly-snapshot", type=Path,
                        help="CPU-prepared proof for the same immutable weight mount; required for launch")
    parser.add_argument("--readonly-snapshot-sha256",
                        help="Independently pinned SHA256 of the readonly snapshot")
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--no-mtp", action="store_true",
                        help="Diagnostic MTP-off control; production frozen C0 routes require NEXTN")
    parser.add_argument("--startup-budget-s", type=float, default=840,
                        help="Total time from CLI entry, including required verification/install (max 900)")
    args = parser.parse_args(argv)
    started = time.monotonic()
    if not 0 < args.startup_budget_s <= 900:
        parser.error("--startup-budget-s must be within (0, 900]")
    if args.command != "verify" and args.work_dir is None:
        parser.error("--work-dir is required for prepare/install/launch")
    if (args.readonly_snapshot is None) != (args.readonly_snapshot_sha256 is None):
        parser.error("--readonly-snapshot and --readonly-snapshot-sha256 must be provided together")
    if args.command == "launch" and args.readonly_snapshot is None:
        parser.error("launch requires a CPU-prepared readonly snapshot; full weight hashing is forbidden at GPU startup")
    try:
        verification_options = ({"readonly_snapshot_path": args.readonly_snapshot,
                                 "readonly_snapshot_sha256": args.readonly_snapshot_sha256}
                                if args.readonly_snapshot is not None else {})
        assets = verify_qwen_manifest(args.manifest, args.expected_manifest_sha256, **verification_options)
        result = {"status": "assets_verified", **assets.verified_metadata}
        if args.command != "verify":
            work = args.work_dir.absolute()
            work.mkdir(parents=True, exist_ok=True)
            # An output directory must not overlap immutable source assets.
            for root in (assets.model_dir, assets.draft_dir, assets.wheelhouse_dir):
                if work.resolve().is_relative_to(root) or root.is_relative_to(work.resolve()):
                    raise QwenProfileError("Work directory overlaps a pinned asset directory")
            result["draft_view"] = str(prepare_draft_view(assets, work))
            if args.command in {"install", "launch"}:
                remaining = args.startup_budget_s - (time.monotonic() - started)
                python = install_qwen_runtime(assets, work, timeout_s=remaining)
                result.update(status="runtime_installed", python=str(python))
                if args.command == "launch":
                    result = launch(assets, work, python, port=args.port, mtp_enabled=not args.no_mtp,
                                    deadline=started + args.startup_budget_s, started=started)
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (QwenProfileError, OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
