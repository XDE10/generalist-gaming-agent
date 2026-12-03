"""Load one verified submission ZIP the way Kaggle does, and refuse silent evals.

`load_agent_from_zip` extracts a fingerprinted bundle, imports `agent.py:Agent`
with the same module name and path rules as `gga_inference_server._load_agent`,
and checks that `step(obs, tools)` really accepts two positional arguments.
That is the permanent guard against the Wave 13.0 harness error
`TypeError: Agent.step() takes 2 positional arguments but 3 were given`.

The returned run identity records the commit, ZIP, runtime file count, requested
versus effective mode, fallback, compiler backend, every `GGC_*` / `CHIMERA_*`
flag, the interpreter, and step faults. `fail_fast=True` or `GGC_EVAL_FAIL_FAST=1`
aborts when the effective mode is not the requested mode, and on the first step
fault, so a fallback or an observe-only run cannot be scored as a real baseline.

`audit_eval_run_artifact` marks a wild or forge JSON artifact invalid when any
nested record has `status == "agent_error"`, `agent_errors > 0`, or
`step_faults > 0`. Invalid artifacts stay out of baseline tables.
"""
from __future__ import annotations

import atexit
import argparse
import gzip
import hashlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_NAME = "submission_manifest.json"
BUNDLE_FORMAT = "ggc_submission_bundle_v1"
# Same constants as data/kaggle_evaluation/gga/gga_inference_server.py.
AGENT_FILE_NAME = "agent.py"
AGENT_MODULE_NAME = "gga_submission_agent"
AGENT_CLASS_NAME = "Agent"
FAIL_FAST_ENV = "GGC_EVAL_FAIL_FAST"
_ENV_PREFIXES = ("GGC_", "CHIMERA_")
_AUDIT_COUNT_KEYS = ("agent_errors", "step_faults")


class EvalFailFastError(RuntimeError):
    """The eval asked for one mode or a clean step, and the run did not provide it."""

    def __init__(self, message: str, *, manifest: RunIdentityManifest | None = None) -> None:
        super().__init__(message)
        self.manifest = manifest


@dataclass
class RunIdentityManifest:
    """Identity required before a real-game result can enter a comparison table."""

    git_commit: str
    zip_sha256: str
    runtime_files_count: int
    requested_mode: str
    effective_mode: str
    fallback_reason: str | None
    compiler_backend: str | None
    ggc_env_flags: dict[str, str]
    python_version: str
    step_faults: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoadedSubmission:
    """A live agent loaded from an isolated extract of one verified ZIP."""

    agent: Any
    manifest: RunIdentityManifest
    extract_dir: Path
    _scratch: tempfile.TemporaryDirectory[str] = field(repr=False)
    _sys_path: list[str] = field(repr=False)
    _closed: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        atexit.register(self.close)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.close)
        try:
            close = getattr(self.agent, "close", None)
            if callable(close):
                close()
        finally:
            sys.path[:] = self._sys_path
            self._scratch.cleanup()
            module = sys.modules.get(AGENT_MODULE_NAME)
            module_file = getattr(module, "__file__", None)
            if module_file and Path(module_file).resolve().is_relative_to(self.extract_dir):
                sys.modules.pop(AGENT_MODULE_NAME, None)

    def __enter__(self) -> LoadedSubmission:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def verify_step_signature(agent: Any) -> inspect.Signature:
    """Reject any `step` that cannot be called as `step(obs, tools)`.

    Wave 13.0 called the bound method with two arguments while the definition
    only accepted `self` plus one more parameter, so every decision raised
    `TypeError: Agent.step() takes 2 positional arguments but 3 were given`.
    """
    signature = inspect.signature(agent.step)
    parameters = tuple(signature.parameters.values())
    names = [parameter.name for parameter in parameters]
    positional = inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD
    if names != ["obs", "tools"] or any(parameter.kind not in positional for parameter in parameters):
        raise TypeError(
            "agent.step must accept exactly two positional arguments (obs, tools); "
            f"got {signature}. Refusing the W13.0 step TypeError."
        )
    signature.bind(object(), object())
    return signature


def _staging_root() -> Path:
    if os.name == "nt":
        root = Path("D:/Codex/Artifacts/ggc-unified-eval")
    else:
        root = Path(tempfile.gettempdir()) / "ggc-unified-eval"
    if root.resolve().is_relative_to(ROOT):
        root = Path(tempfile.gettempdir()) / "ggc-unified-eval-isolated"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True, timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = result.stdout.strip()
    return commit or "unknown"


def _environment_flags() -> dict[str, str]:
    return {key: value for key, value in sorted(os.environ.items()) if key.startswith(_ENV_PREFIXES)}


def _python_version() -> str:
    return sys.version.split()[0]


@contextmanager
def _overlay_env(overrides: Mapping[str, str] | None) -> Iterator[None]:
    if not overrides:
        yield
        return
    missing = object()
    saved: dict[str, Any] = {}
    try:
        for key, value in overrides.items():
            saved[key] = os.environ.get(key, missing)
            os.environ[str(key)] = str(value)
        yield
    finally:
        for key, previous in saved.items():
            if previous is missing:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous


def _zip_member_name(name: str) -> Path:
    if not name or name.endswith("/") or "\\" in name:
        raise ValueError(f"Illegal submission ZIP member: {name!r}")
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Illegal submission ZIP member: {name!r}")
    return relative


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    return ((info.external_attr >> 16) & 0o170000) == 0o120000


def _read_verified_zip(archive: zipfile.ZipFile) -> tuple[dict[str, Any], dict[str, bytes]]:
    payload: dict[str, bytes] = {}
    for info in archive.infolist():
        if info.is_dir():
            continue
        if _is_symlink(info):
            raise ValueError(f"Symlinks are not permitted in a submission ZIP: {info.filename}")
        name = _zip_member_name(info.filename).as_posix()
        if name in payload:
            raise ValueError(f"Duplicate submission ZIP member: {name}")
        payload[name] = archive.read(info)
    raw_manifest = payload.get(MANIFEST_NAME)
    if raw_manifest is None:
        raise ValueError(f"Verified submission ZIP is missing {MANIFEST_NAME}")
    try:
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"Verified submission ZIP has an unreadable {MANIFEST_NAME}") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != BUNDLE_FORMAT:
        raise ValueError("Verified submission ZIP manifest format is not a GGC submission bundle")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Verified submission ZIP manifest is missing file fingerprints")
    if AGENT_FILE_NAME not in files:
        raise ValueError("Verified submission ZIP manifest does not list agent.py")
    members = set(payload) - {MANIFEST_NAME}
    if members != set(files):
        missing = sorted(set(files) - members)
        extra = sorted(members - set(files))
        raise ValueError(f"ZIP members disagree with the manifest. Missing={missing}, extra={extra}")
    for name, record in files.items():
        data = payload[name]
        if (
            not isinstance(record, dict)
            or record.get("sha256") != _sha256(data)
            or record.get("size_bytes") != len(data)
        ):
            raise ValueError(f"Content hash mismatch for {name}")
    expected_bundle = manifest.get("bundle_sha256")
    actual_bundle = _sha256(_canonical_json(files))
    if expected_bundle != actual_bundle:
        raise ValueError("Bundle fingerprint disagrees with the manifest file map")
    file_count = manifest.get("file_count")
    if file_count is not None and file_count != len(files):
        raise ValueError("Manifest file_count disagrees with the file map")
    return manifest, payload


def _extract_verified_zip(zip_path: Path, extract_dir: Path) -> int:
    try:
        archive = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid or corrupt submission ZIP: {zip_path}") from exc
    with archive:
        _manifest, payload = _read_verified_zip(archive)
    extract_dir.mkdir(parents=True, exist_ok=True)
    root = extract_dir.resolve()
    for name, data in sorted(payload.items()):
        target = extract_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.resolve().is_relative_to(root):
            raise ValueError(f"Refusing to extract outside the isolated directory: {name}")
        target.write_bytes(data)
    return len(_manifest["files"])


def _load_agent_from_directory(submission_dir: Path) -> Any:
    """Match `gga_inference_server._load_agent` member for member."""
    agent_path = submission_dir / AGENT_FILE_NAME
    if not agent_path.exists():
        raise FileNotFoundError(f"Submission must contain {AGENT_FILE_NAME} at {submission_dir}")
    spec = importlib.util.spec_from_file_location(AGENT_MODULE_NAME, str(agent_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {agent_path}")
    submission_dir_str = str(submission_dir)
    if submission_dir_str not in sys.path:
        sys.path.insert(0, submission_dir_str)
    module = importlib.util.module_from_spec(spec)
    sys.modules[AGENT_MODULE_NAME] = module
    spec.loader.exec_module(module)
    if not hasattr(module, AGENT_CLASS_NAME):
        raise AttributeError(f"{AGENT_FILE_NAME} must define a class named '{AGENT_CLASS_NAME}'")
    entry = Path(module.__file__ or "").resolve()
    if entry != agent_path.resolve():
        raise RuntimeError("Agent entry was not loaded from the extracted submission ZIP")
    return getattr(module, AGENT_CLASS_NAME)()


def _read_step_faults(agent: Any) -> int:
    summary = getattr(agent, "telemetry_summary", None)
    if callable(summary):
        submission = summary().get("submission", {})
        if isinstance(submission, dict) and "step_faults" in submission:
            return int(submission["step_faults"])
    return int(getattr(agent, "_step_faults", 0))


def _build_manifest(
    agent: Any, *, zip_sha256: str, runtime_files_count: int, ggc_env_flags: dict[str, str],
) -> RunIdentityManifest:
    status = getattr(agent, "submission_status", None)
    if not isinstance(status, dict):
        raise RuntimeError("Loaded agent has no submission_status; refusing an unidentified run")
    required = ("requested_mode", "effective_mode", "fallback_reason", "compiler_backend")
    if any(key not in status for key in required):
        raise RuntimeError("Loaded agent submission_status is missing mode identity fields")
    return RunIdentityManifest(
        git_commit=_git_commit(),
        zip_sha256=zip_sha256,
        runtime_files_count=runtime_files_count,
        requested_mode=str(status["requested_mode"]),
        effective_mode=str(status["effective_mode"]),
        fallback_reason=None if status["fallback_reason"] is None else str(status["fallback_reason"]),
        compiler_backend=None if status["compiler_backend"] is None else str(status["compiler_backend"]),
        ggc_env_flags=dict(ggc_env_flags),
        python_version=_python_version(),
        step_faults=_read_step_faults(agent),
    )


def _arm_fail_fast(agent: Any, *, fail_fast: bool, env_overrides: Mapping[str, str] | None) -> bool:
    override = None if env_overrides is None else env_overrides.get(FAIL_FAST_ENV)
    if fail_fast or (isinstance(override, str) and override.strip() == "1"):
        agent._eval_fail_fast_forced = True
        return True
    if override is not None:
        agent._eval_fail_fast_forced = False
        return False
    if os.environ.get(FAIL_FAST_ENV, "0").strip() == "1":
        agent._eval_fail_fast_forced = True
        return True
    return False


def _install_step_fault_gate(agent: Any, manifest: RunIdentityManifest) -> None:
    """Raise as soon as a loaded agent records a step fault, even if it swallows it."""
    original = agent.step

    def step(obs: Any, tools: list[Any]) -> Any:
        faults = int(getattr(agent, "_step_faults", 0))
        if faults > 0:
            manifest.step_faults = faults
            raise EvalFailFastError(
                f"step_faults={faults} ({getattr(agent, '_last_step_fault', None)})",
                manifest=manifest,
            )
        try:
            action = original(obs, tools)
        except Exception:
            manifest.step_faults = int(getattr(agent, "_step_faults", 0))
            raise
        manifest.step_faults = int(getattr(agent, "_step_faults", 0))
        if manifest.step_faults > 0:
            raise EvalFailFastError(
                f"step_faults={manifest.step_faults} ({getattr(agent, '_last_step_fault', None)})",
                manifest=manifest,
            )
        return action

    agent.step = step


def load_agent_from_zip(
    zip_path: Path | str, *, env_overrides: Mapping[str, str] | None = None, fail_fast: bool = False,
) -> LoadedSubmission:
    """Extract one verified submission ZIP and load its `Agent` in an isolated directory."""
    archive_path = Path(zip_path).resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"Submission ZIP not found: {archive_path}")
    digest = _sha256(archive_path.read_bytes())
    scratch = tempfile.TemporaryDirectory(prefix="eval-", dir=_staging_root())
    saved_path = list(sys.path)
    agent = None
    transferred = False
    try:
        extract_dir = Path(scratch.name) / "working"
        runtime_files_count = _extract_verified_zip(archive_path, extract_dir)
        with _overlay_env(env_overrides):
            agent = _load_agent_from_directory(extract_dir)
            verify_step_signature(agent)
            flags = _environment_flags()
        manifest = _build_manifest(
            agent, zip_sha256=digest, runtime_files_count=runtime_files_count, ggc_env_flags=flags,
        )
        agent._run_identity = manifest
        if _arm_fail_fast(agent, fail_fast=fail_fast, env_overrides=env_overrides):
            _install_step_fault_gate(agent, manifest)
            if manifest.effective_mode != manifest.requested_mode:
                raise EvalFailFastError(
                    f"effective_mode {manifest.effective_mode!r} != requested_mode {manifest.requested_mode!r}"
                    + (f" ({manifest.fallback_reason})" if manifest.fallback_reason else ""),
                    manifest=manifest,
                )
            if manifest.step_faults > 0:
                raise EvalFailFastError(f"step_faults={manifest.step_faults}", manifest=manifest)
        loaded = LoadedSubmission(
            agent=agent, manifest=manifest, extract_dir=extract_dir, _scratch=scratch, _sys_path=saved_path,
        )
        transferred = True
        return loaded
    finally:
        if not transferred:
            if agent is not None:
                close = getattr(agent, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
            sys.path[:] = saved_path
            scratch.cleanup()


def _positive_count(value: Any) -> bool:
    if type(value) in (int, float):
        return value > 0
    if isinstance(value, (list, tuple)):
        return len(value) > 0
    return False


def _audit_reasons(node: Any, path: str, reasons: list[str]) -> None:
    if isinstance(node, dict):
        status = node.get("status")
        if status == "agent_error":
            where = f"{path}.status" if path else "status"
            reasons.append(f"{where} == 'agent_error'")
        for key in _AUDIT_COUNT_KEYS:
            if key in node and _positive_count(node[key]):
                where = f"{path}.{key}" if path else key
                reasons.append(f"{where}={node[key]}")
        for key, value in node.items():
            child = f"{path}.{key}" if path else str(key)
            _audit_reasons(value, child, reasons)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _audit_reasons(value, f"{path}[{index}]", reasons)


def _load_artifact_json(path: Path) -> Any:
    raw = path.read_bytes()
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8-sig"))


def audit_eval_run_artifact(json_path: Path | str) -> dict[str, Any]:
    """Flag a wild/forge artifact that must not be mixed into a baseline table.

    A run is invalid when any nested object has ``status == "agent_error"``,
    ``agent_errors > 0``, or ``step_faults > 0``. Clean Stage 2 reports, including
    ones whose per-run ``status`` is ``"ok"`` or whose counters are zero, stay valid.
    """
    path = Path(json_path)
    try:
        document = _load_artifact_json(path)
    except (OSError, EOFError, UnicodeError, ValueError, gzip.BadGzipFile) as exc:
        return {"valid": False, "invalid_reason": f"unreadable: {exc}"}
    reasons: list[str] = []
    _audit_reasons(document, "", reasons)
    if not reasons:
        return {"valid": True, "invalid_reason": None}
    shown = reasons[:8]
    if len(reasons) > len(shown):
        shown.append(f"(+{len(reasons) - len(shown)} more)")
    return {"valid": False, "invalid_reason": "; ".join(shown)}


def _emit_manifest(manifest: RunIdentityManifest | None) -> None:
    if manifest is not None:
        print(json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-zip", required=True, type=Path, help="Verified submission ZIP to load")
    parser.add_argument(
        "--expected-mode", required=True, choices=("rule", "shadow", "compiler"),
        help="Mode this eval claims to be running",
    )
    parser.add_argument(
        "--fail-fast", action="store_true",
        help="Also refuse when GGC_EVAL_FAIL_FAST would: mode fallback or an existing step fault",
    )
    args = parser.parse_args(argv)
    try:
        loaded = load_agent_from_zip(args.verify_zip, fail_fast=args.fail_fast)
    except EvalFailFastError as exc:
        _emit_manifest(exc.manifest)
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        manifest = loaded.manifest
        _emit_manifest(manifest)
        if manifest.effective_mode != args.expected_mode:
            print(
                f"error: effective_mode {manifest.effective_mode!r} != expected {args.expected_mode!r}"
                + (f" ({manifest.fallback_reason})" if manifest.fallback_reason else ""),
                file=sys.stderr,
            )
            return 1
        if manifest.step_faults > 0:
            print(f"error: step_faults={manifest.step_faults}", file=sys.stderr)
            return 1
        return 0
    finally:
        loaded.close()


if __name__ == "__main__":
    raise SystemExit(main())
