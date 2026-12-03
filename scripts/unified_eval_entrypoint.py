"""Verify and evaluate each submission ZIP in its own spawned interpreter.

The parent only hashes/extracts bytes and speaks a bounded JSON protocol. It
never imports bundle ``src`` modules or initializes CUDA. ``load_agent_from_zip``
keeps compatibility with interactive harnesses; ``run_bundle_evaluation`` runs
the complete multi-game arm inside that same worker with one Agent instance.
"""
from __future__ import annotations

import atexit
import base64
import builtins
import argparse
import gzip
import hashlib
import importlib.util
import inspect
import importlib.machinery
import json
import math
import os
import queue
import threading
import time
from types import SimpleNamespace, ModuleType
import subprocess
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, is_dataclass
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
    harness_commit: str | None = None
    bundle_source_commit: str | None = None
    bundle_sha256: str | None = None
    runtime_files_sha256: str | None = None
    model_revision: str | None = None
    processor_sha: str | None = None
    engine_binary_sha: str | None = None
    wheel_lock_sha: str | None = None
    route_config_sha: str | None = None
    flags: dict[str, str] = field(default_factory=dict)
    seed: int = 0
    cadence: int = 4
    worker_pid: int | None = None
    seed_evidence: str = "agent_rng_seeded; environment_seed_unverified"
    cadence_evidence: str = "declared; observation_cadence_unverified"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvalRunSpec:
    zip_path: Path | str
    # Optional trusted harness file:function, loaded only in the worker.
    # Signature: evaluator(agent, **evaluator_kwargs) -> JSON-compatible result.
    evaluator: str | None = None
    evaluator_kwargs: Mapping[str, Any] = field(default_factory=dict)
    episodes: tuple[tuple[Mapping[str, Any], ...], ...] = ()
    env_overrides: Mapping[str, str] = field(default_factory=dict)
    provenance: Mapping[str, str | None] = field(default_factory=dict)
    fail_fast: bool = True
    seed: int = 0
    cadence: int = 4
    timeout_s: float = 32400.0

    def __post_init__(self) -> None:
        if type(self.seed) is not int or type(self.cadence) is not int or self.cadence < 1:
            raise ValueError("Invalid evaluation seed or cadence")
        if not 0 < self.timeout_s <= 32400:
            raise ValueError("Evaluation timeout must be in (0, 32400] seconds")
        if self.evaluator is not None and self.episodes:
            raise ValueError("Choose one complete evaluator or explicit episodes")
        for name in ("seed", "cadence"):
            if name in self.evaluator_kwargs and self.evaluator_kwargs[name] != getattr(self, name):
                raise ValueError(f"Evaluator {name} disagrees with the run context")
        if "run_context" in self.evaluator_kwargs:
            raise ValueError("run_context is owned by EvalRunSpec")


@dataclass(frozen=True)
class EvalManifest:
    identity: RunIdentityManifest
    results: Any
    worker_pid: int
    evaluation_wall_s: float

    def to_dict(self) -> dict[str, Any]:
        result = _wire(self.results)
        # A full evaluator may return a promotion report (runs, resources,
        # comparison_unit). Preserve those fields and bind measured provenance.
        report = dict(result) if isinstance(result, dict) else {}
        identity = self.identity.to_dict()
        return {**report, **identity, "run_identity": identity, "results": result,
                "worker_pid": self.worker_pid, "evaluation_wall_s": self.evaluation_wall_s,
                "wall_clock_s": self.evaluation_wall_s}


@dataclass
class LoadedSubmission:
    """Live handle to one isolated process, never a bundle object in this process."""

    agent: Any
    manifest: RunIdentityManifest
    extract_dir: Path
    _scratch: tempfile.TemporaryDirectory[str] = field(repr=False)
    _process: Any = field(repr=False)
    _closed: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        atexit.register(self.close)

    @property
    def ready(self) -> bool:
        return not self._closed and self._process.process.poll() is None

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            atexit.unregister(self.close)
            try:
                self._process.close()
            finally:
                self._scratch.cleanup()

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
    if ((submission_dir / "src").is_dir() and not (submission_dir / "src" / "__init__.py").is_file()
            and "src" not in sys.modules):
        package = ModuleType("src")
        package.__path__ = [str(submission_dir / "src")]
        package.__package__ = "src"
        package.__spec__ = importlib.machinery.ModuleSpec("src", loader=None, is_package=True)
        sys.modules["src"] = package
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
        if getattr(agent, "_closed", False) is True:
            raise EvalFailFastError("Cannot evaluate a closed Agent", manifest=manifest)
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


_MAX_WIRE_BYTES = 128 * 1024 * 1024


def _wire(value: Any, *, remote_path: tuple[str, ...] | None = None) -> Any:
    """Plain JSON transport; never pickle/import the bundle's Python classes."""
    if type(value) is float and not math.isfinite(value):
        return {"__ggc_wire__": "float", "value": repr(value)}
    if value is None or type(value) in (bool, int, float, str):
        return value
    if type(value).__module__.split(".", 1)[0] == "numpy":
        if type(value).__name__ == "ndarray":
            if value.dtype.kind not in "biuf" or value.dtype.itemsize > 8 or value.ndim > 4:
                raise TypeError("Only bounded numeric arrays cross the evaluation boundary")
            return {"__ggc_wire__": "ndarray", "dtype": value.dtype.str, "shape": list(value.shape),
                    "data": base64.b64encode(value.tobytes(order="C")).decode("ascii")}
        return _wire(value.item())
    if isinstance(value, bytes):
        return {"__ggc_wire__": "bytes", "data": base64.b64encode(value).decode("ascii")}
    if isinstance(value, Mapping):
        return {str(key): _wire(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_wire(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return {"__ggc_wire__": "frozenset", "data": [_wire(item) for item in value]}
    if is_dataclass(value):
        return {"__ggc_wire__": "namespace", "data": {item.name: _wire(getattr(value, item.name))
                                                        for item in fields(value)}}
    if hasattr(value, "model_dump"):
        return {"__ggc_wire__": "namespace", "data": _wire(value.model_dump())}
    if isinstance(value, SimpleNamespace) or all(hasattr(value, key) for key in ("tool", "params", "meta")):
        fields = vars(value) if hasattr(value, "__dict__") else {key: getattr(value, key) for key in ("tool", "params", "meta")}
        return {"__ggc_wire__": "namespace", "data": _wire(fields)}
    if remote_path is not None:
        return {"__ggc_wire__": "method" if callable(value) else "remote", "path": list(remote_path)}
    raise TypeError(f"Unsupported evaluation transport type: {type(value).__name__}")


def _unwire(value: Any, client: Any = None) -> Any:
    if isinstance(value, list):
        return [_unwire(item, client) for item in value]
    if not isinstance(value, dict):
        return value
    tag = value.get("__ggc_wire__")
    if tag == "bytes":
        return base64.b64decode(value["data"], validate=True)
    if tag == "float":
        if value["value"] not in {"inf", "-inf", "nan"}:
            raise ValueError("Invalid nonfinite transport number")
        return float(value["value"])
    if tag == "frozenset":
        return frozenset(_unwire(item, client) for item in value["data"])
    if tag == "ndarray":
        import numpy as np
        dtype, shape = np.dtype(value["dtype"]), value["shape"]
        if (dtype.kind not in "biuf" or dtype.itemsize > 8 or len(shape) > 4
                or any(type(n) is not int or not 0 <= n <= 32768 for n in shape)):
            raise ValueError("Invalid numeric array transport")
        data = base64.b64decode(value["data"], validate=True)
        if math.prod(shape) * dtype.itemsize != len(data):
            raise ValueError("Numeric array payload size mismatch")
        return np.frombuffer(data, dtype=dtype).reshape(shape).copy()
    if tag == "namespace":
        return SimpleNamespace(**_unwire(value["data"], client))
    if tag in {"remote", "method"}:
        if client is None:
            raise ValueError("Remote references cannot be passed into a bundle")
        return _RemoteMethod(client, tuple(value["path"])) if tag == "method" else _RemoteObject(client, tuple(value["path"]))
    return {key: _unwire(item, client) for key, item in value.items()}


class _RemoteMethod:
    def __init__(self, client: Any, path: tuple[str, ...]) -> None:
        self._client, self._path = client, path

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._client.rpc("call", path=list(self._path), args=_wire(args), kwargs=_wire(kwargs))


class _RemoteObject:
    def __init__(self, client: Any, path: tuple[str, ...] = ()) -> None:
        self.__dict__["_client"], self.__dict__["_path"] = client, path

    def __getattr__(self, name: str) -> Any:
        return self._client.rpc("get", path=[*self._path, name])


class _AgentProxy(_RemoteObject):
    def step(self, obs: Any, tools: list[Any]) -> Any:
        return self._client.rpc("call", path=["step"], args=_wire([obs, tools]), kwargs={})

    def close(self) -> None:
        # Existing runners inspect bootstrap/metrics after closing the Agent.
        # Keep that read-only RPC surface alive until LoadedSubmission.close.
        if not self._client._closed:
            self._client.rpc("call", path=["close"], args=[], kwargs={})


class _SpawnClient:
    def __init__(self, config: dict[str, Any], *, cwd: Path, env: dict[str, str]) -> None:
        self.manifest: RunIdentityManifest | None = None
        self._deadline = config.get("deadline")
        self._closed = False
        self.close_error: BaseException | None = None
        self._lock = threading.Lock()
        self._responses: queue.Queue[Any] = queue.Queue(maxsize=2)
        self._stderr = (cwd.parent / "worker.stderr.log").open("wb")
        # A fresh interpreter is essential: multiprocessing fork inherits src
        # and CUDA, and spawn can re-import an arbitrary harness __main__.
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--worker-json"],
            cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
        )
        self._reader = threading.Thread(target=self._read, name="ggc-eval-response", daemon=True)
        self._reader.start()
        try:
            self.rpc("initialize", timeout=180.0, config=config)
        except BaseException:
            self.close()
            raise

    def _read(self) -> None:
        assert self.process.stdout is not None
        try:
            while True:
                line = self.process.stdout.readline(_MAX_WIRE_BYTES + 1)
                if not line:
                    self._responses.put(RuntimeError(f"Evaluation worker exited ({self.process.poll()})"))
                    return
                if len(line) > _MAX_WIRE_BYTES:
                    raise ValueError("Evaluation response exceeds transport bound")
                self._responses.put(json.loads(line))
        except BaseException as exc:
            self._responses.put(exc)

    def rpc(self, op: str, *, timeout: float = 120.0, **payload: Any) -> Any:
        with self._lock:
            if self._closed:
                raise RuntimeError("Evaluation worker is closed")
            if self._deadline is not None:
                timeout = min(timeout, self._deadline - time.monotonic())
                if timeout <= 0:
                    self.process.kill()
                    raise TimeoutError("Evaluation wall deadline expired")
            raw = json.dumps({"op": op, **payload}, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
            if len(raw) > _MAX_WIRE_BYTES:
                raise ValueError("Evaluation request exceeds transport bound")
            assert self.process.stdin is not None
            try:
                self.process.stdin.write(raw)
                self.process.stdin.flush()
                response = self._responses.get(timeout=timeout)
            except (BrokenPipeError, queue.Empty) as exc:
                self.process.kill()
                raise TimeoutError("Evaluation worker exited or exceeded its wall deadline") from exc
            if isinstance(response, BaseException):
                raise response
            if response.get("manifest") is not None:
                data = response["manifest"]
                if self.manifest is None:
                    self.manifest = RunIdentityManifest(**data)
                else:
                    self.manifest.__dict__.update(data)
            if not response.get("ok"):
                name, message = response.get("error_type"), response.get("error", "Evaluation failed")
                if name == "EvalFailFastError":
                    raise EvalFailFastError(message, manifest=self.manifest)
                error_type = getattr(builtins, str(name), RuntimeError)
                if not isinstance(error_type, type) or not issubclass(error_type, Exception):
                    error_type = RuntimeError
                raise error_type(message)
            return _unwire(response.get("value"), self)

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self.process.poll() is None:
                try:
                    self.rpc("close", timeout=6.0)
                    self.process.wait(timeout=2.0)
                except (Exception, KeyboardInterrupt) as exc:
                    self.close_error = exc
        finally:
            self._closed = True
            if self.process.poll() is None:
                self.process.terminate()
            try:
                self.process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2.0)
            for pipe in (self.process.stdin, self.process.stdout):
                if pipe is not None:
                    pipe.close()
            self._reader.join(timeout=1.0)
            self._stderr.close()


def _identity_provenance(agent: Any, config: Mapping[str, Any]) -> RunIdentityManifest:
    bundle = json.loads((Path(config["extract_dir"]) / MANIFEST_NAME).read_bytes())
    manifest = _build_manifest(agent, zip_sha256=config["zip_sha256"],
                               runtime_files_count=len(bundle["files"]), ggc_env_flags=_environment_flags())
    # The harness commit is not evidence of the ZIP's source commit.
    manifest.git_commit = manifest.harness_commit = config["harness_commit"]
    manifest.bundle_source_commit = bundle.get("source_commit") or bundle.get("bundle_source_commit")
    manifest.bundle_sha256 = config["zip_sha256"]
    manifest.runtime_files_sha256 = _sha256(_canonical_json(bundle["files"]))
    supplied = config.get("provenance", {})
    for field_name in ("model_revision", "processor_sha", "engine_binary_sha", "wheel_lock_sha", "route_config_sha"):
        setattr(manifest, field_name, supplied.get(field_name) or os.environ.get("GGC_" + field_name.upper()) or None)
    backend = getattr(getattr(agent, "_compiler", None), "_backend", None)
    worker = getattr(getattr(agent, "_compiler", None), "worker", None)
    backend = getattr(worker, "_backend", backend)
    manifest.route_config_sha = getattr(backend, "route_config_sha", None) or manifest.route_config_sha
    if not manifest.route_config_sha:
        route = os.environ.get("GGC_BACKEND_ROUTE_SPEC")
        if route:
            manifest.route_config_sha = _sha256(json.dumps(json.loads(route), sort_keys=True, separators=(",", ":")).encode())
    manifest.flags = dict(manifest.ggc_env_flags)
    manifest.seed, manifest.cadence = config.get("seed", 0), config.get("cadence", 4)
    manifest.worker_pid = os.getpid()
    return manifest


class _EvaluationAgentLease:
    """Borrow the one worker-owned Agent for harnesses that close per episode."""

    def __init__(self, agent: Any) -> None:
        object.__setattr__(self, "_agent", agent)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._agent, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._agent, name, value)

    def step(self, obs: Any, tools: list[Any]) -> Any:
        return self._agent.step(obs, tools)

    def close(self) -> None:
        # Returning a per-game lease cannot close/reload the model. The worker
        # finally block is the sole owner of the underlying Agent's lifetime.
        pass


def _evaluate_in_worker(agent: Any, payload: Mapping[str, Any]) -> Any:
    evaluator = payload.get("evaluator")
    if evaluator:
        filename, separator, symbol = str(evaluator).rpartition(":")
        if not separator or not Path(filename).is_absolute() or not symbol.isidentifier():
            raise ValueError("Evaluator must be an absolute trusted harness file:function")
        spec = importlib.util.spec_from_file_location("ggc_eval_harness", filename)
        if spec is None or spec.loader is None:
            raise ImportError("Cannot load evaluation harness")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        evaluator_fn = getattr(module, symbol)
        kwargs = _unwire(payload.get("evaluator_kwargs", {}))
        context = {"seed": agent._run_identity.seed, "cadence": agent._run_identity.cadence,
                   "seed_evidence": agent._run_identity.seed_evidence}
        signature = inspect.signature(evaluator_fn)
        if "run_context" in signature.parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()
        ):
            kwargs["run_context"] = context
        # Older harnesses read the same context from agent._run_identity. The
        # context seeds the agent RNG; the harness must seed its game engine.
        return evaluator_fn(_EvaluationAgentLease(agent), **kwargs)
    # One worker, one Agent, all episodes in order. Game boundaries are carried
    # by observations exactly as in the official runtime; no per-game reload.
    results = []
    for episode in payload.get("episodes", ()):
        actions = []
        for sample in episode:
            obs = _unwire(sample["obs"])
            if isinstance(obs, dict):
                obs = SimpleNamespace(**obs)
            info = getattr(obs, "info", None) or {}
            if "grid_frames" in info:
                if info["grid_frames"] != agent._run_identity.cadence:
                    raise ValueError("Observation cadence disagrees with EvalRunSpec")
                agent._run_identity.cadence_evidence = "explicit_observations_checked"
            actions.append(agent.step(obs, _unwire(sample.get("tools", []))))
        results.append(actions)
    return results


def _worker_main() -> int:
    transport_in, transport_out = sys.stdin.buffer, sys.stdout.buffer
    # Bundle/harness print statements are diagnostics, never protocol bytes.
    sys.stdout = sys.stderr
    agent = None
    manifest = None
    agent_closed = False

    def close_agent() -> None:
        nonlocal agent_closed
        if agent is not None and not agent_closed:
            agent_closed = True
            close = getattr(agent, "close", None)
            if callable(close):
                close()

    try:
        while True:
            line = transport_in.readline(_MAX_WIRE_BYTES + 1)
            if not line:
                break
            closing = False
            try:
                if len(line) > _MAX_WIRE_BYTES:
                    raise ValueError("Evaluation request exceeds transport bound")
                message = json.loads(line)
                op = message["op"]
                if op == "initialize":
                    if agent is not None:
                        raise RuntimeError("A worker owns exactly one bundle")
                    config = message["config"]
                    import random
                    random.seed(config.get("seed", 0))
                    for path in config.get("dependency_paths", ()):
                        if path not in sys.path:
                            sys.path.append(path)
                    try:
                        import numpy as np
                        np.random.seed(config.get("seed", 0) % (2 ** 32))
                    except ImportError:
                        pass
                    agent = _load_agent_from_directory(Path(config["extract_dir"]))
                    verify_step_signature(agent)
                    manifest = _identity_provenance(agent, config)
                    agent._run_identity = manifest
                    if _arm_fail_fast(agent, fail_fast=config["fail_fast"], env_overrides=None):
                        _install_step_fault_gate(agent, manifest)
                        if manifest.effective_mode != manifest.requested_mode or manifest.step_faults > 0:
                            raise EvalFailFastError(
                                f"effective_mode {manifest.effective_mode!r} != requested_mode {manifest.requested_mode!r}"
                                f" ({manifest.fallback_reason}); step_faults={manifest.step_faults}", manifest=manifest)
                    value = {"ready": True}
                elif op == "close":
                    closing = True
                    close_agent()
                    value = None
                elif agent is None:
                    raise RuntimeError("Evaluation worker is not initialized")
                elif op == "evaluate":
                    value = _evaluate_in_worker(agent, message)
                    if bool(config["fail_fast"]) or os.environ.get(FAIL_FAST_ENV) == "1":
                        reasons: list[str] = []
                        _audit_reasons(_wire(value), "results", reasons)
                        if reasons:
                            raise EvalFailFastError("Evaluation artifact failed: " + "; ".join(reasons[:8]), manifest=manifest)
                elif op in {"call", "get"}:
                    target = agent
                    path = tuple(message.get("path", ()))
                    if not path or any(not isinstance(part, str) or part.startswith("__") for part in path):
                        raise ValueError("Invalid agent attribute path")
                    for part in path:
                        target = getattr(target, part)
                    if op == "call" and path == ("close",):
                        if message.get("args") or message.get("kwargs"):
                            raise TypeError("Agent.close takes no arguments")
                        close_agent()
                        value = None
                    else:
                        value = target(*_unwire(message.get("args", [])), **_unwire(message.get("kwargs", {}))) if op == "call" else target
                    if op == "get":
                        value = _wire(value, remote_path=path)
                else:
                    raise ValueError("Unknown evaluation worker operation")
                if manifest is not None and agent is not None:
                    manifest.step_faults = _read_step_faults(agent)
                response = {"ok": True, "value": value if op == "get" else _wire(value),
                            "manifest": manifest.to_dict() if manifest is not None else None}
            except BaseException as exc:
                if manifest is not None and agent is not None:
                    manifest.step_faults = int(getattr(agent, "_step_faults", manifest.step_faults))
                response = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)[:2000],
                            "manifest": manifest.to_dict() if manifest is not None else None}
            raw = json.dumps(response, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
            if len(raw) > _MAX_WIRE_BYTES:
                raw = b'{"ok":false,"error_type":"ValueError","error":"Response exceeds transport bound"}\n'
            transport_out.write(raw)
            transport_out.flush()
            if closing:
                return 0
        return 0

    finally:
        close_agent()

def load_agent_from_zip(
    zip_path: Path | str, *, env_overrides: Mapping[str, str] | None = None, fail_fast: bool = False,
    provenance: Mapping[str, str | None] | None = None, seed: int = 0, cadence: int = 4,
    _deadline: float | None = None,
) -> LoadedSubmission:
    """Spawn a verified ZIP without importing its runtime into the parent."""
    archive_path = Path(zip_path).resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"Submission ZIP not found: {archive_path}")
    scratch = tempfile.TemporaryDirectory(prefix="eval-", dir=_staging_root())
    client = None
    try:
        extract_dir = Path(scratch.name) / "working"
        _extract_verified_zip(archive_path, extract_dir)
        env = dict(os.environ)
        env.update({str(key): str(value) for key, value in (env_overrides or {}).items()})
        if fail_fast:
            env[FAIL_FAST_ENV] = "1"
        dependency_paths = []
        for value in sys.path:
            if not value:
                continue
            path = Path(value).resolve()
            if path.is_relative_to(ROOT) and not (path / "gga" / "protocol.py").is_file():
                continue
            dependency_paths.append(str(path))
        config = {"extract_dir": str(extract_dir), "zip_sha256": _sha256(archive_path.read_bytes()),
                  "harness_commit": _git_commit(), "dependency_paths": dependency_paths,
                  "fail_fast": bool(fail_fast), "provenance": dict(provenance or {}),
                  "seed": seed, "cadence": cadence, "deadline": _deadline}
        client = _SpawnClient(config, cwd=extract_dir, env=env)
        assert client.manifest is not None
        return LoadedSubmission(_AgentProxy(client), client.manifest, extract_dir, scratch, client)
    except BaseException:
        if client is not None:
            client.close()
        scratch.cleanup()
        raise


def run_bundle_evaluation(spec: EvalRunSpec) -> EvalManifest:
    """Run a complete multi-game experiment arm in one spawned process."""
    started = time.monotonic()
    deadline = started + spec.timeout_s
    with load_agent_from_zip(spec.zip_path, env_overrides=spec.env_overrides, fail_fast=spec.fail_fast,
                             provenance=spec.provenance, seed=spec.seed, cadence=spec.cadence,
                             _deadline=deadline) as loaded:
        result = loaded._process.rpc("evaluate", timeout=max(0.001, deadline - time.monotonic()),
                                     evaluator=spec.evaluator, evaluator_kwargs=_wire(spec.evaluator_kwargs),
                                     episodes=_wire(spec.episodes))
        identity = loaded.manifest
        # A Windows venv executable can launch a separate interpreter process.
        pid = identity.worker_pid
        if pid is None:
            raise RuntimeError("Evaluation worker did not report its PID")
    # Include cold start, all games, and worker teardown in the measured wall.
    elapsed = time.monotonic() - started
    if elapsed > spec.timeout_s:
        raise TimeoutError("Evaluation including worker teardown exceeded its wall deadline")
    if loaded._process.close_error is not None:
        raise EvalFailFastError("Evaluation worker teardown failed: " + str(loaded._process.close_error),
                                manifest=identity)
    return EvalManifest(identity, result, pid, elapsed)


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
    if sys.argv[1:] == ["--worker-json"]:
        raise SystemExit(_worker_main())
    raise SystemExit(main())
