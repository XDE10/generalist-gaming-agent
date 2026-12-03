"""Offline OpenAI-compatible compiler transport and Blackwell launch recipes."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from http.client import HTTPConnection, HTTPResponse
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit

from .compiler import MAX_OUTPUT_TOKENS, BackendOutput, _visual_inputs, compiler_messages
from .contracts import CompileRequest


@dataclass(frozen=True)
class ChallengerRoute:
    model: str
    engine: str
    engine_version: str
    quantization: str
    kv_dtype: str
    speculative_method: str
    draft_tokens: int
    draft_model: str | None = None
    container: str | None = None


CHALLENGER_ROUTES = MappingProxyType({
    "gemma4_bf16_mtp": ChallengerRoute(
        "google/gemma-4-26B-A4B-it", "vllm", "0.34.0", "bf16", "auto", "mtp", 1,
        draft_model="google/gemma-4-26B-A4B-it-assistant",
    ),
    "inkling2_mini_dspark": ChallengerRoute(
        "thinkingmachines/Inkling-2-Mini", "vllm", "0.34.0rc1.dev1235+gf2f9edcac",
        "native NVFP4/MXFP8", "auto", "dspark", 7,
    ),
    "qwen38_27b_fp8_dflash2": ChallengerRoute(
        "Qwen/Qwen3.8-27B-FP8", "sglang", "Penny Royal 3.1.7 (SM120)", "fp8", "fp8_e4m3", "dflash", 7,
        draft_model="incoai/Qwen3.8-27B-DFlash2",
    ),
    "qwen38_flash_next_fp4": ChallengerRoute(
        "nvidia/Qwen3.8-Flash-Next-FP4-Local", "vllm", "release-10152026",
        "NVFP4 QAD (modelopt_mixed)", "fp8", "mtp", 3,
        container="ghcr.io/local-inference-lab/vllm:release-10152026",
    ),
})

_OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "DO_NOT_TRACK": "1",
}
_JPEG_QUALITY = 90
_MAX_IMAGES = 3
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_LOCAL_AUTHORITY = re.compile(r"(localhost|127\.0\.0\.1|\[::1\])(?::([0-9]{1,5}))?", re.ASCII | re.IGNORECASE)
_LOCAL_GET_PATHS = frozenset({"/health", "/version", "/metrics", "/v1/models", "/get_server_info", "/server_info",
                              "/get_model_info", "/model_info"})


def _loopback_address(endpoint: str) -> tuple[str, int]:
    if not isinstance(endpoint, str) or any(ord(char) <= 32 or ord(char) == 127 for char in endpoint):
        raise ValueError("Expected a local HTTP endpoint")
    parsed = urlsplit(endpoint)
    authority = _LOCAL_AUTHORITY.fullmatch(parsed.netloc)
    if (
        parsed.scheme != "http" or not authority or parsed.path not in {"", "/", "/v1", "/v1/"}
        or "?" in endpoint or "#" in endpoint
    ):
        raise ValueError("Endpoint must use HTTP and an exact loopback host (127.0.0.1, localhost or ::1)")
    port = int(authority[2]) if authority[2] else 80
    if not 1 <= port <= 65535:
        raise ValueError("Invalid local HTTP port")
    # Resolve localhost ourselves. DNS and the system hosts file cannot change the peer.
    host = "::1" if authority[1] == "[::1]" else "127.0.0.1"
    return host, port


def validate_loopback_endpoint(endpoint: str) -> str:
    """Validate a loopback origin (or its /v1 base) and return its numeric origin."""
    host, port = _loopback_address(endpoint)
    authority = f"[{host}]:{port}" if host == "::1" else f"{host}:{port}"
    return urlunsplit(("http", authority, "", "", ""))


def _freeze_route_value(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_route_value(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_route_value(item) for item in value)
    return value


@dataclass(frozen=True)
class BackendRouteSpec:
    """One local transport contract shared by submission and the evaluation matrix."""

    endpoint: str
    model: str | None = None
    three_shot: bool = True
    policy_v2: bool = True
    stream: bool = True
    timeout: float = 60.0
    max_output_tokens: int = MAX_OUTPUT_TOKENS
    engine_metadata: Mapping[str, Any] = field(default_factory=dict)
    chat_template_kwargs: Mapping[str, Any] = field(default_factory=dict)
    profile_id: str | None = None
    asset_manifest: str | None = None
    asset_manifest_sha256: str | None = None
    runtime_proof: str | None = None
    readonly_snapshot: str | None = None
    readonly_snapshot_sha256: str | None = None
    strict_model_identity: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "endpoint", validate_loopback_endpoint(self.endpoint))
        if self.model is not None and (not isinstance(self.model, str) or not self.model.strip()):
            raise ValueError("model must be a nonempty explicit server alias")
        if type(self.timeout) not in (int, float) or not 0 < self.timeout < math.inf:
            raise ValueError("timeout must be positive and finite")
        if type(self.max_output_tokens) is not int or self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        if any(type(x) is not bool for x in (self.three_shot, self.policy_v2, self.stream, self.strict_model_identity)):
            raise ValueError("route switches must be boolean")
        profile_fields = (self.asset_manifest, self.asset_manifest_sha256, self.runtime_proof)
        if (self.readonly_snapshot is None) != (self.readonly_snapshot_sha256 is None):
            raise ValueError("Readonly snapshot path and SHA256 must be provided together")
        if self.readonly_snapshot is not None:
            if (not isinstance(self.readonly_snapshot, str) or not Path(self.readonly_snapshot).is_absolute()
                    or not isinstance(self.readonly_snapshot_sha256, str)
                    or re.fullmatch(r"[0-9a-f]{64}", self.readonly_snapshot_sha256) is None):
                raise ValueError("Readonly snapshot requires an absolute local path and pinned SHA256")
        if self.profile_id is None:
            if any(value is not None for value in profile_fields) or self.readonly_snapshot is not None:
                raise ValueError("Asset attestation requires an explicit runtime profile")
        else:
            from .qwen_profile import PROFILE_ID

            if self.profile_id != PROFILE_ID:
                raise ValueError("Unsupported local server profile")
            if any(not isinstance(value, str) or not value.strip() for value in profile_fields):
                raise ValueError("Qwen profile requires pinned assets and a live runtime proof")
            if not re.fullmatch(r"[0-9a-f]{64}", self.asset_manifest_sha256):
                raise ValueError("Expected a SHA256 trust root for the asset manifest")
            if any(not Path(value).is_absolute() for value in (self.asset_manifest, self.runtime_proof)):
                raise ValueError("Profile manifests and proof must use absolute local paths")
            if (not self.model or not self.strict_model_identity or not self.three_shot or not self.policy_v2
                    or self.max_output_tokens != MAX_OUTPUT_TOKENS
                    or dict(self.chat_template_kwargs) != {"enable_thinking": False}):
                raise ValueError("Qwen C0 requires the frozen production policy prompt and nonthinking greedy output")
        for name in ("engine_metadata", "chat_template_kwargs"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise ValueError(f"{name} must be an object")
            copied = json.loads(json.dumps(dict(value), allow_nan=False))
            object.__setattr__(self, name, _freeze_route_value(copied))

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> "BackendRouteSpec":
        raw = environ.get("GGC_BACKEND_ROUTE_SPEC", "").strip()
        if raw:
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError("GGC_BACKEND_ROUTE_SPEC must be an object")
            if set(value) - set(cls.__dataclass_fields__):
                raise ValueError("Unknown backend route fields")
            required = {"endpoint", "model", "three_shot", "policy_v2", "stream", "timeout",
                        "max_output_tokens", "engine_metadata", "chat_template_kwargs"}
            if required - set(value) or not isinstance(value.get("model"), str) or not value["model"].strip():
                raise ValueError("Frozen backend route requires all explicit configuration fields and model alias")
            spec = cls(**value)
            endpoint = environ.get("GGC_VLM_ENDPOINT", "").strip()
            if endpoint and validate_loopback_endpoint(endpoint) != spec.endpoint:
                raise ValueError("Environment endpoint disagrees with route spec")
            model = environ.get("GGC_VLM_MODEL", "").strip()
            if model and model != spec.model:
                raise ValueError("Environment model disagrees with route spec")
            policy = environ.get("GGC_VLM_POLICY_V2")
            if policy is not None and (policy not in {"0", "1"} or (policy == "1") != spec.policy_v2):
                raise ValueError("Environment policy schema disagrees with route spec")
            for env_name, field_name in (("GGC_VLM_PROFILE", "profile_id"),
                                         ("GGC_QWEN_MANIFEST", "asset_manifest"),
                                         ("GGC_QWEN_MANIFEST_SHA256", "asset_manifest_sha256"),
                                         ("GGC_QWEN_RUNTIME_PROOF", "runtime_proof"),
                                         ("GGC_QWEN_READONLY_SNAPSHOT", "readonly_snapshot"),
                                         ("GGC_QWEN_READONLY_SNAPSHOT_SHA256", "readonly_snapshot_sha256")):
                if env_name in environ and environ[env_name].strip() != getattr(spec, field_name):
                    raise ValueError(f"Environment {env_name} disagrees with route spec")
            return spec
        metadata = json.loads(environ.get("GGC_ENGINE_METADATA", "{}"))
        template = json.loads(environ.get("GGC_CHAT_TEMPLATE_KWARGS", "{}"))
        profile = environ.get("GGC_VLM_PROFILE", "").strip() or None
        if profile is not None and "GGC_CHAT_TEMPLATE_KWARGS" not in environ:
            template = {"enable_thinking": False}
        return cls(environ.get("GGC_VLM_ENDPOINT", ""),
                   model=environ.get("GGC_VLM_MODEL", "").strip() or None,
                   three_shot=True, policy_v2=environ.get("GGC_VLM_POLICY_V2", "1") != "0",
                   engine_metadata=metadata, chat_template_kwargs=template,
                   profile_id=profile,
                   asset_manifest=environ.get("GGC_QWEN_MANIFEST", "").strip() or None,
                   asset_manifest_sha256=environ.get("GGC_QWEN_MANIFEST_SHA256", "").strip() or None,
                   runtime_proof=environ.get("GGC_QWEN_RUNTIME_PROOF", "").strip() or None,
                   readonly_snapshot=environ.get("GGC_QWEN_READONLY_SNAPSHOT", "").strip() or None,
                   readonly_snapshot_sha256=environ.get("GGC_QWEN_READONLY_SNAPSHOT_SHA256", "").strip() or None,
                   strict_model_identity=profile is not None)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps({name: getattr(self, name) for name in self.__dataclass_fields__
                                      if getattr(self, name) is not None},
                                     default=lambda item: dict(item), allow_nan=False))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()

    def submission_environment(self) -> dict[str, str]:
        return {"GGC_VLM_ENGINE": "vllm", "GGC_VLM_ENDPOINT": self.endpoint,
                "GGC_BACKEND_ROUTE_SPEC": json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")),
                "GGC_EVAL_FAIL_FAST": "1", "CHIMERA_MODE": "compiler"}

    def build(self, *, require_ready: bool = True) -> "LocalServerVLMCompilerBackend":
        options = self.to_dict()
        for key in ("profile_id", "asset_manifest", "asset_manifest_sha256", "runtime_proof",
                    "readonly_snapshot", "readonly_snapshot_sha256"):
            options.pop(key, None)
        runtime_profile = {}
        assets = proof = None
        if self.profile_id is not None:
            from .qwen_profile import verify_qwen_manifest, verify_runtime_proof

            verification_options = ({"readonly_snapshot_path": self.readonly_snapshot,
                                     "readonly_snapshot_sha256": self.readonly_snapshot_sha256}
                                    if self.readonly_snapshot is not None else {})
            assets = verify_qwen_manifest(self.asset_manifest, self.asset_manifest_sha256, **verification_options)
            proof = verify_runtime_proof(self.runtime_proof, assets, endpoint=self.endpoint, served_model=self.model)
            if proof.get("effective", {}).get("speculative_algorithm") != "NEXTN":
                raise ValueError("Frozen Qwen C0 requires the verified NEXTN/MTP path")
            options["engine_metadata"] = {**options["engine_metadata"], **assets.verified_metadata}
            runtime_profile = {
                **assets.verified_metadata, "profile_id": self.profile_id, "served_model": self.model,
                "asset_manifest_sha256": self.asset_manifest_sha256, "route_config_sha": self.sha256,
                "effective": proof["effective"], "runtime_proof_sha256": proof["runtime_proof_sha256"],
                "launch_fingerprint": proof["launch_fingerprint"],
            }
        backend = LocalServerVLMCompilerBackend(**options)
        backend.route_config_sha = self.sha256
        backend.runtime_profile = runtime_profile
        if require_ready:
            backend.ensure_ready()
            if assets is not None:
                from .qwen_profile import verify_live_server_info

                live = json.loads(backend.get_local("/get_server_info"))
                model_info = json.loads(backend.get_local("/get_model_info"))
                verify_live_server_info(live, assets, proof, model_info=model_info)
        return backend


def _local_model_path(value: str | Path) -> Path:
    raw = str(value)
    if not raw or "://" in raw or raw.startswith(("//", "\\\\")):
        raise ValueError("Expected a local model directory")
    path = Path(raw).resolve()
    if str(path).startswith(("//", "\\\\")):
        raise ValueError("Expected a local model directory")
    return path


def _snapshot_revision(path: Path) -> str | None:
    if path.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", path.name):
        return path.name
    return None


def _processor_manifest(model: Path) -> dict[str, Any]:
    files = (
        "config.json", "generation_config.json", "processor_config.json", "preprocessor_config.json",
        "image_processor_config.json", "video_preprocessor_config.json", "tokenizer_config.json",
        "tokenizer.json", "tokenizer.model", "chat_template.jinja",
    )
    return {
        "path": str(model),
        "sha256": {
            name: hashlib.sha256((model / name).read_bytes()).hexdigest()
            for name in files if (model / name).is_file()
        },
    }


def build_launch_command(
    route_id: str, model_dir: str | Path, *, draft_dir: str | Path | None = None,
    mtp_enabled: bool = True, port: int = 8000, max_model_len: int = 8192,
) -> tuple[list[str], dict[str, Any]]:
    """Plan a single-GPU launch using staged weights and the returned offline env.

    mtp_enabled toggles MTP routes only. DSpark and DFlash2 are fixed challengers.
    Weight revisions are taken from snapshot directory names when available.
    """
    try:
        route = CHALLENGER_ROUTES[route_id]
    except KeyError as exc:
        raise ValueError(f"Unknown challenger route {route_id!r}") from exc
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("port must be in 1..65535")
    if type(max_model_len) is not int or max_model_len < 1:
        raise ValueError("max_model_len must be a positive integer")
    model = _local_model_path(model_dir)
    revision = _snapshot_revision(model)
    speculate = mtp_enabled or route.speculative_method != "mtp"
    draft = None
    if speculate and route.draft_model is not None:
        if draft_dir is None:
            raise ValueError(f"{route_id} requires the local draft snapshot in draft_dir")
        draft = _local_model_path(draft_dir)
    env = dict(_OFFLINE_ENV)
    binding = ["--host", "127.0.0.1", "--port", str(port), "--served-model-name", route.model]
    media_limit = '{"image":3,"video":0,"audio":0}'
    spec = None
    if speculate:
        spec = {"method": route.speculative_method, "num_speculative_tokens": route.draft_tokens}
        if draft is not None:
            spec["model"] = str(draft)
        if route.speculative_method == "dspark":
            spec["draft_sample_method"] = "probabilistic"

    template_kwargs = {}
    if route.engine == "sglang":
        # HiCache is opt-in. Leave both host KV and disk prefix caches disabled.
        argv = [
            sys.executable, "-m", "sglang.launch_server", "--model-path", str(model), *binding,
            "--tp", "1", "--context-length", str(max_model_len), "--dtype", "bfloat16",
            "--kv-cache-dtype", route.kv_dtype, "--max-running-requests", "1", "--mem-fraction-static", "0.92",
            "--page-size", "64", "--attention-backend", "flashinfer", "--decode-attention-backend", "trtllm_mha",
            "--enable-metrics", "--reasoning-parser", "qwen3", "--limit-mm-data-per-request", media_limit,
            "--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", str(draft),
            "--speculative-num-draft-tokens", str(route.draft_tokens + 1),
            "--speculative-draft-model-quantization", "unquant", "--speculative-draft-window-size", "2048",
            "--speculative-attention-mode", "decode", "--speculative-draft-attention-backend", "flashinfer",
            "--speculative-draft-kv-cache-dtype", route.kv_dtype,
        ]
        template_kwargs = {"enable_thinking": False}
    else:
        # HF snapshots link to a sibling blobs directory. Keep those links valid in Docker.
        mount = model.parent.parent if revision else model
        container_model = f"/models/target/snapshots/{revision}" if revision else "/models/target"
        argv = [
            "vllm", "serve", container_model if route.container else str(model), *binding,
            "--tensor-parallel-size", "1", "--dtype", "bfloat16", "--kv-cache-dtype", route.kv_dtype,
            "--max-model-len", str(max_model_len), "--max-num-seqs", "1",
            "--gpu-memory-utilization", "0.975" if route.container else "0.85",
            "--limit-mm-per-prompt", media_limit, "--generation-config", "vllm",
        ]
        if route.container:
            # NVIDIA's SM120 PLE and b12x recipe, with the short benchmark context and C=1.
            env.update({
                "CUTE_DSL_ARCH": "sm_120a",
                "CUDA_MODULE_LOADING": "LAZY",
                "INSTANTTENSOR_BACKEND": "BUFFERED",
                "SAFETENSORS_FAST_GPU": "1",
                "VLLM_B12X_MOE_FP4_FORCE_A16": "1",
                "VLLM_DISABLED_KERNELS": "MarlinFP8ScaledMMLinearKernel",
                "VLLM_GDN_SPEC_DECODE_METADATA_FASTPATH": "1",
                "VLLM_MTP_NVFP4_LM_HEAD": "1",
                "VLLM_MXFP8_LM_HEAD": "0",
                "VLLM_PLE_CPU_OFFLOAD": "1",
                "VLLM_QWEN3_8_FLASH_NEXT_MTP_COMPACT": "1",
                "VLLM_SSM_CONV_STATE_LAYOUT": "DS",
                "VLLM_USE_FASTOKENS": "1",
                "VLLM_USE_V2_MODEL_RUNNER": "1",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            })
            argv += [
                "--async-scheduling", "--block-size", "64", "--enable-chunked-prefill", "--enable-prefix-caching",
                "--compilation-config", '{"cudagraph_mode":"FULL_AND_PIECEWISE","custom_ops":["all"]}',
                "--no-enable-flashinfer-autotune", "--gdn-decode-kernel", "b12x", "--no-language-model-only",
                "--linear-backend", "b12x", "--load-format", "instanttensor", "--mamba-cache-mode", "align",
                "--mm-encoder-tp-mode", "data", "--mm-processor-cache-gb", "0",
                "--moe-backend", "b12x", "--quantization", "modelopt_mixed", "--reasoning-parser", "qwen3",
            ]
            if spec is not None:
                spec.update(draft_sample_method="probabilistic", rejection_sample_method="standard", moe_backend="b12x")
            template_kwargs = {"enable_thinking": False}
        else:
            parser = "inkling" if route.speculative_method == "dspark" else "gemma4"
            # Keep these instrumentation flags identical in both Gemma arms.
            argv += ["--reasoning-parser", parser, "--enable-per-request-metrics", "--per-request-spec-decode-metrics", "summary"]
        if spec is not None:
            argv += ["--speculative-config", json.dumps(spec, separators=(",", ":"))]
        if route.container:
            argv = [
                "docker", "run", "--rm", "--pull=never", "--init", "--gpus", "device=0",
                "--network", "host", "--ipc", "host", "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
                "--volume", f"{mount}:/models/target:ro", "--entrypoint", "vllm",
                *(arg for key, value in env.items() for arg in ("--env", f"{key}={value}")),
                route.container, *argv[1:],
            ]

    manifest = {
        "route_id": route_id, "model": route.model, "model_dir": str(model),
        "weights_revision": revision, "processor": _processor_manifest(model),
        "quantization": route.quantization, "engine": route.engine, "engine_version": route.engine_version,
        "container": route.container, "kv_dtype": route.kv_dtype,
        "mtp_enabled": speculate and route.speculative_method == "mtp",
        "speculative_config": spec,
        "draft_model": (route.draft_model or route.model) if spec else None,
        "draft_dir": str(draft) if draft is not None else None,
        "draft_weights_revision": _snapshot_revision(draft or model) if spec else None,
        "input_config": {
            "max_model_len": max_model_len, "max_images": _MAX_IMAGES, "image_format": "jpeg",
            "jpeg_quality": _JPEG_QUALITY, "full_frame_max_side": 640, "crop_max_side": 448,
            "chat_template_kwargs": template_kwargs,
        },
        "output_config": {"stream": True, "temperature": 0, "top_p": 1, "max_tokens": MAX_OUTPUT_TOKENS},
        "env": env,
    }
    if route.engine == "sglang":
        manifest.update(
            host_kv_cache_gib=0,
            host_kv_warning="HiCache is disabled; size host RAM for weight loading and draft runtime separately.",
            draft_kv_dtype=route.kv_dtype,
        )
    if route.container:
        manifest["ple_offload"] = "cpu"
    return argv, manifest


class LocalServerHTTPError(RuntimeError):
    def __init__(self, status: int, *, stream_unsupported: bool = False) -> None:
        super().__init__(f"Local model server returned HTTP {status}")
        self.status = status
        self.stream_unsupported = stream_unsupported


class LocalServerContractError(RuntimeError):
    """A completed response violates the frozen experiment, even if other calls work."""

    def __init__(self, code: str) -> None:
        self.error_code = code
        super().__init__(code)


def _read_response(response: HTTPResponse) -> bytes:
    body = response.read(_MAX_RESPONSE_BYTES + 1)
    if len(body) > _MAX_RESPONSE_BYTES:
        raise RuntimeError("Local model response exceeds size limit")
    return body


def _sse_data(response: HTTPResponse):
    """Yield SSE data at event boundaries, including multiline data fields."""
    lines: list[bytes] = []
    remaining = _MAX_RESPONSE_BYTES
    while line := response.readline(remaining + 1):
        remaining -= len(line)
        if remaining < 0:
            raise RuntimeError("Local model stream exceeds size limit")
        line = line.rstrip(b"\r\n")
        if not line and lines:
            yield b"\n".join(lines)
            lines.clear()
        elif line == b"data" or line.startswith(b"data:"):
            value = line.partition(b":")[2]
            lines.append(value.removeprefix(b" "))
    if lines:
        yield b"\n".join(lines)


def _image_messages(messages: list[dict[str, Any]], images: list[Any]) -> list[dict[str, Any]]:
    if len(images) > _MAX_IMAGES:
        raise ValueError("Too many images for the local compiler")
    images_iter = iter(images)
    wire = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            wire.append({"role": message["role"], "content": content})
            continue
        parts = []
        for part in content:
            if part["type"] == "text" and isinstance(part.get("text"), str):
                parts.append({"type": "text", "text": part["text"]})
            elif part["type"] == "image":
                image = next(images_iter, None)
                if image is None:
                    raise ValueError("Missing image for local compiler prompt")
                with io.BytesIO() as buffer:
                    image.convert("RGB").save(buffer, format="JPEG", quality=_JPEG_QUALITY)
                    data = base64.b64encode(buffer.getbuffer()).decode("ascii")
                parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
            else:
                raise ValueError("Only text and local image placeholders are accepted in compiler prompts")
        wire.append({"role": message["role"], "content": parts})
    if next(images_iter, None) is not None:
        raise ValueError("Too many images for the local compiler prompt")
    return wire


def _nonnegative_number(value: Any) -> float | None:
    if type(value) in (int, float) and 0 <= value < math.inf:
        return float(value)
    return None


def _token_count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _reported_counter(roots: Mapping[str, Any], aliases: tuple[tuple[str, ...], ...], *, integer=False):
    """Read only enumerated, unit-explicit aliases; never infer absent metrics."""
    for path in aliases:
        value: Any = roots
        for name in path:
            value = value.get(name) if isinstance(value, Mapping) else None
        checked = _token_count(value) if integer else _nonnegative_number(value)
        if checked is not None:
            return checked, ".".join(path)
    return None, None


def _serving_counters(usage: Mapping[str, Any], metrics: Mapping[str, Any], sglang_spec: Mapping[str, Any], *,
                      runtime_profile: Mapping[str, Any], streaming: bool, ttft_ms: float, decode_ms: float,
                      transport_ms: float) -> dict[str, Any]:
    roots = {"usage": usage, "metrics": metrics, "sglext": {"spec_tokens_details": sglang_spec}}
    aliases = {
        "prompt_cached_tokens": (("usage", "prompt_tokens_details", "cached_tokens"), ("usage", "cached_tokens")),
        "prefill_ms": (("metrics", "prefill_time_ms"), ("metrics", "prefill_ms")),
        "cpu_memory_bytes": (("metrics", "cpu_memory_bytes"), ("metrics", "cpu_memory_usage_bytes")),
        "gpu_memory_bytes": (("metrics", "gpu_memory_bytes"), ("metrics", "gpu_memory_usage_bytes")),
        "offload_stall_ms": (("metrics", "offload_stall_ms"), ("metrics", "cpu_offload_stall_ms")),
        "spec_proposed_tokens": (("metrics", "speculative_decoding", "num_draft_tokens"),
                                 ("sglext", "spec_tokens_details", "spec_num_proposed_drafts")),
        "spec_accepted_tokens": (("metrics", "speculative_decoding", "num_accepted_draft_tokens"),
                                 ("sglext", "spec_tokens_details", "spec_num_correct_drafts")),
    }
    result: dict[str, Any] = {}
    sources = {}
    for name, paths in aliases.items():
        result[name], sources[name] = _reported_counter(
            roots, paths, integer=name.endswith(("_tokens", "_bytes")),
        )
    prompt = _token_count(usage.get("prompt_tokens"))
    cached = result["prompt_cached_tokens"]
    invalid = []
    if prompt is not None and cached is not None and cached > prompt:
        result["prompt_cached_tokens"], sources["prompt_cached_tokens"] = None, None
        invalid.append("cached_tokens_exceed_prompt")
        cached = None
    result["prompt_cached_fraction"] = cached / prompt if cached is not None and prompt else None
    sources["prompt_cached_fraction"] = "cached_tokens/prompt_tokens" if result["prompt_cached_fraction"] is not None else None
    proposed, accepted = result["spec_proposed_tokens"], result["spec_accepted_tokens"]
    if proposed is not None and accepted is not None and accepted > proposed:
        result["spec_accepted_tokens"], sources["spec_accepted_tokens"] = None, None
        invalid.append("accepted_tokens_exceed_proposed")
    effective = runtime_profile.get("effective", {})
    algorithm = effective.get("speculative_algorithm") if isinstance(effective, Mapping) else None
    # A generic speculative-decoding count is not automatically a NEXTN count.
    result["nextn_proposed_tokens"] = result["spec_proposed_tokens"] if algorithm == "NEXTN" else None
    result["nextn_accepted_tokens"] = result["spec_accepted_tokens"] if algorithm == "NEXTN" else None
    sources["nextn_proposed_tokens"] = sources["spec_proposed_tokens"] if algorithm == "NEXTN" else None
    sources["nextn_accepted_tokens"] = sources["spec_accepted_tokens"] if algorithm == "NEXTN" else None
    server_ttft = _nonnegative_number(metrics.get("time_to_first_token_ms"))
    server_decode = _nonnegative_number(metrics.get("generation_time_ms"))
    result.update(ttft_ms=ttft_ms if streaming else server_ttft,
                  decode_ms=decode_ms if streaming else server_decode,
                  request_transport_ms=transport_ms)
    sources.update(ttft_ms="client_sse_content_or_reasoning" if streaming else
                   "metrics.time_to_first_token_ms" if server_ttft is not None else None,
                   decode_ms="client_sse_first_to_last_token" if streaming else
                   "metrics.generation_time_ms" if server_decode is not None else None,
                   request_transport_ms="client_http_start_to_transport_close")
    return {**result, "sources": sources, "invalid_reported_counters": invalid,
            "scope": "this_request; missing_values_are_unknown_not_zero"}


class LocalServerVLMCompilerBackend:
    """Use a separately started vLLM or SGLang server via direct loopback HTTP."""

    is_vlm = True

    def __init__(
        self, endpoint: str, *, model: str | None = None, three_shot: bool = False,
        policy_v2: bool = False, stream: bool = True, timeout: float = 60.0,
        max_output_tokens: int = MAX_OUTPUT_TOKENS, engine_metadata: Mapping[str, Any] | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        strict_model_identity: bool = False,
    ) -> None:
        self._endpoint = validate_loopback_endpoint(endpoint)
        if not 0 < timeout < math.inf:
            raise ValueError("timeout must be positive and finite")
        if type(max_output_tokens) is not int or max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        self._model = model
        self._three_shot = three_shot
        self._policy_v2 = policy_v2
        self._stream = stream
        self._timeout = timeout
        self._max_output_tokens = max_output_tokens
        self._engine_metadata = dict(engine_metadata or {})
        self._chat_template_kwargs = dict(chat_template_kwargs or {})
        if type(strict_model_identity) is not bool:
            raise ValueError("strict_model_identity must be boolean")
        self._strict_model_identity = strict_model_identity
        self._early_block_audit = os.environ.get("GGC_EARLY_BLOCK_AUDIT", "0") == "1"
        self.runtime_profile: dict[str, Any] = {}

    @contextmanager
    def _open(self, method: str, path: str, body: bytes | None = None):
        # The validated numeric peer reaches the direct transport at the call site.
        connection = HTTPConnection(*_loopback_address(self._endpoint), timeout=self._timeout)
        try:
            connection.request(method, path, body, headers={"Content-Type": "application/json", "Connection": "close"})
            with connection.getresponse() as response:
                if response.status != 200:
                    details = response.read(4096).lower() if response.status in {400, 422} else b""
                    raise LocalServerHTTPError(
                        response.status,
                        stream_unsupported=response.status in {406, 501} or b"stream" in details,
                    )
                yield response
        finally:
            connection.close()

    def get_local(self, path: str) -> bytes:
        """Read a fixed server diagnostics endpoint."""
        if path not in _LOCAL_GET_PATHS:
            raise ValueError("Unknown local diagnostics path")
        with self._open("GET", path) as response:
            return _read_response(response)

    def ensure_ready(self) -> str:
        """Initialize once, outside P0; do not report a compiler for a dead/wrong server."""
        old_timeout = self._timeout
        self._timeout = min(3.0, old_timeout)
        try:
            entries = json.loads(self.get_local("/v1/models")).get("data", [])
            if not isinstance(entries, list):
                raise ValueError("Invalid served model list")
            advertised = {row["id"] for row in entries
                          if isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"]}
            if self._model is None:
                if len(advertised) != 1 or not all(isinstance(x, str) and x for x in advertised):
                    raise ValueError("Server must advertise one explicit model")
                self._model = next(iter(advertised))
            elif self._model not in advertised:
                raise ValueError("Served model does not match frozen route")
            return self._model
        finally:
            self._timeout = old_timeout

    def _served_model(self) -> str:
        if self._model is None:
            entries = json.loads(self.get_local("/v1/models"))["data"]
            if len(entries) != 1 or not isinstance(entries[0].get("id"), str) or not entries[0]["id"]:
                raise ValueError("Set an explicit model for a server without exactly one advertised model")
            self._model = entries[0]["id"]
        return self._model

    def compile(self, request: CompileRequest) -> BackendOutput:
        started = time.perf_counter()
        images, fallback_count = _visual_inputs(request)
        extract_ms = (time.perf_counter() - started) * 1000
        messages = compiler_messages(request, len(images), three_shot=self._three_shot, policy_v2=self._policy_v2)
        output = (self.generate(messages, images, audit_request=request) if self._early_block_audit
                  else self.generate(messages, images))
        telemetry = dict(output.telemetry or {})
        telemetry["image_encode_ms"] += extract_ms
        telemetry.update(
            request_id=request.request_id, request_kind=request.request_kind,
            input_contract={"schema": "ggc_policy_v2" if self._policy_v2 else request.schema_version,
                            "three_shot": self._three_shot, "image_count": len(images),
                            "max_output_tokens": self._max_output_tokens, "temperature": 0, "top_p": 1,
                            "enable_thinking": self._chat_template_kwargs.get("enable_thinking", False)},
        )
        return replace(output, fallback_crops=fallback_count, telemetry=telemetry)

    def generate(self, messages: list[dict[str, Any]], images: list[Any], *,
                 audit_request: CompileRequest | None = None) -> BackendOutput:
        """Generate a candidate. The caller owns task-specific schema validation."""
        started = time.perf_counter()
        wire = _image_messages(messages, images)
        image_encode_ms = (time.perf_counter() - started) * 1000
        payload = {
            "model": self._served_model(), "messages": wire, "temperature": 0, "top_p": 1,
            "max_tokens": self._max_output_tokens,
        }
        if self._chat_template_kwargs:
            payload["chat_template_kwargs"] = self._chat_template_kwargs
        if self._engine_metadata.get("engine") == "sglang":
            payload["return_spec_tokens_details"] = True
        audit_options = {"audit_request": audit_request} if self._early_block_audit and audit_request is not None else {}
        try:
            return self._complete(payload, self._stream, image_encode_ms, images, **audit_options)
        except LocalServerHTTPError as exc:
            if not self._stream or not exc.stream_unsupported:
                raise
            return self._complete(payload, False, image_encode_ms, images, **audit_options)

    def _complete(self, payload: dict[str, Any], stream: bool, image_encode_ms: float, images: list[Any], *,
                  audit_request: CompileRequest | None = None) -> BackendOutput:
        body = {**payload, "stream": stream}
        if stream:
            body["stream_options"] = {"include_usage": True}
        encoded = json.dumps(body, allow_nan=False).encode("utf-8")
        started = time.perf_counter()
        audit = audit_failure = None
        if self._early_block_audit and audit_request is not None:
            try:
                from .streaming_audit import EarlyBlockAudit

                audit = EarlyBlockAudit(audit_request, started)
            except Exception as exc:
                audit_failure = {"status": "audit_error", "reason": type(exc).__name__[:96],
                                 "audit_only": True, "actuator_dispatch_count": 0, "parser_errors": 1}
        first = last = None
        pieces: list[str] = []
        usage: dict[str, Any] = {}
        metrics: dict[str, Any] = {}
        sglang_spec: dict[str, Any] = {}
        finish_reason = served_model = None
        reasoning_chars = 0
        done = False
        with self._open("POST", "/v1/chat/completions", encoded) as response:
            streaming = response.headers.get_content_type() == "text/event-stream"
            events = _sse_data(response) if streaming else (_read_response(response),)
            for event in events:
                received = time.perf_counter()
                if event == b"[DONE]":
                    done = True
                    break
                chunk = json.loads(event)
                if chunk.get("error"):
                    raise RuntimeError("Local model server returned a generation error")
                usage.update(chunk.get("usage") or {})
                metrics.update(chunk.get("metrics") or {})
                extension = chunk.get("sglext") or {}
                sglang_spec.update(extension.get("spec_tokens_details") or {})
                if reported_model := chunk.get("model"):
                    if self._strict_model_identity and reported_model != payload["model"]:
                        raise LocalServerContractError("completion_model_mismatch")
                    served_model = reported_model
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                finish_reason = choice.get("finish_reason") or finish_reason
                message = choice.get("delta" if streaming else "message") or {}
                content = message.get("content")
                reasoning = message.get("reasoning") or message.get("reasoning_content")
                if isinstance(reasoning, str):
                    reasoning_chars += len(reasoning)
                if (isinstance(content, str) and content) or (isinstance(reasoning, str) and reasoning):
                    first = received if first is None else first
                    last = received
                if isinstance(content, str):
                    pieces.append(content)
                    if audit is not None:
                        try:
                            audit.feed(content, received)
                        except Exception as exc:
                            audit_failure = {"status": "audit_error", "reason": type(exc).__name__[:96],
                                             "audit_only": True, "actuator_dispatch_count": 0, "parser_errors": 1}
                            audit = None
        transport_complete = time.perf_counter()
        raw = "".join(pieces)
        if self._strict_model_identity and served_model != payload["model"]:
            raise LocalServerContractError("missing_completion_model")
        if (self._strict_model_identity and self._chat_template_kwargs.get("enable_thinking") is False
                and reasoning_chars):
            raise LocalServerContractError("unexpected_reasoning")
        if first is None or last is None or not raw.strip() or (streaming and not (done or finish_reason)):
            raise RuntimeError("Local model server returned an empty or incomplete completion")

        request_ms = (last - started) * 1000
        server_ttft = _nonnegative_number(metrics.get("time_to_first_token_ms"))
        server_decode = _nonnegative_number(metrics.get("generation_time_ms"))
        server_queue = _nonnegative_number(metrics.get("queue_time_ms"))
        if streaming:
            ttft_ms, ttft_source = (first - started) * 1000, "stream"
            decode_ms, decode_source = (last - first) * 1000, "stream"
        else:
            ttft_ms = server_ttft if server_ttft is not None else request_ms
            ttft_source = "server" if server_ttft is not None else "response_complete_upper_bound"
            decode_ms = server_decode if server_decode is not None else request_ms
            decode_source = "server" if server_decode is not None else "response_wall_time"
        spec = metrics.get("speculative_decoding") or {}
        drafted = _token_count(spec.get("num_draft_tokens"))
        accepted = _token_count(spec.get("num_accepted_draft_tokens"))
        rate = _nonnegative_number(spec.get("draft_acceptance_rate"))
        if not spec and sglang_spec:
            drafted = _token_count(sglang_spec.get("spec_num_proposed_drafts"))
            accepted = _token_count(sglang_spec.get("spec_num_correct_drafts"))
            rate = _nonnegative_number(sglang_spec.get("spec_accept_rate"))
        if drafted and accepted is not None:
            rate = accepted / drafted
        output_tokens = _token_count(usage.get("completion_tokens"))
        # The existing scheduler charges inference seconds. Use the observable inference
        # span as a proxy for GPU time when the server owns the CUDA context.
        server_span = server_ttft is not None and server_decode is not None
        charged_ms = server_ttft + server_decode if server_span else request_ms
        telemetry = {
            "queue_ms": server_queue, "server_queue_ms": server_queue, "image_encode_ms": image_encode_ms,
            "ttft_ms": ttft_ms, "ttft_source": ttft_source, "server_ttft_ms": server_ttft,
            "decode_ms": decode_ms, "decode_source": decode_source, "server_decode_ms": server_decode,
            "validate_ms": None, "spec_accept_rate": rate if rate is not None and rate <= 1 else None,
            "spec_draft_tokens": drafted, "spec_accepted_tokens": accepted, "finish_reason": finish_reason,
            "gpu_time_source": "server_inference_wall" if server_span else "request_wall",
            "raw_output_chars": len(raw),
            "reasoning_chars": reasoning_chars,
            "runtime_profile": {**self.runtime_profile, "served_model": served_model,
                                "route_config_sha": getattr(self, "route_config_sha", None)},
            "engine_metadata": {
                **self._engine_metadata, "endpoint": self._endpoint, "model": served_model or payload["model"],
                "transport": "sse" if streaming else "json",
            },
            "lifecycle": {"http_request_mono_s": started,
                          "first_token_mono_s": first if streaming else None,
                          "last_token_mono_s": last if streaming else None,
                          "transport_complete_mono_s": transport_complete},
            "serving_counters": _serving_counters(
                usage, metrics, sglang_spec, runtime_profile=self.runtime_profile, streaming=streaming,
                ttft_ms=ttft_ms, decode_ms=decode_ms, transport_ms=(transport_complete - started) * 1000,
            ),
        }
        if self._early_block_audit:
            if audit is not None:
                try:
                    telemetry["early_block_audit"] = audit.finish()
                except Exception as exc:
                    audit_failure = {"status": "audit_error", "reason": type(exc).__name__[:96],
                                     "audit_only": True, "actuator_dispatch_count": 0, "parser_errors": 1}
            if audit_failure is not None:
                telemetry["early_block_audit"] = audit_failure
            elif audit is None:
                telemetry["early_block_audit"] = {"status": "not_applicable", "reason": "no_trusted_request_identity",
                                                  "audit_only": True, "actuator_dispatch_count": 0}
            telemetry["early_block_audit"]["transport"] = "sse" if streaming else "json"
        throughput = None
        if output_tokens and output_tokens > 1 and decode_ms > 0 and decode_source != "response_wall_time":
            throughput = (output_tokens - 1) * 1000 / decode_ms
        return BackendOutput(
            raw, gpu_seconds=charged_ms / 1000, ttft_ms=ttft_ms,
            tokens_per_second=throughput, output_tokens=output_tokens,
            input_tokens=_token_count(usage.get("prompt_tokens")),
            crop_sizes=tuple(image.size for image in images), telemetry=telemetry,
        )
