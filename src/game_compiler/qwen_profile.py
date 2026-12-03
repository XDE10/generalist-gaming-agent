"""Pinned, offline C0 serving profile; no model imports or downloads in verification.

The caller supplies an independently reviewed SHA256 of the deployment manifest.
A manifest generated from arbitrary local files is an inventory, not a trust root.
This profile uses the five-patch da-fr Pennyroyal build, not an arbitrary SGLang
wheel bearing the same version. C0 deliberately uses 8K/one request, unlike the
public stateful coach's 64K/two-request sizing. Prompts and actions are untouched.
"""
from __future__ import annotations

import email.parser
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

PROFILE_ID = "qwen38_flash_next_w4a16_pennyroyal253"
MODEL_ID = "Intel/Qwen3.8-Flash-Next-W4A16-AutoRound"
DRAFT_ID = "albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE"
PENNYROYAL_COMMIT = "d00d88efc8d6281b12be4f4073126aec95038c55"
SGLANG_VERSION = "0.5.19+gd00d88efc8d6"
TOKENIZER_SHA256 = "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"
TOKEN_MAP_SHA256 = "becfa41d394b86c26c632bea8f3c6ea64bbb76d7b238d8673c06afae21269f25"
EXPERT_TARGET = r"re:^mtp\.layers\.0\.mlp\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$"
DENSE_IGNORE = r"re:^(?!mtp\.layers\.0\.mlp\.experts(?:\.|$)).*"
ASSET_SCHEMA = "ggc_qwen_assets_v1"
PROOF_SCHEMA = "ggc_qwen_startup_v1"
READONLY_SNAPSHOT_SCHEMA = "ggc_qwen_readonly_snapshot_v1"
# Audited da-fr/arc-agi-3-solution/serving/build_bundle_pennyroyal.sh,
# Git blob 8c8e3a835d2804c3f5b1d2b97a93d153bcb8d742, final patch chain.
PATCHED_SOURCES = {
    "sglang/kernels/ops/gemm/sm120_lowm_bf16_gemm.py": "4998de2a4a1309ef430444097f076f399865b41b56f4ce4b0ec337b81f082642",
    "sglang/srt/environ.py": "7431c4e0e679d1983ade2c3d9a8689c0ac78666d166d6743188434f2f25c5ed1",
    "sglang/srt/layers/quantization/unquant.py": "28ce96e0baa7879bdeccc019946a99392b1db90a345612c00dd33f9c8d634a0d",
    "sglang/srt/mem_cache/kv_cache_configurator.py": "1751fd5464932ce1eadbdca19f069bbdc354b429432b43aabfc3e1fcb776dae7",
    "sglang/srt/layers/quantization/gptq/schemes/gptq_moe.py": "47e65140e2480a8637b9ea5bb746ff77e9c09c01e448fd2056c0b485e4f3a10a",
    "sglang/srt/mem_cache/unified_radix_cache.py": "9201c89377622efa281c9a9841e68bd96c31c110fee476331c7218749a026659",
    "sglang/srt/managers/schedule_batch.py": "4eb9cdf4bd7064ce70ec0f726e670a4006a80befe1317adaa875e90e08cc03e5",
    "sglang/srt/managers/schedule_policy.py": "2aacc1801884c9b0fb63cce26c2812de17ffe1977de2ed7dd52336c4139abc2d",
    "sglang/srt/mem_cache/unified_cache/components/mamba_component.py": "f529c0f966ff9bd69dcb27b79ae6b20d18eaa43860095b1585900f0771fb6a5d",
    "sglang/srt/server_args.py": "68137576b47a67e909ca953f5d8c094a5561ca4a4acd4bf24e6d234ea62d8018",
    "sglang/srt/model_loader/weight_utils.py": "b92cc460f69fb3e37a9ac9f909f5f8691cb3dcfdc02d2a00cf85fd55cb24494b",
    "sglang/srt/model_loader/loader.py": "d12e619c9a334f1af61d79d1958c59554e0931986da4942b1f570562d0752bb1",
    "sglang/srt/model_executor/model_runner_components/startup_weight_load.py": "26a9a1ac26daf3a372fcfb4ecae90a77ba9cbd4de82653cf5c6c593a45c99ea5",
}
_SHA = re.compile(r"[0-9a-f]{64}")
_REV = re.compile(r"[0-9a-f]{40}")
_PROCESSOR_FILES = (
    "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
    "preprocessor_config.json", "generation_config.json",
)
_TEXT_SIGNATURE = {
    "model_type": "qwen4_exp_text", "hidden_size": 2560, "num_hidden_layers": 48,
    "num_experts": 512, "num_experts_per_tok": 10, "vocab_size": 248320,
    "mtp_num_hidden_layers": 1,
}
_RUNTIME_ENV_PREFIXES = ("SGLANG_", "VLLM_", "HF_", "HUGGINGFACE_", "TRANSFORMERS_", "TORCH_",
                         "PYTORCH_", "TRITON_", "FLASHINFER_", "CUDA_", "NVIDIA_", "UV_", "PIP_", "PYTHON", "LD_")
_OFFLINE_ENV = {
    "PYTHONNOUSERSITE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1",
    "UV_OFFLINE": "1", "UV_PYTHON_DOWNLOADS": "never", "UV_NO_CACHE": "1", "UV_NO_CONFIG": "1",
    "PIP_NO_INDEX": "1", "PIP_CONFIG_FILE": os.devnull, "PIP_DISABLE_PIP_VERSION_CHECK": "1",
}


class QwenProfileError(ValueError):
    """A profile input or effective runtime does not match the reviewed recipe."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise QwenProfileError(message)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in items:
        _require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(path: Path, *, max_bytes: int = 64 * 1024 * 1024) -> dict[str, Any]:
    _require(path.is_file() and path.stat().st_size <= max_bytes, f"Missing/oversized JSON: {path}")
    try:
        value = json.loads(path.read_bytes(), object_pairs_hook=_pairs,
                           parse_constant=lambda token: (_ for _ in ()).throw(QwenProfileError(token)))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise QwenProfileError(f"Invalid JSON: {path}") from exc
    _require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def _relative(name: str) -> PurePosixPath:
    _require(isinstance(name, str) and bool(name) and "\\" not in name and "\x00" not in name,
             "Invalid relative asset path")
    rel = PurePosixPath(name)
    _require(not rel.is_absolute() and not any(part in {"", ".", ".."} for part in name.split("/")),
             f"Unsafe relative asset path: {name}")
    return rel


def _under(root: Path, name: str) -> Path:
    path = root.joinpath(*_relative(name).parts)
    _require(path.resolve().is_relative_to(root.resolve()), f"Asset symlink escapes root: {name}")
    _require(path.is_file(), f"Missing asset: {path}")
    return path


def _root(value: Any) -> Path:
    _require(isinstance(value, str) and value.startswith("/") and "://" not in value,
             "Asset roots must be explicit absolute local paths")
    root = Path(value).resolve()
    _require(root.is_dir(), f"Missing asset directory: {root}")
    return root


def _file_record(path: Path) -> tuple[str, int, int, int, int]:
    st = path.stat()
    return str(path), st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev


def _readonly_mount(path: Path) -> bool:
    """OS mount state, never a manifest field or Unix permission-bit guess."""
    try:
        return bool(os.statvfs(path).f_flag & os.ST_RDONLY)
    except (AttributeError, OSError):
        return False


def _readonly_weight_record(root: Path, path: Path) -> tuple[str, int, int, int, int]:
    resolved = path.resolve()
    _require(root != Path("/") and resolved.is_relative_to(root), "Readonly weight escapes its model root")
    _require(_readonly_mount(root) and _readonly_mount(resolved),
             "Readonly snapshot requires OS ST_RDONLY on model roots and weight files")
    return _file_record(path)


def _weight_entries(document: dict[str, Any]) -> dict[str, tuple[Path, Path, dict[str, Any]]]:
    """Inventory keys cannot be chosen by the snapshot itself."""
    entries = {}
    for kind in ("model", "draft"):
        spec = document.get(kind)
        _require(isinstance(spec, dict) and isinstance(spec.get("files"), dict), "Missing pinned weight inventory")
        root = _root(spec.get("path"))
        _require(root != Path("/"), "A model root cannot be the filesystem root")
        for name, record in spec["files"].items():
            _relative(name)
            if name.endswith(".safetensors"):
                _require(isinstance(record, dict) and set(record) == {"size", "sha256"}, "Invalid pinned weight record")
                entries[f"{kind}/{name}"] = root, _under(root, name), record
    _require(entries and any(key.startswith("model/") for key in entries)
             and any(key.startswith("draft/") for key in entries), "Readonly snapshot requires target and draft weights")
    return entries


def _load_readonly_snapshot(
    path: str | Path, expected_sha256: str, document: dict[str, Any], manifest_sha256: str,
) -> dict[str, tuple[str, int, int, int, int]]:
    snapshot_path = Path(path)
    _require(snapshot_path.is_absolute(), "Readonly snapshot path must be absolute")
    _require(isinstance(expected_sha256, str) and _SHA.fullmatch(expected_sha256) is not None,
             "An independently pinned readonly snapshot SHA256 is required")
    _require(snapshot_path.is_file(), "Missing readonly snapshot")
    before = _file_record(snapshot_path)
    with snapshot_path.open("rb") as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    _require(len(raw) <= 4 * 1024 * 1024, "Oversized readonly snapshot")
    _require(hashlib.sha256(raw).hexdigest() == expected_sha256, "Readonly snapshot checksum mismatch")
    try:
        snapshot = json.loads(raw, object_pairs_hook=_pairs,
                              parse_constant=lambda token: (_ for _ in ()).throw(QwenProfileError(token)))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise QwenProfileError("Invalid readonly snapshot JSON") from exc
    _require(before == _file_record(snapshot_path), "Readonly snapshot changed while reading")
    _require(isinstance(snapshot, dict)
             and set(snapshot) == {"schema_version", "profile_id", "asset_manifest_sha256", "roots", "weights"}
             and snapshot["schema_version"] == READONLY_SNAPSHOT_SCHEMA and snapshot["profile_id"] == PROFILE_ID
             and snapshot["asset_manifest_sha256"] == manifest_sha256, "Readonly snapshot manifest binding mismatch")
    roots = {kind: str(_root(document[kind]["path"])) for kind in ("model", "draft")}
    _require(snapshot["roots"] == roots, "Readonly snapshot model roots mismatch")
    entries = _weight_entries(document)
    weights = snapshot["weights"]
    _require(isinstance(weights, dict) and set(weights) == set(entries), "Readonly snapshot weight inventory mismatch")
    records = {}
    for key, (root, weight, spec) in entries.items():
        saved = weights[key]
        _require(isinstance(saved, dict) and set(saved) == {"resolved_path", "record", "sha256"},
                 "Invalid readonly snapshot weight entry")
        record = saved["record"]
        _require(isinstance(record, list) and len(record) == 5 and record[0] == str(weight)
                 and all(type(value) is int and value >= 0 for value in record[1:])
                 and record[1] == spec["size"] and saved["sha256"] == spec["sha256"],
                 "Readonly snapshot weight metadata/content binding mismatch")
        _require(saved["resolved_path"] == str(weight.resolve()), "Readonly snapshot resolved path changed")
        _require(tuple(record) == _readonly_weight_record(root, weight), "Readonly snapshot weight metadata changed")
        records[str(weight)] = tuple(record)
    return records


def _verify_files(root: Path, files: Any, *, sized: bool,
                  readonly_weights: dict[str, tuple] | None = None) -> list[tuple[str, int, int, int, int]]:
    _require(isinstance(files, dict) and bool(files), f"Empty file inventory: {root}")
    records = []
    for name, spec in sorted(files.items()):
        path = _under(root, name)
        if sized:
            _require(isinstance(spec, dict) and set(spec) == {"size", "sha256"}, f"Invalid file entry: {name}")
            _require(type(spec["size"]) is int and spec["size"] > 0 and path.stat().st_size == spec["size"],
                     f"Asset size mismatch: {name}")
            expected = spec["sha256"]
        else:
            expected = spec
        _require(isinstance(expected, str) and _SHA.fullmatch(expected) is not None,
                 f"Invalid asset SHA256: {name}")
        before = _file_record(path)
        if readonly_weights is not None and name.endswith(".safetensors"):
            _require(sized and str(path) in readonly_weights and readonly_weights[str(path)] == before,
                     f"Weight missing from verified readonly snapshot: {name}")
            _require(before == _readonly_weight_record(root, path), f"Readonly weight metadata changed: {name}")
        else:
            _require(sha256_file(path) == expected, f"Asset checksum mismatch: {name}")
        _require(before == _file_record(path), f"Asset changed while hashing: {name}")
        records.append(before)
    return records


def _architecture(config: dict[str, Any]) -> dict[str, Any]:
    _require(config.get("model_type") == "qwen4_exp"
             and config.get("architectures") == ["Qwen4ExpForConditionalGeneration"]
             and config.get("language_model_only") is False and not config.get("auto_map"),
             "Expected the reviewed multimodal Qwen4Exp architecture")
    text = config.get("text_config", {})
    _require(isinstance(text, dict) and all(text.get(k) == v for k, v in _TEXT_SIGNATURE.items()),
             "Flash-Next text architecture mismatch")
    _require(text.get("dtype") == "bfloat16"
             and config.get("vision_config", {}).get("out_hidden_size") == 2560,
             "Flash-Next dtype/vision architecture mismatch")
    return text


def _index(root: Path, files: dict[str, Any], *, draft: bool) -> dict[str, str]:
    index = _json(_under(root, "model.safetensors.index.json"))
    weights = index.get("weight_map")
    _require(isinstance(weights, dict) and bool(weights), "Missing safetensors weight_map")
    for key, name in weights.items():
        _require(isinstance(key, str) and isinstance(name, str) and name.endswith(".safetensors"),
                 "Invalid indexed tensor/shard")
        _relative(name)
        _require(name in files, f"Unpinned weight shard: {name}")
    _require(set(root.glob("*.safetensors")) == {_under(root, n) for n in set(weights.values())},
             "Unindexed/missing safetensors shards")
    if draft:
        prefix = "mtp.layers.0.mlp.experts."
        _require(any(k.startswith(prefix) and k.endswith(".weight_packed") for k in weights)
                 and any(k.startswith(prefix) and k.endswith(".weight_scale") for k in weights)
                 and "mtp.fc_hidden.weight" in weights,
                 "Draft does not contain packed MTP experts and dense MTP weights")
        _require(not any(k.startswith("model.language_model.layers.") for k in weights),
                 "Expected the compact MTP draft, not a second full model")
    else:
        _require(any(k.startswith("model.language_model.layers.") and k.endswith(".qweight") for k in weights)
                 and any(k.startswith("model.visual.") for k in weights),
                 "Target lacks AutoRound packed experts or the vision tower")
    # Parse safe tensor headers, never torch.load/pickle. Validate index/header
    # correspondence and byte bounds, including the target PLE storage dtype.
    ple_seen = False
    for shard in sorted(set(weights.values())):
        path = _under(root, shard)
        with path.open("rb") as stream:
            first = stream.read(8)
            _require(len(first) == 8, f"Truncated safetensors: {shard}")
            length = struct.unpack("<Q", first)[0]
            _require(2 <= length <= 64 * 1024 * 1024 and length + 8 <= path.stat().st_size,
                     f"Invalid safetensors header length: {shard}")
            try:
                header = json.loads(stream.read(length), object_pairs_hook=_pairs)
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise QwenProfileError(f"Invalid safetensors header: {shard}") from exc
        _require(isinstance(header, dict), "Invalid safetensors header")
        expected = {k for k, v in weights.items() if v == shard}
        _require(set(header) - {"__metadata__"} == expected, f"Index/header mismatch: {shard}")
        for name in expected:
            tensor = header[name]
            _require(isinstance(tensor, dict), "Invalid tensor descriptor")
            offsets = tensor.get("data_offsets", [])
            shape = tensor.get("shape", [])
            _require(len(offsets) == 2 and all(type(n) is int for n in offsets)
                     and 0 <= offsets[0] <= offsets[1] <= path.stat().st_size - length - 8
                     and isinstance(shape, list) and all(type(n) is int and n >= 0 for n in shape),
                     f"Invalid tensor bounds: {name}")
            if name.endswith(".qweight") or draft and name.endswith(".weight_packed"):
                _require(tensor.get("dtype") == "I32", "Quantized packed weights must use INT32 storage")
            if not draft and ("ple" in name or "ngram" in name) and "embed" in name and name.endswith(".weight"):
                ple_seen = True
                _require(tensor.get("dtype") == "BF16", "Target PLE must retain BF16 storage")
    if not draft:
        _require(ple_seen, "Target has no identifiable BF16 PLE embedding tensor")
    return weights


def _model(root: Path, spec: dict[str, Any], *, draft: bool,
           readonly_weights: dict[str, tuple] | None = None) -> tuple[dict[str, Any], list]:
    wanted = DRAFT_ID if draft else MODEL_ID
    _require(spec.get("repo_id") == wanted and _REV.fullmatch(str(spec.get("revision", ""))) is not None,
             f"Pin a full source revision for {wanted}")
    files = spec.get("files")
    records = _verify_files(root, files, sized=True, readonly_weights=readonly_weights)
    required = {"config.json", "model.safetensors.index.json"}
    if not draft:
        required.update(_PROCESSOR_FILES)
    _require(required <= files.keys(), f"Missing pinned model metadata: {required - files.keys()}")
    # Any local code or processor/config file the loader could discover is pinned.
    relevant = {str(p.relative_to(root)) for p in root.rglob("*")
                if p.is_file() and (p.suffix in {".json", ".py", ".jinja", ".safetensors", ".model"})}
    _require(relevant <= files.keys(), "Unpinned model code/config/processor file")
    config = _json(root / "config.json")
    text = _architecture(config)
    q = config.get("quantization_config", {})
    if draft:
        groups = q.get("config_groups", {})
        _require(q.get("quant_method") == "compressed-tensors"
                 and q.get("format") == "pack-quantized"
                 and set(groups) == {"mtp_routed_experts"},
                 "Expected only compressed-tensors MTP routed experts")
        group = groups["mtp_routed_experts"]
        w = group.get("weights", {})
        _require(w.get("num_bits") == 4 and w.get("group_size") == 32 and w.get("symmetric") is True
                 and w.get("type") == "int" and w.get("strategy") == "group"
                 and w.get("dynamic") is False and group.get("input_activations") is None
                 and group.get("output_activations") is None,
                 "Expected static symmetric INT4/group32 weight-only MTP")
        _require(group.get("targets") in (["RoutedExperts"], [EXPERT_TARGET])
                 and q.get("ignore", []) in ([], [DENSE_IGNORE]),
                 "Unexpected MTP quantization targets/ignore rules")
    else:
        _require(q.get("quant_method") == "auto-round" and q.get("bits") == 4
                 and q.get("group_size") == 128 and q.get("sym") is True
                 and q.get("data_type") == "int" and q.get("packing_format") == "auto_round:auto_gptq",
                 "Expected Intel symmetric AutoRound INT4/group128 target")
        _require(text.get("ple_embedding_dtype", "bfloat16") == "bfloat16",
                 "This profile retains the target BF16 PLE table")
        _require(files["tokenizer.json"]["sha256"] == TOKENIZER_SHA256,
                 "Target tokenizer does not match the pinned FR-Spec map")
    _index(root, files, draft=draft)
    return config, records


def _wheel_bundle(root: Path, expected_sha: str) -> tuple[dict[str, Any], list]:
    path = _under(root, "manifest.json")
    _require(isinstance(expected_sha, str) and _SHA.fullmatch(expected_sha) is not None
             and sha256_file(path) == expected_sha, "Pennyroyal bundle manifest checksum mismatch")
    manifest = _json(path)
    source = urlsplit(str(manifest.get("source_repository", "")))
    _require(manifest.get("format") == 1
             and (source.scheme, source.netloc, source.path, source.query, source.fragment)
             == ("https", "github.com", "/jpezzulli/sglang-rtxpro6000", "", "")
             and manifest.get("source_revision") == PENNYROYAL_COMMIT
             and manifest.get("sglang_version") == SGLANG_VERSION
             and manifest.get("python_version") == [3, 12] and manifest.get("machine") == "x86_64"
             and str(manifest.get("soabi", "")).startswith("cpython-312-"),
             "Wrong Pennyroyal revision/version/ABI provenance")
    packages, files = manifest.get("packages", {}), manifest.get("files", {})
    _require(isinstance(packages, dict) and all(
        isinstance(n, str) and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", n)
        and isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.!+_-]*", v)
        for n, v in packages.items()), "Invalid pinned package name/version")
    _require(packages.get("sglang") == SGLANG_VERSION and packages.get("torch") == "2.13.0+cu130"
             and "transformers" in packages and "uv" in packages,
             "Incomplete/wrong pinned Pennyroyal package set")
    _require(packages.get("flashinfer-jit-cache") == "0.6.17+cu130"
             and packages.get("flashinfer-cubin") == "0.6.17"
             and all(packages.get(n) == "13.0.88" for n in
                     ("nvidia-cuda-nvcc", "nvidia-cuda-crt", "nvidia-nvvm"))
             and all(str(packages.get(n, "")).startswith("13.0.") for n in
                     ("nvidia-cuda-runtime", "nvidia-cuda-cccl")),
             "Missing pinned offline FlashInfer assets or CUDA 13.0 toolchain")
    records = _verify_files(root, files, sized=False)
    records.append(_file_record(path))
    expected_lock = "".join(f"{name}=={version}\n" for name, version in sorted(packages.items()))
    _require("requirements.lock" in files and (root / "requirements.lock").read_text() == expected_lock,
             "requirements.lock must exactly match pinned packages; URLs/options are not accepted")
    _require("packages.json" in files and _json(root / "packages.json") == packages,
             "Package lock/provenance mismatch")
    wheel_names = {str(p.relative_to(root)) for p in (root / "wheels").iterdir()}
    _require(wheel_names == {n for n in files if n.startswith("wheels/")}
             and all(n.endswith(".whl") for n in wheel_names), "Unpinned/non-wheel wheelhouse artifact")
    seen = {}
    for name in sorted(wheel_names):
        with zipfile.ZipFile(_under(root, name)) as archive:
            entries = archive.namelist()
            _require(len(entries) == len(set(entries)), f"Duplicate wheel member: {name}")
            metadata = [n for n in entries if n.count("/") == 1 and n.endswith(".dist-info/METADATA")]
            _require(len(metadata) == 1, f"Ambiguous wheel metadata: {name}")
            meta = email.parser.BytesParser().parsebytes(archive.read(metadata[0]))
            package = re.sub(r"[-_.]+", "-", str(meta["Name"])).lower()
            _require(package not in seen and packages.get(package) == meta["Version"],
                     f"Wrong/duplicate package wheel: {name}")
            seen[package] = name
            if package == "sglang":
                for module, digest in PATCHED_SOURCES.items():
                    _require(module in entries and hashlib.sha256(archive.read(module)).hexdigest() == digest,
                             f"Wrong/missing reviewed Pennyroyal patch: {module}")
                _require(any(n.endswith(".so") and any(v in n for v in ("_core", "rust", "_grpc")) for n in entries)
                         and any(n.startswith("sglang/kernels/") and n.endswith((".cu", ".cuh", ".cpp")) for n in entries),
                         "SGLang wheel lacks native extensions/JIT sources")
    _require(set(seen) == set(packages), "Wheelhouse does not cover the complete pinned package set")
    maps = [n for n in files if PurePosixPath(n).name in {"hot_tokens_64k.pt", "flash-next-64k.pt"}]
    _require(len(maps) == 1 and files[maps[0]] == TOKEN_MAP_SHA256, "Wrong/ambiguous pinned FR-Spec map")
    manifest["_token_map"] = maps[0]
    manifest["_wheel_names"] = seen
    return manifest, records


@dataclass(frozen=True)
class VerifiedQwenAssets:
    manifest_path: str
    manifest_sha256: str
    model_dir: Path
    draft_dir: Path
    wheelhouse_dir: Path
    python_executable: Path
    _document_json: str
    _bundle_json: str
    _metadata_json: str
    _records: tuple[tuple[str, int, int, int, int], ...]
    _full_verified_readonly: bool = field(default=False, init=False, repr=False, compare=False)

    @property
    def model_id(self) -> str:
        return MODEL_ID

    @property
    def served_model(self) -> str:
        return PROFILE_ID + "-" + self.manifest_sha256[:12]

    @property
    def verified_metadata(self) -> dict[str, Any]:
        """Return an independent, JSON-serializable provenance record."""
        return json.loads(self._metadata_json)


def verify_qwen_manifest(
    path: str | Path, expected_sha256: str, *, readonly_snapshot_path: str | Path | None = None,
    readonly_snapshot_sha256: str | None = None,
) -> VerifiedQwenAssets:
    """Verify offline assets; an explicit pinned readonly snapshot avoids rehashing weights.

    The default remains full SHA256 verification.  The opt-in path still hashes
    every non-weight asset and validates every safetensors header/index.  Missing
    or invalid snapshot evidence is an error, never a fallback to a GPU-time hash.
    """
    _require((readonly_snapshot_path is None) == (readonly_snapshot_sha256 is None),
             "Readonly snapshot path and SHA256 must be supplied together")
    path = Path(path).absolute()
    _require(isinstance(expected_sha256, str) and _SHA.fullmatch(expected_sha256) is not None,
             "An independently trusted deployment manifest SHA256 is required")
    _require(path.is_file() and sha256_file(path) == expected_sha256, "Deployment manifest checksum mismatch")
    document = _json(path)
    _require(set(document) == {"schema_version", "profile_id", "model", "draft", "wheelhouse", "python"}
             and document["schema_version"] == ASSET_SCHEMA and document["profile_id"] == PROFILE_ID,
             "Unexpected deployment manifest schema/profile")
    weight_entries = _weight_entries(document)
    full_readonly = readonly_snapshot_path is None and all(
        _readonly_mount(root) and _readonly_mount(weight.resolve())
        for root, weight, _ in weight_entries.values()
    )
    readonly_weights = (_load_readonly_snapshot(readonly_snapshot_path, readonly_snapshot_sha256,
                                               document, expected_sha256)
                        if readonly_snapshot_path is not None else None)
    roots = {}
    records = [_file_record(path)]
    for key in ("model", "draft"):
        spec = document[key]
        _require(isinstance(spec, dict) and set(spec) == {"path", "repo_id", "revision", "files"},
                 f"Unexpected {key} manifest fields")
        roots[key] = _root(spec["path"])
        _, model_records = _model(roots[key], spec, draft=(key == "draft"), readonly_weights=readonly_weights)
        records.extend(model_records)
    bundle_spec = document["wheelhouse"]
    _require(isinstance(bundle_spec, dict) and set(bundle_spec) == {"path", "manifest_sha256"},
             "Unexpected wheelhouse manifest fields")
    roots["wheelhouse"] = _root(bundle_spec["path"])
    bundle, bundle_records = _wheel_bundle(roots["wheelhouse"], bundle_spec["manifest_sha256"])
    records.extend(bundle_records)
    py = document["python"]
    _require(isinstance(py, dict) and set(py) == {"executable", "sha256", "version", "source", "header", "header_sha256"}
             and re.fullmatch(r"3\.12\.\d+", str(py.get("version", ""))) is not None
             and isinstance(py["source"], str) and bool(py["source"]), "Pin CPython 3.12 runtime provenance")
    for name, digest_key in (("executable", "sha256"), ("header", "header_sha256")):
        value = py[name]
        _require(isinstance(value, str) and value.startswith("/"), "Use explicit absolute Python runtime paths")
        runtime_file = Path(value)
        _require(runtime_file.is_file() and _SHA.fullmatch(str(py[digest_key])) is not None
                 and sha256_file(runtime_file) == py[digest_key], f"Python runtime checksum mismatch: {name}")
        records.append(_file_record(runtime_file))
    metadata = {
        "profile_id": PROFILE_ID, "engine": "sglang", "engine_version": SGLANG_VERSION,
        "pennyroyal_release": "v2.5.3", "pennyroyal_commit": PENNYROYAL_COMMIT,
        "model_id": MODEL_ID, "model_revision": document["model"]["revision"],
        "draft_model_id": DRAFT_ID, "draft_revision": document["draft"]["revision"],
        "asset_manifest_sha256": expected_sha256, "runtime_manifest_sha256": bundle_spec["manifest_sha256"],
        "tokenizer_sha256": TOKENIZER_SHA256, "token_map_sha256": TOKEN_MAP_SHA256,
        "quantization": "auto-round", "ple_dtype": "bfloat16", "ple_offload": "cpu",
        "draft_quantization": "compressed-tensors:int4:g32:symmetric",
        "served_model": PROFILE_ID + "-" + expected_sha256[:12], "c0": True,
        "asset_verification_mode": "readonly_snapshot" if readonly_weights is not None else "full_sha256",
    }
    if readonly_weights is not None:
        metadata["readonly_snapshot_sha256"] = readonly_snapshot_sha256
    assets = VerifiedQwenAssets(str(path), expected_sha256, roots["model"], roots["draft"], roots["wheelhouse"],
                                Path(py["executable"]), json.dumps(document), json.dumps(bundle),
                                json.dumps(metadata), tuple(records))
    if full_readonly:
        _require(all(_readonly_mount(root) and _readonly_mount(weight.resolve())
                     for root, weight, _ in weight_entries.values()), "Weight mount changed during full verification")
        object.__setattr__(assets, "_full_verified_readonly", True)
    _unchanged(assets)
    return assets


def write_readonly_snapshot(assets: VerifiedQwenAssets, output: str | Path) -> dict[str, Any]:
    """CPU preparation only: attest a successful full hash on the same readonly mount.

    Reusing inode/device metadata across a different mount is deliberately
    rejected.  Pin the returned small snapshot SHA256 in the deployment route;
    the GPU startup path cannot create or refresh this file.
    """
    _require(isinstance(assets, VerifiedQwenAssets) and assets._full_verified_readonly,
             "Snapshot creation requires this process's full SHA256 verification on readonly mounts")
    _unchanged(assets)
    document = json.loads(assets._document_json)
    weights = {}
    for key, (root, weight, spec) in _weight_entries(document).items():
        record = _readonly_weight_record(root, weight)
        _require(record in assets._records, "Weight changed since CPU full verification")
        weights[key] = {"resolved_path": str(weight.resolve()), "record": list(record), "sha256": spec["sha256"]}
    snapshot = {"schema_version": READONLY_SNAPSHOT_SCHEMA, "profile_id": PROFILE_ID,
                "asset_manifest_sha256": assets.manifest_sha256,
                "roots": {"model": str(assets.model_dir), "draft": str(assets.draft_dir)}, "weights": weights}
    destination = Path(output).absolute()
    _require(not any(destination.resolve().is_relative_to(root) for root in (
        assets.model_dir, assets.draft_dir, assets.wheelhouse_dir)), "Snapshot output must be outside asset roots")
    destination.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical(snapshot) + b"\n"
    # Do not overwrite a pinned attestation used by another task.
    with destination.open("xb") as stream:
        stream.write(raw)
    return {"readonly_snapshot": str(destination), "readonly_snapshot_sha256": hashlib.sha256(raw).hexdigest(),
            "asset_manifest_sha256": assets.manifest_sha256, "weight_files": len(weights),
            "weight_bytes": sum(row["record"][1] for row in weights.values())}


def _unchanged(assets: VerifiedQwenAssets) -> None:
    for record in assets._records:
        _require(Path(record[0]).is_file() and _file_record(Path(record[0])) == record,
                 f"Verified asset changed; repeat full verification: {record[0]}")
    if assets.verified_metadata.get("asset_verification_mode") == "readonly_snapshot" or assets._full_verified_readonly:
        for root, weight, _ in _weight_entries(json.loads(assets._document_json)).values():
            _readonly_weight_record(root, weight)


def _work_root(assets: VerifiedQwenAssets, work_dir: str | Path) -> Path:
    root = Path(work_dir).absolute()
    resolved = root.resolve()
    _require(all(not resolved.is_relative_to(source) and not source.is_relative_to(resolved)
                 for source in (assets.model_dir, assets.draft_dir, assets.wheelhouse_dir)),
             "Work directory overlaps a pinned asset directory")
    root.mkdir(parents=True, exist_ok=True)
    return root


def prepare_draft_view(assets: VerifiedQwenAssets, work_dir: str | Path) -> Path:
    """Metadata-only view; validate every entry on reuse, never modify source."""
    _unchanged(assets)
    config = _json(assets.draft_dir / "config.json")
    q = config["quantization_config"]
    q["config_groups"]["mtp_routed_experts"]["targets"] = [EXPERT_TARGET]
    q["ignore"] = [DENSE_IGNORE]
    config_bytes = _canonical(config) + b"\n"
    index = _json(assets.draft_dir / "model.safetensors.index.json")["weight_map"]
    links = {name: _under(assets.draft_dir, name) for name in set(index.values())}
    links["model.safetensors.index.json"] = assets.draft_dir / "model.safetensors.index.json"
    links.update({name: assets.model_dir / name for name in _PROCESSOR_FILES})
    root = _work_root(assets, work_dir)
    view = root / ("draft-view-" + assets.manifest_sha256[:16])
    if not view.exists() and not view.is_symlink():
        temporary = Path(tempfile.mkdtemp(prefix=".draft-view-", dir=root))
        try:
            (temporary / "config.json").write_bytes(config_bytes)
            (temporary / "config.json").chmod(0o444)
            for name, source in links.items():
                dest = temporary.joinpath(*_relative(name).parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.symlink_to(source.resolve())
            temporary.rename(view)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    _require(view.is_dir() and not view.is_symlink(), "Draft view must be a real directory")
    _require(not (view / "config.json").is_symlink() and (view / "config.json").read_bytes() == config_bytes,
             "Draft view configuration was modified")
    entries = {str(p.relative_to(view)) for p in view.rglob("*") if p.is_file() or p.is_symlink()}
    _require(entries == set(links) | {"config.json"}, "Unexpected draft view contents")
    for name, source in links.items():
        dest = view / name
        _require(dest.is_symlink() and dest.resolve() == source.resolve(), f"Draft view link mismatch: {name}")
    return view


def offline_environment() -> dict[str, str]:
    # A previous experiment's SGLang/Torch/JIT configuration must not silently
    # change the reviewed recipe. Device visibility is recorded in launch env.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(_RUNTIME_ENV_PREFIXES)}
    env.update(_OFFLINE_ENV)
    return env


def _run(argv: list[str], *, env: dict[str, str] | None = None, timeout: float = 60) -> str:
    try:
        result = subprocess.run(argv, env=env or offline_environment(), text=True, capture_output=True,
                                timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise QwenProfileError(f"Runtime command failed: {argv[0]}: {type(exc).__name__}") from exc
    _require(result.returncode == 0, f"Runtime command failed: {argv[0]}: {result.stderr[-1200:]}")
    return result.stdout


def verify_python_runtime(assets: VerifiedQwenAssets, executable: str | Path) -> dict[str, Any]:
    doc = json.loads(assets._document_json)
    _require(Path(executable).is_file() and sha256_file(executable) == doc["python"]["sha256"],
             "Runtime interpreter is not the pinned CPython binary")
    code = (
        "import json,sys,sysconfig,platform,pathlib;print(json.dumps({"
        "'implementation':platform.python_implementation(),'version':platform.python_version(),"
        "'soabi':sysconfig.get_config_var('SOABI'),'machine':platform.machine(),"
        "'libc':platform.libc_ver(),'prefix':sys.prefix,"
        "'header':str(pathlib.Path(sysconfig.get_paths()['include'])/'Python.h')}))"
    )
    info = json.loads(_run([str(executable), "-I", "-c", code]))
    bundle = json.loads(assets._bundle_json)
    _require(info.get("implementation") == "CPython" and info.get("version") == doc["python"]["version"]
             and info.get("soabi") == bundle["soabi"] and info.get("machine") == "x86_64",
             "Runtime Python version/ABI differs from pinned provenance")
    _require(Path(info["header"]).is_file()
             and sha256_file(info["header"]) == doc["python"]["header_sha256"], "Python headers missing/mismatched")
    built, running = bundle.get("libc", []), info.get("libc", [])
    _require(len(built) == len(running) == 2 and built[0] == running[0] == "glibc"
             and tuple(map(int, running[1].split("."))) >= tuple(map(int, built[1].split("."))),
             "Runtime glibc is older than the pinned build")
    return info


def verify_installed_runtime(assets: VerifiedQwenAssets, python_executable: str | Path) -> dict[str, Any]:
    info = verify_python_runtime(assets, python_executable)
    expected = json.loads(assets._bundle_json)["packages"]
    # Inspect metadata without importing CUDA or any model.
    code = (
        "import importlib.metadata as m,json,pathlib;names=json.loads(" + repr(json.dumps(list(expected))) + ");"
        "d=m.distribution('sglang');print(json.dumps({'packages':{n:m.version(n) for n in names},"
        "'site':str(pathlib.Path(d.locate_file('')).resolve())}))"
    )
    installed = json.loads(_run([str(python_executable), "-I", "-c", code]))
    _require(installed.get("packages") == expected, "Installed runtime package versions differ from lock")
    site = Path(installed["site"])
    prefix = Path(info["prefix"]).resolve()
    _require(site.is_relative_to(prefix) and prefix == Path(python_executable).absolute().parent.parent.resolve(),
             "SGLang/Python was imported from outside the isolated runtime")
    # Check the actual installed SGLang code/native payload against the already
    # pinned wheel, not only its version or its 13 patched source files.
    bundle = json.loads(assets._bundle_json)
    with zipfile.ZipFile(assets.wheelhouse_dir / bundle["_wheel_names"]["sglang"]) as archive:
        expected_payload = {n for n in archive.namelist() if n.startswith("sglang/") and not n.endswith("/")}
        actual_payload = {str(p.relative_to(site)) for p in (site / "sglang").rglob("*")
                          if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
        _require(actual_payload == expected_payload, "Unpinned/missing installed SGLang payload")
        for name in archive.namelist():
            if not name.startswith("sglang/") or name.endswith("/"):
                continue
            path = _under(site, name)
            digest = hashlib.sha256()
            with archive.open(name) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            _require(sha256_file(path) == digest.hexdigest(), f"Installed SGLang payload mismatch: {name}")
    for name, digest in PATCHED_SOURCES.items():
        _require(sha256_file(_under(site, name)) == digest, f"Installed Pennyroyal patch mismatch: {name}")
    for name in ("bin/nvcc", "include/cuda.h", "include/cuda_runtime.h", "nvvm/libdevice/libdevice.10.bc"):
        _under(site / "nvidia/cu13", name)
    version = _run([str(python_executable), "-I", "-c",
                    "import sglang.version;print(sglang.version.__version__)"]).strip()
    _require(bool(version) and len(version) < 128, "Missing actual SGLang module version")
    return {**info, **installed, "cuda_home": str(site / "nvidia/cu13"), "sglang_module_version": version}


def install_qwen_runtime(assets: VerifiedQwenAssets, work_dir: str | Path, *, timeout_s: float = 780) -> Path:
    """Create a private venv from explicit local CPython and pinned wheel files."""
    _unchanged(assets)
    _require(math.isfinite(timeout_s) and timeout_s > 0, "Invalid install time budget")
    started = time.monotonic()
    root = _work_root(assets, work_dir)
    venv = root / ("venv-" + assets.manifest_sha256[:16])
    python = venv / "bin/python"
    marker = venv / "ggc-profile.json"
    marker_value = {"profile_id": PROFILE_ID, "manifest_sha256": assets.manifest_sha256}
    if venv.exists() or venv.is_symlink():
        _require(venv.is_dir() and not venv.is_symlink() and marker.is_file() and _json(marker) == marker_value,
                 "Existing runtime has no matching provenance; use a new work directory")
        verify_installed_runtime(assets, python)
        return python
    verify_python_runtime(assets, assets.python_executable)
    bundle = json.loads(assets._bundle_json)
    uv_wheel = _under(assets.wheelhouse_dir, bundle["_wheel_names"]["uv"])
    uv = root / ("uv-" + assets.manifest_sha256[:16])
    with zipfile.ZipFile(uv_wheel) as archive:
        members = [n for n in archive.namelist() if PurePosixPath(n).name == "uv" and not n.endswith("/")]
        _require(len(members) == 1, "Cannot identify bundled uv executable")
        binary = archive.read(members[0])
        _require(binary.startswith(b"\x7fELF"), "Bundled uv is not a Linux ELF")
    if uv.exists() or uv.is_symlink():
        _require(not uv.is_symlink() and uv.read_bytes() == binary, "Existing uv executable differs")
    else:
        with uv.open("xb") as out:
            out.write(binary)
        uv.chmod(0o700)
    remaining = timeout_s - (time.monotonic() - started)
    _require(remaining > 0, "Offline installation exhausted startup budget")
    _run([str(uv), "venv", "--python", str(assets.python_executable), str(venv)], timeout=min(60, remaining))
    remaining = timeout_s - (time.monotonic() - started)
    _require(remaining > 0, "Offline installation exhausted startup budget")
    _run([str(uv), "pip", "install", "--python", str(python), "--no-index", "--no-deps",
          "--find-links", str(assets.wheelhouse_dir / "wheels"),
          "-r", str(assets.wheelhouse_dir / "requirements.lock")], timeout=remaining)
    verify_installed_runtime(assets, python)
    marker.write_bytes(_canonical(marker_value) + b"\n")
    marker.chmod(0o444)
    return python


def _launch_environment(runtime: dict[str, Any], python: Path, work: Path) -> dict[str, str]:
    cuda = Path(runtime["cuda_home"])
    libdir = cuda / "lib"
    _require(libdir.is_dir(), "Bundled CUDA 13 library directory missing")
    lib64 = cuda / "lib64"
    if not lib64.exists() and not lib64.is_symlink():
        lib64.symlink_to("lib")
    _require(lib64.resolve() == libdir.resolve(), "Unexpected CUDA lib64 directory")
    for shared in sorted(libdir.glob("*.so.*")):
        link = libdir / re.sub(r"\.so\..*$", ".so", shared.name)
        if not link.exists() and not link.is_symlink():
            link.symlink_to(shared.name)
    _require((libdir / "libcudart.so").is_file(), "Bundled CUDA runtime linker library missing")
    driver = libdir / "libcuda.so"
    if not driver.exists():
        candidates = [p for directory in ("/usr/local/nvidia/lib64", "/usr/local/nvidia/lib",
                                           "/usr/lib/x86_64-linux-gnu", "/usr/lib64")
                      for p in sorted(Path(directory).glob("libcuda.so*")) if p.is_file()]
        _require(bool(candidates), "Host NVIDIA driver libcuda.so missing")
        _require(not driver.is_symlink(), "Broken CUDA driver link; use a clean runtime")
        driver.symlink_to(candidates[0].resolve())
    cxx = next((shutil.which(n) for n in ("g++-15", "g++-14", "g++-13", "g++-12", "g++-11", "g++")
                if shutil.which(n)), None)
    _require(cxx is not None, "Host C++ compiler missing")
    cc = shutil.which(Path(cxx).name.replace("g++", "gcc"))
    _require(cc is not None, "Matching host C compiler missing")
    cache = work / "cache"
    env = {
        **_OFFLINE_ENV,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_HOME": str(cuda), "CUDACXX": str(cuda / "bin/nvcc"),
        "PATH": f"{cuda}/bin:{python.parent}:/usr/local/bin:/usr/bin:/bin",
        "LD_LIBRARY_PATH": f"{cuda}/lib64:{cuda}/lib", "CC": cc, "CXX": cxx, "CUDAHOSTCXX": cxx,
        "TORCH_CUDA_ARCH_LIST": "12.0", "XDG_CACHE_HOME": str(cache),
        "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
        "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "TOKENIZERS_PARALLELISM": "false",
        "MAX_JOBS": "8", "CMAKE_BUILD_PARALLEL_LEVEL": "8", "FLASHINFER_NINJA_JOBS": "8",
        "FLASHINFER_NVCC_THREADS": "2", "TORCHINDUCTOR_COMPILE_THREADS": "8",
        "SGLANG_ENABLE_SM120_LOWM_BF16_GEMM": "1", "SGLANG_SM120_ONLINE_MXFP8": "0",
        "SGLANG_SM120_LOWM_FP8_WEIGHT": "0", "SGLANG_SM120_LM_HEAD_FP8": "0",
        "SGLANG_MAMBA_CONV_DTYPE": "bfloat16", "SGLANG_NUMA_BIND_V2": "false",
        "SGLANG_MAMBA_PREFILL_FINAL_ONLY": "1", "SGLANG_MAMBA_REFRESH_ON_UNLOCK": "1",
        "SGLANG_WEIGHT_LOADER_PREFETCH_LOOKAHEAD": "1",
        "SGLANG_MM_PREPROCESS_DEVICE": "cpu", "NUMPY_MADVISE_HUGEPAGE": "0",
    }
    for key, directory in {
        "HF_HOME": "huggingface", "TORCH_HOME": "torch", "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
        "TRITON_CACHE_DIR": "triton", "FLASHINFER_WORKSPACE_BASE": "flashinfer",
        "CUDA_CACHE_PATH": "cuda", "SGLANG_CACHE_DIR": "sglang", "SGLANG_JIT_CACHE_DIR": "sglang/jit",
    }.items():
        (cache / directory).mkdir(parents=True, exist_ok=True)
        env[key] = str(cache / directory)
    return env


def build_qwen_launch(assets: VerifiedQwenAssets, *, python_executable: str | Path,
                      work_dir: str | Path, port: int = 8001,
                      mtp_enabled: bool = True) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    """Prepare a verified C0 recipe, not a claim that GPU inference has succeeded."""
    _require(type(port) is int and 1 <= port <= 65535 and type(mtp_enabled) is bool,
             "Invalid launch port/MTP flag")
    _unchanged(assets)
    python, work = Path(python_executable).absolute(), _work_root(assets, work_dir)
    runtime = verify_installed_runtime(assets, python)
    view = prepare_draft_view(assets, work)
    env = _launch_environment(runtime, python, work)
    bundle = json.loads(assets._bundle_json)
    argv = [
        str(python), "-I", "-c", "from sglang.cli.main import main; main()", "serve",
        "--model-path", str(assets.model_dir), "--load-format", "safetensors",
        "--model-loader-extra-config", '{"enable_multithread_load":false}',
        "--served-model-name", assets.served_model, "--host", "127.0.0.1", "--port", str(port),
        "--tensor-parallel-size", "1", "--dtype", "bfloat16", "--quantization", "auto-round",
        "--kv-cache-dtype", "fp8_e4m3", "--mem-fraction-static", "0.94",
        "--context-length", "8192", "--page-size", "64", "--max-running-requests", "1",
        "--chunked-prefill-size", "8192", "--max-prefill-tokens", "16384",
        "--cuda-graph-max-bs-decode", "1", "--cuda-graph-bs-decode", "1",
        "--mamba-ssm-dtype", "bfloat16", "--max-mamba-cache-size", "8",
        "--mamba-radix-cache-strategy", "extra_buffer", "--mamba-track-interval", "64",
        "--mamba-backend", "flashinfer", "--linear-attn-decode-backend", "flashinfer",
        "--linear-attn-prefill-backend", "flashinfer", "--moe-runner-backend", "auto",
        "--ple-offload-embedding", "--trust-remote-code", "--mm-feature-transport", "cpu",
        "--image-processor-backend", "pil", "--reasoning-parser", "qwen3",
        "--tool-call-parser", "qwen3_coder",
        "--default-chat-template-kwargs", '{"enable_thinking":false}',
        "--limit-mm-data-per-request", '{"image":3,"video":0,"audio":0}',
        "--watchdog-timeout", "1800", "--schedule-policy", "lpm", "--warmups", "structured_output",
        "--enable-cache-report", "--enable-metrics", "--enable-request-time-stats-logging",
        "--weight-loader-prefetch-checkpoints", "--weight-loader-drop-cache-after-load",
        "--chat-template", str(assets.model_dir / "chat_template.jinja"),
    ]
    if mtp_enabled:
        argv += [
            "--gdn-mtp-cache-mode", "none", "--speculative-algorithm", "NEXTN",
            "--speculative-num-steps", "3", "--speculative-eagle-topk", "1",
            "--speculative-num-draft-tokens", "4", "--speculative-draft-model-path", str(view),
            "--speculative-draft-model-quantization", "compressed-tensors",
            "--speculative-moe-runner-backend", "auto", "--speculative-draft-kv-cache-dtype", "fp8_e4m3",
            "--speculative-accept-threshold-single", "1.0", "--speculative-accept-threshold-acc", "1.0",
            "--speculative-token-map", str(assets.wheelhouse_dir / bundle["_token_map"]),
        ]
    effective = {
        "context_length": 8192, "max_running_requests": 1, "max_images": 3,
        "enable_thinking": False, "dtype": "bfloat16", "quantization": "auto-round",
        "ple_offload_embedding": True, "kv_cache_dtype": "fp8_e4m3",
        "speculative_algorithm": "NEXTN" if mtp_enabled else None,
        "speculative_num_steps": 3 if mtp_enabled else None,
        "speculative_num_draft_tokens": 4 if mtp_enabled else None,
        "speculative_accept_threshold_single": 1.0 if mtp_enabled else None,
        "speculative_accept_threshold_acc": 1.0 if mtp_enabled else None,
    }
    server_expectations = {
        "version": runtime["sglang_module_version"], "model_path": str(assets.model_dir),
        "served_model_name": assets.served_model,
        **{k: v for k, v in effective.items() if k not in {"enable_thinking", "max_images"}
           and (mtp_enabled or not k.startswith("speculative_"))},
        "default_chat_template_kwargs": {"enable_thinking": False},
        "limit_mm_data_per_request": {"image": 3, "video": 0, "audio": 0},
        "speculative_algorithm": "NEXTN" if mtp_enabled else None,
    }
    if mtp_enabled:
        server_expectations.update(speculative_draft_model_path=str(view),
                                   speculative_draft_model_quantization="compressed-tensors")
    metadata = {
        **assets.verified_metadata, "effective": effective, "runtime": runtime,
        "endpoint": f"http://127.0.0.1:{port}", "work_dir": str(work),
        "argv": argv, "env_updates": env,
        "launch_fingerprint": hashlib.sha256(_canonical({"argv": argv, "env_updates": env})).hexdigest(),
        "server_expectations": server_expectations,
        "validation_level": "assets_and_runtime_verified_gpu_not_started",
        "c0": mtp_enabled, "control_variant": "c0_nextn" if mtp_enabled else "diagnostic_mtp_off",
    }
    return argv, env, metadata


def process_identity(pid: int, *, expected_env: dict[str, str] | None = None) -> dict[str, Any]:
    _require(type(pid) is int and pid > 0, "Invalid server PID")
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        argv = [s.decode() for s in cmdline if s]
        _require(fields[0] != "Z" and bool(argv), "Server process is not alive")
        identity = {"pid": pid, "start_ticks": fields[19], "cmdline": argv}
        if expected_env is not None:
            # Inspect only the public recipe keys; never return the process's
            # complete environment, which may contain credentials.
            entries = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            raw = {k: v for entry in entries if b"=" in entry for k, v in [entry.split(b"=", 1)]}
            actual = {key: raw.get(key.encode(), b"").decode() for key in expected_env}
            _require(all(key.encode() in raw and actual[key] == value for key, value in expected_env.items()),
                     "Server process environment differs from the verified recipe")
            _require(all(not key.decode(errors="replace").startswith(_RUNTIME_ENV_PREFIXES)
                         or key.decode(errors="replace") in expected_env for key in raw),
                     "Server process inherited an unpinned inference environment override")
            identity["environment"] = actual
        return identity
    except (OSError, UnicodeError, IndexError) as exc:
        raise QwenProfileError("Server process identity is unavailable") from exc


def verify_runtime_proof(proof_path: str | Path, assets: VerifiedQwenAssets, *,
                         endpoint: str, served_model: str) -> dict[str, Any]:
    """Validate a local startup receipt and its still-live process, not GPU quality."""
    proof = _json(Path(proof_path), max_bytes=4 * 1024 * 1024)
    parsed = urlsplit(endpoint)
    _require(parsed.scheme == "http" and parsed.hostname == "127.0.0.1"
             and parsed.path in {"", "/"} and not parsed.query and not parsed.fragment
             and parsed.username is None, "Proof endpoint must be a numeric loopback origin")
    _require(proof.get("schema_version") == PROOF_SCHEMA and proof.get("status") == "ready"
             and proof.get("profile_id") == PROFILE_ID
             and proof.get("model_id") == assets.model_id
             and proof.get("asset_manifest_sha256") == assets.manifest_sha256
             and proof.get("served_model") == served_model == assets.served_model
             and proof.get("endpoint", "").rstrip("/") == endpoint.rstrip("/"),
             "Startup proof identity/manifest/endpoint mismatch")
    launch = proof.get("launch", {})
    argv, env = launch.get("argv"), launch.get("env_updates")
    _require(isinstance(argv, list) and len(argv) > 5 and isinstance(env, dict), "Missing launch recipe")
    fingerprint = hashlib.sha256(_canonical({"argv": argv, "env_updates": env})).hexdigest()
    _require(launch.get("launch_fingerprint") == fingerprint, "Startup proof launch fingerprint mismatch")
    expected_argv, expected_env, expected = build_qwen_launch(
        assets, python_executable=argv[0], work_dir=launch.get("work_dir", ""),
        port=parsed.port or 80, mtp_enabled=launch.get("effective", {}).get("speculative_algorithm") == "NEXTN",
    )
    _require(argv == expected_argv and env == expected_env and launch.get("effective") == expected["effective"],
             "Startup proof does not describe the effective C0 recipe")
    process = proof.get("process", {})
    _require(process_identity(process.get("pid"), expected_env=expected_env) == process and process.get("cmdline") == argv,
             "Startup proof belongs to a stale/different process")
    _require(proof.get("observed_model_ids") == [assets.served_model], "Startup did not observe the expected served model")
    observed = proof.get("observed_server_identity")
    _require(isinstance(observed, dict) and isinstance(observed.get("model_info"), dict),
             "Startup proof omitted live server/model identity")
    verify_live_server_info(observed, assets, expected, model_info=observed["model_info"])
    return {**assets.verified_metadata, "runtime_proof_sha256": sha256_file(proof_path),
            "launch_fingerprint": fingerprint, "effective": expected["effective"],
            "runtime": expected["runtime"], "process": process, "endpoint": endpoint,
            "server_expectations": expected["server_expectations"],
            "observed_server_identity": observed, "c0": expected["c0"],
            "control_variant": expected["control_variant"],
            "validation_level": "live_local_process_and_startup_receipt"}


def verify_live_server_info(serverinfo: dict[str, Any], assets: VerifiedQwenAssets,
                            proof: dict[str, Any], *,
                            model_info: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compare resolved startup flags and, when supplied, live weight identity.

    The caller obtains HTTP JSON through the existing loopback-only transport.
    SGLang server_info describes startup config; model_info tracks weight updates.
    """
    _require(isinstance(serverinfo, dict) and isinstance(proof, dict), "Invalid live server information")
    expected = proof.get("server_expectations", {})
    _require(isinstance(expected, dict) and expected.get("served_model_name") == assets.served_model
             and expected.get("model_path") == str(assets.model_dir)
             and expected.get("default_chat_template_kwargs") == {"enable_thinking": False},
             "Missing verified C0 server expectations")
    observed = {}
    for name, value in expected.items():
        actual = serverinfo.get(name)
        if name.endswith("_path"):
            _require(isinstance(actual, str) and actual.startswith("/")
                     and Path(actual).resolve() == Path(value).resolve(), f"Live server path mismatch: {name}")
        elif name == "default_chat_template_kwargs":
            _require(isinstance(actual, dict) and actual.get("enable_thinking") is False,
                     "Live server has not disabled thinking")
        else:
            _require(actual == value and (type(actual) is type(value) or
                     type(actual) in (float, int) and type(value) in (float, int)),
                     f"Live server configuration mismatch: {name}")
        observed[name] = actual
    _require("startup_time" in serverinfo and serverinfo["startup_time"] is not None,
             "Live server omitted startup identity")
    observed["startup_time"] = serverinfo["startup_time"]
    if model_info is not None:
        _require(isinstance(model_info, dict), "Invalid live model information")
        for name in ("model_path", "tokenizer_path"):
            actual = model_info.get(name)
            _require(isinstance(actual, str) and actual.startswith("/")
                     and Path(actual).resolve() == assets.model_dir.resolve(), f"Live model path mismatch: {name}")
        _require(model_info.get("served_model_name") == assets.served_model
                 and model_info.get("model_type") == "qwen4_exp"
                 and model_info.get("architectures") == ["Qwen4ExpForConditionalGeneration"]
                 and model_info.get("has_image_understanding") is True
                 and model_info.get("load_format") == "safetensors",
                 "Live model identity/architecture/load format differs from profile")
        observed["model_info"] = {k: model_info.get(k) for k in (
            "model_path", "tokenizer_path", "served_model_name", "model_type", "architectures",
            "has_image_understanding", "load_format", "weight_version",
        )}
    previous = proof.get("observed_server_identity")
    if previous is not None:
        _require(previous == observed, "Live server identity changed since verified startup")
    return observed
