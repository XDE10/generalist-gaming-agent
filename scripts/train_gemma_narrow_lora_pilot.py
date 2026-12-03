#!/usr/bin/env python3
"""Gate and train an offline, three-frame Gemma BF16 q/o-only LoRA.

Run ``--help`` for the local evidence inputs. The manifest contains a source
SHA-256 to family-component map, a family-to-split map (train/validation/test),
their canonical JSON SHA-256 digests, and curated training samples. Each sample
contains three ordered {path, sha256, frame} observations, observed action
history, public marks, and a raw ggc_policy_v2 JSON target.

The semantic report contains model/split identity and semantic_errors /
evaluated_samples counts. The current-Executor report binds to the complete
manifest_sha and contains paired b/o2 scores and verified_samples keyed by
sample ID. Each sample receipt records the checked protocol action and a
successful on-grid dispatch at the matched checkpoint with positive gain.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "gemma_narrow_lora_v1.yaml"
MODEL_ID = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
PUBLIC_SCHEMA = "ggc_policy_v2"
PILOT_MAX_SAMPLES = 2048
TARGET_MODULES = ("q_proj", "o_proj")
SAMPLE_KINDS = {"failure_recovery", "anti_shortcut"}
GIB = 2**30
_EXECUTOR_SOURCES = (
    "src/chimera_agent.py", "src/action_ledger.py", "src/game_compiler/controller.py",
    "src/game_compiler/compiler.py", "src/game_compiler/dsl.py", "src/game_compiler/policy_engine.py",
    "src/game_compiler/skills.py", "src/game_compiler/safety_shield.py",
)

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _number(value: Any) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number: {value}")


def _read_object(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_strict_object,
                       parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def current_executor_sha() -> str:
    """Version the running Executor, Shield, and the imported protocol implementation."""
    from gga import inputs, protocol

    sources = {name: ROOT / name for name in _EXECUTOR_SOURCES}
    sources.update({"gga.inputs": Path(inputs.__file__), "gga.protocol": Path(protocol.__file__)})
    return canonical_sha256({
        name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name, path in sources.items()
    })


def _validate_config(config: dict[str, Any]) -> None:
    exact = {"model_id": MODEL_ID, "revision": REVISION, "precision": "bf16", "image_count": 3,
             "optimizer": "adamw", "micro_batch_size": 1, "epochs": 1, "use_cache": False,
             "gradient_checkpointing": True, "hard_vram_gib": 95}
    for key, expected in exact.items():
        value = config.get(key)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"config requires {key}={expected!r}")
    for key, limit in {"pilot_max_samples": PILOT_MAX_SAMPLES, "max_seq_length": 2048,
                       "gradient_accumulation_steps": 2048, "planning_vram_gib": 85,
                       "seed": 2**32 - 1}.items():
        value = config.get(key)
        minimum = 2 if key == "pilot_max_samples" else 1
        if type(value) is not int or not (minimum <= value <= limit):
            raise ValueError(f"config {key} must be an integer in {minimum}..{limit}")
    for key in ("min_semantic_error_rate", "warmup_fraction", "learning_rate"):
        value = config.get(key)
        if not _number(value) or not 0 < value < 1:
            raise ValueError(f"invalid config {key}")
    weight_decay = config.get("weight_decay")
    if not _number(weight_decay) or not 0 <= weight_decay < 1:
        raise ValueError("invalid config weight_decay")
    lora = config.get("lora")
    if not isinstance(lora, dict) or lora.get("rank") != 16 or lora.get("alpha") != 32:
        raise ValueError("config requires LoRA rank 16 and alpha 32")
    if type(lora["rank"]) is not int or type(lora["alpha"]) is not int:
        raise ValueError("config LoRA rank and alpha must be integers")
    if lora.get("target_modules") != list(TARGET_MODULES):
        raise ValueError("config LoRA targets must be q_proj and o_proj")
    dropout = lora.get("dropout")
    if not _number(dropout) or not 0 <= dropout < 1:
        raise ValueError("config LoRA dropout must be in [0, 1)")


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    import yaml

    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config must be a YAML mapping")
    _validate_config(config)
    return config


def _provenance_ok(manifest: dict[str, Any]) -> bool:
    graph, split = manifest.get("source_graph"), manifest.get("split")
    if not isinstance(graph, dict) or not isinstance(split, dict) or not graph or not split:
        return False
    if any(not _is_sha256(source) or not isinstance(family, str) or not family.strip()
           for source, family in graph.items()):
        return False
    if set(graph.values()) != set(split) or any(value not in ("train", "validation", "test") for value in split.values()):
        return False
    return ("train" in split.values() and "validation" in split.values()
            and manifest.get("source_graph_sha") == canonical_sha256(graph)
            and manifest.get("split_sha") == canonical_sha256(split))


def _check_sample(sample: Any, graph: dict, split: dict) -> tuple[str, int, str]:
    from game_compiler.compiler import _validate_compiled_policy, decode_json_output
    from game_compiler.contracts import FrameStamp
    from gga.protocol import validate

    if not isinstance(sample, dict):
        raise ValueError("sample must be an object")
    sample_id, source, kind = (sample.get(key) for key in ("sample_id", "source_sha", "kind"))
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("sample_id is required")
    if not _is_sha256(source) or source not in graph or split[graph[source]] != "train":
        raise ValueError("sample belongs to a held-out or unknown source family")
    if kind not in ("failure_recovery", "anti_shortcut"):
        raise ValueError("sample must be failure recovery or anti-shortcut")
    frames = sample.get("frames")
    if not isinstance(frames, list) or len(frames) != 3:
        raise ValueError("three local frames are required")
    latest_frame = -1
    for row in frames:
        if (not isinstance(row, dict) or set(row) != {"frame", "path", "sha256"}
                or not isinstance(row["path"], str) or not row["path"] or not _is_sha256(row["sha256"])
                or type(row["frame"]) is not int or row["frame"] <= latest_frame):
            raise ValueError("frame paths, SHA-256s, and strictly increasing indices are required")
        _relative_file(row["path"])
        latest_frame = row["frame"]
    marks, history = sample.get("marks"), sample.get("action_history")
    if (not isinstance(marks, list) or not marks or any(not isinstance(mark, str) or not mark for mark in marks)
            or len(marks) != len(set(marks)) or not isinstance(history, list)):
        raise ValueError("samples require public marks and observed action history")
    last_action_frame = -1
    for action in history:
        if (not isinstance(action, dict) or set(action) != {"frame", "tool", "params", "viewport"}
                or type(action["frame"]) is not int or not last_action_frame < action["frame"] <= latest_frame):
            raise ValueError("history must contain chronological observed actions through the last image")
        _validate_action({key: action[key] for key in ("tool", "params", "viewport")}, validate)
        last_action_frame = action["frame"]
    raw = sample.get("assistant_json")
    if not isinstance(raw, str):
        raise ValueError("assistant_json must be raw JSON text")
    doc = decode_json_output(raw)
    roles = doc.get("roles")
    if (not isinstance(roles, dict) or not roles or not set(roles) <= set(marks)
            or any(not isinstance(role, str) for role in roles.values())):
        raise ValueError("assistant roles must use visible public marks with plain role values")
    targets = tuple({"handle_id": mark, "visible": True} for mark in marks)
    _validate_compiled_policy(raw, FrameStamp(0, 0, latest_frame), targets)
    public = _public_observation(sample)
    public["marks"] = sorted(marks)
    public["image_sha256s"] = [row["sha256"] for row in frames]
    return sample_id, latest_frame, canonical_sha256(public)


def _relative_file(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or path.anchor or ".." in path.parts or not path.name or ":" in value or "\\" in value:
        raise ValueError("asset paths must be local, portable relative paths")
    return path


def _validate_action(action: Any, validator: Any) -> str:
    if not isinstance(action, dict) or set(action) != {"tool", "params", "viewport"}:
        raise ValueError("expected tool/params/viewport action program")
    tool, viewport = action["tool"], action["viewport"]
    if (not isinstance(tool, str) or not isinstance(action["params"], dict)
            or not isinstance(viewport, list) or len(viewport) != 2
            or any(type(value) is not int or value < 1 for value in viewport)):
        raise ValueError("invalid protocol action program")
    validator(tool, action["params"], *viewport)
    return tool


def _verified_recovery(evidence: Any, source_frame: int) -> bool:
    from action_ledger import receipt_status
    from gga.protocol import validate

    if not isinstance(evidence, dict):
        return False
    b, o2 = evidence.get("baseline_score"), evidence.get("teacher_score")
    receipt = evidence.get("receipt")
    if (evidence.get("checkpoint_match") is not True or not _number(b) or not _number(o2) or o2 <= b
            or not isinstance(receipt, dict) or receipt.get("dropped")):
        return False
    try:
        tool = _validate_action(evidence.get("action_program"), validate)
        through_frame = (source_frame // 4 + 1) * 4
        return tool != "skip" and receipt_status(receipt, tool, source_frame, 4, through_frame)[0] is True
    except (ValueError, TypeError, KeyError):
        return False


def _pilot_passed(report: Any, manifest: dict, executor_sha: str, cap: int) -> bool:
    if not isinstance(report, dict) or report.get("pilot_passed") is not True:
        return False
    for key, expected in {"model_id": MODEL_ID, "revision": REVISION, "executor_sha": executor_sha,
                          "source_graph_sha": manifest.get("source_graph_sha"),
                          "split_sha": manifest.get("split_sha")}.items():
        if report.get(key) != expected:
            return False
    count, deltas = report.get("training_samples"), report.get("heldout_seed_deltas")
    return (type(count) is int and len(SAMPLE_KINDS) <= count <= cap and _is_sha256(report.get("pilot_manifest_sha"))
            and _is_sha256(report.get("adapter_sha256")) and isinstance(deltas, dict) and len(deltas) >= 2
            and all(_number(delta) and delta > 0 for delta in deltas.values()))


def check_lora_prerequisites(
    config: dict[str, Any], semantic_error_report: dict[str, Any] | None,
    teacher_report: dict[str, Any] | None, manifest: dict[str, Any] | None, *,
    allow_full_scale: bool = False, pilot_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify prerequisite evidence on CPU before importing the training stack."""
    _validate_config(config)
    failures: list[str] = []
    details: dict[str, str] = {}
    rate = None
    manifest = manifest if isinstance(manifest, dict) else {}
    provenance_ok = _provenance_ok(manifest)
    if not provenance_ok:
        failures.append("family_holdout_provenance_invalid")
    if manifest.get("public_schema") != PUBLIC_SCHEMA:
        failures.append("public_schema_mismatch")
    identity = {key: manifest.get(key) for key in ("source_graph_sha", "split_sha")}

    if not isinstance(semantic_error_report, dict):
        failures.append("semantic_error_report_missing")
    else:
        errors, evaluated = (semantic_error_report.get(key) for key in ("semantic_errors", "evaluated_samples"))
        expected = {"model_id": MODEL_ID, "revision": REVISION, **identity}
        if (any(semantic_error_report.get(key) != value for key, value in expected.items())
                or type(errors) is not int or type(evaluated) is not int or not 0 <= errors <= evaluated or evaluated == 0):
            failures.append("semantic_error_report_invalid")
        else:
            rate = errors / evaluated
            if rate <= config["min_semantic_error_rate"]:
                failures.append("semantic_error_rate_below_threshold")

    samples = manifest.get("samples")
    sample_count = len(samples) if isinstance(samples, list) else 0
    if sample_count == 0:
        failures.append("samples_missing")
    cap = config["pilot_max_samples"]
    over_budget = sample_count > cap
    if over_budget and not allow_full_scale:
        failures.append("pilot_sample_cap_exceeded")
    executor_sha = None
    if isinstance(teacher_report, dict):
        try:
            executor_sha = current_executor_sha()
        except (ImportError, OSError) as exc:
            failures.append("executor_unavailable")
            details["executor"] = str(exc)
        if executor_sha is None or teacher_report.get("executor_sha") != executor_sha:
            failures.append("teacher_executor_mismatch")
        if teacher_report.get("manifest_sha") != canonical_sha256(manifest):
            failures.append("teacher_manifest_mismatch")
        b, o2 = teacher_report.get("b"), teacher_report.get("o2")
        if not _number(b) or not _number(o2) or o2 <= b:
            failures.append("teacher_o2_not_above_baseline")
    else:
        failures.append("teacher_report_missing")
    if allow_full_scale and not (executor_sha and _pilot_passed(pilot_report, manifest, executor_sha, cap)):
        failures.append("pilot_pass_evidence_required")

    if sample_count and provenance_ok and (not over_budget or not failures) and executor_sha is not None:
        verified = teacher_report.get("verified_samples")
        if not isinstance(verified, dict):
            failures.append("teacher_sample_receipts_missing")
            verified = {}
        seen: set[str] = set()
        observations: set[str] = set()
        kinds: set[str] = set()
        sample_errors = []
        receipt_errors = []
        for index, sample in enumerate(samples):
            try:
                sample_id, latest, observation = _check_sample(sample, manifest["source_graph"], manifest["split"])
                if sample_id in seen:
                    raise ValueError("duplicate sample ID")
                if observation in observations:
                    raise ValueError("duplicate public training observation")
                seen.add(sample_id)
                observations.add(observation)
                kinds.add(sample["kind"])
                if not _verified_recovery(verified.get(sample_id), latest):
                    receipt_errors.append(index)
            except (ValueError, TypeError, KeyError, ImportError, OverflowError) as exc:
                sample_errors.append(f"sample {index}: {exc}")
        if sample_errors:
            failures.append("sample_manifest_invalid")
            details["samples"] = "; ".join(sample_errors[:5])
        if kinds != SAMPLE_KINDS:
            failures.append("missing_curated_sample_kind")
        if receipt_errors or verified.keys() != seen:
            failures.append("teacher_sample_not_executable")
            details["receipts"] = f"{len(receipt_errors)} missing/invalid sample receipts; verified IDs must match samples"

    return {"passed": not failures, "failures": failures, "details": details, "sample_count": sample_count,
            "pilot_cap": cap, "semantic_error_rate": rate, "executor_sha": executor_sha,
            "train_manifest_hash": canonical_sha256(manifest), **identity}


def _frame_file(root: Path, name: str) -> Path:
    path = (root / _relative_file(name)).resolve()
    if not path.is_relative_to(root):
        raise ValueError("frame file resolves outside the dataset directory")
    return path


def _verify_frame_assets(root: Path, samples: list[dict]) -> dict[str, Path]:
    checks: dict[str, str] = {}
    for sample in samples:
        for row in sample["frames"]:
            name, expected = row["path"], row["sha256"]
            if checks.setdefault(name, expected) != expected:
                raise ValueError(f"conflicting frame hashes for {name!r}")

    def verify(entry: tuple[str, str]) -> tuple[str, Path]:
        name, expected = entry
        path = _frame_file(root, name)
        if _sha256_file(path) != expected:
            raise ValueError(f"frame SHA-256 mismatch for {name!r}")
        return name, path

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        return dict(pool.map(verify, checks.items()))


def _load_images(sample: dict, frame_files: dict[str, Path]) -> list[Any]:
    from io import BytesIO

    from PIL import Image

    images = []
    for row in sample["frames"]:
        data = frame_files[row["path"]].read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"frame contents changed after verification: {row['path']!r}")
        with Image.open(BytesIO(data)) as image:
            images.append(image.convert("RGB"))
    return images


def _public_observation(sample: dict) -> dict:
    latest = sample["frames"][-1]["frame"]
    return {
        "frame_offsets": [row["frame"] - latest for row in sample["frames"]],
        "observed_actions": [
            {"frames_ago": latest - row["frame"], "tool": row["tool"], "params": row["params"]}
            for row in sample["action_history"]
        ],
        "marks": sample["marks"],
    }


def _training_prompt(processor: Any, sample: dict) -> str:
    from game_compiler.compiler import SYSTEM_PROMPT_POLICY_V2, apply_native_template

    public = _public_observation(sample)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_POLICY_V2},
        {"role": "user", "content": [
            *({"type": "image"} for _ in sample["frames"]),
            {"type": "text", "text": json.dumps(public, ensure_ascii=False, separators=(",", ":"))},
        ]},
    ]
    return apply_native_template(processor, messages, "gemma4")


def _encode_training_sample(
    sample: dict, images: list[Any], processor: Any, config: dict, torch: Any,
) -> tuple[dict, int]:
    from game_compiler.compiler import _visual_token_count, decode_json_output

    prompt = _training_prompt(processor, sample)
    batch = dict(processor(text=[prompt], images=images, return_tensors="pt"))
    visual_tokens = _visual_token_count(batch, processor, None)
    if visual_tokens is None or "pixel_values" not in batch or int(batch["pixel_values"].shape[0]) != 3:
        raise ValueError("Gemma processor must encode all three images and expose their soft-token count")

    # Append the target directly at the frozen template's generation boundary.
    # Its independently encoded IDs leave every prompt/image token masked.
    reply = json.dumps(decode_json_output(sample["assistant_json"]), separators=(",", ":"), ensure_ascii=False)
    target = processor.tokenizer(reply, add_special_tokens=False, return_tensors="pt")["input_ids"]
    if target.numel() == 0 or any(token in processor.tokenizer.all_special_ids for token in target[0].tolist()):
        raise ValueError("assistant target must encode JSON text only")
    prompt_ids = batch["input_ids"]
    length = prompt_ids.shape[1] + target.shape[1]
    if length > config["max_seq_length"]:
        raise ValueError(f"sample {sample['sample_id']!r} needs {length} tokens ({visual_tokens} visual); cap is "
                         f"{config['max_seq_length']}")
    batch["input_ids"] = torch.cat((prompt_ids, target), dim=1)
    batch["labels"] = torch.cat((torch.full_like(prompt_ids, -100), target), dim=1)
    for key, fill in (("attention_mask", 1), ("mm_token_type_ids", 0), ("token_type_ids", 0)):
        if key in batch:
            row = batch[key]
            batch[key] = torch.cat((row, row.new_full(target.shape, fill)), dim=1)
    return batch, visual_tokens


def _encode_samples(samples: list[dict], processor: Any, frame_files: dict, config: dict, torch: Any):
    # Keep only the next decoded triplet resident while the caller processes this one.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(_load_images, samples[0], frame_files)
        for index, sample in enumerate(samples):
            images = pending.result()
            if index + 1 < len(samples):
                pending = pool.submit(_load_images, samples[index + 1], frame_files)
            yield _encode_training_sample(sample, images, processor, config, torch)


def _attention_targets(model: Any, torch: Any) -> dict[str, list[int]]:
    shape_profile = model.config.text_config.layer_types
    if len(shape_profile) != 30 or shape_profile.count("full_attention") != 5:
        raise RuntimeError("Gemma text layer count changed from the frozen 25 sliding + 5 full layers")
    expected = {}
    for index, kind in enumerate(shape_profile):
        hidden, attention = 2816, 8192 if kind == "full_attention" else 4096
        if kind not in {"full_attention", "sliding_attention"}:
            raise RuntimeError(f"unrecognized Gemma attention layer {kind!r}")
        prefix = f"model.language_model.layers.{index}.self_attn"
        expected[f"{prefix}.q_proj"] = [attention, hidden]
        expected[f"{prefix}.o_proj"] = [hidden, attention]
    modules = dict(model.named_modules())
    for name, shape in expected.items():
        module = modules.get(name)
        if (not isinstance(module, torch.nn.Linear) or list(module.weight.shape) != shape
                or module.weight.dtype != torch.bfloat16):
            raise RuntimeError(f"missing or unexpected BF16 projection {name}: expected {shape}")
    return expected


def _build_adapter(model: Any, config: dict, torch: Any, peft: Any) -> tuple[Any, list, dict]:
    targets = _attention_targets(model, torch)
    lora = config["lora"]
    # A full-name regex excludes identically named vision projections.
    target_pattern = "|".join(re.escape(name) for name in targets)
    model.requires_grad_(False)
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_config = peft.LoraConfig(r=lora["rank"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                 target_modules=target_pattern, bias="none", revision=REVISION)
    model = peft.get_peft_model(model, lora_config, autocast_adapter_dtype=False)
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    expected = {
        f"base_model.model.{name}.lora_{adapter}.default.weight": shape
        for name, (rows, cols) in targets.items()
        for adapter, shape in (("A", (lora["rank"], cols)), ("B", (rows, lora["rank"])))
    }
    if set(trainable) != set(expected) or any(
        tuple(param.shape) != expected[name] or param.dtype != torch.bfloat16 for name, param in trainable.items()
    ):
        raise RuntimeError("PEFT trainable weights differ from the exact BF16 q/o-only projection inventory")
    if sum(param.numel() for param in trainable.values()) != 7_290_880:
        raise RuntimeError("PEFT trainable parameter count changed from the registered 7,290,880")
    model.train()
    return model, list(trainable.values()), targets


def _used_gib(torch: Any, initial_bytes: int) -> float:
    free, total = torch.cuda.mem_get_info(0)
    peak = torch.cuda.max_memory_reserved(0) + initial_bytes
    return max(total - free, peak) / GIB


def _check_vram(torch: Any, initial_bytes: int, config: dict, stage: str) -> float:
    used = _used_gib(torch, initial_bytes)
    if used > config["hard_vram_gib"]:
        raise RuntimeError(f"{stage}: GPU residency {used:.2f} GiB exceeds the hard cap")
    if used > config["planning_vram_gib"]:
        raise RuntimeError(f"{stage}: GPU residency {used:.2f} GiB exceeds the training planning limit")
    return used


def _backward(model: Any, batch: dict, group_size: int, torch: Any) -> float:
    gpu_batch = {key: value.to(device="cuda:0", dtype=torch.bfloat16) if value.is_floating_point()
                 else value.to(device="cuda:0") for key, value in batch.items()}
    loss = model(**gpu_batch, use_cache=False).loss
    if loss is None or not torch.isfinite(loss).item():
        raise RuntimeError("Gemma produced nonfinite or missing assistant-only loss")
    (loss / group_size).backward()
    return float(loss.detach().item())


def _train(args: argparse.Namespace, config: dict, report: dict, samples: list[dict], frame_files: dict) -> None:
    from game_compiler.compiler import _load_offline_vlm, require_kaggle_blackwell

    if __package__:
        from .eval_gemma_mtp_paired import _asset_identity, _disable_network
    else:
        from eval_gemma_mtp_paired import _asset_identity, _disable_network

    if args.output_dir.exists():
        raise ValueError("--output-dir must be a new directory")
    if args.output_dir.resolve().is_relative_to(ROOT / "data"):
        raise ValueError("training output must be outside data/")
    code_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                 text=True, timeout=5, check=True).stdout.strip()
    model_dir = args.model_dir.resolve(strict=True)
    lock = _read_object(args.model_lock)
    model_sha = _asset_identity(model_dir, lock, "model")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    _disable_network()

    import peft
    import torch
    import transformers

    gpu = require_kaggle_blackwell(torch)
    free, total = torch.cuda.mem_get_info(0)
    initial_bytes = total - free
    if initial_bytes > 2 * GIB:
        raise RuntimeError("training requires a dedicated G4 after inference services exit")
    # Leave the driver/context outside the PyTorch allocator budget.
    fraction = min(1.0, (config["hard_vram_gib"] * GIB - initial_bytes) / total)
    if fraction <= 0 or free < config["planning_vram_gib"] * GIB:
        raise RuntimeError("G4 must have at least the planning budget free after inference services exit")
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    torch.manual_seed(config["seed"])
    random.Random(config["seed"]).shuffle(samples)
    processor, model, residency = _load_offline_vlm(model_dir, torch, quantization="bf16")
    _check_vram(torch, initial_bytes, config, "BF16 load")
    model, trainable, targets = _build_adapter(model, config, torch, peft)

    # Find measured multimodal sequence maxima before optimizer updates.
    longest = most_visual = None
    max_tokens = max_visual_tokens = planned_tokens = 0
    for batch, visual_tokens in _encode_samples(samples, processor, frame_files, config, torch):
        tokens = int(batch["input_ids"].shape[1])
        planned_tokens += tokens
        if tokens > max_tokens:
            longest, max_tokens = batch, tokens
        if visual_tokens > max_visual_tokens:
            most_visual, max_visual_tokens = batch, visual_tokens
    del batch
    probe_peaks = []
    probe_started = time.perf_counter()
    print(json.dumps({"stage": "probe", "processed_tokens_planned": planned_tokens,
                      "max_seq_tokens": max_tokens, "max_visual_tokens": max_visual_tokens}), file=sys.stderr, flush=True)
    probe_batches = (longest,) if longest is most_visual else (longest, most_visual)
    probe_tokens = sum(int(batch["input_ids"].shape[1]) for batch in probe_batches)
    for probe in probe_batches:
        _backward(model, probe, 1, torch)
        torch.cuda.synchronize()
        probe_peaks.append(_check_vram(torch, initial_bytes, config, "forward/backward probe"))
        model.zero_grad(set_to_none=True)
    del longest, most_visual, probe_batches, probe
    probe_seconds = time.perf_counter() - probe_started
    print(json.dumps({"stage": "probe_passed", "peak_vram_gib": max(probe_peaks),
                      "estimated_training_seconds": planned_tokens * probe_seconds / probe_tokens}),
          file=sys.stderr, flush=True)
    torch.manual_seed(config["seed"])

    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    accumulation = config["gradient_accumulation_steps"]
    total_updates = math.ceil(len(samples) / accumulation)
    warmup = min(total_updates - 1, math.ceil(total_updates * config["warmup_fraction"]))
    scheduler = transformers.get_linear_schedule_with_warmup(optimizer, warmup, total_updates)
    total_loss = 0.0
    started = time.perf_counter()
    peak_vram = max(probe_peaks)
    for index, (batch, _) in enumerate(_encode_samples(samples, processor, frame_files, config, torch)):
        group_start = (index // accumulation) * accumulation
        group_size = min(accumulation, len(samples) - group_start)
        total_loss += _backward(model, batch, group_size, torch)
        if (index - group_start + 1) == group_size:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        peak_vram = max(peak_vram, _check_vram(torch, initial_bytes, config, "training"))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started

    # Preserve the portable hub identity even though loading used a local mount.
    model.peft_config["default"].base_model_name_or_path = MODEL_ID
    report.update({"status": "trained_pending_holdout_evaluation", "model_id": MODEL_ID, "revision": REVISION,
                   "model_files_sha256": model_sha,
                   "code_commit": code_commit, "seed": config["seed"], "named_modules": targets,
                   "trainable_parameters": sum(param.numel() for param in trainable), "config": config,
                   "chat_template_sha256": canonical_sha256(processor.chat_template),
                   "gpu": gpu, "residency": residency, "peak_vram_gib": peak_vram,
                   "processed_tokens": planned_tokens, "max_seq_tokens": max_tokens,
                   "max_visual_tokens": max_visual_tokens, "optimizer_steps": total_updates,
                   "probe_seconds": probe_seconds, "probe_tokens_per_second": probe_tokens / probe_seconds,
                   "training_seconds": seconds,
                   "processed_tokens_per_second": planned_tokens / seconds, "mean_microbatch_loss": total_loss / len(samples),
                   "observed_versions": {"torch": torch.__version__, "cuda": torch.version.cuda,
                                         "transformers": transformers.__version__, "peft": peft.__version__}})
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gemma-pilot-", dir=args.output_dir.parent) as staging:
        checkpoint = Path(staging) / "checkpoint"
        model.save_pretrained(checkpoint, safe_serialization=True, save_embedding_layers=False)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(0),
                    "completed_samples": len(samples), "updates": total_updates}, checkpoint / "training_state.pt")
        report["weights_sha"] = _sha256_file(checkpoint / "adapter_model.safetensors")
        (checkpoint / "training_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.output_dir.exists():
            raise ValueError("--output-dir already exists")
        checkpoint.rename(args.output_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON dataset manifest; frame paths are relative to it")
    parser.add_argument("--semantic-error-report", type=Path, help="JSON semantic error counts for the pinned backbone and split")
    parser.add_argument("--teacher-report", type=Path, help="JSON paired B/O2 scores and current-Executor receipts")
    parser.add_argument("--dry-run-gate", action="store_true", help="verify evidence and frame hashes on CPU only")
    parser.add_argument("--allow-full-scale", action="store_true", help="requires independently evaluated pilot pass evidence")
    parser.add_argument("--pilot-report", type=Path, help="JSON pilot_passed, training_samples, pilot_manifest_sha, adapter_sha256, "
                        "heldout_seed_deltas, and matching model/Executor/source/split identities")
    parser.add_argument("--model-dir", type=Path, help="local locked Gemma model snapshot (training mode)")
    parser.add_argument("--model-lock", type=Path, help="JSON {model_id, revision, files: {relative_path: sha256}} (training mode)")
    parser.add_argument("--output-dir", type=Path, help="new adapter/checkpoint output directory (training mode)")
    args = parser.parse_args(argv)
    report: dict[str, Any] = {"passed": False, "status": "prerequisites_failed"}
    try:
        config = load_config(args.config)
        manifest = _read_object(args.manifest)
        report.update(check_lora_prerequisites(
            config, _read_object(args.semantic_error_report), _read_object(args.teacher_report), manifest,
            allow_full_scale=args.allow_full_scale, pilot_report=_read_object(args.pilot_report),
        ))
        if report["passed"]:
            try:
                frame_files = _verify_frame_assets(args.manifest.resolve().parent, manifest["samples"])
            except (OSError, ValueError) as exc:
                report.update(passed=False)
                report["failures"].append("frame_assets_invalid")
                report["details"]["frames"] = str(exc)
            else:
                report["verified_frame_assets"] = len(frame_files)
        if report["passed"] and args.dry_run_gate:
            report["status"] = "gate_passed"
        elif report["passed"]:
            if args.model_dir is None or args.model_lock is None or args.output_dir is None:
                raise ValueError("training requires --model-dir, --model-lock, and --output-dir")
            report["status"] = "training_failed"
            _train(args, config, report, list(manifest["samples"]), frame_files)
    except (OSError, ValueError, RuntimeError, ImportError, OverflowError, subprocess.SubprocessError) as exc:
        report["passed"] = False
        if report["status"] != "prerequisites_failed":
            report["status"] = "training_failed"
        report.setdefault("failures", []).append("training_failed" if report["status"] == "training_failed" else "invalid_input")
        report["error"] = str(exc)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
