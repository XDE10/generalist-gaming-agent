"""Offline Track C benchmark with a smoke test that needs no model or CUDA."""
from __future__ import annotations

import gc
import hashlib
import io
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path, PurePosixPath
from threading import Event
from typing import Any, Callable, Collection, Mapping

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_compile_requests import (
    CALIBRATION_NAME, CALIBRATION_WARMUP_COUNT, CROP_BOXES, SAMPLE_DIR, SAMPLE_NAME,
)
from src.game_compiler.compiler import (
    DEFAULT_MAX_VISUAL_TOKENS, MAX_OUTPUT_TOKENS, VLM_QUANTIZATIONS, _VisualTokenBudgetError,
    _TokenClock, _check_device_residency, _current_target_expiries, _encode_visual_prompt, _load_offline_vlm,
    apply_native_template, compiler_messages, contains_raw_coordinates, decode_generated_output,
    decode_json_output, deterministic_repair, resolve_model_family,
)
from src.game_compiler.contracts import CompileRequest, FrameStamp, FrameView, TriState
from src.game_compiler.cpg_v3_prompt import (
    PROMPT_VERSION as CPG_V3_PROMPT_VERSION, build_cpg_v3_messages, cpg_v3_few_shot_examples,
    repair_cpg_v3_json_report,
)
from src.game_compiler.dsl import ALLOWED_FACTS, DSLValidationError, _parse_predicates, _parse_step, parse_validate
from src.game_compiler.skills import SKILL_CATALOG
from src.game_compiler.som import (
    cpg_eval_messages,
    evaluate_role_predictions,
    render_som,
    validate_cpg_eval_response,
)
from src.game_forge.wild_corpus import DIALOGUE_MODAL, FORGE_MODAL_POOL, WILD_POOL
from src.telemetry_json import dumps as report_json_dumps

MAX_NEW_TOKENS = MAX_OUTPUT_TOKENS
FORMAL_COUNT = 200
WILD_MINIMUM = 300
WILD_DATASET_VERSION = "ggc_multimodal_v2"
WILD_MANIFEST_NAME = "compile_requests_v2_multimodal.jsonl"
WILD_CALIBRATION_NAME = "compile_requests_v2_calibration_11.jsonl"
WILD_CATEGORIES = frozenset({"menu_ambiguity", "dialog_modal", "static_board", "continuous_action", "low_contrast_icon_only"})
WILD_REQUIRED_CATEGORIES = WILD_CATEGORIES - {"dialog_modal"}
FIRST_PASS_METRICS = (
    "raw_json_parse_pass", "dsl_schema_pass", "skill_parameter_pass", "no_coordinate_violation_pass",
    "fact_whitelist_pass", "postcondition_completeness", "total_first_pass_compliance",
)
FORMAL_PROFILES = ((42, "zero_shot"), (43, "three_shot"), (44, "three_shot"))
GIB = 1024**3
CPG_V3_CORPUS = ROOT / "runs" / "cpg_eval_48.tar.gz"
CPG_V3_ARMS = ("plain", "som")

OBSERVE_PLAN = {
    "schema_version": "ggc_dsl_v1",
    "plan_version": 1,
    "ttl_frames": 24,
    "primary": {
        "option_id": "observe_scene",
        "goal": "Observe until gameplay is confirmed",
        "steps": [{"op": "observe_until", "args": {"wait_fact": "gameplay_confirmed"}, "max_frames": 8}],
        "postconditions": [{"fact": "gameplay_confirmed", "expected": "TRUE"}],
    },
}

def _read_rows(manifest: Path, expected_count: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if (expected_count is not None and len(rows) != expected_count) or not rows or len({row["request_id"] for row in rows}) != len(rows):
        raise ValueError(f"Expected {expected_count} unique requests in {manifest}")
    return rows


def _row_pool(row: dict) -> str:
    return row.get("source_pool", WILD_POOL if row.get("dataset_version") == WILD_DATASET_VERSION else "frozen_fixture")


def read_manifest(manifest: Path, expected_count: int | None = None) -> list[dict[str, Any]]:
    rows = _read_rows(manifest, expected_count)
    from src.game_forge.wild_corpus import validate_grouped_splits

    validate_grouped_splits(rows)
    versions = {row.get("dataset_version", "v1") for row in rows}
    if versions == {WILD_DATASET_VERSION}:
        minimum = WILD_MINIMUM if expected_count is None else expected_count
        wild = [row for row in rows if _row_pool(row) == WILD_POOL]
        categories = {row["category"] for row in wild}
        missing = WILD_REQUIRED_CATEGORIES - categories if expected_count is None else set()
        unknown = categories - WILD_CATEGORIES
        supplement = [row for row in rows if _row_pool(row) != WILD_POOL]
        if any(
            _row_pool(row) != FORGE_MODAL_POOL or row["category"] != DIALOGUE_MODAL
            or row.get("capture", {}).get("evaluation_only") is not True
            or row["capture"].get("source_forge_catalog") not in {"main", "blindspot"}
            or not row["capture"].get("source_file", "").startswith(f"memory://{FORGE_MODAL_POOL}/")
            for row in supplement
        ):
            raise ValueError(f"Unexpected Forge source pool or provenance in {manifest}")
        wrong_wild_source = any(str(row.get("capture", {}).get("source_file", "")).startswith(
            f"memory://{FORGE_MODAL_POOL}/") for row in wild)
        wild_count_minimum = WILD_MINIMUM if expected_count is None else 0
        if len(rows) < minimum or len(wild) < wild_count_minimum or missing or unknown or wrong_wild_source:
            raise ValueError(
                f"Expected at least {minimum} wild requests, found {len(rows)}. "
                f"Missing categories={sorted(missing)}, unknown categories={sorted(unknown)}"
            )
        if supplement:
            for field, owner in (("image_sha256", None), ("pixel_sha256", "capture"), ("source_sha256", "capture")):
                values = [(row if owner is None else row.get(owner, {})).get(field) for row in rows]
                if not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in values):
                    raise ValueError(f"Missing screenshot identity in augmented corpus: {field}")
                if len(set(values)) != len(rows):
                    raise ValueError(f"Duplicate screenshot in augmented corpus: {field}")
        return rows
    if versions != {"v1"}:
        raise ValueError(f"Unknown or mixed corpus version in {manifest}: {versions}")
    expected_count = FORMAL_COUNT if expected_count is None else expected_count
    counts = Counter(row["category"] for row in rows)
    expected_categories = dict.fromkeys(CROP_BOXES, expected_count // len(CROP_BOXES))
    if len(rows) != expected_count or counts != expected_categories:
        raise ValueError(f"Unexpected scenario distribution in {manifest}: {dict(counts)}")
    return rows


def read_calibration_manifest(manifest: Path, formal_rows: list[dict]) -> list[dict[str, Any]]:
    rows = _read_rows(manifest, CALIBRATION_WARMUP_COUNT + 1)
    from src.game_forge.wild_corpus import validate_grouped_splits

    validate_grouped_splits((*formal_rows, *rows))
    if [row["calibration_stage"] for row in rows] != ["cold", *(["warmup"] * CALIBRATION_WARMUP_COUNT)]:
        raise ValueError("Calibration manifest must specify one cold row followed by ten warmup rows")
    if any(_row_pool(row) == FORGE_MODAL_POOL or str(row.get("capture", {}).get("source_file", "")).startswith(
        f"memory://{FORGE_MODAL_POOL}/") for row in rows):
        raise ValueError("Forge supplements are restricted to the formal evaluation pool")
    if any(_row_pool(row) == FORGE_MODAL_POOL for row in formal_rows):
        formal_pixels = {row["capture"]["pixel_sha256"] for row in formal_rows}
        calibration_pixels = {row["capture"].get("pixel_sha256") for row in rows}
        if None in calibration_pixels or len(calibration_pixels) != len(rows) or formal_pixels & calibration_pixels:
            raise ValueError("Augmented corpus must use decoded calibration pixels disjoint from formal evaluation")

    for fields, calibration, formal in (
        (("request_id", "image_path", "image_sha256"), rows, formal_rows),
        (("source_file", "source_sha256"), [row["capture"] for row in rows], [row["capture"] for row in formal_rows]),
    ):
        for field in fields:
            unique = {row[field] for row in calibration}
            if len(unique) != len(rows) or unique.intersection(row[field] for row in formal):
                raise ValueError(f"Calibration must use unique captures disjoint from formal requests: {field}")
    return rows


def _corpus_cache_root() -> Path:
    if os.name == "nt":
        return Path("D:/Codex/Artifacts/generalist-ggc-final/corpus-cache")
    if Path("/kaggle/working").is_dir():
        return Path("/kaggle/working/ggc-corpus-cache")
    return Path(tempfile.gettempdir()) / "ggc-corpus-cache"


def _archive_member_path(member: tarfile.TarInfo) -> PurePosixPath | None:
    source = PurePosixPath(member.name)
    if source.is_absolute() or ".." in source.parts or "\\" in member.name:
        raise ValueError(f"Unsafe corpus archive path: {member.name!r}")
    parts = source.parts[1:] if source.parts[:1] == ("vlm_corpus",) else source.parts
    relative = PurePosixPath(*parts)
    if member.isdir() and (not parts or parts == ("images",)):
        return None
    if member.isfile() and (
        parts in ((WILD_MANIFEST_NAME,), (WILD_CALIBRATION_NAME,))
        or len(parts) == 2 and parts[0] == "images" and re.fullmatch(r"[0-9a-f]{64}\.png", parts[1])
    ):
        return relative
    raise ValueError(f"Unexpected corpus archive member: {member.name!r}")


def _unpack_corpus(archive: Path, cache_root: Path) -> Path:
    """Extract only the two v2 manifests and content-addressed PNGs."""
    cache_root = cache_root.expanduser().resolve()
    if cache_root.is_relative_to(ROOT / "data"):
        raise ValueError("Extract the benchmark corpus outside the official dataset directory")
    destination = cache_root / _hash_file(archive)
    if destination.is_symlink() or getattr(destination, "is_junction", lambda: False)():
        raise ValueError("The corpus cache must be a regular directory")
    if destination.is_dir():
        return destination
    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="unpack-", dir=cache_root) as work:
        stage = Path(work) / "vlm_corpus"
        stage.mkdir()
        seen = set()
        with tarfile.open(archive, "r:*") as source:
            for member in source:
                relative = _archive_member_path(member)
                if relative is None:
                    continue
                if relative in seen:
                    raise ValueError(f"Duplicate corpus archive member: {member.name!r}")
                seen.add(relative)
                path = stage.joinpath(*relative.parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = source.extractfile(member)
                if payload is None:
                    raise ValueError(f"Unreadable corpus archive member: {member.name!r}")
                with payload, path.open("xb") as target:
                    shutil.copyfileobj(payload, target)
        if not all((stage / name).is_file() for name in (WILD_MANIFEST_NAME, WILD_CALIBRATION_NAME)):
            raise ValueError("The corpus archive must contain both v2 JSONL manifests")
        try:
            stage.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
    return destination


def _corpus_rows(manifest: Path, calibration_manifest: Path | None = None):
    rows = read_manifest(manifest)
    version = rows[0].get("dataset_version", "v1")
    calibration_name = WILD_CALIBRATION_NAME if version == WILD_DATASET_VERSION else CALIBRATION_NAME
    calibration_path = Path(calibration_manifest) if calibration_manifest is not None else manifest.with_name(calibration_name)
    calibration = read_calibration_manifest(calibration_path, rows)
    if any(row.get("dataset_version", "v1") != version for row in calibration):
        raise ValueError("Calibration and formal manifests must use the same dataset version")
    return rows, calibration_path, calibration, version


def resolve_corpus_source(source: Path, *, cache_root: Path | None = None) -> Path:
    """Resolve a v2 corpus archive, directory, or an explicit JSONL manifest."""
    source = Path(source).expanduser().resolve()
    if source.is_file():
        if source.suffix == ".jsonl":
            return source
        if source.name.endswith((".tar.gz", ".tgz")):
            source = _unpack_corpus(source, Path(cache_root) if cache_root is not None else _corpus_cache_root())
        else:
            raise ValueError(f"Expected a JSONL manifest or corpus tar.gz: {source}")
    if source.is_dir():
        for candidate in (source / WILD_MANIFEST_NAME, source / "vlm_corpus" / WILD_MANIFEST_NAME):
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"Could not locate {WILD_MANIFEST_NAME} at {source}. Set GGC_CORPUS_DIR, GGC_CORPUS_ARCHIVE or GGC_FIXTURE_PATH")


def _open_screenshot(manifest: Path, row: dict) -> Image.Image:
    relative = Path(row["image_path"])
    if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".png":
        raise ValueError(f"Invalid fixture image path: {relative}")
    source = (manifest.parent / relative).resolve()
    if not source.is_relative_to(manifest.parent.resolve()):
        raise ValueError(f"Fixture image escapes its corpus directory: {relative}")
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Fixture image SHA-256 mismatch: {source}")
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or list(image.size) != row["image_size"]:
            raise ValueError(f"Unexpected PNG format or dimensions: {source}")
        return image.convert("RGB")


def load_visuals(manifest: Path, row: dict) -> list[Image.Image]:
    source = _open_screenshot(manifest, row)
    full = source.copy()
    full.thumbnail((384, 384), Image.Resampling.LANCZOS)
    boxes = row["crop_boxes"]
    if len(boxes) != 2 or boxes[0] == boxes[1]:
        raise ValueError("Each request must define two distinct crop boxes")
    images = [full]
    for left, top, right, bottom in boxes:
        if not 0 <= left < right <= 1 or not 0 <= top < bottom <= 1:
            raise ValueError("Crop boxes must be normalized, nonempty xyxy")
        crop = source.crop((
            math.floor(left * source.width), math.floor(top * source.height),
            math.ceil(right * source.width), math.ceil(bottom * source.height),
        ))
        crop.thumbnail((512, 512), Image.Resampling.LANCZOS)
        images.append(crop)
    return images


def check_corpus(
    source: Path, *, calibration_manifest: Path | None = None, cache_root: Path | None = None,
) -> dict[str, Any]:
    """Verify all screenshot hashes, actual PNGs and crop geometry on CPU."""
    source = Path(source).expanduser().resolve()
    manifest = resolve_corpus_source(source, cache_root=cache_root)
    rows, calibration_path, calibration, version = _corpus_rows(manifest, calibration_manifest)
    workers = min(8, os.cpu_count() or 1)
    entries = [(manifest, row) for row in rows] + [(calibration_path, row) for row in calibration]

    def verify_entry(entry):
        path, row = entry
        if row["image_size"] != row["viewport"]:
            raise ValueError(f"Screenshot dimensions differ from the recorded viewport: {row['request_id']}")
        return len(load_visuals(path, row))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        visual_inputs = sum(pool.map(verify_entry, entries))
    coverage = dict(Counter(row["category"] for row in rows))
    by_pool = defaultdict(Counter)
    for row in rows:
        by_pool[_row_pool(row)][row["category"]] += 1
    if version == WILD_DATASET_VERSION:
        coverage = dict.fromkeys(sorted(WILD_CATEGORIES), 0) | coverage
    summary = {
        "dataset_version": version,
        "formal_manifest": str(manifest),
        "calibration_manifest": str(calibration_path),
        "formal_count": len(rows),
        "calibration_count": len(calibration),
        "scenario_counts": coverage,
        "scenario_counts_by_source_pool": {pool: dict(counts) for pool, counts in by_pool.items()},
        "source_games": len({row["capture"]["source_game_id"] for row in rows}),
        "verified_pngs": len({row["image_sha256"] for _, row in entries}),
        "visual_inputs": visual_inputs,
        "formal_manifest_sha256": _hash_file(manifest),
        "calibration_manifest_sha256": _hash_file(calibration_path),
    }
    if source.name.endswith((".tar.gz", ".tgz")):
        summary["archive_sha256"] = _hash_file(source)
    return summary


class TokenClock(_TokenClock):
    """Benchmark view of the production prompt/MTP chunk counting contract."""

    def __init__(self) -> None:
        super().__init__()
        self.token_times: list[float] = []

    def put(self, tokens: Any) -> None:
        before = self.count
        super().put(tokens)
        if self.count > before:
            self.token_times.extend([self.last] * (self.count - before))


def request_from_row(row: dict[str, Any]) -> CompileRequest:
    return CompileRequest(
        request_id=row["request_id"], stamp=FrameStamp(**row["stamp"]),
        brief_description=row["brief_description"], brief_controls=row["brief_controls"],
        viewport=tuple(row["viewport"]), facts=row["facts"], targets=tuple(row["targets"]),
        recent_progress=tuple(row["recent_progress"]), allowed_skills=tuple(row["allowed_skills"]),
        category=row["category"], capabilities=frozenset(row.get("capabilities", ())),
        scene_hash=row.get("scene_hash", ""), evidence=row.get("evidence", {}),
    )


def _options(doc: dict) -> tuple[dict, ...]:
    primary, fallbacks = doc.get("primary"), doc.get("fallbacks", [])
    if not isinstance(primary, dict) or not isinstance(fallbacks, list) or not all(isinstance(option, dict) for option in fallbacks):
        return ()
    return primary, *fallbacks


def _skill_parameters_pass(options: tuple[dict, ...], skills: set[str], targets: frozenset[str]) -> bool:
    try:
        for option in options:
            steps = option.get("steps")
            if not isinstance(steps, list) or not steps:
                return False
            for index, step in enumerate(steps):
                _parse_step(step, index, skills, targets)
    except DSLValidationError:
        return False
    return bool(options)


def _facts_pass(options: tuple[dict, ...]) -> bool:
    for option in options:
        for field in ("preconditions", "invariants", "postconditions", "abort_conditions"):
            predicates = option.get(field, [])
            if not isinstance(predicates, list) or any(
                not isinstance(pred, dict) or not isinstance(pred.get("fact"), str) or pred["fact"] not in ALLOWED_FACTS
                for pred in predicates
            ):
                return False
        steps = option.get("steps")
        if not isinstance(steps, list):
            return False
        for step in steps:
            if isinstance(step, dict) and step.get("op") == "observe_until":
                args = step.get("args")
                fact = args.get("wait_fact") if isinstance(args, dict) else None
                if not isinstance(fact, str) or fact not in ALLOWED_FACTS:
                    return False
    return bool(options)


def _postconditions_complete(options: tuple[dict, ...]) -> bool:
    count = [0]
    try:
        return bool(options) and all(_parse_predicates(option.get("postconditions"), "postconditions", count) for option in options)
    except DSLValidationError:
        return False


def first_pass_diagnostics(raw: str, request: CompileRequest) -> tuple[dict[str, bool], str | None]:
    """Evaluate the untouched response against the six checks and their conjunction."""
    metrics = dict.fromkeys(FIRST_PASS_METRICS, False)
    try:
        doc = decode_json_output(raw)
    except DSLValidationError as exc:
        return metrics, str(exc)
    metrics["raw_json_parse_pass"] = True
    metrics["no_coordinate_violation_pass"] = not contains_raw_coordinates(doc)
    options = _options(doc)
    allowed_skills = set(request.allowed_skills).intersection(SKILL_CATALOG)
    allowed_targets = frozenset(_current_target_expiries(request)).difference(
        target["handle_id"] for target in request.targets
        if target.get("actionable") is False or str(target.get("label", "")).startswith("Image crop ")
    )
    metrics["skill_parameter_pass"] = _skill_parameters_pass(options, allowed_skills, allowed_targets)
    metrics["fact_whitelist_pass"] = _facts_pass(options)
    metrics["postcondition_completeness"] = _postconditions_complete(options)
    error = None
    try:
        parse_validate(doc, allowed_skills, issued_stamp=request.stamp, allowed_targets=allowed_targets)
        metrics["dsl_schema_pass"] = True
    except DSLValidationError as exc:
        error = str(exc)
    metrics["total_first_pass_compliance"] = all(metrics[field] for field in FIRST_PASS_METRICS[:-1])
    if error is None and not metrics["total_first_pass_compliance"]:
        failed = [field for field in FIRST_PASS_METRICS[:-1] if not metrics[field]]
        error = f"Incomplete benchmark contract: {', '.join(failed)}"
    return metrics, error


def assess_response(raw: str, request: CompileRequest) -> dict[str, Any]:
    first_pass, first_error = first_pass_diagnostics(raw, request)
    raw_valid = first_pass["total_first_pass_compliance"]
    repair_attempted = not raw_valid and first_pass["raw_json_parse_pass"] and first_pass["no_coordinate_violation_pass"]
    repaired = deterministic_repair(raw) if repair_attempted else raw
    repair_changed = repair_attempted and repaired != raw.strip()
    final_error = first_error
    if repair_changed:
        _, final_error = first_pass_diagnostics(repaired, request)
    return {
        "first_pass": first_pass, "first_pass_error": first_error,
        "repair_attempted": repair_attempted, "repair_changed": repair_changed,
        "repair_succeeded": repair_changed and final_error is None,
        "schema_valid": final_error is None, "schema_error": final_error,
    }


def compile_one(
    manifest: Path, row: dict, processor: Any, model: Any, *,
    device: Any, torch: Any = None, model_family: str = "auto", three_shot: bool = False,
    max_visual_tokens: int = DEFAULT_MAX_VISUAL_TOKENS,
) -> dict[str, Any]:
    start = time.perf_counter()
    images = load_visuals(manifest, row)
    request = request_from_row(row)
    family = resolve_model_family(model, model_family)
    messages = compiler_messages(request, len(images), three_shot=three_shot)
    prompt = apply_native_template(processor, messages, family)
    context = {
        "request_id": row["request_id"], "category": row["category"], "source_pool": _row_pool(row),
        "model_family": family, "template_profile": "three_shot" if three_shot else "zero_shot",
        "max_visual_tokens": max_visual_tokens,
    }
    context.update({key: row[key] for key in ("source_group", "split_hint") if key in row})
    try:
        inputs, visual = _encode_visual_prompt(processor, model, prompt, images, max_visual_tokens)
    except _VisualTokenBudgetError as exc:
        visual = exc.stats
        elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            **context, **_visual_fields(visual), "raw": None, "schema_valid": False,
            "compile_error": exc.reason, "schema_error": exc.reason,
            "first_pass": dict.fromkeys(FIRST_PASS_METRICS, False), "first_pass_error": exc.reason,
            "repair_attempted": False, "repair_changed": False, "repair_succeeded": False,
            "compile_ms": elapsed_ms, "queue_wait_ms": 0.0, "visual_and_prompt_ms": elapsed_ms,
            "validation_ms": None, "ttft_ms": None, "prefill_to_first_token_ms": None,
            "generation_ttft_ms": None, "decode_ms": None, "generation_cuda_event_ms": None,
            "gpu_s": None, "output_tokens": 0, "decode_tokens_per_s": None,
        }
    inputs = inputs.to(device)
    clock = TokenClock()
    generated_at = time.perf_counter()
    if torch is None:
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, streamer=clock)
        gpu_ms = None
    else:
        event_start = torch.cuda.Event(enable_timing=True)
        event_end = torch.cuda.Event(enable_timing=True)
        with torch.inference_mode():
            event_start.record()
            output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, streamer=clock)
            event_end.record()
        event_end.synchronize()
        gpu_ms = event_start.elapsed_time(event_end)
    if not clock.token_times:
        raise RuntimeError("Model did not stream any generated tokens")

    generated = output[:, inputs["input_ids"].shape[1]:]
    n_tokens = int(generated.shape[1])
    if not 1 <= n_tokens <= MAX_NEW_TOKENS or n_tokens != len(clock.token_times):
        raise RuntimeError("Unexpected output/token-stream length for batch size one")
    raw = decode_generated_output(processor, model, generated)
    validated_at = time.perf_counter()
    verdict = assess_response(raw, request)
    complete = time.perf_counter()

    first = clock.token_times[0]
    span = clock.token_times[-1] - first
    return {
        **context,
        **verdict,
        "raw": raw,
        "compile_error": None,
        "compile_ms": (complete - start) * 1000,
        "queue_wait_ms": 0.0,
        "visual_and_prompt_ms": (generated_at - start) * 1000,
        "validation_ms": (complete - validated_at) * 1000,
        "ttft_ms": (first - start) * 1000,
        "prefill_to_first_token_ms": (first - generated_at) * 1000,
        "generation_ttft_ms": (first - generated_at) * 1000,
        "decode_ms": span * 1000,
        "generation_cuda_event_ms": gpu_ms,
        "gpu_s": gpu_ms / 1000 if gpu_ms is not None else None,
        "output_tokens": n_tokens,
        "decode_tokens_per_s": (n_tokens - 1) / span if span > 0 else None,
        **_visual_fields(visual),
    }


def _visual_fields(visual) -> dict[str, Any]:
    return {
        "input_tokens": visual.input_tokens, "visual_tokens": visual.visual_tokens,
        "image_sizes": [list(size) for size in visual.image_sizes],
        "crop_sizes": [list(size) for size in visual.crop_sizes],
        "visual_resolution_retried": visual.retried,
    }


def require_blackwell(torch: Any) -> dict[str, Any]:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Track C requires exactly one visible NVIDIA RTX PRO 6000 Blackwell 96 GB")
    gpu = torch.cuda.get_device_properties(0)
    is_pro_6000 = re.search(r"\bRTX\s+PRO\s+6000\b.*\bBlackwell\b", gpu.name, flags=re.IGNORECASE)
    memory_gib = gpu.total_memory / GIB
    capability = (gpu.major, gpu.minor)
    if not is_pro_6000 or not 92 <= memory_gib <= 97 or capability != (12, 0):
        raise RuntimeError(f"Track C hardware mismatch: {gpu.name}, {memory_gib:.2f} GiB, SM {capability}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The candidate runtime requires BF16 compute support")
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    ).strip().splitlines()
    if not any(line.split(",")[0].strip() == gpu.name and 92 <= int(line.split(",")[1]) / 1024 <= 97 for line in smi):
        raise RuntimeError(f"CUDA and nvidia-smi disagree on the required Blackwell device: {smi}")
    return {"name": gpu.name, "memory_gib": memory_gib, "capability": list(capability), "nvidia_smi": smi}


def _load_model(model_dir: Path, torch: Any, *, quantization: str) -> tuple[Any, Any, dict[str, Any]]:
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    processor, model, placement = _load_offline_vlm(model_dir, torch, quantization=quantization)
    torch.cuda.synchronize()
    return processor, model, {"load_s": time.perf_counter() - start, **placement, **_peaks(torch)}


def _peaks(torch: Any) -> dict[str, float]:
    return {
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
    }


def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "p50": None, "p95": None, "p99": None, "max": None}
    counts = statistics.quantiles(values, n=100, method="inclusive") if len(values) > 1 else values * 99
    return {"count": len(values), "p50": counts[49], "p95": counts[94], "p99": counts[98], "max": max(values)}


def summarize_results(results: list[dict]) -> dict[str, Any]:
    if not results:
        raise ValueError("Cannot summarize an empty benchmark stage")
    count = len(results)
    first_pass_counts = {name: sum(result["first_pass"][name] for result in results) for name in FIRST_PASS_METRICS}
    timings = {
        name: _stats([result[name] for result in results if result[name] is not None])
        for name in ("compile_ms", "queue_wait_ms", "visual_and_prompt_ms", "ttft_ms", "prefill_to_first_token_ms",
                     "decode_ms", "validation_ms", "decode_tokens_per_s")
    }
    return {
        "count": count,
        "schema_valid_rate": sum(result["schema_valid"] for result in results) / count,
        "first_pass_counts": first_pass_counts,
        "first_pass_rates": {name: passes / count for name, passes in first_pass_counts.items()},
        "repair_attempted_count": sum(result["repair_attempted"] for result in results),
        "repair_changed_count": sum(result["repair_changed"] for result in results),
        "repair_succeeded_count": sum(result["repair_succeeded"] for result in results),
        "generation_cuda_event_seconds": sum(result["gpu_s"] for result in results if result["gpu_s"] is not None),
        "input_tokens": _stats([result["input_tokens"] for result in results if result["input_tokens"] is not None]),
        "visual_tokens": _stats([result["visual_tokens"] for result in results if result["visual_tokens"] is not None]),
        "visual_resolution_retry_count": sum(result.get("visual_resolution_retried", False) for result in results),
        "compile_errors": dict(Counter(result["compile_error"] for result in results if result.get("compile_error"))),
        **timings,
    }


def _stage(
    manifest: Path, rows: list[dict], processor: Any, model: Any, torch: Any, *,
    model_family: str, three_shot: bool, max_visual_tokens: int, p0: Future | None = None,
) -> dict[str, Any]:
    torch.cuda.reset_peak_memory_stats()
    device = model.get_input_embeddings().weight.device
    results = []
    for row in rows:
        if p0 is not None and p0.done():
            p0.result()
            raise RuntimeError("P0 replay stopped during formal compilation")
        results.append(compile_one(
            manifest, row, processor, model, device=device, torch=torch,
            model_family=model_family, three_shot=three_shot, max_visual_tokens=max_visual_tokens,
        ))
    return {**summarize_results(results), **_peaks(torch), "results": results}


def _load_gga(gga_root: Path | None = None) -> None:
    requested = gga_root or os.environ.get("GGA_ROOT")
    official_package = Path(requested or ROOT / "data").resolve()
    if (official_package / "gga" / "protocol.py").is_file():
        root = str(official_package)
        if root in sys.path:
            sys.path.remove(root)
        sys.path.insert(0, root)
    elif requested:
        raise FileNotFoundError(f"GGA_ROOT must contain the official gga/protocol.py: {official_package}")
    try:
        from gga import protocol
    except ImportError as exc:
        raise ImportError("Attach the official GGA API 1.3 package or set GGA_ROOT") from exc
    if protocol.API_VERSION != "1.3":
        raise RuntimeError(f"The benchmark requires GGA API 1.3, found {protocol.API_VERSION}")
    if requested and not Path(protocol.__file__).resolve().is_relative_to(official_package):
        raise RuntimeError("A different GGA package was already imported. Restart the kernel to change GGA_ROOT.")


def _replay_protocols(manifest: Path, rows: list[dict]) -> list[tuple[dict, list[bytes]]]:
    groups = defaultdict(list)
    for row in rows:
        capture = row["capture"]
        key = (
            _row_pool(row), capture.get("source_forge_catalog"), capture.get("source_game_id"),
            capture.get("source_seed"), capture.get("source_mutate"),
            row["stamp"]["episode_epoch"], tuple(row["viewport"]),
        )
        groups[key].append(row)
    episodes = []
    for group in groups.values():
        images = []
        for row in sorted(group, key=lambda item: item["stamp"]["frame"]):
            output = io.BytesIO()
            _open_screenshot(manifest, row).save(output, format="JPEG", quality=85)
            images.append(output.getvalue())
        episodes.append((group[0], images))
    return episodes


def _p0_loop(
    episodes: list[tuple[dict, list[bytes]]], ready: Event, begin: Event, stop: Event,
) -> list[tuple[float, float, float, int]]:
    from gga.protocol import Observation, tools, validate
    from src.chimera_agent import ChimeraAgent

    agent = ChimeraAgent()
    intervals = []
    try:
        ready.set()
        begin.wait()
        due = time.perf_counter()
        index = 0
        while not stop.is_set():
            block, step = divmod(index, 10)
            row, images = episodes[block % len(episodes)]
            width, height = row["viewport"]
            frame = 4 * (step + 1)
            pictures = [images[(step * 4 + slot) % len(images)] for slot in range(4)]
            obs = Observation(
                image=pictures[-1], frame=frame, elapsed_s=frame / 20,
                frames=[((frame - 3 + slot) / 20, picture) for slot, picture in enumerate(pictures)],
                held={"keys": [], "buttons": [], "pointer": None},
                info={
                    "description": row["brief_description"], "controls": row["brief_controls"],
                    "width": width, "height": height, "fps": 20, "grid_frames": 4,
                    "watchdog_frames": 200, "max_keys": 8, "max_steps": 200,
                },
            )
            tool_specs = tools(width, height)
            started = time.perf_counter()
            action = agent.step(obs, tool_specs)
            ended = time.perf_counter()
            validate(action.tool, action.params, width, height)
            index += 1
            scheduled_at = due
            due += 0.2
            late_slots = max(0, math.ceil((time.perf_counter() - due) / .2))
            due += late_slots * .2
            intervals.append((started, ended, scheduled_at, late_slots))
            stop.wait(max(0, due - time.perf_counter()))
    finally:
        agent.close()
    return intervals


def summarize_p0(intervals: list[tuple[float, float, float, int]], start: float, end: float) -> dict[str, Any]:
    overlap = [item for item in intervals if item[1] >= start and item[0] <= end]
    samples = [(finished - began) * 1000 for began, finished, _, _ in overlap]
    lateness = [max(0., (began - due) * 1000) for began, _, due, _ in overlap]
    stats = _stats(samples)
    return {
        "profile": "P0 screenshot replay at 5 Hz", "step_ms": stats, "samples_ms": samples,
        "start_lateness_ms": _stats(lateness), "skipped_replay_slots": sum(skipped for _, _, _, skipped in overlap),
        "over_100_ms": sum(sample >= 100 for sample in samples), "over_125_ms": sum(sample >= 125 for sample in samples),
        "passes_p95_under_100_ms": bool(samples) and stats["p95"] < 100,
        "passes_p99_under_125_ms": bool(samples) and stats["p99"] < 125,
    }


def _runtime_probes(rows: list[dict]) -> dict[str, int]:
    """Exercise real stale-plan admission and refused-input invalidation."""
    from src.game_compiler.macro import MacroRuntime

    move_probe = {
        **OBSERVE_PLAN,
        "primary": {
            "option_id": "refusal_probe",
            "goal": "Observe a controlled input refusal",
            "steps": [{"op": "call_skill", "skill_id": "reactive_move", "max_frames": 1}],
            "postconditions": [{"fact": "target_resolved"}],
        },
    }
    results: Counter[str] = Counter()
    for row in rows:
        category = row["category"]
        if category not in {"stale_result_check", "refused_input_recovery"}:
            continue
        stamp = FrameStamp(**row["stamp"])
        view = FrameView(
            stamp=stamp, viewport=tuple(row["viewport"]), capabilities=frozenset(), targets=(),
            facts={key: TriState(value) for key, value in row["facts"].items()},
            metrics={}, input_state={"keys": (), "buttons": (), "program": ()},
        )
        runtime = MacroRuntime()
        if category == "stale_result_check":
            plan = parse_validate(OBSERVE_PLAN, SKILL_CATALOG, issued_stamp=stamp)
            next_scene = replace(view, stamp=replace(stamp, scene_epoch=stamp.scene_epoch + 1))
            expired = replace(view, stamp=replace(stamp, frame=plan.expires_at_frame))
            passed = not runtime.start(plan, next_scene) and not runtime.start(plan, expired)
        else:
            plan = parse_validate(move_probe, SKILL_CATALOG, issued_stamp=stamp)
            passed = _refusal_probe(plan, view, runtime)
        if not passed:
            raise RuntimeError(f"Runtime contract probe {category} failed for {row['request_id']}")
        results[category] += 1
    return dict(results)


def _refusal_probe(plan, view, runtime) -> bool:
    from gga.protocol import Observation, validate
    from src.action_ledger import ActionLedger

    ledger = ActionLedger()
    source = view.stamp.frame
    target = source + 4
    view = replace(
        view, capabilities=frozenset({"keyboard"}),
        facts={**view.facts, "gameplay_confirmed": TriState.TRUE, "hazard_imminent": TriState.FALSE},
        input_state={**view.input_state, "allowed_move_keys": ("ArrowRight",), "observed_move_key": "ArrowRight"},
    )
    if not runtime.start(plan, view):
        return False
    held = {"keys": [], "buttons": [], "pointer": None}
    ledger.on_observation(Observation(b"", source / 20, held=held, frame=source))
    action = runtime.tick(view, {})
    if action is None or action.tool != "sequence" or not runtime.mark_dispatched(action, 1):
        return False
    params = validate(action.tool, action.action_params(), *view.viewport)
    ledger.record_intent(action.tool, params, source_frame=source, decision_id=1)
    update = ledger.on_observation(Observation(
        b"", target / 20, held=held, frame=target,
        last_action={"tool": action.tool, "ok": False, "frame": target, "received_frame": source},
    ))
    next_view = replace(view, stamp=replace(view.stamp, frame=target))
    release = runtime.tick(next_view, update["receipt"])
    return (
        ledger.refused_count == 1 and ledger.receipt_hits == 0 and not runtime.active
        and release is not None and release.params.get("release_inputs") is True
    )


def _hash_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _model_files(model_dir: Path) -> list[Path]:
    paths = sorted(
        path for path in model_dir.rglob("*")
        if path.is_file() and path.suffix in {".safetensors", ".bin", ".json", ".jinja", ".model"}
    )
    if not any(path.suffix in {".safetensors", ".bin"} for path in paths):
        raise RuntimeError("No local weight shards found to fingerprint")
    return paths


def _fingerprint_weights(model_dir: Path, paths: list[Path]) -> dict[str, str]:
    with ThreadPoolExecutor(max_workers=min(len(paths), 4)) as pool:
        return {str(path.relative_to(model_dir)): sha for path, sha in zip(paths, pool.map(_hash_file, paths), strict=True)}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = report_json_dumps(payload, ensure_ascii=False, indent=2) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(encoded)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _completed_report(report_path: Path, run_fingerprint: str) -> dict[str, Any] | None:
    try:
        marker = json.loads(report_path.with_suffix(".complete.json").read_text(encoding="utf-8"))
        if marker.get("run_fingerprint") != run_fingerprint:
            return None
        data = report_path.read_bytes()
        if marker.get("report_sha256") != hashlib.sha256(data).hexdigest():
            return None
        report = json.loads(data)
        if report.get("run_fingerprint") != run_fingerprint:
            return None
    except (OSError, UnicodeError, ValueError, AttributeError):
        return None
    return report


def run_benchmark(
    model_dir: Path, manifest: Path, report_path: Path, *, calibration_manifest: Path | None = None,
    model_family: str = "auto", gga_root: Path | None = None,
    quantization: str = "nf4", max_visual_tokens: int = DEFAULT_MAX_VISUAL_TOKENS, resume: bool = False,
) -> dict[str, Any]:
    if quantization not in VLM_QUANTIZATIONS:
        raise ValueError(f"Unsupported VLM quantization: {quantization!r}")
    if type(max_visual_tokens) is not int or max_visual_tokens < 1:
        raise ValueError("max_visual_tokens must be a positive integer")
    model_dir, manifest, report_path = Path(model_dir).resolve(), resolve_corpus_source(manifest), Path(report_path)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Mount a local offline model directory: {model_dir}")
    rows, calibration_manifest, calibration, dataset_version = _corpus_rows(manifest, calibration_manifest)
    code_paths = [Path(__file__), *sorted((ROOT / "src" / "game_compiler").glob("*.py")), ROOT / "src" / "chimera_agent.py"]
    inputs = {
        "code_sha256": {str(path.relative_to(ROOT)): _hash_file(path) for path in code_paths},
        "manifest_sha256": _hash_file(manifest),
        "calibration_manifest_sha256": _hash_file(calibration_manifest),
    }
    paths = _model_files(model_dir)
    model_stats = []
    for path in paths:
        info = path.stat()
        model_stats.append((str(path.relative_to(model_dir)), info.st_size, info.st_mtime_ns))
    run_fingerprint = hashlib.sha256(report_json_dumps({
        **inputs, "model_dir": str(model_dir), "model_family": model_family, "model_files": model_stats,
        "quantization": quantization, "max_visual_tokens": max_visual_tokens, "profiles": FORMAL_PROFILES,
        "gga_root": str(Path(gga_root or os.environ.get("GGA_ROOT", ROOT / "data")).resolve()),
    }, sort_keys=True).encode()).hexdigest()
    completed = _completed_report(report_path, run_fingerprint) if resume else None
    if completed is not None:
        return {**completed, "resumed": True}

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers

    hardware = require_blackwell(torch)
    _load_gga(gga_root)
    probes = _runtime_probes(rows)
    # Preflight read and JPEG conversion finish before model loading and timed generation.
    episodes = _replay_protocols(manifest, rows)
    processor, model, load = _load_model(model_dir, torch, quantization=quantization)
    family = resolve_model_family(model, model_family)
    if family == "auto":
        raise ValueError("The mounted checkpoint must declare qwen3_5, qwen3_vl, or gemma4")
    torch.manual_seed(FORMAL_PROFILES[0][0])
    cold = _stage(calibration_manifest, calibration[:1], processor, model, torch, model_family=family,
                  three_shot=True, max_visual_tokens=max_visual_tokens)
    warmup = _stage(calibration_manifest, calibration[1:], processor, model, torch, model_family=family,
                    three_shot=True, max_visual_tokens=max_visual_tokens)

    ready, begin, stop = Event(), Event(), Event()
    formal_runs = []
    formal_results = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        p0 = pool.submit(_p0_loop, episodes, ready, begin, stop)
        try:
            if not ready.wait(30):
                if p0.done():
                    p0.result()
                raise RuntimeError("P0 replay did not finish offline initialization")
            formal_start = time.perf_counter()
            begin.set()
            for repeat, (seed, template) in enumerate(FORMAL_PROFILES, start=1):
                torch.manual_seed(seed)
                started = time.perf_counter()
                measured = _stage(
                    manifest, rows, processor, model, torch,
                    model_family=family, three_shot=template == "three_shot", max_visual_tokens=max_visual_tokens, p0=p0,
                )
                ended = time.perf_counter()
                formal_results.extend({**result, "repeat": repeat, "seed": seed} for result in measured.pop("results"))
                formal_runs.append((started, ended, {**measured, "repeat": repeat, "seed": seed, "template_profile": template}))
        finally:
            formal_end = time.perf_counter()
            stop.set()
            begin.set()
        intervals = p0.result()
    p0_report = summarize_p0(intervals, formal_start, formal_end)
    profiles = [{**run, "concurrent_p0": summarize_p0(intervals, start, end)} for start, end, run in formal_runs]
    formal = {
        **summarize_results(formal_results), "unique_requests": len(rows), "repeats": len(profiles),
        "peak_allocated_gib": max(profile["peak_allocated_gib"] for profile in profiles),
        "peak_reserved_gib": max(profile["peak_reserved_gib"] for profile in profiles),
        "results": formal_results,
    }
    results_by_pool = defaultdict(list)
    for result in formal_results:
        results_by_pool[result["source_pool"]].append(result)
    formal["by_source_pool"] = {
        pool: {**summarize_results(results), "unique_requests": len({row["request_id"] for row in results}),
               "scenario_counts": dict(Counter(row["category"] for row in rows if _row_pool(row) == pool))}
        for pool, results in results_by_pool.items()
    }
    gates = {
        "first_pass_at_least_98pct": formal["first_pass_rates"]["total_first_pass_compliance"] >= .98,
        "visual_token_cap_compliant": not formal["compile_errors"],
        "compile_p95_at_most_3s": formal["compile_ms"]["p95"] <= 3000,
        "peak_allocated_at_most_76_gib": formal["peak_allocated_gib"] <= 76,
        "concurrent_p0_p95_under_100_ms": p0_report["passes_p95_under_100_ms"],
        "concurrent_p0_p99_under_125_ms": p0_report["passes_p99_under_125_ms"],
    }

    report = {
        "bench_schema_version": "ggc_blackwell_v2",
        "run_fingerprint": run_fingerprint,
        "dataset_version": dataset_version,
        "hardware": hardware,
        "software": {"python": sys.version, "torch": torch.__version__, "transformers": transformers.__version__},
        "model_dir": str(model_dir),
        "model_family": family,
        "weight_sha256": _fingerprint_weights(model_dir, paths),
        **inputs,
        "distinct_screenshots": len({row["image_sha256"] for row in rows}),
        "compile_concurrency": 1,
        "max_output_tokens": MAX_NEW_TOKENS,
        "max_visual_tokens": max_visual_tokens,
        "quantization": quantization,
        "load": load,
        "cold": cold,
        "warmup": warmup,
        "formal": formal,
        "formal_profiles": profiles,
        "runtime_probes": probes,
        "concurrent_p0": p0_report,
        "gates": gates,
    }
    _write_json_atomic(report_path, report)
    _write_json_atomic(report_path.with_suffix(".complete.json"), {
        "run_fingerprint": run_fingerprint, "report_sha256": _hash_file(report_path), "model_family": family,
    })
    return report


def run_benchmarks(
    model_dirs: Mapping[str, Path], manifest: Path, report_dir: Path, *,
    calibration_manifest: Path | None = None, gga_root: Path | None = None,
    quantization: str = "nf4", max_visual_tokens: int = DEFAULT_MAX_VISUAL_TOKENS, resume: bool = False,
    single_report: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Run one model at a time on the card and isolate per-model failures."""
    if not model_dirs or set(model_dirs) - {"auto", "qwen3_5", "qwen3_vl", "gemma4"}:
        raise ValueError("Specify one or more supported model families")
    if (single_report is not None or "auto" in model_dirs) and len(model_dirs) != 1:
        raise ValueError("A custom report path or auto family requires a single model")
    manifest = resolve_corpus_source(manifest)
    results = {}
    for family, model_dir in model_dirs.items():
        destination = Path(single_report) if single_report is not None else Path(report_dir) / f"report_{family}.json"
        failure_path = destination.with_suffix(".failed.json")
        try:
            report = run_benchmark(
                model_dir, manifest, destination, calibration_manifest=calibration_manifest,
                model_family=family, gga_root=gga_root, quantization=quantization,
                max_visual_tokens=max_visual_tokens, resume=resume,
            )
            failure_path.unlink(missing_ok=True)
            results[family] = {
                "status": "resumed" if report.get("resumed") else "complete",
                "report": str(destination.resolve()), "model_family": report["model_family"],
                "gates": report["gates"],
            }
        except Exception as exc:
            failure = {"status": "failed", "model_family": family, "model_dir": str(model_dir),
                       "quantization": quantization, "error": f"{type(exc).__name__}: {exc}"}
            _write_json_atomic(failure_path, failure)
            results[family] = {**failure, "report": str(failure_path.resolve())}
        finally:
            gc.collect()
            cuda = getattr(sys.modules.get("torch"), "cuda", None)
            if cuda is not None and cuda.is_initialized():
                try:
                    cuda.empty_cache()
                except RuntimeError as exc:
                    results[family]["cuda_cleanup_error"] = str(exc)
    return results


def smoke_test(manifest: Path = SAMPLE_DIR / SAMPLE_NAME) -> dict[str, Any]:
    """Run raster preprocessing, chat, streaming and DSL validation without a GPU."""
    from types import SimpleNamespace

    import numpy as np

    class Batch(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    class FakeProcessor:
        def __init__(self, output: dict, family: str = "qwen3_5"):
            self.output = output
            self.family = family

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking=None):
            assert not tokenize and add_generation_prompt
            assert enable_thinking is (None if self.family == "gemma4" else False)
            assert messages[0]["role"] == "system" and messages[-1]["role"] == "user"
            items = messages[-1]["content"]
            assert [item["type"] for item in items] == ["image", "image", "image", "text"]
            return items[-1]["text"]

        def __call__(self, *, text, images, return_tensors):
            assert len(text) == 1 and json.loads(text[0])["v"] == 1 and return_tensors == "pt"
            assert len(images) == 3 and all(isinstance(image, Image.Image) and image.mode == "RGB" for image in images)
            return Batch(
                input_ids=np.array([[17, 5, 5, 5]]),
                pixel_values=tuple(np.asarray(image) for image in images),
            )

        def batch_decode(self, output, *, skip_special_tokens):
            assert not skip_special_tokens and output.shape == (1, 3)
            return [json.dumps(self.output)]

    class FakeModel:
        def __init__(self, family: str = "qwen3_5"):
            self.config = SimpleNamespace(image_token_id=5, model_type=family)

        def generate(self, *, input_ids, pixel_values, max_new_tokens, do_sample, streamer):
            assert len(pixel_values) == 3 and max_new_tokens == 384 and not do_sample
            assert all(image.ndim == 3 and image.shape[2] == 3 for image in pixel_values)
            streamer.put(input_ids)
            for token in (20, 21, 22):
                streamer.put(np.array([token]))
            streamer.end()
            return np.concatenate([input_ids, [[20, 21, 22]]], axis=1)

    rows = read_manifest(manifest, 5)
    model = FakeModel()
    results = [compile_one(manifest, row, FakeProcessor(OBSERVE_PLAN), model, device="cpu") for row in rows]
    assert all(result["schema_valid"] and result["visual_tokens"] == 3 and result["output_tokens"] == 3 for result in results)
    assert all(result["compile_ms"] >= result["ttft_ms"] >= 0 for result in results)
    family_counts = {"qwen3_5": len(results)}
    for family in ("qwen3_vl", "gemma4"):
        candidate = FakeModel(family)
        checks = [
            compile_one(manifest, row, FakeProcessor(OBSERVE_PLAN, family), candidate, device="cpu", three_shot=True)
            for row in rows
        ]
        assert all(result["schema_valid"] and result["model_family"] == family for result in checks)
        family_counts[family] = len(checks)
    menu = next(row for row in rows if row["category"] == "menu_ambiguity")
    activate = {
        **OBSERVE_PLAN,
        "primary": {
            **OBSERVE_PLAN["primary"],
            "steps": [{"op": "call_skill", "skill_id": "activate_target", "target_handle": "start_control"}],
        },
    }
    assert compile_one(manifest, menu, FakeProcessor(activate), model, device="cpu")["schema_valid"]
    activate["primary"]["steps"][0]["target_handle"] = "region_1"
    assert not compile_one(manifest, menu, FakeProcessor(activate), model, device="cpu")["schema_valid"]

    wrong_card = SimpleNamespace(cuda=SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 1,
        get_device_properties=lambda _index: SimpleNamespace(
            name="NVIDIA RTX A6000", total_memory=48 * GIB, major=8, minor=6,
        ),
    ))
    try:
        require_blackwell(wrong_card)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Wrong GPU was accepted")

    constant = SimpleNamespace(
        device="cpu", dtype="torch.int64", requires_grad=False, numel=lambda: 3, element_size=lambda: 8,
    )
    module = SimpleNamespace(
        _non_persistent_buffers_set={"constant"},
        named_buffers=lambda recurse: [("constant", constant)],
    )
    gpu_weight = SimpleNamespace(device="cuda:0")
    placement = SimpleNamespace(
        hf_device_map={"": 0}, generation_config=SimpleNamespace(),
        get_input_embeddings=lambda: SimpleNamespace(weight=gpu_weight),
        named_parameters=lambda: [("weight", gpu_weight)],
        named_modules=lambda: [("vision", module)],
    )
    assert _check_device_residency(placement)["cpu_nonpersistent_buffers"] == {
        "vision.constant": {"dtype": "torch.int64", "bytes": 24},
    }
    module._non_persistent_buffers_set.clear()
    try:
        _check_device_residency(placement)
    except RuntimeError as exc:
        assert "vision.constant" in str(exc)
    else:
        raise AssertionError("A persistent CPU buffer was accepted")

    # Wave 10.1 CPG dual-arm (No-SoM vs SoM) positive + negative smoke check
    _cpg_eval_smoke_check()
    _cpg_v3_eval_smoke_check()
    return {
        "requests": len(results), "visual_inputs_per_request": 3, "schema_valid": len(results),
        "wrong_gpu_rejected": True, "cpu_buffer_residency_checked": True,
        "family_cpu_smoke_counts": family_counts,
    }


def _load_cpg_eval_rows(manifest: Path) -> list[dict[str, Any]]:
    return _parse_cpg_eval_rows(manifest.read_text(encoding="utf-8"), manifest)


def _parse_cpg_eval_rows(content: str, source: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError(f"Invalid or duplicate sample_id in CPG eval manifest: {source}")
    return rows


def compile_cpg_one(
    manifest: Path,
    row: Mapping[str, Any],
    processor: Any,
    model: Any,
    *,
    use_som: bool,
    device: Any,
    torch: Any = None,
    model_family: str = "auto",
    max_visual_tokens: int = DEFAULT_MAX_VISUAL_TOKENS,
) -> dict[str, Any]:
    """Run one dual-arm CPG+role compilation (No-SoM or SoM) and score against ground-truth roles."""
    start = time.perf_counter()
    raw_img_path = manifest.parent / str(row["raw_image"])
    with Image.open(raw_img_path) as im:
        raw_img = im.convert("RGB")
    marks = row.get("marks") or []
    som_img, mark_map = render_som(raw_img, marks)
    image = som_img if use_som else raw_img
    family = resolve_model_family(model, model_family)
    messages = cpg_eval_messages(row.get("world_summary") or {}, mark_map, use_som=use_som)
    prompt = apply_native_template(processor, messages, family)
    arm = "som" if use_som else "no_som"
    context = {
        "sample_id": row["sample_id"],
        "bucket": row.get("bucket", "unknown"),
        "arm": arm,
        "model_family": family,
        "max_visual_tokens": max_visual_tokens,
    }
    try:
        inputs, visual = _encode_visual_prompt(processor, model, prompt, [image], max_visual_tokens)
    except _VisualTokenBudgetError as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return {
            **context,
            **_visual_fields(exc.stats),
            "schema_valid": False,
            "policy_valid": False,
            "roles_valid": False,
            "illegal_bindings": 0,
            "errors": [exc.reason],
            "parsed_roles": {},
            "truth_roles": dict(row.get("truth_roles") or {}),
            "compile_ms": elapsed_ms,
            "ttft_ms": None,
            "gpu_s": None,
            "output_tokens": 0,
        }
    inputs = inputs.to(device)
    clock = TokenClock()
    if torch is None:
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, streamer=clock)
        gpu_ms = None
    else:
        event_start = torch.cuda.Event(enable_timing=True)
        event_end = torch.cuda.Event(enable_timing=True)
        with torch.inference_mode():
            event_start.record()
            output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, streamer=clock)
            event_end.record()
        event_end.synchronize()
        gpu_ms = event_start.elapsed_time(event_end)
    generated = output[:, inputs["input_ids"].shape[1]:]
    raw = decode_generated_output(processor, model, generated)
    verdict = validate_cpg_eval_response(raw, mark_map.keys())
    complete = time.perf_counter()
    first = clock.token_times[0] if clock.token_times else complete
    return {
        **context,
        **_visual_fields(visual),
        "schema_valid": verdict["schema_valid"],
        "policy_valid": verdict["policy_valid"],
        "roles_valid": verdict["roles_valid"],
        "illegal_bindings": verdict["illegal_bindings"],
        "errors": verdict["errors"],
        "parsed_roles": verdict["parsed_roles"],
        "truth_roles": dict(row.get("truth_roles") or {}),
        "compile_ms": (complete - start) * 1000.0,
        "ttft_ms": (first - start) * 1000.0,
        "gpu_s": gpu_ms / 1000.0 if gpu_ms is not None else None,
        "output_tokens": int(generated.shape[1]),
    }


def summarize_cpg_arm(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("Cannot summarize empty CPG eval arm")
    n = len(records)
    first_pass = sum(1 for r in records if r["schema_valid"])
    illegal = sum(int(r["illegal_bindings"]) for r in records)
    role_metrics = evaluate_role_predictions(
        [r["parsed_roles"] if r["schema_valid"] else {} for r in records],
        [r["truth_roles"] for r in records],
    )
    compile_stats = _stats([r["compile_ms"] for r in records if r.get("compile_ms") is not None])
    gates = {
        "first_pass_gate": first_pass >= max(1, math.ceil(n * (46.0 / 48.0))),
        "zero_illegal_bindings": illegal == 0,
        "macro_f1_gate": role_metrics["macro_f1"] >= 0.75,
        "hazard_recall_gate": (role_metrics["hazard_recall"] is None or role_metrics["hazard_recall"] >= 0.90),
        "compile_p95_gate": (compile_stats["p95"] is not None and compile_stats["p95"] <= 6000.0),
    }
    return {
        "count": n,
        "first_pass_count": first_pass,
        "first_pass_rate": round(first_pass / n, 4),
        "illegal_bindings_total": illegal,
        "role_metrics": role_metrics,
        "compile_ms": compile_stats,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }


def run_cpg_benchmarks(
    model_dirs: Mapping[str, Path],
    cpg_manifest: Path,
    report_dir: Path,
    *,
    quantization: str = "bf16",
    max_visual_tokens: int = DEFAULT_MAX_VISUAL_TOKENS,
    resume: bool = False,
) -> dict[str, Any]:
    """Run paired No-SoM vs SoM CPG+role evaluation across mounted models on Blackwell 96 GB."""
    import torch

    hw = require_blackwell(torch)
    rows = _load_cpg_eval_rows(cpg_manifest)
    report_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"hardware": hw, "manifest": str(cpg_manifest), "samples": len(rows), "models": {}}

    for family, model_dir in model_dirs.items():
        rep_path = report_dir / f"cpg_eval_{family}.json"
        if resume and rep_path.is_file():
            cached = json.loads(rep_path.read_text(encoding="utf-8"))
            if cached.get("status") == "completed" and cached.get("samples") == len(rows):
                out["models"][family] = cached
                continue
        processor = model = None
        try:
            processor, model, load_info = _load_model(model_dir, torch, quantization=quantization)
            device = next(model.parameters()).device
            arms: dict[str, Any] = {}
            for use_som in (False, True):
                arm_name = "som" if use_som else "no_som"
                recs = [
                    compile_cpg_one(
                        cpg_manifest, row, processor, model,
                        use_som=use_som, device=device, torch=torch,
                        model_family=family, max_visual_tokens=max_visual_tokens,
                    )
                    for row in rows
                ]
                arms[arm_name] = summarize_cpg_arm(recs)
            som_delta = round(
                arms["som"]["role_metrics"]["macro_f1"] - arms["no_som"]["role_metrics"]["macro_f1"], 4
            )
            entry = {
                "status": "completed",
                "model_family": family,
                "quantization": quantization,
                "samples": len(rows),
                "load": load_info,
                "peaks": _peaks(torch),
                "arms": arms,
                "som_macro_f1_delta": som_delta,
                "som_uplift_gate_5pp": som_delta >= 0.05,
                "vram_peak_gate_76gib": _peaks(torch)["peak_allocated_gib"] <= 76.0,
            }
        except Exception as exc:
            entry = {"status": "failed", "model_family": family, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            del processor, model
            gc.collect()
            torch.cuda.empty_cache()
        rep_path.write_text(report_json_dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        out["models"][family] = entry
    return out


def _cpg_eval_smoke_check() -> dict[str, Any]:
    """CPU-only positive + negative smoke for Wave 10.1 dual-arm No-SoM vs SoM CPG eval."""
    import numpy as np
    from types import SimpleNamespace

    valid_payload = {
        "policy": {
            "schema_version": "ggc_policy_v2",
            "ttl_frames": 300,
            "model_class": "constant_velocity",
            "weights": {"survive": 1.2, "reward": 0.8, "progress": 0.5, "explore": 0.3},
            "rules": [{"id": "r1", "when": {"fact": "hazard_imminent", "op": "eq", "value": True}, "action_kind": "evade_max_ttc"}],
            "params": {
                "ttc_horizon_frames": 8, "dodge_margin_px": 16.0, "bfs_horizon": 8,
                "bfs_budget_us": 1500, "roi_min_samples": 2, "stall_frames": 120,
            },
        },
        "roles": {"M1": "hero", "M2": "hazard", "M3": "reward"},
    }
    bad_binding_payload = {
        **valid_payload,
        "roles": {"M1": "hero", "M99": "hazard"},
    }

    class _Batch(dict):
        def to(self, _dev):
            return self

    class _FakeProc:
        def __init__(self, payload: dict):
            self.payload = payload

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking=None):
            assert not tokenize and add_generation_prompt
            return messages[-1]["content"][-1]["text"]

        def __call__(self, *, text, images, return_tensors):
            assert len(images) == 1 and images[0].mode == "RGB"
            return _Batch(input_ids=np.array([[11, 5, 5]]), pixel_values=tuple(np.asarray(i) for i in images))

        def batch_decode(self, output, *, skip_special_tokens):
            return [json.dumps(self.payload)]

    class _FakeMod:
        config = SimpleNamespace(image_token_id=5, model_type="qwen3_5")

        def generate(self, *, input_ids, pixel_values, max_new_tokens, do_sample, streamer):
            streamer.put(input_ids)
            streamer.put(np.array([20]))
            streamer.end()
            return np.concatenate([input_ids, [[20]]], axis=1)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        img_p = tdir / "frame0.png"
        Image.new("RGB", (320, 240), (20, 24, 32)).save(img_p)
        row = {
            "sample_id": "smoke_cpg_01",
            "bucket": "survival_evade",
            "raw_image": "frame0.png",
            "world_summary": {"mode": "gameplay", "controls": ["ArrowLeft", "ArrowRight"]},
            "marks": [
                {"mark_id": "M1", "x": 0.3, "y": 0.5, "w": 0.08, "h": 0.08, "kind_hint": "hero"},
                {"mark_id": "M2", "x": 0.7, "y": 0.5, "w": 0.08, "h": 0.08, "vx": -0.2, "kind_hint": "hazard"},
                {"mark_id": "M3", "x": 0.5, "y": 0.25, "w": 0.06, "h": 0.06, "kind_hint": "reward"},
            ],
            "truth_roles": {"M1": "hero", "M2": "hazard", "M3": "reward"},
        }
        man = tdir / "cpg.jsonl"
        man.write_text(json.dumps(row) + "\n", encoding="utf-8")
        r_nosom = compile_cpg_one(man, row, _FakeProc(valid_payload), _FakeMod(), use_som=False, device="cpu")
        r_som = compile_cpg_one(man, row, _FakeProc(valid_payload), _FakeMod(), use_som=True, device="cpu")
        r_bad = compile_cpg_one(man, row, _FakeProc(bad_binding_payload), _FakeMod(), use_som=True, device="cpu")
        assert r_nosom["schema_valid"] and r_som["schema_valid"]
        assert not r_bad["schema_valid"] and r_bad["illegal_bindings"] == 1
        sum_som = summarize_cpg_arm([r_som])
        assert sum_som["all_gates_pass"] and sum_som["role_metrics"]["macro_f1"] == 1.0
        return {
            "no_som_valid": r_nosom["schema_valid"],
            "som_valid": r_som["schema_valid"],
            "illegal_binding_rejected": (not r_bad["schema_valid"] and r_bad["illegal_bindings"] == 1),
            "som_macro_f1": sum_som["role_metrics"]["macro_f1"],
        }


def evaluate_cpg_v3_sample(raw: str, allowed_mark_ids: Collection[str]) -> dict[str, Any]:
    """Score a single response before and after deterministic CPG v3 repair."""
    before = validate_cpg_eval_response(raw, allowed_mark_ids)
    repair = repair_cpg_v3_json_report(raw, allowed_mark_ids)
    after = validate_cpg_eval_response(repair.text, allowed_mark_ids)
    valid = repair.parsed and not repair.errors and after["schema_valid"]
    return {
        "raw_json_valid": before["raw_json_ok"],
        "raw_schema_valid": before["schema_valid"],
        "post_repair_valid": valid,
        "illegal_bindings": after["illegal_bindings"],
        "dropped_mark_ids": list(repair.dropped_mark_ids),
        "dropped_illegal_roles": [note for note in repair.repairs if note.startswith("illegal_role_dropped:")],
        "parsed_roles": after["parsed_roles"] if valid else {},
        "repairs": list(repair.repairs),
        "raw_errors": before["errors"],
        "post_repair_errors": [*repair.errors, *after["errors"]],
    }


def _read_cpg_v3_corpus(
    source: Path, *, max_samples: int | None = None,
) -> tuple[bytes, list[tuple[dict[str, Any], bytes]]]:
    """Read raw PNGs and their manifest from a directory, JSONL, or tarball without extraction."""
    def read_samples(manifest: bytes, read_image: Callable[[PurePosixPath], bytes]):
        samples = []
        for row in _parse_cpg_eval_rows(manifest.decode("utf-8"), source)[:max_samples]:
            name = row["raw_image"]
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name or relative.suffix != ".png":
                raise ValueError(f"Invalid CPG image path: {name!r}")
            samples.append((row, read_image(relative)))
        return manifest, samples

    if source.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(source, "r:*") as archive:
            files = {}
            for member in archive:
                name = PurePosixPath(member.name)
                if member.isfile():
                    if name in files:
                        raise ValueError(f"Duplicate CPG archive member: {name}")
                    files[name] = member
            manifests = [name for name in files if name.suffix == ".jsonl"]
            if len(manifests) != 1:
                raise ValueError(f"Expected one CPG JSONL manifest in {source}")

            def read_member(name: PurePosixPath) -> bytes:
                if name not in files:
                    raise FileNotFoundError(f"Missing CPG archive member: {name}")
                with archive.extractfile(files[name]) as handle:
                    return handle.read()

            manifest = manifests[0]
            return read_samples(read_member(manifest), lambda relative: read_member(manifest.parent / relative))

    manifest_path = source / "cpg_eval_48.jsonl" if source.is_dir() else source
    directory = manifest_path.parent

    def read_image(relative: PurePosixPath) -> bytes:
        path = directory.joinpath(*relative.parts).resolve()
        if not path.is_relative_to(directory):
            raise ValueError(f"CPG image escapes its corpus directory: {relative}")
        return path.read_bytes()

    return read_samples(manifest_path.read_bytes(), read_image)


def _prepare_cpg_v3_sample(sample: tuple[dict[str, Any], bytes]):
    row, data = sample
    sha256 = hashlib.sha256(data).hexdigest()
    if row.get("raw_sha256", sha256) != sha256:
        raise ValueError(f"CPG image SHA-256 mismatch: {row['raw_image']}")
    with Image.open(io.BytesIO(data)) as image:
        raw = image.convert("RGB")
    som, mark_map = render_som(raw, row.get("marks") or [])
    return row, sha256, {"plain": raw, "som": som}, mark_map


def _compile_cpg_v3_arm(row, image, mark_map, arm, generate):
    start = time.perf_counter()
    messages = build_cpg_v3_messages(row.get("world_summary") or {}, mark_map, use_som=arm == "som")
    allowed = json.loads(messages[-1]["content"][-1]["text"])["marks"]
    generation_error = None
    first_token_at = visual_tokens = None
    try:
        response = generate(messages, image)
        if isinstance(response, str):
            raw = response
        else:
            raw, first_token_at, visual_tokens, generation_error = response
    except _VisualTokenBudgetError as exc:
        raw = ""
        visual_tokens = exc.stats.visual_tokens
        generation_error = exc.reason
    score = evaluate_cpg_v3_sample(raw, allowed.keys())
    return {
        **score,
        "sample_id": row["sample_id"],
        "bucket": row.get("bucket", "unknown"),
        "truth_roles": dict(row.get("truth_roles") or {}),
        "compile_ms": (time.perf_counter() - start) * 1000.0,
        "ttft_ms": (first_token_at - start) * 1000.0 if first_token_at is not None else None,
        "visual_tokens": visual_tokens,
        "generation_error": generation_error,
    }


def _summarize_cpg_v3_arm(records: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(records)
    return {
        "count": count,
        "raw_json_valid_rate": sum(r["raw_json_valid"] for r in records) / count,
        "raw_schema_valid_rate": sum(r["raw_schema_valid"] for r in records) / count,
        "post_repair_valid_rate": sum(r["post_repair_valid"] for r in records) / count,
        "raw_illegal_mark_rate": sum(bool(r["dropped_mark_ids"] or r["dropped_illegal_roles"]) for r in records) / count,
        "illegal_mark_rate": sum(bool(r["illegal_bindings"]) for r in records) / count,
        "illegal_bindings_total": sum(r["illegal_bindings"] for r in records),
        "role_metrics": evaluate_role_predictions(
            [r["parsed_roles"] for r in records], [r["truth_roles"] for r in records],
        ),
        "compile_ms": _stats([r["compile_ms"] for r in records]),
        "records": records,
    }


@contextmanager
def _cpg_v3_blackwell_runner(model_dir, family, torch, quantization, max_visual_tokens, telemetry):
    processor = model = None
    try:
        processor, model, load_info = _load_model(model_dir, torch, quantization=quantization)
        telemetry["model_load_s"] = load_info["load_s"]
        family = resolve_model_family(model, family)
        device = next(model.parameters()).device

        def generate(messages, image):
            prompt = apply_native_template(processor, messages, family)
            inputs, visual = _encode_visual_prompt(processor, model, prompt, [image], max_visual_tokens)
            clock = TokenClock()
            try:
                inputs = inputs.to(device)
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, streamer=clock)
            except (RuntimeError, ValueError) as exc:
                return "", None, visual.visual_tokens, f"{type(exc).__name__}: {exc}"
            if not clock.token_times:
                return "", None, visual.visual_tokens, "Model did not stream any generated tokens"
            raw = decode_generated_output(processor, model, output[:, inputs["input_ids"].shape[1]:])
            return raw, clock.token_times[0], visual.visual_tokens, None

        yield generate
    finally:
        if torch.cuda.is_available():
            telemetry["peak_vram_gib"] = torch.cuda.max_memory_allocated() / GIB
        processor = model = None
        gc.collect()
        torch.cuda.empty_cache()


def run_cpg_v3_eval(
    model_dirs: Mapping[str, Path],
    corpus: Path,
    report_dir: Path,
    *,
    quantization: str = "bf16",
    max_visual_tokens: int = DEFAULT_MAX_VISUAL_TOKENS,
    max_samples: int | None = None,
    resume: bool = False,
    model_runner: Callable[[str, Path, list[dict[str, Any]], Image.Image], str] | None = None,
) -> dict[str, Any]:
    """Benchmark paired Plain and SoM responses. A supplied runner skips all GPU/model loading."""
    if quantization not in VLM_QUANTIZATIONS or type(max_visual_tokens) is not int or max_visual_tokens < 1:
        raise ValueError("Expected a supported quantization and positive max_visual_tokens")
    if max_samples is not None and (type(max_samples) is not int or max_samples < 1):
        raise ValueError("Expected positive max_samples")
    corpus, report_dir = Path(corpus).resolve(), Path(report_dir)
    manifest, samples = _read_cpg_v3_corpus(corpus, max_samples=max_samples)
    with ThreadPoolExecutor(max_workers=min(4, len(samples))) as pool:
        prepared = list(pool.map(_prepare_cpg_v3_sample, samples))
    corpus_fingerprint = hashlib.sha256(manifest)
    for _, image_hash, _, _ in prepared:
        corpus_fingerprint.update(bytes.fromhex(image_hash))
    code_files = [
        Path(__file__),
        *(ROOT / "src" / "game_compiler" / f"{name}.py"
          for name in ("compiler", "cpg_v3_prompt", "policy_engine", "som")),
    ]
    run_input = {
        "corpus_sha256": corpus_fingerprint.hexdigest(),
        "code_sha256": {path.name: _hash_file(path) for path in code_files},
        "prompt_version": CPG_V3_PROMPT_VERSION,
        "quantization": quantization,
        "max_visual_tokens": max_visual_tokens,
        "max_samples": max_samples,
        "max_output_tokens": MAX_NEW_TOKENS,
        "runner": "blackwell" if model_runner is None else "stub",
    }
    hardware = None
    if model_runner is None:
        import torch

        hardware = require_blackwell(torch)
    models = {}
    for family, path in model_dirs.items():
        if family not in {"auto", "qwen3_5", "qwen3_vl", "gemma4"}:
            raise ValueError(f"Unsupported model family: {family}")
        model_dir = Path(path).resolve()
        report_path = report_dir / f"cpg_v3_eval_{family}.json"
        telemetry: dict[str, float | None] = dict.fromkeys((
            "model_load_s", "peak_vram_gib", "avg_ttft_ms", "avg_visual_tokens",
            "illegal_binding_rate", "som_f1_delta", "som_valid_delta",
        ))
        try:
            model_files = {}
            if model_runner is None:
                for weight in _model_files(model_dir):
                    info = weight.stat()
                    model_files[weight.relative_to(model_dir).as_posix()] = [info.st_size, info.st_mtime_ns]
            model_input = {
                **run_input, "model_dir": str(model_dir), "model_family": family,
                "model_files": model_files, "hardware": hardware,
            }
            fingerprint = hashlib.sha256(report_json_dumps(model_input, sort_keys=True).encode()).hexdigest()
            cached = _completed_report(report_path, fingerprint) if resume else None
            if cached is not None and cached.get("status") == "completed":
                models[family] = {**cached, "resumed": True}
                continue
            if model_runner is None:
                runner = _cpg_v3_blackwell_runner(model_dir, family, torch, quantization, max_visual_tokens, telemetry)
            else:
                def generate_stub(messages, image):
                    return model_runner(family, model_dir, messages, image)

                runner = nullcontext(generate_stub)
            records = {arm: [] for arm in CPG_V3_ARMS}
            with runner as generate:
                for index, (row, _, images, mark_map) in enumerate(prepared):
                    # Balance which arm runs first while keeping each sample's calls adjacent.
                    order = CPG_V3_ARMS if index % 2 == 0 else CPG_V3_ARMS[::-1]
                    for arm in order:
                        records[arm].append(_compile_cpg_v3_arm(row, images[arm], mark_map, arm, generate))
            arms = {arm: _summarize_cpg_v3_arm(items) for arm, items in records.items()}
            plain, som = arms["plain"], arms["som"]
            all_records = records["plain"] + records["som"]
            generation_error_rate = sum(r["generation_error"] is not None for r in all_records) / len(all_records)
            quality_failed = (
                max(plain["post_repair_valid_rate"], som["post_repair_valid_rate"]) <= 0.0
                or generation_error_rate >= 0.5
            )
            for field in ("ttft_ms", "visual_tokens"):
                values = [r[field] for r in all_records if r[field] is not None]
                telemetry[f"avg_{field}"] = statistics.mean(values) if values else None
            telemetry.update(
                illegal_binding_rate=sum(bool(r["illegal_bindings"]) for r in all_records) / len(all_records),
                som_f1_delta=round(som["role_metrics"]["macro_f1"] - plain["role_metrics"]["macro_f1"], 4),
                som_valid_delta=som["post_repair_valid_rate"] - plain["post_repair_valid_rate"],
            )
            entry = {
                **model_input,
                **telemetry,
                "status": "failed_quality_gate" if quality_failed else "completed",
                "run_fingerprint": fingerprint,
                "samples": len(samples),
                "arms": arms,
                "generation_error_rate": generation_error_rate,
                "som_macro_f1_delta": telemetry["som_f1_delta"],
            }
        except Exception as exc:
            entry = {**telemetry, "status": "failed", "model_family": family, "error": f"{type(exc).__name__}: {exc}"}
        _write_json_atomic(report_path, entry)
        marker_path = report_path.with_suffix(".complete.json")
        if entry["status"] == "completed":
            _write_json_atomic(marker_path, {"run_fingerprint": fingerprint, "report_sha256": _hash_file(report_path)})
        else:
            marker_path.unlink(missing_ok=True)
        models[family] = entry
    return {
        "hardware": hardware, "corpus": str(corpus), "prompt_version": CPG_V3_PROMPT_VERSION,
        "samples": len(samples), "models": models,
    }


def _cpg_v3_eval_smoke_check() -> None:
    example = cpg_v3_few_shot_examples()[0]
    image = Image.new("RGB", (96, 64))
    row = {"sample_id": "smoke_cpg_v3", "truth_roles": example.output["roles"]}
    marks = [
        {"mark_id": mark_id, "x": i / (len(example.mark_ids) + 1)}
        for i, mark_id in enumerate(example.mark_ids, 1)
    ]
    overlay, mark_map = render_som(image, marks)

    def generate(messages, frame):
        prompt = json.loads(messages[-1]["content"][-1]["text"])
        assert set(prompt["marks"]) == set(example.mark_ids)
        if prompt["arm"] == "som":
            assert frame is overlay
            return "<think>check</think>\n```json\n" + example.output_text[:-1] + "\n```"
        assert frame is image
        return example.output_text

    plain = _compile_cpg_v3_arm(row, image, mark_map, "plain", generate)
    som = _compile_cpg_v3_arm(row, overlay, mark_map, "som", generate)
    assert plain["raw_schema_valid"] and plain["post_repair_valid"]
    assert not som["raw_json_valid"] and som["post_repair_valid"]
    assert plain["parsed_roles"] == som["parsed_roles"] == row["truth_roles"]
    assert plain["illegal_bindings"] == som["illegal_bindings"] == 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--smoke", action="store_true", help="run all model-family stubs on the checked-in tiny fixture")
    action.add_argument("--check-corpus", type=Path, help="verify a corpus JSONL, directory, or tar.gz without GPU")
    action.add_argument("--model-dir", type=Path, help="benchmark a mounted offline checkpoint on the required GPU")
    action.add_argument("--model", action="append", metavar="FAMILY=PATH", help="benchmark one mount per repeated model family")
    parser.add_argument("--corpus", type=Path, help="formal JSONL, corpus directory, or corpus tar.gz for a benchmark")
    cpg_modes = parser.add_mutually_exclusive_group()
    cpg_modes.add_argument("--cpg-eval", type=Path, help="Wave 10.1 dual-arm No-SoM vs SoM CPG evaluation JSONL manifest")
    cpg_modes.add_argument(
        "--cpg-v3-eval", type=Path, nargs="?", const=CPG_V3_CORPUS, metavar="CORPUS",
        help="Wave 12 paired Plain vs SoM CPG v3 evaluation (default: runs/cpg_eval_48.tar.gz)",
    )
    parser.add_argument("--calibration", type=Path, help="override the sibling calibration JSONL")
    parser.add_argument("--cache-root", type=Path, help="directory for content-addressed archive extraction")
    parser.add_argument("--report", type=Path, help="destination for the machine-readable GPU benchmark report")
    parser.add_argument("--report-dir", type=Path, help="directory for report_<family>.json and completion markers")
    parser.add_argument("--model-family", choices=("auto", "qwen3_5", "qwen3_vl", "gemma4"), default="auto")
    parser.add_argument("--quantization", choices=VLM_QUANTIZATIONS, default="nf4")
    parser.add_argument("--max-visual-tokens", type=int, default=DEFAULT_MAX_VISUAL_TOKENS)
    parser.add_argument("--max-samples", type=int, help="Limit --cpg-v3-eval to this many pairs (default: all)")
    parser.add_argument("--resume", action="store_true", help="reuse verified completion markers for unchanged model runs")
    parser.add_argument("--gga-root", type=Path, help="mounted official API 1.3 directory")
    args = parser.parse_args(argv)
    if args.cpg_v3_eval is not None and (args.report_dir is None or not (args.model or args.model_dir)):
        parser.error("--cpg-v3-eval requires --report-dir and --model or --model-dir")
    if args.max_samples is not None and (args.cpg_v3_eval is None or args.max_samples < 1):
        parser.error("--max-samples requires --cpg-v3-eval and a positive pair count")
    failed = False
    if args.smoke:
        result = smoke_test()
    elif args.check_corpus is not None:
        result = check_corpus(args.check_corpus, calibration_manifest=args.calibration, cache_root=args.cache_root)
    else:
        if args.cpg_eval is not None or args.cpg_v3_eval is not None:
            if args.report_dir is None:
                parser.error("--cpg-eval requires --report-dir")
            if args.model:
                model_dirs = {}
                for value in args.model:
                    family, _, path = value.partition("=")
                    if not path or family not in {"qwen3_5", "qwen3_vl", "gemma4"} or family in model_dirs:
                        parser.error("Each --model requires a distinct FAMILY=PATH with a supported family")
                    model_dirs[family] = Path(path)
            else:
                model_dirs = {args.model_family: args.model_dir}
            run_cpg = run_cpg_v3_eval if args.cpg_v3_eval is not None else run_cpg_benchmarks
            result = run_cpg(
                model_dirs, args.cpg_v3_eval or args.cpg_eval, args.report_dir,
                quantization=args.quantization, max_visual_tokens=args.max_visual_tokens, resume=args.resume,
                **({"max_samples": args.max_samples} if args.cpg_v3_eval is not None else {}),
            )
            failed = any(r.get("status") in {"failed", "failed_quality_gate"} for r in result["models"].values())
        else:
            if args.corpus is None or (args.report is None) == (args.report_dir is None):
                parser.error("A model benchmark requires --corpus and exactly one of --report or --report-dir")
            if args.max_visual_tokens < 1:
                parser.error("--max-visual-tokens must be positive")
            if args.model:
                if args.report is not None or args.model_family != "auto":
                    parser.error("--model requires --report-dir and declares its family in FAMILY=PATH")
                model_dirs = {}
                for value in args.model:
                    family, _, path = value.partition("=")
                    if not path or family not in {"qwen3_5", "qwen3_vl", "gemma4"} or family in model_dirs:
                        parser.error("Each --model requires a distinct FAMILY=PATH with a supported family")
                    model_dirs[family] = Path(path)
            else:
                model_dirs = {args.model_family: args.model_dir}
            manifest = resolve_corpus_source(args.corpus, cache_root=args.cache_root)
            reports = run_benchmarks(
                model_dirs, manifest, args.report_dir or args.report.parent, calibration_manifest=args.calibration,
                gga_root=args.gga_root, quantization=args.quantization, max_visual_tokens=args.max_visual_tokens,
                resume=args.resume, single_report=args.report,
            )
            failed = any(report["status"] == "failed" for report in reports.values())
            result = {"models": reports} if args.model else reports[args.model_family]
    print(report_json_dumps(result, ensure_ascii=False, indent=2))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
