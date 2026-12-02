"""Offline Track C benchmark with a smoke test that needs no model or CUDA."""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_compile_requests import (
    CALIBRATION_NAME, CALIBRATION_WARMUP_COUNT, CROP_BOXES, SAMPLE_DIR, SAMPLE_NAME,
)
from src.game_compiler.compiler import MAX_OUTPUT_TOKENS, _check_device_residency, _load_offline_vlm, _visual_token_count
from src.game_compiler.contracts import FrameStamp, FrameView, TriState
from src.game_compiler.dsl import ALLOWED_FACTS, DSLValidationError, parse_validate
from src.game_compiler.skills import SKILL_CATALOG

MAX_NEW_TOKENS = MAX_OUTPUT_TOKENS
FORMAL_COUNT = 200
GIB = 1024**3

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

SYSTEM_PROMPT = (
    "You compile a game observation into a short CHIMERA Game Compiler plan. "
    "The images show the reduced full frame, crop 1, then crop 2. "
    "Use the screenshot, the brief and the typed facts as evidence. "
    "Choose a cautious observation plan when evidence is insufficient. "
    "Output one JSON object only. Never output pixels, unsupported fields or prose. "
    "Use call_skill with skill_id from allowed_skills, or observe_until with args.wait_fact. "
    "activate_target requires a visible, actionable target_handle from targets. "
    "Image crop handles are regions for observation only. "
    "Facts in predicates must be one of "
    f"{', '.join(sorted(ALLOWED_FACTS))}. "
    "Use 1–4 steps per option and define a postcondition or abort condition. "
    f"Example shape: {json.dumps(OBSERVE_PLAN, separators=(',', ':'))}"
)

PUBLIC_FIELDS = (
    "request_id", "schema_version", "stamp", "brief_description", "brief_controls",
    "viewport", "facts", "targets", "recent_progress", "allowed_skills", "crop_boxes",
)


def _read_rows(manifest: Path, expected_count: int) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != expected_count or len({row["request_id"] for row in rows}) != expected_count:
        raise ValueError(f"Expected {expected_count} unique requests in {manifest}")
    return rows


def read_manifest(manifest: Path, expected_count: int) -> list[dict[str, Any]]:
    rows = _read_rows(manifest, expected_count)
    counts = Counter(row["category"] for row in rows)
    expected_categories = dict.fromkeys(CROP_BOXES, expected_count // len(CROP_BOXES))
    if counts != expected_categories:
        raise ValueError(f"Unexpected scenario distribution in {manifest}: {dict(counts)}")
    return rows


def read_calibration_manifest(manifest: Path, formal_rows: list[dict]) -> list[dict[str, Any]]:
    rows = _read_rows(manifest, CALIBRATION_WARMUP_COUNT + 1)
    if [row["calibration_stage"] for row in rows] != ["cold", *(["warmup"] * CALIBRATION_WARMUP_COUNT)]:
        raise ValueError("Calibration manifest must specify one cold row followed by ten warmup rows")

    for fields, calibration, formal in (
        (("request_id", "image_path", "image_sha256"), rows, formal_rows),
        (("source_file", "source_sha256"), [row["capture"] for row in rows], [row["capture"] for row in formal_rows]),
    ):
        for field in fields:
            unique = {row[field] for row in calibration}
            if len(unique) != len(rows) or unique.intersection(row[field] for row in formal):
                raise ValueError(f"Calibration must use unique captures disjoint from formal requests: {field}")
    return rows


def _open_screenshot(manifest: Path, row: dict) -> Image.Image:
    relative = Path(row["image_path"])
    if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".png":
        raise ValueError(f"Invalid fixture image path: {relative}")
    source = manifest.parent / relative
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
    full.thumbnail((640, 640), Image.Resampling.LANCZOS)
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
        crop.thumbnail((448, 448), Image.Resampling.LANCZOS)
        images.append(crop)
    return images


class TokenClock:
    """Timestamp Hugging Face streamer tokens after the initial prompt push."""

    def __init__(self) -> None:
        self._prompt_seen = False
        self.token_times: list[float] = []

    def put(self, _tokens: Any) -> None:
        if self._prompt_seen:
            self.token_times.append(time.perf_counter())
        self._prompt_seen = True

    def end(self) -> None:
        pass


def compile_one(
    manifest: Path, row: dict, processor: Any, model: Any, *,
    device: Any, torch: Any = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    images = load_visuals(manifest, row)
    payload = {key: row[key] for key in PUBLIC_FIELDS}
    messages = [{
        "role": "user",
        "content": [{"type": "image"} for _ in images] + [{
            "type": "text",
            "text": f"{SYSTEM_PROMPT}\nREQUEST\n{json.dumps(payload, ensure_ascii=False)}",
        }],
    }]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inputs = processor(text=[prompt], images=images, return_tensors="pt")
    if not any(key in inputs for key in ("pixel_values", "pixel_values_images")):
        raise RuntimeError("AutoProcessor did not produce visual tensors")
    visual_tokens = _visual_token_count(inputs, processor, model)
    if visual_tokens is None:
        raise RuntimeError("Processor/model did not expose countable image tokens")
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
    raw = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    error = None
    try:
        issued_stamp = FrameStamp(**row["stamp"])
        allowed_targets = {target["handle_id"] for target in row["targets"] if target["kind"] == "ocr_button"}
        parse_validate(raw, set(row["allowed_skills"]) & set(SKILL_CATALOG),
                       issued_stamp=issued_stamp, allowed_targets=allowed_targets)
    except DSLValidationError as exc:
        error = str(exc)
    complete = time.perf_counter()

    first = clock.token_times[0]
    span = clock.token_times[-1] - first
    return {
        "request_id": row["request_id"],
        "category": row["category"],
        "schema_valid": error is None,
        "schema_error": error,
        "raw": raw,
        "compile_ms": (complete - start) * 1000,
        "ttft_ms": (first - start) * 1000,
        "generation_ttft_ms": (first - generated_at) * 1000,
        "generation_cuda_event_ms": gpu_ms,
        "output_tokens": n_tokens,
        "decode_tokens_per_s": (n_tokens - 1) / span if span > 0 else None,
        "input_tokens": int(inputs["input_ids"].shape[1]),
        "visual_tokens": visual_tokens,
        "image_sizes": [list(image.size) for image in images],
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


def _load_model(model_dir: Path, torch: Any) -> tuple[Any, Any, dict[str, Any]]:
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    processor, model, placement = _load_offline_vlm(model_dir, torch)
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


def _stage(
    manifest: Path, rows: list[dict], processor: Any, model: Any, torch: Any, *,
    p0: Future | None = None,
) -> dict[str, Any]:
    torch.cuda.reset_peak_memory_stats()
    device = model.get_input_embeddings().weight.device
    results = []
    for row in rows:
        if p0 is not None and p0.done():
            p0.result()
            raise RuntimeError("P0 replay stopped during formal compilation")
        results.append(compile_one(manifest, row, processor, model, device=device, torch=torch))
    return {
        "count": len(results),
        "schema_valid_rate": sum(result["schema_valid"] for result in results) / len(results),
        "compile_ms": _stats([result["compile_ms"] for result in results]),
        "ttft_ms": _stats([result["ttft_ms"] for result in results]),
        "decode_tokens_per_s": _stats([result["decode_tokens_per_s"] for result in results if result["decode_tokens_per_s"] is not None]),
        "generation_cuda_event_seconds": sum(result["generation_cuda_event_ms"] for result in results) / 1000,
        **_peaks(torch),
        "results": results,
    }


def _load_gga() -> None:
    official_package = ROOT / "data"
    if (official_package / "gga" / "protocol.py").is_file() and str(official_package) not in sys.path:
        sys.path.insert(0, str(official_package))


def _replay_protocols(manifest: Path, rows: list[dict]) -> list[tuple[dict, list[bytes]]]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["stamp"]["episode_epoch"]].append(row)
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
) -> list[tuple[float, float]]:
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
            intervals.append((started, time.perf_counter()))
            validate(action.tool, action.params, width, height)
            index += 1
            due += 0.2
            stop.wait(max(0, due - time.perf_counter()))
    finally:
        agent.ocr.close()
    return intervals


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


def _fingerprint_weights(model_dir: Path) -> dict[str, str]:
    paths = sorted(
        path for path in model_dir.rglob("*")
        if path.is_file() and path.suffix in {".safetensors", ".bin", ".json", ".jinja", ".model"}
    )
    if not any(path.suffix in {".safetensors", ".bin"} for path in paths):
        raise RuntimeError("No local weight shards found to fingerprint")
    with ThreadPoolExecutor(max_workers=min(len(paths), 4)) as pool:
        return {str(path.relative_to(model_dir)): sha for path, sha in zip(paths, pool.map(_hash_file, paths), strict=True)}


def run_benchmark(
    model_dir: Path, manifest: Path, report_path: Path, *, calibration_manifest: Path | None = None,
) -> dict[str, Any]:
    import torch
    import transformers

    hardware = require_blackwell(torch)
    _load_gga()
    model_dir, manifest = Path(model_dir), Path(manifest)
    calibration_manifest = Path(calibration_manifest) if calibration_manifest is not None else manifest.with_name(CALIBRATION_NAME)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Mount a local offline model directory: {model_dir}")
    rows = read_manifest(manifest, FORMAL_COUNT)
    calibration = read_calibration_manifest(calibration_manifest, rows)
    probes = _runtime_probes(rows)
    # Preflight read and JPEG conversion finish before model loading and timed generation.
    episodes = _replay_protocols(manifest, rows)
    processor, model, load = _load_model(model_dir, torch)
    cold = _stage(calibration_manifest, calibration[:1], processor, model, torch)
    warmup = _stage(calibration_manifest, calibration[1:], processor, model, torch)

    ready, begin, stop = Event(), Event(), Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        p0 = pool.submit(_p0_loop, episodes, ready, begin, stop)
        try:
            if not ready.wait(30):
                if p0.done():
                    p0.result()
                raise RuntimeError("P0 replay did not finish offline initialization")
            formal_start = time.perf_counter()
            begin.set()
            formal = _stage(manifest, rows, processor, model, torch, p0=p0)
        finally:
            formal_end = time.perf_counter()
            stop.set()
            begin.set()
        intervals = p0.result()
    p0_ms = [(end - start) * 1000 for start, end in intervals if end >= formal_start and start <= formal_end]
    if not p0_ms:
        raise RuntimeError("No P0 decisions overlapped the formal benchmark")
    p0_report = {"profile": "P0 historical screenshot replay at 5 Hz", "step_ms": _stats(p0_ms), "samples_ms": p0_ms}

    code_paths = [Path(__file__), *sorted((ROOT / "src" / "game_compiler").glob("*.py")), ROOT / "src" / "chimera_agent.py"]
    report = {
        "hardware": hardware,
        "software": {"python": sys.version, "torch": torch.__version__, "transformers": transformers.__version__},
        "model_dir": str(model_dir),
        "weight_sha256": _fingerprint_weights(model_dir),
        "code_sha256": {str(path.relative_to(ROOT)): _hash_file(path) for path in code_paths},
        "manifest_sha256": _hash_file(manifest),
        "calibration_manifest_sha256": _hash_file(calibration_manifest),
        "distinct_screenshots": len({row["image_sha256"] for row in rows}),
        "compile_concurrency": 1,
        "max_output_tokens": MAX_NEW_TOKENS,
        "load": load,
        "cold": cold,
        "warmup": warmup,
        "formal": formal,
        "runtime_probes": probes,
        "concurrent_p0": p0_report,
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def smoke_test(manifest: Path = SAMPLE_DIR / SAMPLE_NAME) -> dict[str, Any]:
    """Run raster preprocessing, chat, streaming and DSL validation without a GPU."""
    from types import SimpleNamespace

    import numpy as np

    class Batch(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    class FakeProcessor:
        def __init__(self, output: dict):
            self.output = output

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
            assert not tokenize and add_generation_prompt and not enable_thinking
            items = messages[0]["content"]
            assert [item["type"] for item in items] == ["image", "image", "image", "text"]
            return items[-1]["text"]

        def __call__(self, *, text, images, return_tensors):
            assert len(text) == 1 and "REQUEST" in text[0] and return_tensors == "pt"
            assert len(images) == 3 and all(isinstance(image, Image.Image) and image.mode == "RGB" for image in images)
            return Batch(
                input_ids=np.array([[17, 5, 5, 5]]),
                pixel_values=tuple(np.asarray(image) for image in images),
            )

        def batch_decode(self, output, *, skip_special_tokens):
            assert skip_special_tokens and output.shape == (1, 3)
            return [json.dumps(self.output)]

    class FakeModel:
        config = SimpleNamespace(image_token_id=5)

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
    return {
        "requests": len(results), "visual_inputs_per_request": 3, "schema_valid": len(results),
        "wrong_gpu_rejected": True, "cpu_buffer_residency_checked": True,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run on the checked-in tiny fixture")
    args = parser.parse_args()
    if not args.smoke:
        parser.error("use --smoke or run the notebook for a Blackwell benchmark")
    print(json.dumps(smoke_test(), ensure_ascii=False))
