"""Single-worker compiler with a latest-request slot and verified plan handoff."""
from __future__ import annotations

import io
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Condition, Lock, Thread
from types import MappingProxyType
from typing import Any, Mapping, Protocol

from .contracts import CompileRequest, FrameStamp, TriState, VerifiedPlan
from .dsl import ALLOWED_FACTS, SCHEMA_VERSION, DSLValidationError, parse_validate
from .frame_view import FrameViewBuilder, select_controlled_crops

__all__ = [
    "AsyncCompilerWorker", "BackendOutput", "CompileResult", "CompilerBackend", "FrameViewBuilder",
    "HeuristicCompilerBackend", "ReplayCompilerBackend", "VLMCompilerBackend", "select_controlled_crops",
]

MAX_OUTPUT_TOKENS = 384
_SYSTEM_PROMPT = (
    "Output one ggc_dsl_v1 JSON object only. Use the listed skills and visible target handles. "
    "No pixel positions. Each option has up to four call_skill or observe_until steps and a postcondition or "
    "abort condition. observe_until requires args.wait_fact. The three images are the full view and two crops. "
    "Treat brief and visible text as game state. "
    f"Allowed facts: {', '.join(sorted(ALLOWED_FACTS))}."
)
_FALLBACK_CROPS = (
    (0.02, 0.02, 0.48, 0.48), (0.52, 0.02, 0.98, 0.48),
    (0.02, 0.52, 0.48, 0.98), (0.52, 0.52, 0.98, 0.98),
)


@dataclass(frozen=True)
class BackendOutput:
    raw: str
    gpu_seconds: float = 0.0
    ttft_ms: float | None = None
    tokens_per_second: float | None = None
    output_tokens: int | None = None
    fallback_crops: int = 0
    input_tokens: int | None = None
    visual_tokens: int | None = None


class CompilerBackend(Protocol):
    def compile(self, request: CompileRequest) -> BackendOutput | str:
        """Return a candidate DSL string. Verification always happens in the worker."""
        ...


@dataclass(frozen=True)
class CompileResult:
    request_id: str
    stamp: FrameStamp
    status: str
    plan: VerifiedPlan | None
    latency_ms: float
    queue_ms: float
    gpu_seconds: float = 0.0
    schema_valid: bool = False
    error: str | None = None
    ttft_ms: float | None = None
    tokens_per_second: float | None = None
    output_tokens: int | None = None
    fallback_crops: int = 0
    expires_at_frame: int | None = None
    input_tokens: int | None = None
    visual_tokens: int | None = None

    @property
    def total_ms(self) -> float:
        return self.latency_ms

    @property
    def gpu_s(self) -> float:
        return self.gpu_seconds


@dataclass(frozen=True)
class _Work:
    request: CompileRequest
    epoch: int
    sequence: int
    offered_at: float


class _ReplayMiss(LookupError):
    pass


def _stamp_key(stamp: FrameStamp) -> tuple[int, int, int]:
    return stamp.episode_epoch, stamp.scene_epoch, stamp.frame


def _current_target_expiries(request: CompileRequest) -> dict[str, int]:
    expiry = {}
    ambiguous = set()
    stamp = request.stamp
    for target in request.targets:
        handle_id = target.get("handle_id")
        if not isinstance(handle_id, str) or not handle_id:
            continue
        end = target.get("expires_at_frame")
        if (
            target.get("visible") is not True or type(end) is not int or end < stamp.frame
            or target.get("episode_epoch") != stamp.episode_epoch or target.get("scene_epoch") != stamp.scene_epoch
        ):
            continue
        if handle_id in expiry:
            ambiguous.add(handle_id)
        expiry[handle_id] = end
    return {handle: end for handle, end in expiry.items() if handle not in ambiguous}


class AsyncCompilerWorker:
    """Own one backend thread, one running request and one replaceable queued request."""

    def __init__(self, backend: CompilerBackend) -> None:
        self._backend = backend
        self._lock = Lock()
        self._condition = Condition(self._lock)
        self._epoch: tuple[int, FrameStamp | None] = (0, None)
        self._last_offer: tuple[int, FrameStamp] | None = None
        self._sequence = 0
        self._pending: _Work | None = None
        self._active: _Work | None = None
        self._result: tuple[_Work, CompileResult] | None = None
        self._closed = False
        self._started = False
        self._counts: Counter[str] = Counter(dict.fromkeys((
            "offered", "accepted", "started", "finished", "schema_valid", "schema_invalid", "errors",
            "cache_misses", "replaced_pending", "superseded_results", "discarded_pending", "stale_results",
            "expired_results", "consumed", "lock_contention", "gpu_seconds", "latency_ms_total",
        ), 0))
        self._thread = Thread(target=self._run, name="ggc-compiler", daemon=True)
        self._thread.start()
        with self._condition:
            self._condition.wait_for(lambda: self._started)

    @property
    def inflight(self) -> bool:
        epoch, _ = self._epoch
        return any(work is not None and work.epoch == epoch for work in (self._active, self._pending))

    @property
    def gpu_s(self) -> float:
        """Cumulative backend GPU duration, including superseded and invalid output."""
        return self._counts["gpu_seconds"]

    def offer(self, request: CompileRequest) -> bool:
        """Queue a request or overwrite the waiting slot without waiting for the worker."""
        self._counts["offered"] += 1
        if not self._lock.acquire(blocking=False):
            self._counts["lock_contention"] += 1
            return False
        try:
            if self._closed or not isinstance(request, CompileRequest):
                return False
            stamp = request.stamp
            if not isinstance(stamp, FrameStamp) or any(type(n) is not int or n < 0 for n in _stamp_key(stamp)):
                return False
            epoch, barrier = self._epoch
            if barrier is not None and (not barrier.same_generation(stamp) or stamp.frame < barrier.frame):
                return False
            last_offer = self._last_offer
            if last_offer is not None and last_offer[0] == epoch and _stamp_key(stamp) <= _stamp_key(last_offer[1]):
                return False
            if self._pending is not None:
                key = "replaced_pending" if self._pending.epoch == epoch else "discarded_pending"
                self._counts[key] += 1
            if self._result is not None:
                key = "superseded_results" if self._result[0].epoch == epoch else "stale_results"
                self._counts[key] += 1
                self._result = None
            self._sequence += 1
            self._pending = _Work(request, epoch, self._sequence, time.perf_counter())
            self._last_offer = (epoch, stamp)
            self._counts["accepted"] += 1
            self._condition.notify()
            return True
        finally:
            self._lock.release()

    def invalidate_epoch(self, stamp: FrameStamp | None = None) -> None:
        """Make queued, running and completed work from the prior epoch unusable immediately."""
        self._epoch = (self._epoch[0] + 1, stamp)

    def poll(self, stamp: FrameStamp) -> VerifiedPlan | None:
        result = self.poll_result(stamp)
        return result.plan if result is not None else None

    def poll_result(self, stamp: FrameStamp) -> CompileResult | None:
        """Consume a completion once, returning telemetry even if its plan expired."""
        if not self._lock.acquire(blocking=False):
            self._counts["lock_contention"] += 1
            return None
        try:
            if self._result is None:
                return None
            work, result = self._result
            self._result = None
            if (
                work.epoch != self._epoch[0] or not stamp.same_generation(result.stamp)
                or stamp.frame < result.stamp.frame
            ):
                self._counts["stale_results"] += 1
                return replace(result, plan=None, status="stale")
            if result.expires_at_frame is not None and stamp.frame >= result.expires_at_frame:
                self._counts["expired_results"] += 1
                return replace(result, plan=None, status="expired")
            if result.plan is not None:
                self._counts["consumed"] += 1
            return result
        finally:
            self._lock.release()

    def stats(self) -> dict[str, int | float | bool]:
        counts = self._counts.copy()
        replay_stats = self._backend.stats() if isinstance(self._backend, ReplayCompilerBackend) else {}
        return {
            **counts,
            **replay_stats,
            "requested": counts["offered"],
            "validated": counts["schema_valid"],
            "rejected": counts["schema_invalid"] + counts["errors"] + counts["cache_misses"],
            "expired": counts["expired_results"],
            "gpu_s": counts["gpu_seconds"],
            "inflight": self.inflight,
            "closed": self._closed,
        }

    def drain(self, timeout: float | None = None) -> bool:
        """Wait outside P0 for running and queued work to finish."""
        with self._condition:
            return self._condition.wait_for(lambda: self._pending is None and self._active is None, timeout)

    def close(self, timeout: float | None = None) -> bool:
        """Stop accepting offers and discard queued work. An active backend may finish."""
        with self._condition:
            self._closed = True
            if self._pending is not None:
                self._counts["discarded_pending"] += 1
                self._pending = None
            self._result = None
            self._condition.notify_all()
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _run(self) -> None:
        with self._condition:
            self._started = True
            self._condition.notify_all()
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                work = self._pending
                assert work is not None
                if work.epoch != self._epoch[0]:
                    self._pending = None
                    self._counts["discarded_pending"] += 1
                    self._condition.notify_all()
                    continue
                self._active = work
                self._pending = None
                self._counts["started"] += 1
            result = self._compile(work)
            with self._condition:
                self._counts["finished"] += 1
                self._counts["gpu_seconds"] += result.gpu_seconds
                self._counts["latency_ms_total"] += result.latency_ms
                count_key = {
                    "ready": "schema_valid", "invalid": "schema_invalid", "error": "errors", "cache_miss": "cache_misses",
                }[result.status]
                self._counts[count_key] += 1
                if work.epoch != self._epoch[0] or self._closed:
                    self._counts["stale_results"] += 1
                elif work.sequence != self._sequence:
                    self._counts["superseded_results"] += 1
                else:
                    self._result = (work, result)
                self._active = None
                self._condition.notify_all()

    def _compile(self, work: _Work) -> CompileResult:
        request = work.request
        started_at = time.perf_counter()
        output = BackendOutput("")
        plan = None
        expires = None
        error = None
        status = "ready"
        try:
            if request.schema_version != SCHEMA_VERSION:
                raise DSLValidationError(f"Unexpected request schema {request.schema_version!r}")
            candidate = self._backend.compile(request)
            if isinstance(candidate, str):
                candidate = BackendOutput(candidate)
            if (
                not isinstance(candidate, BackendOutput) or type(candidate.gpu_seconds) not in (float, int)
                or candidate.gpu_seconds < 0 or not math.isfinite(candidate.gpu_seconds)
            ):
                raise TypeError("Compiler backend returned invalid output or GPU accounting")
            output = candidate
            if not isinstance(output.raw, str):
                raise DSLValidationError("Compiler output must be a JSON string")
            targets = _current_target_expiries(request)
            plan = parse_validate(output.raw, request.allowed_skills, issued_stamp=request.stamp, allowed_targets=targets)
            expires = min(
                [plan.expires_at_frame]
                + [
                    targets[step.target_handle] + 1
                    for option in (plan.primary, *plan.fallbacks) for step in option.steps
                    if step.target_handle is not None
                ]
            )
        except DSLValidationError as exc:
            status, error = "invalid", str(exc)[:240]
        except _ReplayMiss:
            status, error = "cache_miss", "No recorded response for request identity"
        except Exception as exc:
            status, error = "error", f"{type(exc).__name__}: {exc}"[:240]
        if status != "ready":
            plan, expires = None, None
        return CompileResult(
            request.request_id, request.stamp, status, plan,
            latency_ms=(time.perf_counter() - started_at) * 1000,
            queue_ms=(started_at - work.offered_at) * 1000,
            schema_valid=status == "ready", error=error, gpu_seconds=output.gpu_seconds,
            ttft_ms=output.ttft_ms, tokens_per_second=output.tokens_per_second,
            output_tokens=output.output_tokens, fallback_crops=output.fallback_crops,
            expires_at_frame=expires,
            input_tokens=output.input_tokens, visual_tokens=output.visual_tokens,
        )


def _predicate(fact: str, expected: bool = True) -> dict[str, str]:
    return {"fact": fact, "expected": "TRUE" if expected else "FALSE"}


def _observation() -> dict[str, Any]:
    return {
        "option_id": "observe_scene", "goal": "Observe until gameplay is confirmed",
        "steps": [{"op": "observe_until", "args": {"wait_fact": "gameplay_confirmed"}, "max_frames": 8}],
        "postconditions": [_predicate("gameplay_confirmed")],
    }


class HeuristicCompilerBackend:
    """Deterministic local compiler for bootstrap, grid and reactive paths."""

    def __init__(self, *, grid_direction: str = "right") -> None:
        if grid_direction not in {"up", "down", "left", "right"}:
            raise ValueError(f"Unknown deterministic grid direction: {grid_direction!r}")
        self._grid_direction = grid_direction

    def compile(self, request: CompileRequest) -> str:
        skills = request.allowed_skills
        facts = request.facts
        can_move = (
            "keyboard" in request.capabilities and facts.get("gameplay_confirmed") == TriState.TRUE
            and facts.get("hazard_imminent") == TriState.FALSE
        )
        primary = _observation()
        visible = _current_target_expiries(request)
        if (
            request.category == "menu_ambiguity" and "activate_target" in skills
            and "mouse" in request.capabilities and facts.get("hazard_imminent") != TriState.TRUE
        ):
            candidates = [
                target for target in request.targets
                if target.get("kind") == "ocr_button" and target.get("handle_id") in visible
                and type(target.get("conf")) in (int, float) and 0.80 <= target["conf"] <= 1
            ]
            if len(candidates) == 1:
                primary = {
                    "option_id": "activate_visible_button", "goal": "Activate the sole confirmed menu control",
                    "steps": [{"op": "call_skill", "skill_id": "activate_target", "target_handle": candidates[0]["handle_id"], "max_frames": 2}],
                    "postconditions": [_predicate("gameplay_confirmed")],
                    "abort_conditions": [_predicate("hazard_imminent")],
                }
        elif (
            request.category == "static_board" and "grid_step" in skills and can_move
            and facts.get("animation_active") == TriState.FALSE
        ):
            primary = {
                "option_id": "grid_step", "goal": "Take a single step when the board is ready",
                "preconditions": [_predicate("animation_active", False)],
                "steps": [{
                    "op": "call_skill", "skill_id": "grid_step", "max_frames": 1,
                    "args": {"direction": self._grid_direction, "lockout_safe": True},
                }],
                "postconditions": [_predicate("animation_active")], "abort_conditions": [_predicate("hazard_imminent")],
            }
        elif request.category == "continuous_action" and "reactive_move" in skills and can_move:
            primary = {
                "option_id": "reactive_move", "goal": "React to local motion evidence briefly",
                "steps": [{"op": "call_skill", "skill_id": "reactive_move", "max_frames": 2}],
                "postconditions": [_predicate("target_resolved")], "abort_conditions": [_predicate("hazard_imminent")],
            }
        doc = {"schema_version": SCHEMA_VERSION, "ttl_frames": 40, "primary": primary}
        if primary["option_id"] != "observe_scene":
            doc["fallbacks"] = [_observation()]
        return json.dumps(doc, separators=(",", ":"))


ReplayKey = tuple[int, str, str]


class ReplayCompilerBackend:
    """Read exact recorded candidates by episode epoch, scene hash and category."""

    def __init__(self, cache: Mapping[ReplayKey, str] | str | Path) -> None:
        if isinstance(cache, (Path, str)):
            text = Path(cache).read_text(encoding="utf-8")
            if text.lstrip().startswith("["):
                rows = json.loads(text)
            else:
                rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            candidates: dict[ReplayKey, str] = {}
            for row in rows:
                key = (row["episode_epoch"], row["scene_hash"], row["category"])
                if key in candidates:
                    raise ValueError(f"Duplicate compile replay identity: {key!r}")
                candidates[key] = row["raw"]
        else:
            candidates = dict(cache)
        for key, raw in candidates.items():
            if (
                not isinstance(key, tuple) or len(key) != 3 or type(key[0]) is not int or key[0] < 0
                or not all(isinstance(value, str) and value for value in key[1:])
                or not isinstance(raw, str)
            ):
                raise ValueError(f"Invalid compile replay entry for identity {key!r}")
        self._cache = MappingProxyType(candidates)
        self._lock = Lock()
        self._cache_hits = self._cache_misses = 0

    @classmethod
    def from_file(cls, path: str | Path) -> ReplayCompilerBackend:
        return cls(path)

    def compile(self, request: CompileRequest) -> str:
        key = (request.stamp.episode_epoch, request.scene_hash, request.category)
        with self._lock:
            if key in self._cache:
                self._cache_hits += 1
                return self._cache[key]
            self._cache_misses += 1
        raise _ReplayMiss(key)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"cache_hits": self._cache_hits, "cache_misses": self._cache_misses}


def _area_of_overlap(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)


def _visual_inputs(request: CompileRequest) -> tuple[list[Any], int]:
    from PIL import Image

    if request.image_jpeg is not None:
        source = io.BytesIO(request.image_jpeg)
    elif request.image_path:
        source = request.image_path
    else:
        raise ValueError("VLM request lacks a screenshot")
    with Image.open(source) as decoded:
        if request.image_jpeg is not None and (decoded.format != "JPEG" or decoded.size != request.viewport):
            raise ValueError("Live JPEG format or viewport does not match the request")
        image = decoded.convert("RGB")
    boxes = list(request.crop_boxes)
    if len(boxes) > 2 or len(set(boxes)) != len(boxes) or any(
        len(box) != 4 or any(type(v) not in (int, float) for v in box)
        or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)
        for box in boxes
    ):
        raise ValueError("VLM crop boxes must be distinct normalized xyxy regions")
    fallback_count = 2 - len(boxes)
    for _ in range(fallback_count):
        boxes.append(min(
            (box for box in _FALLBACK_CROPS if box not in boxes),
            key=lambda candidate: sum(_area_of_overlap(candidate, used) for used in boxes),
        ))
    full = image.copy()
    full.thumbnail((640, 640), Image.Resampling.LANCZOS)
    images = [full]
    for x0, y0, x1, y1 in boxes:
        crop = image.crop((
            math.floor(x0 * image.width), math.floor(y0 * image.height),
            math.ceil(x1 * image.width), math.ceil(y1 * image.height),
        ))
        crop.thumbnail((448, 448), Image.Resampling.LANCZOS)
        images.append(crop)
    return images, fallback_count


class _TokenClock:
    def __init__(self) -> None:
        self._seen_prompt = False
        self.first: float | None = None
        self.last: float | None = None
        self.count = 0

    def put(self, _values: Any) -> None:
        if not self._seen_prompt:
            self._seen_prompt = True
            return
        now = time.perf_counter()
        if self.first is None:
            self.first = now
        self.last = now
        self.count += 1

    def end(self) -> None:
        pass


def _prompt(request: CompileRequest) -> str:
    data = {
        "description": request.brief_description, "controls": request.brief_controls,
        "category": request.category, "skills": request.allowed_skills, "capabilities": sorted(request.capabilities),
        "facts": request.facts, "targets": request.targets, "progress": request.recent_progress,
    }
    return json.dumps(data, default=dict, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _visual_token_count(inputs: Any, processor: Any, model: Any) -> int | None:
    token_types = inputs.get("mm_token_type_ids")
    if token_types is not None:
        count = int((token_types == 1).sum().item())
        if count:
            return count
    for owner in (getattr(model, "config", None), processor, getattr(processor, "tokenizer", None)):
        for attr in ("image_token_id", "image_token_index", "image_token_ids"):
            value = getattr(owner, attr, None)
            candidates = value if isinstance(value, (tuple, list)) else (value,)
            for token_id in candidates:
                if type(token_id) is int:
                    count = int((inputs["input_ids"] == token_id).sum().item())
                    if count:
                        return count
    return None


def _check_device_residency(model: Any) -> dict[str, Any]:
    device_map = {name: str(device) for name, device in (getattr(model, "hf_device_map", None) or {}).items()}
    invalid_map = [name for name, device in device_map.items() if device not in {"0", "cuda", "cuda:0"}]
    bad_parameters = [name for name, value in model.named_parameters() if str(value.device) != "cuda:0"]
    input_device = str(model.get_input_embeddings().weight.device)
    cache = getattr(model.generation_config, "cache_implementation", None)
    cpu_buffers = {}
    bad_buffers = []
    offload_hooks = []
    for name, module in model.named_modules():
        hook = getattr(module, "_hf_hook", None)
        if any(getattr(h, "offload", False) for h in (hook, *(getattr(hook, "hooks", ()) or ()))):
            offload_hooks.append(name)
        nonpersistent = module._non_persistent_buffers_set
        for key, value in module.named_buffers(recurse=False):
            device = str(value.device)
            if device == "cuda:0":
                continue
            qualified = f"{name}.{key}" if name else key
            # Persistent buffers include checkpoint weights such as AWQ qweight.
            if device == "cpu" and key in nonpersistent and not value.requires_grad:
                cpu_buffers[qualified] = {"dtype": str(value.dtype), "bytes": value.numel() * value.element_size()}
            else:
                bad_buffers.append((qualified, device))
    if (
        not device_map or invalid_map or bad_parameters or bad_buffers or offload_hooks
        or input_device != "cuda:0" or "offload" in (cache or "")
    ):
        raise RuntimeError(
            f"Unexpected model offload. Device map={device_map}, input={input_device}, cache={cache}, "
            f"parameters={bad_parameters[:10]}, buffers={bad_buffers[:10]}, hooks={offload_hooks[:10]}"
        )
    return {
        "device_map": device_map, "input_device": input_device, "cache_implementation": cache,
        "cpu_nonpersistent_buffers": cpu_buffers,
    }


def _load_offline_vlm(model_dir: Path, torch: Any) -> tuple[Any, Any, dict[str, Any]]:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Local VLM mount unavailable: {model_dir}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Offline VLM backend requires a CUDA GPU with BF16 support")
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    quant = getattr(config, "quantization_config", None)
    options = {}
    if quant is None:
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        )
        options["quantization_config"] = quant
    fields = quant if isinstance(quant, dict) else quant.to_dict()
    if fields.get("load_in_4bit") is not True and fields.get("bits") != 4:
        raise RuntimeError("Offline VLM backend requires a 4-bit quantization profile")
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}, **options,
    ).eval()
    module_types = {type(module).__name__.lower() for module in model.modules()}
    if not any("4bit" in name or "quantlinear" in name or "wqlinear" in name for name in module_types):
        raise RuntimeError("The loaded model has no supported 4-bit weight modules")
    return processor, model, {"quantization": fields, **_check_device_residency(model)}


class VLMCompilerBackend:
    """Offline image-to-text backend. Model loading runs only at explicit initialization."""

    def __init__(
        self, model_dir: str | Path | None = None, *,
        processor: Any = None, model: Any = None, torch_module: Any = None, device: Any = None,
    ) -> None:
        if model is None and processor is None:
            if model_dir is None:
                raise ValueError("VLM backend needs a local model directory")
            model_dir = Path(model_dir)
            if not model_dir.is_dir():
                raise FileNotFoundError(f"Local VLM mount unavailable: {model_dir}")
            import torch as torch_module

            processor, model, _ = _load_offline_vlm(model_dir, torch_module)
        elif processor is None or model is None:
            raise ValueError("Provide both processor and model when injecting a VLM")
        self._processor = processor
        self._model = model
        self._torch = torch_module
        self._device = device if device is not None else model.get_input_embeddings().weight.device

    def compile(self, request: CompileRequest) -> BackendOutput:
        started = time.perf_counter()
        images, fallback_count = _visual_inputs(request)
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": [
                *({"type": "image"} for _ in images), {"type": "text", "text": _prompt(request)},
            ]},
        ]
        prompt = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inputs = self._processor(text=[prompt], images=images, return_tensors="pt")
        if not any(name in inputs for name in ("pixel_values", "pixel_values_images")):
            raise RuntimeError("VLM processor did not return visual tensors")
        input_tokens = int(inputs["input_ids"].shape[1])
        visual_tokens = _visual_token_count(inputs, self._processor, self._model)
        inputs = inputs.to(self._device)
        clock = _TokenClock()
        gen_args = {"max_new_tokens": MAX_OUTPUT_TOKENS, "do_sample": False, "streamer": clock}
        gpu_seconds = 0.0
        if self._torch is None:
            output = self._model.generate(**inputs, **gen_args)
        else:
            event_start = self._torch.cuda.Event(enable_timing=True)
            event_end = self._torch.cuda.Event(enable_timing=True)
            with self._torch.inference_mode():
                event_start.record()
                output = self._model.generate(**inputs, **gen_args)
                event_end.record()
            event_end.synchronize()
            gpu_seconds = event_start.elapsed_time(event_end) / 1000
        tokens = output[:, inputs["input_ids"].shape[1]:]
        output_tokens = int(tokens.shape[1])
        if (
            clock.first is None or clock.last is None or clock.count != output_tokens
            or not 1 <= output_tokens <= MAX_OUTPUT_TOKENS
        ):
            raise RuntimeError("VLM token stream is missing or does not match the output cap")
        raw = self._processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
        decode_span = clock.last - clock.first
        return BackendOutput(
            raw, gpu_seconds=gpu_seconds, ttft_ms=(clock.first - started) * 1000,
            tokens_per_second=(output_tokens - 1) / decode_span if decode_span > 0 else None,
            output_tokens=output_tokens, fallback_crops=fallback_count,
            input_tokens=input_tokens, visual_tokens=visual_tokens,
        )
