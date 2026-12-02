"""Offline lightweight OCR helper for UIBootstrapEngine (zero internet, non-blocking).

Backends tried in order:
1. rapidocr_openvino (fast CPU OpenVINO, zero CUDA contention with VLM)
2. rapidocr_onnxruntime (fallback CPU ONNX)
3. Disabled gracefully if no backend is installed.

Runs asynchronously in a single background worker thread during menu/bootstrap
phases only, keeping P0 `Agent.step()` completely unblocked.
"""
from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class OCRBox:
    text: str
    conf: float
    cx: float   # normalized [0, 1]
    cy: float   # normalized [0, 1]
    w: float
    h: float


@dataclass(frozen=True, order=True)
class OCRStamp:
    episode_epoch: int
    menu_epoch: int
    source_frame: int


@dataclass(frozen=True)
class OCRResult:
    stamp: OCRStamp
    boxes: tuple[OCRBox, ...]
    elapsed_ms: float


@dataclass(frozen=True)
class _Request:
    stamp: OCRStamp | None
    legacy_generation: int
    run: Callable[[], list[OCRBox]]


class OfflineOCRHelper:
    """Thread-safe lazy offline OCR with CLAHE dark-UI boost and async latest-only queue."""

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled
        self._engine: Any = None
        self._backend_name: str = "none"
        self._init_attempted = False
        self._warmed_up = False
        self.warmup_ok: bool = False
        self.warmup_error: str | None = None
        self._init_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gga_ocr")
        self._closed = False
        self._working = False
        self._generation = 0
        self._newest_stamp: OCRStamp | None = None
        self._latest_result: OCRResult | None = None
        self._queued_request: _Request | None = None
        self._legacy_submitted = -1
        self._legacy_result: tuple[int, tuple[OCRBox, ...]] = (-1, ())

    def warmup(self) -> str:
        """Initialize backend AND run an offline dummy inference verifying real recognition output."""
        if self._warmed_up:
            return self._backend_name
        self._ensure_init()
        self._warmed_up = True
        self._warmup_engine()
        if not self.warmup_ok and self._backend_name == "rapidocr_openvino_v2":
            self._engine, self._backend_name = None, "none"
            self._init_legacy()
            if self._engine is not None:
                self._warmup_engine()
        if not self.warmup_ok:
            self._engine, self._backend_name = None, "none"
        return self._backend_name

    def _warmup_engine(self) -> None:
        if self._engine is None:
            self.warmup_error = "no_ocr_backend"
            return
        try:
            dummy = np.full((64, 160, 3), 18, dtype=np.uint8)
            cv2.putText(dummy, "PLAY", (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (245, 245, 245), 2)
            boxes = self._run_engine_raw(dummy)
            self.warmup_ok = any("play" in b.text.lower() for b in boxes)
            self.warmup_error = None if self.warmup_ok else "warmup_empty_recognition"
        except Exception:
            self.warmup_error = "warmup_inference_failed"

    @property
    def backend_name(self) -> str:
        self._ensure_init()
        return self._backend_name

    def _ensure_init(self) -> None:
        if not self._enabled:
            return
        with self._init_lock:
            if self._init_attempted:
                return
            self._init_attempted = True
            # 1. Unified rapidocr with OpenVINO (rock-solid CPU PP-OCRv6, zero CUDA contention)
            try:
                import rapidocr
                from openvino import Core
                from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

                model_dir = Path(rapidocr.__file__).resolve().parent / "models"
                candidates = [model_dir]
                legacy = find_spec("rapidocr_onnxruntime")
                if legacy is not None and legacy.origin is not None:
                    candidates.append(Path(legacy.origin).resolve().parent / "models")
                variants = (
                    ("ch_PP-OCRv4_det_infer.onnx", "ch_PP-OCRv4_rec_infer.onnx", OCRVersion.PPOCRV4, ModelType.MOBILE),
                    ("PP-OCRv6_det_small.onnx", "PP-OCRv6_rec_small.onnx", OCRVersion.PPOCRV6, ModelType.SMALL),
                )
                det, rec, version, model_type = next(
                    (folder / det, folder / rec, version, model_type)
                    for det, rec, version, model_type in variants for folder in candidates
                    if (folder / det).is_file() and (folder / rec).is_file()
                )
                # RapidOCR downloads a dictionary when the ONNX misses this metadata.
                runtime_info = Core().read_model(str(rec)).get_rt_info()
                framework = runtime_info["framework"] if "framework" in runtime_info else {}
                character = getattr(framework.get("character"), "value", None)
                if not isinstance(character, str) or not character.strip():
                    raise ValueError("Offline OCR recognizer lacks embedded character metadata")

                self._engine = RapidOCR(
                    params={
                        "Global.use_cls": False,
                        "Global.log_level": "error",
                        "Det.engine_type": EngineType.OPENVINO,
                        "Rec.engine_type": EngineType.OPENVINO,
                        "Det.ocr_version": version,
                        "Rec.ocr_version": version,
                        "Det.model_type": model_type,
                        "Rec.model_type": model_type,
                        "Det.model_path": str(det),
                        "Rec.model_path": str(rec),
                        "Det.limit_side_len": 448,
                        "Det.limit_type": "max",
                        "EngineConfig.openvino.inference_num_threads": 1,
                    }
                )
                self._backend_name = "rapidocr_openvino_v2"
                return
            except Exception:
                pass
            self._init_legacy()

    def _init_legacy(self) -> None:
        if sys.platform == "win32":
            return
        try:
            from rapidocr_onnxruntime import RapidOCR as LegacyRapidOCR

            package = find_spec("rapidocr_onnxruntime")
            if package is None or package.origin is None:
                return
            models = Path(package.origin).resolve().parent / "models"
            det = models / "ch_PP-OCRv4_det_infer.onnx"
            cls = models / "ch_ppocr_mobile_v2.0_cls_infer.onnx"
            rec = models / "ch_PP-OCRv4_rec_infer.onnx"
            if not all(path.is_file() for path in (det, cls, rec)):
                return
            self._engine = LegacyRapidOCR(
                use_cls=False, det_use_cuda=False, cls_use_cuda=False, rec_use_cuda=False,
                det_model_path=str(det), cls_model_path=str(cls), rec_model_path=str(rec),
                intra_op_num_threads=1, inter_op_num_threads=1,
                det_limit_side_len=448, det_limit_type="max",
            )
            self._backend_name = "rapidocr_onnxruntime"
        except Exception:
            pass

    @staticmethod
    def _enhance_for_ui_text(bgr: np.ndarray) -> np.ndarray:
        """Boost low-contrast dark game menus (e.g. S04/S08/S12/S19) while keeping crisp edges."""
        h, w = bgr.shape[:2]
        # Cap longest side to 960px (preserves small 1600x900 two-line labels while keeping async worker fast)
        max_side = max(h, w)
        if max_side > 960:
            scale = 960.0 / float(max_side)
            bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mean_luma = float(gray.mean())
        if mean_luma < 75.0:
            # Dark menu: apply gentle gamma + CLAHE lift so dim text pops out clearly
            lut = np.array([min(255, int(((i / 255.0) ** 0.58) * 255.0)) for i in range(256)], dtype=np.uint8)
            lifted = cv2.LUT(bgr, lut)
            lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
            clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return bgr

    def _run_engine_raw(self, bgr_full: np.ndarray) -> list[OCRBox]:
        """Run OCR without swallowing backend exceptions (used by warmup and detect_sync)."""
        self._ensure_init()
        if self._engine is None:
            return []
        proc = self._enhance_for_ui_text(bgr_full)
        ph, pw = proc.shape[:2]
        boxes: list[OCRBox] = []
        if self._backend_name == "rapidocr_openvino_v2":
            detected = self._engine(proc, use_det=True, use_cls=False, use_rec=False)
            quads = getattr(detected, "boxes", None)
            if quads is None or len(quads) == 0:
                return []
            candidates = []
            for quad in quads:
                xmin, ymin = quad.min(axis=0)
                xmax, ymax = quad.max(axis=0)
                x0, y0 = max(0, int(xmin) - 2), max(0, int(ymin) - 2)
                x1, y1 = min(pw, int(xmax) + 3), min(ph, int(ymax) + 3)
                if x1 <= x0 or y1 <= y0:
                    continue
                if (x1 - x0) > 14 * (y1 - y0):
                    continue
                width, height = (x1 - x0) / pw, (y1 - y0) / ph
                # Menu affordances and HUD text are usually short. Paragraphs
                # dominate recognition time and rarely describe a live control.
                priority = min(width / 0.25, 2.0) + max(0.0, height - 0.08)
                crop = proc[y0:y1, x0:x1]
                candidates.append((priority, quad, crop))
            selected = sorted(candidates, key=lambda item: item[0])[:4]
            if not selected:
                return []
            out = self._engine.recognize_txt([crop for _, _, crop in selected])
            txts = out.txts if out.txts is not None else ()
            scores = out.scores if out.scores is not None else ()
            items = zip((quad for _, quad, _ in selected), txts, scores)
        else:
            out = self._engine(proc)
            raw = out[0] if isinstance(out, tuple) else out
            items = [(it[0], it[1], it[2]) for it in (raw or [])]

        for quad, text_raw, conf_raw in items:
            try:
                text = str(text_raw).strip()
                conf = float(conf_raw)
            except Exception:
                continue
            if not text or conf < 0.35:
                continue
            xs = [float(p[0]) for p in quad]
            ys = [float(p[1]) for p in quad]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            boxes.append(
                OCRBox(
                    text=text,
                    conf=conf,
                    cx=max(0.0, min(1.0, (x1 + x2) * 0.5 / max(pw, 1))),
                    cy=max(0.0, min(1.0, (y1 + y2) * 0.5 / max(ph, 1))),
                    w=max(0.0, min(1.0, (x2 - x1) / max(pw, 1))),
                    h=max(0.0, min(1.0, (y2 - y1) / max(ph, 1))),
                )
            )
        return boxes

    def detect_sync(self, bgr_full: np.ndarray) -> list[OCRBox]:
        try:
            return self._run_engine_raw(bgr_full)
        except Exception:
            return []

    def _detect_jpeg_bytes(
        self, jpeg_bytes: bytes, reduced: int = 2,
        roi: tuple[float, float, float, float] | None = None,
    ) -> list[OCRBox]:
        """Decode JPEG + run OCR entirely inside the background worker thread (0 P0 decode cost)."""
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        flag = cv2.IMREAD_REDUCED_COLOR_2 if reduced == 2 and roi is None else cv2.IMREAD_COLOR
        bgr = cv2.imdecode(arr, flag)
        if bgr is None:
            raise ValueError("OCR frame has no decoded pixels")
        self._ensure_init()
        if self._engine is None:
            raise RuntimeError("offline OCR backend unavailable")
        boxes = self._run_engine_raw(bgr)
        if roi is None:
            return boxes
        h, w = bgr.shape[:2]
        left, top, right, bottom = roi
        x0, y0 = max(0, int(left * w)), max(0, int(top * h))
        x1, y1 = min(w, int(right * w)), min(h, int(bottom * h))
        if x1 <= x0 or y1 <= y0:
            return boxes
        for box in self._run_engine_raw(bgr[y0:y1, x0:x1]):
            new = OCRBox(box.text, box.conf, (x0 + box.cx * (x1 - x0)) / w, (y0 + box.cy * (y1 - y0)) / h,
                         box.w * (x1 - x0) / w, box.h * (y1 - y0) / h)
            if not any(old.text == new.text and abs(old.cx - new.cx) < 0.02 and abs(old.cy - new.cy) < 0.02
                       for old in boxes):
                boxes.append(new)
        return boxes

    def _schedule_locked(self, request: _Request) -> None:
        if self._working:
            self._queued_request = request
        else:
            self._working = True
            self._pool.submit(self._process_requests, request, self._generation)

    def _process_requests(self, request: _Request, generation: int) -> None:
        while True:
            started = time.perf_counter()
            try:
                boxes = tuple(request.run())
            except Exception:
                boxes = None
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            with self._state_lock:
                if not self._closed and boxes is not None and generation == self._generation:
                    if request.stamp is None:
                        self._legacy_result = (request.legacy_generation, boxes)
                    elif self._newest_stamp is not None and (
                        request.stamp.episode_epoch, request.stamp.menu_epoch
                    ) == (self._newest_stamp.episode_epoch, self._newest_stamp.menu_epoch):
                        self._latest_result = OCRResult(request.stamp, boxes, elapsed_ms)
                if self._queued_request is None:
                    self._working = False
                    return
                request, self._queued_request = self._queued_request, None
                generation = self._generation

    def offer(
        self, stamp: OCRStamp, jpeg_bytes: bytes, reduced: int = 2, *,
        roi: tuple[float, float, float, float] | None = None,
    ) -> bool:
        """Keep one OCR inference in flight and one overwritable latest request."""
        if not self._enabled or not jpeg_bytes or (self._warmed_up and self._engine is None):
            return False
        if not self._state_lock.acquire(blocking=False):
            return False
        try:
            if self._closed or (self._newest_stamp is not None and stamp <= self._newest_stamp):
                return False
            self._newest_stamp = stamp
            snapshot = bytes(jpeg_bytes)
            self._schedule_locked(_Request(stamp, -1, lambda: self._detect_jpeg_bytes(snapshot, reduced, roi)))
            return True
        finally:
            self._state_lock.release()

    def poll_stamped(self, episode_epoch: int, menu_epoch: int, min_frame: int = 0) -> OCRResult | None:
        """Poll completed OCR strictly matching `(episode_epoch, menu_epoch)` and `source_frame >= min_frame`."""
        if not self._state_lock.acquire(blocking=False):
            return None
        try:
            result = self._latest_result
            if result is not None and self._newest_stamp is not None:
                key = (episode_epoch, menu_epoch)
                stamp = result.stamp
                if (
                    key == (self._newest_stamp.episode_epoch, self._newest_stamp.menu_epoch)
                    and key == (stamp.episode_epoch, stamp.menu_epoch)
                    and stamp.source_frame >= min_frame
                ):
                    return result
            return None
        finally:
            self._state_lock.release()

    def submit_async(self, generation: int, bgr_full: np.ndarray) -> None:
        """Legacy helper: submit a pre-decoded menu frame for non-blocking background OCR."""
        if not self._enabled or (self._warmed_up and self._engine is None):
            return
        with self._state_lock:
            if self._closed or self._working or generation <= self._legacy_submitted:
                return
            img_copy = bgr_full.copy()
            self._legacy_submitted = generation
            self._schedule_locked(_Request(None, generation, lambda: self.detect_sync(img_copy)))

    def poll(self, min_generation: int = 0) -> tuple[int, list[OCRBox]]:
        with self._state_lock:
            generation, boxes = self._legacy_result
            return (generation, list(boxes)) if generation >= min_generation else (-1, [])

    def reset_generation(self) -> None:
        with self._state_lock:
            self._generation += 1
            self._newest_stamp = None
            self._latest_result = None
            self._queued_request = None
            self._legacy_submitted = -1
            self._legacy_result = (-1, ())

    def close(self) -> None:
        with self._state_lock:
            self._closed = True
            self._queued_request = None
            self._latest_result = None
            self._legacy_result = (-1, ())
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._engine = None
