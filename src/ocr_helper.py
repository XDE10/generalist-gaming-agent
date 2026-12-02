"""Offline lightweight OCR helper for UIBootstrapEngine (zero internet, non-blocking).

Backends tried in order:
1. rapidocr_openvino (fast CPU OpenVINO, zero CUDA contention with VLM)
2. rapidocr_onnxruntime (fallback CPU ONNX)
3. Disabled gracefully if no backend is installed.

Runs asynchronously in a single background worker thread during menu/bootstrap
phases only, keeping P0 `Agent.step()` completely unblocked.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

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


class OfflineOCRHelper:
    """Thread-safe lazy offline OCR with CLAHE dark-UI boost and async latest-only queue."""

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled
        self._engine: Any = None
        self._backend_name: str = "none"
        self._init_attempted = False
        self._init_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gga_ocr")
        self._pending_gen: int = -1
        self._pending_future: Future | None = None
        self._latest_gen: int = -1
        self._latest_boxes: list[OCRBox] = []
        self._latest_ms: float = 0.0

    @property
    def backend_name(self) -> str:
        self._ensure_init()
        return self._backend_name

    def _ensure_init(self) -> None:
        if not self._enabled or self._init_attempted:
            return
        with self._init_lock:
            if self._init_attempted:
                return
            self._init_attempted = True
            # 1. Unified rapidocr with OpenVINO (rock-solid CPU PP-OCRv6, zero CUDA contention)
            try:
                from rapidocr import EngineType, RapidOCR

                self._engine = RapidOCR(
                    params={
                        "Global.use_cls": False,
                        "Global.log_level": "error",
                        "Det.engine_type": EngineType.OPENVINO,
                        "Rec.engine_type": EngineType.OPENVINO,
                        "EngineConfig.openvino.inference_num_threads": 2,
                    }
                )
                self._backend_name = "rapidocr_openvino_v2"
                return
            except Exception:
                pass
            # 2. Fallback to legacy rapidocr_onnxruntime if available on Linux Kaggle
            try:
                from rapidocr_onnxruntime import RapidOCR as LegacyRapidOCR

                self._engine = LegacyRapidOCR(det_use_cuda=False, cls_use_cuda=False, rec_use_cuda=False)
                self._backend_name = "rapidocr_onnxruntime"
                return
            except Exception:
                pass

    @staticmethod
    def _enhance_for_ui_text(bgr: np.ndarray) -> np.ndarray:
        """Boost low-contrast dark game menus (e.g. S04/S08/S12/S19) while keeping crisp edges."""
        h, w = bgr.shape[:2]
        # Cap longest side to 640px for fast CPU OCR (~120-200ms) while preserving tiny corner text
        max_side = max(h, w)
        if max_side > 640:
            scale = 640.0 / float(max_side)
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

    def detect_sync(self, bgr_full: np.ndarray) -> list[OCRBox]:
        self._ensure_init()
        if self._engine is None:
            return []
        t0 = time.perf_counter()
        proc = self._enhance_for_ui_text(bgr_full)
        ph, pw = proc.shape[:2]
        try:
            out = self._engine(proc)
        except Exception:
            return []
        self._latest_ms = (time.perf_counter() - t0) * 1000.0
        boxes: list[OCRBox] = []
        if self._backend_name == "rapidocr_openvino_v2":
            quads = getattr(out, "boxes", None)
            txts = getattr(out, "txts", None)
            scores = getattr(out, "scores", None)
            if quads is None or txts is None or scores is None:
                return []
            items = zip(quads, txts, scores)
        else:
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

    def submit_async(self, generation: int, bgr_full: np.ndarray) -> None:
        """Submit a menu frame for non-blocking background OCR (latest-only)."""
        if not self._enabled:
            return
        if self._pending_future is not None and not self._pending_future.done():
            return
        if generation <= self._latest_gen:
            return
        img_copy = bgr_full.copy()
        self._pending_gen = generation
        self._pending_future = self._pool.submit(self.detect_sync, img_copy)

    def poll(self, min_generation: int = 0) -> tuple[int, list[OCRBox]]:
        if self._pending_future is not None and self._pending_future.done():
            try:
                boxes = self._pending_future.result()
                self._latest_boxes = boxes
                self._latest_gen = self._pending_gen
            except Exception:
                pass
            self._pending_future = None
        if self._latest_gen >= min_generation:
            return self._latest_gen, list(self._latest_boxes)
        return -1, []

    def reset_generation(self) -> None:
        self._latest_gen = -1
        self._latest_boxes = []

    def close(self) -> None:
        self._pool.shutdown(wait=False)
