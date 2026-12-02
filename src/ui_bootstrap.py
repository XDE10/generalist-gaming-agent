"""Game-agnostic UI Bootstrap Engine (CHIMERA v3.0).

Handles:
1. Loading / blank-screen guard (waits without wasting actions while black or static Loading bar).
2. Visual button candidate detection (high-contrast rectangular menu boxes ordered top-to-bottom)
   combined with `obs.info["controls"]` verb priors (click / space / enter / any key / restart key).
3. Closed-loop state transition verification: checks frame delta after each attempt; if no scene
   transition occurs, advances to the next candidate without blindly repeating failed clicks.
4. Re-entrant on `SCENE_CUT` (e.g., returning to menu/game-over screen).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class BootstrapCandidate:
    tool: str
    params: dict[str, Any]
    source: str
    score: float


class UIBootstrapEngine:
    """Zero-shot menu starter & death-screen restarter (no game_id hardcoding)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.active: bool = True
        self.loading_turns: int = 0
        self.attempt_idx: int = 0
        self.tried_keys: set[str] = set()
        self.tried_points: list[tuple[int, int]] = []
        self._last_attempt_frame: np.ndarray | None = None
        self._last_candidate: BootstrapCandidate | None = None
        self._settled_gameplay_turns: int = 0
        self.verification_streak: int = 0
        self.reentry_mode: bool = False
        self.reentry_count: int = 0

    def trigger_reentry(self) -> None:
        """Start a clean re-entry attempt; caller must supply independent death/menu evidence."""
        count = self.reentry_count + 1
        self.reset()
        self.reentry_count = count
        self.reentry_mode = True

    @staticmethod
    def is_loading_or_blank(bgr_small: np.ndarray) -> bool:
        """Detect black screens or minimal 'Loading...' bars."""
        gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
        mean_val = float(gray.mean())
        std_val = float(gray.std())
        bright_ratio = float((gray > 25).mean())
        # Nearly uniform dark/bright frame or >95% pure black with tiny loading bar
        if std_val < 7.0 and (mean_val < 18.0 or mean_val > 240.0):
            return True
        if mean_val < 14.0 and bright_ratio < 0.045:
            return True
        return False

    @staticmethod
    def detect_visual_buttons(bgr_small: np.ndarray, full_w: int, full_h: int) -> list[tuple[int, int, float]]:
        """Detect prominent centered rectangular UI buttons (Play/Start/OK/Retry).

        Returns list of (full_x, full_y, confidence_score) ordered by preference.
        """
        sh, sw = bgr_small.shape[:2]
        gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[tuple[float, float, float, float, float]] = []
        img_area = float(sw * sh)

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = float(w * h)
            area_ratio = area / img_area
            if not (0.0020 <= area_ratio <= 0.25):
                continue
            aspect = w / max(float(h), 1.0)
            if not (1.4 <= aspect <= 12.0):
                continue
            cx_norm = (x + w * 0.5) / sw
            cy_norm = (y + h * 0.5) / sh
            if not (0.20 <= cx_norm <= 0.80 and 0.20 <= cy_norm <= 0.88):
                continue
            roi_edges = edges[y : y + h, x : x + w]
            edge_density = float((roi_edges > 0).mean())
            if edge_density < 0.02:
                continue
            # Prefer clean closed rectangular button borders (high perimeter-to-box fill)
            peri_fill = min(1.0, cv2.arcLength(cnt, True) / max(2.0 * (w + h), 1.0))
            center_x_bonus = max(0.0, 1.0 - abs(cx_norm - 0.5) * 3.2)
            # In stacked vertical menus (PLAY / SETTINGS / CREDITS), the TOP-MOST centered button is primary;
            # on single-button screens (e.g. PLAY at y=0.65), higher cy still wins when no button sits above it.
            top_priority = max(0.0, 1.0 - cy_norm)
            score = 0.42 * center_x_bonus + 0.28 * top_priority + 0.15 * peri_fill + 0.15 * min(1.0, edge_density * 4.0)
            boxes.append((cx_norm, cy_norm, w / sw, h / sh, score))

        # Deduplicate overlapping boxes
        boxes.sort(key=lambda b: -b[4])
        dedup: list[tuple[int, int, float]] = []
        for cx_n, cy_n, _, _, sc in boxes:
            fx, fy = int(cx_n * full_w), int(cy_n * full_h)
            if any(abs(fx - px) < full_w * 0.06 and abs(fy - py) < full_h * 0.05 for px, py, _ in dedup):
                continue
            dedup.append((fx, fy, sc))
            if len(dedup) >= 6:
                break
        return dedup

    def build_candidates(
        self,
        controls: str,
        bgr_small: np.ndarray,
        full_w: int,
        full_h: int,
        is_reentry: bool = False,
    ) -> list[BootstrapCandidate]:
        c = controls.lower()
        cands: list[BootstrapCandidate] = []

        # Restart hotkey extraction (e.g. "press R to play again")
        if is_reentry:
            m = re.search(r"press\s+['\"]?([a-z0-9]|space|enter)['\"]?\s+to\s+(?:restart|play again|retry)", c)
            if m:
                k = m.group(1)
                key_name = "Space" if k == "space" else ("Enter" if k == "enter" else k)
                cands.append(BootstrapCandidate("press_key", {"key": key_name, "hold_ms": 100}, "brief_restart_key", 0.98))

        wants_click = ("click" in c) and any(w in c for w in ("play", "start", "begin", "ok", "continue", "retry"))
        wants_space = "space" in c
        wants_any_key = ("press any key" in c) or ("any key to begin" in c) or ("enter" in c)

        if wants_space:
            cands.append(BootstrapCandidate("press_key", {"key": "Space", "hold_ms": 100}, "brief_space", 0.95))

        visual_btns = self.detect_visual_buttons(bgr_small, full_w, full_h)
        if wants_click or visual_btns:
            base = 0.92 if wants_click else 0.72
            for idx, (bx, by, sc) in enumerate(visual_btns):
                cands.append(
                    BootstrapCandidate(
                        "click",
                        {"x": bx, "y": by},
                        f"visual_btn_{idx}",
                        base * (0.65 + 0.35 * sc) - idx * 0.05,
                    )
                )

        if wants_any_key:
            cands.append(BootstrapCandidate("press_key", {"key": "Enter", "hold_ms": 100}, "brief_any_key", 0.90))

        # Safe fallback layout probes if visual detector finds no crisp rectangle
        if wants_click and not visual_btns:
            for idx, ry in enumerate((0.38, 0.52, 0.65, 0.75)):
                cands.append(
                    BootstrapCandidate(
                        "click",
                        {"x": full_w // 2, "y": int(full_h * ry)},
                        f"layout_fallback_{ry:.2f}",
                        0.60 - idx * 0.05,
                    )
                )

        if not cands:
            cands.append(BootstrapCandidate("press_key", {"key": "Space", "hold_ms": 100}, "default_space", 0.55))
            cands.append(BootstrapCandidate("press_key", {"key": "Enter", "hold_ms": 100}, "default_enter", 0.50))
            cands.append(BootstrapCandidate("click", {"x": full_w // 2, "y": int(full_h * 0.50)}, "default_center", 0.45))

        cands.sort(key=lambda x: -x.score)
        return cands

    def step(
        self,
        bgr_small: np.ndarray,
        controls: str,
        full_w: int,
        full_h: int,
        motion_ratio: float,
        scene_cut: bool,
        elapsed_s: float,
    ) -> tuple[str, dict[str, Any], str] | None:
        """Return (tool, params, reason) if still bootstrapping, else None (hand over to gameplay)."""
        if not self.active:
            return None

        # 1. Loading / blank-screen guard: wait patiently without firing openers into a loading bar
        if self.is_loading_or_blank(bgr_small):
            self.loading_turns += 1
            if self.loading_turns <= 40:
                return ("wait", {"duration_ms": 200}, "loading_guard")
            # A prolonged blank screen is an unresolved loading/error state, not
            # permission to fire blind clicks into an unknown UI.
            return ("wait", {"duration_ms": 500}, "loading_timeout_needs_recovery")
        self.loading_turns = 0

        # 2. Check if previous bootstrap action triggered a real UI exit (not just animated menu background!)
        if self._last_attempt_frame is not None and self._last_attempt_frame.shape == bgr_small.shape:
            diff = cv2.absdiff(bgr_small, self._last_attempt_frame)
            changed_ratio = float((diff.mean(axis=2) > 16).mean())
            roi_vanished = True
            if self._last_candidate is not None and self._last_candidate.tool == "click":
                sh, sw = bgr_small.shape[:2]
                rx = int(np.clip(self._last_candidate.params["x"] / max(full_w, 1) * sw, 0, sw - 1))
                ry = int(np.clip(self._last_candidate.params["y"] / max(full_h, 1) * sh, 0, sh - 1))
                pad_x, pad_y = max(6, sw // 18), max(4, sh // 18)
                patch_diff = diff[max(0, ry - pad_y) : min(sh, ry + pad_y), max(0, rx - pad_x) : min(sw, rx + pad_x)]
                roi_changed = float((patch_diff.mean(axis=2) > 16).mean()) if patch_diff.size else 0.0
                # For click openers, require the clicked button ROI itself to disappear/change!
                roi_vanished = roi_changed > 0.22
            # A changed button is not proof of gameplay (hover/press animations and
            # settings panels also change it). Require sustained global transition
            # evidence across multiple observations. Death/re-entry is caller-owned.
            transition_evidence = changed_ratio > 0.18 and roi_vanished and not self.is_loading_or_blank(bgr_small)
            self.verification_streak = self.verification_streak + 1 if transition_evidence else 0
            if self.verification_streak >= 2:
                self.active = False
                self.reentry_mode = False
                self._last_attempt_frame = None
                return None
            if self.verification_streak == 1:
                # Keep the original pre-action frame as the comparison baseline for
                # the second confirmation observation.
                return ("wait", {"duration_ms": 100}, "verify_transition")

        # 3. Pick highest-scoring untried candidate
        cands = self.build_candidates(controls, bgr_small, full_w, full_h, is_reentry=self.reentry_mode)
        chosen: BootstrapCandidate | None = None
        for cand in cands:
            if cand.tool == "click":
                cx, cy = int(cand.params["x"]), int(cand.params["y"])
                if any(abs(cx - px) < full_w * 0.04 and abs(cy - py) < full_h * 0.04 for px, py in self.tried_points):
                    continue
                self.tried_points.append((cx, cy))
                chosen = cand
                break
            else:
                k = str(cand.params.get("key", ""))
                sig = f"{cand.tool}:{k}:{self.attempt_idx // 6}"
                if sig in self.tried_keys:
                    continue
                self.tried_keys.add(sig)
                chosen = cand
                break

        self._last_attempt_frame = bgr_small.copy()
        self.attempt_idx += 1

        if chosen is None or self.attempt_idx > 10:
            # Never silently declare success when candidates are exhausted. Stay in
            # a passive state so the caller can request semantic/OCR recovery.
            self._last_attempt_frame = None
            return ("wait", {"duration_ms": 200}, "bootstrap_candidates_exhausted")

        self._last_candidate = chosen
        return (chosen.tool, chosen.params, f"bootstrap:{chosen.source}")
