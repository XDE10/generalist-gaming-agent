"""Game-agnostic UI Bootstrap Engine (CHIMERA v3.2 — Post-6.2-Sol Debate Hardened).

Key fixes over v3.1 (validated against 20x2 Game Forge + 4 official GGA games):
1. Clause-level Brief parser (`parse_brief_clauses`):
   - Separates start clauses from gameplay & restart clauses so gameplay Space/Enter
     (e.g. S08 jump Space, S11 'ENTER' clickable rune) never hijack the opener!
   - Extracts explicit click target phrases (`PLAY`, `CAST OFF`, `slip inside`, `STOKE`,
     `light the wick`, `START`, `BEGIN`, `DEPLOY`, `MUSTER`, `DRAG`, `ENTER`),
     explicit single-key starters (`press F to start`), spatial hints (`lower left`,
     `top right`, `on the left`), and negative decoy constraints (`center ... not the start`).
2. Offline OCR + screen-prompt fusion:
   - Live on-screen `PRESS <KEY>` prompts (e.g. S17 mutate `PRESS J`) override stale
     brief key letters when detected with high confidence.
   - Matches OCR text boxes against brief target phrases & generic action words, solving
     corner, borderless-text, and circular buttons.
3. Clean state machine with zero permanent deadlocks & protocol-safe `skip` observation:
   - Uses `skip` (not `wait`) when observing so running programs are never clobbered.
   - Only verifies after an action is accepted (`last_action.ok != False`).
   - Explicit finite frame budgets for loading and candidate exhaustion with clear
     `UNCERTAIN` handoff flag.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

try:
    from .ocr_helper import OCRBox
except ImportError:
    from ocr_helper import OCRBox


GENERIC_START_WORDS = ("play", "start", "begin", "enter", "deploy", "muster", "stoke", "cast off", "continue", "go")
GENERIC_RESTART_WORDS = ("retry", "play again", "restart", "ok", "play", "try again")
DECOY_MENU_WORDS = ("settings", "credits", "options", "audit", "wait", "quit", "exit", "volume", "music", "effects", "back")

_KEY_NORM = {
    "space": "Space",
    "spacebar": "Space",
    "enter": "Enter",
    "return": "Enter",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
}


@dataclass
class BriefStartSpec:
    start_clicks: list[str] = field(default_factory=list)
    start_keys: list[str] = field(default_factory=list)
    any_key_start: bool = False
    restart_clicks: list[str] = field(default_factory=list)
    restart_keys: list[str] = field(default_factory=list)
    spatial_hint: str | None = None    # "lower_left"|"lower_right"|"top_right"|"top_left"|"left"|"right"|"bottom"|"top"
    avoid_center: bool = False
    has_loading_hint: bool = False
    wants_click_icon: bool = False


@dataclass
class BootstrapCandidate:
    tool: str
    params: dict[str, Any]
    source: str
    score: float


def _norm_key_token(tok: str) -> str:
    t = tok.strip().strip("'\"").lower()
    if t in _KEY_NORM:
        return _KEY_NORM[t]
    if len(t) == 1 and t.isalnum():
        return t
    return tok.strip()


def _extract_spatial_hint(text: str) -> str | None:
    t = text.lower()
    for pat, tag in (
        (r"lower[\s-]+left|bottom[\s-]+left", "lower_left"),
        (r"lower[\s-]+right|bottom[\s-]+right", "lower_right"),
        (r"top[\s-]+right|upper[\s-]+right", "top_right"),
        (r"top[\s-]+left|upper[\s-]+left", "top_left"),
        (r"\bon the left\b|\bat the left\b|\bleft side\b", "left"),
        (r"\bon the right\b|\bat the right\b|\bright side\b", "right"),
        (r"\bat the bottom\b|\bbottom\b", "bottom"),
        (r"\bat the top\b|\btop\b", "top"),
    ):
        if re.search(pat, t):
            return tag
    return None


def _spatial_bonus(cx: float, cy: float, hint: str | None) -> float:
    if hint is None:
        return 0.0
    targets = {
        "lower_left": (0.15, 0.85),
        "lower_right": (0.85, 0.85),
        "top_right": (0.85, 0.15),
        "top_left": (0.15, 0.15),
        "left": (0.18, 0.50),
        "right": (0.82, 0.50),
        "bottom": (0.50, 0.85),
        "top": (0.50, 0.18),
    }
    tx, ty = targets[hint]
    dist = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5
    return max(-0.25, 0.45 - dist * 0.7)


def parse_brief_clauses(controls: str) -> BriefStartSpec:
    """Parse controls sentence-by-sentence so gameplay keys never pollute opener intent."""
    spec = BriefStartSpec()
    if not controls:
        return spec

    full_low = controls.lower()
    if "loading" in full_low:
        spec.has_loading_hint = True
    if re.search(r"center.*not\s+the\s+start|not\s+the\s+start.*center|decoy", full_low):
        spec.avoid_center = True

    # Split into sentences/clauses
    sentences = [s.strip() for s in re.split(r"[.;\n]+", controls) if s.strip()]
    for idx, sent in enumerate(sentences):
        low = sent.lower()
        is_restart_clause = any(
            w in low for w in ("after a", "after dying", "when the", "retry", "restart", "play again", "after losing", "when time", "after the")
            if not (w == "after the" and "loading" in low)
        )
        is_start_clause = (
            idx == 0
            or any(w in low for w in ("to start", "to begin", "to leave the boot", "loading bar", "click play", "click start", "click begin"))
        ) and not is_restart_clause

        # Restart clause extraction
        if is_restart_clause:
            for m in re.finditer(r"press\s+['\"]?([a-z0-9]|space|enter)['\"]?", low):
                k = _norm_key_token(m.group(1))
                if k not in spec.restart_keys:
                    spec.restart_keys.append(k)
            for m in re.finditer(r"click\s+([A-Za-z][A-Za-z0-9 \-]{0,18})", sent, flags=re.IGNORECASE):
                phrase = re.split(r"\s+(?:or|then|to|when|after|if|on|at)\b", m.group(1).strip(), maxsplit=1)[0].strip()
                if phrase and phrase.lower() not in [x.lower() for x in spec.restart_clicks]:
                    spec.restart_clicks.append(phrase)
            continue

        if not is_start_clause:
            continue

        # Spatial hint from opening clause
        hint = _extract_spatial_hint(sent)
        if hint and spec.spatial_hint is None:
            spec.spatial_hint = hint

        # Opening click target extraction
        if "click" in low:
            if any(w in low for w in ("round play", "play mark", "cross", "icon", "symbol")):
                spec.wants_click_icon = True
            # Strip filler phrases like "the words", "the ... rune", "at the lower left"
            for m in re.finditer(r"click\s+(?:the\s+(?:words?\s+)?)?([A-Za-z][A-Za-z0-9 '\-]{0,28})", sent, flags=re.IGNORECASE):
                raw_target = m.group(1).strip()
                raw_target = re.split(
                    r"\s+(?:to\s+start|to\s+begin|at\s+the|on\s+the|in\s+the|rune|button|mark|or\s+press|then)\b",
                    raw_target,
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0].strip(" .,'\"")
                if raw_target and raw_target.lower() not in ("a", "the", "it", "round", "round play"):
                    if raw_target.lower() not in [x.lower() for x in spec.start_clicks]:
                        spec.start_clicks.append(raw_target)

        # Opening keyboard key extraction (only in start clause, strict word boundary!)
        if re.search(r"press\s+any\s+key", low):
            spec.any_key_start = True
        for m in re.finditer(r"press\s+['\"]?(space|enter|return|escape|esc|[a-z0-9])['\"]?(?=\b|\s|[.,;!?]|$)", low):
            k = _norm_key_token(m.group(1))
            if k not in spec.start_keys:
                spec.start_keys.append(k)

    return spec


class UIBootstrapEngine:
    """Zero-shot menu starter & death-screen restarter powered by Clause Parser + Offline OCR."""

    def __init__(self) -> None:
        self.reentry_count: int = 0
        self.reset(preserve_reentry_count=False)

    def reset(self, preserve_reentry_count: bool = False) -> None:
        self.active: bool = True
        self.reentry_mode: bool = False
        self.loading_turns: int = 0
        self.attempt_idx: int = 0
        self.tried_keys: set[str] = set()
        self.tried_points: list[tuple[int, int]] = []
        self._last_observed_frame: np.ndarray | None = None
        self._pre_action_frame: np.ndarray | None = None
        self._pending_candidate: BootstrapCandidate | None = None
        self._awaiting_verification: bool = False
        self.verification_streak: int = 0
        self._verification_age: int = 0
        self._exhausted_turns: int = 0
        self._ocr_wait_turns: int = 0
        self.bootstrap_uncertain: bool = False
        self.menu_generation: int = 1
        if not preserve_reentry_count:
            self.reentry_count = 0

    def trigger_reentry(self) -> None:
        self.reentry_count += 1
        self.reset(preserve_reentry_count=True)
        self.reentry_mode = True
        self.menu_generation += 1

    @staticmethod
    def is_loading_or_blank(bgr_small: np.ndarray, ocr_boxes: list[OCRBox] | None = None) -> bool:
        """Detect pure black/blank screens or explicit 'Loading...' bars, without stalling on dark menus."""
        if ocr_boxes:
            texts = " ".join(b.text.lower() for b in ocr_boxes)
            if "loading" in texts and not any(w in texts for w in ("play", "start", "press", "begin", "enter")):
                return True
            # If OCR already sees actionable menu text on a dark screen (like S19), NOT loading!
            if any(w in texts for w in ("press", "play", "start", "begin", "enter", "open", "menu", "retry")):
                return False

        gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
        mean_val = float(gray.mean())
        std_val = float(gray.std())
        bright_ratio = float((gray > 28).mean())
        if std_val < 5.5 and (mean_val < 12.0 or mean_val > 245.0):
            return True
        if mean_val < 11.0 and bright_ratio < 0.018:
            return True
        return False

    @staticmethod
    def _extract_screen_key_prompts(ocr_boxes: list[OCRBox]) -> list[tuple[str, float]]:
        """Extract explicit on-screen key prompts like 'PRESS J', 'PRESS SPACE', 'PRESS ANY KEY'."""
        found: list[tuple[str, float]] = []
        for box in ocr_boxes:
            low = box.text.lower().strip()
            if "any key" in low:
                found.append(("Enter", min(0.99, box.conf)))
                continue
            m = re.search(r"press\s+['\"]?(space|enter|return|esc|escape|[a-z0-9])['\"]?(?:\b|$)", low)
            if m:
                k = _norm_key_token(m.group(1))
                found.append((k, min(0.99, box.conf)))
        return found

    @staticmethod
    def _fuzzy_match_score(target: str, candidate_text: str) -> float:
        t = re.sub(r"[^a-z0-9 ]+", "", target.lower()).strip()
        c = re.sub(r"[^a-z0-9 ]+", "", candidate_text.lower()).strip()
        if not t or not c:
            return 0.0
        if t == c:
            return 1.0
        if t in c and len(t) >= 3:
            return 0.90 - 0.15 * max(0.0, (len(c) - len(t)) / max(len(c), 1))
        if c in t and len(c) >= 3:
            return 0.82
        return difflib.SequenceMatcher(None, t, c).ratio()

    @staticmethod
    def detect_visual_buttons(bgr_small: np.ndarray, full_w: int, full_h: int, avoid_center: bool = False) -> list[tuple[int, int, float]]:
        """Detect rectangular & circular button candidates across the full viewport (including corners)."""
        sh, sw = bgr_small.shape[:2]
        gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 45, 140)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[tuple[float, float, float]] = []
        img_area = float(sw * sh)

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area_ratio = (w * h) / img_area
            if not (0.0012 <= area_ratio <= 0.25):
                continue
            aspect = w / max(float(h), 1.0)
            # Support circular icon buttons (aspect ~1.0) as well as rectangular buttons (up to 12.0)
            if not (0.75 <= aspect <= 12.0):
                continue
            cx_n = (x + w * 0.5) / sw
            cy_n = (y + h * 0.5) / sh
            if not (0.03 <= cx_n <= 0.97 and 0.04 <= cy_n <= 0.96):
                continue
            if avoid_center and abs(cx_n - 0.5) < 0.16 and abs(cy_n - 0.5) < 0.16:
                continue
            roi_edges = edges[y : y + h, x : x + w]
            edge_density = float((roi_edges > 0).mean())
            if edge_density < 0.02:
                continue
            peri_fill = min(1.0, cv2.arcLength(cnt, True) / max(2.0 * (w + h), 1.0))
            center_x_bonus = max(0.0, 1.0 - abs(cx_n - 0.5) * 2.4)
            top_priority = max(0.0, 1.0 - cy_n)
            score = 0.35 * center_x_bonus + 0.28 * top_priority + 0.20 * peri_fill + 0.17 * min(1.0, edge_density * 4.0)
            boxes.append((cx_n, cy_n, score))

        boxes.sort(key=lambda b: -b[2])
        dedup: list[tuple[int, int, float]] = []
        for cx_n, cy_n, sc in boxes:
            fx, fy = int(cx_n * full_w), int(cy_n * full_h)
            if any(abs(fx - px) < full_w * 0.05 and abs(fy - py) < full_h * 0.05 for px, py, _ in dedup):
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
        ocr_boxes: list[OCRBox] | None = None,
    ) -> list[BootstrapCandidate]:
        spec = parse_brief_clauses(controls)
        ocr_list = ocr_boxes or []
        cands: list[BootstrapCandidate] = []

        # 1. Highest priority: explicit on-screen `PRESS <KEY>` prompt (overrides mutated/stale brief like S17 PRESS J!)
        for screen_key, conf in self._extract_screen_key_prompts(ocr_list):
            if conf >= 0.60:
                cands.append(
                    BootstrapCandidate(
                        "press_key",
                        {"key": screen_key, "hold_ms": 100},
                        f"ocr_screen_key:{screen_key}",
                        1.05 + 0.05 * conf,
                    )
                )

        # 2. OCR click targets matched against brief opening/restart phrases + spatial/decoy constraints
        target_phrases = spec.restart_clicks if is_reentry and spec.restart_clicks else spec.start_clicks
        for box in ocr_list:
            low_txt = box.text.lower().strip()
            if any(dw == low_txt or (len(dw) >= 5 and dw in low_txt) for dw in DECOY_MENU_WORDS):
                continue
            if spec.avoid_center and abs(box.cx - 0.5) < 0.18 and abs(box.cy - 0.5) < 0.16:
                continue

            sp_bonus = _spatial_bonus(box.cx, box.cy, spec.spatial_hint)
            best_phrase_score = 0.0
            matched_phrase = ""
            for phrase in target_phrases:
                sc = self._fuzzy_match_score(phrase, box.text)
                if sc > best_phrase_score:
                    best_phrase_score = sc
                    matched_phrase = phrase

            if best_phrase_score >= 0.62:
                cands.append(
                    BootstrapCandidate(
                        "click",
                        {"x": int(box.cx * full_w), "y": int(box.cy * full_h)},
                        f"ocr_brief:{matched_phrase}",
                        0.96 + 0.12 * best_phrase_score + 0.08 * box.conf + sp_bonus,
                    )
                )
                continue

            # Generic start/restart OCR words (only if brief allows clicking or no explicit start key)
            generic_words = GENERIC_RESTART_WORDS if is_reentry else GENERIC_START_WORDS
            best_gen = max((self._fuzzy_match_score(w, box.text) for w in generic_words), default=0.0)
            if best_gen >= 0.80:
                cands.append(
                    BootstrapCandidate(
                        "click",
                        {"x": int(box.cx * full_w), "y": int(box.cy * full_h)},
                        f"ocr_generic:{box.text[:14]}",
                        0.84 + 0.10 * best_gen + sp_bonus,
                    )
                )

        # 3. Brief opening/restart explicit keyboard keys (clause-scoped, never polluted by gameplay keys!)
        key_list = spec.restart_keys if is_reentry and spec.restart_keys else spec.start_keys
        for idx, k in enumerate(key_list):
            cands.append(
                BootstrapCandidate("press_key", {"key": k, "hold_ms": 100}, f"brief_key:{k}", 0.94 - idx * 0.03)
            )
        if spec.any_key_start and not is_reentry:
            cands.append(BootstrapCandidate("press_key", {"key": "Enter", "hold_ms": 100}, "brief_any_key", 0.93))

        # 4. Visual button contour candidates (rectangles + circles, full viewport)
        visual_btns = self.detect_visual_buttons(bgr_small, full_w, full_h, avoid_center=spec.avoid_center)
        wants_click = bool(target_phrases or spec.wants_click_icon)
        base_vis = 0.80 if wants_click else 0.64
        for idx, (bx, by, sc) in enumerate(visual_btns):
            sp_bonus = _spatial_bonus(bx / max(full_w, 1), by / max(full_h, 1), spec.spatial_hint)
            cands.append(
                BootstrapCandidate(
                    "click",
                    {"x": bx, "y": by},
                    f"visual_btn_{idx}",
                    base_vis * (0.65 + 0.35 * sc) + sp_bonus - idx * 0.04,
                )
            )

        # 5. Spatial-hint targeted click fallback (if OCR missed tiny dark corner text!)
        if wants_click and spec.spatial_hint is not None:
            hint_pts = {
                "lower_left": [(0.08, 0.90), (0.14, 0.86)],
                "lower_right": [(0.90, 0.88), (0.84, 0.85)],
                "top_right": [(0.90, 0.10), (0.84, 0.14)],
                "top_left": [(0.10, 0.10), (0.16, 0.14)],
                "left": [(0.15, 0.50), (0.18, 0.62)],
                "right": [(0.85, 0.50)],
                "bottom": [(0.50, 0.88), (0.50, 0.78)],
                "top": [(0.50, 0.15)],
            }
            for idx, (rx, ry) in enumerate(hint_pts.get(spec.spatial_hint, [])):
                cands.append(
                    BootstrapCandidate(
                        "click",
                        {"x": int(rx * full_w), "y": int(ry * full_h)},
                        f"spatial_fallback_{spec.spatial_hint}_{idx}",
                        0.76 - idx * 0.04,
                    )
                )

        # 6. Always keep safe center/layout fallbacks (never suppressed by a decoy title box!)
        if wants_click and not spec.avoid_center:
            for idx, ry in enumerate((0.50, 0.62, 0.38, 0.78)):
                cands.append(
                    BootstrapCandidate(
                        "click",
                        {"x": full_w // 2, "y": int(full_h * ry)},
                        f"layout_fallback_{ry:.2f}",
                        0.56 - idx * 0.04,
                    )
                )

        if not cands:
            cands.append(BootstrapCandidate("press_key", {"key": "Space", "hold_ms": 100}, "default_space", 0.52))
            cands.append(BootstrapCandidate("press_key", {"key": "Enter", "hold_ms": 100}, "default_enter", 0.48))
            cands.append(BootstrapCandidate("click", {"x": full_w // 2, "y": int(full_h * 0.50)}, "default_center", 0.44))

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
        ocr_boxes: list[OCRBox] | None = None,
        last_action: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any], str] | None:
        """Return `(tool, params, reason)` while bootstrapping, or `None` once handed off."""
        if not self.active:
            return None

        self._last_observed_frame = bgr_small.copy()
        last_ok = True if not last_action else bool(last_action.get("ok", True))

        # 1. Loading / blank screen guard (bounded to 18 turns ~3.6s so dark menus never deadlock)
        if self.is_loading_or_blank(bgr_small, ocr_boxes=ocr_boxes):
            self.loading_turns += 1
            if self.loading_turns <= 18:
                return ("skip", {}, "loading_guard")
            # Exceeded loading budget on dark screen: fall through to attempt brief openers (e.g. S19!)
        else:
            self.loading_turns = 0

        # 2. Verify previous accepted candidate against immutable `_pre_action_frame`
        if self._awaiting_verification and self._pre_action_frame is not None:
            if not last_ok and self._verification_age == 0:
                # Action was refused by harness: abort verification immediately & advance candidate
                self._awaiting_verification = False
                self._pre_action_frame = None
                self._pending_candidate = None
                self.verification_streak = 0
                self._verification_age = 0
            else:
                if self._pre_action_frame.shape == bgr_small.shape:
                    baseline_diff = cv2.absdiff(bgr_small, self._pre_action_frame)
                    changed_ratio = float((baseline_diff.mean(axis=2) > 8).mean())
                else:
                    changed_ratio = 0.0

                roi_changed = 0.0
                is_click = bool(self._pending_candidate and self._pending_candidate.tool == "click")
                if is_click and self._pending_candidate is not None and self._pre_action_frame is not None:
                    sh, sw = bgr_small.shape[:2]
                    rx = int(np.clip(self._pending_candidate.params["x"] / max(full_w, 1) * sw, 0, sw - 1))
                    ry = int(np.clip(self._pending_candidate.params["y"] / max(full_h, 1) * sh, 0, sh - 1))
                    pad_x, pad_y = max(6, sw // 18), max(4, sh // 18)
                    old_roi = self._pre_action_frame[max(0, ry - pad_y):min(sh, ry + pad_y), max(0, rx - pad_x):min(sw, rx + pad_x)]
                    new_roi = bgr_small[max(0, ry - pad_y):min(sh, ry + pad_y), max(0, rx - pad_x):min(sw, rx + pad_x)]
                    if old_roi.size and new_roi.shape == old_roi.shape:
                        roi_diff = cv2.absdiff(new_roi, old_roi)
                        roi_changed = float((roi_diff.mean(axis=2) > 8).mean())

                # Require genuine transition from pre-action menu; click candidates require clicked ROI to vanish/change
                global_transition = scene_cut or changed_ratio > 0.008 or (not is_click and motion_ratio > 0.002)
                click_transition = (not is_click) or scene_cut or roi_changed > 0.14 or changed_ratio > 0.30
                transition_evidence = global_transition and click_transition
                self.verification_streak = self.verification_streak + 1 if transition_evidence else 0
                self._verification_age += 1

                if self.verification_streak >= 2:
                    self.active = False
                    self.reentry_mode = False
                    self._awaiting_verification = False
                    self._pre_action_frame = None
                    self._pending_candidate = None
                    self.bootstrap_uncertain = False
                    return None

                if self._verification_age < 3:
                    return ("skip", {}, "verify_transition")

                self._awaiting_verification = False
                self._pre_action_frame = None
                self._pending_candidate = None
                self.verification_streak = 0
                self._verification_age = 0

        # 3. Pick highest-scoring untried candidate
        cands = self.build_candidates(
            controls, bgr_small, full_w, full_h, is_reentry=self.reentry_mode, ocr_boxes=ocr_boxes
        )
        chosen: BootstrapCandidate | None = None
        for cand in cands:
            if cand.tool == "click":
                cx, cy = int(cand.params["x"]), int(cand.params["y"])
                if any(abs(cx - px) < full_w * 0.035 and abs(cy - py) < full_h * 0.035 for px, py in self.tried_points):
                    continue
                self.tried_points.append((cx, cy))
                chosen = cand
                break
            key = str(cand.params.get("key", ""))
            sig = f"{cand.tool}:{key}"
            if sig in self.tried_keys:
                continue
            self.tried_keys.add(sig)
            chosen = cand
            break

        if chosen is None or self.attempt_idx >= 12:
            self._exhausted_turns += 1
            if self._exhausted_turns >= 3:
                self.active = False
                self.bootstrap_uncertain = True
                return None
            return ("skip", {}, "bootstrap_candidates_exhausted")

        self._exhausted_turns = 0
        self._pre_action_frame = bgr_small.copy()
        self._pending_candidate = chosen
        self._awaiting_verification = True
        self.verification_streak = 0
        self._verification_age = 0
        self.attempt_idx += 1
        return (chosen.tool, chosen.params, f"bootstrap:{chosen.source}")
