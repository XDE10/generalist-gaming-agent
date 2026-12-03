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
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np

try:
    from .action_ledger import receipt_status
    from .ocr_helper import OCRBox
except ImportError:
    from action_ledger import receipt_status
    from ocr_helper import OCRBox


GENERIC_START_WORDS = ("play", "start", "begin", "enter", "deploy", "muster", "stoke", "cast off", "continue", "go")
GENERIC_RESTART_WORDS = ("retry", "play again", "restart", "ok", "play", "try again")
DECOY_MENU_WORDS = ("settings", "credits", "options", "audit", "wait", "quit", "exit", "volume", "music", "effects", "back")
TERMINAL_UI = re.compile(r"\b(?:game\s*over|play again|try again|retry|restart|defeat|victory)\b")
SUBMENU_UI = re.compile(r"\b(?:settings|options|credits|pause[d]?|loading|menu|help|quit|back)\b")
SUBMENU_CONTROLS = re.compile(r"\b(?:volume|music|effects|graphics|sound|resume|controls|back|quit)\b")
GAMEPLAY_HUD = re.compile(r"\b(?:score|time|turn|life|lives|health|hp|hull|camp|gold|core|wave|level|energy|keys?)\b", re.I)
_EDGE_KERNEL = np.ones((3, 3), dtype=np.uint8)
_DIALOGUE_BUTTONS = {
    "next", "next page", "continue", "skip", "skip intro", "proceed",
    "confirm", "ok", "got it", "advance",
}
_DIALOGUE_PAGE = re.compile(
    r"\b(?:page|step|chapter|dialogue|panel|slide|record)\s+\d+\s*(?:/|of)\s*\d+\b", re.I,
)


def _ocr_tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[^\W\d_]+|\d+", text.casefold()))


def _dialogue_label(text: str) -> str:
    return " ".join(re.findall(r"[a-z]+", text.casefold()))


def _dialogue_controls(boxes: list[OCRBox]) -> tuple[bool, OCRBox | None]:
    heading = False
    buttons = []
    for box in boxes:
        label = _dialogue_label(box.text)
        if box.conf < 0.58 or not (0.04 <= box.cx <= 0.96 and 0.16 <= box.cy <= 0.96):
            continue
        if label in {"dialogue", "dialog", "conversation"} or _DIALOGUE_PAGE.search(box.text):
            heading = True
        button_area = box.cy >= 0.58 or (box.cy >= 0.42 and 0.18 <= box.cx <= 0.82)
        if (label in _DIALOGUE_BUTTONS and button_area
                and 0.018 <= box.w <= 0.45 and 0.014 <= box.h <= 0.25):
            buttons.append(box)
    button = max(buttons, key=lambda box: (box.conf, box.cy), default=None)
    return heading or button is not None, button


def _submenu_visible(boxes: list[OCRBox]) -> bool:
    panel_controls = set()
    for box in boxes:
        if box.conf < 0.55:
            continue
        text = box.text.casefold()
        centered = 0.22 <= box.cx <= 0.78 and 0.17 <= box.cy <= 0.83
        prominent = box.h >= 0.062 and box.w >= 0.14
        if SUBMENU_UI.search(text):
            heading = len(_ocr_tokens(text)) <= 3
            if heading and (centered or prominent):
                return True
        if centered:
            panel_controls.update(SUBMENU_CONTROLS.findall(text))
    return len(panel_controls) >= 2


def _active_playfield(previous: np.ndarray, current: np.ndarray, gray: np.ndarray) -> bool:
    height, width = gray.shape
    interior = np.s_[height // 7:height - height // 7, width // 10:width - width // 10]
    before = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    gray_shift = cv2.absdiff(before, gray)
    changed = np.max(cv2.absdiff(previous, current), axis=2) > 10
    region = changed[interior]
    count = np.count_nonzero(region)
    if count < max(10, region.size * 0.0009) or count > region.size * 0.34 or changed.mean() > 0.42:
        return False
    # A flash can change colors without moving any boundary. Require a
    # visible change of edge position within the changing playfield.
    before_edges = cv2.Canny(before, 32, 96) > 0
    after_edges = cv2.Canny(gray, 32, 96) > 0
    displaced = (before_edges ^ after_edges) & (gray_shift > 5)
    return np.count_nonzero(displaced[interior]) >= max(6, count * 0.022)


def _distributed_edges(edge_gain: np.ndarray) -> bool:
    height, width = edge_gain.shape
    populated_rows, populated_columns = set(), set()
    for row in range(3):
        for column in range(3):
            cell = edge_gain[row * height // 3:(row + 1) * height // 3,
                             column * width // 3:(column + 1) * width // 3]
            if np.count_nonzero(cell) >= max(5, cell.size * 0.005):
                populated_rows.add(row)
                populated_columns.add(column)
    return len(populated_rows) >= 2 and len(populated_columns) >= 2


def _has_dialogue_panel(changed: np.ndarray) -> bool:
    """A wide inset panel with a separate footer control can be a textless dialog."""
    height, width = changed.shape
    _, _, components, _ = cv2.connectedComponentsWithStats(changed.astype(np.uint8), connectivity=8)
    panel_bottoms, footer_controls = [], []
    for x, y, w, h, area in components[1:]:
        if area < w * h * 0.65:
            continue
        if (0.045 * width <= x and x + w <= 0.955 * width and 0.59 * width <= w <= 0.90 * width
                and 0.13 * height <= y <= 0.42 * height and 0.27 * height <= h <= 0.65 * height):
            panel_bottoms.append(y + h)
        if (0.62 * height <= y and y + h <= 0.98 * height and 0.07 * width <= w <= 0.26 * width
                and 0.027 * height <= h <= 0.16 * height):
            footer_controls.append(y)
    return any(bottom + 0.017 * height <= footer for bottom in panel_bottoms for footer in footer_controls)


def _compact_corner_marks(edges: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Find new glyph-sized edge clusters at the corners, excluding long loading bars."""
    h, w = edges.shape
    band, side = max(5, h // 6), max(6, w // 4)
    points = []
    for y in (0, h - band):
        for x in (0, w - side):
            crop = edges[y:y + band, x:x + side].astype(np.uint8)
            if np.count_nonzero(crop) < 4:
                continue
            _, _, components, centers = cv2.connectedComponentsWithStats(crop, connectivity=8)
            for (_, _, fw, fh, area), (cx, cy) in zip(components[1:], centers[1:]):
                if (
                    area >= 4 and 2 <= fw <= max(8, w // 16) and 2 <= fh <= max(6, h // 14)
                    and fw <= fh * 4 and fh <= fw * 4
                ):
                    points.append((x + round(cx), y + round(cy)))
    return tuple(points)


_KEY_NORM = {
    "space": "Space",
    "spacebar": "Space",
    "enter": "Enter",
    "return": "Enter",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "shift": "Shift", "ctrl": "Control", "control": "Control",
    **{f"arrow{direction}": f"Arrow{direction.title()}" for direction in ("left", "right", "up", "down")},
}
_KEY_TOKEN = r"(?:Spacebar|Space|Enter|Return|Escape|Esc|Tab|Shift|Control|Ctrl|Arrow(?:Left|Right|Up|Down)|[a-z0-9])"
_PRESS_KEY = re.compile(rf"\bpress\s+['\"]?({_KEY_TOKEN})\b['\"]?", re.I)


def tokenize_key_prompts(text: str) -> tuple[str, ...]:
    """One token contract for brief start/restart, OCR and in-game recovery."""
    return tuple(dict.fromkeys(_norm_key_token(match.group(1)) for match in _PRESS_KEY.finditer(text)))


@dataclass(frozen=True)
class UIObservationGuard:
    kind: str
    source_frame: int
    roi: tuple[float, float, float, float]
    last_seen: int
    keys: tuple[str, ...] = ()
    absent_sources: tuple[int, ...] = ()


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
    anchor: tuple[float, float] | None = None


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
            for k in tokenize_key_prompts(low):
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
        for k in tokenize_key_prompts(low):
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
        self._pre_action_frame: np.ndarray | None = None
        self._pending_candidate: BootstrapCandidate | None = None
        self._awaiting_verification: bool = False
        self._verification_age: int = 0
        self._exhausted_turns: int = 0
        self._ocr_wait_turns: int = 0
        self._was_loading: bool = False
        self._pre_action_ocr_label: str | None = None
        self._pre_action_ocr_xy: tuple[float, float] | None = None
        self._pre_action_ocr_tokens: frozenset[str] = frozenset()
        self._pre_action_prompt_seen = False
        self._pre_action_edge: np.ndarray | None = None
        self._pre_action_expanded_edges: np.ndarray | None = None
        self._previous_verify: tuple[int, np.ndarray] | None = None
        self._verify_pictures: deque[tuple[int, np.ndarray]] = deque(maxlen=4)
        self._verify_motion_streak = 0
        self._verify_settled_streak = 0
        self._verify_growth: tuple[int, float, float] | None = None
        self._verify_growth_steps = 0
        self._verify_corner_marks: tuple[int, tuple[tuple[int, int], ...]] | None = None
        self._verify_corner_streak = 0
        self._verify_ocr_guard = (False, False, False)
        self._dialogue_guard: UIObservationGuard | None = None
        self._dialogue_guard_pixels: np.ndarray | None = None
        self.seen_menu_after_apply = False
        self._retained_prompt_src: int | None = None
        self._replacement_started: int | None = None
        self._replacement_ocr_src: int | None = None
        self._replacement_ocr_count = 0
        self._last_menu_picture: tuple[int, np.ndarray] | None = None
        self._menu_motion = deque(maxlen=4)
        self._pre_action_bg_motion = 0.0
        self._dialogue_steps = 0
        self._action_sent_frame: int = -1
        self._action_applied_frame: int | None = None
        self.tried_ocr_points: list[tuple[int, int]] = []
        self.bootstrap_uncertain: bool = False
        self.menu_generation: int = 1
        self.handoff_trace: list[dict[str, Any]] = []
        if not preserve_reentry_count:
            self.reentry_count = 0

    def trigger_reentry(self) -> None:
        self.reentry_count += 1
        next_generation = self.menu_generation + 1
        trace = self.handoff_trace
        self.reset(preserve_reentry_count=True)
        self.reentry_mode = True
        self.menu_generation = next_generation
        self.handoff_trace = trace

    @property
    def ocr_min_frame(self) -> int:
        if not self._awaiting_verification:
            return 0
        applied = self._action_applied_frame
        return (applied if applied is not None else self._action_sent_frame) + 1

    def note_receipt(
        self, frame: int, cadence: int, *,
        receipt: dict[str, Any] | None = None,
        last_action: dict[str, Any] | None = None,
    ) -> None:
        candidate = self._pending_candidate
        if not self._awaiting_verification or candidate is None:
            return
        if receipt is None:
            raw = last_action or {}
            hit, _ = receipt_status(raw, candidate.tool, self._action_sent_frame, cadence, frame)
            accepted = hit is not None
            target = raw.get("frame")
        else:
            accepted = (
                receipt.get("matched") is True
                and receipt.get("ok") is True
                and receipt.get("matched_tool") == candidate.tool
                and receipt.get("source_frame") == self._action_sent_frame
            )
            target = receipt.get("target_frame")
        if accepted and type(target) is int and self._action_sent_frame < target <= frame:
            self._action_applied_frame = target

    def menu_ocr_roi(self, controls: str) -> tuple[float, float, float, float] | None:
        if self._awaiting_verification or self._ocr_wait_turns < 2:
            return None
        spec = parse_brief_clauses(controls)
        if not (spec.start_clicks or spec.wants_click_icon) or self.reentry_mode:
            return None
        roi_by_hint = {
            "left": (0, 0.25, 0.42, 0.95),
            "right": (0.58, 0.25, 1, 0.95),
            "lower_right": (0.55, 0.55, 1, 1),
            "lower_left": (0, 0.55, 0.45, 1),
        }
        return roi_by_hint.get(spec.spatial_hint, (0.24, 0.37, 0.76, 0.86))

    def _sample_menu_motion(self, frame: int, bgr: np.ndarray, cadence: int) -> None:
        last = self._last_menu_picture
        if last is not None and last[0] >= frame:
            return
        if last is not None and frame - last[0] == cadence and last[1].shape == bgr.shape:
            changed = np.max(cv2.absdiff(last[1], bgr), axis=2) > 10
            self._menu_motion.append(float(changed.mean()))
        self._last_menu_picture = frame, bgr.copy()

    def _arm_candidate(
        self, chosen: BootstrapCandidate, bgr: np.ndarray, boxes: list[OCRBox],
        width: int, height: int, frame: int,
    ) -> None:
        self._exhausted_turns = 0
        self._pre_action_frame = bgr.copy()
        self._pre_action_edge = cv2.Canny(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 45, 130)
        self._pre_action_expanded_edges = cv2.dilate(self._pre_action_edge, _EDGE_KERNEL)
        self._pending_candidate = chosen
        self._action_sent_frame = frame
        self._action_applied_frame = None
        if chosen.tool == "click" and chosen.source.startswith(("ocr_brief:", "ocr_generic:")):
            self._pre_action_ocr_label = chosen.source.split(":", 1)[1]
            self._pre_action_ocr_xy = chosen.params["x"] / width, chosen.params["y"] / height
        else:
            self._pre_action_ocr_label = self._pre_action_ocr_xy = None
        self._pre_action_ocr_tokens = frozenset(
            token for box in boxes if box.conf >= 0.5 for token in _ocr_tokens(box.text)
        )
        self._pre_action_prompt_seen = bool(self._pre_action_ocr_label or self._extract_screen_key_prompts(boxes))
        self._pre_action_bg_motion = float(np.median(self._menu_motion)) if self._menu_motion else 0.0
        self._awaiting_verification = True
        self._verification_age = 0
        self.attempt_idx += 1

    def _button_still_matches(
        self, box: OCRBox, source_frame: int, frame: int, bgr: np.ndarray,
    ) -> bool:
        if source_frame == frame:
            return True
        source = next((picture for number, picture in self._verify_pictures if number == source_frame), None)
        if source is None or source.shape != bgr.shape:
            return False
        height, width = bgr.shape[:2]
        x, y = int(box.cx * width), int(box.cy * height)
        hx, hy = max(3, int(box.w * width / 2)), max(3, int(box.h * height / 2))
        area = np.s_[max(0, y - hy):min(height, y + hy), max(0, x - hx):min(width, x + hx)]
        return float((np.max(cv2.absdiff(source[area], bgr[area]), axis=2) > 15).mean()) <= 0.085

    @staticmethod
    def _merge_multiline_ocr_boxes(ocr_boxes: list[OCRBox]) -> list[OCRBox]:
        """Merge vertically stacked two-line button labels (e.g. S03 Keel 'CAST' + 'OFF' -> 'CAST OFF')."""
        if len(ocr_boxes) < 2:
            return list(ocr_boxes)
        merged = list(ocr_boxes)
        ordered = sorted(ocr_boxes, key=lambda b: (b.cy, b.cx))
        seen_texts: set[tuple[str, int, int]] = set()
        for i in range(len(ordered)):
            top = ordered[i]
            if len(top.text) > 18:
                continue
            for j in range(i + 1, len(ordered)):
                bot = ordered[j]
                if len(bot.text) > 18:
                    continue
                dy = bot.cy - top.cy
                if dy <= 0.0:
                    continue
                max_h = max(top.h, bot.h, 0.015)
                if dy > max_h * 2.2 + 0.035:
                    break
                max_w = max(top.w, bot.w, 0.03)
                if abs(bot.cx - top.cx) <= max_w * 0.85 + 0.04:
                    combo_text = f"{top.text} {bot.text}".strip()
                    x1 = min(top.cx - top.w * 0.5, bot.cx - bot.w * 0.5)
                    x2 = max(top.cx + top.w * 0.5, bot.cx + bot.w * 0.5)
                    y1 = min(top.cy - top.h * 0.5, bot.cy - bot.h * 0.5)
                    y2 = max(top.cy + top.h * 0.5, bot.cy + bot.h * 0.5)
                    cx = max(0.0, min(1.0, (x1 + x2) * 0.5))
                    cy = max(0.0, min(1.0, (y1 + y2) * 0.5))
                    sig = (combo_text.lower(), int(cx * 50), int(cy * 50))
                    if sig not in seen_texts:
                        seen_texts.add(sig)
                        merged.append(
                            OCRBox(
                                text=combo_text,
                                conf=min(top.conf, bot.conf),
                                cx=cx,
                                cy=cy,
                                w=max(0.0, min(1.0, x2 - x1)),
                                h=max(0.0, min(1.0, y2 - y1)),
                            )
                        )
        return merged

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
            for k in tokenize_key_prompts(low):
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
        ocr_list = self._merge_multiline_ocr_boxes(ocr_boxes or [])
        cands: list[BootstrapCandidate] = []

        # 1. Highest priority: explicit on-screen `PRESS <KEY>` prompt (overrides mutated/stale brief like S17 PRESS J!)
        for box in ocr_list:
            for screen_key, conf in self._extract_screen_key_prompts([box]):
                if conf >= 0.60:
                    cands.append(
                        BootstrapCandidate(
                            "press_key",
                            {"key": screen_key, "hold_ms": 100},
                            f"ocr_screen_key:{screen_key}",
                            1.05 + 0.05 * conf,
                            (box.cx, box.cy),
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

    def _verify_visual(
        self, bgr: np.ndarray, candidate: BootstrapCandidate, full_w: int, full_h: int,
        frame: int, applied: int, cadence: int, post_ocr: bool, boxes: list[OCRBox],
        startup_text_gone: bool,
    ) -> tuple[bool, str | None, dict[str, Any]]:
        pre = self._pre_action_frame
        if frame <= applied or pre is None or pre.shape != bgr.shape:
            return False, None, {}

        sh, sw = bgr.shape[:2]
        click = candidate.tool == "click"
        cx, cy = candidate.anchor or (0.5, 0.57)
        if click:
            cx, cy = candidate.params["x"] / full_w, candidate.params["y"] / full_h
        rx, ry = int(cx * sw), int(cy * sh)
        pad_x = max(5, sw // 16) if click else sw // 5
        pad_y = max(4, sh // 16) if click else sh // (9 if candidate.anchor else 5)
        control_slice = np.s_[max(0, ry - pad_y):min(sh, ry + pad_y), max(0, rx - pad_x):min(sw, rx + pad_x)]

        changed = np.max(cv2.absdiff(bgr, pre), axis=2) > 10
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 45, 130)
        prior_edges = self._pre_action_edge > 0
        retained = cv2.dilate(edges, _EDGE_KERNEL) > 0
        lost = prior_edges & ~retained
        control = changed[control_slice]
        local_change = float(control.mean()) if control.size else 0.0
        old_control = np.count_nonzero(prior_edges[control_slice])
        local_loss = np.count_nonzero(lost[control_slice]) / max(1, old_control)
        outside = changed.copy()
        outside[control_slice] = False
        outside_change = float(outside.mean())
        # An edge from a newly drawn thin glyph often lies one pixel outside
        # the changed strokes. Preserve that evidence without reusing the
        # start-control ROI as a gameplay witness.
        change_neighborhood = cv2.dilate(outside.astype(np.uint8), _EDGE_KERNEL)
        change_neighborhood[control_slice] = 0
        edge_gain = (edges > 0) & (self._pre_action_expanded_edges == 0) & (change_neighborhood > 0)
        edge_ratio = float(edge_gain.mean())
        edge_loss = np.count_nonzero(lost) / max(1, np.count_nonzero(prior_edges))
        layout_replaced = outside_change >= 0.007 and edge_ratio >= 0.002 and edge_loss >= 0.30

        # OCR disappearance is corroboration only. A visually retained start
        # button does not exit merely because the recognizer omitted its text.
        anchor_survives = click and old_control >= 8 and local_loss < 0.20
        roi_exit = not anchor_survives and (
            local_change > (0.12 if click else 0.018)
            or (old_control >= 7 and local_loss >= 0.38 and local_change >= 0.018)
        )
        text_exit = startup_text_gone and layout_replaced and (not click or not anchor_survives)
        key_layout_exit = not click and layout_replaced and (candidate.anchor is None or local_change >= 0.01)
        structure_exit = roi_exit or text_exit or key_layout_exit

        previous = self._previous_verify
        settled = False
        interframe_change = 0.0
        if previous is not None and previous[0] < frame:
            previous_image = previous[1]
            if frame - previous[0] == cadence:
                step_change = np.max(cv2.absdiff(previous_image, bgr), axis=2)
                interframe_change = float((step_change > 10).mean())
                motion = (interframe_change > self._pre_action_bg_motion * 1.25 + 0.0004
                          and _active_playfield(previous_image, bgr, gray))
                self._verify_motion_streak = self._verify_motion_streak + 1 if motion else 0
                settled = not motion and float((step_change > 12).mean()) <= 0.025
                self._verify_settled_streak = self._verify_settled_streak + 1 if settled else 0
            else:
                self._verify_motion_streak = 0
                self._verify_settled_streak = 0
        if previous is None or previous[0] < frame:
            self._previous_verify = frame, bgr.copy()
            self._verify_pictures.append(self._previous_verify)

        previous_growth = self._verify_growth
        if previous_growth is None or frame > previous_growth[0]:
            if previous_growth is not None:
                prior_frame, prior_change, prior_loss = previous_growth
                if frame - prior_frame > 2 * cadence or outside_change + 0.015 < prior_change:
                    self._verify_growth_steps = 0
                elif outside_change - prior_change >= 0.045 and local_loss - prior_loss >= 0.09:
                    self._verify_growth_steps += 1
            self._verify_growth = frame, outside_change, local_loss

        clear_of_background = outside_change > self._pre_action_bg_motion * 1.25 + 0.0015
        evidence = {
            "outside_change": round(outside_change, 4), "new_edge_ratio": round(edge_ratio, 4),
            "control_change": round(local_change, 4), "control_edge_loss": round(local_loss, 3),
            "motion_streak": self._verify_motion_streak, "growth_steps": self._verify_growth_steps,
            "pre_action_bg_motion": round(self._pre_action_bg_motion, 4),
            "interframe_change": round(interframe_change, 4),
            "settled_streak": self._verify_settled_streak,
        }
        marks = ()
        if structure_exit and local_loss >= 0.65 and 0.0018 <= outside_change <= 0.10:
            marks = _compact_corner_marks(edge_gain)
        previous_marks = self._verify_corner_marks
        if previous_marks is None or previous_marks[0] < frame:
            survivors = ()
            if previous_marks is not None and frame - previous_marks[0] == cadence:
                survivors = tuple(
                    (x, y) for x, y in marks
                    if any(abs(x - px) <= 1 and abs(y - py) <= 1 for px, py in previous_marks[1])
                )
            self._verify_corner_streak = self._verify_corner_streak + 1 if survivors else 0
            self._verify_corner_marks = frame, survivors or marks
        evidence["corner_hud_streak"] = self._verify_corner_streak
        if not structure_exit:
            return structure_exit, None, evidence
        if self.is_loading_or_blank(bgr):
            # Some sparse playfields are dark enough to trip the loading guard.
            # Require settled independent corner geometry after the prompt left.
            loading_text = any(box.conf >= .5 and "loading" in _ocr_tokens(box.text) for box in boxes) if post_ocr else False
            if (
                post_ocr and not loading_text and self._verify_corner_streak >= 2 and self._verify_settled_streak >= 2
                and local_loss >= 0.65 and outside_change >= 0.010 and clear_of_background
            ):
                return True, "settled_dark_playfield", evidence
            return True, None, evidence
        if outside_change >= 0.13 and _has_dialogue_panel(changed):
            evidence["dialogue_panel_geometry"] = True
            return True, None, evidence

        if post_ocr:
            for box in boxes:
                if box.conf < 0.53 or (0.24 < box.cx < 0.76 and 0.24 < box.cy < 0.76):
                    continue
                label = box.text.strip()
                novel = _ocr_tokens(label) - self._pre_action_ocr_tokens
                if not novel or not (GAMEPLAY_HUD.search(label) or re.fullmatch(r"[\d\s./:+sx-]+", label, re.I)):
                    continue
                px, py = int(box.cx * sw), int(box.cy * sh)
                hx, hy = max(3, int(box.w * sw / 2) + 2), max(3, int(box.h * sh / 2) + 2)
                hud_area = np.s_[max(0, py - hy):min(sh, py + hy), max(0, px - hx):min(sw, px + hx)]
                hud = outside[hud_area]
                sparse_text = (clear_of_background and hud.size and hud.mean() > 0.065
                               and np.count_nonzero(edge_gain[hud_area]) >= 2)
                if hud.size and hud.mean() > 0.04 and (outside_change >= 0.004 or sparse_text):
                    return True, "new_hud_text", evidence

            band_height = max(5, sh // 6)
            # Evaluate the whole top and bottom, retaining sensitivity to small
            # HUDs by comparing local segments within each band.
            bands = np.concatenate((edge_gain[1:band_height], edge_gain[-band_height:-1]))
            hud_pixels = int(np.count_nonzero(bands))
            evidence["new_hud_band_pixels"] = hud_pixels
            min_outside = 0.008 if candidate.source.startswith("ocr_") else 0.019
            if clear_of_background and outside_change >= min_outside and any(
                np.count_nonzero(part) >= max(5, part.size * 0.004)
                for part in np.array_split(bands, 4, axis=1)
            ):
                return True, "new_hud_geometry", evidence

            if (settled and frame > applied + cadence and outside_change >= 0.025
                    and edge_ratio >= 0.007 and _distributed_edges(edge_gain) and (startup_text_gone or edge_loss >= 0.38)):
                return True, "static_board_transition", evidence

            if (clear_of_background and self._verify_growth_steps >= 2 and outside_change >= 0.28
                    and local_loss >= 0.65 and edge_ratio >= 0.0016):
                return True, "gradual_layout_transition", evidence

            if clear_of_background and self._verify_settled_streak >= 2 and edge_ratio >= 0.00035:
                sparse_hud = hud_pixels >= 4 and local_loss >= 0.16 and 0.0018 <= outside_change <= 0.10
                sparse_board = local_loss >= 0.52 and 0.010 <= outside_change <= 0.10
                if sparse_hud or sparse_board:
                    return True, "sparse_layout_transition", evidence
            if (
                self._verify_corner_streak >= 2 and local_loss >= 0.68 and outside_change >= 0.0038
                and outside_change >= self._pre_action_bg_motion * 0.85
            ):
                return True, "persistent_corner_hud", evidence

        min_motion = 1 if post_ocr and startup_text_gone else 2
        broad_dynamics = outside_change >= 0.009 and edge_ratio >= 0.002
        if (frame > applied + cadence and self._verify_motion_streak >= min_motion
                and broad_dynamics and (startup_text_gone or edge_loss >= 0.24)):
            return True, "post_action_dynamics", evidence
        return True, None, evidence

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
        *,
        frame: int = 0,
        ocr_fresh: bool = True,
        ocr_source_frame: int | None = None,
        receipt: dict[str, Any] | None = None,
        cadence: int = 4,
    ) -> tuple[str, dict[str, Any], str] | None:
        """Return `(tool, params, reason)` while bootstrapping, or `None` once handed off.

        Confirmation requires 3 independent conditions:
        1. Accepted input receipt (no silent confirmation on refused/missing receipt when receipts are active).
        2. Original menu/control structure exited (ROI + pixel/edge shift, never OCR-miss on identical pixels).
        3. Positive gameplay/layout evidence (no submenu/settings/gameover/loading text on fresh post-action OCR).
        """
        if not self.active:
            return None

        ocr_age_limit = cadence * (3 if self._awaiting_verification else 2)
        ocr_fresh = bool(ocr_fresh and ocr_source_frame is not None and 0 <= frame - ocr_source_frame <= ocr_age_limit)
        merged_ocr = self._merge_multiline_ocr_boxes((ocr_boxes or []) if ocr_fresh else [])
        spec = parse_brief_clauses(controls)

        def _trace(state: str, reason: str, **evidence: Any) -> None:
            clean_ev = {
                k: (v.item() if isinstance(v, np.generic) else v)
                for k, v in evidence.items()
            }
            self.handoff_trace.append(
                {
                    "frame": int(frame),
                    "menu_gen": int(self.menu_generation),
                    "state": state,
                    "reason": reason,
                    "ocr_n": len(ocr_boxes or []),
                    "ocr_fresh": bool(ocr_fresh),
                    "ocr_src_frame": None if ocr_source_frame is None else int(ocr_source_frame),
                    "issued_frame": int(self._action_sent_frame) if self._awaiting_verification else None,
                    "applied_frame": None if self._action_applied_frame is None else int(self._action_applied_frame),
                    **clean_ev,
                }
            )

        def _clear_pending() -> None:
            self._awaiting_verification = False
            self._pre_action_frame = None
            self._pre_action_edge = None
            self._pre_action_expanded_edges = None
            self._pending_candidate = None
            self._pre_action_ocr_label = None
            self._pre_action_ocr_xy = None
            self._pre_action_ocr_tokens = frozenset()
            self._pre_action_prompt_seen = False
            self._previous_verify = None
            self._verify_pictures.clear()
            self._verify_motion_streak = 0
            self._verify_settled_streak = 0
            self._verify_growth = None
            self._verify_growth_steps = 0
            self._verify_corner_marks = None
            self._verify_corner_streak = 0
            self._verify_ocr_guard = (False, False, False)
            self._dialogue_guard = None
            self._dialogue_guard_pixels = None
            self.seen_menu_after_apply = False
            self._retained_prompt_src = None
            self._replacement_started = None
            self._replacement_ocr_src = None
            self._replacement_ocr_count = 0
            self._action_sent_frame = -1
            self._action_applied_frame = None
            self._verification_age = 0

        # 1. Loading / blank screen guard (bounded to 18 turns ~3.6s so dark menus never deadlock).
        # Exempt dark gameplay frames ONLY during active post-action verification; subsequent genuine loading
        # screens still trigger loading_guard normally!
        ocr_says_loading = bool(
            not self._awaiting_verification and merged_ocr
            and any("loading" in b.text.lower() for b in merged_ocr)
            and not any(w in " ".join(b.text.lower() for b in merged_ocr) for w in ("play", "start", "press", "begin", "enter"))
        )
        allow_pixel_blank = (not self._awaiting_verification) or self.loading_turns > 0
        is_loading = ocr_says_loading or (allow_pixel_blank and self.is_loading_or_blank(bgr_small, ocr_boxes=merged_ocr))
        if is_loading:
            self.loading_turns += 1
            self._was_loading = True
            _clear_pending()
            if self.loading_turns <= 18:
                _trace("LOADING", "loading_guard")
                return ("skip", {}, "loading_guard")
        else:
            if self._was_loading:
                self._was_loading = False
                self.loading_turns = 0
                self.menu_generation += 1
                _clear_pending()
                self.tried_keys.clear()
                self.tried_points.clear()
                self.tried_ocr_points.clear()
                self._ocr_wait_turns = 0
                self._last_menu_picture = None
                self._menu_motion.clear()
                _trace("MENU", "loading_to_menu_settle")
                return ("skip", {}, "loading_to_menu_settle")
            self.loading_turns = 0

        # 2. Verify strictly after the effective grid. Its own picture was drawn
        # before the input, even though the receipt is already present.
        if self._awaiting_verification and self._pre_action_frame is not None and self._pending_candidate is not None:
            candidate = self._pending_candidate
            self.note_receipt(frame, cadence, receipt=receipt, last_action=last_action)

            applied = self._action_applied_frame
            post_ocr = (
                applied is not None and ocr_fresh and ocr_source_frame is not None
                and applied < ocr_source_frame <= frame and frame - ocr_source_frame <= cadence * 3
                and (self._dialogue_guard is None or ocr_source_frame >= self._dialogue_guard.last_seen)
            )
            text = " ".join(box.text.lower() for box in merged_ocr if box.conf >= 0.55) if post_ocr else ""
            if TERMINAL_UI.search(text):
                self.trigger_reentry()
                _trace("MENU", "terminal_reentry")
                return ("skip", {}, "terminal_reentry")
            submenu = post_ocr and _submenu_visible(merged_ocr)
            continuing_dialogue = candidate.source.startswith("ocr_dialogue:")
            dialogue, next_button = _dialogue_controls(ocr_boxes or []) if post_ocr else (False, None)
            retained_boxes = []
            if post_ocr and candidate.tool == "press_key" and not dialogue:
                retained_boxes = [box for box in merged_ocr if self._extract_screen_key_prompts([box])]
            if post_ocr and self._pre_action_ocr_label and self._pre_action_ocr_xy:
                px_n, py_n = self._pre_action_ocr_xy
                retained_boxes.extend(
                    box for box in merged_ocr if self._fuzzy_match_score(self._pre_action_ocr_label, box.text) >= 0.65
                    and abs(box.cx - px_n) < 0.09 and abs(box.cy - py_n) < 0.09
                )
            elif post_ocr and candidate.tool == "click" and not continuing_dialogue:
                labels = spec.restart_clicks if self.reentry_mode else spec.start_clicks
                retained_boxes.extend(
                    box for box in merged_ocr
                    if any(self._fuzzy_match_score(label, box.text) >= 0.72 for label in labels)
                )

            still_on_menu = bool(retained_boxes)
            if post_ocr:
                if dialogue:
                    box = next_button
                    roi = ((box.cx-box.w/2, box.cy-box.h/2, box.cx+box.w/2, box.cy+box.h/2)
                           if box is not None else (.15, .20, .85, .85))
                    self._dialogue_guard = UIObservationGuard("dialogue", ocr_source_frame, roi, ocr_source_frame)
                    source = (bgr_small if ocr_source_frame == frame else next(
                        (image for number, image in self._verify_pictures if number == ocr_source_frame), None))
                    self._dialogue_guard_pixels = None if source is None else source.copy()
                self._verify_ocr_guard = still_on_menu, submenu, dialogue
                self.seen_menu_after_apply |= still_on_menu
                if still_on_menu and (
                    self._retained_prompt_src is None or ocr_source_frame > self._retained_prompt_src
                ):
                    self._retained_prompt_src = ocr_source_frame
                    self._replacement_ocr_src = None
                    self._replacement_ocr_count = 0
            else:
                still_on_menu, submenu, dialogue = self._verify_ocr_guard
            startup_text_gone = post_ocr and not still_on_menu and self._pre_action_prompt_seen
            structure_exit, gameplay_signal, evidence = (False, None, {})
            if applied is not None:
                structure_exit, gameplay_signal, evidence = self._verify_visual(
                    bgr_small, candidate, full_w, full_h, frame, applied, cadence,
                    post_ocr, merged_ocr, startup_text_gone,
                )
            panel_present = bool(evidence.get("dialogue_panel_geometry"))
            guard = self._dialogue_guard
            if guard is not None and not dialogue and post_ocr and ocr_source_frame > guard.last_seen:
                original = self._dialogue_guard_pixels
                local_changed = False
                if original is not None and original.shape == bgr_small.shape:
                    height, width = original.shape[:2]
                    left, top, right, bottom = guard.roi
                    region = np.s_[max(0, int(top*height)-2):min(height, int(bottom*height)+3),
                                   max(0, int(left*width)-2):min(width, int(right*width)+3)]
                    delta = cv2.absdiff(original[region], bgr_small[region])
                    local_changed = bool(delta.size and np.mean(np.max(delta, axis=2) > 16) >= .15)
                independent_exit = (structure_exit and gameplay_signal is not None
                                    and gameplay_signal != "post_action_dynamics" and not panel_present
                                    and local_changed and not still_on_menu and not submenu)
                sources = tuple(sorted(set((*guard.absent_sources, ocr_source_frame))))[-2:] if independent_exit else ()
                self._dialogue_guard = replace(guard, absent_sources=sources)
                if len(sources) >= 2:
                    self._dialogue_guard = None
                    self._dialogue_guard_pixels = None
                    evidence["dialogue_guard_superseded"] = True
            dialogue |= panel_present or self._dialogue_guard is not None
            self._verify_ocr_guard = still_on_menu, submenu, dialogue
            evidence.update(control_exit=structure_exit, gameplay_signal=gameplay_signal, menu_visible=still_on_menu,
                            centered_submenu=submenu, dialogue_continuation=dialogue,
                            seen_menu_after_apply=self.seen_menu_after_apply)
            if next_button is not None:
                evidence["dialogue_label"] = _dialogue_label(next_button.text)

            if self.seen_menu_after_apply:
                # A delayed launch can keep drawing the title after its button
                # was accepted. Two different, newer sources must independently
                # witness gameplay text after a substantial visual replacement.
                changed_share = evidence.get("outside_change", 0)
                replacement = (
                    structure_exit and changed_share >= 0.45 and evidence.get("new_edge_ratio", 0) >= 0.006
                    and changed_share > self._pre_action_bg_motion * 1.25 + 0.0015
                )
                if not replacement:
                    self._replacement_started = None
                    self._replacement_ocr_src = None
                    self._replacement_ocr_count = 0
                elif self._replacement_started is None:
                    self._replacement_started = frame
                if (
                    replacement and post_ocr and not still_on_menu and not submenu and not dialogue
                    and gameplay_signal == "new_hud_text"
                    and ocr_source_frame >= self._replacement_started
                    and ocr_source_frame > self._retained_prompt_src
                    and (self._replacement_ocr_src is None or ocr_source_frame > self._replacement_ocr_src)
                ):
                    self._replacement_ocr_src = ocr_source_frame
                    self._replacement_ocr_count += 1
                evidence["replacement_ocr_sources"] = self._replacement_ocr_count
                if self._replacement_ocr_count >= 2:
                    self.seen_menu_after_apply = False
                    evidence["retained_menu_superseded"] = True
                elif (
                    not structure_exit and frame >= applied + cadence * 2 and ocr_source_frame is not None
                    and any(self._button_still_matches(box, ocr_source_frame, frame, bgr_small)
                            for box in retained_boxes)
                ):
                    _trace("VERIFY", "original_menu_retained", **evidence)
                    _clear_pending()
                    return ("skip", {}, "original_menu_retained")
                # A real post-action prompt invalidates this attempt, but an
                # old prompt may not authorize another click in today's image.
                if self.seen_menu_after_apply:
                    if frame < applied + cadence * 5:
                        _trace("VERIFY", "recheck_original_menu", **evidence)
                        return ("skip", {}, "recheck_original_menu")
                    self.active = False
                    self.bootstrap_uncertain = True
                    _trace("UNCERTAIN", "original_menu_unresolved", **evidence)
                    _clear_pending()
                    return None

            if (dialogue and next_button is not None and not submenu and applied is not None and ocr_source_frame is not None
                    and self._button_still_matches(next_button, ocr_source_frame, frame, bgr_small)):
                page_change = evidence.get("outside_change", 0)
                new_page_words = frozenset(
                    token for box in merged_ocr
                    if box.conf >= 0.58 and _dialogue_label(box.text) not in _DIALOGUE_BUTTONS
                    for token in _ocr_tokens(box.text)
                ) - self._pre_action_ocr_tokens
                page_advanced = (page_change >= 0.003 and (
                    bool(new_page_words) or evidence.get("new_edge_ratio", 0) >= 0.0015
                ))
                can_continue = page_advanced if continuing_dialogue else structure_exit
                if can_continue and self._dialogue_steps < 6 and self.attempt_idx < 12:
                    _trace("MENU", "dialogue_continuation", **evidence)
                    self._dialogue_steps += 1
                    self.menu_generation += 1
                    self._last_menu_picture = None
                    self._menu_motion.clear()
                    _clear_pending()
                    label = _dialogue_label(next_button.text)
                    next_candidate = BootstrapCandidate(
                        "click", {
                            "x": min(full_w - 1, int(next_button.cx * full_w)),
                            "y": min(full_h - 1, int(next_button.cy * full_h)),
                        }, f"ocr_dialogue:{label}", next_button.conf,
                        (next_button.cx, next_button.cy),
                    )
                    self._arm_candidate(next_candidate, bgr_small, merged_ocr, full_w, full_h, frame)
                    return ("click", next_candidate.params, f"bootstrap:{next_candidate.source}")

            # A continuation can stay onscreen at identical coordinates across
            # pages. Require sustained layout exit before accepting its disappearance.
            dialogue_exited = not continuing_dialogue or (
                post_ocr and evidence.get("outside_change", 0) >= 0.08
                and evidence.get("control_edge_loss", 0) >= 0.32
            )
            if structure_exit and gameplay_signal is not None and not submenu and not dialogue and dialogue_exited:
                self.active = False
                self.reentry_mode = False
                self.bootstrap_uncertain = False
                _trace("CONFIRMED", "verified_handoff", **evidence)
                _clear_pending()
                return None

            self._verification_age += 1
            # Await an asynchronous usable observation after the applied grid.
            # A clear still-visible prompt allows safe retry as soon as it is fresh.
            deadline = self._action_sent_frame + cadence * 5 if applied is None else applied + cadence * 5
            reason = "verify_submenu" if submenu else "verify_dialogue" if dialogue else "verify_transition"
            if frame < deadline and self._verification_age < 9:
                _trace("VERIFY", reason, **evidence)
                return ("skip", {}, reason)

            if submenu or dialogue or continuing_dialogue or structure_exit:
                self.active = False
                self.bootstrap_uncertain = True
                _trace("UNCERTAIN", "unverified_scene_change", **evidence)
                _clear_pending()
                return None
            _clear_pending()

        self._sample_menu_motion(frame, bgr_small, cadence)
        # 2.5 Wait up to 3 turns for fresh OCR on the current menu_generation before falling back to blind contours
        needs_ocr_first = bool(spec.start_clicks or spec.start_keys or spec.wants_click_icon or self.reentry_mode)
        if needs_ocr_first and not ocr_fresh and self._ocr_wait_turns < 3:
            self._ocr_wait_turns += 1
            _trace("MENU", "wait_fresh_ocr")
            return ("skip", {}, "wait_fresh_ocr")

        # 3. Pick highest-scoring untried candidate (OCR clicks are NOT suppressed by earlier failed visual contours!)
        cands = self.build_candidates(
            controls, bgr_small, full_w, full_h, is_reentry=self.reentry_mode, ocr_boxes=merged_ocr
        )
        if (not ocr_fresh or not any(candidate.source.startswith("ocr_") for candidate in cands)) and needs_ocr_first and self._ocr_wait_turns < 3:
            self._ocr_wait_turns += 1
            _trace("MENU", "wait_fresh_ocr")
            return ("skip", {}, "wait_fresh_ocr")
        chosen: BootstrapCandidate | None = None
        for cand in cands:
            if cand.tool == "click":
                cx, cy = int(cand.params["x"]), int(cand.params["y"])
                if cand.source.startswith("ocr_"):
                    if any(abs(cx - px) < full_w * 0.03 and abs(cy - py) < full_h * 0.03 for px, py in self.tried_ocr_points):
                        continue
                    self.tried_ocr_points.append((cx, cy))
                else:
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
                _trace("UNCERTAIN", "bootstrap_exhausted_handoff")
                return None
            _trace("MENU", "bootstrap_candidates_exhausted")
            return ("skip", {}, "bootstrap_candidates_exhausted")

        self._arm_candidate(chosen, bgr_small, merged_ocr, full_w, full_h, int(frame))
        _trace("MENU", f"bootstrap:{chosen.source}")
        return (chosen.tool, chosen.params, f"bootstrap:{chosen.source}")
