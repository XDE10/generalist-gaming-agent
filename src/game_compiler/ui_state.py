"""Track blocking canvas UI and propose bounded, feedback-driven escape actions."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection
from dataclasses import dataclass
from hashlib import blake2s
from itertools import islice
import re
from time import perf_counter
from typing import Literal

import numpy as np

from .contracts import ActionProposal
try:
    from ..ui_bootstrap import UIObservationGuard, tokenize_key_prompts
except ImportError:  # submission supports direct src imports
    from ui_bootstrap import UIObservationGuard, tokenize_key_prompts

try:
    import cv2 as _CV2
except ImportError:
    _CV2 = None


UIStateKind = Literal[
    "gameplay", "title_or_menu", "modal_dialog", "upgrade_choice", "game_over_overlay", "unknown",
]


@dataclass(frozen=True)
class UIButtonCandidate:
    """A ranked rectangle with both frame and resolution-independent coordinates."""

    candidate_id: str
    bbox: tuple[int, int, int, int]
    center_xy: tuple[float, float]
    norm_xy: tuple[float, float]
    kind: str
    score: float


@dataclass(frozen=True)
class UIStateSnapshot:
    """Immutable UI evidence from one observation."""

    frame: int
    state: UIStateKind
    confidence: float
    is_blocking_ui: bool
    static_streak: int
    dimmed_border_ratio: float
    card_count: int
    candidates: tuple[UIButtonCandidate, ...]
    screen_hash: str
    elapsed_ms: float
    resume_keys: tuple[str, ...] = ()
    guard: UIObservationGuard | None = None


@dataclass(frozen=True)
class _Rect:
    left: int
    top: int
    right: int
    bottom: int
    quality: float

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def center(self) -> tuple[float, float]:
        return ((self.left + self.right) / 2, (self.top + self.bottom) / 2)


@dataclass(frozen=True)
class _Screen:
    field: np.ndarray
    fingerprint: str
    border: np.ndarray
    dim_ratio: float


@dataclass(frozen=True)
class _Escape:
    action_id: str
    key: str | None = None
    point: tuple[float, float] | None = None


@dataclass(frozen=True)
class _Pending:
    screen_hash: str
    screen: _Screen
    layout: frozenset[str]
    escape: _Escape
    evidence: str


_STANDARD_KEYS = ("Space", "Enter", "Escape")
_RETRY_AFTER = 120
_MAX_CANDIDATES = 12
_FALLBACK_POINTS = ((0.50, 0.62), (0.50, 0.50))
_MAX_SCREEN_ATTEMPTS = _MAX_CANDIDATES + len(_STANDARD_KEYS) + len(_FALLBACK_POINTS)
_BORDER = np.ones((12, 20), dtype=bool)
_BORDER[2:-2, 3:-3] = False
_CENTER = np.s_[3:9, 6:14]


def _line_runs(edges: np.ndarray, minimum: int) -> np.ndarray:
    """Find long axis-aligned edge segments, bridging single-pixel holes."""
    bridged = edges.copy(order="C")
    bridged[:, 1:-1] |= edges[:, :-2] & edges[:, 2:]
    stride = edges.shape[1] + 1
    transitions = np.empty((edges.shape[0], stride), dtype=bool)
    transitions[:, 0], transitions[:, -1] = bridged[:, 0], bridged[:, -1]
    np.not_equal(bridged[:, 1:], bridged[:, :-1], out=transitions[:, 1:-1])
    ends = np.flatnonzero(transitions)
    starts, stops = ends[::2], ends[1::2]
    lengths = stops - starts
    selected = np.flatnonzero(lengths >= minimum)
    if selected.size > 64:
        selected = selected[np.argsort(-lengths[selected], kind="stable")[:64]]
    rows, left = np.divmod(starts[selected], stride)
    return np.column_stack((rows + 1, left, left + lengths[selected]))


def _rectangles(gray: np.ndarray) -> tuple[_Rect, ...]:
    """Join matching horizontal runs with independently supported vertical sides."""
    h, w = gray.shape
    if h < 6 or w < 8:
        return ()
    across_rows = gray[1:] - gray[:-1]
    across_cols = gray[:, 1:] - gray[:, :-1]
    np.abs(across_rows, out=across_rows)
    np.abs(across_cols, out=across_cols)
    horizontal = _line_runs(across_rows >= 18, max(7, w // 18))
    vertical = _line_runs((across_cols >= 18).T, max(5, h // 32))
    if len(horizontal) < 2 or len(vertical) < 2:
        return ()

    y, starts, stops = horizontal.T
    separation = y[None, :] - y[:, None]
    tolerance = 2 + np.minimum((stops - starts)[:, None], stops - starts) // 12
    top, bottom = np.nonzero(
        (separation >= max(5, h // 32)) & (separation <= h * 0.84)
        & (np.abs(starts[:, None] - starts) <= tolerance)
        & (np.abs(stops[:, None] - stops) <= tolerance)
    )
    if not top.size:
        return ()

    y1, y2 = y[top], y[bottom]
    x1 = (starts[top] + starts[bottom]) // 2
    x2 = (stops[top] + stops[bottom] + 1) // 2
    heights = y2 - y1
    vx, va, vb = vertical.T
    y_tolerance = np.maximum(3, heights[:, None] // 10)
    support = (
        (np.abs(va - y1[:, None]) <= y_tolerance)
        & (np.abs(vb - y2[:, None]) <= y_tolerance)
    )
    x_tolerance = max(2, w // 120)
    left = (support & (np.abs(vx - x1[:, None]) <= x_tolerance)).any(axis=1)
    right = (support & (np.abs(vx - x2[:, None]) <= x_tolerance)).any(axis=1)
    accepted = np.flatnonzero(left & right & (x2 - x1 <= 0.92 * w))
    if not accepted.size:
        return ()

    # Prefer the outer edge of a frame and merge its nearly coincident inner edges.
    areas = (x2 - x1) * heights
    ordered = accepted[np.argsort(-areas[accepted], kind="stable")[:96]]
    found: list[_Rect] = []
    for idx in ordered:
        a, b, c, d = int(x1[idx]), int(y1[idx]), int(x2[idx]), int(y2[idx])
        if any(
            max(abs(a - rect.left), abs(c - rect.right)) <= max(3, rect.width // 11)
            and max(abs(b - rect.top), abs(d - rect.bottom)) <= max(3, rect.height // 11)
            for rect in found
        ):
            continue
        alignment = abs(int(starts[top[idx]] - starts[bottom[idx]])) + abs(int(stops[top[idx]] - stops[bottom[idx]]))
        found.append(_Rect(a, b, c, d, 1.0 - min(0.35, alignment / max(1, c - a))))
        if len(found) == 32:
            break
    return tuple(found)


def _choice_group(rectangles: tuple[_Rect, ...], h: int, w: int) -> tuple[_Rect, ...]:
    cards = [
        r for r in rectangles
        if 0.12 * w <= r.width <= 0.39 * w and 0.19 * h <= r.height <= 0.68 * h
        and 0.32 <= r.width / r.height <= 2.35
    ]
    best: tuple[_Rect, ...] = ()
    for card in cards:
        peers = [
            r for r in cards
            if abs(r.width - card.width) <= 0.20 * card.width
            and abs(r.height - card.height) <= 0.20 * card.height
        ]
        row = sorted((r for r in peers if abs(r.center[1] - card.center[1]) <= 0.13 * card.height),
                     key=lambda r: r.left)
        if 2 <= len(row) <= 4:
            gaps = [b.left - a.right for a, b in zip(row, row[1:])]
            if min(gaps) >= max(2, 0.025 * card.width) and max(gaps) - min(gaps) <= 0.28 * card.width:
                if (abs((row[0].left + row[-1].right) / 2 - w / 2) <= 0.12 * w
                        and 0.29 * h <= card.center[1] <= 0.75 * h and len(row) > len(best)):
                    best = tuple(row)
        if len(peers) == 4 and len(best) < 4:
            upper = sorted(sorted(peers, key=lambda r: r.top)[:2], key=lambda r: r.left)
            lower = sorted(sorted(peers, key=lambda r: r.top)[2:], key=lambda r: r.left)
            if (
                abs(upper[0].top - upper[1].top) <= 0.13 * card.height
                and abs(lower[0].top - lower[1].top) <= 0.13 * card.height
                and all(abs(a.left - b.left) <= 0.13 * card.width and b.top > a.bottom
                        for a, b in zip(upper, lower))
                and upper[1].left > upper[0].right and lower[1].left > lower[0].right
                and abs((upper[0].left + upper[1].right) / 2 - w / 2) <= 0.12 * w
                and abs((upper[0].top + lower[0].bottom) / 2 - h / 2) <= 0.18 * h
            ):
                best = (*upper, *lower)
    return best


def _controls(
    rectangles: tuple[_Rect, ...], h: int, w: int,
) -> tuple[_Rect | None, list[tuple[_Rect, str, float]]]:
    panel = next((r for r in rectangles if (
        0.27 * w <= r.width <= 0.86 * w and 0.23 * h <= r.height <= 0.79 * h
        and abs(r.center[0] - w / 2) <= 0.21 * w and 0.26 * h <= r.center[1] <= 0.78 * h
    )), None)
    controls: list[tuple[_Rect, str, float]] = []
    for rect in rectangles:
        if rect == panel:
            continue
        x, y = rect.center
        if panel is not None and (
            0.024 * w <= rect.width <= 0.13 * w and 0.50 <= rect.width / rect.height <= 1.8
            and panel.right - 0.27 * panel.width <= x <= panel.right + 0.03 * w
            and panel.top - 0.03 * h <= y <= panel.top + 0.27 * panel.height
        ):
            controls.append((rect, "close_icon", 0.83 * rect.quality))
        elif (
            0.055 * w <= rect.width <= 0.57 * w and 0.035 * h <= rect.height <= 0.27 * h
            and rect.width >= 1.4 * rect.height and abs(x - w / 2) <= 0.27 * w
            and 0.30 * h <= y <= 0.89 * h
        ):
            inside = panel is not None and (
                panel.left <= rect.left < rect.right <= panel.right
                and panel.top <= rect.top < rect.bottom <= panel.bottom
            )
            lower = inside and y >= panel.top + 0.56 * panel.height
            horizontal_fit = 1 - abs(x / w - 0.5) / 0.27
            vertical_fit = 1 - abs(y / h - 0.64) / 0.35
            score = 0.64 + 0.09 * horizontal_fit + 0.09 * vertical_fit + 0.14 * lower
            controls.append((rect, "dialog_confirm" if lower else "primary_button", score * rect.quality))
    if not controls and panel is not None:
        controls.append((panel, "center_canvas", 0.48 * panel.quality))
    return panel, controls


def _covers_fallback(candidate: UIButtonCandidate, x: int, y: int) -> bool:
    if candidate.kind == "center_canvas":
        cx, cy = candidate.center_xy
        return abs(cx - x) <= 1 and abs(cy - y) <= 1
    left, top, width, height = candidate.bbox
    return left <= x < left + width and top <= y < top + height


class UIStateTracker:
    """Classify canvas UI and remember escape attempts within a single game.

    Feed one observation per frame. An escape proposal is attributed to the next
    observation by default. Pass ``action_taken`` when replacing it with another
    action, or identify it by its tool, key, action ID, or evidence string.
    """

    def __init__(
        self, *, downsample_hw: tuple[int, int] = (180, 320), max_history: int = 256,
        max_tried_entries: int = 512,
    ) -> None:
        if min(*downsample_hw, max_history, max_tried_entries) < 1:
            raise ValueError("UI tracker dimensions and limits must be positive")
        self._downsample_hw = (min(180, downsample_hw[0]), min(320, downsample_hw[1]))
        self._max_history = max_history
        self._max_tried = max_tried_entries
        self.on_new_game()

    def on_new_game(self) -> None:
        """Clear all visual and escape history, including verified hints."""
        self._working_hints: OrderedDict[str, _Escape] = OrderedDict()
        self.on_restart()

    def on_restart(self) -> None:
        """Clear episode observations and cooldowns while retaining verified hints."""
        self._tried: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._history: OrderedDict[str, tuple[_Screen, frozenset[str]]] = OrderedDict()
        self._current_evictions: OrderedDict[str, int] = OrderedDict()
        self._pending: _Pending | None = None
        self._last_snapshot: UIStateSnapshot | None = None
        self._gray: np.ndarray | None = None
        self._screen: _Screen | None = None
        self._rects: tuple[_Rect, ...] = ()
        self._play_border: np.ndarray | None = None
        self._viewport: tuple[int, int] = (0, 0)
        self._static_streak = self._motion_streak = self._tick = 0
        self._gameplay_seen = False
        self._choice_seen = False
        self._choice_streak = 0
        self._ocr_guard: UIObservationGuard | None = None
        self._source_pictures: OrderedDict[int, np.ndarray] = OrderedDict()

    def observe(
        self, frame: int, image: np.ndarray, *, action_taken: str | None = None,
        score_changed: bool = False, reward_event: bool = False, hero_moved: bool = False,
        ocr_targets: tuple = (), allow_title: bool = True,
    ) -> UIStateSnapshot:
        """Observe uint8 grayscale or RGB/BGR canvas pixels and progress signals."""
        start = perf_counter()
        if self._last_snapshot is not None and frame <= self._last_snapshot.frame:
            return self._last_snapshot
        gray = self._grayscale(image)
        h, w = gray.shape
        self._viewport = image.shape[:2]
        self._tick += 1
        previous = self._gray
        comparable = previous is not None and gray.shape == previous.shape
        same = comparable and np.array_equal(gray, previous)
        if same:
            gray = previous
        low_motion = same
        strong_motion = False
        if comparable and not same:
            delta = np.abs(gray[::2, ::2] - previous[::2, ::2])
            energy = float(delta.mean())
            changed = float(np.mean(delta >= 15))
            low_motion = energy <= 3.0 and changed <= 0.10
            strong_motion = energy >= 5.0 and changed >= 0.14
        self._static_streak = self._static_streak + 1 if low_motion else 0

        screen = self._screen if same and self._screen is not None else self._describe(gray)
        rects = self._rects if same else _rectangles(gray)
        choices = _choice_group(rects, h, w) if rects else ()
        panel, controls = _controls(rects, h, w)
        dimming = self._dimmed(screen)
        progress = score_changed or reward_event or hero_moved
        visible_ocr = []
        for target in ocr_targets[:48]:
            source = getattr(target, "source_frame", None)
            if (type(source) is not int or not 0 <= frame-source <= 8 or target.conf < .8
                    or getattr(target, "expires_at_frame", frame) < frame):
                continue
            if source != frame:
                old = self._source_pictures.get(source)
                if old is None or old.shape != gray.shape:
                    continue
                left, right = max(0, int((target.cx-target.w/2)*w)-2), min(w, int((target.cx+target.w/2)*w)+3)
                top, bottom = max(0, int((target.cy-target.h/2)*h)-2), min(h, int((target.cy+target.h/2)*h)+3)
                delta = np.abs(gray[top:bottom, left:right] - old[top:bottom, left:right])
                if not delta.size or np.mean(delta >= 16) > .08:
                    continue
            visible_ocr.append(target)
        text = " ".join(target.label for target in visible_ocr)
        resume_keys = tokenize_key_prompts(text) if re.search(r"\b(?:resume|unpause|continue)\b", text, re.I) else ()
        pause_visible = bool(re.search(r"\bpaused\b", text, re.I) and resume_keys and not progress)
        explicit_choice = bool(re.search(r"\b(?:choose|select|pick)\s+(?:one|1|an?\s+upgrade)\b", text, re.I))
        if pause_visible:
            source = max(target.source_frame for target in visible_ocr)
            roi = (min(target.cx-target.w/2 for target in visible_ocr),
                   min(target.cy-target.h/2 for target in visible_ocr),
                   max(target.cx+target.w/2 for target in visible_ocr),
                   max(target.cy+target.h/2 for target in visible_ocr))
            self._ocr_guard = UIObservationGuard("pause", source, roi, frame, resume_keys)
        elif self._ocr_guard is not None:
            guard = self._ocr_guard
            old = self._source_pictures.get(guard.source_frame)
            left, top, right, bottom = guard.roi
            region = np.s_[max(0, int(top*h)-2):min(h, int(bottom*h)+3),
                           max(0, int(left*w)-2):min(w, int(right*w)+3)]
            retained = (old is not None and old.shape == gray.shape
                        and np.mean(np.abs(gray[region]-old[region]) >= 16) <= .08)
            if not progress and retained and frame-guard.last_seen <= 8:
                pause_visible, resume_keys = True, guard.keys
            else:
                self._ocr_guard = None
        if not choices or progress:
            self._choice_streak = 0
        elif self._gameplay_seen and strong_motion:
            self._choice_streak = 0 if self._choice_seen else 1
        elif low_motion and self._choice_streak:
            self._choice_streak += 1

        state: UIStateKind = "unknown"
        confidence = 0.25
        blocking = False
        ranked = controls
        if pause_visible:
            state, confidence, blocking, ranked = "modal_dialog", .95, True, []
        elif not progress and choices and (
            (self._gameplay_seen and (dimming >= 0.62 or explicit_choice))
            or (not self._gameplay_seen and low_motion
                and (explicit_choice or (allow_title and screen.dim_ratio >= 0.38)))
        ):
            state, confidence, blocking = "upgrade_choice", 0.92, True
            ranked = [(r, "upgrade_card", 0.82 + 0.13 * r.quality - 0.13 * abs(r.center[0] / w - 0.5))
                      for r in choices]
        elif not progress and self._gameplay_seen and dimming >= 0.62 and (panel or (low_motion and controls)):
            terminal = self._static_streak >= 12 and not any(kind == "close_icon" for _, kind, _ in controls)
            state = "game_over_overlay" if terminal else "modal_dialog"
            confidence, blocking = (0.87 if terminal else 0.90), True
        elif (allow_title and not progress and not self._gameplay_seen and low_motion and controls
              and not choices and len(rects) < 6 and any(
            (kind == "center_canvas" and screen.dim_ratio >= 0.38)
            or (kind in ("primary_button", "dialog_confirm") and abs(rect.center[0] / w - 0.5) <= 0.17)
            for rect, kind, _ in controls
        )):
            state, confidence, blocking = "title_or_menu", 0.86, True

        self._motion_streak = self._motion_streak + 1 if strong_motion and not blocking else 0
        live = progress or self._motion_streak >= 3
        if not blocking and (live or self._gameplay_seen):
            self._gameplay_seen = True
            state, confidence = "gameplay", 0.98 if progress else (0.86 if live else 0.72)
            if dimming < 0.62 or (live and not (choices or panel or controls)):
                self._play_border = screen.border

        candidates = self._candidates(ranked, gray.shape) if blocking else ()
        layout = frozenset(candidate.candidate_id for candidate in candidates)
        screen_hash = self._screen_hash(screen, layout) if blocking else screen.fingerprint
        self._feedback(screen, layout, state, live, action_taken)
        if not blocking or self._last_snapshot is None or screen_hash != self._last_snapshot.screen_hash:
            self._current_evictions.clear()
        self._gray, self._screen, self._rects = gray, screen, rects
        self._choice_seen = bool(choices)
        snapshot = UIStateSnapshot(
            frame, state, confidence, blocking, self._static_streak,
            max(screen.dim_ratio, dimming), len(choices) or len(controls), candidates, screen_hash,
            (perf_counter() - start) * 1000,
            resume_keys if pause_visible else (), self._ocr_guard,
        )
        self._last_snapshot = snapshot
        # _grayscale owns this buffer, and the tracker only reads it after publication.
        self._source_pictures[frame] = gray
        if len(self._source_pictures) > 8:
            self._source_pictures.popitem(last=False)
        return snapshot

    def _grayscale(self, image: np.ndarray) -> np.ndarray:
        if image.dtype != np.uint8 or (
            image.ndim != 2 and (image.ndim != 3 or image.shape[2] not in (3, 4))
        ) or not all(image.shape[:2]):
            raise ValueError("Expected a non-empty uint8 grayscale, RGB/BGR, or RGBA/BGRA image")
        h, w = image.shape[:2]
        max_h, max_w = self._downsample_hw
        scale = min(1.0, max_h / h, max_w / w)
        if scale < 1.0:
            dh, dw = max(1, round(h * scale)), max(1, round(w * scale))
            if h % dh == 0 and w % dw == 0:
                image = image[::h // dh, ::w // dw]
            elif _CV2 is not None:
                image = _CV2.resize(image, (dw, dh), interpolation=_CV2.INTER_NEAREST)
            else:
                image = image[(np.arange(dh) * h // dh)[:, None], np.arange(dw) * w // dw]
        if image.ndim == 2:
            return image.astype(np.int16)
        # The two outer channels have equal weights so RGB and BGR agree.
        gray = image[..., 1].astype(np.int16)
        gray *= 2
        gray += image[..., 0]
        gray += image[..., 2]
        gray >>= 2
        return gray

    @staticmethod
    def _describe(gray: np.ndarray) -> _Screen:
        h, w = gray.shape
        rows = (2 * np.arange(36) + 1) * h // 72
        cols = (2 * np.arange(60) + 1) * w // 120
        field = gray[rows[:, None], cols].reshape(12, 3, 20, 3).mean(axis=(1, 3), dtype=np.float32)
        fingerprint = blake2s((field / 16).astype(np.uint8).tobytes(), digest_size=8).hexdigest()
        border = field[_BORDER]
        center = float(field[_CENTER].mean())
        ratio = max(0.0, 1.0 - float(border.mean()) / max(1.0, center)) if center >= 12 else 0.0
        return _Screen(field, fingerprint, border, ratio)

    def _dimmed(self, screen: _Screen) -> float:
        if self._play_border is None:
            return 0.0
        drop = self._play_border - screen.border
        if float(drop.mean()) < 5:
            return 0.0
        return float(np.mean((drop >= 5) & (drop >= self._play_border * 0.22)))

    def _candidates(
        self, ranked: list[tuple[_Rect, str, float]], shape: tuple[int, int],
    ) -> tuple[UIButtonCandidate, ...]:
        h, w = shape
        ph, pw = self._viewport
        candidates: dict[str, UIButtonCandidate] = {}
        for rect, kind, score in sorted(ranked, key=lambda item: (-item[2], item[0].top, item[0].left)):
            x, y = rect.center
            norm = (x / w, y / h)
            key = f"btn_{round(norm[0] * 32)}_{round(norm[1] * 32)}_{round(rect.width / w * 32)}x{round(rect.height / h * 32)}"
            if key in candidates:
                continue
            left, top = rect.left * pw // w, rect.top * ph // h
            right, bottom = (rect.right * pw + w - 1) // w, (rect.bottom * ph + h - 1) // h
            candidates[key] = UIButtonCandidate(
                key, (left, top, right - left, bottom - top), (norm[0] * pw, norm[1] * ph), norm, kind, score,
            )
            if len(candidates) == _MAX_CANDIDATES:
                break
        return tuple(candidates.values())

    def _screen_hash(self, screen: _Screen, layout: frozenset[str]) -> str:
        fingerprint = screen.fingerprint
        if fingerprint not in self._history:
            for key in islice(reversed(self._history), 8):
                anchor, known_layout = self._history[key]
                if layout == known_layout:
                    delta = np.abs(screen.field - anchor.field)
                    if float(delta.mean()) <= 5 and float(np.mean(delta >= 20)) <= 0.08:
                        fingerprint = key
                        break
        self._history.setdefault(fingerprint, (screen, layout))
        self._history.move_to_end(fingerprint)
        if len(self._history) > self._max_history:
            self._history.popitem(last=False)
        return fingerprint

    def _feedback(
        self, screen: _Screen, layout: frozenset[str], state: UIStateKind, live: bool, action_taken: str | None,
    ) -> None:
        pending = self._pending
        self._pending = None
        if pending is None:
            return
        escape = pending.escape
        tool = "key_press" if escape.key else "mouse_click"
        if action_taken is not None and action_taken.casefold() not in {
            tool, (escape.key or "").casefold(), escape.action_id, pending.evidence,
        }:
            self._tried.pop((pending.screen_hash, escape.action_id), None)
            return

        delta = np.abs(screen.field - pending.screen.field)
        mean_delta = float(delta.mean())
        substantial_change = mean_delta >= 10 and float(np.mean(delta >= 18)) >= 0.20
        displaced_ui = layout != pending.layout or state == "gameplay"
        if (state == "gameplay" and live) or (substantial_change and (displaced_ui or mean_delta >= 23)):
            self._working_hints[pending.screen_hash] = escape
            self._working_hints.move_to_end(pending.screen_hash)
            if len(self._working_hints) > 64:
                self._working_hints.popitem(last=False)
        elif self._working_hints.get(pending.screen_hash) == escape:
            del self._working_hints[pending.screen_hash]

    def propose_escape(
        self, snapshot: UIStateSnapshot, *, allowed_keys: Collection[str] | None = None,
    ) -> ActionProposal | None:
        """Offer one escape from the latest blocking observation, in priority order."""
        if snapshot is not self._last_snapshot or not snapshot.is_blocking_ui or self._pending is not None:
            return None
        allowed = None if allowed_keys is None else {key.casefold() for key in allowed_keys}
        keys = tuple(key for key in dict.fromkeys((*snapshot.resume_keys, *_STANDARD_KEYS))
                     if allowed is None or key.casefold() in allowed)
        hint = self._working_hints.get(snapshot.screen_hash)
        actions: list[_Escape] = []
        actions.extend(_Escape(f"key_{key.casefold()}", key=key) for key in snapshot.resume_keys if key in keys)
        if hint is not None and (hint.key is None or hint.key in keys):
            fallback = hint.point if hint.action_id.startswith("center_") else None
            point = next((c.norm_xy for c in snapshot.candidates if c.candidate_id == hint.action_id), fallback)
            if hint.key is not None or point is not None:
                actions.append(_Escape(hint.action_id, hint.key, point))
        actions.extend(_Escape(c.candidate_id, point=c.norm_xy) for c in snapshot.candidates)
        actions.extend(_Escape(f"key_{key.casefold()}", key=key) for key in keys)
        h, w = self._viewport
        for x, y in _FALLBACK_POINTS:
            if all(not _covers_fallback(c, int(x * w), int(y * h)) for c in snapshot.candidates):
                actions.append(_Escape(f"center_{round(y * 100)}", point=(x, y)))

        for escape in actions:
            attempt = (snapshot.screen_hash, escape.action_id)
            last_attempt = self._tried.get(attempt, self._current_evictions.get(escape.action_id, -_RETRY_AFTER))
            if self._tick - last_attempt < _RETRY_AFTER:
                continue
            self._tried[attempt] = self._tick
            self._tried.move_to_end(attempt)
            if len(self._tried) > self._max_tried:
                (evicted_screen, evicted_action), evicted_tick = self._tried.popitem(last=False)
                # A small global cache must still let the current screen finish escalating.
                if evicted_screen == snapshot.screen_hash and self._tick - evicted_tick < _RETRY_AFTER:
                    self._current_evictions[evicted_action] = evicted_tick
                    self._current_evictions.move_to_end(evicted_action)
                    if len(self._current_evictions) > _MAX_SCREEN_ATTEMPTS:
                        self._current_evictions.popitem(last=False)
            evidence = f"ui_state:{snapshot.state}:{escape.action_id}"
            assert self._screen is not None
            self._pending = _Pending(snapshot.screen_hash, self._screen,
                                     frozenset(c.candidate_id for c in snapshot.candidates), escape, evidence)
            if escape.key is not None:
                return ActionProposal("key_press", {"key": escape.key}, 1, evidence, "ui_escape")
            assert escape.point is not None
            x, y = escape.point
            return ActionProposal("mouse_click", {"x": min(w - 1, int(x * w)), "y": min(h - 1, int(y * h)),
                                                   "button": "left"}, 1, evidence, "ui_escape")
        return None
