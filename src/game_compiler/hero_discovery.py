"""Discover controls and their actor from receipt-aligned pixel transitions."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from math import ceil, floor, hypot, isfinite
from typing import TYPE_CHECKING
from zlib import crc32

import numpy as np

if TYPE_CHECKING:
    from .contracts import FrameStamp

try:
    import cv2
except ImportError:  # The NumPy path implements the same image operations.
    cv2 = None


_GRID_H, _GRID_W = 18, 32
_MARGIN = 14
_MIN_PIXELS = 6
_MAX_KEYS = 32
_MAX_CANDIDATES = 4
_MAX_LOCAL_CANDIDATES = 8
_TRIAL_WINDOW = 120


@dataclass(frozen=True)
class DiscoveredHero:
    cx: float
    cy: float
    w: float
    h: float
    confidence: float
    evidence_trials: int
    source_frame: int
    episode_epoch: int
    scene_epoch: int


@dataclass(frozen=True)
class DiscoveredControl:
    role: str
    key: str
    dx_norm: float
    dy_norm: float
    confidence: float
    trials: int
    verified_frame: int
    samples: tuple[float, ...] = ()


@dataclass(frozen=True)
class _Trial:
    role: str
    cx: float
    cy: float
    w: float
    h: float
    dx: float
    dy: float
    cell: tuple[int, int]
    frame: int
    count: int = 1
    samples: tuple[float, ...] = ()


def _gray(frame: np.ndarray) -> np.ndarray:
    if frame.dtype != np.uint8:
        raise ValueError("expected a uint8 image")
    if frame.ndim == 2:
        return frame
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("expected a grayscale or BGR image")
    if cv2 is not None:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blue, green, red = frame.transpose(2, 0, 1)
    luminance = (np.multiply(blue, 29, dtype=np.uint16)
                 + np.multiply(green, 150, dtype=np.uint16)
                 + np.multiply(red, 77, dtype=np.uint16))
    return ((luminance + 128) >> 8).astype(np.uint8)


def _align(
    before: np.ndarray, after: np.ndarray, dx: float, dy: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Translate before into after's coordinates and exclude newly exposed borders."""
    height, width = after.shape
    x0, y0 = max(0, ceil(dx)), max(0, ceil(dy))
    x1, y1 = min(width, floor(width - 1 + dx) + 1), min(height, floor(height - 1 + dy) + 1)
    current = after[y0:y1, x0:x1]
    if dx == int(dx) and dy == int(dy):
        x, y = int(x0 - dx), int(y0 - dy)
        previous = before[y:y + (y1 - y0), x:x + (x1 - x0)]
    elif cv2 is not None:
        matrix = np.array([[1, 0, dx - x0], [0, 1, dy - y0]], dtype=np.float32)
        previous = cv2.warpAffine(before, matrix, (x1 - x0, y1 - y0))
    else:
        x, y = floor(x0 - dx), floor(y0 - dy)
        fx, fy = x0 - dx - x, y0 - dy - y
        rows, cols = current.shape
        previous = before[y:y + rows + bool(fy), x:x + cols + bool(fx)].astype(np.float32)
        if fx:
            previous = previous[:, :-1] * (1 - fx) + previous[:, 1:] * fx
        if fy:
            previous = previous[:-1] * (1 - fy) + previous[1:] * fy
        previous = np.rint(previous).astype(np.uint8)
    return previous, current, x0, y0


def _motion(
    previous: np.ndarray, current: np.ndarray,
) -> tuple[str, float, float, int, int, float, float] | None:
    """Measure a translation between two masks of like foreground appearance."""
    sy, sx = np.nonzero(previous)
    ty, tx = np.nonzero(current)
    if min(sx.size, tx.size) < _MIN_PIXELS or min(sx.size, tx.size) < .6 * max(sx.size, tx.size):
        return None
    cx, cy = float(tx.mean()), float(ty.mean())
    # Shared pixels cancel for equal mass. The displacement points from the
    # disappearing lobe to the appearing lobe and keeps the full patch's scale.
    dx, dy = cx - float(sx.mean()), cy - float(sy.mean())
    if abs(dx) >= 1.0 and abs(dx) >= 1.35 * abs(dy):
        role = "move_right" if dx > 0 else "move_left"
    elif abs(dy) >= 1.0 and abs(dy) >= 1.35 * abs(dx):
        role = "move_down" if dy > 0 else "move_up"
    else:
        return None
    aligned, observed, _, _ = _align(previous, current, round(dx), round(dy))
    if np.count_nonzero(aligned & observed) < .63 * max(sx.size, tx.size):
        return None
    w, h = int(tx.max() - tx.min() + 1), int(ty.max() - ty.min() + 1)
    return role, cx, cy, w, h, dx, dy


class ActionHeroDiscoverer:
    """Verify spatially consistent effects from independent single-key receipts.

    Supply grayscale or BGR uint8 images of matching dimensions. The stamp
    describes the after picture. Background displacement describes where old
    background pixels moved, as a fraction of the image width and height.
    The caller owns receipt validation and supplies only confirmed single-key
    trials or confirmed neutral intervals. Use the reuse/cut flags from the
    picture source. BGR comparisons use luminance. A one-sided button effect
    requires a verified movement actor and an observed neutral interval.
    The hero is the last verified observation in this generation.
    """

    def __init__(self, *, fine_grid: bool | None = None) -> None:
        # The handoff's refinement stays enabled by default. Frozen ablations
        # can reproduce the prior detector without changing receipt gates.
        self.fine_grid = os.environ.get("GGC_HERO_FINE_GRID", "1") == "1" if fine_grid is None else fine_grid
        if type(self.fine_grid) is not bool:
            raise ValueError("fine_grid must be a bool")
        self.on_new_game()

    @property
    def hero(self) -> DiscoveredHero | None:
        return self._hero if self._hero_visible else None

    @property
    def controls(self) -> dict[str, DiscoveredControl]:
        return dict(self._controls)

    def on_restart(self) -> None:
        """Drop position, baselines, and control verification from the old run."""
        self._stamp: FrameStamp | None = None
        self._hero: DiscoveredHero | None = None
        self._hero_visible = False
        self._controls: dict[str, DiscoveredControl] = {}
        self._trials: dict[str, list[_Trial]] = {}
        self._last_pair: tuple[int, int] | None = None
        self._floor: np.ndarray | None = None
        self._baseline: np.ndarray | None = None
        self._rows: np.ndarray | None = None
        self._cols: np.ndarray | None = None
        self._cell_h = self._cell_w = 0
        self._neutral_seen = False
        self.last_trial_frame: int | None = None
        self.last_effect_type = "unknown"
        self.last_candidate_count = 0

    def on_new_game(self) -> None:
        self.on_restart()

    def observe_transition(
        self, frame_before: np.ndarray, frame_after: np.ndarray, *, key: str | None,
        bg_dx_norm: float = 0.0, bg_dy_norm: float = 0.0, stamp: FrameStamp,
        is_neutral: bool = False, reused_picture: bool = False, scene_cut: bool = False,
    ) -> DiscoveredHero | None:
        generation = stamp.episode_epoch, stamp.scene_epoch
        if self._stamp is not None:
            previous = self._stamp.episode_epoch, self._stamp.scene_epoch
            if generation < previous or (generation == previous and stamp.frame <= self._stamp.frame):
                return None
            if generation != previous:
                self.on_restart()
                self._stamp = stamp
        if scene_cut:
            self.on_restart()
            self._stamp = stamp
            return None
        if reused_picture or (is_neutral and key is not None) or (not is_neutral and not key):
            return None
        if not (isfinite(bg_dx_norm) and isfinite(bg_dy_norm)) or max(abs(bg_dx_norm), abs(bg_dy_norm)) > .5:
            return None

        before, after = _gray(frame_before), _gray(frame_after)
        if before.shape != after.shape or min(after.shape) < 8:
            return None
        height, width = after.shape
        if self._floor is None or self._floor.shape != after.shape:
            self.on_restart()
            self._init_grid(height, width)
        self._stamp = stamp
        pair = crc32(np.ascontiguousarray(before)), crc32(np.ascontiguousarray(after))
        if pair[0] == pair[1] and not is_neutral:
            return self.hero
        if self._last_pair is not None and not is_neutral and (
            pair == self._last_pair or (not is_neutral and pair[1] == self._last_pair[1])
        ):
            return None
        self._last_pair = pair
        if is_neutral:
            self._neutral_seen = True
        if pair[0] == pair[1]:
            if is_neutral and self._hero is not None and self._hero_visible:
                self._hero = replace(self._hero, source_frame=stamp.frame)
            return self.hero

        previous, current, x0, y0 = _align(before, after, bg_dx_norm * width, bg_dy_norm * height)
        diff = (cv2.absdiff(previous, current) if cv2 is not None
                else np.abs(np.subtract(previous, current, dtype=np.int16)))
        rows, cols = diff.shape
        if is_neutral:
            self._update_baseline(diff, x0, y0)
            # Keep an identity only when its local patch remains visible. This
            # renews geometry, never the control's last verified-effect frame.
            if self._hero is not None:
                x = round((self._hero.cx + bg_dx_norm) * width) - x0
                y = round((self._hero.cy + bg_dy_norm) * height) - y0
                rx, ry = max(3, ceil(self._hero.w * width)), max(3, ceil(self._hero.h * height))
                local = diff[max(0, y-ry):min(rows, y+ry+1), max(0, x-rx):min(cols, x+rx+1)]
                if self._hero_visible and local.size and np.mean(local > _MARGIN) < .03:
                    self._hero = replace(self._hero, cx=self._hero.cx + bg_dx_norm,
                                         cy=self._hero.cy + bg_dy_norm, source_frame=stamp.frame)
                elif not local.size or np.mean(local > _MARGIN) >= .03:
                    self._lose_visibility()
            return self.hero
        changes = diff > self._floor[y0:y0 + rows, x0:x0 + cols]
        support = np.count_nonzero(changes)
        if not _MIN_PIXELS <= support <= .09 * rows * cols:
            if support > .09 * rows * cols and self._hero is not None:
                self._lose_visibility()
            return self.hero
        candidates = self._candidate_bounds(changes)
        trials = self._candidate_trials(previous, current, changes, candidates, x0, y0, stamp,
                                       bg_dx_norm, bg_dy_norm)
        # Nearby but unrelated effects can merge after coarse-grid dilation.
        # Retry only failed single proposals, and still require one valid actor.
        if self.fine_grid and len(candidates) == 1 and not trials:
            candidates = self._candidate_bounds(changes, grid_h=2 * _GRID_H, grid_w=2 * _GRID_W)
            if len(candidates) > 1:
                trials = self._candidate_trials(previous, current, changes, candidates, x0, y0, stamp,
                                               bg_dx_norm, bg_dy_norm)
        self.last_candidate_count = len(candidates)
        # Ambiguous simultaneous objects do not identify a player.
        if len(trials) == 1 and key is not None:
            trial, was_visible = trials[0], self._hero_visible
            self._record(key, trial, stamp)
            if was_visible and self._hero is not None and trial.role != "action_btn":
                self._hero = replace(self._hero, cx=trial.cx, cy=trial.cy, w=trial.w, h=trial.h,
                                     source_frame=stamp.frame)
            self.last_trial_frame = stamp.frame
            self.last_effect_type = "local_activation" if trial.role == "action_btn" else "translation"
        elif self._hero is not None and self._hero_visible:
            x = round((self._hero.cx + bg_dx_norm) * width) - x0
            y = round((self._hero.cy + bg_dy_norm) * height) - y0
            rx, ry = max(3, ceil(self._hero.w * width)), max(3, ceil(self._hero.h * height))
            local = diff[max(0, y-ry):min(rows, y+ry+1), max(0, x-rx):min(cols, x+rx+1)]
            if not local.size or np.mean(local > _MARGIN) >= .03:
                self._lose_visibility()
        return self.hero

    def _candidate_trials(
        self, previous: np.ndarray, current: np.ndarray, changes: np.ndarray,
        candidates: tuple[tuple[int, int, int, int], ...], x0: int, y0: int, stamp: FrameStamp,
        bg_dx_norm: float, bg_dy_norm: float,
    ) -> list[_Trial]:
        height, width = self._floor.shape
        trials = []
        for bounds in candidates:
            left, top, right, bottom = bounds
            if right-left > .36 * width or bottom-top > .36 * height:
                continue
            trial = self._local_trial(previous, current, changes, bounds, x0, y0, stamp)
            if trial is None:
                continue
            if self._hero is not None and trial.role != "action_btn":
                hero = self._hero
                if (abs(trial.cx - trial.dx - hero.cx - bg_dx_norm) > max(.065, 1.5 * hero.w)
                        or abs(trial.cy - trial.dy - hero.cy - bg_dy_norm) > max(.09, 1.5 * hero.h)
                        or not .5 * hero.w <= trial.w <= 2 * hero.w
                        or not .5 * hero.h <= trial.h <= 2 * hero.h):
                    continue
            trials.append(trial)
        return trials

    def _lose_visibility(self) -> None:
        # Retain the last position solely as a re-identification constraint;
        # neither current visibility nor control trials survive an occlusion.
        self._hero_visible = False
        self._trials.clear()
        self._controls.clear()

    @staticmethod
    def _candidate_bounds(
        changes: np.ndarray, *, grid_h: int = _GRID_H, grid_w: int = _GRID_W,
    ) -> tuple[tuple[int, int, int, int], ...]:
        """Top-K connected local proposals on a bounded occupancy grid."""
        height, width = changes.shape
        ch, cw = ceil(height / grid_h), ceil(width / grid_w)
        coarse = np.maximum.reduceat(np.maximum.reduceat(changes, np.arange(0, height, ch), axis=0),
                                     np.arange(0, width, cw), axis=1).astype(np.uint8)
        if cv2 is not None:
            joined = cv2.dilate(coarse, np.ones((3, 3), np.uint8))
            count, labels = cv2.connectedComponents(joined, connectivity=8)
        else:
            padded = np.pad(coarse, 1)
            joined = np.maximum.reduce([padded[y:y+coarse.shape[0], x:x+coarse.shape[1]]
                                        for y in range(3) for x in range(3)])
            labels = np.zeros_like(joined, dtype=np.int16)
            count = 1
            for y, x in zip(*np.nonzero(joined)):
                if labels[y, x]:
                    continue
                queue = [(int(y), int(x))]
                labels[y, x] = count
                while queue:
                    yy, xx = queue.pop()
                    for ny in range(max(0, yy-1), min(joined.shape[0], yy+2)):
                        for nx in range(max(0, xx-1), min(joined.shape[1], xx+2)):
                            if joined[ny, nx] and not labels[ny, nx]:
                                labels[ny, nx] = count
                                queue.append((ny, nx))
                count += 1
        candidates = []
        # The component inventory is bounded by the coarse grid, independent
        # of the number of particles or full-resolution pixels.
        for index in range(1, count):
            yy, xx = np.nonzero((labels == index) & (coarse != 0))
            if not xx.size:
                continue
            x, y = int(xx.min()) * cw, int(yy.min()) * ch
            right, bottom = min(width, (int(xx.max())+1)*cw), min(height, (int(yy.max())+1)*ch)
            sy, sx = np.nonzero(changes[y:bottom, x:right])
            if sx.size >= _MIN_PIXELS:
                candidates.append((int(sx.size), (x+int(sx.min()), y+int(sy.min()),
                                                   x+int(sx.max())+1, y+int(sy.max())+1)))
        return tuple(bounds for _, bounds in sorted(candidates, key=lambda row: row[0], reverse=True)
                     [:_MAX_LOCAL_CANDIDATES])

    def _init_grid(self, height: int, width: int) -> None:
        self._cell_h, self._cell_w = ceil(height / _GRID_H), ceil(width / _GRID_W)
        self._rows = np.arange(0, height, self._cell_h)
        self._cols = np.arange(0, width, self._cell_w)
        self._baseline = np.zeros((self._rows.size, self._cols.size), dtype=np.float32)
        self._floor = np.full((height, width), _MARGIN, dtype=np.uint8)

    def _update_baseline(self, diff: np.ndarray, x0: int, y0: int) -> None:
        # A decaying peak records intermittent neutral motion in each cell.
        rows, cols = diff.shape
        height, width = self._floor.shape
        if (rows, cols) != (height, width):
            padded = np.zeros((height, width), dtype=diff.dtype)
            padded[y0:y0 + rows, x0:x0 + cols] = diff
            diff = padded
        peaks = np.maximum.reduceat(np.maximum.reduceat(diff, self._rows, axis=0), self._cols, axis=1)
        self._baseline *= .985
        np.maximum(self._baseline, peaks, out=self._baseline)
        threshold = np.ceil(self._baseline + _MARGIN).clip(0, 255).astype(np.uint8)
        self._floor[:] = threshold.repeat(self._cell_h, axis=0).repeat(self._cell_w, axis=1)[:height, :width]

    def _local_trial(
        self, previous: np.ndarray, current: np.ndarray, changes: np.ndarray,
        bounds: tuple[int, int, int, int], x0: int, y0: int, stamp: FrameStamp,
    ) -> _Trial | None:
        left, top, right, bottom = bounds
        height, width = self._floor.shape
        rows, cols = current.shape
        # Estimate background appearance from the unchanged rim around the patch.
        x, y = max(0, left - 4), max(0, top - 4)
        x_end, y_end = min(cols, right + 4), min(rows, bottom + 4)
        rim = np.ones((y_end - y, x_end - x), dtype=bool)
        rim[top - y:bottom - y, left - x:right - x] = False
        background = np.bincount(current[y:y_end, x:x_end][rim] >> 3, minlength=32)
        region = np.s_[top:bottom, left:right]
        changed = changes[region]
        old, new = previous[region] >> 3, current[region] >> 3
        old_hist = np.bincount(old[changed], minlength=32)
        new_hist = np.bincount(new[changed], minlength=32)
        shared = np.minimum(old_hist, new_hist)
        support = np.count_nonzero(changed)
        rim_size = rim.size - changed.size
        foreground = (shared >= 2) & (background * support <= .35 * shared * rim_size)
        motion = _motion(foreground[old], foreground[new])
        if motion is None:
            hero = self._hero
            if (not self._neutral_seen or hero is None or not self._hero_visible
                    or stamp.frame - hero.source_frame > _TRIAL_WINDOW):
                return None
            # A one-sided appearance can verify a button only near an actor
            # already verified by translation. A disappearance alone is ambiguous.
            novel = background <= .025 * rim_size
            born = changed & novel[new] & ~novel[old]
            by, bx = np.nonzero(born)
            if bx.size < .7 * support:
                return None
            cx = (float(bx.mean()) + left + x0 + .5) / width
            cy = (float(by.mean()) + top + y0 + .5) / height
            if abs(cx - hero.cx) > max(.08, 2 * hero.w) or abs(cy - hero.cy) > max(.12, 2 * hero.h):
                return None
            return _Trial("action_btn", cx, cy, (right - left) / width, (bottom - top) / height,
                          0.0, 0.0, self._cell(cx, cy), stamp.frame)
        role, cx, cy, w, h, dx, dy = motion
        cx, cy = (cx + left + x0 + .5) / width, (cy + top + y0 + .5) / height
        return _Trial(role, cx, cy, w / width, h / height, dx / width, dy / height,
                      self._cell(cx, cy), stamp.frame)

    def _cell(self, cx: float, cy: float) -> tuple[int, int]:
        height, width = self._floor.shape
        return int(cx * width / self._cell_w), int(cy * height / self._cell_h)

    def _record(self, key: str, trial: _Trial, stamp: FrameStamp) -> None:
        distance = hypot(trial.dx, trial.dy)
        trial = replace(trial, samples=(distance,) if trial.role.startswith("move_") else ())
        if key not in self._trials and len(self._trials) == _MAX_KEYS:
            oldest_key = next(iter(self._trials))
            del self._trials[oldest_key]
            self._controls.pop(oldest_key, None)
        candidates = [past for past in self._trials.pop(key, ()) if trial.frame - past.frame <= _TRIAL_WINDOW]
        start = self._cell(trial.cx - trial.dx, trial.cy - trial.dy)
        for past in candidates:
            if past.frame >= trial.frame:
                continue
            if past.role != trial.role:
                continue
            if trial.role != "action_btn" and not (
                .5 * past.w <= trial.w <= 2 * past.w and .5 * past.h <= trial.h <= 2 * past.h
            ):
                continue
            past_start = self._cell(past.cx - past.dx, past.cy - past.dy)
            nearby = any(max(abs(x - px), abs(y - py)) <= 2
                         for x, y in (start, trial.cell) for px, py in (past.cell, past_start))
            if nearby:
                candidates.remove(past)
                trial = replace(trial, count=min(past.count + 1, 8),
                                samples=(*past.samples[-3:], *trial.samples))
                break
        self._trials[key] = [trial, *candidates[:_MAX_CANDIDATES - 1]]
        if trial.count < 2:
            return
        confidence = min(.95, .80 + .03 * (trial.count - 2))
        self._controls[key] = DiscoveredControl(trial.role, key, trial.dx, trial.dy, confidence,
                                                trial.count, stamp.frame, trial.samples)
        if trial.role != "action_btn":
            self._hero = DiscoveredHero(trial.cx, trial.cy, trial.w, trial.h, confidence, trial.count,
                                        stamp.frame, stamp.episode_epoch, stamp.scene_epoch)
            self._hero_visible = True
