"""Bounded association of host detections with gated camera compensation.

This module consumes detections; it does not detect objects or identify a hero.
Only the caller can supply a currently verified hero anchor. Every result is
advisory: predicted rows retain their last real source frame and never become
TargetHandles, control witnesses, or execution authority. No worker or separate
telemetry stream is created. Velocities use normalized screen units per second.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
import math
import os
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .contracts import FrameStamp, FrameView, TargetHandle, TriState, finite_number


_WORLD_KINDS = frozenset({"hero", "hazard", "pickup", "entity"})
_MAX_DETECTIONS = 48


@dataclass(frozen=True)
class CameraHint:
    """Host flow over these exact endpoints; dx/dy are displacement, not speed.

    Map FlowSnapshot.camera.dx/dy/zoom/rotation_rad by multiplying by the
    source-frame gap. The caller supplies its recorded scene/document scope.
    Cached velocities without endpoint coverage are intentionally insufficient.
    """

    previous_frame: int
    stamp: FrameStamp
    document_epoch: int
    dx: float
    dy: float
    confidence: float
    inlier_ratio: float
    zoom: float = 0.0
    rotation_rad: float = 0.0
    perspective: bool = False


@dataclass(frozen=True)
class CameraEstimate:
    reliable: bool = False
    dx: float | None = None
    dy: float | None = None
    confidence: float = 0.0
    background_support: float = 0.0
    reason: str = "no_previous_picture"
    previous_stamp: FrameStamp | None = None
    source_stamp: FrameStamp | None = None
    previous_timestamp_s: float | None = None
    source_timestamp_s: float | None = None
    measurement_status: str = "uncertain"


@dataclass(frozen=True)
class TrackedTarget:
    track_id: str
    handle_id: str
    kind: str
    cx: float
    cy: float
    w: float
    h: float
    confidence: float
    source_frame: int
    observed: bool
    missed_frames: int
    screen_vx: float | None = None
    screen_vy: float | None = None
    compensated_vx: float | None = None
    compensated_vy: float | None = None
    hero_dx: float | None = None
    hero_dy: float | None = None
    motion_previous_frame: int | None = None
    motion_source_frame: int | None = None
    motion_interval_s: float | None = None
    motion_status: str = "uncertain"


@dataclass(frozen=True)
class TrackingSnapshot:
    stamp: FrameStamp
    document_epoch: int
    camera: CameraEstimate
    tracks: tuple[TrackedTarget, ...]
    hero_anchor_id: str | None = None

    def to_wire(self) -> dict[str, Any]:
        """Attach to the existing FrameView/request evidence; never a new log."""
        return {"schema_version": "ggc_tracking_v1", "advisory_only": True,
                "stamp": asdict(self.stamp), "document_epoch": self.document_epoch,
                "camera": asdict(self.camera), "hero_anchor_id": self.hero_anchor_id,
                "tracks": [asdict(track) for track in self.tracks]}


@dataclass
class _Track:
    track_id: str
    target: TargetHandle
    x: float
    y: float
    measured_elapsed: float | None
    confidence: float
    descriptor: np.ndarray | None
    screen_vx: float | None = None
    screen_vy: float | None = None
    compensated_vx: float | None = None
    compensated_vy: float | None = None
    camera_dx: float = 0.0
    camera_dy: float = 0.0
    camera_known: bool = True
    motion_previous_frame: int | None = None
    motion_interval_s: float | None = None


def _fresh(view: FrameView) -> bool:
    row = view.input_state.get("observation_freshness", {})
    return (isinstance(row, Mapping) and row.get("source_advanced") is True and row.get("picture_source_frame") == view.stamp.frame
            and row.get("observed_frame") == view.stamp.frame)


def _geometry(target: TargetHandle, stamp: FrameStamp) -> bool:
    return (target.is_current(stamp)
            and all(finite_number(value) is not None for value in
                    (target.cx, target.cy, target.w, target.h, target.conf))
            and 0 <= target.cx <= 1 and 0 <= target.cy <= 1
            and 0 < target.w <= 1 and 0 < target.h <= 1 and .6 <= target.conf <= 1)


def _measured(target: TargetHandle, view: FrameView, anchor: TargetHandle | None) -> bool:
    if type(target.source_frame) is not int or target.source_frame != view.stamp.frame:
        return False
    if target is anchor:
        return True
    witnesses = view.input_state.get("target_witnesses", ())
    for row in witnesses if isinstance(witnesses, (tuple, list)) else ():
        if isinstance(row, Mapping) and row.get("handle_id") == target.handle_id:
            return (row.get("source_frame") == view.stamp.frame and row.get("measurement_frame") == view.stamp.frame
                    and row.get("episode_epoch") == view.stamp.episode_epoch
                    and row.get("scene_epoch") == view.stamp.scene_epoch and row.get("visible") is True)
    return view.input_state["observation_freshness"].get("track_measurement_frame") == view.stamp.frame


def _gray(picture: np.ndarray | None, viewport: tuple[int, int], width: int) -> np.ndarray | None:
    if (not isinstance(picture, np.ndarray) or picture.dtype != np.uint8
            or picture.ndim not in (2, 3) or min(picture.shape[:2]) < 24
            or picture.ndim == 3 and picture.shape[2] not in (1, 3, 4)):
        return None
    height, columns = picture.shape[:2]
    if min(viewport) <= 0 or abs((columns / height) / (viewport[0] / viewport[1]) - 1) > .05:
        return None
    # Bound conversion work before allocating floating point pixels.
    stride = max(1, math.ceil(max(height, columns) / (4 * width)))
    pixels = picture[::stride, ::stride]
    if pixels.ndim == 3:
        if pixels.shape[2] == 1:
            pixels = pixels[:, :, 0]
        else:
            pixels = np.rint(pixels[:, :, :3].astype(np.float32) @ np.array([.114, .587, .299])).astype(np.uint8)
    image = Image.fromarray(pixels)
    image.thumbnail((width, width), Image.Resampling.BILINEAR)
    return np.array(image, dtype=np.uint8, copy=True)


def _box(target: TargetHandle, shape: tuple[int, int], padding: int = 0) -> tuple[int, int, int, int]:
    height, width = shape
    return (max(0, math.floor((target.cx - target.w / 2) * width) - padding),
            max(0, math.floor((target.cy - target.h / 2) * height) - padding),
            min(width, math.ceil((target.cx + target.w / 2) * width) + padding),
            min(height, math.ceil((target.cy + target.h / 2) * height) + padding))


def _background_mask(gray: np.ndarray, targets: tuple[TargetHandle, ...]) -> np.ndarray:
    mask = np.ones(gray.shape, dtype=bool)
    mask[:2] = mask[-2:] = False
    mask[:, :2] = mask[:, -2:] = False
    for target in targets:
        x0, y0, x1, y1 = _box(target, gray.shape, 2)
        mask[y0:y1, x0:x1] = False
    return mask


def _descriptor(gray: np.ndarray | None, target: TargetHandle) -> np.ndarray | None:
    if gray is None:
        return None
    x0, y0, x1, y1 = _box(target, gray.shape)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return np.asarray(Image.fromarray(gray[y0:y1, x0:x1]).resize((8, 8), Image.Resampling.BILINEAR),
                      dtype=np.float32) / 255.


def _phase_shift(before: np.ndarray, after: np.ndarray, old_mask: np.ndarray,
                 new_mask: np.ndarray) -> tuple[float, float] | None:
    if min(int(old_mask.sum()), int(new_mask.sum())) < before.size * .2:
        return None
    window = np.outer(np.hanning(before.shape[0]), np.hanning(before.shape[1]))
    old = (before.astype(np.float32) - float(before[old_mask].mean())) * old_mask * window
    new = (after.astype(np.float32) - float(after[new_mask].mean())) * new_mask * window
    cross = np.fft.rfft2(new) * np.conj(np.fft.rfft2(old))
    scale = np.abs(cross)
    cross /= np.maximum(scale, 1e-8)
    surface = np.fft.irfft2(cross, s=before.shape)
    y, x = np.unravel_index(int(np.argmax(surface)), surface.shape)
    if not np.isfinite(surface[y, x]) or surface[y, x] <= 0:
        return None

    def offset(left: float, center: float, right: float) -> float:
        curvature = left - 2 * center + right
        return float(np.clip(.5 * (left - right) / curvature, -.5, .5)) if curvature < -1e-8 else 0.

    height, width = surface.shape
    dx = (x if x <= width // 2 else x - width) + offset(surface[y, (x - 1) % width], surface[y, x],
                                                                     surface[y, (x + 1) % width])
    dy = (y if y <= height // 2 else y - height) + offset(surface[(y - 1) % height, x], surface[y, x],
                                                                      surface[(y + 1) % height, x])
    return float(dx), float(dy)


def _verify_translation(before: np.ndarray, after: np.ndarray, old_mask: np.ndarray,
                        new_mask: np.ndarray, dx: float, dy: float) -> CameraEstimate:
    """Require textured agreement in several spatially separated background tiles."""
    height, width = before.shape
    if not all(map(math.isfinite, (dx, dy))) or abs(dx) > width * .25 or abs(dy) > height * .25:
        return CameraEstimate(reason="translation_out_of_bounds")
    yy, xx = np.indices(before.shape, dtype=np.float32)
    xs, ys = xx + dx, yy + dy
    in_bounds = (xs >= 0) & (xs < width - 1) & (ys >= 0) & (ys < height - 1)
    x0 = np.clip(np.floor(xs).astype(np.int32), 0, width - 2)
    y0 = np.clip(np.floor(ys).astype(np.int32), 0, height - 2)
    fx, fy = xs - x0, ys - y0
    aligned = ((1 - fx) * (1 - fy) * after[y0, x0] + fx * (1 - fy) * after[y0, x0 + 1]
               + (1 - fx) * fy * after[y0 + 1, x0] + fx * fy * after[y0 + 1, x0 + 1])
    valid = (old_mask & in_bounds & new_mask[y0, x0] & new_mask[y0, x0 + 1]
             & new_mask[y0 + 1, x0] & new_mask[y0 + 1, x0 + 1])
    error = np.abs(before.astype(np.float32) - aligned)
    eligible, matched, errors = [], [], []
    for row, rows in enumerate(np.array_split(np.arange(height), 3)):
        for col, columns in enumerate(np.array_split(np.arange(width), 4)):
            sl = np.s_[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
            usable = valid[sl]
            if int(usable.sum()) < max(20, .35 * usable.size) or float(before[sl][usable].std()) < 7.:
                continue
            eligible.append((row, col))
            values = error[sl][usable]
            median = float(np.median(values))
            if median <= 8. and float(np.mean(values <= 12.)) >= .78:
                matched.append((row, col))
                errors.append(median)
    support = len(matched) / max(1, len(eligible))
    if (len(matched) < 4 or support < .7 or len({p[0] for p in matched}) < 2
            or len({p[1] for p in matched}) < 3):
        return CameraEstimate(background_support=support,
                              reason="insufficient_background" if len(eligible) < 4 else "background_disagreement")
    confidence = .55 * support + .3 * (1 - min(1., float(np.median(errors)) / 16)) + .15 * len(matched) / 12
    return CameraEstimate(True, dx / width, dy / height, confidence, support, "background_consensus")


class CameraCompensatedTracker:
    """Track at most 16 host targets; disabled unless GGC_CAUSAL_TRACKING=1.

    Freshness, source time, scene, document, viewport and episode scope are host
    inputs. ``hero_anchor`` must already be verified by the host; a hero label or
    this tracker's prediction is not enough to set it. Missing numeric evidence
    stays None. Stale packets return None without refreshing tracks.
    """

    def __init__(self, *, enabled: bool | None = None, max_tracks: int = 16, width: int = 160,
                 max_gap_frames: int = 40, max_occlusion_frames: int = 16) -> None:
        self.enabled = os.environ.get("GGC_CAUSAL_TRACKING", "0") == "1" if enabled is None else enabled
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be bool")
        if (type(max_tracks) is not int or not 1 <= max_tracks <= 32 or type(width) is not int or not 64 <= width <= 256
                or type(max_gap_frames) is not int or not 1 <= max_gap_frames <= 120
                or type(max_occlusion_frames) is not int or not 1 <= max_occlusion_frames <= 40):
            raise ValueError("tracker bounds exceeded")
        self.max_tracks, self.width = max_tracks, width
        self.max_gap_frames, self.max_occlusion_frames = max_gap_frames, max_occlusion_frames
        self.counts: Counter = Counter()
        self.reset()

    def reset(self, *, clear_counts: bool = True) -> None:
        if clear_counts:
            self.counts.clear()
        self._stamp: FrameStamp | None = None
        self._document_epoch: int | None = None
        self._viewport: tuple[int, int] | None = None
        self._elapsed: float | None = None
        self._gray: np.ndarray | None = None
        self._mask_targets: tuple[TargetHandle, ...] = ()
        self._tracks: list[_Track] = []
        self._next_id = 0
        self._anchor_id: str | None = None

    def _camera(self, gray: np.ndarray | None, masks: tuple[TargetHandle, ...],
                stamp: FrameStamp, document_epoch: int, hint: CameraHint | None) -> CameraEstimate:
        before = self._gray
        if before is None or gray is None or before.shape != gray.shape:
            return CameraEstimate(reason="no_current_pair")
        old_mask, new_mask = _background_mask(before, self._mask_targets), _background_mask(gray, masks)
        if hint is not None:
            if (not isinstance(hint, CameraHint) or hint.stamp != stamp or hint.document_epoch != document_epoch
                    or self._stamp is None or hint.previous_frame != self._stamp.frame):
                return CameraEstimate(reason="uncovered_camera_hint")
            numbers = (hint.dx, hint.dy, hint.confidence, hint.inlier_ratio, hint.zoom, hint.rotation_rad)
            if (any(finite_number(value) is None for value in numbers)
                    or not .7 <= hint.confidence <= 1 or not .6 <= hint.inlier_ratio <= 1
                    or hint.perspective or abs(hint.zoom) > .015 or abs(hint.rotation_rad) > .015):
                return CameraEstimate(reason="unreliable_camera_hint")
            shift = hint.dx * gray.shape[1], hint.dy * gray.shape[0]
        else:
            shift = _phase_shift(before, gray, old_mask, new_mask)
        return (_verify_translation(before, gray, old_mask, new_mask, *shift) if shift is not None
                else CameraEstimate(reason="insufficient_background"))

    def observe(self, view: FrameView, picture: np.ndarray | None, *, document_epoch: int,
                hero_anchor: TargetHandle | None = None, camera_hint: CameraHint | None = None,
                include_tracks: bool = True) -> TrackingSnapshot | None:
        if not self.enabled:
            return None
        if type(include_tracks) is not bool:
            raise ValueError("include_tracks must be bool")
        if type(document_epoch) is not int or document_epoch < 0:
            raise ValueError("document_epoch must be a nonnegative integer")
        stamp = view.stamp
        elapsed = finite_number(view.metrics.get("elapsed_s"))
        elapsed = elapsed if elapsed is not None and elapsed >= 0 else None
        if self._stamp is not None:
            previous = self._stamp
            if (stamp.episode_epoch < previous.episode_epoch or stamp.episode_epoch == previous.episode_epoch
                    and (stamp.scene_epoch < previous.scene_epoch or document_epoch < self._document_epoch)):
                self.counts["stale_rejected"] += 1
                return None
            changed = (not previous.same_generation(stamp) or document_epoch != self._document_epoch
                       or view.viewport != self._viewport)
            if changed or stamp.frame < previous.frame or elapsed is not None and self._elapsed is not None and elapsed < self._elapsed:
                self.reset(clear_counts=stamp.episode_epoch != previous.episode_epoch)
            elif stamp.frame == previous.frame:
                self.counts["stale_rejected"] += 1
                return None
            elif stamp.frame - previous.frame > self.max_gap_frames or view.facts.get("scene_changed") is TriState.TRUE:
                self.reset(clear_counts=False)
        if not _fresh(view):
            self.counts["stale_rejected"] += 1
            return None
        gray = _gray(picture, view.viewport, self.width)
        live = tuple(target for target in view.targets[:_MAX_DETECTIONS] if _geometry(target, stamp))
        anchor = (hero_anchor if hero_anchor is not None and any(target is hero_anchor for target in live)
                  and hero_anchor.kind == "hero" and hero_anchor.conf >= .75
                  and type(hero_anchor.source_frame) is int and hero_anchor.source_frame == stamp.frame else None)
        detections = tuple(target for target in live if target.kind in _WORLD_KINDS and _measured(target, view, anchor))
        detections = tuple(sorted(detections, key=lambda target: (target is not anchor, -target.conf, target.handle_id)))[:self.max_tracks]
        camera = self._camera(gray, live, stamp, document_epoch, camera_hint)
        camera = replace(camera, previous_stamp=self._stamp, source_stamp=stamp,
                         previous_timestamp_s=self._elapsed, source_timestamp_s=elapsed,
                         measurement_status="measurement" if camera.reliable else "uncertain")
        if not include_tracks:
            self._tracks.clear()
            self._anchor_id = None
            detections, anchor = (), None
        dt = elapsed - self._elapsed if elapsed is not None and self._elapsed is not None else None
        dt = dt if dt is not None and 0 < dt <= 5 else None
        self._tracks = [track for track in self._tracks
                        if stamp.frame - track.target.source_frame <= self.max_occlusion_frames]
        for track in self._tracks:
            track.camera_known &= camera.reliable
            if camera.reliable:
                track.camera_dx += camera.dx
                track.camera_dy += camera.dy
                vx, vy = track.compensated_vx, track.compensated_vy
                dx, dy = camera.dx, camera.dy
            else:
                vx, vy, dx, dy = track.screen_vx, track.screen_vy, 0., 0.
            if dt is not None and vx is not None and vy is not None:
                dx += float(np.clip(vx * dt, -.12, .12))
                dy += float(np.clip(vy * dt, -.12, .12))
            track.x, track.y = track.x + dx, track.y + dy
        descriptors = [_descriptor(gray, target) for target in detections]
        pairs = []
        for ti, track in enumerate(self._tracks):
            for di, target in enumerate(detections):
                if anchor is target and self._anchor_id is not None and track.track_id != self._anchor_id:
                    continue
                old = track.target
                size = max(target.w / old.w, old.w / target.w, target.h / old.h, old.h / target.h)
                if size > 2.5:
                    continue
                distance = math.hypot(target.cx - track.x, target.cy - track.y)
                gate = min(.16, max(.055, .7 * math.hypot(old.w, old.h)))
                if distance > gate:
                    continue
                appearance = (float(np.abs(descriptors[di] - track.descriptor).mean())
                              if descriptors[di] is not None and track.descriptor is not None else 0.)
                if appearance > .45:
                    continue
                cost = distance / gate + .25 * math.log(size) + .4 * appearance
                pairs.append((cost - .2 * (old.handle_id == target.handle_id), ti, di))
        pairs.sort()
        assigned_tracks, assigned_detections = set(), set()
        for cost, ti, di in pairs:
            if ti in assigned_tracks or di in assigned_detections:
                continue
            track, target = self._tracks[ti], detections[di]
            # Geometrically identical unlabelled candidates do not justify an ID swap.
            if track.target.handle_id != target.handle_id and any(
                other_di != di and other_ti == ti and abs(other_cost - cost) < .06
                for other_cost, other_ti, other_di in pairs
            ):
                continue
            measured_dt = elapsed - track.measured_elapsed if elapsed is not None and track.measured_elapsed is not None else None
            vx = vy = cvx = cvy = None
            if measured_dt is not None and 0 < measured_dt <= 5:
                mx, my = target.cx - track.target.cx, target.cy - track.target.cy
                vx, vy = mx / measured_dt, my / measured_dt
                if track.camera_known:
                    cvx, cvy = (mx - track.camera_dx) / measured_dt, (my - track.camera_dy) / measured_dt
            track.motion_previous_frame = track.target.source_frame if vx is not None else None
            track.motion_interval_s = measured_dt if vx is not None else None
            track.target, track.x, track.y = target, target.cx, target.cy
            track.measured_elapsed, track.descriptor = elapsed, descriptors[di]
            track.confidence = min(target.conf, .9 * target.conf + .1 * track.confidence)
            track.screen_vx, track.screen_vy, track.compensated_vx, track.compensated_vy = vx, vy, cvx, cvy
            track.camera_dx = track.camera_dy = 0.
            track.camera_known = True
            assigned_tracks.add(ti)
            assigned_detections.add(di)
            self.counts["associations"] += 1
        for di, target in enumerate(detections):
            if di not in assigned_detections:
                self._tracks.append(_Track(f"t{self._next_id}", target, target.cx, target.cy,
                                           elapsed, target.conf, descriptors[di]))
                self._next_id += 1
        self._tracks.sort(key=lambda track: (track.target is not anchor,
                                            track.target.source_frame != stamp.frame, -track.confidence, track.track_id))
        self._tracks = self._tracks[:self.max_tracks]
        self._anchor_id = next((track.track_id for track in self._tracks if track.target is anchor), None)
        rows = []
        for track in self._tracks:
            missed = stamp.frame - track.target.source_frame
            confidence = track.confidence * math.exp(-missed / max(1., self.max_occlusion_frames / 2))
            if confidence < .15 or not 0 <= track.x <= 1 or not 0 <= track.y <= 1:
                continue
            rows.append(TrackedTarget(
                track.track_id, track.target.handle_id, track.target.kind, track.x, track.y,
                track.target.w, track.target.h, confidence, track.target.source_frame, missed == 0, missed,
                track.screen_vx, track.screen_vy, track.compensated_vx, track.compensated_vy,
                track.x - anchor.cx if anchor is not None and missed == 0 else None,
                track.y - anchor.cy if anchor is not None and missed == 0 else None,
                track.motion_previous_frame, track.target.source_frame if track.screen_vx is not None else None,
                track.motion_interval_s, "measurement" if missed == 0 and track.screen_vx is not None else "uncertain",
            ))
        self._stamp, self._document_epoch, self._viewport = stamp, document_epoch, view.viewport
        self._elapsed, self._gray, self._mask_targets = elapsed, gray, live
        self.counts["observations"] += 1
        self.counts["camera_accepted" if camera.reliable else "camera_unavailable"] += 1
        self.counts["predicted_rows"] += sum(not row.observed for row in rows)
        return TrackingSnapshot(stamp, document_epoch, camera, tuple(rows), self._anchor_id)

    def measure_camera(self, view: FrameView, picture: np.ndarray | None, *, document_epoch: int,
                       camera_hint: CameraHint | None = None) -> TrackingSnapshot | None:
        """Camera-only path for GGC_TEMPORAL_MOTION using the same estimator.

        Call either observe or measure_camera once per source frame. Construct
        with enabled=True when temporal motion is on but causal tracking is off.
        """
        return self.observe(view, picture, document_epoch=document_epoch, camera_hint=camera_hint,
                            include_tracks=False)

    def stats(self) -> dict[str, Any]:
        """For inclusion in the controller's existing telemetry dictionary."""
        return {"enabled": self.enabled, "track_count": len(self._tracks),
                **{name: self.counts[name] for name in
                   ("observations", "camera_accepted", "camera_unavailable", "associations", "predicted_rows", "stale_rejected")}}
