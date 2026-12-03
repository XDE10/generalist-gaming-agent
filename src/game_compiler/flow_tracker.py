"""Sparse image motion and lane evidence from consecutive gameplay frames."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class FlowCameraMotion:
    """Viewport-center image displacement, fractional zoom and rotation per frame."""

    dx: float
    dy: float
    zoom: float
    rotation_rad: float
    inlier_ratio: float
    confidence: float


@dataclass(frozen=True, slots=True)
class ResidualCluster:
    """Normalized center, extent and camera-relative velocity, with TTC in seconds."""

    cid: int
    x: float
    y: float
    w: float
    h: float
    vx: float
    vy: float
    residual_mag: float
    looming_rate: float
    ttc_looming_s: float | None


@dataclass(frozen=True, slots=True)
class CorridorEstimate:
    """Normalized vanishing point and near-field lane bounds, with rightward bias positive."""

    vanishing_x: float
    vanishing_y: float
    left_edge_x: float
    right_edge_x: float
    steering_bias: float
    confidence: float


@dataclass(frozen=True, slots=True)
class FlowSnapshot:
    """Evidence scoped to a measured frame pair and episode."""

    source_frame: int
    episode_epoch: int
    compute_ms: float
    camera: FlowCameraMotion
    clusters: tuple[ResidualCluster, ...]
    corridor: CorridorEstimate | None
    scrolling_detected: bool
    is_3d_perspective: bool
    previous_frame: int | None = None


_NO_CAMERA = FlowCameraMotion(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
_LK_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 15, 0.04)


class SparseFlowTracker:
    """Estimate flow at a bounded resolution. Use one tracker per frame stream.

    ``width`` caps the longest side and keeps the input aspect ratio. Frame
    numbers and the source ``fps`` set elapsed time across dropped frames.
    ``update`` returns None while priming a frame pair.
    """

    def __init__(self, *, width: int = 256, max_corners: int = 144, fps: float = 60.0) -> None:
        if width < 32 or max_corners < 8 or not np.isfinite(fps) or fps <= 0:
            raise ValueError("width >= 32, max_corners >= 8 and finite positive fps required")
        self._width = width
        self._max_corners = max_corners
        self._fps = fps
        self.reset()

    def reset(self) -> None:
        self._previous: np.ndarray | None = None
        self._points: np.ndarray | None = None
        self._source_frame = -1
        self._episode_epoch: int | None = None
        self._corner_age = 0
        self._prefer_scroll_seed = False
        self._previous_clusters: tuple[ResidualCluster, ...] = ()
        self._next_cid = 0

    def update(self, source_frame: int, episode_epoch: int, bgr_or_gray: np.ndarray) -> FlowSnapshot | None:
        started = time.perf_counter()
        gray = self._gray_frame(bgr_or_gray)
        if self._episode_epoch != episode_epoch or (self._previous is not None and self._previous.shape != gray.shape):
            self.reset()
        if self._previous is None:
            self._previous = gray
            self._episode_epoch = episode_epoch
            self._source_frame = source_frame
            return None
        if source_frame <= self._source_frame:
            return None

        previous_frame = self._source_frame
        gap = source_frame - previous_frame
        previous = self._previous
        points, tracked, fit = self._track(previous, gray)
        self._previous = gray
        self._source_frame = source_frame
        camera = _NO_CAMERA
        corridor = None
        clusters = ()
        perspective = False
        height, width = gray.shape
        viewport = np.array([width, height], dtype=np.float32)

        if fit is not None and fit[1].mean() >= 0.35:
            affine, inliers = fit
            camera, corridor, clusters, perspective = self._estimate(
                previous, gray, points, tracked, affine, inliers, viewport, gap,
            )
        elif len(points) >= 12:
            # Nonuniform depth can leave no single affine model for a coherent radial field.
            perspective, corridor = self._corridor(
                gray, points, tracked - points, np.ones(len(points), dtype=bool), viewport, 0.0, gap,
            )
        self._previous_clusters = clusters
        scrolling = camera.confidence >= 0.35 and camera.dx ** 2 + camera.dy ** 2 >= 0.008 ** 2
        return FlowSnapshot(
            source_frame, episode_epoch, (time.perf_counter() - started) * 1000.0,
            camera, clusters, corridor, scrolling, perspective, previous_frame=previous_frame,
        )

    def _gray_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 3 and frame.shape[2] == 1:
            frame = frame[:, :, 0]
        if frame.ndim not in (2, 3) or frame.size == 0 or (frame.ndim == 3 and frame.shape[2] not in (3, 4)):
            raise ValueError("expected a nonempty grayscale, BGR or BGRA image")
        height, width = frame.shape[:2]
        scale = self._width / max(height, width)
        if scale < 1.0 and frame.dtype in (np.uint8, np.uint16, np.float32, np.float64):
            frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
            scale = 1.0
        if frame.dtype == np.uint16:
            frame = (frame // 257).astype(np.uint8)
        elif frame.dtype == np.bool_:
            frame = frame.astype(np.uint8) * 255
        elif frame.dtype != np.uint8:
            if np.issubdtype(frame.dtype, np.floating):
                frame = np.nan_to_num(frame)
                if frame.min() >= 0 and frame.max() <= 1:
                    frame = frame * 255
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        if frame.ndim == 3:
            code = cv2.COLOR_BGR2GRAY if frame.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
            frame = cv2.cvtColor(frame, code)
        if scale < 1.0:
            frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
        # Retain our own pixels even when the input is already a small uint8 image.
        return frame.copy()

    def _track(self, previous: np.ndarray, gray: np.ndarray):
        corners = self._points
        if corners is None or len(corners) < max(8, self._max_corners * 0.6) or self._corner_age >= 3:
            corners = cv2.goodFeaturesToTrack(
                previous, maxCorners=self._max_corners, qualityLevel=0.015, minDistance=5, blockSize=5,
            )
            self._corner_age = 0
        seeded = self._scroll_tracks(previous, gray, corners) if self._prefer_scroll_seed else None
        if seeded is not None and seeded[2][1].sum() >= 0.55 * len(corners):
            result = seeded
        else:
            points, tracked = self._correspondences(previous, gray, corners)
            fit = self._fit_camera(points, tracked)
            result = (points, tracked, fit)
            if fit is None or fit[1].mean() < 0.5 or fit[1].sum() < 0.25 * len(corners):
                if not self._prefer_scroll_seed:
                    seeded = self._scroll_tracks(previous, gray, corners)
                if seeded is not None and (fit is None or seeded[2][1].sum() > fit[1].sum()):
                    result = seeded
        self._prefer_scroll_seed = result is seeded
        points, tracked, fit = result
        self._points = tracked.reshape(-1, 1, 2)
        self._corner_age += 1
        return points, tracked, fit

    def _scroll_tracks(self, previous, gray, corners):
        if corners is None or len(corners) < 12 or min(gray.shape) < 4:
            return None
        # At half scale, concentrated sprite texture contributes less to the dominant offset.
        patch_size = (gray.shape[1] // 2, gray.shape[0] // 2)
        coarse_previous = cv2.resize(previous, patch_size, interpolation=cv2.INTER_AREA).astype(np.float32)
        coarse_gray = cv2.resize(gray, patch_size, interpolation=cv2.INTER_AREA).astype(np.float32)
        window = cv2.createHanningWindow(patch_size, cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(coarse_previous, coarse_gray, window)
        dx *= gray.shape[1] / patch_size[0]
        dy *= gray.shape[0] / patch_size[1]
        if response < 0.15 or not 4 ** 2 <= dx * dx + dy * dy <= (max(gray.shape) * 0.4) ** 2:
            return None
        initial = corners + np.array([dx, dy], dtype=np.float32)
        points, tracked = self._correspondences(previous, gray, corners, initial=initial)
        fit = self._fit_camera(points, tracked)
        return (points, tracked, fit) if fit is not None and fit[1].mean() >= 0.35 else None

    @staticmethod
    def _correspondences(previous, gray, points, *, initial=None, local=False):
        empty = np.empty((0, 2), dtype=np.float32)
        if points is None or len(points) < 4:
            return empty, empty
        window = (13, 13) if local else (19, 19)
        level = 3
        if local:
            level = 2 if min(gray.shape) >= 160 else 1
        elif initial is not None:
            level = 1
        error_limit = 23.0 if local else 35.0
        tracked, status, error = cv2.calcOpticalFlowPyrLK(
            previous, gray, points, initial, winSize=window, maxLevel=level, criteria=_LK_CRITERIA,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW if initial is not None else 0,
        )
        if tracked is None or status is None or error is None:
            return empty, empty
        height, width = gray.shape
        xy = tracked.reshape(-1, 2)
        valid = (status.ravel() == 1) & (error.ravel() < error_limit)
        valid &= ((xy >= 1) & (xy < (width - 1, height - 1))).all(axis=1)
        points, tracked = points[valid], tracked[valid]
        if len(points) < 4:
            return empty, empty
        # The original locations seed a one-level reverse consistency check.
        back, status, error = cv2.calcOpticalFlowPyrLK(
            gray, previous, tracked, points.copy(), winSize=window, maxLevel=0,
            criteria=_LK_CRITERIA, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        )
        if back is None or status is None or error is None:
            return empty, empty
        valid = (status.ravel() == 1) & (error.ravel() < error_limit)
        valid &= np.square(back - points).sum(axis=(1, 2)) <= 1.5 ** 2
        return points[valid].reshape(-1, 2), tracked[valid].reshape(-1, 2)

    @staticmethod
    def _fit_camera(points, tracked):
        if len(points) < 6:
            return None
        affine, inliers = cv2.estimateAffinePartial2D(
            points, tracked, method=cv2.RANSAC,
            ransacReprojThreshold=1.5, maxIters=150, confidence=0.99, refineIters=5,
        )
        if affine is None or inliers is None or inliers.sum() < 6:
            return None
        return affine.astype(np.float32), inliers.ravel().astype(bool)

    def _estimate(self, previous, gray, points, tracked, affine, inliers, viewport, gap):
        linear = affine[:, :2]
        intercept = affine[:, 2]
        center = viewport * 0.5
        translation = linear @ center + intercept - center
        scale = float(np.hypot(linear[0, 0], linear[1, 0]))
        theta = float(np.arctan2(linear[1, 0], linear[0, 0]))
        zoom = (scale - 1.0) / gap
        residual = tracked - (points @ linear.T + intercept)
        residual_px = np.sqrt(np.square(residual).sum(axis=1))
        ratio = float(inliers.mean())
        coverage = np.ptp(points[inliers], axis=0) / viewport
        confidence = ratio * min(1.0, float(inliers.sum()) / 24) * min(1.0, float(coverage.min()) / 0.35)
        dx, dy = translation / viewport / gap
        camera = FlowCameraMotion(float(dx), float(dy), zoom, theta / gap, ratio, confidence)
        corridor = None
        perspective = False
        if confidence >= 0.25 and scale > 0:
            # Strip the fitted rotation while retaining pan and radial flow, which locate the focus.
            rotational_flow = (points - center) @ (linear - np.eye(2, dtype=np.float32) * scale).T
            perspective, corridor = self._corridor(
                gray, points, tracked - points - rotational_flow, inliers, viewport, zoom, gap,
            )
        noise = float(np.median(residual_px[inliers]))
        if not perspective and confidence >= 0.35 and translation @ translation >= 7 ** 2:
            local_points, local_tracked = self._foreground_tracks(previous, gray, affine)
            if len(local_points):
                # Prefer finer correspondences at corners both passes sampled.
                distance_sq = np.square(points[:, None] - local_points).sum(axis=2)
                keep = (distance_sq >= 2 ** 2).all(axis=1)
                points = np.concatenate((points[keep], local_points))
                tracked = np.concatenate((tracked[keep], local_tracked))
                residual = tracked - (points @ linear.T + intercept)
                residual_px = np.sqrt(np.square(residual).sum(axis=1))
        clusters = self._clusters(points, tracked, residual, residual_px, noise, affine, viewport, gap)
        return camera, corridor, clusters, perspective

    def _foreground_tracks(self, previous, gray, affine):
        height, width = gray.shape
        stabilized = cv2.warpAffine(
            gray, affine, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        changed = cv2.compare(cv2.blur(cv2.absdiff(previous, stabilized), (5, 5)), 19, cv2.CMP_GT)
        corners = cv2.goodFeaturesToTrack(previous, 56, 0.02, 4, mask=changed, blockSize=5)
        if corners is not None:
            camera_xy = corners[:, 0] @ affine[:, :2].T + affine[:, 2]
            corners = corners[((camera_xy >= 5) & (camera_xy < (width - 5, height - 5))).all(axis=1)]
        return self._correspondences(previous, gray, corners, local=True)

    def _clusters(self, points, tracked, residual, residual_px, noise, affine, viewport, gap):
        moving = residual_px > max(1.2, min(2.7, 3.5 * noise))
        if moving.sum() < 4:
            return ()
        points, tracked, residual = points[moving], tracked[moving], residual[moving]
        speeds = residual_px[moving]
        distances = np.sqrt(np.square(tracked[:, None] - tracked).sum(axis=2))
        velocity_delta = np.square(residual[:, None] - residual).sum(axis=2)
        tolerance = 2.0 + 0.26 * distances + 0.16 * np.minimum(speeds[:, None], speeds)
        neighbors = (distances <= max(9.0, float(viewport.max()) * 0.055)) & (velocity_delta <= tolerance ** 2)

        remaining = np.ones(len(points), dtype=bool)
        clusters = []
        previous = {cluster.cid: cluster for cluster in self._previous_clusters}
        for seed in np.flatnonzero(remaining):
            if not remaining[seed]:
                continue
            component = [seed]
            remaining[seed] = False
            for member in component:
                adjacent = np.flatnonzero(neighbors[member] & remaining)
                remaining[adjacent] = False
                component.extend(adjacent)
            if len(component) < 4:
                continue

            positions, current, vectors = points[component], tracked[component], residual[component]
            low = np.maximum(0.0, current.min(axis=0) - 2.0)
            high = np.minimum(viewport, current.max(axis=0) + 2.0)
            center = (low + high) * 0.5
            x, y = center / viewport
            w, h = (high - low) / viewport
            normalized = vectors / viewport / gap
            vx, vy = np.median(normalized, axis=0)
            magnitude = float(np.median(np.sqrt(np.square(normalized).sum(axis=1))))

            # The isotropic component of divergence is the fractional linear growth rate.
            local = positions - positions.mean(axis=0)
            spread = float(np.square(local).sum())
            growth = float((local * vectors).sum()) / spread if spread > 1.0 else 0.0
            if abs(growth) * (spread / len(component)) ** 0.5 <= 0.25:
                growth = 0.0
            rate = growth * self._fps / gap
            ttc = 1.0 / rate if rate > 0 else None

            best_id = None
            best_distance = max(12.0, float((high - low).max()) * 0.6)
            for cid, old in previous.items():
                old_center = np.array([old.x, old.y]) * viewport
                predicted = affine[:, :2] @ old_center + affine[:, 2]
                predicted += np.array([old.vx, old.vy]) * viewport * gap
                dx, dy = center - predicted
                distance = (dx * dx + dy * dy) ** 0.5
                if distance < best_distance:
                    best_id, best_distance = cid, distance
            if best_id is None:
                best_id = self._next_cid
                self._next_cid += 1
            else:
                del previous[best_id]
            clusters.append(ResidualCluster(
                best_id, float(x), float(y), float(w), float(h), float(vx), float(vy), magnitude, rate, ttc,
            ))
        return tuple(clusters)

    @staticmethod
    def _corridor(gray, points, flow, inliers, viewport, zoom, gap) -> tuple[bool, CorridorEstimate | None]:
        speed = np.sqrt(np.square(flow).sum(axis=1))
        usable = speed >= 0.85
        if usable.sum() < 12:
            return False, None
        points, flow, speed = points[usable], flow[usable], speed[usable]
        directions = flow / speed[:, None]
        normals = directions[:, ::-1].copy()
        normals[:, 0] *= -1
        weights = np.where(inliers[usable], 1.0, 0.45).astype(np.float32)
        weights *= np.minimum(speed / 2.5, 1.0)
        offsets = (normals * points).sum(axis=1)

        # Intersect the weighted flow lines, then downweight lines that miss the focus.
        for _ in range(3):
            weighted = normals.T * weights
            system = weighted @ normals
            a, b, c = system[0, 0], system[0, 1], system[1, 1]
            determinant = a * c - b * b
            if determinant <= 0.022 * (a + c) ** 2:
                return False, None
            u, v = weighted @ offsets
            focus = np.array([(c * u - b * v) / determinant, (a * v - b * u) / determinant])
            error = np.abs(normals @ focus - offsets)
            weights *= np.minimum(1.0, (0.035 * viewport.max()) / np.maximum(error, 0.01))

        vanishing = focus / viewport
        if ((vanishing < 0.0) | (vanishing > 1.0)).any():
            return False, None
        radii = points - focus
        radius = np.sqrt(np.square(radii).sum(axis=1))
        outward = (flow * radii).sum(axis=1)
        aligned = (radius >= 6.0) & (outward >= 0.92 * speed * radius)
        support = float(aligned.mean())
        if support < 0.64:
            return False, None
        expansion = outward[aligned] / np.square(radius[aligned]) / gap
        if np.median(expansion) < (0.004 if zoom >= 0.012 else 0.009):
            return False, None

        # Project lower-half radial tracks onto a scanline near the bottom of the view.
        road = aligned & (radii[:, 1] >= viewport[1] * 0.08)
        near_y = min(viewport[1] * 0.97, max(viewport[1] * 0.86, focus[1] + viewport[1] * 0.15))
        near_x = (focus[0] + (near_y - focus[1]) * radii[road, 0] / radii[road, 1]) / viewport[0]
        left = near_x[near_x < vanishing[0] - 0.035]
        right = near_x[near_x > vanishing[0] + 0.035]
        if min(left.size, right.size) < 3:
            return True, None
        left_edge = max(0.0, float(np.quantile(left, 0.45)))
        right_edge = min(1.0, float(np.quantile(right, 0.55)))
        left_edge, right_edge = SparseFlowTracker._lane_edges(gray, focus, near_y, left_edge, right_edge)
        confidence = support * min(1.0, min(left.size, right.size) / 9)
        return True, CorridorEstimate(
            float(vanishing[0]), float(vanishing[1]), left_edge, right_edge,
            left_edge + right_edge - 1.0, confidence,
        )

    @staticmethod
    def _lane_edges(gray, focus, near_y, left_edge, right_edge) -> tuple[float, float]:
        # Edge pixels on the same ray vote for the same near-field x across depth bands.
        height, width = gray.shape
        top = int(focus[1] + 0.14 * height)
        if height - top < 12:
            return left_edge, right_edge
        rows, columns = np.nonzero(cv2.Canny(gray[top:], 55, 125))
        projection = focus[0] + (near_y - focus[1]) * (columns - focus[0]) / (rows + top - focus[1])
        bins = np.rint(projection).astype(np.int32)
        valid = (bins >= 0) & (bins < width)
        bands = rows[valid] * 4 // (height - top)
        histogram = np.bincount(bins[valid] + bands * width, minlength=4 * width)
        histogram = cv2.boxFilter(histogram.reshape(4, width).astype(np.float32), -1, (7, 1),
                                 normalize=False, borderType=cv2.BORDER_CONSTANT)
        scores = np.sqrt(histogram).sum(axis=0)
        split_left = max(0, int(focus[0] - 0.07 * width))
        split_right = min(width, int(focus[0] + 0.07 * width))
        bounds = [left_edge, right_edge]
        for index, (low, high) in enumerate(((0, split_left), (split_right, width))):
            if high > low:
                peak = low + int(np.argmax(scores[low:high]))
                if scores[peak] >= max(8.0, 1.35 * float(np.median(scores[low:high]))):
                    bounds[index] = peak / width
        return bounds[0], bounds[1]


class AsyncFlowWorker:
    """Run one tracker on a daemon using an overwrite-only pending slot.

    Offer increasing frame numbers within each episode and increasing epochs.
    Offered images are borrowed. Keep each capture buffer unchanged after
    offering it, or supply an owned copy when the producer reuses its buffer.
    """

    def __init__(self, tracker: SparseFlowTracker | None = None) -> None:
        self._tracker = SparseFlowTracker() if tracker is None else tracker
        self._condition = threading.Condition()
        self._pending_image: np.ndarray | None = None
        self._snapshot: FlowSnapshot | None = None
        self._episode_epoch: int | None = None
        self._last_offered: int | None = None
        self._generation = 0
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="sparse-flow", daemon=True)
        self._thread.start()

    def offer(self, frame: int, episode_epoch: int, bgr_or_gray: np.ndarray) -> None:
        with self._condition:
            if self._closed or (self._episode_epoch is not None and episode_epoch < self._episode_epoch):
                return
            if self._episode_epoch != episode_epoch:
                self._invalidate_locked(episode_epoch)
            if self._last_offered is not None and frame <= self._last_offered:
                return
            self._last_offered = frame
            if self._pending_image is None:
                self._condition.notify()
            self._pending_image = bgr_or_gray

    def poll(self, current_frame: int, episode_epoch: int, max_age_frames: int = 10) -> FlowSnapshot | None:
        with self._condition:
            snapshot = self._snapshot
            if snapshot is None or snapshot.episode_epoch != episode_epoch:
                return None
            age = current_frame - snapshot.source_frame
            if age > max_age_frames:
                self._snapshot = None
                return None
            return snapshot if age >= 0 else None

    def invalidate_epoch(self, episode_epoch: int | None = None) -> None:
        with self._condition:
            self._invalidate_locked(episode_epoch)
            self._condition.notify()

    def _invalidate_locked(self, episode_epoch: int | None) -> None:
        self._generation += 1
        self._episode_epoch = episode_epoch
        self._last_offered = None
        self._pending_image = None
        self._snapshot = None

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._invalidate_locked(None)
            self._condition.notify()
        self._thread.join()

    def _run(self) -> None:
        tracker_generation = 0
        while True:
            with self._condition:
                while (not self._closed and self._pending_image is None
                       and self._generation == tracker_generation):
                    self._condition.wait()
                if self._closed:
                    break
                generation = self._generation
                frame = self._last_offered
                episode_epoch = self._episode_epoch
                image = self._pending_image
                self._pending_image = None
            if generation != tracker_generation:
                self._tracker.reset()
                tracker_generation = generation
            if image is None or frame is None or episode_epoch is None:
                continue
            try:
                snapshot = self._tracker.update(frame, episode_epoch, image)
            except (ValueError, cv2.error):
                self._tracker.reset()
                snapshot = None
            del image
            if snapshot is not None and snapshot.source_frame == frame and snapshot.episode_epoch == episode_epoch:
                with self._condition:
                    if generation == self._generation and not self._closed:
                        self._snapshot = snapshot
        self._tracker.reset()
