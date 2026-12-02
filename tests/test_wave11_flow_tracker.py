"""Synthetic scenes and worker lifecycle checks for the Wave 11 flow tracker."""

from __future__ import annotations

import time
import unittest
from dataclasses import FrozenInstanceError
from threading import Event

import cv2
import numpy as np

from src.game_compiler.flow_tracker import AsyncFlowWorker, FlowCameraMotion, FlowSnapshot, SparseFlowTracker


WIDTH, HEIGHT = 320, 180
VIEWPORT = (WIDTH, HEIGHT)


def _background(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = cv2.resize(rng.integers(28, 110, (23, 40), dtype=np.uint8), VIEWPORT, interpolation=cv2.INTER_CUBIC)
    medium = cv2.resize(rng.integers(0, 100, (45, 80), dtype=np.uint8), VIEWPORT, interpolation=cv2.INTER_LINEAR)
    frame = cv2.addWeighted(coarse, 0.8, medium, 0.45, 0)
    for x, y, radius, intensity in zip(
        rng.integers(3, WIDTH - 3, 410),
        rng.integers(3, HEIGHT - 3, 410),
        rng.integers(1, 4, 410),
        rng.integers(75, 195, 410),
    ):
        cv2.circle(frame, (int(x), int(y)), int(radius), int(intensity), -1)
    return cv2.GaussianBlur(frame, (3, 3), 0.6)


def _actor() -> np.ndarray:
    rng = np.random.default_rng(37)
    sprite = np.full((34, 44), 35, dtype=np.uint8)
    for y in range(3, 31, 7):
        for x in range(3, 41, 7):
            sprite[y:y + 4, x:x + 4] = rng.integers(125, 255)
    return sprite


def _overlay(frame: np.ndarray, actor: np.ndarray, center: tuple[int, int]) -> np.ndarray:
    output = frame.copy()
    h, w = actor.shape
    x, y = center[0] - w // 2, center[1] - h // 2
    output[y:y + h, x:x + w] = actor
    return output


def _warp(frame: np.ndarray, dx: float, dy: float, scale: float = 1.0) -> np.ndarray:
    matrix = np.array([[scale, 0, dx], [0, scale, dy]], dtype=np.float32)
    return cv2.warpAffine(frame, matrix, VIEWPORT, borderMode=cv2.BORDER_REFLECT_101)


def _scrolling_scene(motion: tuple[int, int] = (0, 0)) -> tuple[np.ndarray, np.ndarray]:
    background = _background(10)
    actor = _actor()
    before = _overlay(background, actor, (160, 89))
    after = _overlay(_warp(background, -17, 9), actor, (160 + motion[0], 89 + motion[1]))
    return before, after


def _perspective_scene() -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    rng = np.random.default_rng(30)
    vanishing = (139, 64)
    frame = np.full((HEIGHT, WIDTH), 43, dtype=np.uint8)
    left_edge, right_edge = 43, 280
    road = np.array([vanishing, (right_edge, HEIGHT - 1), (left_edge, HEIGHT - 1)], dtype=np.int32)
    cv2.fillConvexPoly(frame, road, 63)
    for edge in (left_edge, right_edge):
        cv2.line(frame, vanishing, (edge, HEIGHT - 1), 216, 2, cv2.LINE_AA)
    for y in range(75, HEIGHT, 15):
        span = (y - vanishing[1]) / (HEIGHT - 1 - vanishing[1])
        left, right = (round(vanishing[0] + (edge - vanishing[0]) * span) for edge in (left_edge, right_edge))
        cv2.line(frame, (left, y), (right, y), 97, 1, cv2.LINE_AA)
    for x, y, intensity in zip(
        rng.integers(4, WIDTH - 4, 370),
        rng.integers(4, HEIGHT - 4, 370),
        rng.integers(77, 183, 370),
    ):
        cv2.circle(frame, (int(x), int(y)), 2, int(intensity), -1)
    scale = 1.05
    expanded = _warp(frame, (1.0 - scale) * vanishing[0], (1.0 - scale) * vanishing[1], scale)
    actor = _actor()
    grown = cv2.resize(actor, None, fx=1.22, fy=1.22, interpolation=cv2.INTER_LINEAR)
    return _overlay(frame, actor, (190, 122)), _overlay(expanded, grown, (195, 127)), vanishing


def _await_snapshot(worker: AsyncFlowWorker, frame: int, epoch: int) -> FlowSnapshot:
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        snapshot = worker.poll(frame, epoch)
        if snapshot is not None and snapshot.source_frame == frame:
            return snapshot
        time.sleep(0.001)
    raise AssertionError(f"No snapshot for frame {frame} in epoch {epoch}")


class SparseFlowTrackerTests(unittest.TestCase):
    def test_scrolling_separates_stationary_and_independently_moving_actor(self) -> None:
        for motion in ((0, 0), (4, -3)):
            with self.subTest(motion=motion):
                tracker = SparseFlowTracker()
                before, after = _scrolling_scene(motion)
                # Exercise both grayscale and BGR through an input above the working resolution.
                before = cv2.resize(before, (WIDTH * 2, HEIGHT * 2), interpolation=cv2.INTER_NEAREST)
                after = cv2.resize(after, (WIDTH * 2, HEIGHT * 2), interpolation=cv2.INTER_NEAREST)
                self.assertIsNone(tracker.update(0, 6, before))
                snapshot = tracker.update(1, 6, cv2.cvtColor(after, cv2.COLOR_GRAY2BGR))
                self.assertIsNotNone(snapshot)
                self.assertEqual((snapshot.source_frame, snapshot.episode_epoch), (1, 6))
                self.assertTrue(snapshot.scrolling_detected)
                self.assertFalse(snapshot.is_3d_perspective)
                self.assertIsNone(snapshot.corridor)
                self.assertAlmostEqual(snapshot.camera.dx, -17 / WIDTH, delta=0.012)
                self.assertAlmostEqual(snapshot.camera.dy, 9 / HEIGHT, delta=0.015)
                self.assertAlmostEqual(snapshot.camera.zoom, 0.0, delta=0.015)
                self.assertGreater(snapshot.camera.inlier_ratio, 0.5)
                self.assertGreater(snapshot.camera.confidence, 0.0)
                self.assertIsInstance(snapshot.clusters, tuple)
                center_x, center_y = (160 + motion[0]) / WIDTH, (89 + motion[1]) / HEIGHT
                expected_vx, expected_vy = (motion[0] + 17) / WIDTH, (motion[1] - 9) / HEIGHT
                nearby = [c for c in snapshot.clusters if abs(c.x - center_x) < 0.10 and abs(c.y - center_y) < 0.12]
                cluster = min(
                    nearby, key=lambda c: (c.vx - expected_vx) ** 2 + (c.vy - expected_vy) ** 2,
                    default=None,
                )
                self.assertIsNotNone(cluster, "The independently moving foreground was not recovered")
                self.assertAlmostEqual(cluster.vx, expected_vx, delta=0.025)
                self.assertAlmostEqual(cluster.vy, expected_vy, delta=0.020)
                self.assertGreater(cluster.residual_mag, 0.035)
                self.assertGreater(cluster.w * cluster.h, 0.0)
                for obj, attr in ((snapshot, "source_frame"), (snapshot.camera, "dx"), (cluster, "x")):
                    with self.assertRaises(FrozenInstanceError):
                        setattr(obj, attr, 0)

    def test_large_scroll_recovers_sprite_and_normalizes_dropped_frames(self) -> None:
        background = _background(10)
        actor = _actor()
        before = _overlay(background, actor, (160, 89))
        after = _overlay(_warp(background, 44, 0), actor, (164, 86))
        for width in (256, 320):
            with self.subTest(width=width):
                tracker = SparseFlowTracker(width=width)
                self.assertIsNone(tracker.update(0, 6, before))
                snapshot = tracker.update(3, 6, after)
                self.assertTrue(snapshot.scrolling_detected)
                self.assertAlmostEqual(snapshot.camera.dx * WIDTH * 3, 44, delta=1.2)
                self.assertAlmostEqual(snapshot.camera.dy * HEIGHT * 3, 0, delta=1.2)
                cluster = min(snapshot.clusters, key=lambda c: (c.x - 0.5) ** 2 + (c.y - 0.5) ** 2)
                self.assertAlmostEqual(cluster.vx * WIDTH * 3, -40, delta=4.0)
                self.assertAlmostEqual(cluster.vy * HEIGHT * 3, -3, delta=3.0)

    def test_expanding_corridor_and_approaching_obstacle(self) -> None:
        before, after, vanishing = _perspective_scene()
        tracker = SparseFlowTracker()
        self.assertIsNone(tracker.update(1, 0, before))
        snapshot = tracker.update(2, 0, after)
        self.assertIsNotNone(snapshot)
        self.assertAlmostEqual(snapshot.camera.zoom, 0.05, delta=0.025)
        self.assertTrue(snapshot.is_3d_perspective)
        corridor = snapshot.corridor
        self.assertIsNotNone(corridor)
        self.assertAlmostEqual(corridor.vanishing_x, vanishing[0] / WIDTH, delta=0.09)
        self.assertAlmostEqual(corridor.vanishing_y, vanishing[1] / HEIGHT, delta=0.13)
        self.assertLessEqual(0.0, corridor.left_edge_x)
        self.assertLess(corridor.left_edge_x, corridor.vanishing_x)
        self.assertLess(corridor.vanishing_x, corridor.right_edge_x)
        self.assertLessEqual(corridor.right_edge_x, 1.0)
        self.assertAlmostEqual(corridor.left_edge_x, 0.20, delta=0.08)
        self.assertAlmostEqual(corridor.right_edge_x, 0.79, delta=0.08)
        self.assertAlmostEqual(corridor.steering_bias, -0.01, delta=0.10)
        self.assertGreater(corridor.confidence, 0.0)
        with self.assertRaises(FrozenInstanceError):
            corridor.confidence = 0.0
        obstacles = [c for c in snapshot.clusters if abs(c.x - 195 / WIDTH) < 0.13 and abs(c.y - 127 / HEIGHT) < 0.15]
        self.assertTrue(obstacles, "The approaching obstacle was not separated from radial background flow")
        obstacle = max(obstacles, key=lambda c: c.looming_rate)
        self.assertGreater(obstacle.looming_rate, 0.0)
        self.assertIsNotNone(obstacle.ttc_looming_s)
        self.assertGreater(obstacle.ttc_looming_s, 0.0)
        self.assertLess(obstacle.ttc_looming_s, 1.0)
        self.assertAlmostEqual(obstacle.ttc_looming_s, 1.0 / obstacle.looming_rate)

    def test_resets_isolate_32_episodes_and_epoch_changes_rebootstrap(self) -> None:
        tracker = SparseFlowTracker()
        before, after = _scrolling_scene()
        expected_ids: tuple[int, ...] | None = None
        for episode in range(32):
            with self.subTest(episode=episode):
                tracker.reset()
                self.assertIsNone(tracker.update(20, episode, before))
                snapshot = tracker.update(21, episode, after)
                self.assertIsNotNone(snapshot)
                self.assertEqual((snapshot.source_frame, snapshot.episode_epoch), (21, episode))
                self.assertAlmostEqual(snapshot.camera.dx, -17 / WIDTH, delta=0.012)
                cluster_ids = tuple(cluster.cid for cluster in snapshot.clusters)
                self.assertTrue(cluster_ids)
                if expected_ids is None:
                    expected_ids = cluster_ids
                self.assertEqual(cluster_ids, expected_ids)
        self.assertIsNone(tracker.update(0, 32, after))
        self.assertIsNotNone(tracker.update(1, 32, before))
        tracker.reset()
        self.assertIsNone(tracker.update(2, 32, after))

    def test_p95_under_15_ms_for_30_consecutive_frames(self) -> None:
        texture = _background(51)
        actor = _actor()
        frames = [_overlay(_warp(texture, -4 * i, 2 * i), actor, (156, 92)) for i in range(35)]
        tracker = SparseFlowTracker()
        for i, frame in enumerate(frames[:5]):
            tracker.update(i, 0, frame)
        timings_ms = []
        for i, frame in enumerate(frames[5:], start=5):
            start = time.perf_counter()
            snapshot = tracker.update(i, 0, frame)
            timings_ms.append((time.perf_counter() - start) * 1000.0)
            self.assertIsNotNone(snapshot)
            self.assertAlmostEqual(snapshot.camera.dx, -4 / WIDTH, delta=0.009)
            self.assertGreaterEqual(snapshot.compute_ms, 0.0)
        p95 = float(np.percentile(timings_ms, 95))
        self.assertLess(p95, 15.0, f"320×180 flow CPU P95 was {p95:.3f} ms")


class _BlockedTracker:
    def __init__(self) -> None:
        self.started = Event()
        self.release = Event()
        self.processed: list[tuple[int, int]] = []

    def reset(self) -> None:
        pass

    def update(self, frame: int, episode_epoch: int, image: np.ndarray) -> FlowSnapshot:
        self.processed.append((frame, episode_epoch))
        if len(self.processed) == 1:
            self.started.set()
            self.release.wait(3.0)
        return FlowSnapshot(
            frame, episode_epoch, 0.0, FlowCameraMotion(0.0, 0.0, 0.0, 0.0, 1.0, 1.0),
            (), None, False, False,
        )


class _PrimedTracker(SparseFlowTracker):
    def __init__(self) -> None:
        super().__init__()
        self.primed = Event()

    def update(self, frame: int, episode_epoch: int, image: np.ndarray) -> FlowSnapshot | None:
        snapshot = super().update(frame, episode_epoch, image)
        self.primed.set()
        return snapshot


class AsyncFlowWorkerTests(unittest.TestCase):
    def test_expired_future_and_cross_epoch_snapshots_are_rejected(self) -> None:
        before, after = _scrolling_scene()
        tracker = _PrimedTracker()
        worker = AsyncFlowWorker(tracker=tracker)
        try:
            worker.offer(3, 7, before)
            self.assertTrue(tracker.primed.wait(3.0))
            worker.offer(4, 7, after)
            _await_snapshot(worker, 4, 7)
            self.assertEqual(worker.poll(14, 7, max_age_frames=10).source_frame, 4)
            self.assertIsNone(worker.poll(15, 7, max_age_frames=10))
            worker.offer(5, 7, before)
            _await_snapshot(worker, 5, 7)
            self.assertIsNone(worker.poll(3, 7))
            worker.offer(6, 7, after)
            _await_snapshot(worker, 6, 7)
            self.assertIsNone(worker.poll(6, 8))
        finally:
            worker.close()

    def test_latest_slot_and_main_thread_calls_while_worker_is_blocked(self) -> None:
        tracker = _BlockedTracker()
        worker = AsyncFlowWorker(tracker=tracker)
        image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        try:
            worker.offer(1, 5, image)
            self.assertTrue(tracker.started.wait(3.0))
            offers_ms = []
            polls_ms = []
            for frame in range(2, 102):
                start = time.perf_counter()
                worker.offer(frame, 5, image)
                offers_ms.append((time.perf_counter() - start) * 1000.0)
                start = time.perf_counter()
                snapshot = worker.poll(frame, 5)
                polls_ms.append((time.perf_counter() - start) * 1000.0)
                self.assertIsNone(snapshot)
            self.assertLess(float(np.percentile(offers_ms, 95)), 0.2)
            self.assertLess(float(np.percentile(polls_ms, 95)), 0.2)
            tracker.release.set()
            _await_snapshot(worker, 101, 5)
            self.assertEqual(tracker.processed, [(1, 5), (101, 5)])
        finally:
            tracker.release.set()
            worker.close()

    def test_invalidation_drops_pending_frames_and_inflight_snapshots(self) -> None:
        tracker = _BlockedTracker()
        worker = AsyncFlowWorker(tracker=tracker)
        image = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        try:
            worker.offer(1, 9, image)
            self.assertTrue(tracker.started.wait(3.0))
            worker.offer(2, 9, image)
            worker.invalidate_epoch()
            self.assertIsNone(worker.poll(2, 9))
            worker.offer(1, 10, image)
            tracker.release.set()
            _await_snapshot(worker, 1, 10)
            self.assertIsNone(worker.poll(2, 9))
            self.assertEqual(tracker.processed, [(1, 9), (1, 10)])
        finally:
            tracker.release.set()
            worker.close()


if __name__ == "__main__":
    unittest.main()
