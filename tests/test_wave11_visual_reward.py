"""Exercise visual feedback with synthetic frames and normalized tracks."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.game_compiler import visual_reward
from src.game_compiler.visual_reward import VisualRewardDetector


HEIGHT, WIDTH = 180, 320


def _scene(alternate: bool = False) -> np.ndarray:
    y, x = np.indices((HEIGHT, WIDTH))
    bands = (y // 19) % 2 if alternate else (x // 33) % 2
    gray = (32 + 117 * bands + 12 * ((x // 13 + y // 11) % 2)).astype(np.uint8)
    return np.stack((gray // 2, gray, gray + 24), axis=-1)


def _glyph(image: np.ndarray, digit: int, *, bottom: bool = False) -> np.ndarray:
    glyphs = (
        ("1111", "1001", "1001", "1001", "1111"),
        ("1111", "0001", "1111", "1000", "1111"),
    )
    sprite = np.array([[int(bit) for bit in row] for row in glyphs[digit]], dtype=np.uint8)
    sprite = np.repeat(np.repeat(sprite, 3, axis=0), 3, axis=1)
    output = image.copy()
    row = HEIGHT - 18 if bottom else 3
    output[row:row + 15, 42:54] = (22 + 216 * sprite)[..., None]
    return output


def _flash(image: np.ndarray, *, chromatic: bool = False) -> np.ndarray:
    wide = image.astype(np.uint16)
    if chromatic:
        wide[..., :2] //= 2
        wide[..., 2] = np.minimum(255, wide[..., 2] + 120)
        return wide.astype(np.uint8)
    return ((wide + 255) // 2).astype(np.uint8)


def _events(summaries, kind):
    return [event for summary in summaries for event in summary.events if event.kind == kind]


class VisualRewardTests(unittest.TestCase):
    def assert_no_effect(self, summary) -> None:
        self.assertEqual([event.kind for event in summary.events], ["no_effect"])
        self.assertEqual(summary.events[0].polarity, 0)
        self.assertEqual(summary.reward_signal, 0.0)
        self.assertEqual(summary.harm_signal, 0.0)
        self.assertEqual(summary.novelty_signal, 0.0)

    def test_sparse_bitmap_tick_on_either_edge_is_neutral(self) -> None:
        for bottom in (False, True):
            with self.subTest(bottom=bottom):
                detector = VisualRewardDetector()
                scene = _scene()
                before, after = (_glyph(scene, digit, bottom=bottom) for digit in (0, 1))
                for frame in range(8):
                    self.assert_no_effect(detector.update(frame, before))
                results = [detector.update(frame, after) for frame in range(8, 13)]
                ticks = _events(results, "hud_tick")
                self.assertEqual(len(ticks), 1)
                self.assertEqual(ticks[0].polarity, 0)
                self.assertTrue(all(result.reward_signal == 0.0 for result in results))

    def test_blinking_hud_cell_is_masked_across_restart(self) -> None:
        scene = _scene()
        glyphs = tuple(_glyph(scene, digit) for digit in (0, 1))
        for period in (1, 3):
            with self.subTest(period=period):
                detector = VisualRewardDetector()
                for frame in range(38):
                    self.assert_no_effect(detector.update(frame, glyphs[(frame // period) % 2]))

                detector.on_restart()
                for frame in range(6):
                    self.assert_no_effect(detector.update(frame, glyphs[0]))
                for frame in range(6, 11):
                    self.assert_no_effect(detector.update(frame, glyphs[1]))

    def test_pickup_requires_nearby_nondangerous_track_and_no_global_effect(self) -> None:
        scene = _scene()
        for scenario in ("pickup", "far", "hazard", "flash", "delayed_flash", "cut", "reappears"):
            with self.subTest(scenario=scenario):
                detector = VisualRewardDetector()
                role = "hazard" if scenario == "hazard" else "reward"
                target = {"id": "track-1", "x": 0.52, "y": 0.52, "role": role}
                far, near = (0.34, 0.52), (0.50, 0.52)
                detector.update(0, scene, far, [target], [target])
                contact = far if scenario == "far" else near
                detector.update(1, scene, contact, [target], [target])
                changed = {"flash": _flash(scene), "cut": _scene(True)}.get(scenario, scene)
                results = [detector.update(2, changed, contact, [target], [])]
                reappears = [target] if scenario == "reappears" else []
                delayed_flash = _flash(scene)
                for frame in range(3, 10):
                    image = changed if scenario == "cut" or frame == 3 else scene
                    if scenario == "delayed_flash" and frame in (3, 4):
                        image = delayed_flash
                    results.append(detector.update(frame, image, contact, reappears, reappears))

                pickups = _events(results, "pickup_vanish")
                if scenario == "pickup":
                    self.assertEqual(len(pickups), 1)
                    self.assertEqual(pickups[0].polarity, 1)
                    self.assertGreater(max(result.reward_signal for result in results), 0.0)
                else:
                    self.assertEqual(pickups, [])
                    self.assertTrue(all(result.reward_signal == 0.0 for result in results))

    def test_pickup_is_visible_when_hero_track_overlaps_target(self) -> None:
        detector = VisualRewardDetector()
        scene = _scene()
        hero_xy = (0.5, 0.5)
        hero = SimpleNamespace(eid=1, x=0.5, y=0.5, is_hero=True)
        target = SimpleNamespace(eid=2, x=0.5, y=0.5)
        self.assert_no_effect(detector.update(0, scene, hero_xy, [hero, target], [hero, target]))
        self.assert_no_effect(detector.update(1, scene, hero_xy, [hero, target], [hero]))
        result = detector.update(2, scene, hero_xy, [hero], [hero])
        self.assertEqual(result.events[0].kind, "pickup_vanish")
        self.assertGreater(result.reward_signal, 0.0)

    def test_two_frame_global_flashes_require_recovery_to_confirm_harm(self) -> None:
        scene = _scene()
        for chromatic in (False, True):
            with self.subTest(chromatic=chromatic):
                detector = VisualRewardDetector()
                flash = _flash(scene, chromatic=chromatic)
                self.assert_no_effect(detector.update(0, scene))
                self.assert_no_effect(detector.update(1, flash))
                self.assert_no_effect(detector.update(2, flash))
                recovered = detector.update(3, scene)
                harm = _events([recovered], "screen_flash_harm")
                self.assertEqual(len(harm), 1)
                self.assertEqual(harm[0].polarity, -1)
                self.assertGreater(recovered.harm_signal, 0.0)
                self.assertEqual(recovered.reward_signal, 0.0)
                self.assert_no_effect(detector.update(4, scene))

    def test_four_frame_camera_shake_recovers_as_harm(self) -> None:
        scene = _scene()
        shifted = np.roll(scene, shift=27, axis=1)
        for backend in (visual_reward.cv2, None):
            with self.subTest(numpy_only=backend is None), patch.object(visual_reward, "cv2", backend):
                detector = VisualRewardDetector()
                self.assert_no_effect(detector.update(0, scene))
                for frame in range(1, 5):
                    self.assert_no_effect(detector.update(frame, shifted))
                recovered = detector.update(5, scene)
                self.assertEqual(recovered.events[0].kind, "screen_flash_harm")
                self.assertTrue(recovered.events[0].details["camera_shift"])
                self.assertGreater(recovered.harm_signal, 0.0)

    def test_dark_fade_to_persistent_new_scene_is_neutral(self) -> None:
        for dark_fade in (False, True):
            with self.subTest(dark_fade=dark_fade):
                detector = VisualRewardDetector()
                scene, next_scene = _scene(), _scene(True)
                self.assert_no_effect(detector.update(0, scene))
                if dark_fade:
                    self.assert_no_effect(detector.update(1, np.zeros_like(scene)))
                results = [detector.update(frame, next_scene) for frame in range(2 if dark_fade else 1, 10)]
                transitions = _events(results, "level_transition")
                self.assertEqual(len(transitions), 1)
                self.assertEqual(transitions[0].polarity, 0)
                self.assertEqual(_events(results, "screen_flash_harm"), [])
                self.assertTrue(all(result.reward_signal == 0.0 for result in results))

    def test_level_transition_requires_independent_progress_for_positive_polarity(self) -> None:
        detector = VisualRewardDetector()
        scene, next_scene = _scene(), _scene(True)
        detector.update(0, scene)
        results = [
            detector.update(frame, next_scene, progress_confirmed=(frame == 1))
            for frame in range(1, 8)
        ]
        transitions = _events(results, "level_transition")
        self.assertEqual([event.polarity for event in transitions], [1])
        self.assertEqual(sum(result.reward_signal > 0.0 for result in results), 1)

    def test_static_camera_and_small_background_animation_are_no_effect(self) -> None:
        scene = _scene()
        detector = VisualRewardDetector()
        for frame in range(24):
            image = scene.copy()
            image[66:72, 27 + frame % 5:33 + frame % 5] = 195
            self.assert_no_effect(detector.update(frame, image, (0.5, 0.5)))

    def test_new_grid_cells_accumulate_novelty_and_revisits_are_zero(self) -> None:
        detector = VisualRewardDetector()
        scene = _scene()
        path = [(0.10, 0.10), (0.17, 0.10), (0.23, 0.10), (0.23, 0.17), (0.17, 0.17)]
        first = detector.update(0, scene, path[0])
        self.assert_no_effect(first)
        results = [detector.update(frame, scene, point) for frame, point in enumerate(path[1:], 1)]
        self.assertEqual(len(_events(results, "novelty_progress")), len(path) - 1)
        self.assertTrue(all(0.0 < result.novelty_signal <= 1.0 for result in results))
        self.assertTrue(all(result.reward_signal == 0.0 for result in results))
        for frame, point in enumerate(path[::-1] * 3, len(path)):
            self.assert_no_effect(detector.update(frame, scene, point))

    def test_subcell_hero_jitter_does_not_claim_neighboring_cells(self) -> None:
        detector = VisualRewardDetector()
        scene = _scene()
        for frame in range(10):
            x = 0.499 if frame % 2 == 0 else 0.501
            self.assert_no_effect(detector.update(frame, scene, (x, 0.52)))
        result = detector.update(10, scene, (0.575, 0.52))
        self.assertGreater(result.novelty_signal, 0.0)
        self.assertEqual(result.events[0].details["visited_cells"], 2)

    def test_confidence_threshold_removes_unconfirmed_hud_evidence(self) -> None:
        detector = VisualRewardDetector(min_confidence=0.99)
        scene = _scene()
        before, after = (_glyph(scene, digit) for digit in (0, 1))
        for frame in range(15):
            self.assert_no_effect(detector.update(frame, before if frame < 8 else after))

    def test_fifty_frame_cpu_budget(self) -> None:
        detector = VisualRewardDetector()
        scene = _scene()
        frames = [_glyph(scene, (frame // 9) % 2) for frame in range(58)]
        samples = []
        for frame, image in enumerate(frames):
            hero = (0.15 + (frame % 12) / 25, 0.52)
            summary = detector.update(frame, image, hero)
            self.assertEqual(summary.frame, frame)
            self.assertGreaterEqual(summary.compute_ms, 0.0)
            if frame >= 8:
                samples.append(summary.compute_ms)
        p95_ms = float(np.percentile(samples, 95))
        self.assertEqual(len(samples), 50)
        self.assertLess(p95_ms, 3.0, f"320×180 detector P95 = {p95_ms:.3f} ms")

    def test_thirty_two_game_resets_clear_noise_visits_and_pending_harm(self) -> None:
        detector = VisualRewardDetector()
        scene = _scene()
        glyphs = tuple(_glyph(scene, digit) for digit in (0, 1))
        flash = _flash(scene)
        for game in range(32):
            with self.subTest(game=game):
                detector.reset_game()
                self.assert_no_effect(detector.update(0, glyphs[0], (0.10, 0.10)))
                visited = detector.update(1, glyphs[0], (0.17, 0.10))
                self.assertGreater(visited.novelty_signal, 0.0)

                for frame in range(2, 8):
                    detector.update(frame, glyphs[0])
                results = [detector.update(frame, glyphs[1]) for frame in range(8, 14)]
                self.assertEqual(len(_events(results, "hud_tick")), 1)
                for frame in range(14, 46):
                    detector.update(frame, glyphs[frame % 2])
                self.assert_no_effect(detector.update(46, flash))
                self.assert_no_effect(detector.update(47, flash))

    def test_numpy_fallback_detects_hud_flash_and_scene_change(self) -> None:
        scene = _scene()
        before, after = (_glyph(scene, digit) for digit in (0, 1))
        sequence = [before] * 8 + [after] * 4 + [_flash(after)] * 2 + [after] * 2 + [_scene(True)] * 7
        spec = importlib.util.spec_from_file_location("_visual_reward_without_cv2", visual_reward.__file__)
        fallback = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: fallback, "cv2": None}):
            spec.loader.exec_module(fallback)
            detector = fallback.VisualRewardDetector()
            results = [detector.update(frame, image) for frame, image in enumerate(sequence)]
        self.assertEqual(len(_events(results, "hud_tick")), 1)
        self.assertEqual(len(_events(results, "screen_flash_harm")), 1)
        self.assertEqual(len(_events(results, "level_transition")), 1)
        self.assertTrue(all(result.reward_signal == 0.0 for result in results))


if __name__ == "__main__":
    unittest.main()
