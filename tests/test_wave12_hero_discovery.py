"""Deterministic receipt-aligned discovery tests using generated pixels."""

from dataclasses import FrozenInstanceError
from time import perf_counter_ns
import unittest
from unittest.mock import patch

import numpy as np

from src.game_compiler.contracts import FrameStamp
from src.game_compiler.hero_discovery import ActionHeroDiscoverer, DiscoveredControl, DiscoveredHero


HEIGHT, WIDTH = 180, 320
SPRITE_SIZE = (14, 12)


def _sprite(
    center: tuple[int, int], *, size: tuple[int, int] = SPRITE_SIZE,
    background: np.ndarray | None = None,
) -> np.ndarray:
    frame = np.full((HEIGHT, WIDTH), 32, dtype=np.uint8) if background is None else background.copy()
    x, y = center
    w, h = size
    frame[y - h // 2:y + h // 2, x - w // 2:x + w // 2] = 215
    return frame


def _scroll(frame: int, center: tuple[int, int], dx: int = 3) -> np.ndarray:
    stripes = np.where(np.arange(WIDTH) % 19 < 8, 94, 28).astype(np.uint8)
    background = np.broadcast_to(np.roll(stripes, dx * frame), (HEIGHT, WIDTH))
    pixels = _sprite(center, background=background)
    if frame % 2:
        pixels[9:23, 10:30] = 255
    return pixels


class ActionHeroDiscovererTests(unittest.TestCase):
    def setUp(self):
        self.discoverer = ActionHeroDiscoverer()
        self.frame = 0

    def observe(self, before, after, key=None, **flags):
        self.frame += 1
        return self.discoverer.observe_transition(
            before, after, key=key, stamp=FrameStamp(1, 1, self.frame), **flags,
        )

    def assert_hero_at(self, x, y):
        hero = self.discoverer.hero
        self.assertIsInstance(hero, DiscoveredHero)
        self.assertAlmostEqual(hero.cx, x / WIDTH, delta=0.05)
        self.assertAlmostEqual(hero.cy, y / HEIGHT, delta=0.05)
        self.assertGreater(hero.w, 0)
        self.assertGreater(hero.h, 0)
        self.assertLessEqual(hero.w, 1)
        self.assertLessEqual(hero.h, 1)
        self.assertGreaterEqual(hero.confidence, 0.75)
        self.assertLessEqual(hero.confidence, 1)
        self.assertGreaterEqual(hero.evidence_trials, 2)
        self.assertEqual((hero.episode_epoch, hero.scene_epoch), (1, 1))
        self.assertEqual(hero.source_frame, self.frame)
        return hero

    def assert_control(self, key, role, dx, dy):
        control = self.discoverer.controls[key]
        self.assertIsInstance(control, DiscoveredControl)
        self.assertEqual((control.key, control.role), (key, role))
        self.assertAlmostEqual(control.dx_norm, dx / WIDTH, delta=0.01)
        self.assertAlmostEqual(control.dy_norm, dy / HEIGHT, delta=0.01)
        self.assertGreaterEqual(control.confidence, 0.75)
        self.assertLessEqual(control.confidence, 1)
        self.assertGreaterEqual(control.trials, 2)
        self.assertEqual(control.verified_frame, self.frame)
        return control

    def test_static_background_discovers_four_cardinal_keys(self):
        x, y = 140, 84
        before = _sprite((x, y))
        self.observe(before, before, is_neutral=True)
        for key, role, dx, dy in (
            ("ArrowRight", "move_right", 8, 0),
            ("ArrowLeft", "move_left", -8, 0),
            ("ArrowUp", "move_up", 0, -8),
            ("ArrowDown", "move_down", 0, 8),
        ):
            for _ in range(2):
                x, y = x + dx, y + dy
                after = _sprite((x, y))
                self.observe(before, after, key)
                before = after
            hero = self.assert_hero_at(x, y)
            control = self.assert_control(key, role, dx, dy)
        self.assertEqual(set(self.discoverer.controls), {"ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown"})
        with self.assertRaises(FrozenInstanceError):
            hero.cx = 0
        with self.assertRaises(FrozenInstanceError):
            control.trials = 0

    def test_scroll_and_blink_are_neutral_until_hero_moves(self):
        x, y = 126, 110
        before = _scroll(0, (x, y))
        for step in range(1, 11):
            x += 3
            after = _scroll(step, (x, y))
            neutral = step <= 6
            self.observe(
                before, after, None if neutral else "Dummy",
                is_neutral=neutral, bg_dx_norm=3 / WIDTH,
            )
            before = after
        self.assertIsNone(self.discoverer.hero)
        self.assertEqual(self.discoverer.controls, {})

        for step in (11, 12):
            x += 3 + 9
            after = _scroll(step, (x, y))
            self.observe(before, after, "ArrowRight", bg_dx_norm=3 / WIDTH)
            before = after
        self.assert_hero_at(x, y)
        self.assert_control("ArrowRight", "move_right", 9, 0)
        self.assertNotIn("Dummy", self.discoverer.controls)

    def test_separates_nearby_blink_from_two_movement_receipts(self):
        frames = [_sprite((x, 84)) for x in (120, 128, 136)]
        frames[1][76:92, 160:184] = 215
        for before, after in zip(frames, frames[1:]):
            self.assertEqual(len(self.discoverer._candidate_bounds(before != after)), 1)
            self.observe(before, after, "D")
            self.assertEqual(self.discoverer.last_candidate_count, 2)
        self.assert_hero_at(136, 84)
        self.assert_control("D", "move_right", 8, 0)

    def test_discrete_tile_steps_promote_observed_directions(self):
        x, y = 98, 54
        size = (18, 18)
        before = _sprite((x, y), size=size)
        for key, role, dx, dy in (
            ("J", "move_right", 24, 0),
            ("K", "move_down", 0, 24),
        ):
            for _ in range(2):
                x, y = x + dx, y + dy
                after = _sprite((x, y), size=size)
                self.observe(before, after, key)
                before = after
            self.assert_hero_at(x, y)
            self.assert_control(key, role, dx, dy)

    def test_numpy_only_fractional_camera_with_dark_sprite(self):
        height, width = 90, 160
        y, x = np.indices((height, width), dtype=np.float32)

        def render(frame):
            camera_x, camera_y = frame * 0.5, frame * -0.5
            cx, cy = 62 + camera_x + 6 * max(0, frame - 4), 45 + camera_y
            background = 155 + 30 * np.sin((x - camera_x) * 0.3)
            opacity = np.clip(6 - np.abs(x + 0.5 - cx) + 0.5, 0, 1)
            opacity *= np.clip(5 - np.abs(y + 0.5 - cy) + 0.5, 0, 1)
            image = np.rint(background * (1 - opacity) + 24 * opacity).astype(np.uint8)
            return np.stack([image + 5, image, image - 5], axis=2)

        with patch("src.game_compiler.hero_discovery.cv2", None):
            before = render(0)
            for frame in range(1, 7):
                after = render(frame)
                self.observe(
                    before, after, None if frame <= 4 else "K",
                    is_neutral=frame <= 4, bg_dx_norm=0.5 / width, bg_dy_norm=-0.5 / height,
                )
                before = after
        hero = self.discoverer.hero
        self.assertIsInstance(hero, DiscoveredHero)
        self.assertAlmostEqual(hero.cx, 77 / width, delta=0.05)
        self.assertAlmostEqual(hero.cy, 42 / height, delta=0.05)
        control = self.discoverer.controls["K"]
        self.assertEqual(control.role, "move_right")
        self.assertAlmostEqual(control.dx_norm, 6 / width, delta=0.01)
        self.assertAlmostEqual(control.dy_norm, 0, delta=0.01)

    def test_localized_action_burst_near_confirmed_hero(self):
        for x in (128, 136):
            self.observe(_sprite((x - 8, 84)), _sprite((x, 84)), "D")
        self.assert_hero_at(136, 84)

        before = _sprite((136, 84))
        self.observe(before, before, is_neutral=True)
        for offset in (0, 2):
            after = before.copy()
            after[81:87, 147 + offset:155 + offset] = 255
            self.observe(before, after, "Space")
            if offset == 0:
                self.assertNotIn("Space", self.discoverer.controls)
                self.observe(before, before, is_neutral=True)
        self.assert_control("Space", "action_btn", 0, 0)
        hero = self.discoverer.hero
        self.assertAlmostEqual(hero.cx, 136 / WIDTH, delta=0.05)
        self.assertAlmostEqual(hero.cy, 84 / HEIGHT, delta=0.05)

        blink = before.copy()
        blink[94:100, 143:150] = 255
        self.observe(before, blink, is_neutral=True)
        for _ in range(2):
            self.observe(blink, before, is_neutral=True)
            self.observe(before, blink, "Dummy")
        self.assertNotIn("Dummy", self.discoverer.controls)

    def test_ineligible_frames_do_not_count_as_independent_trials(self):
        first = _sprite((120, 84))
        second = _sprite((128, 84))
        third = _sprite((136, 84))
        invalid = ("duplicate_stamp", "duplicate_picture_pair", "duplicate_after", "unchanged",
                   "reused_picture", "scene_cut")
        for name in invalid:
            with self.subTest(name=name):
                self.discoverer.on_new_game()
                if name == "duplicate_stamp":
                    self.observe(first, second, "D")
                    self.discoverer.observe_transition(
                        second, third, key="D", stamp=FrameStamp(1, 1, self.frame),
                    )
                elif name == "duplicate_picture_pair":
                    self.observe(first, second, "D")
                    self.observe(first.copy(), second.copy(), "D")
                elif name == "duplicate_after":
                    self.observe(first, second, "D")
                    self.observe(_sprite((112, 84)), second.copy(), "D")
                else:
                    before = second if name == "unchanged" else first
                    flags = {} if name == "unchanged" else {name: True}
                    self.observe(before, second, "D", **flags)
                    self.observe(first, second, "D")
                self.assertIsNone(self.discoverer.hero)
                self.assertEqual(self.discoverer.controls, {})
                self.observe(second, third, "D")
                self.assert_hero_at(136, 84)
                self.assert_control("D", "move_right", 8, 0)

    def test_restart_invalidates_hero_and_unconfirmed_trials(self):
        first = _sprite((120, 84))
        second = _sprite((128, 84))
        third = _sprite((136, 84))
        self.observe(first, second, "D")
        self.discoverer.on_restart()
        self.observe(second, third, "D")
        self.assertIsNone(self.discoverer.hero)
        self.assertEqual(self.discoverer.controls, {})
        fourth = _sprite((144, 84))
        self.observe(third, fourth, "D")
        self.assert_hero_at(144, 84)
        self.discoverer.on_restart()
        self.assertIsNone(self.discoverer.hero)

    def test_32_new_games_do_not_reuse_any_prior_evidence(self):
        background = np.full((HEIGHT, WIDTH), 32, dtype=np.uint8)
        neutral_flash = background.copy()
        neutral_flash[24:144, 60:250] = 255
        for game in range(32):
            with self.subTest(game=game):
                self.discoverer.on_new_game()
                self.frame = 0
                self.assertIsNone(self.discoverer.hero)
                self.assertEqual(self.discoverer.controls, {})
                x, y = 82 + (game % 8) * 18, 42 + (game // 8) * 27
                frames = [_sprite((x + dx, y)) for dx in (0, 8, 16)]
                self.observe(frames[0], frames[1], "D")
                self.assertIsNone(self.discoverer.hero)
                self.assertEqual(self.discoverer.controls, {})
                self.observe(frames[1], frames[2], "D")
                self.assert_hero_at(x + 16, y)
                self.assert_control("D", "move_right", 8, 0)
                self.observe(background, neutral_flash, is_neutral=True)
                self.observe(frames[0], frames[1], "Q")
                self.observe(frames[1], frames[2], "Q")
                self.assertNotIn("Q", self.discoverer.controls)

    def test_cpu_p95_180x320_over_120_transitions(self):
        x, y = 58, 78
        before = np.repeat(_scroll(0, (x, y), dx=1)[..., None], 3, axis=2)
        transitions = []
        for frame in range(1, 137):
            right = (frame - 1) % 8 < 4
            neutral = frame <= 8
            x += 1 if neutral else (8 if right else -6)
            after = np.repeat(_scroll(frame, (x, y), dx=1)[..., None], 3, axis=2)
            key = None if neutral else ("D" if right else "A")
            transitions.append((before, after, key, FrameStamp(1, 1, frame)))
            before = after

        for before, after, key, stamp in transitions[:16]:
            self.discoverer.observe_transition(
                before, after, key=key, stamp=stamp, bg_dx_norm=1 / WIDTH, is_neutral=key is None,
            )

        elapsed_ms = []
        for before, after, key, stamp in transitions[16:]:
            start = perf_counter_ns()
            self.discoverer.observe_transition(before, after, key=key, stamp=stamp, bg_dx_norm=1 / WIDTH)
            elapsed_ms.append((perf_counter_ns() - start) / 1_000_000)
        self.assertEqual(len(elapsed_ms), 120)
        self.assertEqual(set(self.discoverer.controls), {"A", "D"})
        p95 = float(np.percentile(elapsed_ms, 95))
        print(f"\nWave 12.8 CPU P95 (180x320, 120 transitions): {p95:.3f} ms")
        self.assertLess(p95, 2.5)


if __name__ == "__main__":
    unittest.main()
