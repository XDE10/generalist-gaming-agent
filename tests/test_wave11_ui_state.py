"""Test UI detection and escape feedback with deterministic synthetic frames."""

from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from src.game_compiler import ui_state
from src.game_compiler.contracts import ActionProposal
from src.game_compiler.ui_state import UIStateSnapshot, UIStateTracker


HEIGHT, WIDTH = 180, 320
TITLE_BUTTON = (108, 103, 104, 28)
CONFIRM = (130, 115, 60, 22)
CLOSE = (238, 49, 17, 17)
CARDS = tuple((x, 45, 58, 90) for x in (56, 131, 206))

Box = tuple[int, int, int, int]


def _draw(image: np.ndarray, box: Box, color: int | tuple[int, int, int]) -> None:
    x, y, w, h = box
    image[y:y + h, x:x + w] = color


def _title(button: Box = TITLE_BUTTON) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), 21, dtype=np.uint8)
    _draw(image, button, (217, 232, 198))
    return image


def _playfield(shift: int = 0) -> np.ndarray:
    y, x = np.ogrid[:HEIGHT, :WIDTH]
    tiles = ((x + shift * 4) // 23 + (y + shift * 2) // 17) % 2
    detail = (x * 3 + y * 5 + shift * 9) % 11
    light = (103 + 46 * tiles + detail).astype(np.uint8)
    image = np.stack((light - 11, light, light + 19), axis=2)
    _draw(image, (33 + 13 * shift, 75, 12, 13), (19, 242, 214))
    return image


def _dialog(playfield: np.ndarray, *, close: bool = True) -> np.ndarray:
    image = playfield // 3
    _draw(image, (58, 42, 204, 108), 175)
    _draw(image, (61, 45, 198, 102), 105)
    _draw(image, (96, 73, 128, 4), 175)
    _draw(image, (114, 83, 92, 3), 163)
    _draw(image, CONFIRM, 231)
    if close:
        _draw(image, CLOSE, 220)
    return image


def _choices(playfield: np.ndarray, cards: tuple[Box, ...] = CARDS) -> np.ndarray:
    image = playfield // 3
    for index, (x, y, w, h) in enumerate(cards):
        _draw(image, (x, y, w, h), 212)
        _draw(image, (x + 3, y + 3, w - 6, h - 6), 119 + 7 * index)
        _draw(image, (x + w // 2 - 8, y + h // 4, 16, 14), (211, 169, 131))
        _draw(image, (x + 10, y + h - 18, w - 20, 4), 188)
    return image


def _inside(point: tuple[float, float], box: Box) -> bool:
    px, py = point
    x, y, w, h = box
    return x <= px < x + w and y <= py < y + h


def _point(action: ActionProposal) -> tuple[float, float]:
    return action.params["x"], action.params["y"]


class UIStateTests(unittest.TestCase):
    def assert_click(self, proposal: ActionProposal | None, boxes: tuple[Box, ...]) -> ActionProposal:
        self.assertIsInstance(proposal, ActionProposal)
        assert proposal is not None
        self.assertEqual(proposal.tool, "mouse_click")
        self.assertTrue(any(_inside(_point(proposal), box) for box in boxes), proposal)
        self.assertGreater(proposal.lease_frames, 0)
        return proposal

    def _observe_title(self, tracker: UIStateTracker, image: np.ndarray) -> UIStateSnapshot:
        for frame in range(4):
            snapshot = tracker.observe(frame, image)
        self.assertEqual(snapshot.state, "title_or_menu")
        self.assertTrue(snapshot.is_blocking_ui)
        return snapshot

    def _observe_overlay(
        self, tracker: UIStateTracker, active: np.ndarray, overlay: np.ndarray,
    ) -> UIStateSnapshot:
        self.assertEqual(tracker.observe(0, active, hero_moved=True).state, "gameplay")
        for frame in range(1, 4):
            snapshot = tracker.observe(frame, overlay)
        self.assertTrue(snapshot.is_blocking_ui)
        return snapshot

    def test_title_button_and_transition_to_gameplay(self) -> None:
        tracker = UIStateTracker()
        snapshot = self._observe_title(tracker, _title())
        self.assertEqual(snapshot.frame, 3)
        self.assertGreater(snapshot.static_streak, 0)
        self.assertGreater(snapshot.confidence, 0.5)
        self.assertLessEqual(snapshot.confidence, 1.0)
        self.assertGreaterEqual(snapshot.elapsed_ms, 0.0)
        self.assertTrue(snapshot.screen_hash)
        self.assertLessEqual(len(snapshot.candidates), 12)
        candidate = snapshot.candidates[0]
        self.assertEqual(candidate.kind, "primary_button")
        self.assertTrue(candidate.candidate_id)
        self.assertTrue(_inside((160, 117), candidate.bbox))
        self.assertTrue(_inside(candidate.center_xy, TITLE_BUTTON))
        self.assertLess(abs(candidate.bbox[2] - TITLE_BUTTON[2]), 10)
        self.assertLess(abs(candidate.bbox[3] - TITLE_BUTTON[3]), 8)
        for actual, expected in zip(candidate.norm_xy, (160 / WIDTH, 117 / HEIGHT)):
            self.assertAlmostEqual(actual, expected, delta=0.02)
        self.assertEqual(
            [button.score for button in snapshot.candidates],
            sorted((button.score for button in snapshot.candidates), reverse=True),
        )
        with self.assertRaises(FrozenInstanceError):
            setattr(candidate, "score", 0.0)
        with self.assertRaises(FrozenInstanceError):
            setattr(snapshot, "confidence", 0.0)
        click = self.assert_click(tracker.propose_escape(snapshot), (candidate.bbox,))
        self.assertTrue(_inside(_point(click), TITLE_BUTTON))
        gameplay = tracker.observe(4, _playfield(1), action_taken=click.tool, hero_moved=True)
        self.assertEqual(gameplay.state, "gameplay")
        self.assertFalse(gameplay.is_blocking_ui)
        self.assertNotEqual(gameplay.screen_hash, snapshot.screen_hash)
        self.assertIsNone(tracker.propose_escape(gameplay))

    def test_dimmed_dialog_prefers_confirm_or_close(self) -> None:
        tracker = UIStateTracker()
        active = _playfield()
        snapshot = self._observe_overlay(tracker, active, _dialog(active))
        self.assertEqual(snapshot.state, "modal_dialog")
        self.assertGreater(snapshot.dimmed_border_ratio, 0.25)
        self.assertTrue({"dialog_confirm", "primary_button", "close_icon"} & {
            candidate.kind for candidate in snapshot.candidates
        })
        click = self.assert_click(tracker.propose_escape(snapshot), (CONFIRM, CLOSE))
        gameplay = tracker.observe(4, _playfield(1), action_taken=click.tool, reward_event=True)
        self.assertEqual(gameplay.state, "gameplay")
        self.assertFalse(gameplay.is_blocking_ui)

    def test_reward_at_overlay_onset_keeps_the_prior_playfield_reference(self) -> None:
        tracker = UIStateTracker()
        active = _playfield()
        overlay = _dialog(active)
        tracker.observe(0, active, hero_moved=True)
        self.assertEqual(tracker.observe(1, overlay, reward_event=True).state, "gameplay")
        self.assertEqual(tracker.observe(2, overlay).state, "modal_dialog")

    def test_three_aligned_upgrade_cards(self) -> None:
        tracker = UIStateTracker()
        active = _playfield()
        snapshot = self._observe_overlay(tracker, active, _choices(active))
        self.assertEqual(snapshot.state, "upgrade_choice")
        self.assertGreaterEqual(snapshot.card_count, 3)
        upgrade_cards = [candidate for candidate in snapshot.candidates if candidate.kind == "upgrade_card"]
        self.assertGreaterEqual(len(upgrade_cards), 3)
        self.assertEqual(len({card.candidate_id for card in upgrade_cards}), len(upgrade_cards))
        click = self.assert_click(tracker.propose_escape(snapshot), CARDS)
        self.assertTrue(_inside(_point(click), upgrade_cards[0].bbox))

    def test_upgrade_choices_in_two_by_two_grid(self) -> None:
        active = _playfield()
        cards = ((74, 28, 75, 56), (171, 28, 75, 56), (74, 94, 75, 56), (171, 94, 75, 56))
        tracker = UIStateTracker()
        snapshot = self._observe_overlay(tracker, active, _choices(active, cards))
        self.assertEqual(snapshot.state, "upgrade_choice")
        self.assertGreaterEqual(snapshot.card_count, 4)
        self.assert_click(tracker.propose_escape(snapshot), cards)

    def test_retry_overlay_skips_a_dead_button(self) -> None:
        tracker = UIStateTracker()
        active = _playfield()
        retry = _dialog(active, close=False)
        snapshot = self._observe_overlay(tracker, active, retry)
        self.assertIn(snapshot.state, {"modal_dialog", "game_over_overlay"})
        dead = self.assert_click(tracker.propose_escape(snapshot), (CONFIRM,))
        still = tracker.observe(4, retry, action_taken=dead.tool)
        self.assertEqual(still.screen_hash, snapshot.screen_hash)
        alternate = tracker.propose_escape(still)
        self.assertIsNotNone(alternate)
        assert alternate is not None
        if alternate.tool == "key_press":
            self.assertIn(alternate.params["key"], {"Space", "Enter"})
        else:
            self.assertEqual(alternate.tool, "mouse_click")
            self.assertFalse(_inside(_point(alternate), CONFIRM))
        for frame in range(5, 20):
            still = tracker.observe(frame, retry)
        self.assertIn(still.state, {"modal_dialog", "game_over_overlay"})
        self.assertTrue(still.is_blocking_ui)
        self.assertGreater(still.static_streak, snapshot.static_streak)

    def test_calm_puzzle_with_centered_geometry_stays_gameplay(self) -> None:
        tracker = UIStateTracker()
        puzzle = _title()
        _draw(puzzle, (125, 41, 70, 59), 102)
        for frame in range(25):
            snapshot = tracker.observe(
                frame, puzzle, hero_moved=(frame == 0), score_changed=(frame == 12),
            )
            self.assertEqual(snapshot.state, "gameplay")
            self.assertFalse(snapshot.is_blocking_ui)
            self.assertIsNone(tracker.propose_escape(snapshot))

    def test_sustained_playfield_motion_confirms_gameplay(self) -> None:
        tracker = UIStateTracker()
        for frame in range(8):
            snapshot = tracker.observe(frame, _playfield(frame))
            self.assertFalse(snapshot.is_blocking_ui)
        self.assertEqual(snapshot.state, "gameplay")

    def test_numpy_and_default_backends_agree_on_title_upgrade_and_modal(self) -> None:
        active = _playfield()
        for state, overlay, targets in (
            ("title_or_menu", _title(), (TITLE_BUTTON,)),
            ("upgrade_choice", _choices(active), CARDS),
            ("modal_dialog", _dialog(active), (CONFIRM, CLOSE)),
        ):
            with self.subTest(state=state):
                # Non-integral scaling exercises both resamplers instead of their shared slicing path.
                enlarged = overlay.repeat(4, axis=0).repeat(4, axis=1)[:-1, :-1]
                gameplay = active.repeat(4, axis=0).repeat(4, axis=1)[:-1, :-1]
                scaled = tuple(tuple(4 * edge for edge in box) for box in targets)
                backend_results = []
                for backend in (ui_state._CV2, None):
                    with patch.object(ui_state, "_CV2", backend):
                        tracker = UIStateTracker()
                        if state == "title_or_menu":
                            result = self._observe_title(tracker, enlarged)
                        else:
                            result = self._observe_overlay(tracker, gameplay, enlarged)
                        self.assertEqual(result.state, state)
                        click = self.assert_click(tracker.propose_escape(result), scaled)
                        backend_results.append((result, _point(click)))
                normal, fallback = backend_results
                self.assertEqual(normal[0].card_count, fallback[0].card_count)
                self.assertEqual(normal[0].candidates[0].kind, fallback[0].candidates[0].kind)
                for actual, expected in zip(normal[1], fallback[1]):
                    self.assertAlmostEqual(actual, expected, delta=8)

    def test_grayscale_rgb_bgr_and_alpha_are_supported(self) -> None:
        title = _title()
        alpha = np.full((HEIGHT, WIDTH, 1), 255, dtype=np.uint8)
        for image in (title, title[..., ::-1], title[..., 1], np.concatenate((title, alpha), axis=2)):
            with self.subTest(shape=image.shape, strides=image.strides):
                tracker = UIStateTracker()
                snapshot = self._observe_title(tracker, image)
                self.assert_click(tracker.propose_escape(snapshot), (TITLE_BUTTON,))

    def test_successful_escape_hint_survives_restart_and_respects_allowed_keys(self) -> None:
        tracker = UIStateTracker()
        title = _title()
        snapshot = self._observe_title(tracker, title)
        click = self.assert_click(tracker.propose_escape(snapshot, allowed_keys={"Enter"}), (TITLE_BUTTON,))
        still = tracker.observe(4, title, action_taken=click.tool)
        enter = tracker.propose_escape(still, allowed_keys={"Enter"})
        self.assertIsNotNone(enter)
        assert enter is not None
        self.assertEqual((enter.tool, enter.params["key"]), ("key_press", "Enter"))
        tracker.observe(5, _playfield(), action_taken="Enter", score_changed=True)
        self.assertTrue(tracker._working_hints)

        tracker.on_restart()
        self.assertFalse(tracker._tried)
        snapshot = self._observe_title(tracker, title)
        remembered = tracker.propose_escape(snapshot, allowed_keys={"Enter"})
        self.assertIsNotNone(remembered)
        assert remembered is not None
        self.assertEqual((remembered.tool, remembered.params["key"]), ("key_press", "Enter"))

        tracker.on_restart()
        snapshot = self._observe_title(tracker, title)
        self.assert_click(tracker.propose_escape(snapshot, allowed_keys=set()), (TITLE_BUTTON,))

    def test_keyboard_then_clean_fallback_clicks(self) -> None:
        tracker = UIStateTracker()
        button = (98, 122, 124, 23)
        title = _title(button)
        snapshot = self._observe_title(tracker, title)
        previous = self.assert_click(tracker.propose_escape(snapshot), (button,))
        for frame, key in enumerate(("Space", "Enter", "Escape"), 4):
            snapshot = tracker.observe(frame, title, action_taken=previous.tool)
            proposal = tracker.propose_escape(snapshot)
            self.assertIsNotNone(proposal)
            assert proposal is not None
            self.assertEqual((proposal.tool, proposal.params["key"]), ("key_press", key))
            previous = proposal

        click_points = []
        for frame in (7, 8):
            snapshot = tracker.observe(frame, title, action_taken=previous.tool)
            previous = self.assert_click(tracker.propose_escape(snapshot), ((157, 88, 7, 26),))
            click_points.append(_point(previous))
        self.assertAlmostEqual(click_points[0][1] / HEIGHT, 0.62, delta=0.01)
        self.assertAlmostEqual(click_points[1][1] / HEIGHT, 0.50, delta=0.01)

    def test_small_tried_cache_still_exhausts_a_screen_before_retrying(self) -> None:
        tracker = UIStateTracker(max_tried_entries=1)
        button = (98, 103, 124, 34)
        title = _title(button)
        snapshot = self._observe_title(tracker, title)
        self.assert_click(tracker.propose_escape(snapshot), (button,))
        for frame, key in enumerate(("Space", "Enter", "Escape"), 4):
            proposal = tracker.propose_escape(tracker.observe(frame, title))
            self.assertIsNotNone(proposal)
            assert proposal is not None
            self.assertEqual((proposal.tool, proposal.params["key"]), ("key_press", key))
            self.assertEqual(len(tracker._tried), 1)

        # The lower-center fallback lands on the dead button; the center is clear.
        self.assert_click(tracker.propose_escape(tracker.observe(7, title)), ((159, 89, 3, 3),))
        for frame in range(8, 15):
            self.assertIsNone(tracker.propose_escape(tracker.observe(frame, title)))
        for frame in range(15, 123):
            tracker.observe(frame, title)
        self.assert_click(tracker.propose_escape(tracker.observe(123, title)), (button,))

    def test_bounded_memory_across_32_games_and_12800_frames(self) -> None:
        limit = 4
        tracker = UIStateTracker(max_history=8, max_tried_entries=limit)
        title = _title()[::4, ::4].copy()
        new_title = _title((88, 71, 103, 30))[::4, ::4].copy()
        active = _playfield()[::4, ::4].copy()
        for game in range(32):
            tracker.on_new_game()
            self.assertFalse(tracker._tried, f"game {game}")
            self.assertFalse(tracker._working_hints, f"game {game}")
            peak_entries = 0
            for frame in range(399):
                snapshot = tracker.observe(frame, title if frame < 395 else new_title)
                proposal = tracker.propose_escape(snapshot)
                peak_entries = max(peak_entries, len(tracker._tried))
                self.assertLessEqual(len(tracker._tried), limit, f"game {game}, frame {frame}")
                self.assertLessEqual(len(tracker._working_hints), 64)
            self.assertEqual(peak_entries, limit, f"game {game} never exercised the eviction threshold")
            self.assertTrue(snapshot.is_blocking_ui, f"game {game} inherited a gameplay state")
            self.assertIsNotNone(proposal, f"game {game} had no escape to verify")
            tracker.observe(399, active, hero_moved=True)
            self.assertTrue(tracker._working_hints, f"game {game} never learned an escape")
        tracker.on_new_game()
        self.assertFalse(tracker._tried)
        self.assertFalse(tracker._working_hints)

    def test_observe_and_propose_cpu_p95_under_five_ms(self) -> None:
        active = tuple(_playfield(shift) for shift in range(5))
        cycle = (
            (active[0], True), (active[1], False), (active[2], False), (active[3], False),
            (_dialog(active[3]), False), (_dialog(active[4]), False),
            (_choices(active[3]), False), (_choices(active[4]), False),
        )
        for scale in (1, 4):
            width, height = WIDTH * scale, HEIGHT * scale
            with self.subTest(width=width, height=height):
                inputs = tuple((image.repeat(scale, axis=0).repeat(scale, axis=1), moving) for image, moving in cycle)
                tracker = UIStateTracker()
                timings = []
                blocking_frames = 0
                for frame in range(16 + 120):
                    image, moving = inputs[frame % len(inputs)]
                    started = perf_counter_ns()
                    snapshot = tracker.observe(frame, image, hero_moved=moving)
                    tracker.propose_escape(snapshot)
                    elapsed_ms = (perf_counter_ns() - started) / 1_000_000
                    if frame >= 16:
                        timings.append(elapsed_ms)
                        blocking_frames += snapshot.is_blocking_ui
                p95 = float(np.percentile(timings, 95))
                print(f"\nUI state CPU P95 {width}x{height}: {p95:.3f} ms ({len(timings)} frames)", flush=True)
                self.assertGreater(blocking_frames, 0, "benchmark did not exercise escape proposals")
                self.assertLess(p95, 5.0)


if __name__ == "__main__":
    unittest.main()
