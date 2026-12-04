"""Wave 15 hotfix: an uncertain bootstrap ends after sustained live, non-blocking gameplay."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from src.game_compiler.contracts import FrameStamp, FrameView, TriState
from src.game_compiler.controller import _LIVE_HANDOFF_GRIDS, CompilerController

LIVE = SimpleNamespace(state="gameplay", is_blocking_ui=False, confidence=.86)
MENU = SimpleNamespace(state="title_or_menu", is_blocking_ui=True, confidence=.86)
IDLE = SimpleNamespace(state="gameplay", is_blocking_ui=False, confidence=.72)
STEADY = SimpleNamespace(reused_picture=False, scene_cut=False, death_suspected=False, respawn_suspected=False)


def _ocr(*labels: str) -> SimpleNamespace:
    boxes = tuple(SimpleNamespace(text=label, conf=.95) for label in labels)
    return SimpleNamespace(boxes=boxes, stamp=SimpleNamespace(source_frame=0))


class UncertainLiveHandoffTest(unittest.TestCase):
    def setUp(self) -> None:
        self.controller = CompilerController(None)
        self.addCleanup(self.controller.close)

    def _feed(self, snapshots, *, state=STEADY, ocr=None) -> dict | None:
        for index, snapshot in enumerate(snapshots):
            self.controller._confirm_live_gameplay(snapshot, state, 1, 4 * (index + 1), ocr)
        return self.controller.take_recovery_handoff()

    def test_sustained_live_gameplay_confirms_the_handoff_once(self) -> None:
        self.assertIsNone(self._feed([LIVE] * (_LIVE_HANDOFF_GRIDS - 1)))
        self.controller._uncertain_live_grids = 0
        handoff = self._feed([LIVE] * _LIVE_HANDOFF_GRIDS)
        self.assertIsNotNone(handoff)
        self.assertEqual(handoff["reason"], "live_gameplay_handoff")
        self.assertEqual(handoff["applied_frame"], 4 * _LIVE_HANDOFF_GRIDS)
        self.assertIsNone(self.controller.take_recovery_handoff())
        self.assertEqual(self.controller._turn_counts["ui_live_gameplay_handoffs"], 1)

    def test_menu_idle_or_unstable_grids_reset_the_streak(self) -> None:
        half = _LIVE_HANDOFF_GRIDS // 2
        self.assertIsNone(self._feed([LIVE] * half + [MENU] + [LIVE] * (_LIVE_HANDOFF_GRIDS - 1)))
        self.controller._uncertain_live_grids = 0
        self.assertIsNone(self._feed([LIVE] * half + [IDLE] + [LIVE] * (_LIVE_HANDOFF_GRIDS - 1)))
        self.controller._uncertain_live_grids = 0
        cut = SimpleNamespace(**{**vars(STEADY), "scene_cut": True})
        self.assertIsNone(self._feed([LIVE] * (2 * _LIVE_HANDOFF_GRIDS), state=cut))

    def test_terminal_text_blocks_the_live_handoff(self) -> None:
        self.assertIsNone(self._feed([LIVE] * (2 * _LIVE_HANDOFF_GRIDS), ocr=_ocr("GAME OVER")))

    def _static_sample(self, frame, *, source=None, label="Score 0", applied=16, visible=False, scene=False):
        bootstrap = SimpleNamespace(menu_generation=1, handoff_trace=[{
            "reason": "unverified_scene_change", "menu_gen": 1, "frame": 36,
            "issued_frame": 12, "applied_frame": applied, "control_exit": True,
            "menu_visible": visible,
        }])
        view = FrameView(FrameStamp(1, 2, frame), (800, 800), frozenset(), (),
                         {"scene_changed": TriState.TRUE if scene else TriState.FALSE}, {},
                         {"observation_freshness": {"source_advanced": True}})
        result = SimpleNamespace(stamp=SimpleNamespace(episode_epoch=1, menu_epoch=1,
                                                       source_frame=source or frame),
                                 boxes=(SimpleNamespace(text=label, conf=.95, cx=.10, cy=.08, w=.1, h=.04),))
        self.controller._confirm_static_gameplay(SimpleNamespace(state="unknown", is_blocking_ui=False),
                                                 view, bootstrap, 4, result)
        return self.controller.take_recovery_handoff()

    def test_static_handoff_needs_two_independent_samples_after_receipted_opening(self):
        self.assertIsNone(self._static_sample(40))
        self.assertIsNone(self._static_sample(44, source=40))
        handoff = self._static_sample(48)
        self.assertEqual(handoff["reason"], "static_gameplay_handoff")
        self.assertEqual(handoff["applied_frame"], 16)

    def test_static_handoff_refuses_missing_receipt_retained_menu_and_scene_cut(self):
        for condition in ({"applied": None}, {"visible": True}, {"scene": True}, {"label": "GAME OVER"}):
            with self.subTest(condition=condition):
                self.assertIsNone(self._static_sample(40))
                self.assertIsNone(self._static_sample(44, **condition))
                self.assertIsNone(self._static_sample(48))
                self.controller._reset_recovery()

    def test_static_board_control_needs_matching_text_at_the_same_position(self):
        self.assertIsNone(self._static_sample(40, label="END TURN"))
        handoff = self._static_sample(44, label="END TURN")
        self.assertEqual(handoff["gameplay_signal"], "repeated_post_opening_hud")


if __name__ == "__main__":
    unittest.main()
