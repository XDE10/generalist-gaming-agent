"""Wave 15 hotfix: an uncertain bootstrap ends after sustained live, non-blocking gameplay."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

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


if __name__ == "__main__":
    unittest.main()
