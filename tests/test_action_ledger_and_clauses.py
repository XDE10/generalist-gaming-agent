"""Boundary tests mandated by Round 2 consensus with Codex GPT-6.2 Sol."""
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from src.action_ledger import ActionLedger, direction_from_keys
from src.neural_virtual_mod import NeuralVirtualMod
from src.ocr_helper import OCRBox
from src.ui_bootstrap import UIBootstrapEngine, parse_brief_clauses


def _jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class ActionLedgerBoundaryTests(unittest.TestCase):
    def test_four_frame_pulse_release_boundary_preserves_pre_draw_action(self):
        """Reproduces the exact hero_lock_turns=0 bug found by 6.2 Sol:
        pulse runs on [4, 8), releases at frame 8. At obs(f=8), held=[] and
        program=[8, 208) empty, yet frames 5..8 pixels were drawn BEFORE frame-8 release.
        """
        ledger = ActionLedger()
        obs0 = SimpleNamespace(elapsed_s=0.0, frame=0, held={"keys": [], "buttons": [], "pointer": None}, program=[], last_action={}, info={"grid_frames": 4})
        ledger.on_observation(obs0)

        # At f=4, pulse starts: [4, 8) ArrowRight, [8, 208) []
        obs4 = SimpleNamespace(
            elapsed_s=0.2,
            frame=4,
            held={"keys": ["ArrowRight"], "buttons": [], "pointer": None},
            program=[
                {"keys": ["ArrowRight"], "buttons": [], "x": None, "y": None, "start_frame": 4, "end_frame": 8},
                {"keys": [], "buttons": [], "x": None, "y": None, "start_frame": 8, "end_frame": 208},
            ],
            last_action={"tool": "sequence", "ok": True, "frame": 4},
            info={"grid_frames": 4},
        )
        ledger.on_observation(obs4)

        # At f=8, release has just taken effect in held/program, but frames 5..8 pixels were drawn under ArrowRight!
        obs8 = SimpleNamespace(
            elapsed_s=0.4,
            frame=8,
            held={"keys": [], "buttons": [], "pointer": None},
            program=[
                {"keys": [], "buttons": [], "x": None, "y": None, "start_frame": 8, "end_frame": 208},
            ],
            last_action={"tool": "skip", "ok": True, "frame": 8},
            info={"grid_frames": 4},
        )
        ledger.on_observation(obs8)

        for f in (5, 6, 7, 8):
            pre = ledger.pre_input(f)
            self.assertTrue(pre.keys_known, f"frame {f} should be known")
            self.assertEqual(pre.keys, ("ArrowRight",), f"frame {f} pre_input lost ArrowRight!")
        self.assertEqual(ledger.post_input(8).keys, ())
        ax, ay, ratio = ledger.interval_direction_exposure(4, 8)
        self.assertAlmostEqual(ax, 1.0)
        self.assertAlmostEqual(ay, 0.0)
        self.assertAlmostEqual(ratio, 1.0)

    def test_refused_action_keeps_prior_program_and_pointer_inheritance(self):
        ledger = ActionLedger()
        ledger.on_observation(SimpleNamespace(elapsed_s=0.0, frame=0, held={"keys": [], "buttons": [], "pointer": [100, 200]}, program=[], last_action={}, info={"grid_frames": 4}))
        ledger.on_observation(SimpleNamespace(
            elapsed_s=0.2, frame=4,
            held={"keys": ["w"], "buttons": ["left"], "pointer": [300, 400]},
            program=[{"keys": ["w"], "buttons": ["left"], "x": None, "y": None, "start_frame": 4, "end_frame": 12}],
            last_action={"tool": "sequence", "ok": True, "frame": 4},
            info={"grid_frames": 4},
        ))
        # Refused reply at f=8 leaves program running, pointer inherited
        ledger.on_observation(SimpleNamespace(
            elapsed_s=0.4, frame=8,
            held={"keys": ["w"], "buttons": ["left"], "pointer": [300, 400]},
            program=[{"keys": ["w"], "buttons": ["left"], "x": None, "y": None, "start_frame": 4, "end_frame": 12}],
            last_action={"tool": "click", "ok": False, "frame": 8},
            info={"grid_frames": 4},
        ))
        st = ledger.pre_input(7)
        self.assertEqual(st.keys, ("w",))
        self.assertEqual(st.buttons, ("left",))
        self.assertEqual(st.pointer, (300, 400))
        self.assertEqual(ledger.refused_count, 1)

    def test_input_failed_marks_gap_unknown_and_reload_increments_epoch(self):
        ledger = ActionLedger()
        ledger.on_observation(SimpleNamespace(elapsed_s=0.0, frame=0, held={"keys": [], "buttons": [], "pointer": None}, program=[], last_action={}, info={"grid_frames": 4}))
        ledger.on_observation(SimpleNamespace(
            elapsed_s=0.4, frame=8,
            held={"keys": [], "buttons": [], "pointer": None},
            program=[],
            last_action={"tool": "press_key", "ok": True, "frame": 8, "dropped": [{"code": "input_failed"}]},
            info={"grid_frames": 4},
        ))
        self.assertFalse(ledger.pre_input(6).keys_known)
        self.assertEqual(ledger.grid_misses, 1)

        meta = ledger.on_observation(SimpleNamespace(
            elapsed_s=5.6, frame=112,
            held={"keys": [], "buttons": [], "pointer": None},
            program=[],
            last_action={"tool": "skip", "ok": True, "frame": 112, "dropped": [{"code": "reload"}]},
            info={"grid_frames": 4},
        ))
        self.assertTrue(meta["reloaded"])
        self.assertEqual(ledger.epoch, 1)


class ResolutionAndClauseTests(unittest.TestCase):
    def test_1600x900_light_and_heavy_frames_keep_identical_shape(self):
        """Reproduces the 113x200 vs 112x200 shape mismatch on 1600x900 (cavebots/Forge)."""
        mod = NeuralVirtualMod(proc_width=320, max_entities=16)
        dark = np.full((900, 1600, 3), 15, dtype=np.uint8)
        bright = np.full((900, 1600, 3), 220, dtype=np.uint8)
        f0 = _jpeg(dark)
        f1 = _jpeg(bright)
        obs = SimpleNamespace(
            frames=[(0.05, f0), (0.10, f0), (0.15, f1), (0.20, f1)],
            image=f1,
            elapsed_s=0.20,
            frame=4,
            info={"width": 1600, "height": 900, "grid_frames": 4},
            held={"keys": [], "buttons": [], "pointer": None},
            program=[],
            last_action={},
        )
        st = mod.update(obs)
        self.assertTrue(st.scene_cut, "1600x900 scene cut was missed due to light/heavy shape mismatch!")

    def test_clause_parser_isolates_start_vs_gameplay_and_spatial_decoy(self):
        # S08: Space is for jumping AFTER starting by clicking 'light the wick'
        s08 = parse_brief_clauses("Click light the wick. Arrow keys move. Hold up (or Space) to jump higher. Click RETRY or press R.")
        self.assertIn("light the wick", [x.lower() for x in s08.start_clicks])
        self.assertNotIn("Space", s08.start_keys)

        # S11: ENTER is a clickable rune at lower right, NOT pressing Enter key
        s11 = parse_brief_clauses("Click the ENTER rune at the lower right. Arrow keys walk. Click RETRY or press R.")
        self.assertIn("enter", [x.lower() for x in s11.start_clicks])
        self.assertEqual(s11.spatial_hint, "lower_right")
        self.assertNotIn("Enter", s11.start_keys)

        # S10: left click PLAY, avoid center decoy
        s10 = parse_brief_clauses("Click PLAY on the left. Arrow keys step. The center word is not the start. Click RETRY or press R.")
        self.assertTrue(s10.avoid_center)
        self.assertEqual(s10.spatial_hint, "left")

        # S17: press F to start; live screen PRESS J must override stale brief F!
        s17 = parse_brief_clauses("After the loading bar, press F to start and to catch. Click RETRY or press R.")
        self.assertIn("f", s17.start_keys)
        eng = UIBootstrapEngine()
        menu = np.full((180, 320, 3), 25, dtype=np.uint8)
        boxes = [OCRBox(text="PRESS J", conf=0.95, cx=0.5, cy=0.82, w=0.15, h=0.06)]
        cands = eng.build_candidates(
            "After the loading bar, press F to start and to catch.",
            menu,
            960,
            720,
            ocr_boxes=boxes,
        )
        self.assertEqual(cands[0].tool, "press_key")
        self.assertEqual(cands[0].params["key"], "j")


if __name__ == "__main__":
    unittest.main()
