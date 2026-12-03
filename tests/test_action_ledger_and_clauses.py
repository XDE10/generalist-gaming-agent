"""Boundary tests mandated by Round 2 consensus with Codex GPT-6.2 Sol."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from src.action_ledger import ActionLedger, direction_from_keys
from src.neural_virtual_mod import NeuralVirtualMod
from src.ocr_helper import OCRBox
from src.ui_bootstrap import UIBootstrapEngine, parse_brief_clauses

DATA_ROOT = Path(os.environ.get("GGA_ROOT", Path(__file__).resolve().parents[1] / "data")).resolve()
HAS_GGA = (DATA_ROOT / "gga" / "protocol.py").is_file()
if str(DATA_ROOT) not in sys.path:
    sys.path.insert(0, str(DATA_ROOT))


def _jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class ActionLedgerBoundaryTests(unittest.TestCase):
    @staticmethod
    def observation(frame, *, held=None, program=(), receipt=None):
        return SimpleNamespace(
            frame=frame,
            elapsed_s=frame / 20,
            held={"keys": [], "buttons": [], "pointer": None} if held is None else held,
            program=list(program),
            last_action=receipt or {},
            info={"grid_frames": 4},
        )

    def test_receipts_count_only_matching_accepted_tool_and_time(self):
        proper = {"tool": "click", "ok": True, "frame": 8, "received_frame": 6}
        cases = (
            ("accepted", proper, 8, (1, 0, 0), None),
            ("miss", {**proper, "frame": 12, "received_frame": 9}, 12, (0, 1, 0), None),
            ("wrong tool", {**proper, "tool": "skip"}, 8, (0, 0, 0), "tool_mismatch"),
            ("old target", {**proper, "frame": 4}, 8, (0, 0, 0), "stale_or_source_frame"),
            ("old arrival", {**proper, "received_frame": 3}, 8, (0, 0, 0), "stale_or_source_frame"),
            ("refused", {**proper, "ok": False}, 8, (0, 0, 0), "refused_or_unknown_ok"),
            ("drop only", {"dropped": [{"code": "other"}]}, 8, (0, 0, 1), "no_receipt"),
            ("input lost", {**proper, "dropped": [{"code": "input_failed"}]}, 8, (0, 0, 0), "dropped"),
            ("terminal synthetic", {**proper, "frame": 12}, 10, (0, 0, 0), "unobserved_target_frame"),
            ("notice", {**proper, "notice": "defaulted"}, 8, (0, 0, 0), "harness_notice"),
            ("missing arrival", {**proper, "received_frame": None}, 8, (0, 0, 1), "missing_frame"),
            ("invalid arrival", {**proper, "received_frame": 8}, 8, (0, 0, 0), "invalid_frame_order"),
            ("no receipt", {}, 8, (0, 0, 1), "no_receipt"),
        )
        for label, raw, observed, counts, reason in cases:
            with self.subTest(label=label):
                ledger = ActionLedger()
                ledger.on_observation(self.observation(4))
                ledger.record_intent("click", {}, source_frame=4, decision_id=2)
                result = ledger.on_observation(self.observation(observed, receipt=raw))["receipt"]
                self.assertEqual((ledger.receipt_hits, ledger.receipt_misses, ledger.no_receipt_turns), counts)
                self.assertEqual(result["invalid_reason"], reason)
                self.assertEqual(result["matched_decision_id"], 2 if reason is None else None)
                self.assertEqual(result["source_frame"], 4 if reason is None else None)
                self.assertEqual(ledger.obs_skipped_grids, 1 if observed > 8 else 0)

    def test_duplicate_observation_does_not_consume_intent_or_recount_receipt(self):
        ledger = ActionLedger()
        ledger.on_observation(self.observation(4))
        ledger.record_intent("skip", {}, source_frame=4, decision_id=8)
        raw = {"tool": "skip", "ok": True, "frame": 8, "received_frame": 4}
        duplicate = ledger.on_observation(self.observation(4, receipt=raw))
        self.assertEqual(duplicate["receipt"]["invalid_reason"], "duplicate_frame")
        self.assertEqual(ledger.pending_source_frame, 4)
        ledger.on_observation(self.observation(8, receipt=raw))
        ledger.on_observation(self.observation(8, receipt=raw))
        self.assertEqual(ledger.receipt_hits, 1)
        self.assertEqual(ledger.duplicate_frame_turns, 2)

    def test_missing_held_fields_keep_their_individual_knowledge_flags(self):
        ledger = ActionLedger()
        ledger.on_observation(self.observation(4, held={"keys": []}))
        self.assertTrue(ledger.post_input(4).keys_known)
        self.assertFalse(ledger.post_input(4).buttons_known)
        self.assertFalse(ledger.post_input(4).pointer_known)
        ledger.on_observation(self.observation(8, held={"buttons": [], "pointer": None}))
        self.assertTrue(ledger.pre_input(8).keys_known)
        self.assertFalse(ledger.pre_input(8).buttons_known)
        self.assertFalse(ledger.post_input(8).keys_known)
        self.assertTrue(ledger.post_input(8).buttons_known)
        self.assertTrue(ledger.post_input(8).pointer_known)
        ledger.on_observation(self.observation(12))
        self.assertFalse(ledger.pre_input(12).keys_known)
        self.assertTrue(ledger.pre_input(12).buttons_known)
        self.assertTrue(ledger.pre_input(12).pointer_known)

    def test_middle_of_gap_replacement_does_not_borrow_future_program(self):
        ledger = ActionLedger()
        old = {"keys": ["a"], "buttons": ["left"], "x": 20, "y": 30, "start_frame": 4, "end_frame": 16}
        new = {"keys": ["d"], "buttons": [], "x": 40, "y": 50, "start_frame": 8, "end_frame": 16}
        ledger.on_observation(self.observation(4, program=[old]))
        ledger.record_intent("sequence", {}, decision_id=2)
        receipt = {"tool": "sequence", "ok": True, "frame": 8, "received_frame": 6}
        ledger.on_observation(self.observation(12, program=[new], receipt=receipt))
        self.assertEqual(ledger.pre_input(8).keys, ("a",))
        self.assertEqual(ledger.pre_input(8).pointer, (20, 30))
        for frame in range(9, 13):
            self.assertFalse(ledger.pre_input(frame).keys_known)
        self.assertEqual(ledger.interval_direction_exposure(4, 12), (-1.0, 0.0, 0.5))

    @unittest.skipUnless(HAS_GGA, "official GGA API 1.3 is supplied separately via GGA_ROOT")
    def test_scheduled_pointer_drag_and_watchdog_release(self):
        from gga.inputs import WATCHDOG_S, schedule
        from gga.lockstep import frames

        opening = {"keys": ["w"], "buttons": ["left"], "x": 55, "y": 65, "duration_frames": 0}
        ending = {"keys": ["w"], "buttons": [], "duration_frames": 0}
        starts, end, extra = schedule([opening, ending], 4, {"w"}, {"left"}, (20, 30))
        self.assertEqual((starts, end, extra), ([4, 5], 5, 1))
        watchdog = end + frames(WATCHDOG_S)
        ledger = ActionLedger()
        ledger.on_observation(self.observation(4, held={"keys": ["w"], "buttons": ["left"], "pointer": [55, 65]}, program=[
            {**opening, "start_frame": starts[0], "end_frame": starts[1]},
            {**ending, "start_frame": starts[1], "end_frame": watchdog},
        ]))
        ledger.on_observation(self.observation(watchdog + 1, held={"keys": [], "buttons": [], "pointer": [55, 65]}))
        self.assertEqual(ledger.pre_input(5).buttons, ("left",))
        self.assertEqual(ledger.pre_input(6).buttons, ())
        self.assertEqual(ledger.pre_input(watchdog).keys, ("w",))
        self.assertEqual(ledger.pre_input(watchdog + 1).keys, ())
        self.assertEqual(ledger.pre_input(watchdog + 1).pointer, (55, 65))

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
        self.assertEqual(ledger.grid_misses, 0)
        self.assertEqual(ledger.obs_skipped_grids, 1)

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
