"""Synthetic ablation/regression tests for frame timing, perception confidence and UI lifecycle."""
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from src.neural_virtual_mod import NeuralVirtualMod
from src.ocr_helper import OCRBox
from src.ui_bootstrap import UIBootstrapEngine


def jpeg(image):
    ok, data = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return data.tobytes()


class FrameAlignmentTests(unittest.TestCase):
    def _make_obs(self, frame, start_t, image, held=None):
        frames = []
        for i in range(4):
            frames.append((start_t + i * 0.05, jpeg(np.roll(image, frame - 4 + i, axis=1))))
        return SimpleNamespace(
            frames=frames, elapsed_s=start_t + 0.15, image=frames[-1][1],
            frame=frame, info={"width": 320, "height": 180},
            held={"keys": held or []}, program=[]
        )

    def test_all_frames_light_but_only_second_and_fourth_heavy(self):
        rng = np.random.default_rng(7)
        base = rng.integers(0, 255, (180, 320, 3), dtype=np.uint8)
        mod = NeuralVirtualMod(proc_width=320, max_entities=32)

        mod.update(self._make_obs(4, 0.05, base))
        self.assertEqual(mod._heavy_update_count, 2)
        mod.update(self._make_obs(8, 0.25, base))
        self.assertEqual(mod._heavy_update_count, 4)

        # All eight 20Hz source frames are retained, while expensive perception
        # ran only twice per four-frame observation.
        self.assertEqual(len(mod._forensic_ring), 8)
        frames = [r.frame_idx for r in mod._forensic_ring]
        self.assertEqual(frames, list(range(1, 9)))

    def test_blank_frame_does_not_claim_camera_motion(self):
        mod = NeuralVirtualMod()
        blank = np.zeros((120, 160), dtype=np.uint8)
        dx, dy, confidence = mod._estimate_ego_motion_ransac(blank, blank.copy())
        self.assertEqual(confidence, 0.0)

    def test_known_previous_held_state_supports_hero_candidate_tracking(self):
        rng = np.random.default_rng(13)
        base = rng.integers(30, 220, (180, 320, 3), dtype=np.uint8)
        mod = NeuralVirtualMod(proc_width=320, max_entities=32)
        x = {"value": 0.30}

        # Keep the synthetic scene deterministic and isolate action/track alignment.
        mod._estimate_ego_motion_ransac = lambda prev, curr: (0.0, 0.0, 0.0)
        def fake_blobs(prev, curr, image, sx, sy):
            x["value"] += 0.02
            det = (x["value"], 0.5, 0.05, 0.05, 0.0025, (20, 80, 220))
            return [det], 0.01
        mod._detect_moving_blobs = fake_blobs

        for i in range(3):
            obs = self._make_obs(
                frame=4*(i+1), start_t=0.05 + 0.20*i,
                image=base, held=["ArrowRight"]
            )
            state = mod.update(obs)

        self.assertIsNotNone(state.hero_id)
        self.assertGreater(mod._tracks[state.hero_id].causal_score, 0.22)


class BootstrapRegressionTests(unittest.TestCase):
    def test_reentry_clears_attempt_state_but_preserves_count(self):
        engine = UIBootstrapEngine()
        engine.tried_keys.add("press_key:Space")
        engine.tried_points.append((10, 20))
        engine.bootstrap_uncertain = True
        engine.trigger_reentry()
        self.assertTrue(engine.active)
        self.assertTrue(engine.reentry_mode)
        self.assertEqual(engine.tried_keys, set())
        self.assertEqual(engine.tried_points, [])
        self.assertEqual(engine.reentry_count, 1)
        self.assertFalse(engine.bootstrap_uncertain)

    def test_candidate_exhaustion_yields_to_strategy_on_active_scene(self):
        engine = UIBootstrapEngine()
        engine.tried_keys.update({"press_key:Space", "press_key:Enter"})
        engine.tried_points.append((80, 60))
        frame = np.full((120, 160, 3), 100, dtype=np.uint8)

        first = engine.step(frame, "", 160, 120, 0.01, False, 0.0)
        second = engine.step(frame, "", 160, 120, 0.01, False, 0.2)
        third = engine.step(frame, "", 160, 120, 0.01, False, 0.4)

        self.assertIsNotNone(first)
        self.assertEqual(first[2], "bootstrap_candidates_exhausted")
        self.assertIsNotNone(second)
        self.assertIsNone(third)
        self.assertFalse(engine.active)
        self.assertTrue(engine.bootstrap_uncertain)

    def test_verification_compares_against_pre_action_snapshot(self):
        engine = UIBootstrapEngine()
        menu = np.full((120, 160, 3), 80, dtype=np.uint8)
        start = engine.step(menu, "press any key", 160, 120, 0.0, False, 0.2, frame=4)
        self.assertEqual(start[0], "press_key")

        gameplay = menu.copy()
        gameplay[50:66, 61:93] = 220
        gameplay[90:97, 20:104] = 180
        cv2.putText(gameplay, "TIME 1", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (235, 235, 235), 1)
        verify1 = engine.step(
            menu, "press any key", 160, 120, 0.001, False, 0.4, frame=8,
            last_action={"tool": "press_key", "ok": True, "frame": 8, "received_frame": 4},
        )
        self.assertEqual(verify1[2], "verify_transition")

        # Adjacent frames are identical, but both remain changed from the original menu.
        verify2 = engine.step(gameplay, "press any key", 160, 120, 0.001, False, 0.6, frame=12)
        self.assertEqual(verify2[2], "verify_transition")
        handoff = engine.step(
            gameplay, "press any key", 160, 120, 0.0, False, 0.8, frame=16,
            ocr_boxes=[OCRBox("TIME 1", 0.95, 0.1, 0.1, 0.2, 0.1)], ocr_source_frame=12,
        )
        self.assertIsNone(handoff)
        self.assertFalse(engine.active)
        self.assertFalse(engine.bootstrap_uncertain)

    def test_click_on_animated_menu_requires_roi_change(self):
        engine = UIBootstrapEngine()
        menu = np.full((120, 160, 3), 25, dtype=np.uint8)
        # Draw a crisp centered button box
        cv2.rectangle(menu, (60, 70), (100, 90), (220, 220, 220), 2)
        cv2.putText(menu, "PLAY", (64, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1)

        ocr = [OCRBox("PLAY", 0.99, 0.5, 0.65, 0.21, 0.11)]
        first = engine.step(menu, "Click PLAY to start", 160, 120, 0.0, False, 0.2, frame=4, ocr_boxes=ocr, ocr_source_frame=4)
        self.assertEqual(first[0], "click")

        # Simulate background asteroid drifting in the top-left corner while the clicked ROI is unchanged
        anim = menu.copy()
        anim[5:25, 5:35] = 200
        v1 = engine.step(
            anim, "Click PLAY to start", 160, 120, 0.03, False, 0.4, frame=8,
            last_action={"tool": "click", "ok": True, "frame": 8, "received_frame": 4},
        )
        v2 = engine.step(anim, "Click PLAY to start", 160, 120, 0.03, False, 0.6, frame=12, ocr_source_frame=12)
        self.assertTrue(engine.active)
        self.assertEqual(v1[2], "verify_transition")
        self.assertEqual(v2[2], "verify_transition")


if __name__ == "__main__":
    unittest.main()
