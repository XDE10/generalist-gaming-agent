"""Synthetic ablation/regression tests for frame timing, perception confidence and UI lifecycle."""
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from src.neural_virtual_mod import NeuralVirtualMod
from src.ui_bootstrap import UIBootstrapEngine


def jpeg(image):
    ok, data = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return data.tobytes()


class FrameAlignmentTests(unittest.TestCase):
    def test_all_observation_frames_enter_forensic_ring(self):
        rng = np.random.default_rng(7)
        base = rng.integers(0, 255, (180, 320, 3), dtype=np.uint8)
        mod = NeuralVirtualMod(proc_width=320, max_entities=32)

        def obs(frame, start_t, image):
            frames = []
            for i in range(4):
                shifted = np.roll(image, i, axis=1)
                frames.append((start_t + i * 0.05, jpeg(shifted)))
            return SimpleNamespace(
                frames=frames, elapsed_s=start_t + 0.15, image=frames[-1][1],
                frame=frame, info={"width": 320, "height": 180},
                held={"keys": []}, program=[]
            )

        mod.update(obs(4, 0.05, base))
        mod.update(obs(8, 0.25, base))
        # First observation initializes the image baseline (3 transitions); the
        # next observation contributes all four new source-frame transitions.
        self.assertEqual(len(mod._forensic_ring), 7)
        frames = [r.frame_idx for r in mod._forensic_ring]
        self.assertEqual(frames, list(range(2, 9)))

    def test_blank_frame_does_not_claim_camera_motion(self):
        mod = NeuralVirtualMod()
        blank = np.zeros((120, 160), dtype=np.uint8)
        dx, dy, confidence = mod._estimate_ego_motion_ransac(blank, blank.copy())
        self.assertEqual(confidence, 0.0)


class BootstrapRegressionTests(unittest.TestCase):
    def test_reentry_clears_attempt_state_but_preserves_count(self):
        engine = UIBootstrapEngine()
        engine.tried_keys.add("press_key:Space:0")
        engine.tried_points.append((10, 20))
        engine.trigger_reentry()
        self.assertTrue(engine.active)
        self.assertTrue(engine.reentry_mode)
        self.assertEqual(engine.tried_keys, set())
        self.assertEqual(engine.tried_points, [])
        self.assertEqual(engine.reentry_count, 1)

    def test_candidate_exhaustion_does_not_claim_success(self):
        engine = UIBootstrapEngine()
        engine.attempt_idx = 11
        frame = np.full((120, 160, 3), 100, dtype=np.uint8)
        cmd = engine.step(frame, "", 160, 120, 0.0, False, 0.0)
        self.assertIsNotNone(cmd)
        self.assertTrue(engine.active)
        self.assertEqual(cmd[2], "bootstrap_candidates_exhausted")


if __name__ == "__main__":
    unittest.main()
