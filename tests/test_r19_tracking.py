"""CPU image/contract regressions; no detector, cv2, gga, game scores or GPU.

The supplied boxes stand for the existing host detector. Pillow renders their
known image positions so association and camera rejection have exact truth.
"""
from dataclasses import replace
import json
import os
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.game_compiler.contracts import FrameStamp, FrameView, TargetHandle, TriState, _to_wire
from src.game_compiler.tracking import CameraCompensatedTracker, CameraHint


WIDTH, HEIGHT = 128, 96
_TEXTURE = np.asarray(Image.fromarray(np.random.default_rng(81).integers(
    25, 220, (HEIGHT, WIDTH), dtype=np.uint8)).filter(ImageFilter.GaussianBlur(.45)))


def target(name, kind, xy, frame, *, scene=1, episode=1, wh=(10, 12), confidence=.9):
    return TargetHandle(name, kind, "", xy[0] / WIDTH, xy[1] / HEIGHT,
                        wh[0] / WIDTH, wh[1] / HEIGHT, confidence, frame + 20,
                        scene_epoch=scene, episode_epoch=episode, source_frame=frame)


def scene(frame=0, *, pan=0, object_x=88, hero_x=30, object_visible=True, texture=True,
          ui=True, object_name="object", episode=1, scene_epoch=1):
    background = np.roll(_TEXTURE, pan, axis=1) if texture else np.full((HEIGHT, WIDTH), 70, np.uint8)
    image = Image.fromarray(background)
    draw = ImageDraw.Draw(image)
    objects = [("actor", "hero", (hero_x + pan, 57), 232)]
    if object_visible:
        objects.append((object_name, "hazard", (object_x + pan, 62), 16))
    handles = []
    for name, kind, (x, y), color in objects:
        draw.rectangle((x - 5, y - 6, x + 4, y + 5), fill=color, outline=255 - color, width=1)
        draw.line((x - 3, y, x + 2, y), fill=255 - color, width=1)
        handles.append(target(name, kind, (x, y), frame, scene=scene_epoch, episode=episode))
    if ui:
        draw.rectangle((0, 0, WIDTH - 1, 19), fill=12)
        draw.text((5, 2), "SCORE 012345", fill=245)
        handles.append(target("hud", "ui_region", (64, 10), frame,
                              scene=scene_epoch, episode=episode, wh=(128, 20)))
    return np.array(image, copy=True), tuple(handles)


def view(frame, targets, *, fresh=True, episode=1, scene=1, elapsed=None, measured=None, inputs=None, viewport=None):
    return FrameView(FrameStamp(episode, scene, frame), viewport or (WIDTH, HEIGHT), frozenset(), targets,
                     {"scene_changed": TriState.FALSE, "gameplay_confirmed": TriState.TRUE},
                     {"elapsed_s": frame / 20 if elapsed is None else elapsed},
                     {"verified_controls": {}, "observation_freshness": {
                         "source_advanced": fresh, "picture_source_frame": frame, "observed_frame": frame,
                         "track_measurement_frame": frame if measured is None else measured,
                     }, **(inputs or {})})


def step(tracker, frame, *, anchor=True, document=0, camera_hint=None, measured=None, **kwargs):
    image, targets = scene(frame, **kwargs)
    current = view(frame, targets, episode=kwargs.get("episode", 1), scene=kwargs.get("scene_epoch", 1), measured=measured)
    return tracker.observe(current, image, document_epoch=document, hero_anchor=targets[0] if anchor else None,
                           camera_hint=camera_hint)


def named(snapshot, name):
    return next(row for row in snapshot.tracks if row.handle_id == name)


class CameraTrackingTests(unittest.TestCase):
    def test_default_off_and_explicit_off_do_not_touch_host_inputs(self):
        with patch.dict(os.environ, {}, clear=True):
            tracker = CameraCompensatedTracker()
        image, targets = scene()
        current = view(0, targets)
        before = _to_wire(current.input_state)
        self.assertIsNone(tracker.observe(current, image, document_epoch=0, hero_anchor=targets[0]))
        self.assertEqual(_to_wire(current.input_state), before)
        self.assertEqual(tracker.stats()["track_count"], 0)
        with patch.dict(os.environ, {"GGC_CAUSAL_TRACKING": "1"}):
            self.assertTrue(CameraCompensatedTracker().enabled)
            self.assertFalse(CameraCompensatedTracker(enabled=False).enabled)

    def test_camera_pan_preserves_association_and_removes_background_velocity(self):
        tracker = CameraCompensatedTracker(enabled=True)
        first = step(tracker, 0)
        second = step(tracker, 4, pan=16, object_name="detector_changed_id", hero_x=32)
        self.assertTrue(second.camera.reliable, second.camera)
        self.assertAlmostEqual(second.camera.dx, 16 / WIDTH, delta=.005)
        old, moved = named(first, "object"), named(second, "detector_changed_id")
        self.assertEqual(moved.track_id, old.track_id)
        self.assertAlmostEqual(moved.screen_vx, (16 / WIDTH) / .2, places=6)
        self.assertAlmostEqual(moved.compensated_vx, 0., delta=.025)
        self.assertAlmostEqual(named(second, "actor").compensated_vx, (2 / WIDTH) / .2, delta=.025)
        self.assertEqual(second.camera.previous_stamp, FrameStamp(1, 1, 0))
        self.assertEqual(second.camera.source_stamp, FrameStamp(1, 1, 4))
        self.assertEqual(second.camera.previous_timestamp_s, 0.)
        self.assertEqual(second.camera.source_timestamp_s, .2)
        self.assertEqual(second.camera.measurement_status, "measurement")
        self.assertEqual(moved.motion_status, "measurement")
        self.assertEqual((moved.motion_previous_frame, moved.motion_source_frame), (0, 4))

    def test_screen_stationary_hero_has_camera_relative_motion(self):
        tracker = CameraCompensatedTracker(enabled=True)
        step(tracker, 0)
        result = step(tracker, 4, pan=4, hero_x=26)
        actor = named(result, "actor")
        self.assertEqual(actor.screen_vx, 0.)
        self.assertTrue(result.camera.reliable)
        self.assertAlmostEqual(actor.compensated_vx, -(4 / WIDTH) / .2, delta=.025)

    def test_blank_background_does_not_invent_zero_camera_motion(self):
        tracker = CameraCompensatedTracker(enabled=True)
        step(tracker, 0, texture=False)
        result = step(tracker, 4, texture=False, object_x=90)
        self.assertFalse(result.camera.reliable)
        self.assertIsNone(result.camera.dx)
        self.assertIsNone(result.camera.dy)
        self.assertEqual(result.camera.measurement_status, "uncertain")
        moved = named(result, "object")
        self.assertGreater(moved.screen_vx, 0.)
        self.assertIsNone(moved.compensated_vx)

    def test_static_ui_does_not_become_a_track_or_explain_background_pan(self):
        tracker = CameraCompensatedTracker(enabled=True)
        step(tracker, 0)
        result = step(tracker, 4, pan=8)
        self.assertTrue(result.camera.reliable)
        self.assertAlmostEqual(result.camera.dx, 8 / WIDTH, delta=.005)
        self.assertNotIn("hud", {row.handle_id for row in result.tracks})
        self.assertEqual(len(result.tracks), 2)

    def test_hint_needs_scope_confidence_and_photometric_support(self):
        valid = CameraHint(0, FrameStamp(1, 1, 4), 0, 4 / WIDTH, 0., .9, .9)
        invalid = [replace(valid, previous_frame=1), replace(valid, document_epoch=1),
                   replace(valid, stamp=FrameStamp(1, 2, 4)), replace(valid, confidence=.69),
                   replace(valid, inlier_ratio=.59), replace(valid, perspective=True),
                   replace(valid, zoom=.05), replace(valid, rotation_rad=.04),
                   replace(valid, dx=0.), replace(valid, dx=float("nan"))]
        for hint in invalid:
            with self.subTest(hint=hint):
                tracker = CameraCompensatedTracker(enabled=True)
                step(tracker, 0)
                result = step(tracker, 4, pan=4, camera_hint=hint)
                self.assertFalse(result.camera.reliable)
                self.assertIsNone(result.camera.dx)
                self.assertIsNone(named(result, "object").compensated_vx)
        tracker = CameraCompensatedTracker(enabled=True)
        step(tracker, 0)
        self.assertTrue(step(tracker, 4, pan=4, camera_hint=valid).camera.reliable)

    def test_occlusion_decays_confidence_and_keeps_last_real_source(self):
        tracker = CameraCompensatedTracker(enabled=True, max_occlusion_frames=8)
        step(tracker, 0)
        measured = step(tracker, 4, pan=4, object_x=90)
        lost = step(tracker, 8, pan=8, object_visible=False)
        before, prediction = named(measured, "object"), named(lost, "object")
        self.assertEqual(before.track_id, prediction.track_id)
        self.assertFalse(prediction.observed)
        self.assertEqual(prediction.source_frame, 4)
        self.assertEqual(prediction.missed_frames, 4)
        self.assertLess(prediction.confidence, before.confidence)
        self.assertEqual(prediction.motion_status, "uncertain")
        self.assertIsNone(prediction.hero_dx)
        expired = step(tracker, 16, pan=12, object_visible=False)
        self.assertNotIn("object", {row.handle_id for row in expired.tracks})

    def test_occluded_target_reassociates_without_refreshing_hidden_evidence(self):
        tracker = CameraCompensatedTracker(enabled=True)
        first = step(tracker, 0)
        step(tracker, 4, pan=4, object_x=90)
        hidden = step(tracker, 8, pan=8, object_visible=False)
        restored = step(tracker, 12, pan=12, object_x=94, object_name="new_handle")
        self.assertFalse(named(hidden, "object").observed)
        result = named(restored, "new_handle")
        self.assertEqual(result.track_id, named(first, "object").track_id)
        self.assertEqual(result.source_frame, 12)
        self.assertTrue(result.observed)
        self.assertAlmostEqual(result.compensated_vx, (4 / WIDTH) / .4, delta=.03)

    def test_unreliable_camera_interval_is_not_filled_from_cached_velocity(self):
        tracker = CameraCompensatedTracker(enabled=True)
        step(tracker, 0)
        step(tracker, 4, pan=4, object_x=90)
        uncertain = CameraHint(4, FrameStamp(1, 1, 8), 0, 4 / WIDTH, 0., .2, .9)
        step(tracker, 8, pan=8, object_visible=False, camera_hint=uncertain)
        restored = step(tracker, 12, pan=12, object_x=94)
        self.assertTrue(restored.camera.reliable)
        self.assertIsNotNone(named(restored, "object").screen_vx)
        self.assertIsNone(named(restored, "object").compensated_vx)

    def test_unknown_source_time_keeps_velocity_unknown_and_pixels_owned(self):
        for elapsed in (float("nan"), float("inf"), -1.):
            with self.subTest(elapsed=elapsed):
                tracker = CameraCompensatedTracker(enabled=True)
                first_image, first_targets = scene()
                tracker.observe(view(0, first_targets, elapsed=elapsed), first_image, document_epoch=0)
                # Mutation of the caller's buffer cannot alter the retained frame.
                first_image[:] = 0
                result = step(tracker, 4, pan=4)
                self.assertTrue(result.camera.reliable)
                self.assertIsNone(result.camera.previous_timestamp_s)
                self.assertIsNone(named(result, "object").screen_vx)
                self.assertIsNone(named(result, "object").compensated_vx)

    def test_host_anchor_is_explicit_current_and_not_inferred_from_label(self):
        tracker = CameraCompensatedTracker(enabled=True)
        first = step(tracker, 0, anchor=False)
        self.assertIsNone(first.hero_anchor_id)
        self.assertTrue(all(row.hero_dx is None for row in first.tracks))
        second = step(tracker, 4)
        self.assertEqual(second.hero_anchor_id, named(second, "actor").track_id)
        self.assertAlmostEqual(named(second, "object").hero_dx, (88 - 30) / WIDTH)
        third = step(tracker, 8, anchor=False)
        self.assertIsNone(third.hero_anchor_id)
        self.assertTrue(all(row.hero_dx is None for row in third.tracks))
        image, handles = scene(12)
        # An equal but external value is not the host-selected object from this view.
        fourth = tracker.observe(view(12, handles), image, document_epoch=0, hero_anchor=replace(handles[0]))
        self.assertIsNone(fourth.hero_anchor_id)

    def test_geometry_renewal_does_not_manufacture_a_motion_measurement(self):
        tracker = CameraCompensatedTracker(enabled=True)
        first = step(tracker, 0)
        renewed = step(tracker, 4, pan=4, anchor=False, measured=0)
        old, stale = named(first, "object"), named(renewed, "object")
        self.assertEqual(stale.track_id, old.track_id)
        self.assertFalse(stale.observed)
        self.assertEqual(stale.source_frame, 0)
        self.assertIsNone(stale.screen_vx)
        self.assertIsNone(stale.compensated_vx)

    def test_target_witness_can_reject_an_old_heavy_measurement(self):
        tracker = CameraCompensatedTracker(enabled=True)
        step(tracker, 0)
        image, targets = scene(4, pan=4)
        witness = {"handle_id": "object", "source_frame": 4, "measurement_frame": 0,
                   "episode_epoch": 1, "scene_epoch": 1, "visible": True}
        current = view(4, targets, inputs={"target_witnesses": [witness]})
        result = tracker.observe(current, image, document_epoch=0, hero_anchor=targets[0])
        self.assertFalse(named(result, "object").observed)
        self.assertTrue(named(result, "actor").observed)

    def test_duplicate_and_stale_packets_do_not_refresh_source_or_statistics(self):
        tracker = CameraCompensatedTracker(enabled=True)
        step(tracker, 0)
        image, targets = scene(0)
        self.assertIsNone(tracker.observe(view(0, targets), image, document_epoch=0))
        image, targets = scene(4, pan=4)
        self.assertIsNone(tracker.observe(view(4, targets, fresh=False), image, document_epoch=0))
        result = step(tracker, 8, pan=8)
        self.assertEqual(result.camera.previous_stamp.frame, 0)
        self.assertEqual(tracker.stats()["observations"], 2)
        self.assertEqual(tracker.stats()["stale_rejected"], 2)

    def test_generation_document_viewport_and_clock_changes_reset_history(self):
        variants = [(2, 1, 0, (WIDTH, HEIGHT), .4), (1, 2, 0, (WIDTH, HEIGHT), .4),
                    (1, 1, 1, (WIDTH, HEIGHT), .4), (1, 1, 0, (2 * WIDTH, 2 * HEIGHT), .4),
                    (1, 1, 0, (WIDTH, HEIGHT), .1)]
        for episode, scene_epoch, document, viewport, elapsed in variants:
            with self.subTest(case=(episode, scene_epoch, document, viewport, elapsed)):
                tracker = CameraCompensatedTracker(enabled=True)
                step(tracker, 0)
                step(tracker, 4, pan=4)
                image, targets = scene(8, pan=8, episode=episode, scene_epoch=scene_epoch)
                current = view(8, targets, episode=episode, scene=scene_epoch, viewport=viewport, elapsed=elapsed)
                result = tracker.observe(current, image, document_epoch=document, hero_anchor=targets[0])
                self.assertFalse(result.camera.reliable)
                self.assertIsNone(result.camera.previous_stamp)
                self.assertIsNone(named(result, "object").screen_vx)

    def test_old_generation_cannot_replace_current_tracking_state(self):
        tracker = CameraCompensatedTracker(enabled=True)
        step(tracker, 0, episode=2)
        self.assertIsNone(step(tracker, 4, episode=1))
        result = step(tracker, 4, episode=2, pan=4)
        self.assertEqual(result.camera.previous_stamp, FrameStamp(2, 1, 0))
        self.assertTrue(result.camera.reliable)

    def test_camera_only_uses_same_estimator_without_association(self):
        full, camera_only = CameraCompensatedTracker(enabled=True), CameraCompensatedTracker(enabled=True)
        for frame, pan in ((0, 0), (4, 4)):
            image, targets = scene(frame, pan=pan)
            current = view(frame, targets)
            measured = camera_only.measure_camera(current, image, document_epoch=0)
            tracked = full.observe(current, image, document_epoch=0, hero_anchor=targets[0])
            self.assertEqual(measured.camera, tracked.camera)
            self.assertEqual(measured.tracks, ())
        self.assertEqual(camera_only.stats()["associations"], 0)
        self.assertEqual(camera_only.stats()["track_count"], 0)

    def test_bounded_rows_and_wire_copy_do_not_create_authority(self):
        tracker = CameraCompensatedTracker(enabled=True, max_tracks=4)
        image, originals = scene()
        targets = (*originals, *(target(f"e{i}", "entity", (8 + 8 * i, 78), 0, wh=(4, 4)) for i in range(12)))
        current = view(0, targets)
        before = _to_wire(current.input_state)
        result = tracker.observe(current, image, document_epoch=0, hero_anchor=targets[0])
        self.assertLessEqual(len(result.tracks), 4)
        self.assertEqual(_to_wire(current.input_state), before)
        wire = result.to_wire()
        self.assertTrue(wire["advisory_only"])
        self.assertNotIn("verified_control", json.dumps(wire))
        wire["tracks"][0]["confidence"] = 1000
        self.assertLessEqual(result.tracks[0].confidence, 1.)


if __name__ == "__main__":
    unittest.main()
