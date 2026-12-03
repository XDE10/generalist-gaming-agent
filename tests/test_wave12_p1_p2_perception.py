"""Deterministic live-controller tests for opt-in flow and visual progress."""

import os
import unittest
from dataclasses import replace
from threading import Event, enumerate as threads
from unittest.mock import patch

import cv2
import numpy as np

from src.action_ledger import ActionLedger
from src.chimera_agent import ChimeraAgent
from src.game_compiler.controller import CompilerController, _PERCEPTION_COUNTERS
from src.game_compiler.flow_tracker import FlowCameraMotion, FlowSnapshot, ResidualCluster, SparseFlowTracker
from src.neural_virtual_mod import TrackedEntity
from src.ui_bootstrap import UIBootstrapEngine
from test_ggc_compiler_integration import make_observation, perception


def _flow(frame, epoch, *, previous_frame=None, **camera_changes):
    camera = replace(FlowCameraMotion(.001, -.007, 0., 0., .90, .85), **camera_changes)
    return FlowSnapshot(frame, epoch, 0., camera, (), None, True, False, previous_frame=previous_frame)


def _panned_picture(texture, x, y):
    height, width = texture.shape[:2]
    transform = np.float32([[1, 0, x * width], [0, 1, y * height]])
    return cv2.warpAffine(texture, transform, (width, height), borderMode=cv2.BORDER_WRAP)


class _CompletedFlow:
    """Control which completed result is visible without racing a worker thread."""

    def __init__(self, tracker):
        self.result = None
        self.offered = []

    def offer(self, frame, episode_epoch, picture):
        self.offered.append((frame, episode_epoch, picture))

    def poll(self, *args, **kwargs):
        return self.result

    def invalidate_epoch(self, episode_epoch=None):
        self.result = None

    def close(self):
        pass


def _track(eid, x, y):
    return TrackedEntity(eid, x, y, 0., 0., .03, .04, .001, (40, 60, 80), age=4)


class _Run:
    def __init__(self, controller, *, fps=None):
        self.controller = controller
        self.ledger = ActionLedger()
        self.bootstrap = UIBootstrapEngine()
        self.bootstrap.active = False
        self.fps = fps
        self.previous = None
        self.image = np.full((72, 96, 3), 72, np.uint8)
        self.image[18:23, 10:17] = 125

    def sample(self, frame, *, send=None, hero=(.43, .5), pickup=True, picture=None, reused=False,
               camera_confidence=.9, native_velocity=(0., 0.), viewport=(96, 72), scene_cut=False,
               can_control=True, apply_input=True, receipt_ok=True, exposed_key=None):
        previous = self.previous
        tool = "sequence" if previous else "skip"
        program = []
        if previous and apply_input and receipt_ok:
            program.append({"start_frame": frame, "end_frame": frame + 1, "keys": [exposed_key or previous],
                            "buttons": [], "x": None, "y": None})
        receipt = {"ok": receipt_ok, "tool": tool, "frame": frame, "received_frame": frame - 1}
        obs = make_observation(frame, controls="Arrow keys move.")
        obs.last_action = receipt
        obs.info.update(width=viewport[0], height=viewport[1])
        if self.fps is not None:
            obs.info["fps"] = self.fps
        obs.elapsed_s = frame / (self.fps or 20)
        obs.program = program
        self.ledger.on_observation(obs)
        entities = [_track(1, *hero)] if hero is not None else []
        if pickup:
            entities.append(_track(2, .50, .50))
        state = perception(frame, entities=entities, hero_id=1 if hero is not None else None,
                           elapsed_s=obs.elapsed_s, width=viewport[0], height=viewport[1],
                           motion_ratio=.08, camera_confidence=camera_confidence, bg_vx=native_velocity[0],
                           bg_vy=native_velocity[1], reused_picture=reused, scene_cut=scene_cut)
        if picture is None:
            picture = self.image.copy()
            if pickup:
                picture[35:38, 47:50] = 155
        proposal = self.controller.tick(obs, self.ledger, state, None, self.bootstrap, picture, can_control=can_control)
        if self.ledger.last_receipt.get("invalid_reason") != "duplicate_frame":
            params = {"steps": [{"keys": [send], "duration_frames": 1},
                                {"keys": [], "duration_frames": 0}]} if send else {}
            self.ledger.record_intent("sequence" if send else "skip", params, source_frame=frame, decision_id=frame)
            self.previous = send
        return proposal

    def pickup_scene(self, *, send="ArrowRight", apply_input=True, receipt_ok=True, exposed_key=None,
                     cut=False, can_control=True):
        return (
            self.sample(0, send=send, can_control=can_control),
            self.sample(4, apply_input=apply_input, receipt_ok=receipt_ok, exposed_key=exposed_key,
                        can_control=can_control),
            self.sample(8, hero=(.50, .50), pickup=False, can_control=can_control),
            self.sample(12, hero=(.50, .50), pickup=False, scene_cut=cut, can_control=can_control),
        )


class PerceptionTests(unittest.TestCase):
    def controller(self, setting=None):
        controller = CompilerController(None, v11_perception=setting)
        self.addCleanup(controller.close)
        return controller

    def test_default_and_rule_start_no_perception_worker(self):
        with patch.dict(os.environ), patch("src.game_compiler.controller.AsyncFlowWorker") as flow:
            os.environ.pop("GGC_V11_PERCEPTION", None)
            controller = self.controller()
            self.assertEqual(controller.stats()["v11_perception_mode"], "off")
            self.assertTrue(all(controller.stats()[name] == 0 for name in _PERCEPTION_COUNTERS))
            with self.assertRaisesRegex(ValueError, "Unknown router policy"):
                CompilerController(None, route_policy="invalid", v11_perception=True)
            for evidence in (False, True):
                hashes = []
                for setting in (None, "1", "shadow"):
                    if setting is None:
                        os.environ.pop("GGC_V11_PERCEPTION", None)
                    else:
                        os.environ["GGC_V11_PERCEPTION"] = setting
                    with self.subTest(setting=setting, evidence=evidence):
                        hashes.append(self._rule_hash(evidence, v11_perception=True if setting == "1" else None))
                self.assertEqual(len(set(hashes)), 1)
            flow.assert_not_called()

    @staticmethod
    def _rule_hash(evidence, *, v11_perception):
        fixture = _Run(None)
        with patch.object(ChimeraAgent, "_poll_gameplay_ocr", return_value=None):
            agent = ChimeraAgent(mode="rule", enable_ocr=False, evidence_enabled=evidence,
                                v11_perception=v11_perception)
            try:
                agent.bootstrap.active = False
                agent.mod._last_small_bgr = fixture.image
                agent.mod.update = lambda obs, **_: perception(
                    obs.frame, entities=[_track(1, .4, .5)], hero_id=1,
                    ttc_alerts=[(8, .25, .43, .50)] if obs.frame == 20 else [],
                )
                previous = None
                for frame in range(4, 41, 4):
                    previous = agent.step(make_observation(frame, previous, controls="Arrow keys move."), [])
                return agent.telemetry_summary()["action_hash"]
            finally:
                agent.close()

    @patch("src.game_compiler.controller.AsyncFlowWorker", _CompletedFlow)
    def test_shadow_telemetry_preserves_proposals_evidence_and_progress(self):
        with patch.dict(os.environ, {"GGC_V11_PERCEPTION": "shadow"}):
            shadow = self.controller()
            off = self.controller(False)

        def run(controller, worker):
            fixture = _Run(controller)
            proposals = []
            for frame in (0, 4, 8, 12):
                if worker is not None and frame == 8:
                    worker.result = _flow(4, fixture.ledger.episode_epoch)
                contact = frame >= 8
                proposals.append(fixture.sample(frame, send="ArrowRight" if frame == 0 else None,
                                                 hero=(.50 if contact else .43, .50), pickup=not contact,
                                                 camera_confidence=.15, native_velocity=(.02, -.14)))
            return proposals, controller.progress.recent(100), controller.builder.evidence.reject_stats()

        self.assertEqual(run(shadow, shadow._perception.flow), run(off, None))
        stats = shadow.stats()
        self.assertEqual(stats["v11_perception_mode"], "shadow")
        self.assertEqual(stats["flow_offers"], 4)
        self.assertEqual(stats["flow_accepted"], 1)
        self.assertEqual(stats["flow_bg_augmented"], 0)
        self.assertGreaterEqual(stats["visual_reward_events"], 1)
        self.assertEqual(stats["visual_reward_pickup_events"], 1)
        self.assertEqual(stats["visual_reward_progress_signals"], 0)

    @patch("src.game_compiler.controller.AsyncFlowWorker", _CompletedFlow)
    def test_active_flow_unlocks_receipt_backed_scroll_at_source_fps(self):
        for setting in (True, False):
            with self.subTest(setting=setting), patch.dict(os.environ, {"GGC_V11_PERCEPTION": "0"}):
                controller = self.controller(setting)
                fixture = _Run(controller, fps=40)
                worker = controller._perception.flow if setting else None
                texture = np.random.default_rng(13).integers(0, 256, fixture.image.shape, dtype=np.uint8)
                x, y = .50, .80
                for frame in range(0, 29, 4):
                    if worker is not None and frame >= 8:
                        worker.result = _flow(frame - 4, fixture.ledger.episode_epoch, previous_frame=frame - 8)
                    x += .004
                    y += -.028 - (.024 if frame in (16, 28) else 0)
                    fixture.sample(frame, send="ArrowUp" if frame in (8, 20) else None, hero=(x, y),
                                   picture=_panned_picture(texture, .004 * (frame // 4), -.028 * (frame // 4)),
                                   camera_confidence=.15, native_velocity=(.02, -.14))
                extractor = controller.builder.evidence
                controls = extractor._verified(controller._last_stamp)[1]
                if setting:
                    self.assertEqual(controller.stats()["v11_perception_mode"], "active")
                    self.assertAlmostEqual(extractor._prev.background_velocity[0], .040)
                    self.assertAlmostEqual(extractor._prev.background_velocity[1], -.280)
                    self.assertIn("camera_compensated", controls["move_up"]["provenance"])
                    self.assertIn("neutral_baseline", controls["move_up"]["provenance"])
                else:
                    self.assertIsNone(extractor._prev.background_velocity)
                    self.assertEqual(controls, {})

    @patch("src.game_compiler.controller.AsyncFlowWorker", _CompletedFlow)
    def test_flow_rejects_stale_epoch_viewport_and_unstable_motion(self):
        controller = self.controller("1")
        fixture = _Run(controller)
        worker = controller._perception.flow
        sample = dict(camera_confidence=.15, native_velocity=(.02, -.14))
        fixture.sample(0, **sample)
        fixture.sample(4, **sample)
        epoch = fixture.ledger.episode_epoch
        worker.result = _flow(4, epoch)
        fixture.sample(12, **sample)
        self.assertEqual(controller.builder.evidence._prev.background_velocity, (.02, -.14))
        fixture.sample(16, **sample)
        fixture.sample(20, **sample)
        self.assertEqual(controller.stats()["flow_stale_dropped"], 1)
        worker.result = _flow(20, epoch + 1)
        fixture.sample(24, **sample)
        self.assertEqual(controller.stats()["flow_stale_dropped"], 2)
        fixture.sample(28, viewport=(128, 72), **sample)
        worker.result = _flow(24, epoch)
        fixture.sample(32, viewport=(128, 72), **sample)
        self.assertEqual(controller.stats()["flow_stale_dropped"], 3)
        fixture.sample(36, viewport=(128, 72), scene_cut=True, **sample)
        worker.result = _flow(32, epoch)
        fixture.sample(40, viewport=(128, 72), **sample)
        self.assertEqual(controller.stats()["flow_stale_dropped"], 4)
        for frame, camera in zip(range(44, 60, 4), ({"confidence": .4}, {"inlier_ratio": .4},
                                                     {"zoom": .03}, {"rotation_rad": .05})):
            worker.result = _flow(frame - 4, epoch, **camera)
            fixture.sample(frame, viewport=(128, 72), **sample)
            self.assertIsNone(controller.builder.evidence._prev.background_velocity)
        worker.result = _flow(56, epoch)
        fixture.sample(60, viewport=(128, 72), camera_confidence=.95, native_velocity=(.15, .25))
        self.assertEqual(controller.builder.evidence._prev.background_velocity, (.15, .25))
        self.assertEqual(controller.stats()["flow_accepted"], 2)
        self.assertEqual(controller.stats()["flow_bg_augmented"], 1)

    @patch("src.game_compiler.controller.AsyncFlowWorker", _CompletedFlow)
    def test_flow_foreground_cluster_cannot_supply_the_actor(self):
        controller = self.controller("1")
        fixture = _Run(controller)
        worker = controller._perception.flow
        cluster = ResidualCluster(1, .5, .5, .04, .04, 0., -.12, .12, 0., None)
        for frame in range(0, 29, 4):
            if frame >= 8:
                worker.result = replace(_flow(frame - 4, fixture.ledger.episode_epoch), clusters=(cluster,))
            fixture.sample(frame, send="ArrowUp" if frame in (8, 20) else None, hero=None,
                           camera_confidence=.15, native_velocity=(.02, -.14))
        extractor = controller.builder.evidence
        self.assertGreater(controller.stats()["flow_bg_augmented"], 0)
        self.assertIsNone(extractor._prev.actor)
        self.assertEqual(extractor._verified(controller._last_stamp)[1], {})

    @patch("src.game_compiler.controller.AsyncFlowWorker", _CompletedFlow)
    def test_active_zero_hud_pickup_records_only_telemetry_with_real_exposure(self):
        with patch.dict(os.environ, {"GGC_V11_PERCEPTION": "1"}):
            controller = self.controller()
        _Run(controller).pickup_scene()
        stats = controller.stats()
        self.assertEqual(stats["visual_reward_pickup_events"], 1)
        self.assertGreaterEqual(stats["visual_reward_events"], 1)
        self.assertEqual(stats["visual_reward_matched_pickup_events"], 1)
        self.assertEqual(stats["visual_reward_progress_signals"], 0)
        self.assertIsNone(controller.progress.hud.best_score)
        self.assertFalse(any(event.channel in {"visual_progress", "score_delta"}
                             for event in controller.progress.recent(100)))

    @patch("src.game_compiler.controller.AsyncFlowWorker", _CompletedFlow)
    def test_passive_unexecuted_blocked_and_cut_pickups_do_not_credit_progress(self):
        for options in ({"send": None}, {"apply_input": False}, {"receipt_ok": False}, {"exposed_key": "ArrowUp"},
                        {"can_control": False}, {"cut": True}):
            with self.subTest(options=options):
                controller = self.controller("1")
                _Run(controller).pickup_scene(**options)
                if "cut" not in options:
                    self.assertEqual(controller.stats()["visual_reward_pickup_events"], 1)
                self.assertEqual(controller.stats()["visual_reward_progress_signals"], 0)
                self.assertEqual(controller.stats()["visual_reward_matched_pickup_events"], 0)

    @patch("src.game_compiler.controller.AsyncFlowWorker", _CompletedFlow)
    def test_duplicate_reused_frames_and_flash_do_not_create_progress(self):
        controller = self.controller("1")
        fixture = _Run(controller)
        detector = controller._perception.visual
        with patch.object(detector, "update", wraps=detector.update) as update:
            fixture.sample(0, send="ArrowRight")
            fixture.sample(4)
            fixture.sample(4)
            fixture.sample(8, reused=True, pickup=False)
            fixture.sample(12, picture=np.full_like(fixture.image, 255), scene_cut=True, pickup=False)
            fixture.sample(16, picture=np.full_like(fixture.image, 245), scene_cut=True, pickup=False)
            fixture.sample(20, scene_cut=True)
        self.assertEqual([call.args[0] for call in update.call_args_list], [0, 4, 12, 16, 20])
        self.assertEqual(controller.stats()["flow_offers"], 5)
        self.assertEqual(controller.stats()["visual_reward_flash_events"], 1)
        self.assertEqual(controller.stats()["visual_reward_progress_signals"], 0)

    @patch("src.game_compiler.controller.AsyncFlowWorker", _CompletedFlow)
    def test_hud_pixel_change_is_telemetry_even_during_play(self):
        controller = self.controller("1")
        fixture = _Run(controller)
        changed = fixture.image.copy()
        changed[2:5, 40:46] = 180
        for frame in range(0, 25, 4):
            fixture.sample(frame, send="ArrowRight" if frame == 8 else None, pickup=False,
                           picture=changed if frame >= 12 else fixture.image)
        self.assertEqual(controller.stats()["visual_reward_hud_events"], 1)
        self.assertEqual(controller.stats()["visual_reward_progress_signals"], 0)
        self.assertIsNone(controller.progress.hud.best_score)

    def test_32_new_games_invalidate_inflight_flow_and_close_joins_worker(self):
        before = {thread for thread in threads() if thread.name == "sparse-flow"}
        started, resume = Event(), Event()
        next_game_started, finish = Event(), Event()

        def update(tracker, frame, epoch, picture):
            if not started.is_set():
                started.set()
                if resume.wait(3):
                    return _flow(frame, epoch)
            else:
                next_game_started.set()
                finish.wait(3)
            return None

        with patch.object(SparseFlowTracker, "update", update):
            controller = self.controller("1")
            try:
                fixture = _Run(controller)
                fixture.pickup_scene()
                worker, = {thread for thread in threads() if thread.name == "sparse-flow"} - before
                self.assertTrue(started.wait(3))
                self.assertEqual(controller.stats()["visual_reward_matched_pickup_events"], 1)
                controller.on_restart(12)
                self.assertEqual(controller.progress.recent(), ())
                for game in range(1, 33):
                    controller.reset_for_new_game(game)
                    stats = controller.stats()
                    self.assertTrue(all(stats[name] == 0 for name in _PERCEPTION_COUNTERS))
                    self.assertEqual(controller.progress.recent(), ())
                    self.assertEqual({thread for thread in threads() if thread.name == "sparse-flow"} - before, {worker})
                    fixture = _Run(controller)
                    fixture.sample(0, hero=(.50, .50), pickup=False)
                    self.assertEqual(controller.stats()["flow_offers"], 1)
                    self.assertEqual(controller.stats()["flow_accepted"], 0)
                    self.assertEqual(controller.stats()["visual_reward_events"], 0)
                resume.set()
                self.assertTrue(next_game_started.wait(3))
                fixture.sample(4, pickup=False)
                self.assertEqual(controller.stats()["flow_accepted"], 0)
            finally:
                resume.set()
                finish.set()
                controller.close()
        self.assertFalse(worker.is_alive())
        self.assertEqual({thread for thread in threads() if thread.name == "sparse-flow"}, before)


if __name__ == "__main__":
    unittest.main()
