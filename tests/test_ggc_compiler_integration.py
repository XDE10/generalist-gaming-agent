"""Agent-level compiler closure and immutable observation/vision contracts."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
import os
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GGA_ROOT = Path(os.environ.get("GGA_ROOT", ROOT / "data")).resolve()
for path in (ROOT, GGA_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src.action_ledger import ActionLedger
from src.chimera_agent import ChimeraAgent
from src.game_compiler.compiler import FrameViewBuilder, HeuristicCompilerBackend, ReplayCompilerBackend, select_controlled_crops
from src.game_compiler.contracts import FrameStamp, TriState
from src.game_compiler.skills import SKILL_CATALOG
from src.neural_virtual_mod import TrackedEntity, VirtualModState
from src.ocr_helper import OCRBox, OCRResult, OCRStamp
from src.ui_bootstrap import UIBootstrapEngine


def make_screen():
    image = np.full((180, 320, 3), 34, dtype=np.uint8)
    cv2.rectangle(image, (60, 70), (258, 124), (100, 140, 160), -1)
    return image


def make_observation(frame=4, previous=None, *, program=(), held=None, controls="Arrow keys move. Click to aim."):
    image = cv2.imencode(".jpg", make_screen())[1].tobytes()
    action_receipt = {} if previous is None else {
        "ok": True, "tool": previous.tool, "frame": frame, "received_frame": frame - 3,
    }
    return SimpleNamespace(
        frame=frame, elapsed_s=frame / 20, image=image, frames=[(frame / 20, image)], history=[],
        info={"width": 320, "height": 180, "controls": controls, "grid_frames": 4},
        program=list(program), held=held if held is not None else {"keys": [], "buttons": [], "pointer": None},
        last_action=action_receipt,
    )


def perception(frame, **changes):
    state = VirtualModState(
        frame_idx=frame, elapsed_s=frame / 20, width=320, height=180, perception_mode="SYMBOLIC",
        bg_vx=0, bg_vy=0, camera_causal_score=0, entities=[], hero_id=None, ttc_alerts=[],
        motion_ratio=0, scene_cut=False, death_suspected=False, respawn_suspected=False,
        camera_confidence=0, hazard_candidates_count=0, process_ms=1, picture_frame=frame,
    )
    return replace(state, **changes)


class FrameViewBuilderTests(unittest.TestCase):
    def test_stamped_handles_deep_freeze_and_two_menu_crops(self) -> None:
        builder, ledger, bootstrap = FrameViewBuilder(), ActionLedger(), UIBootstrapEngine()
        image = make_screen()
        obs = make_observation(program=[{"start_frame": 4, "end_frame": 8,
                                        "keys": [], "buttons": [], "x": None, "y": None}])
        ledger.on_observation(obs)
        boxes = (
            OCRBox("START", .98, .2, .2, .12, .10), OCRBox("CONTINUE", .92, .78, .73, .14, .1),
            OCRBox("settings", .99, .45, .45, .10, .1),
        )
        result = OCRResult(OCRStamp(ledger.episode_epoch, bootstrap.menu_generation, 4), boxes, .5)
        view = builder.build(obs, ledger, perception(4), result, bootstrap, image)
        self.assertTrue(all(isinstance(value, TriState) for value in view.facts.values()))
        self.assertEqual(view.capabilities, {"keyboard", "mouse"})
        self.assertEqual(len(view.targets), 3)
        self.assertEqual({target.expires_at_frame for target in view.targets}, {12})
        self.assertTrue(all(target.is_current(view.stamp) for target in view.targets))
        self.assertEqual(len({target.handle_id for target in view.targets}), 3)
        regions = select_controlled_crops(view, image)
        self.assertEqual(len(regions), 2)
        self.assertTrue(regions[0][0] < .2 < regions[0][2] < regions[1][0] < .78 < regions[1][2])
        request = builder.request(obs, view, image, ())
        self.assertEqual(request.stamp, view.stamp)
        self.assertEqual(request.allowed_skills, SKILL_CATALOG)
        self.assertEqual(request.crop_boxes, regions)
        with self.assertRaises(TypeError):
            view.facts["target_visible"] = TriState.FALSE
        with self.assertRaises(TypeError):
            view.input_state["program"][0]["keys"] = ("w",)
        with self.assertRaises(TypeError):
            request.targets[0]["cx"] = .99

        # OCR order cannot silently bind a plan to a different button.
        reordered = replace(result, boxes=tuple(reversed(boxes)))
        next_obs = make_observation(8)
        ledger.on_observation(next_obs)
        view2 = builder.build(next_obs, ledger, perception(8), reordered, bootstrap, image)
        self.assertEqual({t.label: t.handle_id for t in view.targets}, {t.label: t.handle_id for t in view2.targets})
        bootstrap.trigger_reentry()
        view3 = builder.build(next_obs, ledger, perception(8), reordered, bootstrap, image)
        self.assertFalse(view3.targets)
        self.assertFalse(view.stamp.same_generation(view3.stamp))
        self.assertFalse(view.targets[0].is_current(view3.stamp))

    def test_hero_and_closest_ttc_then_motion_cluster_and_animation_lockout(self) -> None:
        builder, ledger, bootstrap = FrameViewBuilder(), ActionLedger(), UIBootstrapEngine()
        bootstrap.active = False
        hero = TrackedEntity(1, .30, .3, 0, 0, .05, .05, .01, (0, 0, 0), age=4)
        hazard = replace(hero, eid=2, x=.55, y=.35, vx=-.2)
        closer_but_later = replace(hero, eid=3, x=.29, y=.25, vx=.1)
        obs = make_observation()
        ledger.on_observation(obs)
        image = make_screen()
        builder.build(obs, ledger, perception(4), None, bootstrap, image)
        later = make_observation(8)
        ledger.on_observation(later)
        modified = image.copy()
        modified[135:175, 270:315] = 220
        view = builder.build(later, ledger, perception(
            8, entities=[hero, hazard, closer_but_later], hero_id=1,
            ttc_alerts=[(3, .45, .3, .3), (2, .2, .3, .3)], motion_ratio=.05,
        ), None, bootstrap, modified)
        crops = select_controlled_crops(view, modified)
        self.assertEqual(view.facts["gameplay_confirmed"], TriState.TRUE)
        self.assertEqual(view.facts["hazard_imminent"], TriState.TRUE)
        self.assertEqual(view.facts["animation_active"], TriState.TRUE)
        self.assertAlmostEqual(view.metrics["nearest_hazard_dx"], .25)
        self.assertEqual(len(crops), 2)
        self.assertLess(crops[0][0], .3)
        self.assertGreater(crops[0][2], .55)
        self.assertGreater(crops[1][0], crops[0][2])
        for frame, expected in ((12, TriState.TRUE), (16, TriState.FALSE)):
            obs = make_observation(frame)
            ledger.on_observation(obs)
            stable = builder.build(obs, ledger, perception(frame), None, bootstrap, modified)
            self.assertEqual(stable.facts["animation_active"], expected)

    def test_reused_picture_does_not_renew_tracks_or_grant_unmapped_controls(self):
        builder, ledger, bootstrap = FrameViewBuilder(), ActionLedger(), UIBootstrapEngine()
        bootstrap.active = False
        entity = TrackedEntity(7, .6, .15, 0, 0, .06, .05, .01, (0, 0, 0), age=4)
        for frame in (4, 8, 20):
            obs = make_observation(frame, controls="Click to start. Left and right steer. Aim with arrow keys.")
            ledger.on_observation(obs)
            view = builder.build(obs, ledger, perception(
                frame, entities=[entity], reused_picture=frame != 4,
            ), None, bootstrap, make_screen())
            self.assertEqual(view.input_state["allowed_move_keys"], ("ArrowLeft", "ArrowRight"))
            self.assertNotIn("mouse", view.capabilities)
            if frame <= 8:
                self.assertEqual(view.targets[0].expires_at_frame, 16)
            else:
                self.assertFalse(view.targets)


@unittest.skipUnless((GGA_ROOT / "gga" / "protocol.py").is_file(), "official GGA API 1.3 is supplied via GGA_ROOT")
class ChimeraCompilerIntegrationTests(unittest.TestCase):
    def agent(self, mode, backend=None):
        agent = ChimeraAgent(enable_ocr=False, mode=mode, compiler_backend=backend)
        self.addCleanup(agent.close)
        agent.bootstrap.active = False
        agent.mod._last_small_bgr = make_screen()
        agent.mod.update = lambda obs, **_: perception(obs.frame)
        agent._gameplay_fallback_action = lambda *_: ("skip", {}, "rule_control")
        return agent

    def _step(self, agent, frame, before=None, **evidence):
        from gga.protocol import Observation, tools, validate

        obs = Observation(**vars(make_observation(frame, before, **evidence)))
        action = agent.step(obs, tools(320, 180))
        validate(action.tool, action.params, 320, 180)
        return action

    def _warm(self, agent):
        action = None
        for frame in (4, 8, 12):
            action = self._step(agent, frame, action)
            self.assertEqual(action.tool, "skip")
        self.assertTrue(agent._compiler.worker.drain(2))
        return action

    def test_heuristic_compiler_dispatches_grid_and_progress_uses_actual_receipt(self):
        agent = self.agent("compiler", HeuristicCompilerBackend(grid_direction="right"))
        before = self._warm(agent)
        movement = self._step(agent, 16, before)
        self.assertEqual(movement.tool, "sequence")
        self.assertEqual(movement.params["steps"], [
            {"keys": [], "buttons": [], "duration_frames": 0},
            {"keys": ["ArrowRight"], "duration_frames": 1},
            {"keys": [], "buttons": [], "duration_frames": 0},
        ])
        self.assertEqual(agent.ledger._pending_intent["tool"], "sequence")
        wait = self._step(agent, 20, movement)
        self.assertEqual(wait.tool, "skip")
        self.assertIn("await_effect", wait.meta["reason"])
        agent.mod.update = lambda obs, **_: perception(obs.frame, motion_ratio=.07)
        fallback = self._step(agent, 24, wait)
        self.assertEqual(fallback.meta["reason"], "rule_control")
        self.assertEqual(agent.telemetry_summary()["compiler_stats"]["macro_completions"], 1)
        self.assertTrue(any(event.channel == "action_accepted" and event.decision_id == 3
                            for event in agent._compiler.progress.recent()))

    def test_shadow_uses_identical_rule_actions_during_proposal(self):
        rule, shadow = self.agent("rule"), self.agent("shadow", HeuristicCompilerBackend())
        rule_action, shadow_action = None, None
        for frame in (4, 8, 12, 16, 20):
            rule_action = self._step(rule, frame, rule_action)
            shadow_action = self._step(shadow, frame, shadow_action)
            self.assertEqual((shadow_action.tool, shadow_action.params, shadow_action.meta["reason"]),
                             (rule_action.tool, rule_action.params, rule_action.meta["reason"]))
            self.assertTrue(shadow._compiler.worker.drain(2))
        self.assertNotIn("compiler_stats", rule.telemetry_summary())
        stats = shadow.telemetry_summary()["compiler_stats"]
        self.assertGreaterEqual(stats["shadow_only_proposals"], 1)
        self.assertEqual(stats.get("proposals_dispatched", 0), 0)

    def test_shadow_matching_observe_proposal_never_becomes_a_dispatch(self):
        class Observe:
            def compile(self, _request):
                return json.dumps({"schema_version": "ggc_dsl_v1", "primary": {
                    "option_id": "observe", "goal": "Look for motion",
                    "steps": [{"op": "call_skill", "skill_id": "observe"}],
                    "postconditions": [{"fact": "animation_active", "expected": "TRUE"}],
                }})

        agent = self.agent("shadow", Observe())
        action = self._step(agent, 16, self._warm(agent))
        self.assertEqual(action.tool, "skip")
        stats = agent.telemetry_summary()["compiler_stats"]
        self.assertEqual(stats["shadow_agreements"], 1)
        self.assertEqual(stats.get("proposals_dispatched", 0), 0)
        self.assertEqual(agent._compiler.macro._calls_made, 0)

    def test_high_urgency_never_waits_for_busy_backend(self):
        entered, release = Event(), Event()

        class Blocking:
            def compile(self, request):
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("test held the backend")
                return HeuristicCompilerBackend().compile(request)

        agent = self.agent("compiler", Blocking())
        self.addCleanup(release.set)
        before = None
        for frame in (4, 8, 12):
            before = self._step(agent, frame, before)
        self.assertTrue(entered.wait(1))
        hero = TrackedEntity(1, .5, .5, 0, 0, .04, .04, .01, (0, 0, 0), age=3)
        threat = replace(hero, eid=2, x=.62, vx=-.1)
        agent.mod.update = lambda obs, **_: perception(
            obs.frame, entities=[hero, threat], hero_id=1, ttc_alerts=[(2, .25, .5, .5)],
        )
        dodge = self._step(agent, 16, before)
        self.assertFalse(release.is_set())
        self.assertEqual(dodge.params["steps"][0]["keys"], ["ArrowLeft"])
        self.assertEqual(agent.telemetry_summary()["compiler_stats"]["local_reflex"], 1)
        self.assertEqual(agent.telemetry_summary()["compiler_stats"].get("plans_started", 0), 0)
        release.set()

    def test_replay_closed_loop_and_model_output_does_not_cross_scene_cut(self):
        image = make_screen()
        scene_hash = FrameViewBuilder._stamp_hash(make_observation(), image)
        sample = self.agent("compiler")
        stamp = FrameStamp(sample.ledger.episode_epoch, 1, 12)
        snapshot = SimpleNamespace(
            allowed_skills=SKILL_CATALOG,
            facts={"gameplay_confirmed": TriState.TRUE, "hazard_imminent": TriState.FALSE,
                   "animation_active": TriState.FALSE},
            capabilities={"keyboard"}, category="static_board", targets=(), stamp=stamp,
        )
        raw = HeuristicCompilerBackend(grid_direction="left").compile(snapshot)
        replay = ReplayCompilerBackend({(stamp.episode_epoch, scene_hash, "static_board"): raw})
        live = self.agent("compiler", replay)
        before = self._warm(live)
        self.assertEqual(self._step(live, 16, before).params["steps"][1]["keys"], ["ArrowLeft"])

        stale = self.agent("compiler", replay)
        before = self._warm(stale)
        stale.mod.update = lambda obs, **_: perception(obs.frame, scene_cut=True)
        action = self._step(stale, 16, before)
        self.assertEqual(action.tool, "skip")
        self.assertEqual(stale.telemetry_summary()["compiler_stats"].get("plans_started", 0), 0)

    def test_aim_and_drag_traverse_verified_plans_to_official_actions(self):
        class PointerPlan:
            def __init__(self, skill, args):
                self.skill, self.args = skill, args

            def compile(self, request):
                target = next(target for target in request.targets if target["kind"] == "entity")
                return json.dumps({
                    "schema_version": "ggc_dsl_v1", "ttl_frames": 40,
                    "primary": {
                        "option_id": "pointer_test", "goal": "Interact with the visible target",
                        "postconditions": [{"fact": "animation_active", "expected": "TRUE"}],
                        "steps": [{
                            "op": "call_skill", "skill_id": self.skill, "target_handle": target["handle_id"],
                            "max_frames": 4, "args": self.args,
                        }],
                    },
                })

        cases = (
            ("aim_and_fire", {"fire_frames": 2, "prediction_s": .1}, (134, 81), None),
            ("drag_throw", {"hold_frames": 1, "dx_norm": .2, "dy_norm": -.1}, (128, 81), (192, 62)),
        )
        for skill, params, origin, end in cases:
            with self.subTest(skill=skill):
                agent = self.agent("compiler", PointerPlan(skill, params))
                target = TrackedEntity(7, .4, .45, .2, 0, .08, .08, .01, (0, 0, 0), age=4)
                agent.mod.update = lambda obs, **_: perception(obs.frame, entities=[target])
                action = self._step(agent, 16, self._warm(agent))
                self.assertEqual(action.tool, "sequence")
                steps = action.params["steps"]
                self.assertIn(f"skill:{skill}:", action.meta["reason"])
                self.assertEqual(steps[0], steps[-1])
                self.assertEqual(steps[-1]["buttons"], [])
                self.assertEqual((steps[1]["x"], steps[1]["y"]), origin)
                self.assertEqual(steps[1]["buttons"], ["left"])
                if end is not None:
                    self.assertEqual((steps[2]["x"], steps[2]["y"]), end)
                    agent.mod.update = lambda obs, **_: perception(obs.frame, scene_cut=True)
                    outstanding = [{"start_frame": 20, "end_frame": 26, "keys": [], "buttons": ["left"]}]
                    release = self._step(agent, 20, action, program=outstanding,
                                         held={"keys": [], "buttons": ["left"], "pointer": [128, 81]})
                    self.assertEqual(release.tool, "wait")
                    self.assertEqual(release.params, {"duration_ms": 50, "release_inputs": True})


if __name__ == "__main__":
    unittest.main()
