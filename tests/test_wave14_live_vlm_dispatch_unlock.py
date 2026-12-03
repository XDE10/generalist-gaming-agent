"""Exercise mounted policies with keyboard and playfield controls before causal lock."""

import json
import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from test_wave10_dual_schema_and_scroll import _VLM, _observation, _policy, _state, _verified_action

from gga.protocol import validate
from src.action_ledger import ActionLedger
from src.game_compiler.contracts import FrameStamp, TargetHandle, TriState
from src.game_compiler.controller import CompilerController, _brief_policy_controls
from src.game_compiler.evidence_extractor import OnlineEvidenceExtractor
from src.game_compiler.safety_shield import SafetyShield, click_target, clickable_targets
from src.neural_virtual_mod import TrackedEntity


def _board():
    picture = np.full((72, 96, 3), 15, dtype=np.uint8)
    for row in range(4):
        for col in range(4):
            x, y = 15 + 17 * col, 10 + 13 * row
            picture[y:y + 13, x:x + 17] = 230 if (row + col) % 2 else 95
    return picture


class _LiveRun:
    def __init__(self, model, brief):
        self.ledger = ActionLedger()
        self.bootstrap = SimpleNamespace(menu_generation=0, active=False, bootstrap_uncertain=False)
        self.controller = CompilerController(
            backend=_VLM(json.dumps(dict(_policy(), model_class=model))), route_policy="periodic",
            hero_discovery=False, v11_perception=False,
        )
        self.brief = brief

    def tick(self, frame, picture=None, **state_fields):
        obs = _observation(frame)
        obs.info["controls"] = self.brief
        self.ledger.on_observation(obs)
        state = _state(frame, **state_fields)
        return self.controller.tick(obs, self.ledger, state, None, self.bootstrap, picture, can_control=True)

    def record(self, proposal, decision_id, *, shadow=False):
        action = SimpleNamespace(tool=proposal.tool, params=validate(proposal.tool, proposal.action_params(), 96, 72),
                                 meta={"reason": proposal.evidence})
        self.controller.record_action(proposal, action, decision_id, shadow=shadow)


class LiveDispatchTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"GGC_VLM_BRIEF_CONTROLS": "1", "GGC_DISABLE_CPG": "0"})
        env.start()
        self.addCleanup(env.stop)

    def start(self, model, brief, picture=None, **state_fields):
        run = _LiveRun(model, brief)
        self.addCleanup(run.controller.close)
        run.tick(4, picture, **state_fields)
        self.assertTrue(run.controller.worker.drain(1))
        return run

    def assert_dispatch(self, run, proposal, tool):
        self.assertIsNotNone(proposal)
        self.assertEqual(proposal.tool, tool)
        self.assertIn("vlm_policy_v2:", proposal.evidence)
        self.assertLessEqual(proposal.lease_frames, 3)
        run.record(proposal, 1)
        stats = run.controller.stats()
        self.assertEqual(stats["vlm_policy_v2_mounted"], 1)
        self.assertEqual(stats["vlm_policy_v2_dispatched"], 1)

    def test_single_button_space_reaches_shield_and_dispatch(self):
        run = self.start("kinematic", "Press Space to jump/toggle.")
        with patch.object(SafetyShield, "filter", wraps=SafetyShield.filter) as guard:
            proposal = run.tick(8)
        view, _, guarded_proposal, controls = guard.call_args.args
        self.assertIs(guarded_proposal, proposal)
        self.assertIs(view.facts["hero_locked"], TriState.UNKNOWN)
        self.assertEqual(controls["jump_btn"]["key"], "Space")
        self.assertEqual(controls["jump_btn"]["provenance"], ("brief_controls_fallback",))
        self.assertFalse(view.input_state["verified_controls"])
        self.assertEqual(proposal.action_params()["steps"], [
            {"keys": ["Space"], "duration_frames": 1}, {"keys": [], "duration_frames": 0},
        ])
        self.assert_dispatch(run, proposal, "sequence")

    def test_empty_models_explore_declared_controls(self):
        cases = (
            ("kinematic", "Press Up to jump.", "ArrowUp"),
            ("kinematic", "Left arrow moves.", "ArrowLeft"),
            ("kinematic", "Press J to interact.", "j"),
            ("incremental", "Left arrow moves.", "ArrowLeft"),
            ("incremental", "Press Z to toggle.", "z"),
            ("turn_based", "Press X to rotate.", "x"),
            ("turn_based", "Right arrow to move.", "ArrowRight"),
            ("turn_based", "Press Enter to hit the mark.", "Enter"),
            ("constant_velocity", "Press Space to jump.", "Space"),
            ("grid", "Press Enter.", "Enter"),
        )
        for model, brief, key in cases:
            with self.subTest(model=model, brief=brief):
                run = self.start(model, brief)
                proposal = run.tick(8)
                self.assert_dispatch(run, proposal, "sequence")
                self.assertEqual(proposal.action_params()["steps"][0]["keys"], [key])

    def test_kinematic_jumps_and_advances_on_successive_action_slots(self):
        run = self.start("kinematic", "Right arrow moves. Press Space to jump.")
        self.assertEqual(run.tick(8).action_params()["steps"][0]["keys"], ["Space"])
        self.assertEqual(run.tick(12).action_params()["steps"][0]["keys"], ["ArrowRight"])
        self.assertEqual(run.tick(20).action_params()["steps"][0]["keys"], ["Space"])

    def test_four_way_movement_still_supplies_directions(self):
        run = self.start("constant_velocity", "Arrow keys move. Press X to fire.")
        with patch.object(SafetyShield, "filter", wraps=SafetyShield.filter) as guard:
            proposal = run.tick(8)
        controls = guard.call_args.args[3]
        directions = {controls[f"move_{direction}"]["key"] for direction in ("left", "right", "up", "down")}
        self.assertEqual(directions, {"ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"})
        self.assertIn(proposal.action_params()["steps"][0]["keys"][0], directions)
        self.assert_dispatch(run, proposal, "sequence")

    def test_causal_action_control_has_priority_over_brief_alias(self):
        run = self.start("incremental", "Press X to fire.")
        with patch.object(run.controller.builder.evidence, "extract", side_effect=_verified_action):
            proposal = run.tick(8)
        self.assertEqual(proposal.action_params()["steps"][0]["keys"], ["Space"])
        self.assert_dispatch(run, proposal, "sequence")

    def test_menu_and_negated_keys_are_excluded_from_brief_controls(self):
        run = self.start("kinematic", "Press Enter to start. Never press X to fire. Press Z to toggle pause.")
        with patch.object(SafetyShield, "filter", wraps=SafetyShield.filter) as guard:
            self.assertIsNone(run.tick(8))
        self.assertEqual(_brief_policy_controls(guard.call_args.args[0]), {})

    def test_mouse_only_board_dispatches_grid_center_and_rotates_on_cooldown(self):
        board = _board()
        for model in ("constant_velocity", "grid", "kinematic", "incremental", "turn_based"):
            with self.subTest(model=model):
                run = self.start(model, "Click tiles to play.", board, motion_ratio=0.)
                with patch.object(SafetyShield, "filter", wraps=SafetyShield.filter) as guard:
                    first = run.tick(8, board, motion_ratio=0.)
                view, _, guarded_proposal, controls = guard.call_args.args
                self.assertIs(first, guarded_proposal)
                self.assertEqual(view.capabilities, frozenset({"mouse"}))
                self.assertEqual(controls, {})
                self.assertFalse(clickable_targets(view))
                self.assert_dispatch(run, first, "click")
                target = click_target(view, first)
                self.assertEqual(target.kind, "playfield_region")
                self.assertEqual(target.source_frame, 8)
                self.assertEqual(target.expires_at_frame, 12)
                x, y = first.params["x"], first.params["y"]
                self.assertLessEqual(min(abs(x - (23.5 + 17 * col)) for col in range(4)), 2)
                self.assertLessEqual(min(abs(y - (16.5 + 13 * row)) for row in range(4)), 2)
                second = run.tick(12, board, motion_ratio=0.)
                self.assertEqual(second.tool, "click")
                self.assertNotEqual(second.action_params(), first.action_params())

    def test_salient_object_without_tracks_is_probed_only_after_real_dispatch_cooldown(self):
        picture = np.zeros((72, 96, 3), np.uint8)
        picture[22:38, 22:39] = 210
        run = self.start("turn_based", "Click to act.", picture)
        first = run.tick(8, picture)
        self.assertEqual(first.tool, "click")
        self.assertLess(abs(first.params["x"] - 30), 3)
        self.assertLess(abs(first.params["y"] - 30), 3)
        run.record(first, 1, shadow=True)
        second = run.tick(12, picture)
        self.assertEqual(second.action_params(), first.action_params())
        self.assert_dispatch(run, second, "click")
        self.assertIsNone(run.tick(16, picture))
        self.assertIsNone(run.tick(20, picture))
        retry = run.tick(28, picture)
        self.assertEqual(retry.action_params(), first.action_params())

    def test_fresh_tracked_center_grounds_click_without_picture_pixels(self):
        entity = TrackedEntity(1, .33, .57, 0., 0., .06, .09, .006, (0, 0, 0), age=5)
        run = self.start("incremental", "Click to act.", entities=[entity])
        proposal = run.tick(8, entities=[entity])
        self.assert_dispatch(run, proposal, "click")
        self.assertEqual((proposal.params["x"], proposal.params["y"]), (round(.33 * 96), round(.57 * 72)))

    def test_shield_rejects_untrusted_or_stale_playfield_clicks(self):
        board = _board()
        run = self.start("incremental", "Click tiles to play.", board, motion_ratio=0.)
        with patch.object(SafetyShield, "filter", wraps=SafetyShield.filter) as guard:
            proposal = run.tick(8, board, motion_ratio=0.)
        view, state, _, controls = guard.call_args.args
        self.assertEqual(proposal.tool, "click")
        cases = (
            (view, state, replace(proposal, evidence="untrusted_click")),
            (view, state, replace(proposal, lease_frames=4)),
            (view, state, replace(proposal, params={**proposal.params, "x": -1})),
            (replace(view, capabilities=frozenset()), state, proposal),
            (replace(view, input_state={**view.input_state, "modal_open": True}), state, proposal),
            (replace(view, input_state={**view.input_state, "keys_known": False}), state, proposal),
            (replace(view, facts={**view.facts, "hazard_imminent": TriState.TRUE}), state, proposal),
            (view, replace(state, reused_picture=True), proposal),
            (replace(view, targets=tuple(replace(t, source_frame=4) for t in view.targets)), state, proposal),
        )
        for index, (candidate_view, candidate_state, candidate) in enumerate(cases):
            with self.subTest(index=index):
                self.assertIn(SafetyShield.filter(candidate_view, candidate_state, candidate, controls).tool,
                              {"skip", "wait"})

    def test_no_click_without_current_visual_evidence(self):
        board = _board()
        run = self.start("incremental", "Click tiles to play.", board)
        self.assertIsNone(run.tick(8, np.zeros_like(board)))
        self.assertIsNone(run.tick(12, board, reused_picture=True))
        self.assertEqual(run.controller.stats()["vlm_policy_v2_mounted"], 1)
        self.assertEqual(run.controller.stats()["vlm_policy_v2_dispatched"], 0)

    def test_default_unset_preserves_no_dispatch_without_causal_controls(self):
        os.environ.pop("GGC_VLM_BRIEF_CONTROLS", None)
        for model, brief, picture in (("kinematic", "Press Space to jump.", None),
                                      ("turn_based", "Click tiles to play.", _board())):
            with self.subTest(model=model):
                run = self.start(model, brief, picture)
                self.assertIsNone(run.tick(8, picture))
                self.assertEqual(run.controller.stats()["vlm_policy_v2_mounted"], 1)
                self.assertEqual(run.controller.stats()["vlm_policy_v2_dispatched"], 0)


class ScrollingProbeTests(unittest.TestCase):
    def test_scrolling_probe_gate_preserves_static_probes_and_shadow_mode(self):
        for speed, discovery, velocity_provider, expected in (
            (.14, "1", None, "Space"), (.14, "0", lambda *_: None, "Space"),
            (.14, "shadow", None, None), (.14, "0", None, None), (0., "0", None, "Space"),
        ):
            with self.subTest(speed=speed, discovery=discovery, velocity_provider=velocity_provider):
                extractor = OnlineEvidenceExtractor(hero_discovery=discovery, background_velocity=velocity_provider)
                ledger = ActionLedger()
                for frame in (4, 8):
                    ledger.on_observation(_observation(frame))
                    stamp = FrameStamp(ledger.episode_epoch, 1, frame)
                    target = TargetHandle("track_1", "entity", "entity", .5, .5, .1, .1, .9, frame + 4,
                                          episode_epoch=stamp.episode_epoch, source_frame=frame)
                    out = extractor.extract(
                        stamp, _state(frame, bg_vx=speed, motion_ratio=.01), ledger,
                        brief="Press Space to hit the mark.", targets=(target,),
                        small_bgr=np.zeros((72, 96, 3), np.uint8), viewport=(96, 72),
                    )
                self.assertEqual(out.inputs.get("probe_key"), expected)

    def test_scrolling_jump_probe_requires_ground_and_calibrates_from_two_receipts(self):
        extractor = OnlineEvidenceExtractor(hero_discovery="1")
        ledger = ActionLedger()
        picture = np.zeros((72, 96, 3), np.uint8)
        picture[40:, :, :] = 150
        for frame in range(4, 33, 4):
            receipt = {"ok": True, "tool": "skip", "frame": frame, "received_frame": frame - 1}
            program = []
            if frame in (12, 28):
                receipt["tool"] = "sequence"
                program = [{"start_frame": frame, "end_frame": frame + 1, "keys": ["Space"],
                            "buttons": [], "x": None, "y": None}]
            ledger.on_observation(_observation(frame, receipt=receipt, program=program))
            stamp = FrameStamp(ledger.episode_epoch, 1, frame)
            hero = TargetHandle("track_1", "hero", "hero", .7 - .12 * frame / 20,
                                .53 - (.035 if frame in (16, 32) else 0.), .04, .05, .92, frame + 4,
                                episode_epoch=stamp.episode_epoch, source_frame=frame)
            out = extractor.extract(stamp, _state(frame, bg_vx=-.12, motion_ratio=.14), ledger,
                                    brief="Press Space to jump.", targets=(hero,), small_bgr=picture, viewport=(96, 72))
            if frame in (8, 24):
                self.assertEqual(out.inputs.get("probe_key"), "Space")
                extractor.note_probe("Space", frame)
                ledger.record_intent("sequence", {"steps": [{"keys": ["Space"], "duration_frames": 1},
                                                            {"keys": [], "duration_frames": 0}]},
                                     source_frame=frame, decision_id=frame)
            else:
                ledger.record_intent("skip", {}, source_frame=frame, decision_id=frame)
            if frame == 16:
                self.assertIsNotNone(out.effect)
                self.assertEqual(out.inputs["verified_controls"], {})
        self.assertEqual(out.effect.decision_id, 24)
        control = out.inputs["verified_controls"]["controls"]["jump_btn"]
        self.assertEqual(control["key"], "Space")
        self.assertIn("camera_compensated", control["provenance"])


if __name__ == "__main__":
    unittest.main()
