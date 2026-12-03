"""R14 #5: execution-time witnesses must cover the frames an action actually runs on."""

from __future__ import annotations

import unittest
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

from src.game_compiler.contracts import ActionProposal, FrameStamp, FrameView, TargetHandle, TriState
from src.game_compiler.controller import CompilerController, _execution_witness_reason
from src.game_compiler.evidence import evidence_record, expired_control_keys
from src.game_compiler.safety_shield import SafetyShield
from src.game_compiler.skills import next_grid_frame
from src.neural_virtual_mod import TrackedEntity, VirtualModState

VIEWPORT = (200, 200)
FRAME = 100  # observation frame; grid 4 => earliest effect frame 104


def _record(payload: dict, *, expiry: int, source: int = 96, episode: int = 1, scene: int = 1) -> dict:
    record = evidence_record(
        "verified_controls", FrameStamp(episode, scene, source), payload,
        confidence=.9, provenance=("wave16_test",), source_frame=source,
    )
    record["valid_until_frame"] = expiry
    return record


def _controls(expiry: int, **epochs) -> dict:
    witness = _record({"key": "d"}, expiry=expiry, **epochs)
    return _record({"controls": {"move_right": witness}}, expiry=expiry, **epochs)


def _view(controls: dict | None = None, *, allowed=("a", "d", "w", "s"), stamp=None) -> FrameView:
    inputs = {
        "grid_frames": 4, "fps": 20, "keys": (), "buttons": (), "program": (), "pointer": None,
        "keys_known": True, "buttons_known": True, "program_known": True, "pointer_known": True,
        "allowed_move_keys": allowed, "allowed_click_buttons": ("left",),
    }
    if controls is not None:
        inputs["verified_controls"] = controls
    return FrameView(
        stamp or FrameStamp(1, 1, FRAME), VIEWPORT, frozenset({"keyboard", "mouse"}), (),
        {
            "gameplay_confirmed": TriState.TRUE, "hazard_imminent": TriState.FALSE,
            "scene_changed": TriState.FALSE, "hero_locked": TriState.TRUE,
            "running_program_safe": TriState.TRUE, "animation_active": TriState.FALSE,
            "target_visible": TriState.TRUE,
        },
        {}, inputs,
    )


def _state() -> VirtualModState:
    hero = TrackedEntity(1, 0.5, 0.5, 0.0, 0.0, 0.04, 0.04, 0.0016, (0, 0, 0), age=4)
    return VirtualModState(
        frame_idx=FRAME, elapsed_s=5.0, width=VIEWPORT[0], height=VIEWPORT[1], perception_mode="TRACKING",
        bg_vx=0.0, bg_vy=0.0, camera_causal_score=0.0, entities=[hero], hero_id=1, ttc_alerts=[],
        motion_ratio=0.01, scene_cut=False, death_suspected=False, respawn_suspected=False,
        camera_confidence=0.9, hazard_candidates_count=0, process_ms=0.0, picture_frame=FRAME,
    )


def _move(hold: int = 2) -> ActionProposal:
    # press "d" on f104 for ``hold`` frames, then release: executes on f104..f104+hold
    return ActionProposal(
        "sequence", {"steps": [{"keys": ["d"], "duration_frames": hold}, {"keys": [], "duration_frames": 0}]},
        hold + 1, "wave16:move", "reactive_move",
    )


def _controller() -> CompilerController:
    controller = CompilerController.__new__(CompilerController)
    controller._first_verified_control_frame = None
    controller._turn_counts = Counter()
    controller.macro = SimpleNamespace(active=False)
    controller._click_trials = {}
    controller._offered_click = None
    return controller


class ExecutionWitnessTests(unittest.TestCase):
    def test_effect_frame_is_after_observation(self):
        self.assertEqual(next_grid_frame(_view()), 104)

    def test_controller_and_shield_reject_witness_expiring_before_press(self):
        view = _view(_controls(expiry=FRAME), allowed=())
        proposal = _move()
        guarded = _controller()._guard_proposal(view, _state(), proposal, 20.0)
        self.assertIsNot(guarded, proposal)
        self.assertNotEqual(guarded.tool, "sequence")
        witness = view.input_state["verified_controls"]["controls"]["move_right"]
        shielded = SafetyShield.filter(view, _state(), proposal, {"move_right": witness})
        self.assertEqual(shielded.evidence.split(":")[:2], ["safety_shield", "expired_witness"])
        self.assertEqual(expired_control_keys({"move_right": witness}, view.stamp, through_frame=104), {"d"})

    def test_controller_rejects_witness_expiring_mid_execution(self):
        # press f104 is witnessed (expiry 105) but the hold/release runs past it
        view = _view(_controls(expiry=105), allowed=())
        proposal = _move(hold=2)
        self.assertEqual(_execution_witness_reason(view, proposal, None, 106), "control_witness_expired")
        guarded = _controller()._guard_proposal(view, _state(), proposal, 20.0)
        self.assertIsNot(guarded, proposal)
        self.assertIn("control_witness_expired", guarded.evidence)

    def test_witness_covering_execution_window_passes(self):
        view = _view(_controls(expiry=108), allowed=())
        proposal = _move(hold=2)
        self.assertIsNone(_execution_witness_reason(view, proposal, None, 106))
        guarded = _controller()._guard_proposal(view, _state(), proposal, 20.0)
        self.assertIs(guarded, proposal)

    def test_cross_epoch_witness_is_rejected(self):
        for epochs in ({"scene": 0}, {"episode": 0}):
            with self.subTest(**epochs):
                view = _view(_controls(expiry=140, **epochs), allowed=())
                proposal = _move()
                self.assertEqual(_execution_witness_reason(view, proposal, None, 106), "control_witness_expired")
                guarded = _controller()._guard_proposal(view, _state(), proposal, 20.0)
                self.assertIsNot(guarded, proposal)
                witness = view.input_state["verified_controls"]["controls"]["move_right"]
                shielded = SafetyShield.filter(view, _state(), proposal, {"move_right": witness})
                self.assertIn("expired_witness", shielded.evidence)

    def test_target_witness_must_cover_execution(self):
        view = _view()
        stale = TargetHandle("t1", "ui_region", "ok", .5, .5, .1, .1, .9, expires_at_frame=100, source_frame=96)
        fresh = TargetHandle("t1", "ui_region", "ok", .5, .5, .1, .1, .9, expires_at_frame=108, source_frame=96)
        self.assertEqual(_execution_witness_reason(view, _move(), stale, 104), "target_witness_expired")
        self.assertIsNone(_execution_witness_reason(view, _move(), fresh, 106))

    def test_click_witness_must_cover_the_scheduled_press(self):
        target = TargetHandle("t1", "ui_region", "ok", .5, .5, .1, .1, .9,
                              expires_at_frame=104, source_frame=100)
        view = replace(_view(), targets=(target,))
        proposal = ActionProposal("click", {"x": 100, "y": 100, "button": "left"}, 3,
                                  "wave16:click", "activate_target")
        self.assertIs(_controller()._guard_proposal(view, _state(), proposal, 20.0), proposal)

        # An already-held button must be released before a new press can land.
        held = replace(view, input_state={**view.input_state, "buttons": ("left",)})
        guarded = _controller()._guard_proposal(held, _state(), proposal, 20.0)
        self.assertIn("target_witness_expired", guarded.evidence)
        renewed = replace(held, targets=(replace(target, expires_at_frame=105),))
        self.assertIs(_controller()._guard_proposal(renewed, _state(), proposal, 20.0), proposal)

    def test_untimed_static_controls_are_not_treated_as_expired(self):
        self.assertEqual(expired_control_keys({"move_right": {"key": "d"}}, FrameStamp(1, 1, FRAME),
                                              through_frame=104), frozenset())


if __name__ == "__main__":
    unittest.main()
