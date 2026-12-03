"""Wave 15 Task C: 2D pointer fire and composite sequence capacity."""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

from src.game_compiler.contracts import ActionProposal, FrameStamp, FrameView, TriState
from src.game_compiler.policy_engine import (
    PolicyExecutor,
    PolicyWorldState,
    _fire_primary_decision,
    exec_constant_velocity,
    validate_policy_spec,
)
from src.game_compiler.safety_shield import SafetyShield
from src.game_compiler.skills import (
    compose_drag_hold,
    compose_hover_key,
    compose_move_aim_fire,
    compose_press_release_edge,
)
from src.neural_virtual_mod import TrackedEntity, VirtualModState


VIEWPORT = (200, 200)


def _ensure_gga() -> None:
    candidates = [Path(os.environ["GGA_ROOT"])] if os.environ.get("GGA_ROOT") else []
    candidates.append(Path(__file__).resolve().parents[1] / "data")
    candidates.append(Path(r"D:\Projects\generalist-gaming-agent\data"))
    for root in candidates:
        if (root / "gga" / "protocol.py").is_file():
            text = str(root)
            if text not in sys.path:
                sys.path.insert(0, text)
            return


_ensure_gga()
from gga.protocol import validate  # noqa: E402


def _view(animation: TriState = TriState.FALSE) -> FrameView:
    return FrameView(
        FrameStamp(1, 1, 4), VIEWPORT, frozenset({"keyboard", "mouse"}), (),
        {
            "gameplay_confirmed": TriState.TRUE,
            "hazard_imminent": TriState.FALSE,
            "scene_changed": TriState.FALSE,
            "hero_locked": TriState.TRUE,
            "running_program_safe": TriState.TRUE,
            "animation_active": animation,
            "target_visible": TriState.TRUE,
        },
        {},
        {
            "grid_frames": 4, "fps": 20, "keys": (), "buttons": (), "program": (), "pointer": None,
            "keys_known": True, "buttons_known": True, "program_known": True, "pointer_known": True,
            "allowed_move_keys": ("a", "d", "w", "s"), "allowed_click_buttons": ("left",),
        },
    )


def _state() -> VirtualModState:
    hero = TrackedEntity(1, 0.5, 0.5, 0.0, 0.0, 0.04, 0.04, 0.0016, (0, 0, 0), age=4)
    return VirtualModState(
        frame_idx=4, elapsed_s=0.2, width=VIEWPORT[0], height=VIEWPORT[1], perception_mode="TRACKING",
        bg_vx=0.0, bg_vy=0.0, camera_causal_score=0.0, entities=[hero], hero_id=1, ttc_alerts=[],
        motion_ratio=0.01, scene_cut=False, death_suspected=False, respawn_suspected=False,
        camera_confidence=0.9, hazard_candidates_count=0, process_ms=0.0, picture_frame=4,
    )


def _world(**overrides) -> PolicyWorldState:
    world = PolicyWorldState(
        frame=4, cadence=4, viewport_wh=VIEWPORT, hero_xy=np.array([100.0, 100.0]), hero_vel=np.zeros(2),
        verified_controls={}, threats=np.zeros((0, 5)), rewards=np.zeros((0, 3)), static_targets=(),
        hud_slope=0.0, min_ttc_frames=math.inf, modal_open=False, awaiting_commit=False,
        grid_hash=1, grid_valid_dirs={}, scene_hash=1, facts={},
    )
    for name, value in overrides.items():
        setattr(world, name, value)
    return world


def _threat(x: float, y: float, vx: float = 0.0, vy: float = 0.0, radius: float = 8.0) -> np.ndarray:
    return np.array([[x, y, vx, vy, radius]], dtype=float)


def _spec(model: str, rules: list[dict], *, explore: float = 0.3, reward: float = 0.9):
    spec, errors = validate_policy_spec({
        "schema_version": "ggc_policy_v2",
        "ttl_frames": 600,
        "model_class": model,
        "weights": {"survive": 1.0, "reward": reward, "progress": 0.5, "explore": explore},
        "params": {
            "ttc_horizon_frames": 8, "dodge_margin_px": 16.0, "bfs_horizon": 8,
            "bfs_budget_us": 1500, "roi_min_samples": 2, "stall_frames": 120,
        },
        "rules": rules,
    })
    if spec is None:
        raise AssertionError(errors)
    return spec


def _checked(params: dict) -> dict:
    return validate("sequence", params, *VIEWPORT)


class PointerFireTests(unittest.TestCase):
    def test_pointer_fire_covers_all_four_quadrants_and_validates(self):
        quadrants = {"ne": (170, 40), "se": (170, 160), "sw": (30, 160), "nw": (30, 40)}
        view, state = _view(), _state()
        for name, (x, y) in quadrants.items():
            with self.subTest(quadrant=name):
                angle = math.atan2(y - 100.0, x - 100.0)
                self.assertGreaterEqual(abs(angle), 0.6)
                world = _world(
                    threats=_threat(x, y),
                    facts={"mouse_capable": True, "gameplay_confirmed": True},
                    verified_controls={"primary_action": {"key": "j"}},
                )
                decision = _fire_primary_decision(world, "r_fire")
                self.assertIsNotNone(decision)
                self.assertEqual((decision.tool, decision.reason), ("sequence", "fire_primary"))
                press, release = decision.params["steps"]
                self.assertEqual(press["buttons"], ["left"])
                self.assertEqual(press["keys"], [])
                self.assertEqual((press["x"], press["y"]), (x, y))
                self.assertIn(press["duration_frames"], (1, 2))
                self.assertEqual(release, {"keys": [], "buttons": [], "duration_frames": 0})
                checked = _checked(decision.params)
                self.assertEqual((checked["steps"][0]["x"], checked["steps"][0]["y"]), (x, y))
                proposal = ActionProposal(decision.tool, decision.params, 2, "fire_primary", "constant_velocity")
                filtered = SafetyShield.filter(view, state, proposal, world.verified_controls)
                self.assertEqual(filtered.tool, "sequence")
                self.assertEqual(filtered.action_params(), proposal.action_params())

    def test_aligned_keyboard_fire_stays_a_key_and_off_axis_without_pointer_abstains(self):
        aligned = _world(
            threats=_threat(170, 100),
            facts={"mouse_capable": True},
            verified_controls={"primary_action": {"key": "j"}},
        )
        keyboard = _fire_primary_decision(aligned, None)
        self.assertEqual(keyboard.params["steps"][0]["keys"], ["j"])
        self.assertNotIn("x", keyboard.params["steps"][0])
        self.assertNotIn("buttons", keyboard.params["steps"][0])
        _checked(keyboard.params)

        blocked = _world(threats=_threat(30, 40), verified_controls={"primary_action": {"key": "j"}})
        self.assertGreaterEqual(abs(math.atan2(-60.0, -70.0)), 0.6)
        self.assertIsNone(_fire_primary_decision(blocked, None))

    def test_pointer_fire_without_a_keyboard_primary_leads_and_clamps(self):
        led = _fire_primary_decision(_world(threats=_threat(40, 40, vy=10)), None)
        self.assertEqual((led.params["steps"][0]["x"], led.params["steps"][0]["y"]), (40, 60))
        _checked(led.params)

        clamped = _fire_primary_decision(_world(threats=_threat(500, 500)), None)
        self.assertEqual((clamped.params["steps"][0]["x"], clamped.params["steps"][0]["y"]), (199, 199))
        _checked(clamped.params)

        aimed = _fire_primary_decision(_world(facts={"aim_target": {"x": 30, "y": 40, "vx": 0, "vy": 0}}), None)
        self.assertEqual((aimed.params["steps"][0]["x"], aimed.params["steps"][0]["y"]), (30, 40))

        intercept = _fire_primary_decision(_world(
            threats=_threat(140, 100, vx=10),
            facts={"projectile_speed_px_per_frame": 20.0},
        ), None)
        self.assertEqual((intercept.params["steps"][0]["x"], intercept.params["steps"][0]["y"]), (180, 100))
        _checked(intercept.params)

    def test_safe_move_key_shares_the_fire_step_and_hazard_suppresses_it(self):
        controls = {"move_right": {"key": "d"}, "move_left": {"key": "a"}}
        fleeing = _world(threats=_threat(160, 100, vx=20), verified_controls=controls, facts={"lead_frames": 0})
        press = _fire_primary_decision(fleeing, None).params["steps"][0]
        self.assertEqual(press["keys"], ["d"])
        self.assertEqual(press["buttons"], ["left"])
        self.assertEqual((press["x"], press["y"]), (160, 100))
        _checked({"steps": _fire_primary_decision(fleeing, None).params["steps"]})

        hazard = _world(
            threats=_threat(160, 100, vx=20), verified_controls=controls,
            facts={"lead_frames": 0, "hazard_imminent": True},
        )
        held = _fire_primary_decision(hazard, None).params["steps"][0]
        self.assertEqual(held["keys"], [])
        self.assertEqual(held["buttons"], ["left"])

    def test_fire_rule_and_reward_weight_dispatch_pointer_fire(self):
        rules = [{
            "id": "r_fire",
            "when": {"fact": "gameplay_confirmed", "op": "eq", "value": True},
            "action_kind": "fire_primary",
        }]
        world = _world(
            threats=_threat(30, 160),
            facts={"gameplay_confirmed": True, "mouse_capable": True},
            verified_controls={"primary_action": {"key": "j"}, "move_left": {"key": "a"}},
        )
        decision = PolicyExecutor().step(world, _spec("constant_velocity", rules))
        self.assertEqual(decision.rule_id, "r_fire")
        self.assertEqual(decision.params["steps"][0]["buttons"], ["left"])
        self.assertNotEqual(decision.params["steps"][0]["keys"], ["j"])
        _checked(decision.params)

        fired = exec_constant_velocity(world, _spec("constant_velocity", [], reward=0.9))
        self.assertEqual(fired.reason, "fire_primary")
        coast = exec_constant_velocity(world, _spec("constant_velocity", [], reward=0.2))
        self.assertEqual(coast.reason, "chase_reward")

    def test_official_validator_rejects_an_unclamped_pointer_step(self):
        with self.assertRaises(ValueError):
            validate("sequence", {"steps": [{
                "x": -1, "y": 0, "buttons": ["left"], "keys": [], "duration_frames": 1,
            }]}, *VIEWPORT)


class CompositeSequenceTests(unittest.TestCase):
    def setUp(self):
        self.view = _view()
        self.state = _state()
        self.controls = {"move_right": {"key": "d"}}

    def _accept(self, proposal: ActionProposal) -> dict:
        self.assertEqual(proposal.tool, "sequence")
        self.assertFalse(proposal.abstained)
        checked = _checked(proposal.action_params())
        filtered = SafetyShield.filter(self.view, self.state, proposal, self.controls)
        self.assertEqual(filtered.tool, proposal.tool)
        self.assertEqual(filtered.action_params(), proposal.action_params())
        self.assertEqual(checked["steps"][-1]["keys"], [])
        self.assertEqual(checked["steps"][-1].get("buttons", []), [])
        return checked

    def test_move_aim_hold_is_one_sequence_step(self):
        proposal = compose_move_aim_fire(
            self.view, 40, 70, move_key="d", hold_frames=2, state=self.state, verified_controls=self.controls,
        )
        press = self._accept(proposal)["steps"][0]
        self.assertEqual(press["keys"], ["d"])
        self.assertEqual(press["buttons"], ["left"])
        self.assertEqual((press["x"], press["y"]), (40, 70))
        self.assertEqual(press["duration_frames"], 2)

    def test_hover_key_press_release_and_drag_hold(self):
        hover = compose_hover_key(self.view, 25, 80, "e", state=self.state, verified_controls=self.controls)
        hover_step = self._accept(hover)["steps"][0]
        self.assertEqual(hover_step["keys"], ["e"])
        self.assertEqual(hover_step.get("buttons", []), [])
        self.assertEqual((hover_step["x"], hover_step["y"]), (25, 80))

        edge = compose_press_release_edge(
            self.view, key="e", hold_frames=2, state=self.state, verified_controls=self.controls,
        )
        steps = self._accept(edge)["steps"]
        self.assertEqual([step["keys"] for step in steps], [["e"], ["e"], []])
        self.assertEqual([step["duration_frames"] for step in steps], [1, 2, 0])

        button = compose_press_release_edge(
            self.view, button="left", hold_frames=1, state=self.state, verified_controls=self.controls,
        )
        button_steps = self._accept(button)["steps"]
        self.assertEqual(button_steps[0]["buttons"], ["left"])
        self.assertEqual(button_steps[-1]["buttons"], [])

        drag = compose_drag_hold(
            self.view, 20, 30, 90, 80, hold_frames=2, state=self.state, verified_controls=self.controls,
        )
        drag_steps = self._accept(drag)["steps"]
        self.assertEqual(drag_steps[0]["buttons"], ["left"])
        self.assertEqual(drag_steps[1]["buttons"], ["left"])
        self.assertEqual((drag_steps[0]["x"], drag_steps[0]["y"]), (20, 30))
        self.assertEqual((drag_steps[1]["x"], drag_steps[1]["y"]), (90, 80))
        self.assertNotIn("x", drag_steps[-1])

    def test_out_of_range_aim_is_clamped_before_validation(self):
        proposal = compose_move_aim_fire(self.view, 1000, -20, state=self.state, verified_controls=self.controls)
        press = self._accept(proposal)["steps"][0]
        self.assertEqual((press["x"], press["y"]), (199, 0))

    def test_animation_lock_refuses_every_composite_before_a_press(self):
        for animation in (TriState.TRUE, TriState.UNKNOWN):
            view = _view(animation)
            proposals = (
                compose_move_aim_fire(view, 40, 70, move_key="d", state=self.state),
                compose_hover_key(view, 25, 80, "e", state=self.state),
                compose_press_release_edge(view, key="e", state=self.state),
                compose_drag_hold(view, 20, 30, 90, 80, state=self.state),
            )
            for proposal in proposals:
                with self.subTest(animation=animation, skill=proposal.skill_id):
                    self.assertTrue(proposal.abstained)
                    self.assertEqual(proposal.tool, "skip")
                    self.assertIn("animation_lock", proposal.evidence)
                    filtered = SafetyShield.filter(view, self.state, proposal, self.controls)
                    self.assertEqual(filtered.tool, "skip")
                    self.assertFalse(filtered.action_params().get("steps"))


class CoastAndEmptyGridTests(unittest.TestCase):
    def test_explore_tiebreak_only_when_stopped_and_explicit(self):
        controls = {"move_left": {"key": "a"}, "move_right": {"key": "d"}}
        still = _world(verified_controls=controls)
        moving = _world(verified_controls=controls, hero_vel=np.array([4.0, 0.0]))
        explicit = _spec("constant_velocity", [], explore=0.5)
        passive = _spec("constant_velocity", [], explore=0.25)
        self.assertTrue(exec_constant_velocity(still, explicit).params["steps"][0]["keys"])
        self.assertFalse(any(step.get("keys") for step in exec_constant_velocity(still, passive).params["steps"]))
        self.assertFalse(any(step.get("keys") for step in exec_constant_velocity(moving, explicit).params["steps"]))

    def test_empty_grid_stays_skip_unless_a_live_probe_applies(self):
        controls = {"move_left": {"key": "a"}, "move_right": {"key": "d"}}
        quiet = _world(verified_controls=controls)
        live = _world(verified_controls=controls, allow_live_exploration=True)
        spec = _spec("grid", [], explore=0.5)
        self.assertEqual(PolicyExecutor().step(quiet, spec).tool, "skip")
        self.assertEqual(PolicyExecutor().step(live, spec).tool, "sequence")
        self.assertTrue(PolicyExecutor().step(live, spec).params["steps"][0]["keys"])


if __name__ == "__main__":
    unittest.main()
