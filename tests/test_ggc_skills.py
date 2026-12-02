"""Contracts for scene-bound P0 aiming, grid pulses, and pointer drags."""
from __future__ import annotations

import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GGA_ROOT = Path(os.environ.get("GGA_ROOT", ROOT / "data")).resolve()
for path in (ROOT, GGA_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from gga.inputs import schedule
    from gga.protocol import validate
except ModuleNotFoundError as exc:
    if exc.name != "gga":
        raise
    OFFICIAL_API = False
else:
    OFFICIAL_API = True

from src.game_compiler.contracts import FrameStamp, FrameView, TargetHandle, TriState
from src.game_compiler.skills import SkillExecutor


TARGET = TargetHandle(
    "target", "entity", "visible object", 0.375, 0.625, 0.1, 0.1, 0.96,
    expires_at_frame=36, scene_epoch=2, episode_epoch=3, vx=0.5, vy=-0.5,
)
FIRE = {"fire_frames": 2}
DRAG = {"dx_norm": -0.25, "dy_norm": 0.25, "hold_frames": 2}
GRID = {"direction": "right", "lockout_safe": True}
NEUTRAL = {"keys": [], "buttons": [], "duration_frames": 0}


def _view(
    *, targets: tuple[TargetHandle, ...] = (TARGET,), capabilities=frozenset({"keyboard", "mouse"}),
    facts=None, input_state=None,
) -> FrameView:
    return FrameView(
        FrameStamp(3, 2, 20), (640, 480), capabilities, targets,
        {"gameplay_confirmed": TriState.TRUE, "hazard_imminent": TriState.FALSE,
         "animation_active": TriState.FALSE, **(facts or {})},
        {},
        {"keys": [], "buttons": [], "pointer": None, "program": [], "grid_frames": 4,
         "allowed_move_keys": ["a", "d", "s", "w"], **(input_state or {})},
    )


class GGCNewSkillGuards(unittest.TestCase):
    def setUp(self):
        self.skills = SkillExecutor()

    def test_pointer_skills_abstain_on_untrusted_duplicate_or_wrong_generation_targets(self):
        for skill_id, args in (("aim_and_fire", FIRE), ("drag_throw", DRAG)):
            invalid_targets = (
                (),
                (TARGET, TARGET),
                (replace(TARGET, episode_epoch=2),),
                (replace(TARGET, scene_epoch=1),),
                (replace(TARGET, expires_at_frame=23),),
                (replace(TARGET, visible=False),),
                (replace(TARGET, conf=float("nan")),),
                (replace(TARGET, cx=1.01),),
                (replace(TARGET, kind="ocr_button"),),
            )
            for targets in invalid_targets:
                with self.subTest(skill=skill_id, targets=targets):
                    prop = self.skills.propose(skill_id, _view(targets=targets), args, target_handle="target")
                    self.assertTrue(prop.abstained)
                    self.assertEqual(prop.tool, "skip")

    def test_pointer_skills_require_explicit_gameplay_mouse_and_left_button(self):
        for skill_id, args in (("aim_and_fire", FIRE), ("drag_throw", DRAG)):
            views = (
                _view(capabilities=frozenset({"keyboard"})),
                _view(facts={"gameplay_confirmed": TriState.FALSE}),
                _view(facts={"gameplay_confirmed": TriState.UNKNOWN}),
                _view(input_state={"allowed_click_buttons": ["right"]}),
                _view(facts={"target_visible": TriState.FALSE}),
            )
            for view in views:
                with self.subTest(skill=skill_id, view=view):
                    self.assertTrue(self.skills.propose(skill_id, view, args, target_handle="target").abstained)

    def test_pointer_skills_fail_closed_on_prediction_or_drag_geometry(self):
        for target, prediction, evidence in (
            (replace(TARGET, vx=None), 0.2, "target_velocity_unknown"),
            (replace(TARGET, vy=float("inf")), 0.1, "target_velocity_unknown"),
            (replace(TARGET, vx=5.0), 0.25, "aim_outside_viewport"),
            (TARGET, float("nan"), "invalid_fire_arguments"),
        ):
            with self.subTest(prediction=prediction, evidence=evidence):
                prop = self.skills.propose(
                    "aim_and_fire", _view(targets=(target,)), {**FIRE, "prediction_s": prediction},
                    target_handle="target",
                )
                self.assertEqual(prop.evidence, f"abstain:{evidence}")
        for args, evidence in (
            ({**DRAG, "dx_norm": 0, "dy_norm": 0}, "drag_geometry_unverified"),
            ({**DRAG, "dy_norm": 0.5}, "drag_geometry_unverified"),
            ({**DRAG, "hold_frames": True}, "invalid_drag_arguments"),
            ({**DRAG, "dx_norm": float("inf")}, "invalid_drag_arguments"),
        ):
            with self.subTest(evidence=evidence):
                prop = self.skills.propose("drag_throw", _view(), args, target_handle="target")
                self.assertEqual(prop.evidence, f"abstain:{evidence}")

    def test_grid_uses_runtime_animation_and_confirmed_direction_mapping(self):
        for lockout in (TriState.TRUE, TriState.UNKNOWN):
            prop = self.skills.propose("grid_step", _view(facts={"animation_active": lockout}), GRID)
            self.assertEqual(prop.evidence, "abstain:animation_lockout_unverified")
        for args, view, evidence in (
            ({**GRID, "lockout_safe": False}, _view(), "animation_lockout_unverified"),
            ({**GRID, "lockout_safe": 1}, _view(), "animation_lockout_unverified"),
            (GRID, _view(input_state={"allowed_move_keys": ["ArrowUp"]}), "direction_unmapped"),
            (GRID, _view(capabilities=frozenset({"mouse"})), "keyboard_gameplay_unconfirmed"),
            (GRID, _view(facts={"gameplay_confirmed": TriState.UNKNOWN}), "keyboard_gameplay_unconfirmed"),
        ):
            with self.subTest(evidence=evidence):
                self.assertEqual(self.skills.propose("grid_step", view, args).evidence, f"abstain:{evidence}")


@unittest.skipUnless(OFFICIAL_API, "official GGA API 1.3 bundle is unavailable")
class GGCNewSkillScheduleTests(unittest.TestCase):
    def setUp(self):
        self.skills = SkillExecutor()

    def _compiled(self, proposal):
        self.assertFalse(proposal.abstained, proposal.evidence)
        steps = validate(proposal.tool, proposal.action_params(), 640, 480)["steps"]
        self.assertEqual(steps[0], NEUTRAL)
        self.assertEqual(steps[-1], NEUTRAL)
        return steps

    def test_aim_projects_only_trusted_target_velocity_and_releases_left(self):
        prop = self.skills.propose("aim_and_fire", _view(), {**FIRE, "prediction_s": 0.25},
                                   target_handle="target", max_frames=2)
        steps = self._compiled(prop)
        self.assertEqual((steps[1]["x"], steps[1]["y"], steps[1]["buttons"]), (320, 240, ["left"]))
        self.assertEqual(schedule(steps, 24, set(), set()), ([24, 24, 26], 26, 0))
        self.assertEqual(prop.lease_frames, 2)

    def test_grid_pulse_has_one_frame_key_exposure_and_accounts_for_held_repress(self):
        view = _view()
        prop = self.skills.propose("grid_step", view, GRID, max_frames=1)
        steps = self._compiled(prop)
        self.assertEqual(steps[1]["keys"], ["d"])
        self.assertEqual(schedule(steps, 24, set(), set()), ([24, 24, 25], 25, 0))
        self.assertEqual(prop.lease_frames, 1)

        busy = _view(
            facts={"running_program_safe": TriState.TRUE},
            input_state={"program": [
                {"keys": ["d"], "buttons": [], "start_frame": 21, "end_frame": 25},
            ]},
        )
        self.assertTrue(self.skills.propose("grid_step", busy, GRID, max_frames=1).abstained)
        prop = self.skills.propose("grid_step", busy, GRID, max_frames=2)
        self.assertEqual(schedule(self._compiled(prop), 24, {"d"}, set()), ([24, 25, 26], 26, 1))
        self.assertEqual(prop.lease_frames, 2)

    def test_drag_releases_after_distinct_hold_and_move_and_fits_risk_cap(self):
        args = {**DRAG, "hold_frames": 4}
        view = _view()
        self.assertTrue(self.skills.propose("drag_throw", view, args, target_handle="target", max_frames=4).abstained)
        prop = self.skills.propose("drag_throw", view, args, target_handle="target", max_frames=5)
        steps = self._compiled(prop)
        self.assertEqual([(step["x"], step["y"], step["buttons"]) for step in steps[1:3]],
                         [(240, 300, ["left"]), (80, 420, ["left"])])
        self.assertEqual(schedule(steps, 24, set(), set()), ([24, 24, 28, 29], 29, 0))
        self.assertEqual(prop.lease_frames, 5)
        danger = _view(facts={"hazard_imminent": TriState.UNKNOWN})
        self.assertTrue(self.skills.propose("drag_throw", danger, args, target_handle="target", max_frames=5).abstained)

    def test_aim_and_drag_reject_unaccounted_mouse_shift(self):
        view = _view(
            facts={"running_program_safe": TriState.TRUE}, input_state={"buttons": ["left"], "pointer": [40, 20]},
        )
        for skill_id, args, nominal in (("aim_and_fire", FIRE, 2), ("drag_throw", DRAG, 3)):
            with self.subTest(skill=skill_id):
                short = self.skills.propose(skill_id, view, args, target_handle="target", max_frames=nominal)
                self.assertTrue(short.abstained)
                exact = self.skills.propose(skill_id, view, args, target_handle="target", max_frames=nominal + 1)
                starts, end, shift = schedule(self._compiled(exact), 24, set(), {"left"}, (40, 20))
                self.assertEqual((starts[-1] - 24, end - 24, shift), (nominal + 1, nominal + 1, 1))
                self.assertEqual(exact.lease_frames, nominal + 1)

    def test_unknown_held_state_cannot_certify_a_new_sequence(self):
        view = _view(facts={"running_program_safe": TriState.TRUE}, input_state={"buttons_known": False})
        prop = self.skills.propose("aim_and_fire", view, FIRE, target_handle="target")
        self.assertEqual(prop.evidence, "abstain:irrevocable_prefix_unproven")
