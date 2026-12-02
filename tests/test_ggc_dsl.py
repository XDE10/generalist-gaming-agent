"""Strict schema and fuzz/mutation tests for GGC DSL v1 (>=1,000 mutated inputs rejected)."""
from __future__ import annotations

import json
import math
import random
import sys
import unittest
from pathlib import Path
from types import MappingProxyType

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.game_compiler.contracts import ActionProposal, CompileRequest, FrameStamp, FrameView, PrimitiveSpec, TriState
from src.game_compiler.dsl import DSLValidationError, parse_validate
from src.game_compiler.skills import SKILL_CATALOG

STAMP = FrameStamp(episode_epoch=1, scene_epoch=2, frame=40)


def _valid_plan() -> dict:
    return {
        "schema_version": "ggc_dsl_v1",
        "plan_version": 1,
        "ttl_frames": 24,
        "primary": {
            "option_id": "click_upgrade",
            "goal": "Activate visible upgrade target",
            "preconditions": [{"fact": "gameplay_confirmed", "expected": "TRUE"}],
            "invariants": [{"fact": "hazard_imminent", "expected": "FALSE"}],
            "steps": [
                {
                    "op": "call_skill",
                    "skill_id": "activate_target",
                    "target_handle": "t_01",
                    "args": {"button": "left"},
                    "max_frames": 2,
                },
                {
                    "op": "observe_until",
                    "args": {"wait_fact": "target_resolved"},
                    "max_frames": 4,
                },
            ],
            "postconditions": [{"fact": "target_resolved", "expected": "TRUE"}],
            "abort_conditions": [{"fact": "hazard_imminent", "expected": "TRUE"}],
            "ttl_frames": 20,
            "max_calls": 3,
        },
        "fallbacks": [
            {
                "option_id": "safe_observe",
                "goal": "Observe safely",
                "preconditions": [],
                "invariants": [],
                "steps": [{"op": "call_skill", "skill_id": "observe", "max_frames": 4}],
                "postconditions": [],
                "abort_conditions": [{"fact": "hazard_imminent", "expected": "TRUE"}],
                "ttl_frames": 12,
                "max_calls": 2,
            }
        ],
    }


class GGCDSLValidationTests(unittest.TestCase):
    def test_valid_plan_parses_cleanly(self) -> None:
        plan = parse_validate(
            _valid_plan(),
            SKILL_CATALOG,
            issued_stamp=STAMP,
            allowed_targets={"t_01"},
        )
        self.assertEqual(plan.primary.option_id, "click_upgrade")
        self.assertEqual(plan.expires_at_frame, 64)
        self.assertEqual(len(plan.fallbacks), 1)

    def test_requires_trusted_stamp_and_registered_compiler_skills(self) -> None:
        with self.assertRaisesRegex(DSLValidationError, "issued_stamp"):
            parse_validate(_valid_plan(), SKILL_CATALOG)
        for stamp in (FrameStamp(True, 2, 40), FrameStamp(1, -2, 40), FrameStamp(1, 2, 40.0)):
            with self.subTest(stamp=stamp), self.assertRaisesRegex(DSLValidationError, "issued_stamp"):
                parse_validate(_valid_plan(), SKILL_CATALOG, issued_stamp=stamp)
        plan = _valid_plan()
        plan["primary"]["steps"][0]["skill_id"] = "custom"
        with self.assertRaisesRegex(DSLValidationError, "Unregistered skill"):
            parse_validate(plan, (*SKILL_CATALOG, "custom"), issued_stamp=STAMP)

    def test_rejects_duplicate_keys_at_multiple_depths_and_nonfinite_json(self) -> None:
        raw = json.dumps(_valid_plan())
        for key, replacement in (
            ('"plan_version": 1', '"plan_version": 1, "plan_version": 2'),
            ('"button": "left"', '"button": "right", "button": "left"'),
            ('"fact": "gameplay_confirmed"', '"fact": "done", "fact": "gameplay_confirmed"'),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(DSLValidationError, "Duplicate JSON key"):
                parse_validate(raw.replace(key, replacement), SKILL_CATALOG, issued_stamp=STAMP)
        for value in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(value=value), self.assertRaisesRegex(DSLValidationError, "Non-finite"):
                parse_validate(raw.replace('"plan_version": 1', f'"plan_version": {value}'), SKILL_CATALOG, issued_stamp=STAMP)

    def test_rejects_specific_schema_boundaries(self) -> None:
        step = ("primary", "steps", 0)
        cases = (
            (("extra",), 1, "unknown keys"),
            ((5,), 1, "unknown keys"),
            (step + ("args",), [], "args must be an object"),
            (step + ("args",), None, "args must be an object"),
            (step + ("skill_id",), "raw_tool", "Unregistered skill"),
            (step + ("args", "x"), 420, "unknown keys"),
            (step + ("max_frames",), 20, "max_frames"),
            (step + ("target_handle",), "640,360", "symbolic identifier"),
            (("primary", "steps", 1, "skill_id"), "observe", "must not specify skill_id"),
            (("primary", "steps", 1, "args"), {}, r"args\.wait_fact"),
            (("primary", "steps", 1, "args", "wait_fact"), "made_up", "registered fact"),
            (("primary", "preconditions", 0, "fact"), "made_up", "registered fact"),
            (("primary", "preconditions", 0, "expected"), "UNKNOWN", "cannot authorize UNKNOWN"),
            (("primary", "preconditions"), [{"fact": "done"}] * 33, "Total predicates"),
            (("primary", "steps"), [_valid_plan()["primary"]["steps"][0]] * 5, "steps must have"),
            (("primary", "goal"), "A" * 97, "goal"),
            (("fallbacks",), _valid_plan()["fallbacks"] * 3, "fallbacks"),
        )
        for path, value, reason in cases:
            with self.subTest(path=path, reason=reason), self.assertRaisesRegex(DSLValidationError, reason):
                parse_validate(self._mutate(path, value), SKILL_CATALOG, issued_stamp=STAMP)
        with self.assertRaisesRegex(DSLValidationError, "Unknown target handle"):
            parse_validate(_valid_plan(), SKILL_CATALOG, issued_stamp=STAMP, allowed_targets=())
        with self.assertRaisesRegex(DSLValidationError, "16 KiB"):
            parse_validate('"' + '游' * 6000 + '"', SKILL_CATALOG, issued_stamp=STAMP)

    @staticmethod
    def _mutate(path: tuple, value: object) -> dict:
        mutated = _valid_plan()
        parent = mutated
        for component in path[:-1]:
            parent = parent[component]
        parent[path[-1]] = value
        return mutated

    def test_typed_skill_args_are_checked_after_skill_resolution(self) -> None:
        valid = {
            "op": "call_skill", "skill_id": "reactive_move", "max_frames": 4,
            "args": {"max_commit_frames": 4, "safety_margin": 0.45, "key_hint": "w", "avoid_hazard": True},
        }
        path = ("primary", "steps", 0)
        parse_validate(self._mutate(path, valid), SKILL_CATALOG, issued_stamp=STAMP)
        for key, value in (
            ("max_commit_frames", "four"), ("max_commit_frames", True), ("max_commit_frames", 5),
            ("safety_margin", math.inf), ("safety_margin", math.nan), ("safety_margin", 10**5000),
            ("safety_margin", -0.05), ("safety_margin", 2.001), ("key_hint", []), ("key_hint", "Space"),
            ("avoid_hazard", 1), ("avoid_hazard", "true"),
        ):
            mutated = {**valid, "args": {**valid["args"], key: value}}
            with self.subTest(key=key, kind=type(value).__name__), self.assertRaisesRegex(DSLValidationError, key):
                parse_validate(self._mutate(path, mutated), SKILL_CATALOG, issued_stamp=STAMP)

    def test_wave_two_skills_require_symbolic_targets_and_typed_arguments(self) -> None:
        path = ("primary", "steps", 0)
        aim = {
            "op": "call_skill", "skill_id": "aim_and_fire", "target_handle": "t_01",
            "args": {"fire_frames": 2, "prediction_s": 0.15}, "max_frames": 3,
        }
        grid = {
            "op": "call_skill", "skill_id": "grid_step",
            "args": {"direction": "right", "lockout_safe": True}, "max_frames": 1,
        }
        drag = {
            "op": "call_skill", "skill_id": "drag_throw", "target_handle": "t_01",
            "args": {"hold_frames": 4, "dx_norm": -0.5, "dy_norm": 0.5}, "max_frames": 5,
        }
        self.assertTrue({"aim_and_fire", "grid_step", "drag_throw"} <= set(SKILL_CATALOG))
        for step in (aim, grid, drag):
            plan = parse_validate(self._mutate(path, step), SKILL_CATALOG, issued_stamp=STAMP, allowed_targets=["t_01"])
            self.assertEqual(plan.primary.steps[0].skill_id, step["skill_id"])
            self.assertEqual(plan.primary.steps[0].args, step["args"])
        for step, key, value in (
            (aim, "fire_frames", True), (aim, "fire_frames", 5), (aim, "fire_frames", 4),
            (aim, "prediction_s", -0.001), (aim, "prediction_s", 0.26), (aim, "prediction_s", math.nan),
            (aim, "x", 124), (grid, "direction", "up-left"), (grid, "direction", []),
            (grid, "lockout_safe", 1), (grid, "lockout_safe", "true"),
            (drag, "dx_norm", 0.51), (drag, "dy_norm", math.inf), (drag, "dy_norm", True),
            (drag, "hold_frames", "four"), (drag, "x2", 124),
        ):
            with self.subTest(skill=step["skill_id"], key=key, value=value), self.assertRaisesRegex(DSLValidationError, key):
                bad = {**step, "args": {**step["args"], key: value}}
                parse_validate(self._mutate(path, bad), SKILL_CATALOG, issued_stamp=STAMP)
        with self.assertRaisesRegex(DSLValidationError, "hold_frames"):
            parse_validate(self._mutate(path, {**drag, "max_frames": 4}), SKILL_CATALOG, issued_stamp=STAMP)
        for step in (aim, drag):
            with self.subTest(skill=step["skill_id"]):
                with self.assertRaisesRegex(DSLValidationError, "Unknown target handle"):
                    parse_validate(self._mutate(path, step), SKILL_CATALOG, issued_stamp=STAMP, allowed_targets=[])
                with self.assertRaisesRegex(DSLValidationError, "target_handle"):
                    missing_target = {k: v for k, v in step.items() if k != "target_handle"}
                    parse_validate(self._mutate(path, missing_target), SKILL_CATALOG, issued_stamp=STAMP)
        with self.assertRaisesRegex(DSLValidationError, "does not accept a target handle"):
            parse_validate(self._mutate(path, {**grid, "target_handle": "t_01"}), SKILL_CATALOG, issued_stamp=STAMP)
        with self.assertRaisesRegex(DSLValidationError, "missing.*lockout_safe"):
            incomplete = {**grid, "args": {"direction": "left"}}
            parse_validate(self._mutate(path, incomplete), SKILL_CATALOG, issued_stamp=STAMP)
        plan = _valid_plan()
        plan["primary"]["steps"][1]["args"]["wait_fact"] = "animation_active"
        parse_validate(plan, SKILL_CATALOG, issued_stamp=STAMP)

    def test_wave_three_schema_bounds_and_symbolic_inputs(self) -> None:
        path = ("primary", "steps", 0)
        steer = {
            "op": "call_skill", "skill_id": "steer_drive", "max_frames": 4,
            "args": {"steering": "right", "throttle": "medium", "horizon_frames": 4},
        }
        jump = {
            "op": "call_skill", "skill_id": "platform_jump", "target_handle": "platform_1",
            "args": {"lateral_direction": "left", "jump_style": "hold_short", "jump_control_id": "jump",
                     "max_air_frames": 16, "require_landing": True},
        }
        phase = {
            "op": "call_skill", "skill_id": "phase_timing", "target_handle": "phase_source_1", "max_frames": 1,
            "args": {"action_control_id": "confirm", "action_kind": "release", "target_phase": "open_window",
                     "tolerance_frames": 0, "max_wait_frames": 40},
        }
        hover = {
            "op": "call_skill", "skill_id": "hover_and_scroll", "target_handle": "scroll_1",
            "args": {"operation": "scroll_down", "scroll_extent": "small", "expected_reveal": "page_change"},
        }
        self.assertEqual(len(SKILL_CATALOG), len(set(SKILL_CATALOG)))
        self.assertEqual(len(SKILL_CATALOG), 10)
        for step in (steer, {**steer, "target_handle": "lane_1"}, jump, phase, hover):
            targets = [step["target_handle"]] if "target_handle" in step else []
            plan = parse_validate(self._mutate(path, step), SKILL_CATALOG, issued_stamp=STAMP, allowed_targets=targets)
            self.assertEqual(plan.primary.steps[0].args, step["args"])
            self.assertEqual(plan.primary.steps[0].target_handle, step.get("target_handle"))
        for step, key, value in (
            (steer, "steering", "forward"), (steer, "brake", "firm"), (steer, "horizon_frames", 5),
            (steer, "horizon_frames", True), (steer, "radians", 0.5), (steer, "throttle", "sprint"),
            (jump, "jump_style", "hold_forever"), (jump, "max_air_frames", 17),
            (jump, "require_landing", 0), (jump, "jump_control_id", "space+shift"),
            (jump, "target_x", 390), (phase, "action_kind", "hold"),
            (phase, "action_control_id", []), (phase, "target_phase", "left"),
            (phase, "tolerance_frames", True), (phase, "tolerance_frames", 3),
            (phase, "max_wait_frames", 41), (phase, "action_frame", 25),
            (hover, "operation", "click"), (hover, "operation", "hover_then_scroll"),
            (hover, "scroll_extent", "medium"), (hover, "hover_observe_frames", "two"),
            (hover, "expected_reveal", "buy"), (hover, "dy", 300),
        ):
            with self.subTest(skill=step["skill_id"], key=key), self.assertRaisesRegex(DSLValidationError, key):
                raw = {**step, "args": {**step["args"], key: value}}
                parse_validate(self._mutate(path, raw), SKILL_CATALOG, issued_stamp=STAMP)
        for step in (jump, phase, hover):
            with self.subTest(skill=step["skill_id"]):
                without_target = {key: value for key, value in step.items() if key != "target_handle"}
                with self.assertRaisesRegex(DSLValidationError, "target_handle"):
                    parse_validate(self._mutate(path, without_target), SKILL_CATALOG, issued_stamp=STAMP)
                with self.assertRaisesRegex(DSLValidationError, "Unknown target handle"):
                    parse_validate(self._mutate(path, step), SKILL_CATALOG, issued_stamp=STAMP, allowed_targets=[])

    def test_1200_seeded_mutations_reach_the_intended_validation_branch(self) -> None:
        rng = random.Random(2026)
        step = ("primary", "steps", 0)
        for i in range(100):
            mutations = (
                (("schema_version",), f"v_{i}", "Unsupported schema"),
                (step + ("skill_id",), f"unknown_skill_{i}", "Unregistered skill"),
                (step + ("args", f"x_{i}"), rng.random(), "unknown keys"),
                (step + ("max_frames",), rng.randint(9, 999), "max_frames"),
                (("primary", "ttl_frames"), str(rng.randint(4, 120)), "option.ttl_frames"),
                (step + ("op",), f"python_{i}", "step.*op"),
                (("primary", "preconditions", 0, "fact"), f"unregistered_{i}", "registered fact"),
                (step + ("args",), [i], "args must be an object"),
                (step + ("args", "button"), f"wrong_{i}", "args.button"),
                (("primary", "steps", 1, "args", "wait_fact"), ["done", i], "args.wait_fact"),
                (("plan_version",), {"value": i}, "plan_version"),
                (("primary", "preconditions", 0, "expected"), i, "expected"),
            )
            for path, value, reason in mutations:
                with self.subTest(i=i, path=path), self.assertRaisesRegex(DSLValidationError, reason):
                    raw = json.dumps(self._mutate(path, value)) if i % 2 else self._mutate(path, value)
                    parse_validate(raw, SKILL_CATALOG, issued_stamp=STAMP)

    def test_public_snapshots_and_verified_args_are_deeply_frozen(self) -> None:
        source = {"steps": [{"keys": ["w"], "duration_frames": 1}]}
        wrapped = MappingProxyType(source)
        view = FrameView(STAMP, [320, 240], {"keyboard"}, [], {"done": TriState.FALSE}, {}, wrapped)
        request = CompileRequest("req", STAMP, "", "", (320, 240), {}, (wrapped,), (), SKILL_CATALOG)
        primitive = PrimitiveSpec("call_skill", "observe", args=wrapped)
        proposal = ActionProposal("sequence", wrapped, 1, "test")
        source["steps"][0]["keys"].append("s")
        source["other"] = True
        for snapshot in (view.input_state, request.targets[0], primitive.args, proposal.params):
            self.assertIsInstance(snapshot, MappingProxyType)
            self.assertEqual(snapshot["steps"][0]["keys"], ("w",))
            self.assertNotIn("other", snapshot)
            with self.assertRaises(TypeError):
                snapshot["steps"][0]["duration_frames"] = 4
        action_params = proposal.action_params()
        action_params["steps"][0]["keys"].append("s")
        self.assertEqual(proposal.params["steps"][0]["keys"], ("w",))
        raw = _valid_plan()
        plan = parse_validate(raw, SKILL_CATALOG, issued_stamp=STAMP)
        raw["primary"]["steps"][0]["args"]["button"] = "right"
        with self.assertRaises(TypeError):
            plan.primary.steps[0].args["button"] = "right"
        self.assertEqual(plan.primary.steps[0].args["button"], "left")


if __name__ == "__main__":
    unittest.main()
