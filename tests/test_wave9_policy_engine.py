"""unittest suite for ggc_policy_v2 policy_engine."""

from __future__ import annotations

import json
import statistics
import time
import unittest

import numpy as np

from src.game_compiler.policy_engine import (
    PolicyExecutor,
    PolicySpec,
    PolicyWorldState,
    SCHEMA_VERSION,
    compile_heuristic_policy,
    validate_policy_spec,
)


def _valid_raw() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "ttl_frames": 600,
        "model_class": "constant_velocity",
        "weights": {"survive": 1.0, "reward": 0.8, "progress": 0.5, "explore": 0.3},
        "rules": [
            {
                "id": "r1",
                "when": {"fact": "hazard_imminent", "op": "eq", "value": True},
                "action_kind": "evade_max_ttc",
            }
        ],
        "params": {
            "ttc_horizon_frames": 8,
            "dodge_margin_px": 16.0,
            "bfs_horizon": 8,
            "bfs_budget_us": 2000,
            "roi_min_samples": 2,
            "stall_frames": 120,
        },
    }


def _base_world(**overrides) -> PolicyWorldState:
    w = PolicyWorldState(
        frame=1,
        cadence=20.0,
        viewport_wh=(640, 480),
        hero_xy=np.array([100.0, 200.0]),
        hero_vel=np.array([4.0, 0.0]),
        verified_controls={
            "move_left": {"key": "ArrowLeft"},
            "move_right": {"key": "ArrowRight"},
            "move_up": {"key": "ArrowUp"},
            "move_down": {"key": "ArrowDown"},
            "primary_action": {"key": " "},
            "jump": {"key": "ArrowUp"},
        },
        threats=np.zeros((0, 5)),
        rewards=np.zeros((0, 3)),
        static_targets=(),
        hud_slope=0.1,
        min_ttc_frames=20.0,
        modal_open=False,
        awaiting_commit=False,
        grid_hash=1,
        grid_valid_dirs={},
        scene_hash=1,
        facts={"gameplay_confirmed": True, "on_ground": True},
    )
    for k, v in overrides.items():
        setattr(w, k, v)
    return w


def _spec(model_class: str, **params) -> PolicySpec:
    raw = _valid_raw()
    raw["model_class"] = model_class
    raw["rules"] = []
    raw["params"].update(params)
    spec, err = validate_policy_spec(raw)
    assert spec is not None, err
    return spec


def _has_explicit_release(decision) -> bool:
    if decision.tool != "sequence":
        return True
    steps = decision.params.get("steps", [])
    return len(steps) >= 2 and steps[-1].get("keys") == []


class ValidatePolicySpecTests(unittest.TestCase):
    def test_valid_spec_accepts(self) -> None:
        spec, errors = validate_policy_spec(_valid_raw())
        self.assertEqual(errors, [])
        self.assertIsNotNone(spec)
        self.assertEqual(spec.model_class, "constant_velocity")

    def test_oversize_json_rejects(self) -> None:
        bloated = _valid_raw()
        bloated["padding"] = "x" * 9000
        spec, errors = validate_policy_spec(bloated)
        self.assertIsNone(spec)
        self.assertIn("json_too_large", errors)

    def test_bad_weight_rejects(self) -> None:
        raw = _valid_raw()
        raw["weights"]["survive"] = 3.0
        spec, errors = validate_policy_spec(raw)
        self.assertIsNone(spec)
        self.assertTrue(any("bad_weight" in e for e in errors))

    def test_unknown_fact_rejects(self) -> None:
        raw = _valid_raw()
        raw["rules"][0]["when"]["fact"] = "not_a_real_fact"
        spec, errors = validate_policy_spec(raw)
        self.assertIsNone(spec)
        self.assertTrue(any("unknown_fact" in e for e in errors))

    def test_bad_model_class_rejects(self) -> None:
        raw = _valid_raw()
        raw["model_class"] = "fps_shooter"
        spec, errors = validate_policy_spec(raw)
        self.assertIsNone(spec)
        self.assertIn("bad_model_class", errors)


class ExecutorTests(unittest.TestCase):
    def test_constant_velocity_evade_and_release(self) -> None:
        threats = np.array([[105.0, 200.0, -8.0, 0.0, 20.0]])
        world = _base_world(
            threats=threats,
            min_ttc_frames=2.0,
            facts={"hazard_imminent": True, "gameplay_confirmed": True},
        )
        ex = PolicyExecutor()
        d = ex.step(world, _spec("constant_velocity"))
        self.assertIsNotNone(d)
        assert d is not None
        self.assertEqual(d.tool, "sequence")
        self.assertEqual(d.reason, "evade_max_ttc")
        self.assertTrue(_has_explicit_release(d))

    def test_incremental_explore_then_roi(self) -> None:
        targets = (
            {
                "id": "a",
                "x": 50,
                "y": 50,
                "clickable": True,
                "cost": 10,
                "delta_score": 30,
                "samples": 0,
            },
            {
                "id": "b",
                "x": 200,
                "y": 200,
                "clickable": True,
                "cost": 5,
                "delta_score": 20,
                "samples": 5,
            },
        )
        world = _base_world(static_targets=targets, facts={"budget": 10})
        ex = PolicyExecutor()
        d1 = ex.step(world, _spec("incremental", roi_min_samples=2))
        self.assertEqual(d1.tool, "click")
        self.assertEqual(d1.reason, "explore_roi")

        world2 = _base_world(static_targets=targets, facts={"budget": 10})
        for t in targets:
            if t["id"] == "a":
                t = dict(t)
                t["samples"] = 2
        world2 = _base_world(
            static_targets=(
                {**targets[0], "samples": 2},
                targets[1],
            ),
            facts={"budget": 10},
        )
        d2 = ex.step(world2, _spec("incremental", roi_min_samples=2))
        self.assertEqual(d2.reason, "max_roi")
        self.assertEqual(d2.params["x"], 200)

    def test_grid_anti_loop(self) -> None:
        ex = PolicyExecutor()
        ex.visited_hashes.update({10, 11})
        world = _base_world(
            grid_hash=10,
            grid_valid_dirs={"left": 11, "right": 99, "up": 12},
        )
        d = ex.step(world, _spec("grid"))
        self.assertEqual(d.tool, "sequence")
        steps = d.params["steps"]
        self.assertEqual(steps[0]["keys"], ["ArrowRight"])
        self.assertTrue(_has_explicit_release(d))

    def test_kinematic_jump_sequence(self) -> None:
        threats = np.array([[140.0, 200.0, -1.0, 0.0, 5.0]])
        world = _base_world(hero_xy=np.array([100.0, 200.0]), threats=threats)
        d = PolicyExecutor().step(world, _spec("kinematic", dodge_margin_px=20.0))
        self.assertEqual(d.tool, "sequence")
        self.assertIn(d.reason, ("platform_jump", "approach"))
        self.assertTrue(_has_explicit_release(d))

    def test_turn_based_commit(self) -> None:
        targets = (
            {"id": "card", "x": 100, "y": 300, "clickable": True, "delta_score": 2.0, "samples": 0},
            {"id": "end", "x": 500, "y": 400, "clickable": True, "commit": True, "delta_score": 0, "samples": 1},
        )
        world = _base_world(static_targets=targets, awaiting_commit=False)
        ex = PolicyExecutor()
        d1 = ex.step(world, _spec("turn_based"))
        self.assertEqual(d1.reason, "try_target")
        world2 = _base_world(static_targets=targets, awaiting_commit=True)
        d2 = ex.step(world2, _spec("turn_based"))
        self.assertEqual(d2.reason, "commit_turn")
        self.assertEqual(d2.tool, "click")

    def test_ui_stack_modal(self) -> None:
        targets = (
            {"id": "low", "x": 100, "y": 100, "clickable": True, "contrast": 0.2},
            {"id": "ok", "x": 500, "y": 420, "clickable": True, "contrast": 0.95, "blink": 0.5},
        )
        world = _base_world(static_targets=targets, modal_open=True)
        d = PolicyExecutor().step(world, _spec("ui_stack"))
        self.assertEqual(d.tool, "click")
        self.assertEqual(d.params["x"], 500)


class PerfTests(unittest.TestCase):
    def test_step_p95_under_3ms(self) -> None:
        threats = np.array([[300.0, 200.0, -5.0, 0.0, 15.0] for _ in range(12)])
        rewards = np.array([[400.0, 150.0, 0.9] for _ in range(8)])
        world = _base_world(threats=threats, rewards=rewards, min_ttc_frames=5.0)
        spec = _spec("constant_velocity")
        ex = PolicyExecutor()
        timings: list[float] = []
        for i in range(500):
            world.frame = i
            t0 = time.perf_counter_ns()
            ex.step(world, spec)
            timings.append((time.perf_counter_ns() - t0) / 1e6)
        p95 = statistics.quantiles(timings, n=20)[18]
        self.assertLess(p95, 3.0, f"P95={p95:.3f}ms max={max(timings):.3f}ms")


class CompileHeuristicTests(unittest.TestCase):
    def test_compile_never_empty(self) -> None:
        for cls in (None, "grid", "ui_stack"):
            world = _base_world(modal_open=(cls == "ui_stack"), grid_valid_dirs={"right": 2} if cls == "grid" else {})
            spec = compile_heuristic_policy(world, cls)
            d = PolicyExecutor().step(world, spec)
            self.assertIsNotNone(d)
            self.assertIn(spec.model_class, {"constant_velocity", "grid", "ui_stack", "incremental", "kinematic", "turn_based"})


if __name__ == "__main__":
    unittest.main()