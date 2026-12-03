"""Verify mounted optional CPG v3 nodes at the shield and protocol boundary."""

from dataclasses import replace
import json
from math import ceil
from time import perf_counter_ns
import unittest

import numpy as np
from gga.protocol import validate

from scripts.build_submission_bundle import RUNTIME_FILES
from src.game_compiler.contracts import FrameStamp, FrameView, TriState
from src.game_compiler.cpg_v3_adapter import CPGv3VLMAdapter
from src.game_compiler.cpg_v3_graph import SCHEMA_VERSION, CPGv3Entity, CPGv3Observation, CPGv3Runtime
from src.game_compiler.evidence import evidence_record
from src.game_compiler.gesture_prober import GestureOutcome
from src.game_compiler.safety_shield import SafetyShield


STAMP = FrameStamp(1, 2, 12)
VIEWPORT = (160, 120)
CAPABILITIES = frozenset({"keyboard", "mouse"})
KEYS = {"primary_action": "Space", "throttle": "w", "move_right": "d", "move_left": "a"}
SLIDE = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 0, 15))
MATCH = [[r * 8 + c + 1 for c in range(8)] for r in range(8)]
MATCH[0][0] = MATCH[0][1] = MATCH[1][2] = 0
BOXES = {(r, c): (10 * c, 10 * r, 10 * (c + 1), 10 * (r + 1)) for r in range(8) for c in range(8)}
CASES = (
    ("key hold", "hold_release", {"hold_release_role": "primary_action"}),
    ("mouse hold", "hold_release", {"hold_release_xy": (25, 30)}),
    ("throttle", "throttle_sustain", {"steer_role": "move_left"}),
    ("drag", "drag_vector", {"drag_start_xy": (-30, 200), "drag_end_xy": (500, -10)}),
    ("slide", "puzzle_step", {"slide_grid": SLIDE}),
    ("match", "puzzle_step", {"match_grid": MATCH, "match_cell_bboxes": BOXES}),
    ("rotation", "puzzle_step", {"current_deg": 350, "target_deg": 20, "step_deg": 10}),
)


def _graph(node):
    return json.dumps({
        "schema_version": SCHEMA_VERSION, "nodes": ["observe", node], "initial_node": "observe",
        "edges": [
            {"src": "observe", "dst": node, "when_fact": "observation_ready",
             "when_op": "eq", "when_value": True, "priority": 0},
            {"src": node, "dst": "observe", "when_fact": "observation_ready",
             "when_op": "eq", "when_value": True, "priority": 0},
        ],
        "ttl_frames": 600, "goal_weights": {"progress": 1},
    })


def _controls(stamp, **changes):
    return {
        role: evidence_record(
            "verified_controls", stamp, {"key": key, "verified": True},
            confidence=1.0, provenance=("fixture",),
        ) | changes
        for role, key in KEYS.items()
    }


def _observation(stamp, **changes):
    return replace(CPGv3Observation(
        frame=stamp.frame, episode_epoch=stamp.episode_epoch, scene_epoch=stamp.scene_epoch,
        viewport_wh=VIEWPORT, hero_xy=(100, 60), capabilities=CAPABILITIES, verified_controls=_controls(stamp),
    ), **changes)


def _view(stamp, *, keys=()):
    return FrameView(stamp, VIEWPORT, CAPABILITIES, (), {"scene_changed": TriState.FALSE}, {},
                     {"grid_frames": 4, "keys": keys, "buttons": (), "program": ()})


class CPGv3GestureAndPuzzleTests(unittest.TestCase):
    def setUp(self):
        self.adapter = CPGv3VLMAdapter()
        self.shield = SafetyShield()

    def _mount(self, node, stamp=STAMP, compile_controls=None):
        artifact = self.adapter.compile_vlm_response(
            _graph(node), stamp=stamp, valid_mark_ids=(),
            verified_controls=_controls(stamp) if compile_controls is None else compile_controls,
        )
        self.assertIsNotNone(artifact)
        self.assertTrue(artifact.raw_valid)
        self.assertTrue(self.adapter.mount(artifact, stamp))
        return artifact

    def _step(self, stamp=STAMP, *, view=None, **changes):
        return self.adapter.step(stamp=stamp, observation=_observation(stamp, **changes),
                                 shield=self.shield, view=_view(stamp) if view is None else view)

    def _assert_wire(self, proposal, tool, skill):
        self.assertIsNotNone(proposal)
        self.assertEqual((proposal.tool, proposal.skill_id), (tool, skill))
        params = proposal.action_params()
        self.assertEqual(validate(tool, params, *VIEWPORT), params)
        return params

    def test_graph_prompt_exposes_optional_nodes_and_schema_rejects_embedded_inputs(self):
        bundle = self.adapter.build_prompt_bundle(
            stamp=STAMP, image_bgr=np.zeros((8, 8, 3), dtype=np.uint8), marks=(), facts={},
            verified_controls=_controls(STAMP), use_som=False, graph_output=True,
        )
        system_text = bundle["messages"][0]["content"][0]["text"]
        self.assertEqual(len(bundle["messages"]), 2)
        for _, node, _ in CASES:
            self.assertIn(node, system_text)
        graph = json.loads(_graph("puzzle_step"))
        graph["edges"][0]["keys"] = ["F9"]
        self.assertIsNone(self.adapter.compile_vlm_response(
            json.dumps(graph), stamp=STAMP, valid_mark_ids=(), verified_controls=_controls(STAMP),
        ))

    def test_mounted_nodes_dispatch_protocol_valid_plans_through_shield(self):
        for fixture, node, changes in CASES:
            with self.subTest(fixture=fixture):
                self.adapter.reset_for_new_game()
                self._mount(node)
                proposal = self._step(**changes)
                if fixture == "drag":
                    params = self._assert_wire(proposal, "drag", node)
                    self.assertEqual((params["x"], params["y"], params["x2"], params["y2"]), (1, 118, 158, 1))
                    continue
                steps = self._assert_wire(proposal, "sequence", node)["steps"]
                self.assertEqual(steps[-1]["keys"], [])
                self.assertEqual(steps[-1].get("buttons", []), [])
                self.assertEqual(steps[-1]["duration_frames"], 0)
                if fixture == "match":
                    self.assertEqual([(s["x"], s["y"]) for s in steps if s.get("buttons")], [(25, 5), (25, 15)])
                    self.assertEqual(steps[1], {"keys": [], "buttons": [], "duration_frames": 1})
                elif fixture == "mouse hold":
                    self.assertEqual((steps[0]["x"], steps[0]["y"], steps[0]["buttons"]), (25, 30, ["left"]))
                else:
                    expected = {"key hold": ["Space"], "throttle": ["w", "a"], "slide": ["d"], "rotation": ["d"]}
                    self.assertEqual(steps[0]["keys"], expected[fixture])
                    if node == "puzzle_step":
                        self.assertEqual(steps[0]["duration_frames"], 1)
                self.assertEqual(self.adapter.stats().shield_vetoes, 0)

    def test_collision_preempts_optional_nodes_before_planning(self):
        imminent = (CPGv3Entity((102, 60), velocity=(-2, 0), radius=1),)
        for fixture, node, changes in CASES:
            with self.subTest(fixture=fixture):
                self.adapter.reset_for_new_game()
                artifact = self._mount(node)
                runtime = CPGv3Runtime(artifact.graph_spec)
                self.assertEqual(runtime.step(_observation(STAMP, threats=imminent, **changes)).reason,
                                 "imminent_hazard")
                proposal = self._step(view=_view(STAMP, keys=("w",)), threats=imminent, **changes)
                self.assertEqual(proposal.tool, "wait")
                self.assertTrue(proposal.params["release_inputs"])
                validate(proposal.tool, proposal.action_params(), *VIEWPORT)
                self.assertEqual(self.adapter.stats().shield_vetoes, 1)

    def test_shield_vetoes_optional_plans_beyond_runtime_collision_horizon(self):
        threat = CPGv3Entity((114, 60), velocity=(-1, 0), radius=4)
        for fixture, node, changes in (CASES[2], CASES[3], CASES[5]):
            with self.subTest(fixture=fixture):
                if fixture == "throttle":
                    changes = {**changes, "steer_role": "move_right"}
                self.adapter.reset_for_new_game()
                artifact = self._mount(node)
                runtime = CPGv3Runtime(artifact.graph_spec)
                self.assertFalse(runtime.step(_observation(STAMP, threats=(threat,), **changes)).abstained)
                proposal = self._step(threats=(threat,), **changes)
                self.assertEqual(proposal.evidence, "safety_shield:evade")
                steps = self._assert_wire(proposal, "sequence", "reactive_move")["steps"]
                self.assertEqual(steps[0]["keys"], ["a"])
                self.assertEqual(self.adapter.stats().shield_vetoes, 1)

    def test_key_paths_require_current_verified_compile_and_live_witnesses(self):
        invalid = (
            KEYS, _controls(STAMP, verified=False), _controls(STAMP, contradicted=True),
            _controls(replace(STAMP, scene_epoch=STAMP.scene_epoch + 1)),
            _controls(replace(STAMP, frame=0), valid_until_frame=11),
            _controls(STAMP, valid_until_frame=15),  # Current now, expired before the next grid at 16.
        )
        for fixture, node, changes in (CASES[0], CASES[2], CASES[4], CASES[6]):
            for controls in invalid:
                with self.subTest(fixture=fixture, controls=controls):
                    self.adapter.reset_for_new_game()
                    self._mount(node)
                    self.assertIsNone(self._step(verified_controls=controls, **changes))
            self.adapter.reset_for_new_game()
            artifact = self._mount(node, compile_controls=KEYS)
            self.assertIsNone(self._step(**changes))
            runtime = CPGv3Runtime(artifact.graph_spec)
            self.assertTrue(runtime.step(_observation(STAMP, verified_controls=KEYS, **changes)).abstained)

    def test_pointer_paths_require_mouse_and_match_cells_must_be_inside_viewport(self):
        for fixture, node, changes in (CASES[1], CASES[3], CASES[5]):
            with self.subTest(fixture=fixture):
                self.adapter.reset_for_new_game()
                self._mount(node)
                self.assertIsNone(self._step(capabilities={"keyboard"}, **changes))
                stamp = replace(STAMP, frame=STAMP.frame + 1)
                self.assertIsNone(self._step(stamp, view=replace(_view(stamp), capabilities={"keyboard"}), **changes))
        self.adapter.reset_for_new_game()
        self._mount("puzzle_step")
        self.assertIsNone(self._step(match_grid=MATCH, match_cell_bboxes={**BOXES, (0, 2): (-1, 0, 20, 10)}))

    def test_restart_clears_slide_tabu_and_32_game_resets_clear_all_calibration(self):
        runtime = self.adapter._runtime
        controller = runtime.gesture_controller
        for game in range(32):
            stamp = replace(STAMP, episode_epoch=game)
            with self.subTest(game=game):
                self._mount("hold_release", stamp)
                self.assertEqual(self._step(stamp).params["steps"][0]["duration_frames"], 3)
                controller.record_outcome(GestureOutcome("hold_release_key", 3, 1, 0, True, stamp.frame),
                                          measured_extent_px=9.0)
                self.assertEqual(controller.stats()["growth_rate_px_per_frame"], 3.0)
                self._mount("puzzle_step", stamp)
                later = replace(stamp, frame=stamp.frame + 1)
                self.assertIsNotNone(self._step(later, slide_grid=SLIDE))
                self.assertTrue(runtime._slide_planner._history)
                self.adapter.on_restart()
                self.assertFalse(runtime._slide_planner._history)
                self.assertEqual(controller.stats()["history_size"], 1)
                self._mount("puzzle_step", stamp)
                self.assertIsNotNone(self._step(stamp, slide_grid=SLIDE))
                self.assertTrue(runtime._slide_planner._history)
                self.adapter.reset_for_new_game()
                self.assertEqual(controller.stats(), {
                    "history_size": 0, "growth_rate_px_per_frame": None, "outcomes_by_kind": {},
                })
                self.assertFalse(runtime._slide_planner._history)
                self.assertIsNone(runtime._slide_planner._goal)

    def test_shielded_cpu_step_p95_below_two_ms_per_behavior(self):
        for fixture, node, changes in CASES:
            with self.subTest(fixture=fixture):
                self.adapter.reset_for_new_game()
                self._mount(node)
                if node == "hold_release":
                    self.adapter._runtime.gesture_controller.record_outcome(
                        GestureOutcome("hold_release_key", 3, 1, 0, True, STAMP.frame), measured_extent_px=9.0,
                    )
                    changes = {**changes, "target_distance_px": 12}
                samples = []
                for frame in range(STAMP.frame, STAMP.frame + 100):
                    stamp = replace(STAMP, frame=frame)
                    observation, view = _observation(stamp, **changes), _view(stamp)
                    start = perf_counter_ns()
                    proposal = self.adapter.step(stamp=stamp, observation=observation, shield=self.shield, view=view)
                    samples.append(perf_counter_ns() - start)
                    self.assertIsNotNone(proposal)
                p95 = sorted(samples)[ceil(0.95 * len(samples)) - 1] / 1_000_000
                print(f"CPG v3 {fixture} CPU step P95 over {len(samples)} shielded steps: {p95:.3f} ms")
                self.assertLess(p95, 2.0)

    def test_bundle_manifest_includes_puzzle_solver(self):
        self.assertIn("src/game_compiler/grid_puzzle_solver.py", RUNTIME_FILES)


if __name__ == "__main__":
    unittest.main()
