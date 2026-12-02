"""Synthetic integration checks for Wave 11 CPGv3 validation and execution."""

from __future__ import annotations

import json
import time
import unittest

import numpy as np

from src.game_compiler.attribution import EntitySignature, ExposureEvent, NoOpInterval
from src.game_compiler.contracts import TriState
from src.game_compiler.cpg_v3_graph import (
    CPGv3Edge,
    CPGv3Entity,
    CPGv3GraphSpec,
    CPGv3Observation,
    CPGv3Runtime,
    CPGv3SokobanState,
    validate_cpg_v3_graph,
)
from src.game_compiler.flow_tracker import FlowCameraMotion, FlowSnapshot, ResidualCluster
from src.game_compiler.som import MarkItem
from src.game_compiler.topo_planner import NodeState
from src.game_compiler.visual_reward import VisualEvent, VisualRewardDetector, VisualRewardSummary


VIEWPORT = (320, 180)
MOVE_CONTROLS = {
    "move_left": {"key": "a"},
    "move_right": {"key": "d"},
    "move_up": {"key": "w"},
    "move_down": {"key": "s"},
}
MOUSE = frozenset({"mouse"})
ACTIVE = {"gameplay_confirmed": TriState.TRUE}
BUTTON = {"handle_id": "continue", "x": 27, "y": 18, "evidence_kind": "ocr_button"}
COIN = EntitySignature.from_buckets("disc", "still")
OTHER = EntitySignature.from_buckets("triangle", "still")


def _wire_graph():
    return {
        "schema_version": "ggc_policy_v3",
        "ttl_frames": 600,
        "nodes": ["observe", "modal_interact"],
        "initial_node": "observe",
        "goal_weights": {"survive": 1.0, "reward": 0.8, "progress": 0.5, "explore": 0.3},
        "edges": [{
            "src": "observe", "dst": "modal_interact", "when_fact": "target_visible",
            "when_op": "eq", "when_value": "TRUE", "priority": 1,
        }],
    }


def _branch(node):
    return CPGv3Runtime(CPGv3GraphSpec(nodes=("observe", node), edges=(), initial_node=node))


def _observation(frame, **evidence):
    defaults = {"viewport_wh": VIEWPORT, "verified_controls": MOVE_CONTROLS, "facts": ACTIVE}
    defaults.update(evidence)
    return CPGv3Observation(frame=frame, **defaults)


def _active_keys(plan):
    return [key for step in plan.action_params().get("steps", ()) for key in step.get("keys", ())]


def _camera(frame, dx, episode=0):
    return FlowSnapshot(frame, episode, 0.0, FlowCameraMotion(dx, 0.0, 0.0, 0.0, 1.0, 1.0), (), None, True, False)


def _scene():
    y, x = np.indices((VIEWPORT[1], VIEWPORT[0]))
    gray = (32 + 117 * ((x // 33) % 2) + 12 * ((x // 13 + y // 11) % 2)).astype(np.uint8)
    return np.stack((gray // 2, gray, gray + 24), axis=-1)


def _controls(score_delta=0, count=3):
    return tuple(NoOpInterval(frame, frame + 4, score_delta=score_delta) for frame in range(0, 4 * count, 4))


class CPGv3ValidationTests(unittest.TestCase):
    def test_parser_accepts_object_text_and_utf8_and_copies_nested_data(self):
        payload = _wire_graph()
        encoded = json.dumps(payload)
        object_spec, _ = validate_cpg_v3_graph(payload)
        for raw in (payload, encoded, encoded.encode("utf-8")):
            with self.subTest(form=type(raw).__name__):
                spec, errors = validate_cpg_v3_graph(raw)
                self.assertEqual(errors, [])
                self.assertEqual(tuple(spec.nodes), ("observe", "modal_interact"))
                self.assertEqual(spec.edges[0].when_value, TriState.TRUE)
                self.assertEqual(spec.goal_weights["reward"], 0.8)
        payload["edges"][0]["dst"] = "wait"
        payload["goal_weights"]["reward"] = 0
        self.assertEqual(object_spec.edges[0].dst, "modal_interact")
        self.assertEqual(object_spec.goal_weights["reward"], 0.8)
        with self.assertRaises(TypeError):
            object_spec.goal_weights["reward"] = 0

    def test_rejects_unbounded_invalid_and_executable_payloads(self):
        invalid_graphs = {
            "version": {"schema_version": "ggc_policy_v2"},
            "unknown_node": {"nodes": ["observe", "eval"]},
            "duplicate_node": {"nodes": ["observe", "modal_interact", "observe"]},
            "unknown_initial": {"initial_node": "wait"},
            "oversized_ttl": {"ttl_frames": 2401},
            "undersized_ttl": {"ttl_frames": 59},
            "boolean_ttl": {"ttl_frames": True},
            "string_ttl": {"ttl_frames": "600"},
            "nonfinite_weight": {"goal_weights": {"reward": float("inf")}},
            "unknown_weight": {"goal_weights": {"arbitrary": 0.4}},
            "numeric_string_weight": {"goal_weights": {"reward": "0.8"}},
            "top_level_code": {"script": "return 1"},
        }
        for name, fields in invalid_graphs.items():
            with self.subTest(case=name):
                self.assertRejected({**_wire_graph(), **fields})

        invalid_edges = {
            "unknown_destination": {"dst": "wait"},
            "unknown_fact": {"when_fact": "reward_by_fiat"},
            "nontri_comparison": {"when_op": "lt"},
            "misspelled_value": {"when_value": "true"},
            "numeric_value": {"when_value": 1},
            "null_value": {"when_value": None},
            "boolean_priority": {"priority": True},
            "raw_action": {"keys": ["arbitrary"]},
        }
        for name, fields in invalid_edges.items():
            with self.subTest(case=name):
                payload = _wire_graph()
                payload["edges"][0].update(fields)
                self.assertRejected(payload)

        too_many_edges = _wire_graph()
        too_many_edges["edges"] = [dict(too_many_edges["edges"][0], priority=i) for i in range(17)]
        self.assertRejected(too_many_edges)
        encoded = json.dumps(_wire_graph())
        duplicate_key = '{"ttl_frames": 60,' + encoded[1:]
        oversized = " " * 8193 + encoded
        for malformed in (b"\xff", "{", "[]", duplicate_key, oversized):
            with self.subTest(raw=malformed[:16]):
                self.assertRejected(malformed)

    def assertRejected(self, raw):
        spec, errors = validate_cpg_v3_graph(raw)
        self.assertIsNone(spec)
        self.assertTrue(errors)


class CPGv3RuntimeTests(unittest.TestCase):
    def test_graph_edges_respect_three_values_and_unknown_does_not_satisfy_ne(self):
        cases = (
            ("eq", True, {}, False),
            ("eq", False, {"target_visible": TriState.UNKNOWN}, False),
            ("eq", False, {"target_visible": False}, True),
            ("eq", True, {"target_visible": TriState.TRUE}, True),
            ("ne", "FALSE", {}, False),
            ("ne", "FALSE", {"target_visible": TriState.UNKNOWN}, False),
            ("ne", "FALSE", {"target_visible": True}, True),
            ("eq", "UNKNOWN", {}, True),
            ("eq", "UNKNOWN", {"target_visible": TriState.FALSE}, False),
        )
        for op, value, facts, clicks in cases:
            with self.subTest(op=op, value=value, facts=facts):
                payload = _wire_graph()
                payload["edges"][0].update(when_op=op, when_value=value)
                spec, errors = validate_cpg_v3_graph(payload)
                self.assertEqual(errors, [])
                plan = CPGv3Runtime(spec).step(_observation(
                    0, facts=facts, capabilities=MOUSE, modal_candidates=(BUTTON,),
                ))
                self.assertEqual(plan.tool, "click" if clicks else "skip")

    def test_higher_priority_edge_wins_until_the_graph_expires_at_its_ttl(self):
        guard = ("on_ground", "eq", True)
        spec = CPGv3GraphSpec(
            nodes=("observe", "wait", "modal_interact"),
            edges=(CPGv3Edge("observe", "wait", *guard), CPGv3Edge("observe", "modal_interact", *guard, priority=1)),
            ttl_frames=60,
        )
        runtime = CPGv3Runtime(spec)
        evidence = {"facts": {"on_ground": True}, "capabilities": MOUSE, "modal_candidates": (BUTTON,)}
        self.assertEqual(runtime.step(_observation(30, **evidence)).tool, "click")
        self.assertEqual(runtime.state, "modal_interact")
        self.assertEqual(runtime.step(_observation(89, **evidence)).tool, "click")
        expired = runtime.step(_observation(90, **evidence))
        self.assertEqual((expired.tool, expired.reason), ("skip", "graph_expired"))

    def test_time_drift_does_not_confirm_rewards_and_repeated_excess_does(self):
        runtime = CPGv3Runtime()
        hero = (80, 90)
        candidates = (CPGv3Entity((60, 90), OTHER), CPGv3Entity((140, 90), COIN))
        runtime.step(_observation(20, no_op_intervals=_controls(4, count=5)))
        for start in (20, 24, 28):
            plan = runtime.step(_observation(
                start + 4, hero_xy=hero, rewards=candidates,
                exposures=(ExposureEvent(COIN, start, start + 4, score_delta=4),),
            ))
            self.assertNotIn("d", _active_keys(plan))
        self.assertTrue(runtime.attributor.time_driven_score)
        self.assertEqual(runtime.attributor.belief_for(COIN).role, "unknown")

        for start in range(32, 56, 4):
            plan = runtime.step(_observation(
                start + 4, hero_xy=hero, rewards=candidates,
                exposures=(ExposureEvent(COIN, start, start + 4, score_delta=12, kind="contact"),),
            ))
        self.assertEqual(runtime.attributor.belief_for(COIN).role, "reward")
        self.assertEqual(runtime.attributor.belief_for(OTHER).role, "unknown")
        self.assertEqual(plan.tool, "sequence")
        self.assertEqual(_active_keys(plan), ["d"])

    def test_imminent_collision_has_priority_over_confirmed_reward(self):
        runtime = CPGv3Runtime()
        runtime.step(_observation(12, no_op_intervals=_controls()))
        for start in (12, 16, 20):
            runtime.step(_observation(
                start + 4, exposures=(ExposureEvent(COIN, start, start + 4, score_delta=8),),
            ))
        reward = CPGv3Entity((140, 90), COIN)
        plan = runtime.step(_observation(25, hero_xy=(80, 90), rewards=(reward,)))
        self.assertEqual(_active_keys(plan), ["d"])

        hazard = CPGv3Entity((98, 90), OTHER, velocity=(-5, 0), radius=5)
        plan = runtime.step(_observation(26, hero_xy=(80, 90), rewards=(reward,), threats=(hazard,)))
        self.assertEqual(plan.tool, "sequence")
        self.assertTrue(_active_keys(plan))
        self.assertNotIn("d", _active_keys(plan))

    def test_som_marks_use_signature_beliefs_instead_of_kind_hints(self):
        runtime = CPGv3Runtime()
        marks = (
            MarkItem("decoy", 0.20, 0.5, 0.03, 0.03, kind_hint="reward"),
            MarkItem("confirmed", 0.55, 0.5, 0.03, 0.03, kind_hint="neutral"),
        )
        evidence = {"marks": marks, "mark_signatures": {"decoy": OTHER, "confirmed": COIN}, "hero_xy": (80, 90)}
        cold = runtime.step(_observation(12, **evidence, no_op_intervals=_controls()))
        self.assertTrue(cold.abstained)
        for start in (12, 16, 20):
            plan = runtime.step(_observation(
                start + 4, **evidence, exposures=(ExposureEvent(COIN, start, start + 4, score_delta=8),),
            ))
        self.assertEqual(_active_keys(plan), ["d"])
        self.assertEqual(runtime.attributor.belief_for(OTHER).role, "unknown")

    def test_looming_flow_steers_away_only_with_fresh_matching_episode_evidence(self):
        cluster = ResidualCluster(1, 0.35, 0.5, 0.05, 0.05, 0, 0, 0.05, 10.0, 0.1)
        flow = FlowSnapshot(4, 0, 0.0, FlowCameraMotion(0, 0, 0, 0, 1, 1), (cluster,), None, False, True)
        runtime = CPGv3Runtime()
        for frame, epoch, expected in ((4, 1, []), (4, 0, ["a"]), (20, 0, [])):
            with self.subTest(frame=frame, epoch=epoch):
                runtime.reset_game()
                plan = runtime.step(_observation(frame, hero_xy=(80, 90), flow_snapshot=flow, episode_epoch=epoch))
                self.assertEqual(_active_keys(plan), expected)

    def test_pickup_detector_confirms_the_vanished_track_and_never_its_neighbor(self):
        runtime = CPGv3Runtime()
        runtime.step(_observation(12, no_op_intervals=_controls()))
        detector = VisualRewardDetector()
        scene = _scene()
        hero = (160, 90)
        normalized_hero = (0.5, 0.5)
        neighbor = CPGv3Entity((96, 90), OTHER, track_id="neighbor")
        neighbor_track = {"id": "neighbor", "x": 0.3, "y": 0.5}

        for cycle, start in enumerate((16, 24, 32)):
            track_id = f"pickup-{cycle}"
            coin = CPGv3Entity(hero, COIN, track_id=track_id)
            tracks = [neighbor_track, {"id": track_id, "x": 0.5, "y": 0.5}]
            visible = detector.update(start, scene, normalized_hero, [neighbor_track], tracks)
            runtime.step(_observation(start, hero_xy=hero, rewards=(neighbor, coin), visual_summary=visible))
            missing = detector.update(start + 1, scene, normalized_hero, tracks, [neighbor_track])
            runtime.step(_observation(start + 1, hero_xy=hero, rewards=(neighbor,), visual_summary=missing))
            confirmed = detector.update(start + 2, scene, normalized_hero, [neighbor_track], [neighbor_track])
            pickups = [event for event in confirmed.events if event.kind == "pickup_vanish"]
            self.assertEqual(len(pickups), 1)
            self.assertEqual(pickups[0].details["entities"], (track_id,))
            runtime.step(_observation(start + 2, hero_xy=hero, rewards=(neighbor,), visual_summary=confirmed))
            runtime.step(_observation(start + 3, hero_xy=hero, rewards=(neighbor,), visual_summary=confirmed))

        self.assertEqual(runtime.attributor.belief_for(COIN).role, "reward")
        self.assertEqual(runtime.attributor.belief_for(COIN).exposure_count, 3)
        self.assertEqual(runtime.attributor.belief_for(OTHER).exposure_count, 0)
        plan = runtime.step(_observation(
            40, hero_xy=hero, rewards=(neighbor, CPGv3Entity((224, 54), COIN, track_id="new-coin")),
        ))
        self.assertEqual(_active_keys(plan), ["w", "d"])

    def test_delayed_flash_attributes_harm_to_contact_at_onset(self):
        runtime = CPGv3Runtime()
        runtime.step(_observation(12, no_op_intervals=_controls()))
        detector = VisualRewardDetector()
        scene = _scene()
        flash = ((scene.astype(np.uint16) + 255) // 2).astype(np.uint8)
        for start in (16, 24, 32):
            runtime.step(_observation(start, visual_summary=detector.update(start, scene)))
            runtime.step(_observation(
                start + 1, contact_signature=COIN, visual_summary=detector.update(start + 1, flash),
            ))
            runtime.step(_observation(
                start + 2, contact_signature=OTHER, visual_summary=detector.update(start + 2, flash),
            ))
            summary = detector.update(start + 3, scene)
            self.assertEqual([event.kind for event in summary.events], ["screen_flash_harm"])
            self.assertEqual(summary.events[0].details["onset_frame"], start + 1)
            runtime.step(_observation(start + 3, contact_signature=OTHER, visual_summary=summary))

        self.assertEqual(runtime.attributor.belief_for(COIN).role, "hazard")
        self.assertEqual(runtime.attributor.belief_for(OTHER).exposure_count, 0)

    def test_uncorrelated_hud_and_screen_changes_do_not_label_visible_entities(self):
        runtime = CPGv3Runtime()
        runtime.step(_observation(12, no_op_intervals=_controls()))
        entity = CPGv3Entity((160, 90), COIN, track_id="unrelated")
        for frame in (16, 20, 24):
            events = (
                VisualEvent(frame, "hud_tick", 0.9, 0, {}),
                VisualEvent(frame, "screen_flash_harm", 0.9, -1, {"onset_frame": frame - 1}),
                VisualEvent(frame, "level_transition", 0.9, 1, {}),
            )
            summary = VisualRewardSummary(frame, 0.0, 0.9, 0.0, 0.9, events, 0.0)
            runtime.step(_observation(frame, hero_xy=(80, 90), rewards=(entity,), visual_summary=summary))
        self.assertEqual(runtime.attributor.belief_for(COIN).role, "unknown")
        self.assertEqual(runtime.attributor.belief_for(COIN).exposure_count, 0)

    def test_scrolling_updates_world_cells_once_per_current_episode_flow_snapshot(self):
        runtime = _branch("navigate_topo")
        cells = {(x, 10): NodeState.FREE for x in range(10, 14)}
        cells[(14, 10)] = NodeState.GOAL
        first = runtime.step(_observation(0, hero_xy=(160, 90), flow_snapshot=_camera(0, 0), topo_cells=cells))
        self.assertEqual(_active_keys(first), ["d"])
        self.assertEqual(runtime.topo_map.current_node, (10, 10))

        flow = _camera(4, -0.0125)
        second = runtime.step(_observation(4, hero_xy=(160, 90), flow_snapshot=flow))
        self.assertEqual(_active_keys(second), ["d"])
        self.assertAlmostEqual(runtime.topo_map.cam_x, 0.05)
        self.assertEqual(runtime.topo_map.current_node, (11, 10))

        for frame, snapshot in ((5, flow), (6, _camera(6, -0.5, episode=1)), (7, _camera(8, -0.5))):
            runtime.step(_observation(frame, hero_xy=(160, 90), flow_snapshot=snapshot))
            self.assertAlmostEqual(runtime.topo_map.cam_x, 0.05)

    def test_scrolling_keeps_camera_motion_while_the_hero_is_untracked(self):
        runtime = CPGv3Runtime()
        runtime.step(_observation(0, hero_xy=(160, 90), flow_snapshot=_camera(0, 0)))
        runtime.step(_observation(4, flow_snapshot=_camera(4, -0.0125)))
        runtime.step(_observation(8, flow_snapshot=_camera(8, -0.0125)))
        runtime.step(_observation(12, hero_xy=(160, 90)))
        self.assertAlmostEqual(runtime.topo_map.cam_x, 0.10)
        self.assertEqual(runtime.topo_map.current_node, (12, 10))

    def test_topo_refuses_a_deadlock_and_allows_same_push_onto_a_goal(self):
        cells = {(0, 0): NodeState.FREE, (1, 0): NodeState.FREE, (2, 0): NodeState.GOAL}
        for goals, expected in ((frozenset(), "skip"), (frozenset({(2, 0)}), "sequence")):
            with self.subTest(goals=goals):
                puzzle = CPGv3SokobanState(
                    hero_position=(0, 0), walls=frozenset({(2, 1), (3, 0)}),
                    goals=goals, boxes=frozenset({(1, 0)}),
                )
                plan = _branch("navigate_topo").step(_observation(
                    0, hero_xy=(1, 1), topo_cells=cells, sokoban_state=puzzle,
                ))
                self.assertEqual(plan.tool, expected)
                self.assertEqual(_active_keys(plan), ["d"] if expected == "sequence" else [])

    def test_topo_cardinal_route_requires_that_heading_to_be_safe(self):
        cells = {(0, 0): NodeState.FREE, (1, 0): NodeState.GOAL}
        for safe_directions, expected in (({"up_right"}, []), ({"up_right", "right"}, ["d"])):
            with self.subTest(safe_directions=safe_directions):
                plan = _branch("navigate_topo").step(_observation(
                    0, hero_xy=(1, 1), topo_cells=cells, safe_directions=safe_directions,
                ))
                self.assertEqual(_active_keys(plan), expected)

    def test_pulse_emits_the_verified_key_at_the_latency_compensated_frame(self):
        evidence = {
            "cadence": 4, "target_hit_frame": 15, "input_latency_frames": 1.0,
            "timed_action_role": "jump", "pulse_hold_frames": 2,
        }
        plan = _branch("timed_window").step(_observation(9, **evidence, verified_controls={"jump": {"key": "p"}}))
        self.assertEqual(plan.tool, "sequence")
        self.assertEqual(plan.scheduled_start_frame, 14)
        self.assertEqual(plan.actual_start_frame, 15)
        self.assertEqual(plan.timing_error_frames, 0)
        self.assertEqual(plan.action_params()["steps"], [
            {"keys": [], "duration_frames": 2},
            {"keys": ["p"], "duration_frames": 2},
            {"keys": [], "duration_frames": 0},
        ])
        plan = _branch("timed_window").step(_observation(
            9, **evidence, verified_controls={"jump": {"key": "p", "verified": False}},
        ))
        self.assertEqual(plan.tool, "skip")

    def test_default_graph_keeps_navigating_until_a_pulse_fits_the_next_grid(self):
        runtime = CPGv3Runtime()
        evidence = {
            "hero_xy": (160, 90), "target_hit_frame": 15,
            "verified_controls": {**MOVE_CONTROLS, "primary_action": {"key": "p"}},
        }
        plan = runtime.step(_observation(4, **evidence, topo_cells={(11, 10): NodeState.GOAL}))
        self.assertEqual(plan.skill_id, "navigate_topo")
        self.assertEqual(_active_keys(plan), ["d"])
        plan = runtime.step(_observation(8, **evidence))
        self.assertEqual(plan.skill_id, "timed_window")
        self.assertEqual(plan.actual_start_frame, 15)
        self.assertEqual(_active_keys(plan), ["p"])

    def test_pointer_uses_moving_intercept_and_checks_mouse_capability(self):
        evidence = {
            "hero_xy": (10, 10), "pointer_target": CPGv3Entity((16, 19), OTHER, velocity=(2, 0)),
            "projectile_speed_px_per_frame": 5,
        }
        plan = _branch("pointer_aim").step(_observation(0, capabilities=MOUSE, **evidence))
        self.assertEqual(plan.tool, "click")
        self.assertAlmostEqual(plan.intercept_time_frames, 3.0)
        self.assertEqual(plan.action_params(), {"x": 22, "y": 19, "button": "left"})
        plan = _branch("pointer_aim").step(_observation(0, capabilities={"mouse": False}, **evidence))
        self.assertEqual(plan.tool, "skip")

    def test_modal_requires_current_evidence_and_blacklists_only_failed_handle_in_scene(self):
        runtime = _branch("modal_interact")
        unverified = {"handle_id": "unverified", "x": 15, "y": 22}
        stale = {**BUTTON, "handle_id": "stale", "expires_at_frame": 3}
        alternate = {**BUTTON, "handle_id": "next", "x": 98}

        def step(frame, scene, *candidates):
            return runtime.step(_observation(
                frame, capabilities=MOUSE, modal_candidates=candidates, scene_epoch=scene,
            ))

        self.assertEqual(step(4, 1, unverified, stale).tool, "skip")
        first = step(5, 1, unverified, stale, BUTTON)
        self.assertEqual(first.candidate_id, "continue")
        self.assertEqual(first.action_params(), {"x": 27, "y": 18, "button": "left"})
        runtime.record_modal_failure(first.candidate_id, 6, 1)
        self.assertEqual(step(7, 1, BUTTON).tool, "skip")
        self.assertEqual(step(8, 1, BUTTON, alternate).candidate_id, "next")
        self.assertEqual(step(9, 2, BUTTON).candidate_id, "continue")

    def test_restart_keeps_learned_roles_and_32_game_resets_clear_all_evidence(self):
        runtime = CPGv3Runtime()
        for game in range(32):
            with self.subTest(game=game):
                runtime.step(_observation(12, no_op_intervals=_controls(), hero_xy=(160, 90)))
                for start in (12, 16, 20):
                    runtime.step(_observation(
                        start + 4, hero_xy=(160, 90), flow_snapshot=_camera(start + 4, -0.002),
                        exposures=(ExposureEvent(COIN, start, start + 4, score_delta=8),),
                    ))
                self.assertGreater(runtime.topo_map.cam_x, 0.0)
                self.assertEqual(runtime.attributor.belief_for(COIN).role, "reward")
                clicked = runtime.step(_observation(25, capabilities=MOUSE, modal_candidates=(BUTTON,)))
                self.assertEqual(clicked.candidate_id, "continue")
                runtime.record_modal_failure(clicked.candidate_id, 26, 0)
                self.assertEqual(runtime.step(_observation(27, capabilities=MOUSE, modal_candidates=(BUTTON,))).tool, "skip")

                runtime.on_restart(28)
                self.assertEqual(runtime.attributor.belief_for(COIN).role, "reward")
                self.assertEqual(runtime.topo_map.cam_x, 0.0)
                clicked = runtime.step(_observation(29, capabilities=MOUSE, modal_candidates=(BUTTON,)))
                self.assertEqual(clicked.candidate_id, "continue")
                runtime.record_modal_failure(clicked.candidate_id, 30, 0)

                runtime.reset_game()
                self.assertEqual(dict(runtime.attributor.beliefs), {})
                self.assertIsNone(runtime.topo_map.current_node)
                self.assertEqual(len(runtime.topo_map.nodes), 0)
                self.assertEqual(runtime.modal_progressor.attempt_count, 0)
                blank = runtime.step(_observation(0))
                self.assertTrue(blank.abstained)

    def test_cpu_step_p95_below_two_ms_for_100_observations(self):
        runtime = CPGv3Runtime()
        runtime.step(_observation(12, no_op_intervals=_controls()))
        for start in (12, 16, 20):
            runtime.step(_observation(
                start + 4, exposures=(ExposureEvent(COIN, start, start + 4, score_delta=8),),
            ))
        reward = CPGv3Entity((160, 60), COIN, track_id="confirmed")
        threat = CPGv3Entity((280, 100), radius=6, velocity=(1, 0))
        observations = [
            _observation(frame, hero_xy=(110, 90), rewards=(reward,), threats=(threat,), flow_snapshot=_camera(frame, 0))
            for frame in range(28, 28 + 108 * 4, 4)
        ]
        for observation in observations[:8]:
            runtime.step(observation)
        samples_ms = []
        for observation in observations[8:]:
            begin = time.perf_counter_ns()
            plan = runtime.step(observation)
            samples_ms.append((time.perf_counter_ns() - begin) / 1_000_000)
            self.assertEqual(plan.tool, "sequence")
        p95 = sorted(samples_ms)[94]
        self.assertLess(p95, 2.0, f"CPGv3 CPU step P95 was {p95:.3f} ms")
        print(f"\nCPGv3 CPU step P95 {p95:.3f} ms across {len(samples_ms)} steps")


if __name__ == "__main__":
    unittest.main()
