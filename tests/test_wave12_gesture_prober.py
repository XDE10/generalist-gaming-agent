"""Pure-Python protocol and calibration tests for the gesture controller."""

from dataclasses import FrozenInstanceError
from functools import partial
from math import ceil
from time import perf_counter_ns
from types import SimpleNamespace
import unittest

from gga.inputs import Inputs, schedule
from gga.protocol import validate

from src.game_compiler.contracts import ActionProposal
from src.game_compiler.gesture_prober import GeneralistGestureController, GestureOutcome


VIEWPORT = (160, 90)
RELEASE = {"keys": [], "buttons": [], "duration_frames": 0}


class GeneralistGestureControllerTests(unittest.TestCase):
    def setUp(self):
        self.controller = GeneralistGestureController()

    def wire(self, proposal, tool):
        self.assertIsInstance(proposal, ActionProposal)
        self.assertEqual(proposal.tool, tool)
        params = proposal.action_params()
        self.assertEqual(validate(tool, params, *VIEWPORT), params)
        return params

    def active_step(self, proposal):
        steps = self.wire(proposal, "sequence")["steps"]
        hold, release = steps
        self.assertEqual(release, RELEASE)
        self.assertGreater(hold["duration_frames"], 0)
        self.assertEqual(proposal.lease_frames, hold["duration_frames"])
        starts, end, _ = schedule(steps, 50, set(), set())
        self.assertEqual(starts, [50, 50 + hold["duration_frames"]])
        self.assertEqual(end, starts[-1])
        return hold

    def test_hold_release_protocol_and_pointer_bounds(self):
        key_hold = self.active_step(self.controller.propose_hold_release(key="Space"))
        self.assertEqual(key_hold, {"keys": ["Space"], "buttons": [], "duration_frames": 3})

        mouse_hold = self.active_step(self.controller.propose_hold_release(
            mouse_xy=(-10.5, 999.7), viewport=VIEWPORT,
        ))
        self.assertEqual(mouse_hold, {
            "keys": [], "buttons": ["left"], "x": 0, "y": VIEWPORT[1] - 1,
            "duration_frames": 3,
        })

    def test_throttle_protocol_with_steering_and_bounded_duration(self):
        for requested, expected in ((-1, 4), (8, 8), (90, 16)):
            with self.subTest(requested=requested):
                throttle = self.active_step(self.controller.propose_throttle_sustain(
                    throttle_key="ArrowUp", steer_key="ArrowLeft", hold_frames=requested,
                ))
                self.assertEqual(throttle, {
                    "keys": ["ArrowUp", "ArrowLeft"], "buttons": [], "duration_frames": expected,
                })

        limited = GeneralistGestureController(max_hold_frames=6).propose_throttle_sustain(
            throttle_key="w", hold_frames=16,
        )
        self.assertEqual(self.active_step(limited), {"keys": ["w"], "buttons": [], "duration_frames": 6})

    def test_drag_protocol_clamps_both_endpoints_to_interior(self):
        plan = self.controller.propose_drag_vector(
            start_xy=(-50.3, 200.4), end_xy=(400.8, -99.9), viewport=VIEWPORT,
        )
        params = self.wire(plan, "drag")
        self.assertEqual((params["x"], params["y"]), (1, VIEWPORT[1] - 2))
        self.assertEqual((params["x2"], params["y2"]), (VIEWPORT[0] - 2, 1))

        for viewport in ((2, 10), (10, 2)):
            with self.subTest(viewport=viewport):
                self.assertIsNone(self.controller.propose_drag_vector(
                    start_xy=(1, 1), end_xy=(3, 3), viewport=viewport,
                ))

    def test_drag_lease_covers_native_press_movement_and_release(self):
        gateway = Inputs(SimpleNamespace(viewport=VIEWPORT))
        origin = 50
        start_xy = (15, 20)
        for end_xy in (start_xy, (26, 22), (105, 70)):
            with self.subTest(end_xy=end_xy):
                proposal = self.controller.propose_drag_vector(
                    start_xy=start_xy, end_xy=end_xy, viewport=VIEWPORT, steps=12,
                )
                params = self.wire(proposal, "drag")
                steps = gateway.steps("drag", params)
                starts, end, _ = schedule(steps, origin, set(), set())
                self.assertEqual((steps[0]["x"], steps[0]["y"]), start_xy)
                self.assertEqual((steps[-2]["x"], steps[-2]["y"]), end_xy)
                self.assertTrue(all(step["buttons"] == ["left"] for step in steps[:-1]))
                self.assertEqual(steps[-1]["buttons"], [])
                self.assertGreater(starts[-1], starts[-2])
                self.assertEqual(end, starts[-1])
                self.assertEqual(end - origin, proposal.lease_frames)
                self.assertEqual(proposal.lease_frames, 12)

    def test_aim_fire_applies_velocity_lead_and_releases_movement(self):
        aim = self.active_step(self.controller.propose_aim_hold_fire(
            target_xy=(20, 30), target_vxy=(4, -3), lead_frames=2.5,
            move_key="a", fire_button="right", hold_frames=6, viewport=VIEWPORT,
        ))
        self.assertEqual(aim, {
            "keys": ["a"], "buttons": ["right"], "x": 30, "y": 22, "duration_frames": 6,
        })

        aim = self.active_step(self.controller.propose_aim_hold_fire(
            target_xy=(150, 20), target_vxy=(80, -80), hold_frames=99, viewport=VIEWPORT,
        ))
        self.assertEqual(aim, {
            "keys": [], "buttons": ["left"], "x": VIEWPORT[0] - 1, "y": 0, "duration_frames": 20,
        })

    def test_closed_loop_hold_calibrates_to_hidden_growth_rate(self):
        hidden_rate = 12.0
        for kind, controls in (
            ("hold_release_key", {"key": "Space"}),
            ("hold_release_mouse", {"mouse_xy": (50, 60), "viewport": VIEWPORT}),
        ):
            with self.subTest(kind=kind):
                controller = GeneralistGestureController()
                for frame, expected in ((8, 3), (16, 6)):
                    probe = self.active_step(controller.propose_hold_release(**controls))
                    duration = probe["duration_frames"]
                    self.assertEqual(duration, expected)
                    extent = duration * hidden_rate
                    controller.record_outcome(
                        GestureOutcome(kind, duration, extent, 0.0, True, frame),
                        measured_extent_px=extent,
                    )

                self.assertAlmostEqual(controller.growth_rate_px_per_frame, hidden_rate)
                for distance in (0, 35, 66, 137, 225, 1000):
                    proposal = controller.propose_hold_release(target_distance_px=distance, **controls)
                    expected = min(20, max(2, round(distance / hidden_rate)))
                    self.assertEqual(self.active_step(proposal)["duration_frames"], expected)

    def test_growth_rate_uses_only_valid_receipted_measurements(self):
        def record(receipt_ok, duration, extent):
            self.controller.record_outcome(
                GestureOutcome("hold_release_key", duration, 0.0, 0.0, receipt_ok, 12),
                measured_extent_px=extent,
            )

        record(False, 3, 600.0)
        self.assertIsNone(self.controller.growth_rate_px_per_frame)
        record(True, 3, 36.0)
        for executed, duration, extent in (
            (False, 6, 1200.0), (True, 0, 48.0), (True, -2, 48.0),
            (True, 6, 1.0), (True, 6, None), (True, 6, float("nan")), (True, 6, float("inf")),
        ):
            with self.subTest(executed=executed, duration=duration, extent=extent):
                record(executed, duration, extent)
                self.assertEqual(self.controller.growth_rate_px_per_frame, 12.0)

        record(True, 6, 96.0)
        self.assertGreater(self.controller.growth_rate_px_per_frame, 12.0)
        self.assertLess(self.controller.growth_rate_px_per_frame, 16.0)

    def test_calibration_ladder_exhausts_distinct_durations(self):
        for cap, durations in ((20, (3, 6, 10, 14)), (7, (3, 6, 7))):
            with self.subTest(cap=cap):
                controller = GeneralistGestureController(max_hold_frames=cap)
                for duration in durations:
                    proposal = controller.propose_hold_release(key="Space", target_distance_px=80)
                    self.assertEqual(self.active_step(proposal)["duration_frames"], duration)
                    controller.record_outcome(GestureOutcome("hold_release_key", duration, 0, 0, False, duration))
                for _ in range(3):
                    self.assertIsNone(controller.propose_hold_release(key="Space", target_distance_px=80))

    def test_hazard_preempts_each_gesture_without_consuming_calibration(self):
        suppress = {"hazard_imminent": True}
        self.assertIsNone(self.controller.propose_hold_release(key="Space", **suppress))
        self.assertIsNone(self.controller.propose_hold_release(mouse_xy=(60, 50), **suppress))
        self.assertIsNone(self.controller.propose_throttle_sustain(throttle_key="w", **suppress))
        self.assertIsNone(self.controller.propose_drag_vector(
            start_xy=(5, 5), end_xy=(20, 20), viewport=VIEWPORT, **suppress,
        ))
        self.assertIsNone(self.controller.propose_aim_hold_fire(target_xy=(30, 30), **suppress))

        proposal = self.controller.propose_hold_release(key="Space")
        self.assertEqual(self.active_step(proposal)["duration_frames"], 3)

    def test_frozen_outcome_and_bounded_history_survive_restart(self):
        controller = GeneralistGestureController(max_history=3)
        self.active_step(controller.propose_hold_release(key="Space"))
        for index in range(8):
            outcome = GestureOutcome("hold_release_key", 3, 36.0, 1.0, True, index)
            controller.record_outcome(outcome, measured_extent_px=36.0)

        with self.assertRaises(FrozenInstanceError):
            outcome.frame = 99
        controller.on_restart()
        self.assertEqual(controller.stats()["history_size"], 3)
        self.assertEqual(controller.growth_rate_px_per_frame, 12.0)
        self.assertEqual(self.active_step(controller.propose_hold_release(
            key="Space", target_distance_px=144.0,
        ))["duration_frames"], 12)
        self.assertEqual(self.active_step(controller.propose_hold_release(key="Space"))["duration_frames"], 6)

    def test_throttle_progress_counts_only_receipted_outcomes(self):
        outcomes = (
            GestureOutcome("throttle_sustain", 8, 3.0, 0.0, True, 8),
            GestureOutcome("throttle_sustain", 8, 0.0, 1.0, True, 16),
            GestureOutcome("throttle_sustain", 8, 9.0, 9.0, False, 24),
        )
        for outcome in outcomes:
            self.controller.record_outcome(outcome)
        self.assertEqual(self.controller.stats()["outcomes_by_kind"]["throttle_sustain"], {
            "count": 3, "receipts_ok": 2, "visual_progress": 1, "score_progress": 1,
        })

    def test_new_game_isolation_across_32_games(self):
        for game_index in range(32):
            with self.subTest(game_index=game_index):
                self.controller.on_new_game()
                self.assertEqual(self.controller.stats()["history_size"], 0)
                self.assertIsNone(self.controller.growth_rate_px_per_frame)

                rate = 8 + game_index
                for controls in ({"key": "Space"}, {"mouse_xy": (40, 50), "viewport": VIEWPORT}):
                    probe = self.controller.propose_hold_release(target_distance_px=rate * 11, **controls)
                    self.assertEqual(self.active_step(probe)["duration_frames"], 3)

                self.controller.record_outcome(
                    GestureOutcome("hold_release_key", 3, 3 * rate, 0, True, 0),
                    measured_extent_px=3 * rate,
                )
                proposal = self.controller.propose_hold_release(key="Space", target_distance_px=rate * 11)
                self.assertEqual(self.active_step(proposal)["duration_frames"], 11)

    def test_cpu_p95_under_half_millisecond_for_500_proposals(self):
        controller = self.controller
        controller.record_outcome(
            GestureOutcome("hold_release_key", 3, 36, 0, True, 3), measured_extent_px=36,
        )
        propose = (
            partial(controller.propose_hold_release, key="Space", target_distance_px=120),
            partial(controller.propose_hold_release, mouse_xy=(45, 25), target_distance_px=120, viewport=VIEWPORT),
            partial(controller.propose_throttle_sustain, throttle_key="w", steer_key="a"),
            partial(controller.propose_drag_vector, start_xy=(15, 20), end_xy=(105, 70), viewport=VIEWPORT),
            partial(controller.propose_aim_hold_fire, target_xy=(50, 40), target_vxy=(5, 3), viewport=VIEWPORT),
        )

        elapsed_ns = []
        for _ in range(100):
            for make_proposal in propose:
                start_ns = perf_counter_ns()
                proposal = make_proposal()
                elapsed_ns.append(perf_counter_ns() - start_ns)
                self.assertIsNotNone(proposal)

        p95_ms = sorted(elapsed_ns)[ceil(0.95 * len(elapsed_ns)) - 1] / 1_000_000
        print(f"\nGesture proposal P95 ({len(elapsed_ns)} proposals): {p95_ms:.3f} ms", flush=True)
        self.assertLess(p95_ms, 0.5)
