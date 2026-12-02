"""Wave 11 behavior plans and controlled online attribution regressions."""

from __future__ import annotations

import unittest
from types import MappingProxyType

import numpy as np

from src.game_compiler.attribution import EntitySignature, ExposureEvent, NoOpInterval, RewardAttributor, RoleBelief
from src.game_compiler.behaviors_v3 import (
    ModalProgressor,
    TimingCalibrator,
    plan_eight_way_move,
    plan_pointer_aim_or_drag,
    plan_timed_pulse,
)


MOUSE = frozenset({"mouse"})
VIEWPORT = (100, 50)
MOVE_CONTROLS = {
    "move_left": {"key": "a"},
    "move_right": {"key": "d"},
    "move_up": {"key": "w"},
    "move_down": {"key": "s"},
}
PULSE_CONTROLS = MappingProxyType({"controls": MappingProxyType({"jump": MappingProxyType({"key": "p"})})})


class MovementPlannerTests(unittest.TestCase):
    def test_four_cardinals_and_four_diagonals_use_verified_keys(self):
        cases = (
            ((-1, 0), ["a"]), ((1, 0), ["d"]), ((0, -1), ["w"]), ((0, 1), ["s"]),
            ((-1, -1), ["w", "a"]), ((1, -1), ["w", "d"]),
            ((-1, 1), ["s", "a"]), ((1, 1), ["s", "d"]),
        )
        for vector, keys in cases:
            with self.subTest(vector=vector):
                plan = plan_eight_way_move(MOVE_CONTROLS, vector, hold_frames=3)
                self.assertEqual(plan.tool, "sequence")
                self.assertEqual(plan.hold_frames, 3)
                self.assertEqual(plan.action_params(), {"steps": [
                    {"keys": keys, "duration_frames": 3}, {"keys": [], "duration_frames": 0},
                ]})

    def test_nested_mapping_proxy_uses_only_the_remaining_verified_axis(self):
        controls = MappingProxyType({
            "controls": MappingProxyType({"move_up": MappingProxyType({"key": "q"})}),
            "move_right": {"key": "decoy"},
        })
        plan = plan_eight_way_move(controls, np.array([1, -1]))
        self.assertEqual(plan.action_params()["steps"][0]["keys"], ["q"])
        blocked = plan_eight_way_move(controls, (1, -1), {"right"})
        self.assertEqual(blocked.tool, "skip")

    def test_safety_set_requires_diagonal_evidence(self):
        cardinal = plan_eight_way_move(MOVE_CONTROLS, (3, -2), {"right", "up"})
        diagonal = plan_eight_way_move(MOVE_CONTROLS, (3, -2), {(1, -1)})
        self.assertEqual(cardinal.action_params()["steps"][0]["keys"], ["d"])
        self.assertEqual(diagonal.action_params()["steps"][0]["keys"], ["w", "d"])
        self.assertEqual(plan_eight_way_move(MOVE_CONTROLS, (3, -2), set()).tool, "skip")

    def test_absent_missing_or_explicitly_unverified_roles_are_skipped(self):
        for controls in ({}, {"jump": {"key": "q"}}, {"move_right": {"key": "d", "verified": False}}):
            with self.subTest(controls=controls):
                plan = plan_eight_way_move(controls, (1, 0))
                self.assertTrue(plan.abstained)
                self.assertEqual(plan.action_params(), {})


class PointerPlannerTests(unittest.TestCase):
    def test_fired_projectile_hits_the_moving_target(self):
        hero, target, velocity, speed = (10, 10), (16, 19), (2, 0), 5
        plan = plan_pointer_aim_or_drag(MOUSE, hero, target, velocity, speed, viewport_wh=VIEWPORT)
        self.assertEqual(plan.tool, "click")
        self.assertAlmostEqual(plan.intercept_time_frames, 3.0)
        self.assertEqual(plan.lead_xy, (22.0, 19.0))
        aim = plan.action_params()
        direction = np.array([aim["x"], aim["y"]]) - hero
        projectile = hero + direction / np.linalg.norm(direction) * speed * plan.intercept_time_frames
        moving_target = target + np.array(velocity) * plan.intercept_time_frames
        np.testing.assert_allclose(projectile, moving_target, rtol=0, atol=1e-12)

    def test_earliest_intercept_and_equal_speed_linear_case(self):
        for speed, expected_time in ((2, 5.0), (4, 3.75)):
            with self.subTest(speed=speed):
                plan = plan_pointer_aim_or_drag(MOUSE, (10, 20), (40, 20), (-4, 0), speed, viewport_wh=VIEWPORT)
                self.assertAlmostEqual(plan.intercept_time_frames, expected_time)
        unreachable = plan_pointer_aim_or_drag(MOUSE, (10, 20), (40, 20), (4, 0), 2, viewport_wh=VIEWPORT)
        self.assertEqual(unreachable.tool, "skip")

    def test_intercept_is_clipped_to_valid_pixels(self):
        plan = plan_pointer_aim_or_drag(MOUSE, (60, 25), (80, 25), (3, 0), 5, viewport_wh=VIEWPORT)
        self.assertAlmostEqual(plan.intercept_time_frames, 10.0)
        self.assertEqual(plan.action_params(), {"x": VIEWPORT[0] - 1, "y": 25, "button": "left"})

    def test_all_pointer_modes_require_mouse_capability(self):
        for mode in ("aim_click", "charge_release", "drag_vector"):
            with self.subTest(mode=mode):
                plan = plan_pointer_aim_or_drag({"keyboard"}, (10, 20), (40, 20), viewport_wh=VIEWPORT, mode=mode)
                self.assertEqual((plan.tool, plan.reason), ("skip", "no_mouse_capability"))
        disabled = plan_pointer_aim_or_drag({"mouse": False}, (10, 20), (40, 20), viewport_wh=VIEWPORT)
        self.assertEqual(disabled.tool, "skip")

    def test_charge_and_vector_drag_hold_then_release(self):
        charge = plan_pointer_aim_or_drag(MOUSE, (10, 20), (40, 20), viewport_wh=VIEWPORT,
                                          mode="charge_release", hold_frames=3)
        self.assertEqual(charge.tool, "sequence")
        self.assertEqual(charge.action_params()["steps"], [
            {"keys": [], "buttons": [], "duration_frames": 1},
            {"keys": [], "buttons": ["left"], "x": 40, "y": 20, "duration_frames": 3},
            {"keys": [], "buttons": [], "duration_frames": 0},
        ])
        drag = plan_pointer_aim_or_drag(MOUSE, (10, 20), (40, 20), viewport_wh=VIEWPORT, mode="drag_vector",
                                        hold_frames=2, drag_start_xy=(-20, 25), drag_end_xy=(100, 50))
        self.assertEqual(drag.tool, "sequence")
        self.assertEqual(drag.action_params()["steps"], [
            {"keys": [], "buttons": [], "duration_frames": 1},
            {"keys": [], "buttons": ["left"], "x": 0, "y": 25, "duration_frames": 2},
            {"keys": [], "buttons": ["left"], "x": 99, "y": 49, "duration_frames": 1},
            {"keys": [], "buttons": [], "duration_frames": 0},
        ])


class TimedPulseTests(unittest.TestCase):
    def test_all_four_offsets_hit_exactly_on_the_next_grid(self):
        for offset in range(4):
            with self.subTest(offset=offset):
                plan = plan_timed_pulse(9, 4, 12 + offset, "p", 2, verified_controls=PULSE_CONTROLS)
                idle = [{"keys": [], "duration_frames": offset}] if offset else []
                self.assertEqual(plan.tool, "sequence")
                self.assertEqual(plan.action_params(), {"steps": [
                    *idle, {"keys": ["p"], "duration_frames": 2}, {"keys": [], "duration_frames": 0},
                ]})
                self.assertEqual(plan.actual_start_frame, 12 + offset)
                self.assertEqual(plan.expected_end_frame, 14 + offset)
                self.assertEqual(plan.timing_error_frames, 0)

    def test_wait_missed_and_unverified_pulses(self):
        for target, key, reason in ((16, "p", "wait_for_window"), (11, "p", "missed_window"),
                                    (12, "Space", "unverified_action_key")):
            with self.subTest(target=target, key=key):
                plan = plan_timed_pulse(9, 4, target, key, 1, verified_controls=PULSE_CONTROLS)
                self.assertEqual((plan.tool, plan.reason, plan.action_params()), ("skip", reason, {}))

    def test_fractional_target_reports_rounding_error(self):
        plan = plan_timed_pulse(8, 4, 14.6, "p", 2, .25, verified_controls=PULSE_CONTROLS)
        self.assertEqual(plan.scheduled_start_frame, 14)
        self.assertEqual(plan.actual_start_frame, 14.25)
        self.assertAlmostEqual(plan.timing_error_frames, -.35)

    def test_receipt_delay_is_smoothed_against_the_nominal_key_step(self):
        calibrator = TimingCalibrator(alpha=.5)
        plan = plan_timed_pulse(9, 4, 14, "p", 1, verified_controls=PULSE_CONTROLS)
        self.assertEqual(calibrator.update({"frame": 12, "ok": True, "tool": "sequence"}, plan), 0)
        self.assertEqual(calibrator.update({"actual_start_frame": 16, "ok": False}, plan), 0)
        self.assertEqual(calibrator.update({"actual_start_frame": 16}, plan), 1)
        compensated = plan_timed_pulse(13, 4, 20, "p", 1, calibrator.input_latency_frames,
                                       verified_controls=PULSE_CONTROLS)
        self.assertEqual(compensated.scheduled_start_frame, 19)
        self.assertEqual(compensated.actual_start_frame, 20)
        self.assertEqual(compensated.timing_error_frames, 0)
        self.assertEqual(calibrator.update({"start_frame": 21}, compensated), 1.5)

    def test_native_receipt_calibrates_from_the_active_program_step(self):
        plan = plan_timed_pulse(9, 4, 14, "p", 2, verified_controls=PULSE_CONTROLS)
        calibrator = TimingCalibrator(alpha=0.5)
        receipt = {"tool": "sequence", "frame": 12, "ok": True}
        program = (
            {"keys": [], "buttons": [], "start_frame": 12, "end_frame": 16},
            {"keys": ["p"], "buttons": [], "start_frame": 16, "end_frame": 18},
            {"keys": [], "buttons": [], "start_frame": 18, "end_frame": 218},
        )
        self.assertEqual(calibrator.update(receipt, plan, program=program), 1)


class ModalProgressorTests(unittest.TestCase):
    def test_requires_explicit_current_interaction_evidence(self):
        progressor = ModalProgressor()
        unverified = {"handle_id": "unverified", "x": 12, "y": 5, "kind": "ocr_button"}
        stale = {"handle_id": "stale", "x": 15, "y": 25, "evidence_kind": "ocr_button", "expires_at_frame": 3}
        invalid = {"handle_id": "invalid", "x": 1000, "y": 25, "evidence_kind": "confirmed_click"}
        plan = progressor.plan([unverified, stale, invalid], 4, 1, capabilities=MOUSE, viewport_wh=VIEWPORT)
        self.assertEqual(plan.tool, "skip")
        self.assertEqual(progressor.attempt_count, 0)
        for evidence in ("ocr_button", "verified_affordance", "confirmed_click"):
            with self.subTest(evidence=evidence):
                candidate = {"handle_id": evidence, "cx": .5, "cy": .5, "evidence_kind": evidence}
                plan = progressor.plan([unverified, candidate], 4, 1, capabilities=MOUSE, viewport_wh=VIEWPORT)
                self.assertEqual((plan.tool, plan.candidate_id), ("click", evidence))
                self.assertEqual(plan.action_params(), {"x": 50, "y": 25, "button": "left"})
        self.assertEqual(progressor.attempt_count, 3)

    def test_failure_ttl_and_new_scene_or_game_reset(self):
        progressor = ModalProgressor(ttl_frames=4)
        candidate = {"handle_id": "choice", "x": 12, "y": 5, "evidence_kind": "confirmed_click"}
        original = progressor.plan([candidate], 9, 1, capabilities=MOUSE)
        progressor.record_failure(original.candidate_id, 10, 1)
        self.assertEqual(progressor.plan([candidate], 13, 1, capabilities=MOUSE).tool, "skip")
        self.assertEqual(progressor.attempt_count, 1)
        self.assertEqual(progressor.plan([candidate], 14, 1, capabilities=MOUSE).tool, "click")
        progressor.record_failure(original.candidate_id, 14, 1)
        self.assertEqual(progressor.plan([candidate], 15, 2, capabilities=MOUSE).tool, "click")
        self.assertEqual(progressor.attempt_count, 1)
        progressor.record_failure(original.candidate_id, 15, 2)
        self.assertEqual(progressor.plan([candidate], 16, 2, capabilities=MOUSE).tool, "skip")
        progressor.reset()
        self.assertEqual(progressor.attempt_count, 0)
        self.assertEqual(progressor.plan([candidate], 1, 2, capabilities=MOUSE).tool, "click")


class RewardAttributorTests(unittest.TestCase):
    def setUp(self):
        self.attributor = RewardAttributor(min_samples=3)
        self.sample = EntitySignature("appearance-2-motion-1")

    def record_controls(self, score_delta=0.0, health_delta=0.0):
        for frame in (0, 4, 8):
            self.attributor.record_noop(NoOpInterval(frame, frame + 4, score_delta, health_delta))

    def record_exposures(self, signature=None, *, start_frame=12, **outcome):
        signature = self.sample if signature is None else signature
        for frame in range(start_frame, start_frame + 12, 4):
            self.attributor.record_exposure(ExposureEvent(signature, frame, frame + 4, **outcome))

    def test_entity_signature_from_buckets_is_stable_and_unambiguous(self):
        signature = EntitySignature.from_buckets("纹理,2", "motion")
        self.assertEqual(signature, EntitySignature.from_buckets("纹理,2", "motion"))
        self.assertNotEqual(signature, EntitySignature.from_buckets("纹理", "2,motion"))
        self.assertEqual(EntitySignature(signature.sig_key), signature)
        with self.assertRaises(ValueError):
            EntitySignature.from_buckets("", "motion")

    def test_pure_time_score_keeps_all_entity_roles_unknown(self):
        self.record_controls(score_delta=6)
        self.record_exposures(score_delta=6)
        other = EntitySignature("appearance-1-motion-2")
        self.record_exposures(other, start_frame=24, score_delta=6, kind="action")
        self.assertTrue(self.attributor.time_driven_score)
        self.assertAlmostEqual(self.attributor.baseline_score_rate, 1.5)
        self.assertEqual({belief.role for belief in self.attributor.beliefs.values()}, {"unknown"})
        for signature in (self.sample, other):
            belief = self.attributor.belief_for(signature)
            self.assertEqual((belief.exposure_count, belief.noop_baseline_count), (3, 3))

    def test_rewards_above_the_time_baseline_promote_after_repeated_clicks(self):
        self.record_controls(score_delta=4)
        for frame in (12, 16):
            self.attributor.record_exposure(ExposureEvent(self.sample, frame, frame + 4, score_delta=9, kind="click"))
        self.assertEqual(self.attributor.belief_for(self.sample).role, "unknown")
        self.attributor.record_exposure(ExposureEvent(self.sample, 20, 24, score_delta=9, kind="click"))
        belief = self.attributor.belief_for(self.sample.sig_key)
        self.assertEqual(belief.role, "reward")
        self.assertGreater(belief.p_reward, belief.p_hazard)
        self.assertGreater(belief.confidence, 0)

    def test_repeated_damage_and_terminal_transitions_promote_hazards(self):
        self.record_controls(health_delta=-1)
        self.record_exposures(health_delta=-3)
        terminal = EntitySignature("appearance-3-motion-2")
        self.record_exposures(terminal, start_frame=24, terminal=True)
        for signature in (self.sample, terminal):
            with self.subTest(signature=signature):
                belief = self.attributor.belief_for(signature)
                self.assertEqual(belief.role, "hazard")
                self.assertGreater(belief.p_hazard, belief.p_reward)

    def test_incidental_reward_neutral_and_conflicting_outcomes_remain_unknown(self):
        self.record_controls()
        self.attributor.record_exposure(ExposureEvent(self.sample, 12, 16, score_delta=100))
        neutral = EntitySignature("appearance-1-motion-0")
        self.record_exposures(neutral, start_frame=16)
        conflict = EntitySignature("appearance-2-motion-2")
        self.record_exposures(conflict, start_frame=28, score_delta=10, health_delta=-3)
        for signature in (self.sample, neutral, conflict):
            with self.subTest(signature=signature):
                self.assertEqual(self.attributor.belief_for(signature).role, "unknown")

    def test_absent_or_confounded_controls_do_not_authorize_promotion(self):
        for frame in (0, 4, 8):
            event = ExposureEvent(self.sample, frame, frame + 4, score_delta=8)
            self.attributor.record_exposure(event)
            self.attributor.record_exposure(event)
        self.assertEqual(self.attributor.belief_for(self.sample).role, "unknown")
        self.record_controls()
        belief = self.attributor.belief_for(self.sample)
        self.assertEqual((belief.role, belief.exposure_count, belief.noop_baseline_count), ("unknown", 3, 0))

    def test_restart_preserves_belief_and_game_reset_discards_it(self):
        self.record_controls(score_delta=4)
        self.record_exposures(score_delta=9)
        learned = self.attributor.belief_for(self.sample)
        self.assertEqual(learned.role, "reward")
        self.attributor.on_restart()
        self.assertEqual(self.attributor.belief_for(self.sample), learned)
        self.record_controls(score_delta=4)
        self.record_exposures(score_delta=9)
        self.assertEqual(self.attributor.belief_for(self.sample).exposure_count, 6)
        self.attributor.reset_game()
        self.assertEqual(dict(self.attributor.beliefs), {})
        self.assertEqual(self.attributor.belief_for(self.sample), RoleBelief())
        self.assertFalse(self.attributor.time_driven_score)
        self.assertEqual(self.attributor.baseline_score_rate, 0)
