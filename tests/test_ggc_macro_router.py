"""Receipt, observable effect, and first-actuation bounds for guarded GGC plans."""
from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src", ROOT / "data"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from gga.inputs import Inputs, schedule
    from gga.protocol import Observation, validate
except ModuleNotFoundError as exc:
    if exc.name != "gga":
        raise
    OFFICIAL_API = False
else:
    OFFICIAL_API = True

from src.action_ledger import ActionLedger
from src.game_compiler.contracts import ActionProposal, FrameStamp, FrameView, TargetHandle, TriState
from src.game_compiler.dsl import parse_validate
from src.game_compiler.macro import MacroRuntime
from src.game_compiler.progress import ObservedEffect, ProgressEvent, ProgressLedger
from src.game_compiler.router import UUBRRouter
from src.game_compiler.skills import SKILL_CATALOG, SkillExecutor

TARGET = TargetHandle("t1", "ocr_button", "BUY", 0.5, 0.5, 0.1, 0.05, 0.99, expires_at_frame=40)
OBSERVE = {"op": "call_skill", "skill_id": "observe"}
MOVE = {"op": "call_skill", "skill_id": "reactive_move", "max_frames": 1}
CLICK = {"op": "call_skill", "skill_id": "activate_target", "target_handle": "t1", "max_frames": 2}


def _view(frame: int = 20, *, episode: int = 1, scene: int = 1, facts=None, metrics=None,
          targets=(TARGET,), capabilities=frozenset({"keyboard", "mouse"}), input_state=None) -> FrameView:
    return FrameView(
        stamp=FrameStamp(episode, scene, frame),
        viewport=(1280, 720),
        capabilities=capabilities,
        targets=targets,
        facts={
            "gameplay_confirmed": TriState.TRUE, "hazard_imminent": TriState.FALSE,
            "done": TriState.FALSE, **(facts or {}),
        },
        metrics=metrics or {},
        input_state={
            "keys": [], "buttons": [], "pointer": None, "program": [],
            "allowed_move_keys": ["w", "a", "s", "d"], "observed_move_key": "a",
            **(input_state or {}),
        },
    )


def _plan(view: FrameView, *steps: dict, max_calls: int = 1, ttl: int = 32):
    return parse_validate({
        "schema_version": "ggc_dsl_v1",
        "ttl_frames": ttl,
        "primary": {
            "option_id": "trial",
            "goal": "Observe effect",
            "preconditions": [{"fact": "gameplay_confirmed"}],
            "invariants": [{"fact": "hazard_imminent", "expected": "FALSE"}],
            "steps": list(steps),
            "postconditions": [{"fact": "done"}],
            "abort_conditions": [{"fact": "hazard_imminent"}],
            "max_calls": max_calls,
            "ttl_frames": ttl,
        },
    }, SKILL_CATALOG, issued_stamp=view.stamp)


def _receipt(tool="sequence", source=20, target=24, decision=7, **changes):
    return {
        "matched": True, "matched_tool": tool, "ok": True, "source_frame": source,
        "target_frame": target, "matched_decision_id": decision, **changes,
    }


def _make_observation(frame: int, **changes):
    return Observation(
        image=b"", frame=frame, elapsed_s=frame / 20, held={"keys": [], "buttons": [], "pointer": None},
        last_action=changes.pop("last_action", {}), info={"grid_frames": 4}, **changes,
    )


class MacroGuardsTests(unittest.TestCase):
    def test_plan_issued_frame_generation_ttl_and_preconditions(self):
        origin = _view()
        plan = _plan(origin, OBSERVE, ttl=12)
        self.assertFalse(MacroRuntime().start(plan.primary, origin))
        self.assertFalse(MacroRuntime().start(replace(plan, expires_at_frame=100), origin))
        for view, reason in (
            (_view(19), "plan_from_future"),
            (_view(24, episode=2), "plan_epoch_mismatch"),
            (_view(24, scene=2), "plan_epoch_mismatch"),
            (_view(32), "plan_expired_before_start"),
            (_view(24, facts={"gameplay_confirmed": TriState.UNKNOWN}), "precondition_not_true"),
        ):
            with self.subTest(reason=reason):
                rt = MacroRuntime()
                self.assertFalse(rt.start(plan, view))
                self.assertEqual(rt.last_reason, reason)
        rt = MacroRuntime()
        self.assertTrue(rt.start(plan, origin))
        self.assertEqual(rt.tick(_view(32), {}).action_params(), {"duration_ms": 50, "release_inputs": True})
        self.assertEqual(rt.last_reason, "invalidated:ttl_expired")
        self.assertTrue(rt.start(plan, origin))
        self.assertEqual(rt.tick(_view(24, scene=2), {}).tool, "wait")
        self.assertEqual(rt.last_reason, "invalidated:epoch_changed")

    def test_observe_until_waits_real_frames_without_spending_call(self):
        view = _view()
        observe_until = {"op": "observe_until", "max_frames": 8, "args": {"wait_fact": "target_visible"}}
        rt = MacroRuntime()
        self.assertTrue(rt.start(_plan(view, observe_until, OBSERVE), view))
        for frame in (20, 20, 24):
            with self.subTest(frame=frame):
                hold = rt.tick(_view(frame), {})
                self.assertEqual(hold.evidence, "macro:observe_until:target_visible")
                self.assertFalse(rt.mark_dispatched(hold, 5))
        self.assertEqual(
            rt.tick(_view(28, facts={"target_visible": TriState.TRUE}), {}).evidence,
            "skill:observe",
        )
        rt = MacroRuntime()
        self.assertTrue(rt.start(_plan(view, observe_until, OBSERVE), view))
        rt.tick(view, {})
        self.assertEqual(rt.tick(_view(32, facts={"target_visible": TriState.TRUE}), {}).tool, "wait")
        self.assertEqual(rt.last_reason, "invalidated:observe_until_timeout:target_visible")

    def test_observe_and_abort_release_unknown_program(self):
        skills = SkillExecutor()
        for truth in (TriState.UNKNOWN, TriState.FALSE):
            view = _view(facts={"running_program_safe": truth}, input_state={"keys": ["w"]})
            self.assertEqual(skills.propose("observe", view).tool, "wait")
        self.assertEqual(skills.propose("observe", _view()).tool, "skip")
        obs_view = _view()
        rt = MacroRuntime()
        plan = _plan(obs_view, OBSERVE)
        self.assertTrue(rt.start(plan, obs_view))
        self.assertEqual(rt.tick(_view(24), {"has_receipt": True, "ok": False}).tool, "wait")
        self.assertEqual(rt.last_reason, "invalidated:receipt_error_or_dropped")
        self.assertTrue(rt.start(plan, obs_view))
        self.assertEqual(rt.tick(_view(24), {"dropped": [{"code": "reload"}]}).tool, "wait")
        self.assertTrue(rt.start(plan, obs_view))
        unknown = _view(24, facts={"hazard_imminent": TriState.UNKNOWN})
        self.assertEqual(rt.tick(unknown, {}).tool, "wait")
        self.assertEqual(rt.last_reason, "invalidated:invariant_unknown")

    def test_skill_cannot_turn_symbols_into_unverified_moves_or_clicks(self):
        skill = SkillExecutor()
        for view in (
            _view(facts={"gameplay_confirmed": TriState.UNKNOWN}),
            _view(capabilities=frozenset()),
            _view(input_state={"allowed_move_keys": []}),
            _view(input_state={"observed_move_key": None}),
        ):
            self.assertTrue(skill.propose("reactive_move", view, {"key_hint": "a"}).abstained)
        self.assertTrue(skill.propose("reactive_move", _view(), {"key_hint": "w"}).abstained)
        self.assertTrue(skill.propose("reactive_move", _view(), {"key_hint": "Space"}).abstained)
        danger = _view(
            facts={"hazard_imminent": TriState.TRUE},
            metrics={"nearest_ttc_s": 0.2, "nearest_hazard_dx": 0.7, "nearest_hazard_dy": 0.1},
        )
        self.assertEqual(skill.propose("reactive_move", danger).params["steps"][0]["keys"], ("a",))
        self.assertTrue(skill.propose("reactive_move", replace(danger, metrics={})).abstained)

        for candidate in (
            replace(TARGET, episode_epoch=2), replace(TARGET, scene_epoch=2),
            replace(TARGET, visible=False), replace(TARGET, expires_at_frame=19),
            replace(TARGET, kind="hazard"), replace(TARGET, conf=float("nan")),
            replace(TARGET, cx=float("inf")), replace(TARGET, w=0),
        ):
            with self.subTest(candidate=candidate):
                self.assertTrue(skill.propose("activate_target", _view(targets=(candidate,)), target_handle="t1").abstained)
        self.assertTrue(skill.propose("activate_target", _view(), target_handle="t1", max_frames=1).abstained)
        self.assertTrue(skill.propose("activate_target", _view(), {"button": "right"}, target_handle="t1").abstained)
        self.assertEqual(skill.propose("activate_target", _view(), target_handle="t1").lease_frames, 2)


@unittest.skipUnless(OFFICIAL_API, "official GGA API 1.3 bundle is unavailable")
class OfficialMacroTests(unittest.TestCase):
    def test_one_frame_move_validates_and_receipt_advances_via_real_ledger(self):
        view = _view()
        rt = MacroRuntime()
        self.assertTrue(rt.start(_plan(view, MOVE), view))
        proposed = rt.tick(view, {})
        params = validate(proposed.tool, proposed.action_params(), *view.viewport)
        self.assertEqual([step["duration_frames"] for step in params["steps"]], [1, 0])
        self.assertEqual(schedule(params["steps"], 24, set(), set()), ([24, 25], 25, 0))
        self.assertEqual(params["steps"][-1]["keys"], [])
        self.assertEqual(proposed.lease_frames, 1)
        self.assertTrue(rt.mark_dispatched(proposed, 7))
        self.assertFalse(rt.mark_dispatched(proposed, 7))
        ledger = ActionLedger()
        ledger.on_observation(_make_observation(20))
        ledger.record_intent(proposed.tool, params, source_frame=20, decision_id=7)
        applied = ledger.on_observation(_make_observation(24, last_action={
            "tool": "sequence", "ok": True, "received_frame": 21, "frame": 24, "wall_latency_s": 0.025,
        }))
        self.assertTrue(applied["receipt"]["matched"])
        # The frame-24 image was drawn before input. Even a TRUE fact cannot complete the macro yet.
        self.assertIn("await_effect", rt.tick(_view(24, facts={"done": TriState.TRUE}), applied["receipt"]).evidence)
        self.assertIsNone(rt.tick(_view(28, facts={"done": TriState.TRUE}), {}))
        self.assertEqual(rt.last_reason, "completed:trial")
        self.assertEqual(rt.complete_count, 1)

    def test_abort_precedes_post_that_precedes_last_call_budget(self):
        for danger, expected in ((TriState.TRUE, "invalidated:abort_triggered"), (TriState.FALSE, "completed:trial")):
            with self.subTest(danger=danger):
                view = _view()
                rt = MacroRuntime()
                self.assertTrue(rt.start(_plan(view, CLICK), view))
                action = rt.tick(view, {})
                self.assertTrue(rt.mark_dispatched(action, 7))
                rt.tick(_view(24), _receipt("click"))
                result = rt.tick(_view(28, facts={"done": TriState.TRUE, "hazard_imminent": danger}), {})
                self.assertEqual(rt.last_reason, expected)
                if danger == TriState.TRUE:
                    self.assertEqual(validate(result.tool, result.action_params(), *view.viewport)["duration_ms"], 50)
                else:
                    self.assertIsNone(result)

    def test_stale_receipt_preexisting_post_and_replacement_cannot_complete(self):
        cases = (
            (_receipt("click", decision=8), "invalidated:receipt_timeout", TriState.FALSE),
            (_receipt("click", source=16), "invalidated:receipt_timeout", TriState.FALSE),
            (_receipt("click", target=28), "invalidated:unexpected_effect_frame", TriState.FALSE),
            (_receipt("click", replaced={"tool": "hold_keys"}), "invalidated:unexpected_replacement", TriState.FALSE),
            (_receipt("click"), "invalidated:max_calls_reached", TriState.TRUE),
        )
        for receipt, reason, initial_post in cases:
            with self.subTest(reason=reason, receipt=receipt):
                view = _view(facts={"done": initial_post})
                rt = MacroRuntime()
                self.assertTrue(rt.start(_plan(view, CLICK), view))
                action = rt.tick(view, {})
                self.assertTrue(rt.mark_dispatched(action, 7))
                rt.tick(_view(24, facts={"done": TriState.TRUE}), receipt)
                rt.tick(_view(28, facts={"done": TriState.TRUE}), {})
                self.assertEqual(rt.last_reason, reason)
                self.assertEqual(rt.complete_count, 0)

    def test_official_conflict_shift_and_watchdog_overrule_claimed_lease(self):
        class MisstatedSkill:
            def __init__(self, steps):
                self.steps = steps

            def propose(self, *args, **kwargs):
                return ActionProposal("sequence", {"steps": self.steps}, 1, "misstated lease")

        conflicts = [
            {"keys": ["a"], "duration_frames": 0},
            {"keys": [], "duration_frames": 0},
            {"keys": ["a"], "duration_frames": 0},
            {"keys": [], "duration_frames": 0},
        ]
        steps = Inputs(SimpleNamespace(viewport=(1280, 720))).steps(
            "sequence", {"steps": conflicts}, baseline=(set(), set()), physical=(set(), set()),
        )
        self.assertGreater(schedule(steps, 24, set(), set())[1] - 24, 1)
        for sequence in (conflicts, [{"keys": ["a"], "duration_frames": 1}]):
            with self.subTest(sequence=sequence):
                view = _view()
                rt = MacroRuntime(MisstatedSkill(sequence))
                self.assertTrue(rt.start(_plan(view, MOVE), view))
                self.assertEqual(rt.tick(view, {}).tool, "wait")
                self.assertEqual(rt.last_reason, "invalidated:irrevocable_prefix_exceeded")

    def test_rejected_proposal_does_not_advance_or_spend_macro_call(self):
        view = _view()
        rt = MacroRuntime()
        self.assertTrue(rt.start(_plan(view, MOVE), view))
        stale = rt.tick(view, {})
        current = rt.tick(_view(24), _receipt("skip", source=20, target=24))
        self.assertEqual(current.tool, "sequence")
        self.assertFalse(rt.mark_dispatched(stale, 7))
        self.assertTrue(rt.mark_dispatched(current, 8))


class ProgressAndRouterTests(unittest.TestCase):
    def test_confirmed_pointer_board_can_consult_when_hazard_is_unknown(self):
        board = _view(facts={"hazard_imminent": TriState.UNKNOWN, "scene_changed": TriState.FALSE},
                      capabilities=frozenset({"mouse"}), input_state={"allowed_move_keys": []})
        router = UUBRRouter(policy="uubr", cooldown_frames=8)
        self.assertEqual(router.route(board, (), has_valid_macro=False).reason, "pointer_board_consult")
        self.assertNotEqual(router.route(board, (), has_valid_macro=True).mode, "REQUEST_COMPILE")
        for changed in (
            replace(board, facts={**board.facts, "hazard_imminent": TriState.TRUE}),
            replace(board, facts={**board.facts, "gameplay_confirmed": TriState.UNKNOWN}),
            replace(board, input_state={**board.input_state, "allowed_move_keys": ["w"]}),
            replace(board, input_state={**board.input_state, "modal_open": True}),
        ):
            with self.subTest(changed=changed):
                self.assertNotEqual(router.route(changed, (), has_valid_macro=False).mode, "REQUEST_COMPILE")

    def test_skip_receipt_and_scene_or_natural_motion_never_count_as_effect(self):
        ledger = ProgressLedger()
        ledger.observe(_view(metrics={"motion_ratio": 0.01, "elapsed_s": 1}), {})
        v2 = _view(24, metrics={"motion_ratio": 0.1, "elapsed_s": 1.2})
        events = ledger.observe(v2, _receipt("skip"), effect=ObservedEffect(v2.stamp, 7, 0, 1, (20, 24), 1))
        self.assertEqual({event.channel for event in events}, {"action_accepted", "motion", "timer"})
        self.assertIsNone(next(event for event in events if event.channel == "motion").decision_id)
        shifted = _view(28, scene=2)
        events = ledger.observe(shifted, _receipt("click", source=24, target=28))
        self.assertEqual([(event.channel, event.decision_id) for event in events], [("scene_transition", None)])

    def test_effect_requires_causal_window_and_receipt_then_only_counts_once(self):
        ledger = ProgressLedger()
        ledger.observe(_view(), {})
        v2 = _view(24)
        accepts = ledger.observe(v2, _receipt("click"))
        self.assertEqual([event.channel for event in accepts], ["action_accepted"])
        v3 = _view(28)
        bad_window = ObservedEffect(v3.stamp, 7, 0, 1, (23, 28), 0.9)
        self.assertEqual(ledger.observe(v3, {}, effect=bad_window), ())
        v4 = _view(32)
        evidence = ObservedEffect(v4.stamp, 7, 0, 1, (24, 32), 0.9)
        observed = ledger.observe(v4, {}, effect=evidence)
        self.assertEqual([(event.channel, event.decision_id) for event in observed], [("effect_observed", 7)])
        self.assertEqual(ledger.observe(v4, {}, effect=evidence), ())

    def test_refusal_or_drop_invalidates_prior_effect_eligibility(self):
        for anomaly in ({"ok": False}, {"dropped": [{"code": "input_failed"}]}):
            with self.subTest(anomaly=anomaly):
                ledger = ProgressLedger()
                ledger.observe(_view(), {})
                ledger.observe(_view(24), _receipt())
                view = _view(28)
                evidence = ObservedEffect(view.stamp, 7, 0, 1, (24, 28), 0.9)
                self.assertEqual(ledger.observe(view, anomaly, effect=evidence), ())

    def test_new_action_at_observation_boundary_does_not_erase_previous_effect(self):
        ledger = ProgressLedger()
        ledger.observe(_view(), {})
        ledger.observe(_view(24), _receipt())
        next_view = _view(28)
        effect = ObservedEffect(next_view.stamp, 7, 0, 1, (24, 28), 0.9)
        events = ledger.observe(next_view, _receipt(source=24, target=28, decision=8), effect=effect)
        self.assertEqual(
            [(event.channel, event.decision_id) for event in events],
            [("action_accepted", 8), ("effect_observed", 7)],
        )

    def test_periodic_consultation_precedes_reuse_and_only_queue_acceptance_spends(self):
        router = UUBRRouter(policy="periodic", cooldown_frames=8, max_consults_per_episode=2)
        origin = _view()
        self.assertFalse(router.mark_dispatched(20))
        self.assertEqual(router.route(origin, (), has_valid_macro=True).mode, "REQUEST_COMPILE")
        self.assertEqual(router.consult_count, 0)
        self.assertFalse(router.mark_dispatched(20, accepted=False))
        self.assertEqual(router.consult_count, 0)
        next_view = _view(24)
        self.assertEqual(router.route(next_view, (), has_valid_macro=True).mode, "REQUEST_COMPILE")
        self.assertTrue(router.mark_dispatched(24, accepted=True))
        self.assertFalse(router.mark_dispatched(24, accepted=True))
        self.assertEqual(router.consult_count, 1)
        self.assertEqual(router.route(_view(28), (), has_valid_macro=True).mode, "REUSE")
        self.assertFalse(router.mark_finished(next_view.stamp, _view(32, scene=2).stamp, 0.7))
        self.assertEqual((router.stale_discarded, router.gpu_seconds), (1, 0.7))
        self.assertEqual(router.route(_view(32, scene=2), (), has_valid_macro=True).mode, "REQUEST_COMPILE")

    def test_uubr_high_urgency_unknown_hazard_and_event_progress(self):
        router = UUBRRouter(policy="uubr")
        danger = _view(metrics={"nearest_ttc_s": 0.25})
        self.assertEqual(router.route(danger, (), has_valid_macro=False).mode, "REACTIVE")
        unknown = _view(facts={"hazard_imminent": TriState.UNKNOWN})
        self.assertEqual(router.route(unknown, (), has_valid_macro=False).urgency, "MED")
        self.assertEqual(router.route(_view(), (), has_valid_macro=False).mode, "REQUEST_COMPILE")
        events = (ProgressEvent("scene_transition", 1, 2, (16, 20), None, 1.0),)
        router = UUBRRouter(policy="event")
        self.assertEqual(router.route(_view(scene=2), events, has_valid_macro=True).mode, "REQUEST_COMPILE")
        self.assertEqual(router.route(_view(24, scene=2), events, has_valid_macro=True).mode, "REUSE")


if __name__ == "__main__":
    unittest.main()
