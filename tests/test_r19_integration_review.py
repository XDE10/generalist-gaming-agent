"""R19 integration regressions using real host components, on CPU.

Observed schedules are fixtures consumed by ActionLedger; this file does not
replace gga or claim to validate its scheduler, a game, or a model's score.
"""
from collections import Counter
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
import unittest

from src.action_ledger import ActionLedger
from src.game_compiler.compiler import (
    AsyncCompilerWorker, CompileResult, CompiledPolicyArtifact, POLICY_V2_THREE_SHOT_EXAMPLES,
    SYSTEM_PROMPT_POLICY_V2, SYSTEM_PROMPT_V1, compiler_messages,
)
from src.game_compiler.contracts import ActionProposal, CompileRequest, FrameStamp
from src.game_compiler.control_metrics import ControlMetrics
from src.game_compiler.controller import CompilerController
from src.game_compiler.event_evidence import EventEvidenceBuffer
from src.game_compiler.policy_engine import validate_policy_spec
from src.game_compiler.program_runtime import _Pending, is_release_proposal
from tests.test_r18_event_evidence import jpeg, obs, step, view
from tests.test_r18_program_runtime import installed, raw_program, view as program_view
from tests.test_r19_queue_context import Session as QueueSession, program, segment


class TemporalSession:
    def __init__(self):
        self.ledger = ActionLedger()
        self.buffer = EventEvidenceBuffer(causal_timing=True, max_events=8)
        self.record(0)

    def record(self, frame, *, steps=(), keys=(), verdict=None, fresh=True):
        observation = obs(frame, receipt=verdict, keys=keys, program=steps)
        self.ledger.on_observation(observation)
        current = view(frame, episode=self.ledger.episode_epoch, fresh=fresh)
        current = replace(current, input_state={**current.input_state, "program": steps})
        self.buffer.observe(current, jpeg(frame + 30), self.ledger,
                            document_epoch=self.ledger.epoch, elapsed_s=frame / 20)
        return self.buffer.build(current.stamp, document_epoch=self.ledger.epoch)

    def dispatch(self, source, decision, *, active=True, tool="sequence"):
        params = {"steps": [{"keys": ["d"] if active else [], "buttons": [],
                              "duration_frames": 8 if active else 0}]}
        self.ledger.record_intent(tool, params if tool != "skip" else {},
                                  source_frame=source, decision_id=decision)

    def start(self):
        self.dispatch(0, 1)
        self.record(4, keys=("d",), steps=[step(4, 12, ("d",)), step(12, 212)], verdict={
            "tool": "sequence", "ok": True, "frame": 4, "received_frame": 1, "replaced": True})


def request(**kwargs):
    return CompileRequest("review", FrameStamp(1, 1, 0), "", "", (64, 48), {}, (), (), (),
                          temporal_evidence_enabled=True, **kwargs)


class PromptIsolationReviewTests(unittest.TestCase):
    def test_r19_off_keeps_r18_temporal_system_prompt_byte_for_byte(self):
        legacy_suffix = (
            "\nImages are labeled real source frames: current, before, after when available. "
            "Use event_evidence times and actual input segments, never equate a planned action "
            "or an accepted receipt with a verified outcome. Missing history remains unknown."
        )
        for policy_v2, base in ((False, SYSTEM_PROMPT_V1), (True, SYSTEM_PROMPT_POLICY_V2)):
            with self.subTest(policy_v2=policy_v2):
                messages = compiler_messages(request(), 1, three_shot=False, policy_v2=policy_v2)
                self.assertEqual(messages[0]["content"], base + legacy_suffix)
                enabled = compiler_messages(request(temporal_motion_enabled=True), 1,
                                            three_shot=False, policy_v2=policy_v2)
                self.assertIn("During-action frames", enabled[0]["content"])
                self.assertIn("timing_verified", enabled[0]["content"])

    def test_audit_only_does_not_change_model_prompt_or_input(self):
        for three_shot in (False, True):
            self.assertEqual(
                compiler_messages(request(), 1, three_shot=three_shot, policy_v2=True),
                compiler_messages(request(consult_effect_audit=True), 1,
                                  three_shot=three_shot, policy_v2=True),
            )

    def test_ungranted_audit_pressure_cannot_change_worker_admission(self):
        class HeldBackend:
            def __init__(self):
                self.entered, self.release = Event(), Event()

            def compile(self, _request):
                self.entered.set()
                self.release.wait(10.)
                raise RuntimeError("CPU admission fixture completed; no model inference")

        accepted = []
        for audit in (False, True):
            backend = HeldBackend()
            worker = AsyncCompilerWorker(backend)
            try:
                outcomes = []
                for frame in range(140):
                    offered = CompileRequest(str(frame), FrameStamp(1, 1, frame), "", "", (64, 48),
                                             {}, (), (), (), consult_effect_audit=audit)
                    outcomes.append(worker.offer(offered))
                    if frame == 0:
                        self.assertTrue(backend.entered.wait(1.))
                accepted.append(sum(outcomes))
                self.assertLessEqual(len(worker._events), worker._event_capacity)
                self.assertEqual(worker.stats().get("event_backpressure", 0), 0)
            finally:
                backend.release.set()
                worker.close(timeout=1.)
        self.assertEqual(accepted, [140, 140])


class TemporalBoundaryReviewTests(unittest.TestCase):
    def test_replacement_before_or_at_tail_cannot_certify_original_end(self):
        for replacement_frame in (8, 12):
            with self.subTest(replacement_frame=replacement_frame):
                session = TemporalSession()
                session.start()
                if replacement_frame == 12:
                    session.record(8, keys=("d",), steps=[step(4, 12, ("d",)), step(12, 212)])
                session.dispatch(replacement_frame - 4, 2, active=False)
                session.record(replacement_frame, steps=[step(replacement_frame, replacement_frame + 200)],
                               verdict={"tool": "sequence", "ok": True, "frame": replacement_frame,
                                        "received_frame": replacement_frame - 3, "replaced": True})
                for frame in range(replacement_frame + 4, 21, 4):
                    session.record(frame, steps=[step(replacement_frame, replacement_frame + 200)])
                self.assertFalse(any(event["dispatch_id"] == 1 for event in session.buffer._events))
                self.assertGreaterEqual(session.buffer.stats()["rejected_pairs"].get(
                    "replaced_before_interval_complete", 0), 1)

    def test_replacement_after_tail_but_before_post_sample_interrupts_pair(self):
        session = TemporalSession()
        session.start()
        session.record(8, keys=("d",), steps=[step(4, 12, ("d",)), step(12, 212)])
        session.record(12, steps=[step(12, 212)])
        session.dispatch(12, 2)
        # Target16 was already applied by the post20 picture. There is no
        # archived pre-input16 picture separating the two actions.
        session.record(20, keys=("d",), steps=[step(16, 24, ("d",)), step(24, 224)], verdict={
            "tool": "sequence", "ok": True, "frame": 16, "received_frame": 13, "replaced": True})
        self.assertFalse(any(event["dispatch_id"] == 1 for event in session.buffer._events))

    def test_new_action_at_post_sample_boundary_has_not_exposed_its_inputs_yet(self):
        session = TemporalSession()
        session.start()
        session.record(8, keys=("d",), steps=[step(4, 12, ("d",)), step(12, 212)])
        session.record(12, steps=[step(12, 212)])
        session.dispatch(12, 2)
        session.record(16, keys=("d",), steps=[step(16, 24, ("d",)), step(24, 224)], verdict={
            "tool": "sequence", "ok": True, "frame": 16, "received_frame": 13, "replaced": True})
        completed = [event for event in session.buffer._events if event["dispatch_id"] == 1
                     and event["after_frame"] == 16]
        self.assertEqual(len(completed), 1)
        self.assertTrue(completed[0]["timing_verified"])
        self.assertEqual(completed[0]["action_end_frame"], 12)
        self.assertEqual(session.ledger.pre_input(16).keys, ())
        self.assertEqual(session.ledger.post_input(16).keys, ("d",))

    def test_normal_replaced_flag_and_skip_do_not_interrupt_current_interval(self):
        session = TemporalSession()
        session.start()
        session.dispatch(4, 2, tool="skip")
        session.record(8, keys=("d",), steps=[step(4, 12, ("d",)), step(12, 212)], verdict={
            "tool": "skip", "ok": True, "frame": 8, "received_frame": 5})
        session.record(12, steps=[step(12, 212)])
        session.record(16, steps=[step(12, 212)])
        completed = [event for event in session.buffer._events if event["dispatch_id"] == 1
                     and event["after_frame"] == 16]
        self.assertEqual(len(completed), 1)
        self.assertTrue(completed[0]["timing_verified"])
        self.assertTrue(completed[0]["replaced_prior_program"])

    def test_loss_on_repeated_image_removes_partial_interval(self):
        session = TemporalSession()
        session.start()
        session.record(8, keys=("d",), steps=[step(4, 12, ("d",)), step(12, 212)])
        self.assertTrue(session.buffer._events)
        session.record(8, steps=[], verdict={"dropped": [{"code": "input_failed"}]}, fresh=False)
        self.assertFalse(session.buffer._events)
        self.assertFalse(session.buffer._pending)


class DeferredPolicyReviewTests(unittest.TestCase):
    @staticmethod
    def controller(session):
        # Invoke real acceptance/expiry code without starting a model worker.
        controller = CompilerController.__new__(CompilerController)
        controller._control_metrics = ControlMetrics(audit_enabled=True)
        controller._turn_counts = Counter()
        controller._allow_vlm_policy = True
        controller._queue_context = session.queue
        controller._queue_snapshot = {}
        controller._deferred_policy = None
        controller._program = None
        controller._compile_layout = None
        controller._vlm_policy = None
        return controller

    @staticmethod
    def result(source, *, ttl=60):
        import json

        raw = json.loads(POLICY_V2_THREE_SHOT_EXAMPLES[0][1])
        raw["ttl_frames"] = ttl
        spec, errors = validate_policy_spec(raw)
        assert not errors, errors
        stamp = FrameStamp(**source["stamp"])
        return CompileResult("deferred", stamp, "ready", None, 0., 0., schema_valid=True,
                             compiled_policy=CompiledPolicyArtifact(spec, stamp),
                             output_schema="ggc_policy_v2", telemetry={"queue_context": source})

    def test_real_controller_defers_once_then_mounts_without_replaying_prefix(self):
        session = QueueSession()
        source = session.start()
        controller = self.controller(session)
        result = self.result(source)
        controller._queue_snapshot = session.observe(8, steps=program(), keys=("d",))
        controller._accept_policy_result(result, FrameStamp(1, 1, 8))
        self.assertIs(controller._deferred_policy, result)
        self.assertIsNone(controller._vlm_policy)
        controller._advance_deferred(FrameStamp(1, 1, 8))
        self.assertIs(controller._deferred_policy, result)
        controller._queue_snapshot = session.observe(12, steps=program()[1:])
        controller._advance_deferred(FrameStamp(1, 1, 12))
        self.assertIsNone(controller._deferred_policy)
        self.assertIs(controller._vlm_policy, result.compiled_policy)
        self.assertEqual(controller._policy_request_id, "deferred")

    def test_changed_owner_rejects_deferred_even_with_same_keys(self):
        session = QueueSession()
        source = session.start()
        controller = self.controller(session)
        controller._queue_snapshot = source
        controller._accept_policy_result(self.result(source), FrameStamp(1, 1, 4))
        session.dispatch(decision=2, source=4)
        controller._queue_snapshot = session.observe(8, keys=("d",), steps=program(8, 12), verdict={
            "tool": "sequence", "ok": True, "frame": 8, "received_frame": 5, "replaced": True})
        controller._advance_deferred(FrameStamp(1, 1, 8))
        self.assertIsNone(controller._deferred_policy)
        self.assertIsNone(controller._vlm_policy)
        self.assertEqual(controller._turn_counts["queue_policy_rejected:queue_owner_changed"], 1)

    def test_scene_and_original_ttl_remain_authoritative_while_waiting(self):
        for stamp, rejection in ((FrameStamp(1, 2, 8), "STALE_SCENE"),
                                 (FrameStamp(1, 1, 64), "STALE_OBS")):
            with self.subTest(stamp=stamp):
                session = QueueSession()
                source = session.start()
                controller = self.controller(session)
                controller._queue_snapshot = source
                controller._accept_policy_result(self.result(source), FrameStamp(1, 1, 4))
                self.assertIsNotNone(controller._deferred_policy)
                controller._advance_deferred(stamp)
                self.assertIsNone(controller._deferred_policy)
                self.assertIsNone(controller._vlm_policy)
                self.assertEqual(controller._turn_counts["queue_policy_rejected:" + rejection], 1)


class ProgramKeepReviewTests(unittest.TestCase):
    @staticmethod
    def owned(*, keys=("d",), buttons=(), pointer=None, point=False):
        runtime = installed(raw_program(states={"observe": [{"when": True, "intent": {"kind": "keep"},
                                                             "observe_set": {"seen": 1}}]}))
        first = {"keys": list(keys), "buttons": list(buttons), "duration_frames": 8}
        if point:
            first.update(x=pointer[0], y=pointer[1])
        proposal = ActionProposal("sequence", {"steps": [first, {
            "keys": [], "buttons": [], "duration_frames": 0}]}, 8, "program:fixture:control", "program")
        # Post-compilation ownership contract fixture. accepted_exact is the
        # caller's already-validated authorization; no scheduler is emulated.
        runtime._pending = _Pending(proposal, FrameStamp(1, 1, 100), 104, 112, {}, None,
                                    source_pointer=pointer, source_pointer_known=True)
        runtime.mark_dispatched(proposal, 1, True)
        ledger = ActionLedger()
        ledger.on_observation(obs(100, pointer=pointer))
        ledger.record_intent(proposal.tool, proposal.action_params(), source_frame=100, decision_id=1)
        return runtime, ledger

    @staticmethod
    def current(runtime, ledger, steps, *, keys=("d",), buttons=(), pointer=None, changes=None):
        observation = obs(104, keys=keys, pointer=pointer, program=steps, receipt={
            "tool": "sequence", "ok": True, "frame": 104, "received_frame": 101, "replaced": True})
        observation.held["buttons"] = list(buttons)
        ledger.on_observation(observation)
        current = program_view(104, inputs={"keys": keys, "buttons": buttons, "pointer": pointer,
                                           "pointer_known": True, "program": steps, **(changes or {})})
        return current, runtime.tick(current, ledger.epoch, ledger.last_receipt)

    @staticmethod
    def guard(current, proposal):
        controller = CompilerController.__new__(CompilerController)
        controller._first_verified_control_frame = None
        controller._turn_counts = Counter()
        controller.macro = SimpleNamespace(active=False)
        hero = SimpleNamespace(eid=1, x=.5, y=.5, w=.05, h=.05, vx=0., vy=0., missed=0)
        state = SimpleNamespace(hero_id=1, entities=[hero], ttc_alerts=[],
                                picture_frame=current.stamp.frame, reused_picture=False)
        return controller._guard_proposal(current, state, proposal, 20.)

    def test_same_held_key_cannot_authorize_a_different_future_key(self):
        runtime, ledger = self.owned()
        steps = [segment(104, 105, ("d",)), segment(105, 106, ("x",)), segment(106, 306)]
        current, result = self.current(runtime, ledger, steps)
        # Before the fix, both runtime and the real guard returned skip: the
        # latter's short-horizon collision check is not queue ownership proof.
        self.assertEqual(result.reason, "keep_without_owned_schedule")
        self.assertTrue(result.release_requested)
        self.assertTrue(is_release_proposal(result.proposal))
        self.assertIs(self.guard(current, result.proposal), result.proposal)
        self.assertEqual(runtime.registers["seen"], 0)
        self.assertFalse(runtime.active)

    def test_legal_owned_queue_and_neutral_watchdog_remain_preserved(self):
        runtime, ledger = self.owned(pointer=(50, 40))
        current, result = self.current(runtime, ledger, [segment(104, 108, ("d",)), segment(108, 308)],
                                       pointer=(50, 40))
        self.assertEqual(result.proposal.tool, "skip")
        self.assertIs(self.guard(current, result.proposal), result.proposal)
        self.assertEqual(runtime.registers["seen"], 1)
        self.assertTrue(runtime.active)

    def test_future_button_or_pointer_change_is_not_authorized_by_current_inputs(self):
        changes = [segment(105, 106, ("d",), ("left",)),
                   segment(105, 106, ("d",), pointer=(99, 40))]
        for changed in changes:
            with self.subTest(step=changed):
                runtime, ledger = self.owned(pointer=(50, 40))
                _, result = self.current(runtime, ledger, [segment(104, 105, ("d",)), changed,
                                                           segment(106, 306)], pointer=(50, 40))
                self.assertTrue(result.release_requested)
                self.assertEqual(runtime.registers["seen"], 0)

    def test_neutral_cannot_restart_owned_key_and_active_tail_cannot_extend_lease(self):
        for steps in (
            [segment(104, 105, ("d",)), segment(105, 106), segment(106, 108, ("d",)), segment(108, 308)],
            [segment(104, 113, ("d",)), segment(113, 313)],
            [segment(104, 105, ("d",)), segment(106, 108, ("d",)), segment(108, 308)],
            [segment(104, 108, ("d",)), segment(107, 308)],
        ):
            with self.subTest(steps=steps):
                runtime, ledger = self.owned()
                _, result = self.current(runtime, ledger, steps)
                self.assertTrue(result.release_requested)
                self.assertEqual(runtime.registers["seen"], 0)

    def test_unknown_queue_pointer_or_changed_current_pointer_releases(self):
        for changes, pointer in (({"program_known": False}, (50, 40)),
                                 ({"pointer_known": False}, (50, 40)),
                                 ({}, (51, 40))):
            with self.subTest(changes=changes, pointer=pointer):
                runtime, ledger = self.owned(pointer=(50, 40))
                _, result = self.current(runtime, ledger, [segment(104, 108, ("d",)), segment(108, 308)],
                                         pointer=pointer, changes=changes)
                self.assertTrue(result.release_requested)

    def test_point_ownership_cannot_schedule_future_drag_or_new_coordinates(self):
        for bad in (False, True):
            with self.subTest(bad=bad):
                runtime, ledger = self.owned(keys=(), pointer=(50, 40), point=True)
                steps = [segment(104, 108, pointer=(50, 40)),
                         segment(108, 308, pointer=(99 if bad else 50, 40))]
                _, result = self.current(runtime, ledger, steps, keys=(), pointer=(50, 40))
                self.assertEqual(result.release_requested, bad)
                if not bad:
                    self.assertEqual(result.proposal.tool, "skip")

    def test_owned_pointer_clears_on_handoff_revoke_and_episode_reset(self):
        for reset in ("handoff", "revoke", "episode"):
            with self.subTest(reset=reset):
                runtime, _ = self.owned(keys=(), pointer=(50, 40), point=True)
                if reset == "handoff":
                    runtime.require_handoff_release()
                elif reset == "revoke":
                    runtime.revoke()
                else:
                    runtime.reset()
                self.assertFalse(runtime._owned_pointer_known)
                self.assertIsNone(runtime._owned_pointer)
                self.assertIsNone(runtime._owned_receipt)

    @staticmethod
    def maintenance(current, frame=None):
        frame = current.stamp.frame if frame is None else frame
        return replace(current, stamp=replace(current.stamp, frame=frame), input_state={
            **current.input_state, "observation_freshness": {"source_advanced": False,
                "picture_source_frame": current.stamp.frame, "observed_frame": frame}})

    def test_input_loss_after_acceptance_releases_even_on_duplicate_image(self):
        for signal in ({"dropped": [{"code": "input_failed"}]},
                       {"tool": "skip", "notice": "input_uncertain"}):
            with self.subTest(signal=signal):
                runtime, ledger = self.owned()
                current, result = self.current(runtime, ledger, [segment(104, 108, ("d",)), segment(108, 308)])
                self.assertEqual(result.proposal.tool, "skip")
                self.assertIsNone(runtime._pending)
                ledger.on_observation(obs(104, keys=("d",), receipt=signal))
                lost = runtime.tick(self.maintenance(current), ledger.epoch, ledger.last_receipt)
                self.assertTrue(lost.release_requested)
                self.assertTrue(is_release_proposal(lost.proposal))
                self.assertFalse(runtime.active)

    def test_matched_new_owner_retires_without_erasing_successor_even_for_same_keys(self):
        for key in ("d", "a"):
            with self.subTest(key=key):
                runtime, ledger = self.owned()
                current, _ = self.current(runtime, ledger, [segment(104, 108, ("d",)), segment(108, 308)])
                ledger.record_intent("sequence", {"steps": [{"keys": [key], "duration_frames": 4}]},
                                     source_frame=104, decision_id=2)
                ledger.on_observation(obs(108, keys=(key,), program=[segment(108, 112, (key,)), segment(112, 312)],
                    receipt={"tool": "sequence", "ok": True, "frame": 108,
                             "received_frame": 105, "replaced": True}))
                controller = CompilerController.__new__(CompilerController)
                controller._program = runtime
                controller._program_release = None
                controller._control_metrics = ControlMetrics()
                controller._events = controller._coach = None
                controller._policy_availability_view = current
                controller._policy_request_id = "old-owner"
                controller._vlm_policy = SimpleNamespace(spec=SimpleNamespace(params={"program_v1": runtime.spec}))
                self.assertIsNone(controller.program_housekeeping(ledger, 108))
                self.assertIsNone(controller._program_release)
                self.assertFalse(runtime.active)
                self.assertIsNone(controller._vlm_policy)
                self.assertEqual(ledger.post_input(108).keys, (key,))
                self.assertEqual(ledger.last_receipt["matched_decision_id"], 2)

    def test_repeated_current_and_older_receipts_do_not_revoke_owned_input(self):
        runtime, ledger = self.owned()
        current, _ = self.current(runtime, ledger, [segment(104, 108, ("d",)), segment(108, 308)])
        repeated = dict(ledger.last_receipt)
        older = {**repeated, "matched_decision_id": 0, "source_frame": 96,
                 "target_frame": 100, "received_frame": 97}
        for receipt in (repeated, older):
            result = runtime.tick(self.maintenance(current), ledger.epoch, receipt)
            self.assertTrue(runtime.active)
            self.assertFalse(result.release_requested)
            self.assertIsNone(result.proposal)
            self.assertEqual(result.reason, "no_new_observation")
        self.assertEqual(runtime.counts["receipts_accepted"], 1)

    def test_matched_skip_receipt_preserves_owned_program(self):
        runtime, ledger = self.owned()
        current, _ = self.current(runtime, ledger, [segment(104, 112, ("d",)), segment(112, 312)])
        ledger.record_intent("skip", {}, source_frame=104, decision_id=2)
        ledger.on_observation(obs(108, keys=("d",), program=[segment(104, 112, ("d",)), segment(112, 312)],
            receipt={"tool": "skip", "ok": True, "frame": 108, "received_frame": 105}))
        result = runtime.tick(self.maintenance(current, 108), ledger.epoch, ledger.last_receipt)
        self.assertTrue(runtime.active)
        self.assertFalse(result.release_requested)
        self.assertEqual(runtime._owned_receipt, (1, 100, 104))


if __name__ == "__main__":
    unittest.main()
