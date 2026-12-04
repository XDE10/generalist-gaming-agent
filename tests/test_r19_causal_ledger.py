"""Real host ledgers with injected clocks, not model latency or gameplay scores."""
from dataclasses import replace
from types import SimpleNamespace
import threading
import time
import unittest

from src.game_compiler.contracts import CompileRequest, FrameStamp, FrameView, TriState
from src.game_compiler.control_metrics import ControlMetrics
from src.game_compiler.progress import ObservedEffect, ProgressEvent, ProgressLedger
from src.game_compiler.program_runtime import is_release_proposal
from test_r18_control_metrics import Session, action, program, receipt
from test_r18_program_runtime import installed, raw_program, view as program_view
from test_r19_tracking import CameraCompensatedTracker, step as track_step
from test_ggc_compiler_worker import _request, _observe_plan
from src.game_compiler.compiler import AsyncCompilerWorker, BackendOutput


def request(frame=0, scene=1):
    return CompileRequest("consult", FrameStamp(1, scene, frame), "", "Arrow keys move", (160, 120), {}, (), (), (),
                          document_epoch=0, source_timestamp_s=frame / 20, consult_effect_audit=True)


def view(frame, *, scene=1, fresh=True, playable=True):
    return FrameView(FrameStamp(1, scene, frame), (160, 120), frozenset(), (),
                     {"gameplay_confirmed": TriState.TRUE if playable else TriState.UNKNOWN},
                     {"elapsed_s": frame / 20},
                     {"observation_freshness": {"source_advanced": fresh, "picture_source_frame": frame,
                                                "observed_frame": frame}})


class AuditSession(Session):
    def __init__(self):
        super().__init__()
        self.now = [10.]
        self.metrics = ControlMetrics(audit_enabled=True, clock=lambda: self.now[0])
        self.progress = ProgressLedger()
        self.metrics.observe(self.ledger, 0)
        self.visual(0)
        self.metrics.request(request(), True)

    def visual(self, frame, *, scene=1, effect=None, controls=False, fresh=True):
        current = view(frame, scene=scene, fresh=fresh)
        events = self.progress.observe(current, self.ledger.last_receipt, effect=effect)
        self.metrics.observe_view(current, self.ledger, events, controls_verified=controls)
        return events

    def start(self):
        self.now[0] += .1
        selected = action()
        self.ledger.record_intent(selected.tool, selected.params, source_frame=0, decision_id=1)
        self.metrics.policy("consult", "POLICY_ACCEPTED", 0)
        self.metrics.dispatched(selected, 1, 0, 4, model_owned=True, lease_frames=4, request_id="consult")
        self.observe(4, keys=("d",), steps=program(), verdict=receipt())
        self.visual(4)

    def finish(self, *, effect=True, scene=1, controls=False):
        self.now[0] += .2
        self.observe(8, steps=program()[1:])
        observed = ObservedEffect(FrameStamp(1, scene, 8), 1, 0., 3., (4, 8), .9) if effect else None
        self.visual(8, scene=scene, effect=observed, controls=controls)


class CausalLedgerTests(unittest.TestCase):
    def test_receipt_does_not_equal_effect_and_no_binding_is_invented(self):
        session = AuditSession()
        session.start()
        stats = session.metrics.stats()
        self.assertEqual(stats["accepted_non_skip_count"], 1)
        self.assertEqual(stats["verified_effect_count"], 0)
        self.assertEqual(stats["first_accepted_non_skip_frame"], 4)
        self.assertIsNone(stats["first_verified_control_frame"])
        session.finish()
        stats = session.metrics.stats()
        self.assertEqual(stats["verified_effect_count"], 1)
        self.assertEqual(stats["first_verified_effect_frame"], 8)
        trace = stats["consultation_effect_trace"][0]
        self.assertEqual(trace["first_effect_receipt_frame"], 4)
        self.assertEqual(trace["status"], "ACCEPTED_EFFECT")
        self.assertIsNone(trace["first_verified_control_frame"])
        self.assertIsNone(trace["server_admit_mono_s"])

    def test_real_progress_event_is_bound_to_exact_dispatch_once(self):
        session = AuditSession()
        session.start()
        session.finish(controls=True)
        event = ProgressEvent("effect_observed", 0., 3., (4, 8), 1, .9)
        session.metrics.observe_view(view(8), session.ledger, (event,), controls_verified=True)
        stats = session.metrics.stats()
        self.assertEqual(stats["effect_unit"], "decision_id")
        self.assertEqual(stats["verified_effect_count"], 1)
        self.assertEqual(stats["effective_action_rate"], 1.)
        self.assertEqual(stats["first_verified_control_frame"], 8)

    def test_motion_or_score_text_and_model_dict_are_not_visual_effect_proof(self):
        session = AuditSession()
        session.start()
        events = (ProgressEvent("motion", 0., 1., (4, 8), 1, 1.),
                  ProgressEvent("score_delta", 0., 9., (4, 8), 1, 1.),
                  {"channel": "effect_observed", "decision_id": 1})
        session.metrics.observe_view(view(8), session.ledger, events)
        self.assertEqual(session.metrics.stats()["verified_effect_count"], 0)

    def test_unmatched_receipt_never_becomes_a_valid_effect_denominator(self):
        session = AuditSession()
        session.dispatch(action())
        session.observe(4, keys=("d",), steps=program())
        session.visual(4)
        session.observe(8)
        session.visual(8, effect=ObservedEffect(FrameStamp(1, 1, 8), 1, 0., 1., (4, 8), .9))
        stats = session.metrics.stats()
        self.assertEqual(stats["accepted_non_skip_count"], 0)
        self.assertIsNone(stats["effective_action_rate"])
        self.assertEqual(stats["effect_status_counts"]["RECEIPT_UNCONFIRMED"], 1)

    def test_no_effect_requires_observed_deadline_and_remains_distinct_from_unknown(self):
        session = AuditSession()
        session.start()
        session.finish(effect=False)
        self.assertEqual(session.metrics.stats()["accepted_no_effect_count"], 0)
        session.observe(12)
        session.visual(12)
        stats = session.metrics.stats()
        self.assertEqual(stats["accepted_no_effect_count"], 1)
        self.assertEqual(stats["effect_status_counts"]["ACCEPTED_NO_EFFECT"], 1)
        self.assertIn("not_proof_of_zero_effect", stats["no_effect_definition"])

    def test_scene_or_input_loss_does_not_get_labeled_no_effect(self):
        for reset in ("scene", "drop"):
            with self.subTest(reset=reset):
                session = AuditSession()
                session.start()
                if reset == "drop":
                    session.observe(8, verdict={"dropped": [{"code": "input_failed"}]})
                session.visual(12, scene=2 if reset == "scene" else 1)
                stats = session.metrics.stats()
                self.assertEqual(stats["accepted_no_effect_count"], 0)
                self.assertEqual(stats["verified_effect_count"], 0)
                self.assertTrue(any(key.startswith("EFFECT_UNOBSERVABLE_") for key in stats["effect_status_counts"]))

    def test_late_low_confidence_wrong_owner_or_epoch_is_not_effect(self):
        for frame, owner, confidence, scene in ((16, 1, .9, 1), (8, 7, .9, 1),
                                                (8, 1, .2, 1), (8, 1, .9, 2)):
            with self.subTest(frame=frame, owner=owner, confidence=confidence, scene=scene):
                session = AuditSession()
                session.start()
                event = ProgressEvent("effect_observed", 0., 1., (4, frame), owner, confidence)
                session.metrics.observe_view(view(frame, scene=scene), session.ledger, (event,))
                self.assertEqual(session.metrics.stats()["verified_effect_count"], 0)

    def test_malformed_typed_effects_neither_crash_nor_authorize_evidence(self):
        for before in (None, "unknown", [], False, float("nan"), float("inf")):
            with self.subTest(before=before):
                session = AuditSession()
                session.start()
                event = ProgressEvent("effect_observed", before, True if before is False else 1., (4, 8), 1, .9)
                session.metrics.observe_view(view(8), session.ledger, (event,))
                self.assertEqual(session.metrics.stats()["verified_effect_count"], 0)

    def test_replaced_owner_cannot_receive_later_effect_or_no_effect_attribution(self):
        session = AuditSession()
        session.start()
        release = SimpleNamespace(tool="sequence", params={"steps": [{"keys": [], "buttons": [], "duration_frames": 0}]})
        session.dispatch(release, decision=2, source=4, model=False)
        session.observe(8, verdict=receipt(target=8, received=5))
        session.visual(8)
        session.observe(12)
        session.metrics.observe_view(view(12), session.ledger,
                                     (ProgressEvent("effect_observed", 0., 1., (4, 12), 1, .9),))
        stats = session.metrics.stats()
        self.assertEqual(stats["verified_effect_count"], 0)
        self.assertEqual(stats["accepted_no_effect_count"], 0)
        self.assertEqual(stats["effect_status_counts"]["EFFECT_UNOBSERVABLE_REPLACED"], 1)

    def test_real_effect_ending_at_replacement_screenshot_remains_observable(self):
        session = AuditSession()
        session.start()
        session.dispatch(action("a"), decision=2, source=4, model=False)
        session.observe(8, keys=("a",), steps=program(8, 12, "a"), verdict=receipt(target=8, received=5))
        session.visual(8, effect=ObservedEffect(FrameStamp(1, 1, 8), 1, 0., 2., (4, 8), .9))
        stats = session.metrics.stats()
        self.assertEqual(stats["verified_effect_count"], 1)
        self.assertEqual(stats["effect_status_counts"].get("EFFECT_UNOBSERVABLE_REPLACED", 0), 0)

    def test_idle_unknown_and_tail_labels_are_explicit_null(self):
        session = AuditSession()
        session.observe(4, held={})
        session.visual(4)
        session.observe(8, held={})
        session.visual(8)
        stats = session.metrics.stats()
        self.assertGreater(stats["idle_unknown_frames"], 0)
        self.assertIsNone(stats["idle_fraction"])
        for name in ("observed_death_count", "death_observed_frames", "stuck_observed_frames", "stuck_eligible_frames"):
            self.assertIsNone(stats[name])

    def test_neutral_release_is_accepted_but_not_an_effect_trial(self):
        session = AuditSession()
        release = SimpleNamespace(tool="sequence", params={"steps": [{"keys": [], "buttons": [], "duration_frames": 0}]})
        session.dispatch(release)
        session.observe(4, verdict=receipt())
        session.visual(4)
        stats = session.metrics.stats()
        self.assertEqual(stats["accepted_non_skip_count"], 1)
        self.assertEqual(stats["effect_eligible_accepted_count"], 0)
        self.assertEqual(stats["effect_status_counts"]["ACCEPTED_NEUTRAL"], 1)

    def test_completion_clock_and_worker_discard_are_preserved_without_server_fiction(self):
        session = AuditSession()
        session.now[0] = 13.
        result = SimpleNamespace(request_id="consult", stamp=FrameStamp(1, 1, 0), status="expired",
                                 telemetry={"lifecycle": {"worker_offer_mono_s": 10., "backend_start_mono_s": 10.2,
                                            "first_token_mono_s": 10.5, "reply_complete_mono_s": 12.8,
                                            "server_admit_mono_s": 10.3}}, queue_ms=200., ttft_ms=300., total_ms=2600.)
        session.metrics.completion(result, 60)
        trace = session.metrics.stats()["consultation_effect_trace"][0]
        self.assertEqual(trace["status"], "STALE_OBS")
        self.assertIsNone(trace["server_admit_mono_s"])
        self.assertAlmostEqual(session.metrics.stats()["latency_chain_ms"][0]["request_to_backend"], 200.)
        session.metrics.worker_event({"request_id": "consult", "event": "superseded", "reason": "newer_request"})
        trace = session.metrics.stats()["consultation_effect_trace"][0]
        self.assertEqual(trace["worker_disposition"], "superseded")

    def test_audit_off_keeps_previous_shape_and_state(self):
        metrics = ControlMetrics()
        old = metrics.stats()
        metrics.request(request(), True)
        metrics.policy("consult", "POLICY_ACCEPTED", 0)
        metrics.worker_event({"request_id": "consult", "event": "expired"})
        self.assertEqual(metrics.stats(), old)
        self.assertNotIn("consultation_effect_trace", old)

    def test_caps_and_episode_reset(self):
        session = AuditSession()
        for number in range(200):
            session.metrics.request(replace(request(), request_id=str(number)), True)
            session.metrics.dispatched(action(), number, 0, 4, model_owned=True)
        self.assertEqual(len(session.metrics.stats()["consultation_effect_trace"]), 64)
        self.assertEqual(len(session.metrics._decisions), 128)
        session.metrics.reset()
        self.assertEqual(session.metrics.stats()["consultation_effect_trace"], [])


def fault_case(test, delay_s, scenario):
    """Real worker wall delay, artificial CPU backend; no model/GPU inference."""
    entered = threading.Event()
    class DelayedCPUBackend:
        def compile(self, request):
            entered.set()
            time.sleep(delay_s)
            return BackendOutput(_observe_plan(ttl=24))
    worker = AsyncCompilerWorker(DelayedCPUBackend(), accounting_mode="request_wall")
    test.addCleanup(worker.close, 2.)
    session = AuditSession()
    session.metrics._clock = time.perf_counter
    offered = replace(_request(0), request_id="consult", source_timestamp_s=0., consult_effect_audit=True)
    session.metrics.request(offered, True)
    test.assertTrue(worker.offer(offered))
    test.assertTrue(entered.wait(1.))
    if scenario == "scene_switch":
        runtime = installed(frame=0)
        test.assertTrue(is_release_proposal(runtime.tick(program_view(4, scene=2), 0).proposal))
    elif scenario == "receipt_loss":
        session.dispatch(action())
        session.observe(4, keys=("d",), steps=program())
        session.visual(4)
        session.observe(8)
        session.visual(8)
        test.assertEqual(session.metrics.stats()["verified_effect_count"], 0)
        test.assertEqual(session.metrics.stats()["effect_eligible_accepted_count"], 0)
    elif scenario == "camera_only":
        tracker = CameraCompensatedTracker(enabled=True)
        track_step(tracker, 0, anchor=False)
        moved = track_step(tracker, 4, pan=8, anchor=False)
        test.assertTrue(moved.camera.reliable)
        test.assertIsNone(moved.hero_anchor_id)
        session.start()
        session.finish(effect=False)
        test.assertEqual(session.metrics.stats()["verified_effect_count"], 0)
    elif scenario == "held_input":
        clock = [0.]
        runtime = installed(raw_program(max_wall_s=.1), frame=0, clock=lambda: clock[0])
        clock[0] = delay_s
        result = runtime.tick(program_view(0, fresh=False, inputs={"keys": ("d",), "buttons": ("left",)}), 0)
        test.assertEqual(result.reason, "timeout")
        test.assertTrue(is_release_proposal(result.proposal))
        test.assertFalse(runtime.active)
    else:
        raise AssertionError(scenario)
    test.assertTrue(worker.drain(delay_s + 2.))
    current = FrameStamp(1, 2 if scenario == "scene_switch" else 1, int(delay_s * 20))
    result = worker.poll_result(current)
    test.assertIsNotNone(result)
    test.assertGreaterEqual(result.total_ms, delay_s * 1000 - 5.)
    expected = "stale" if scenario == "scene_switch" else "expired" if delay_s >= 1.2 else "ready"
    test.assertEqual(result.status, expected)
    session.metrics.completion(result, current.frame)
    if scenario == "scene_switch":
        test.assertEqual(session.metrics.stats()["consultation_effect_trace"][0]["status"], "STALE_SCENE")
    elif expected == "expired":
        test.assertEqual(session.metrics.stats()["consultation_effect_trace"][0]["status"], "STALE_OBS")
    test._fault_measurement = {"delay_s": delay_s, "scenario": scenario,
                               "actual_worker_ms": result.total_ms, "reply_disposition": result.status,
                               "model_inference": False, "actual_input_execution": False}


class CausalFaultMatrixTests(unittest.TestCase):
    pass


for _delay in (.5, 1.5, 3., 6.):
    for _scenario in ("scene_switch", "receipt_loss", "camera_only", "held_input"):
        def _case(self, delay=_delay, scenario=_scenario):
            fault_case(self, delay, scenario)
        setattr(CausalFaultMatrixTests, f"test_fault_{_scenario}_{int(_delay * 1000):04d}ms", _case)


if __name__ == "__main__":
    unittest.main()
