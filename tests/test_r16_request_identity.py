"""C0 compiler identity and comparable accounting; no model or game fixtures."""
from __future__ import annotations

import json
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from src.game_compiler import compiler as compiler_module
from src.game_compiler.compiler import (
    MAX_SAME_FRAME_REQUESTS, AsyncCompilerWorker, BackendOutput, CompileResult,
)
from src.game_compiler.competition_orchestrator import CompetitionOrchestrator, OrchestratorConfig
from src.game_compiler.contracts import MAX_REQUEST_ID_CHARS, CompileRequest, FrameStamp


_PLAN = json.dumps({
    "schema_version": "ggc_dsl_v1", "ttl_frames": 24,
    "primary": {"option_id": "observe", "goal": "Observe current gameplay",
                "steps": [{"op": "call_skill", "skill_id": "observe"}],
                "postconditions": [{"fact": "gameplay_confirmed"}]},
})


def _request(identity="request", frame=4, *, episode=1, scene=1, **kwargs):
    return CompileRequest(identity, FrameStamp(episode, scene, frame), "", "", (64, 48),
                          {}, (), (), ("observe",), **kwargs)


class _Clock:
    def __init__(self):
        self.now = 100.0
        self.lock = threading.Lock()

    def __call__(self):
        with self.lock:
            return self.now

    def advance(self, seconds):
        with self.lock:
            self.now += seconds


class _Backend:
    def __init__(self, *, block_first=False, clock=None, wall=.5, gpu=.25,
                 source="cuda_event_span", raw=_PLAN, error=None, telemetry=None):
        self.requests = []
        self.entered, self.release = threading.Event(), threading.Event()
        if not block_first:
            self.release.set()
        self.clock, self.wall, self.gpu = clock, wall, gpu
        self.source, self.raw, self.error = source, raw, error
        self.telemetry = dict(telemetry or {})

    def compile(self, request):
        self.requests.append(request)
        self.entered.set()
        if len(self.requests) == 1 and not self.release.wait(3):
            raise RuntimeError("Test backend was not released")
        if self.clock is not None:
            self.clock.advance(self.wall)
        if self.error is not None:
            raise self.error
        return BackendOutput(self.raw, gpu_seconds=self.gpu,
                             telemetry={"gpu_time_source": self.source, **self.telemetry})


class _PausedWorker(AsyncCompilerWorker):
    """Hold requests in the real waiting slot so queue time is deterministic."""

    def __init__(self, *args, **kwargs):
        self.dequeue = threading.Event()
        super().__init__(*args, **kwargs)

    def _run(self):
        with self._condition:
            self._started = True
            self._condition.notify_all()
        self.dequeue.wait(3)
        super()._run()


def _orchestrator():
    result = CompetitionOrchestrator(OrchestratorConfig(exploit_refresh_budget=4,
        exploit_refresh_cooldown_s=0.0), clock=lambda: 0.0,
        rss_provider=lambda: 1.0, vram_provider=lambda: 1.0)
    result.on_new_game()
    return result


def _grant(orchestrator):
    plan = orchestrator.begin_step(4800, elapsed_s=240.0,
                                  stamp=FrameStamp(1, 1, 4800), stalled=True)
    orchestrator.end_step(0.0)
    return plan.compile_grant


class _WorkerFixture:
    def worker(self, backend, *, paused=False, **kwargs):
        worker = (_PausedWorker if paused else AsyncCompilerWorker)(backend, **kwargs)
        self.addCleanup(worker.close, 3)
        self.addCleanup(backend.release.set)
        if paused:
            self.addCleanup(worker.dequeue.set)
        return worker


class RequestIdentityTests(_WorkerFixture, unittest.TestCase):
    def test_default_contract_and_old_result_constructors_remain_compatible(self):
        request = _request()
        self.assertEqual(request.request_kind, "compile")
        result = CompileResult("legacy", request.stamp, "error", None, 0.0, 0.0, gpu_seconds=.3)
        self.assertEqual((result.request_kind, result.gpu_s, result.charged_seconds), ("compile", .3, None))
        for identity in ("", None, 1, False, b"id", "x" * (MAX_REQUEST_ID_CHARS + 1)):
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                replace(request, request_id=identity)
        for kind in ("", "program", "COMPILE", 1, None, []):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                replace(request, request_kind=kind)

    def test_reserved_kinds_do_not_execute_or_displace_compile(self):
        backend = _Backend(block_first=True)
        worker = self.worker(backend)
        request = _request("same-id")
        self.assertTrue(worker.offer(request))
        self.assertTrue(backend.entered.wait(1))
        for kind in ("coach", "actor"):
            self.assertFalse(worker.offer(replace(request, request_kind=kind)))
        self.assertFalse(worker.offer(None, compile_grant=SimpleNamespace()))
        backend.release.set()
        self.assertTrue(worker.drain(2))
        self.assertEqual(backend.requests, [request])
        result = worker.poll_result(request.stamp)
        self.assertEqual((result.request_id, result.request_kind, result.status), ("same-id", "compile", "ready"))
        self.assertEqual(worker.stats()["unsupported_request_kind"], 2)

    def test_same_frame_latest_pending_rejects_aba_and_wrong_consumer(self):
        backend = _Backend(block_first=True)
        worker = self.worker(backend)
        running, replaced, latest = (_request(name) for name in ("running", "replaced", "latest"))
        self.assertTrue(worker.offer(running))
        self.assertTrue(backend.entered.wait(1))
        self.assertTrue(worker.offer(replaced))
        self.assertTrue(worker.offer(latest))
        self.assertFalse(worker.offer(replaced))
        self.assertFalse(worker.offer(_request("older", frame=0)))
        backend.release.set()
        self.assertTrue(worker.drain(2))
        self.assertEqual(backend.requests, [running, latest])
        self.assertIsNone(worker.poll_result(latest.stamp, expected_request_id="running"))
        self.assertIsNone(worker.poll_result(latest.stamp, expected_request_kind="actor"))
        result = worker.poll_result(latest.stamp, expected_request_id="latest", expected_request_kind="compile")
        self.assertEqual(result.request_id, "latest")
        self.assertEqual(result.plan.issued_stamp, FrameStamp(1, 1, 4))
        self.assertEqual((result.telemetry["request_id"], result.telemetry["request_kind"]), ("latest", "compile"))
        self.assertFalse(worker.offer(latest))
        self.assertIsNone(worker.poll_result(latest.stamp))
        self.assertEqual(worker.stats()["replaced_pending"], 1)
        self.assertEqual(worker.stats()["superseded_results"], 1)
        self.assertEqual(worker.gpu_s, .5)

    def test_same_frame_identity_cap_never_evicts_an_accepted_id(self):
        backend = _Backend(block_first=True)
        worker = self.worker(backend)
        first = _request("id-0")
        self.assertTrue(worker.offer(first))
        self.assertTrue(backend.entered.wait(1))
        for index in range(1, MAX_SAME_FRAME_REQUESTS):
            self.assertTrue(worker.offer(_request(f"id-{index}")))
        self.assertFalse(worker.offer(_request("over-cap")))
        self.assertFalse(worker.offer(first))
        advanced = _request("id-0", frame=8)
        self.assertTrue(worker.offer(advanced))
        self.assertFalse(worker.offer(_request("new-but-old-frame")))
        backend.release.set()
        self.assertTrue(worker.drain(2))
        self.assertEqual(backend.requests, [first, advanced])
        self.assertEqual(worker.poll_result(advanced.stamp).stamp, advanced.stamp)
        self.assertEqual(worker.stats()["request_identity_backpressure"], 1)

    def test_same_id_after_epoch_invalidation_cannot_mount_the_old_work(self):
        backend = _Backend(block_first=True)
        worker = self.worker(backend)
        old = replace(_request("reused-id"), brief_description="old")
        current = replace(old, brief_description="current")
        self.assertTrue(worker.offer(old))
        self.assertTrue(backend.entered.wait(1))
        worker.invalidate_epoch(current.stamp)
        self.assertTrue(worker.offer(current))
        backend.release.set()
        self.assertTrue(worker.drain(2))
        self.assertEqual(backend.requests, [old, current])
        result = worker.poll_result(current.stamp, expected_request_id="reused-id")
        self.assertEqual(result.status, "ready")
        self.assertEqual(worker.stats()["stale_results"], 1)
        self.assertEqual(worker.gpu_s, .5)

    def test_completed_result_can_be_replaced_at_the_same_real_frame(self):
        backend = _Backend()
        worker = self.worker(backend)
        old, current = _request("old"), _request("current")
        self.assertTrue(worker.offer(old))
        self.assertTrue(worker.drain(2))
        self.assertTrue(worker.offer(current))
        self.assertTrue(worker.drain(2))
        self.assertIsNone(worker.poll_result(current.stamp, expected_request_id="old"))
        result = worker.poll_result(current.stamp, expected_request_id="current")
        self.assertEqual(result.stamp, old.stamp)
        self.assertEqual(worker.stats()["superseded_results"], 1)
        self.assertEqual(worker.gpu_s, .5)

    def test_matching_identity_does_not_override_scene_epoch_frame_or_ttl(self):
        for stamp, invalidated, status in (
            (FrameStamp(1, 2, 4), False, "stale"),
            (FrameStamp(2, 1, 4), False, "stale"),
            (FrameStamp(1, 1, 0), False, "stale"),
            (FrameStamp(1, 1, 28), False, "expired"),
            (FrameStamp(1, 1, 4), True, "stale"),
        ):
            with self.subTest(stamp=stamp, invalidated=invalidated):
                worker = self.worker(_Backend())
                request = _request()
                self.assertTrue(worker.offer(request))
                self.assertTrue(worker.drain(2))
                if invalidated:
                    worker.invalidate_epoch()
                result = worker.poll_result(stamp, expected_request_id=request.request_id,
                                            expected_request_kind="compile")
                self.assertEqual((result.request_id, result.request_kind, result.status),
                                 (request.request_id, "compile", status))
                self.assertIsNone(result.plan)
                self.assertIsNone(result.compiled_policy)

    def test_kind_metadata_does_not_admit_program_or_coach_outputs(self):
        for raw in ("def control(state): return 'left'", '{"schema_version":"coach_v1","advice":"left"}',
                    '{"schema_version":"actor_v1","keys":["left"]}'):
            with self.subTest(raw=raw):
                worker = self.worker(_Backend(raw=raw))
                request = _request()
                self.assertTrue(worker.offer(request))
                self.assertTrue(worker.drain(2))
                result = worker.poll_result(request.stamp)
                self.assertEqual(result.status, "invalid")
                self.assertEqual(result.request_kind, "compile")
                self.assertIsNone(result.plan)
                self.assertIsNone(result.compiled_policy)


class RequestAccountingTests(_WorkerFixture, unittest.TestCase):
    def test_fatal_contract_error_code_is_bounded_and_accounted_once(self):
        class ContractError(RuntimeError):
            error_code = "missing_completion_model" + "x" * 100

        clock = _Clock()
        with patch.object(compiler_module, "time", SimpleNamespace(perf_counter=clock)):
            worker = self.worker(_Backend(clock=clock, error=ContractError("identity missing")),
                                 accounting_mode="request_wall")
            request = _request()
            self.assertEqual(worker.stats()["fatal_contract_errors"], 0)
            self.assertTrue(worker.offer(request))
            self.assertTrue(worker.drain(2))
            result = worker.poll_result(request.stamp)
            self.assertEqual(result.status, "error")
            self.assertEqual(result.error_code, ContractError.error_code[:64])
            self.assertEqual(result.telemetry["fatal_contract_error"], result.error_code)
            self.assertEqual(worker.stats()["fatal_contract_errors"], 1)
            self.assertEqual(worker.gpu_s, .5)
            self.assertIsNone(worker.poll_result(request.stamp))
            worker.invalidate_epoch()
            self.assertEqual(worker.stats()["fatal_contract_errors"], 1)

    def test_valid_output_cannot_hide_a_superseded_or_unconsumed_identity_fault(self):
        class ContractError(RuntimeError):
            error_code = "completion_model_mismatch"

        class Backend(_Backend):
            def compile(self, request):
                self.requests.append(request)
                if request.request_id == "wrong-model":
                    self.entered.set()
                    if not self.release.wait(3):
                        raise RuntimeError("Test backend was not released")
                    raise ContractError("Completion model does not match the frozen server identity")
                return BackendOutput(_PLAN)

        for replace_while_running in (False, True):
            with self.subTest(replace_while_running=replace_while_running):
                backend = Backend()
                worker = self.worker(backend, accounting_mode="request_wall")
                valid = _request("valid")
                self.assertTrue(worker.offer(valid))
                self.assertTrue(worker.drain(2))
                self.assertEqual(worker.poll_result(valid.stamp).status, "ready")
                if replace_while_running:
                    backend.release.clear()
                wrong, latest = _request("wrong-model", frame=8), _request("latest", frame=8)
                self.assertTrue(worker.offer(wrong))
                self.assertTrue(backend.entered.wait(1))
                if not replace_while_running:
                    self.assertTrue(worker.drain(2))
                self.assertTrue(worker.offer(latest))
                backend.release.set()
                self.assertTrue(worker.drain(2))
                result = worker.poll_result(latest.stamp)
                self.assertEqual((result.request_id, result.status, result.error_code), ("latest", "ready", None))
                self.assertEqual(worker.stats()["fatal_contract_errors"], 1)
                self.assertEqual(worker.stats()["errors"], 1)
                self.assertIsNone(worker.poll_result(latest.stamp))
                self.assertEqual(worker.stats()["fatal_contract_errors"], 1)

    def test_backend_reported_default_retains_raw_and_typed_fallback_semantics(self):
        for source, expected_cost in (("cuda_event_span", .25), ("request_wall", 2.0)):
            with self.subTest(source=source):
                clock = _Clock()
                with patch.object(compiler_module, "time", SimpleNamespace(perf_counter=clock)):
                    worker = self.worker(_Backend(clock=clock, wall=2.0, source=source))
                    request = _request()
                    self.assertTrue(worker.offer(request))
                    self.assertTrue(worker.drain(2))
                    result = worker.poll_result(request.stamp)
                    self.assertEqual((result.gpu_seconds, result.gpu_s, worker.gpu_s), (.25, .25, .25))
                    self.assertEqual(worker.costs_for(1), {source: expected_cost})
                    self.assertEqual(result.telemetry["accounting_mode"], "backend_reported")

    def test_request_wall_compares_backends_and_excludes_queue_but_includes_validation(self):
        original_validate = compiler_module.parse_validate
        for source, raw_gpu in (("cuda_event_span", .25), ("server_inference_wall", 1.75)):
            with self.subTest(source=source):
                clock = _Clock()

                def validate(*args, **kwargs):
                    clock.advance(.5)
                    return original_validate(*args, **kwargs)

                with patch.object(compiler_module, "time", SimpleNamespace(perf_counter=clock)), \
                        patch.object(compiler_module, "parse_validate", side_effect=validate):
                    backend = _Backend(clock=clock, wall=2.0, gpu=raw_gpu, source=source)
                    worker = self.worker(backend, paused=True, accounting_mode="request_wall")
                    request = _request()
                    grant = SimpleNamespace(grant_id="wall-grant", stamp=request.stamp, expires_at_frame=8)
                    self.assertTrue(worker.offer(request, compile_grant=grant))
                    clock.advance(9.0)
                    worker.dequeue.set()
                    self.assertTrue(worker.drain(2))
                    result = worker.poll_result(request.stamp)
                    self.assertEqual(result.queue_ms, 9000.0)
                    self.assertEqual(result.latency_ms, 2500.0)
                    self.assertEqual(result.telemetry["validate_ms"], 500.0)
                    self.assertEqual(result.gpu_seconds, raw_gpu)
                    self.assertEqual((result.charged_seconds, result.gpu_s, worker.gpu_s), (2.5, 2.5, 2.5))
                    self.assertEqual(worker.gpu_seconds_for(1), 2.5)
                    self.assertEqual(worker.costs_for(1), {"request_wall": 2.5})
                    self.assertEqual(worker.estimate_cost(), (2.5, "request_wall"))
                    self.assertEqual(result.telemetry["gpu_time_source"], source)
                    self.assertEqual(result.telemetry["backend_reported_gpu_seconds"], raw_gpu)
                    terminal = [event for event in worker.poll_events() if event["event"] == "completed"]
                    self.assertEqual(len(terminal), 1)
                    self.assertEqual(terminal[0]["request_kind"], "compile")
                    self.assertEqual(terminal[0]["charged_inference_s"], 2.5)
                    self.assertEqual(terminal[0]["measurement_kind"], "request_wall")
                    self.assertIsNone(worker.poll_result(request.stamp))
                    self.assertEqual(worker.gpu_s, 2.5)

    def test_replaced_unstarted_request_does_not_spend_wall_budget(self):
        clock = _Clock()
        with patch.object(compiler_module, "time", SimpleNamespace(perf_counter=clock)):
            backend = _Backend(clock=clock, wall=.75, block_first=True)
            worker = self.worker(backend, accounting_mode="request_wall")
            first, replaced, latest = (_request(name) for name in ("first", "replaced", "latest"))
            self.assertTrue(worker.offer(first))
            self.assertTrue(backend.entered.wait(1))
            self.assertTrue(worker.offer(replaced))
            self.assertTrue(worker.offer(latest))
            backend.release.set()
            self.assertTrue(worker.drain(2))
            self.assertEqual(backend.requests, [first, latest])
            result = worker.poll_result(latest.stamp)
            self.assertEqual(result.queue_ms, 750.0)
            self.assertEqual(result.charged_seconds, .75)
            self.assertEqual(worker.gpu_s, 1.5)
            self.assertEqual(worker.costs_for(1), {"request_wall": 1.5})

    def test_invalid_and_failed_outputs_charge_once_even_without_gpu_measurement(self):
        for raw, error, candidate_gpu, status, raw_gpu in (
            ("invalid", None, .25, "invalid", .25),
            (_PLAN, RuntimeError("backend failed"), .25, "error", 0.0),
            (_PLAN, None, float("nan"), "error", 0.0),
            (_PLAN, None, -1.0, "error", 0.0),
        ):
            with self.subTest(status=status, candidate_gpu=candidate_gpu):
                clock = _Clock()
                with patch.object(compiler_module, "time", SimpleNamespace(perf_counter=clock)):
                    worker = self.worker(_Backend(clock=clock, wall=.75, raw=raw, error=error, gpu=candidate_gpu),
                                         accounting_mode="request_wall")
                    request = _request()
                    grant = SimpleNamespace(grant_id="failed-grant", stamp=request.stamp, expires_at_frame=8)
                    self.assertTrue(worker.offer(request, compile_grant=grant))
                    self.assertTrue(worker.drain(2))
                    result = worker.poll_result(request.stamp)
                    self.assertEqual(result.status, status)
                    self.assertEqual(result.gpu_seconds, raw_gpu)
                    self.assertEqual((result.gpu_s, worker.gpu_s), (.75, .75))
                    self.assertEqual(worker.costs_for(1), {"request_wall": .75})
                    events = worker.poll_events()
                    self.assertEqual([event["event"] for event in events], ["accepted", "started", "failed"])
                    self.assertEqual(events[-1]["charged_inference_s"], .75)
                    self.assertIsNone(worker.poll_result(request.stamp))
                    self.assertEqual(worker.poll_events(), ())
                    self.assertEqual(worker.gpu_s, .75)

    def test_stale_work_settles_its_source_game_once_without_spending_next_game_budget(self):
        clock = _Clock()
        with patch.object(compiler_module, "time", SimpleNamespace(perf_counter=clock)):
            backend = _Backend(clock=clock, wall=.75, block_first=True)
            worker = self.worker(backend, accounting_mode="request_wall")
            orchestrator = _orchestrator()
            orchestrator.bind_compile_worker(worker)
            grant = _grant(orchestrator)
            old = _request("same-id", frame=grant.stamp.frame)
            self.assertTrue(worker.offer(old, compile_grant=grant))
            self.assertTrue(backend.entered.wait(1))
            orchestrator._drain_compile_events()
            current = _request("same-id", frame=0, episode=2)
            worker.invalidate_epoch(current.stamp)
            orchestrator.on_new_game()
            self.assertTrue(worker.offer(current))
            backend.release.set()
            self.assertTrue(worker.drain(2))
            result = worker.poll_result(current.stamp, expected_request_id="same-id")
            self.assertEqual(result.stamp, current.stamp)
            self.assertEqual(worker.gpu_s, 1.5)
            self.assertEqual(worker.gpu_seconds_for(2), .75)
            self.assertEqual(worker.costs_for(1), {"request_wall": .75})
            self.assertEqual(worker.costs_for(2), {"request_wall": .75})
            for _ in range(2):
                summary = orchestrator.summary()["policy_coverage"]
                self.assertEqual(summary["settlements"], 1)
                self.assertEqual(summary["charged_inference_s_by_kind"], {})
                self.assertEqual(summary["all_games_charged_by_kind"], {"request_wall": .75})
                self.assertEqual(summary["compile_grants"][0]["terminal"], "expired")

    def test_kind_mismatch_cannot_reserve_refund_or_settle_another_request(self):
        orchestrator = _orchestrator()
        grant = _grant(orchestrator)
        before = orchestrator.coverage_snapshot()
        self.assertFalse(orchestrator.note_compile_event(grant.grant_id, "id", "accepted", request_kind="actor"))
        self.assertEqual(orchestrator.coverage_snapshot(), before)
        self.assertTrue(orchestrator.note_compile_event(grant.grant_id, "id", "accepted"))
        self.assertTrue(orchestrator.note_compile_event(grant.grant_id, "id", "started"))
        before = orchestrator.coverage_snapshot()
        for kind in ("coach", "actor", "unknown", None):
            self.assertFalse(orchestrator.note_compile_event(grant.grant_id, "id", "completed",
                request_kind=kind, charged_inference_s=7.0, measurement_kind="request_wall"))
            self.assertEqual(orchestrator.coverage_snapshot(), before)
        self.assertTrue(orchestrator.note_compile_event(grant.grant_id, "id", "completed",
            request_kind="compile", charged_inference_s=.75, measurement_kind="request_wall"))
        before = orchestrator.coverage_snapshot()
        self.assertFalse(orchestrator.note_compile_event(grant.grant_id, "id", "consumed", request_kind="coach"))
        self.assertEqual(orchestrator.coverage_snapshot(), before)
        self.assertTrue(orchestrator.note_compile_event(grant.grant_id, "id", "consumed"))
        self.assertEqual(orchestrator.coverage_snapshot()["all_games_charged_by_kind"], {"request_wall": .75})

    def test_backend_cannot_spoof_result_identity_or_selected_accounting(self):
        clock = _Clock()
        with patch.object(compiler_module, "time", SimpleNamespace(perf_counter=clock)):
            worker = self.worker(_Backend(clock=clock, telemetry={
                "request_id": "other", "request_kind": "coach", "accounting_mode": "other",
                "charged_inference_s": 999, "cost_kind": "cuda_event_span", "budget_charge_s": 999,
            }), accounting_mode="request_wall")
            request = _request("real-id")
            self.assertTrue(worker.offer(request))
            self.assertTrue(worker.drain(2))
            result = worker.poll_result(request.stamp)
            self.assertEqual((result.telemetry["request_id"], result.telemetry["request_kind"]), ("real-id", "compile"))
            self.assertEqual(result.telemetry["accounting_mode"], "request_wall")
            self.assertEqual(result.telemetry["cost_kind"], "request_wall")
            self.assertEqual(result.telemetry["charged_inference_s"], .5)
            self.assertEqual(result.telemetry["budget_charge_s"], .5)

    def test_unknown_accounting_mode_is_rejected_before_starting_a_worker(self):
        for mode in ("gpu", "wall", None):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                AsyncCompilerWorker(_Backend(), accounting_mode=mode)


if __name__ == "__main__":
    unittest.main()
