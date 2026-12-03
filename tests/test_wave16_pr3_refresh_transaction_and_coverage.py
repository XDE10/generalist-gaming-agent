"""Wave 16 PR-3: causal compile transactions and executable policy coverage.

The backend is deterministic CPU code. Tests retain the real controller,
router, worker thread, ledger, shield and orchestrator. Official Chimera/GGA
protocol coverage remains in test_wave15_chimera_exploit_refresh.py.
"""
from __future__ import annotations

import json
import math
import threading
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from src.action_ledger import ActionLedger
from src.chimera_agent import ChimeraAgent
from src.game_compiler.compiler import (
    AsyncCompilerWorker, BackendOutput, CompiledPolicyArtifact, SemanticRoleBinding,
)
from src.game_compiler.competition_orchestrator import (
    CompileGrant, CompetitionOrchestrator, OrchestratorConfig, PolicyAvailability,
)
from src.game_compiler.contracts import ActionProposal, CompileRequest, FrameStamp, FrameView, TargetHandle, TriState
from src.game_compiler.controller import CompilerController
from src.game_compiler.evidence import evidence_record
from src.game_compiler.evidence_extractor import EvidenceSnapshot
from src.game_compiler.policy_engine import validate_policy_spec
from src.game_compiler.progress import ProgressEvent
from src.game_compiler.router import UUBRRouter
from src.game_compiler.skills import SKILL_CATALOG
from src.neural_virtual_mod import TrackedEntity, VirtualModState


_POLICY = json.dumps({
    "schema_version": "ggc_policy_v2", "ttl_frames": 600, "model_class": "incremental",
    "weights": {"survive": 1.0, "reward": .9, "progress": .5, "explore": .4},
    "params": {"ttc_horizon_frames": 8, "dodge_margin_px": 16.0, "bfs_horizon": 8,
               "bfs_budget_us": 1200, "roi_min_samples": 2, "stall_frames": 120},
    "rules": [{"id": "primary", "when": {"fact": "gameplay_confirmed", "op": "eq", "value": "TRUE"},
               "action_kind": "fire_primary"}],
})


def _spec():
    spec, errors = validate_policy_spec(_POLICY)
    assert spec is not None, errors
    return spec


def _orchestrator(*, budget=4, cooldown=0.0):
    result = CompetitionOrchestrator(OrchestratorConfig(exploit_refresh_budget=budget,
        exploit_refresh_cooldown_s=cooldown), clock=lambda: 0.0, rss_provider=lambda: 1.0,
        vram_provider=lambda: 1.0)
    result.on_new_game()
    return result


def _plan(orchestrator, frame=4800, reason="stalled", epoch=1, scene=1):
    plan = orchestrator.begin_step(frame, elapsed_s=frame / 20.0,
                                  stamp=FrameStamp(epoch, scene, frame), **{reason: True})
    orchestrator.end_step(0.0)
    return plan


def _request(stamp, identity=None):
    return CompileRequest(identity or f"{stamp.episode_epoch}:{stamp.scene_epoch}:{stamp.frame}", stamp,
                          "", "", (96, 72), {}, (), (), SKILL_CATALOG)


def _view(stamp, targets=()):
    return FrameView(stamp, (96, 72), frozenset({"keyboard"}), tuple(targets),
                     {"gameplay_confirmed": TriState.TRUE, "hazard_imminent": TriState.FALSE,
                      "scene_changed": TriState.FALSE}, {}, {})


def _receipt(source, decision, *, ok=True, matched=True):
    return {"matched": matched, "ok": ok, "dropped": False, "target_frame": source + 1,
            "source_frame": source, "matched_decision_id": decision, "matched_tool": "sequence"}


class _Backend:
    is_vlm = True

    def __init__(self, *, block=False, error=None, kind="cuda_event_span", cost=.05):
        self.entered, self.release = threading.Event(), threading.Event()
        if not block:
            self.release.set()
        self.error, self.kind, self.cost, self.requests = error, kind, cost, []

    def compile(self, request):
        self.requests.append(request)
        self.entered.set()
        if not self.release.wait(2.0):
            raise TimeoutError("CPU fixture was not released")
        if self.error:
            raise self.error
        return BackendOutput(_POLICY, gpu_seconds=self.cost, telemetry={"gpu_time_source": self.kind})


class GrantTransactionTests(unittest.TestCase):
    def test_reservation_acceptance_start_and_idempotent_settlement(self):
        orchestrator = _orchestrator(budget=2)
        plan = _plan(orchestrator)
        grant = plan.compile_grant
        self.assertIsNotNone(grant)
        self.assertEqual((orchestrator.exploit_refresh_count, plan.exploit_refresh_remaining), (0, 2))
        self.assertTrue(orchestrator.note_compile_event(grant.grant_id, "request", "offered"))
        self.assertTrue(orchestrator.note_compile_event(grant.grant_id, "request", "accepted"))
        self.assertFalse(orchestrator.note_compile_event(grant.grant_id, "request", "accepted"))
        self.assertFalse(orchestrator.note_compile_event(grant.grant_id, "other", "started"))
        self.assertTrue(orchestrator.note_compile_event(grant.grant_id, "request", "started"))
        self.assertEqual(orchestrator.exploit_refresh_count, 1)
        self.assertFalse(orchestrator.note_compile_event(grant.grant_id, None, "rejected"))
        self.assertTrue(orchestrator.note_compile_event(grant.grant_id, "request", "completed",
                                                       charged_inference_s=1.2, measurement_kind="cuda_event_span"))
        self.assertFalse(orchestrator.note_compile_event(grant.grant_id, "request", "completed",
                                                        charged_inference_s=99, measurement_kind="cuda_event_span"))
        self.assertTrue(orchestrator.note_compile_event(grant.grant_id, "request", "consumed"))
        summary = orchestrator.coverage_snapshot()
        self.assertEqual(summary["settlements"], 1)
        self.assertEqual(summary["charged_inference_s_by_kind"], {"cuda_event_span": 1.2})

    def test_rejected_or_unstarted_superseded_grant_refunds_reserved_slot(self):
        for event in ("rejected", "superseded", "cancelled", "expired"):
            with self.subTest(event=event):
                orchestrator = _orchestrator(budget=1, cooldown=20)
                grant = _plan(orchestrator).compile_grant
                orchestrator.note_compile_event(grant.grant_id, "q", "accepted")
                self.assertEqual(orchestrator.exploit_refresh_count, 1)
                orchestrator.note_compile_event(grant.grant_id, "q", event)
                snapshot = orchestrator.coverage_snapshot()
                self.assertEqual((snapshot["exploit_refresh_remaining"], snapshot["settlements"]), (1, 0))
                self.assertEqual(snapshot["charged_inference_s_by_kind"], {})
                self.assertIsNotNone(_plan(orchestrator, 4804).compile_grant)

    def test_invalid_or_unknown_terminal_charge_cannot_half_settle_or_release_debt(self):
        orchestrator = _orchestrator()
        grant = _plan(orchestrator).compile_grant
        orchestrator.note_compile_event(grant.grant_id, "r", "accepted")
        orchestrator.note_compile_event(grant.grant_id, "r", "started")
        for cost, kind in ((None, None), (math.nan, "request_wall"), (-1, "request_wall"), (1, "mixed_gpu")):
            with self.subTest(cost=cost, kind=kind), self.assertRaises(ValueError):
                orchestrator.note_compile_event(grant.grant_id, "r", "failed", charged_inference_s=cost,
                                               measurement_kind=kind)
            row = orchestrator.coverage_snapshot()["compile_grants"][0]
            self.assertIsNone(row["terminal"])
            self.assertFalse(row["settled"])
            self.assertIsNone(_plan(orchestrator, 4804).compile_grant)
        orchestrator.note_compile_event(grant.grant_id, "r", "failed", charged_inference_s=2,
                                       measurement_kind="request_wall")
        self.assertEqual(orchestrator.coverage_snapshot()["settlements"], 1)

    def test_started_failure_timeout_cancellation_scene_expiry_settle_once_in_original_game(self):
        for terminal in ("failed", "timed_out", "cancelled", "expired", "superseded"):
            with self.subTest(terminal=terminal):
                orchestrator = _orchestrator()
                grant = _plan(orchestrator).compile_grant
                orchestrator.note_compile_event(grant.grant_id, "r", "accepted")
                orchestrator.note_compile_event(grant.grant_id, "r", "started")
                orchestrator.on_new_game()
                orchestrator.note_compile_event(grant.grant_id, "r", terminal, charged_inference_s=.7,
                                               measurement_kind="server_inference_wall")
                self.assertFalse(orchestrator.note_compile_event(grant.grant_id, "r", terminal,
                    charged_inference_s=.7, measurement_kind="server_inference_wall"))
                summary = orchestrator.coverage_snapshot()
                self.assertEqual(summary["charged_inference_s_by_kind"], {})
                self.assertEqual(summary["all_games_charged_by_kind"], {"server_inference_wall": .7})
                self.assertEqual(summary["settlements"], 1)
                self.assertEqual(summary["exploit_refresh_remaining"], 4)
        orchestrator = _orchestrator()
        old = _plan(orchestrator).compile_grant
        orchestrator.on_new_game()
        self.assertEqual(orchestrator.coverage_snapshot()["compile_grants"][0]["terminal"], "cancelled")
        self.assertFalse(orchestrator.note_compile_event(old.grant_id, "late", "accepted"))

    def test_router_valid_grant_idempotency_scene_and_typed_budget(self):
        stamp = FrameStamp(1, 1, 4800)
        grant = CompileGrant("grant", stamp, "harmed", 1, "server_inference_wall", 4804)
        router = UUBRRouter(cooldown_frames=0)
        kwargs = dict(has_valid_macro=True, compile_grant=grant, estimated_next_gpu_s=1,
                      exploit_refresh_remaining=1, measured_cost_by_kind={"server_inference_wall": .5},
                      cost_kind="server_inference_wall")
        route = router.route(_view(stamp), (), **kwargs)
        self.assertEqual(route.mode, "REQUEST_COMPILE")
        self.assertTrue(router.mark_dispatched(stamp.frame, grant_id=grant.grant_id))
        router.mark_finished(stamp, stamp, .5)
        self.assertEqual(router.route(_view(stamp), (), **kwargs).rejection_reason, "duplicate_grant")
        router.reset()
        missing = {**kwargs, "estimated_next_gpu_s": None}
        self.assertEqual(router.route(_view(stamp), (), **missing).rejection_reason, "missing_estimate")
        router.reset()
        wrong = router.route(_view(replace(stamp, scene_epoch=2)), (), **kwargs)
        self.assertEqual(wrong.rejection_reason, "invalid_grant")
        router.reset()
        kwargs["measured_cost_by_kind"] = {"server_inference_wall": 5.5, "request_wall": .2}
        self.assertEqual(router.route(_view(stamp), (), **kwargs).rejection_reason, "budget_exhausted")
        self.assertEqual(router.cost_by_kind, {"server_inference_wall": 5.5, "request_wall": .2})
        router.reset()
        view = _view(stamp)
        view = replace(view, facts={**view.facts, "hazard_imminent": TriState.TRUE})
        self.assertEqual(router.route(view, (), **kwargs).mode, "REACTIVE")


class WorkerLifecycleTests(unittest.TestCase):
    def worker(self, backend):
        worker = AsyncCompilerWorker(backend)
        self.addCleanup(worker.close, 2)
        self.addCleanup(backend.release.set)
        return worker

    def test_real_started_late_failure_is_charged_to_old_game_not_new_game(self):
        backend = _Backend(block=True, error=RuntimeError("backend failure"))
        worker = self.worker(backend)
        orchestrator = _orchestrator()
        orchestrator.bind_compile_worker(worker)
        grant = _plan(orchestrator).compile_grant
        self.assertTrue(worker.offer(_request(grant.stamp), compile_grant=grant))
        self.assertTrue(backend.entered.wait(1))
        orchestrator._drain_compile_events()
        worker.invalidate_epoch(FrameStamp(2, 1, 0))
        orchestrator.on_new_game()
        backend.release.set()
        self.assertTrue(worker.drain(2))
        snapshot = orchestrator.summary()["policy_coverage"]
        self.assertEqual(snapshot["settlements"], 1)
        self.assertEqual(snapshot["charged_inference_s_by_kind"], {})
        self.assertGreater(snapshot["all_games_charged_by_kind"]["request_wall"], 0)
        self.assertEqual(snapshot["compile_grants"][0]["terminal"], "expired")
        self.assertGreater(worker.costs_for(1)["request_wall"], 0)
        self.assertEqual(worker.costs_for(2), {})

    def test_real_worker_busy_rejects_without_charge_and_results_can_expire_after_completion(self):
        backend = _Backend(block=True)
        worker = self.worker(backend)
        self.assertTrue(worker.offer(_request(FrameStamp(1, 1, 4700))))
        self.assertTrue(backend.entered.wait(1))
        orchestrator = _orchestrator()
        orchestrator.bind_compile_worker(worker)
        grant = _plan(orchestrator).compile_grant
        self.assertFalse(worker.offer(_request(grant.stamp), compile_grant=grant))
        orchestrator.note_compile_event(grant.grant_id, None, "rejected", reason="busy")
        self.assertEqual(orchestrator.exploit_refresh_count, 0)
        backend.release.set()
        self.assertTrue(worker.drain(1))
        worker.poll_result(FrameStamp(1, 1, 4804))
        next_grant = _plan(orchestrator, 4804).compile_grant
        self.assertTrue(worker.offer(_request(next_grant.stamp), compile_grant=next_grant))
        self.assertTrue(worker.drain(1))
        orchestrator._drain_compile_events()
        self.assertEqual(orchestrator.coverage_snapshot()["settlements"], 1)
        result = worker.poll_result(replace(next_grant.stamp, frame=next_grant.stamp.frame + 600))
        self.assertEqual(result.status, "expired")
        snapshot = orchestrator.summary()["policy_coverage"]
        self.assertEqual(snapshot["settlements"], 1)
        self.assertEqual(snapshot["compile_grants"][-1]["result_disposition"], "expired")
        self.assertFalse(orchestrator.note_compile_event(next_grant.grant_id, result.request_id, "consumed"))

    def test_unstarted_replacement_emits_refund_and_completed_close_emits_cancelled(self):
        class PausedBeforeDequeue(AsyncCompilerWorker):
            def __init__(self, backend):
                self.dequeue = threading.Event()
                super().__init__(backend)

            def _run(self):
                with self._condition:
                    self._started = True
                    self._condition.notify_all()
                self.dequeue.wait(2)
                super()._run()

        backend = _Backend()
        worker = PausedBeforeDequeue(backend)
        self.addCleanup(worker.close, 2)
        self.addCleanup(worker.dequeue.set)
        orchestrator = _orchestrator(budget=1)
        orchestrator.bind_compile_worker(worker)
        grant = _plan(orchestrator).compile_grant
        self.assertTrue(worker.offer(_request(grant.stamp), compile_grant=grant))
        self.assertTrue(worker.offer(_request(replace(grant.stamp, frame=4804))))
        snapshot = orchestrator.summary()["policy_coverage"]
        self.assertEqual(snapshot["exploit_refresh_remaining"], 1)
        self.assertEqual(snapshot["compile_grants"][0]["terminal"], "superseded")
        self.assertFalse(snapshot["compile_grants"][0]["started"])
        worker.dequeue.set()
        self.assertTrue(worker.drain(1))
        worker.poll_result(FrameStamp(1, 1, 4804))
        grant = _plan(orchestrator, 4808).compile_grant
        self.assertTrue(worker.offer(_request(grant.stamp), compile_grant=grant))
        self.assertTrue(worker.drain(1))
        self.assertTrue(worker.close(1))
        snapshot = orchestrator.summary()["policy_coverage"]
        self.assertEqual(snapshot["settlements"], 1)
        self.assertEqual(snapshot["compile_grants"][-1]["result_disposition"], "cancelled")

    def test_completed_result_superseded_before_poll_does_not_disappear_or_charge_twice(self):
        backend = _Backend()
        worker = self.worker(backend)
        orchestrator = _orchestrator()
        orchestrator.bind_compile_worker(worker)
        grant = _plan(orchestrator).compile_grant
        worker.offer(_request(grant.stamp), compile_grant=grant)
        self.assertTrue(worker.drain(1))
        worker.offer(_request(replace(grant.stamp, frame=4804)))
        self.assertTrue(worker.drain(1))
        snapshot = orchestrator.summary()["policy_coverage"]
        self.assertEqual(snapshot["settlements"], 1)
        self.assertEqual(snapshot["compile_grants"][0]["result_disposition"], "superseded")

    def test_bounded_many_episode_audit_and_nonblocking_stats_during_completion(self):
        backend = _Backend()
        worker = self.worker(backend)
        orchestrator = _orchestrator()
        orchestrator.bind_compile_worker(worker)
        for episode in range(1, 81):
            orchestrator.on_new_game()
            grant = _plan(orchestrator, epoch=episode).compile_grant
            self.assertTrue(worker.offer(_request(grant.stamp), compile_grant=grant))
            # Exercise snapshots while the actual background writer runs.
            for _ in range(10):
                json.dumps(worker.stats())
            self.assertTrue(worker.drain(1))
            worker.poll_result(grant.stamp)
            orchestrator._drain_compile_events()
        snapshot = orchestrator.coverage_snapshot()
        self.assertEqual(snapshot["settlements"], 80)
        self.assertLessEqual(len(snapshot["compile_grants"]), 65)
        self.assertLessEqual(len(worker.stats()["cost_by_episode"]), 64)
        self.assertEqual(worker.stats()["queued_compile_events"], 0)


class LiveControllerAndCoverageTests(unittest.TestCase):
    def controller(self, backend=None, **options):
        backend = backend or _Backend()
        controller = CompilerController(backend, v11_perception=False, compile_cooldown_frames=0, **options)
        self.addCleanup(controller.close)
        self.addCleanup(backend.release.set)
        return controller

    @staticmethod
    def _tick(controller, ledger, frame, **kwargs):
        obs = SimpleNamespace(frame=frame, elapsed_s=frame / 20, image=b"controller CPU image fixture",
                              info={"width": 96, "height": 72, "grid_frames": 4, "fps": 20,
                                    "controls": "Arrow keys move. Space fires."},
                              held={"keys": [], "buttons": [], "pointer": None}, last_action={}, program=[])
        ledger.on_observation(obs)
        state = VirtualModState(frame, frame / 20, 96, 72, "TRACKING", 0, 0, 0,
            [TrackedEntity(1, .5, .5, 0, 0, .04, .05, .002, (0, 0, 0), age=4)], 1, [],
            .02, False, False, False, .95, 0, 0, picture_frame=frame, scene_hash="layout")
        bootstrap = SimpleNamespace(menu_generation=0, active=False, bootstrap_uncertain=False)
        return (obs, ledger, state, None, bootstrap, None), kwargs

    @staticmethod
    def _controls(stamp, *_args, **_kwargs):
        witness = evidence_record("verified_controls", stamp, {"key": "Space"}, confidence=.9, provenance=("receipt",))
        envelope = evidence_record("verified_controls", stamp, {"controls": {"action_btn": witness}},
                                   confidence=.9, provenance=("receipt",))
        return EvidenceSnapshot(inputs={"verified_controls": envelope})

    def test_valid_policy_stalled_and_harmed_really_offer_and_start_without_removing_old_policy(self):
        for reason in ("stalled", "harmed"):
            with self.subTest(reason=reason), patch.dict("os.environ", {"GGC_DISABLE_CPG": "0"}):
                backend = _Backend(block=True)
                controller = self.controller(backend)
                ledger = ActionLedger()
                with patch.object(controller.builder.evidence, "extract", side_effect=self._controls):
                    controller.router.max_consults_per_episode = controller.router.normal_consult_limit = 0
                    args, _ = self._tick(controller, ledger, 4796)
                    controller.tick(*args, can_control=True)
                    controller.router.max_consults_per_episode, controller.router.normal_consult_limit = 16, 12
                    source = controller._last_stamp
                    artifact = CompiledPolicyArtifact(_spec(), source)
                    controller._mount_vlm_policy(artifact)
                    orchestrator = _orchestrator()
                    orchestrator.bind_compile_worker(controller.worker)
                    plan = _plan(orchestrator, reason=reason, epoch=source.episode_epoch, scene=source.scene_epoch)
                    # Execute the real Chimera budget wrapper without substituting
                    # its controller or worker. No official Action type is faked.
                    host = object.__new__(ChimeraAgent)
                    host._compiler, host._orchestrator = controller, orchestrator
                    args, _ = self._tick(controller, ledger, 4800)
                    offered = []
                    original = controller._step_cpg_policy
                    def capture(*args):
                        result = original(*args)
                        offered.append(result)
                        return result
                    with patch.object(controller, "_step_cpg_policy", side_effect=capture):
                        proposal = host._tick_compiler_with_budget(plan, *args, can_control=True)
                    self.assertTrue(backend.entered.wait(1))
                    self.assertIs(controller._vlm_policy, artifact)
                    self.assertIsNotNone(proposal)
                    self.assertTrue(offered[-1].evidence.startswith("cpg:vlm_policy_v2:"))
                    # With official gga absent, the real lease validator may
                    # safely return skip. This does not fake a protocol pass.
                    self.assertIn(proposal.tool, {"skip", "sequence"})
                    self.assertEqual(backend.requests[0].stamp.frame, 4800)
                    snapshot = orchestrator.summary()["policy_coverage"]
                    self.assertEqual(snapshot["exploit_refresh_count"], 1)
                    self.assertIn("started", snapshot["compile_grants"][0]["events"])
                    backend.release.set()
                    self.assertTrue(controller.worker.drain(1))
                    self.assertEqual(orchestrator.summary()["policy_coverage"]["settlements"], 1)

    def test_compile_offer_requires_valid_structured_source_but_accepts_current_static_pixels(self):
        for case in ("source_not_advanced", "wrong_picture_stamp", "current_static"):
            with self.subTest(case=case):
                backend = _Backend()
                controller = self.controller(backend)
                ledger = ActionLedger()
                original = controller.builder.build
                def build_with_freshness(*args, **kwargs):
                    view = original(*args, **kwargs)
                    frame = view.stamp.frame
                    freshness = {"source_advanced": case != "source_not_advanced",
                                 "decision_pixels_changed": False, "tail_subframes_static": True,
                                 "picture_source_frame": frame - 4 if case == "wrong_picture_stamp" else frame,
                                 "picture_matches_observation": case != "wrong_picture_stamp",
                                 "observed_frame": frame, "track_measurement_frame": frame}
                    return replace(view, input_state={**view.input_state, "observation_freshness": freshness})
                args, _ = self._tick(controller, ledger, 4)
                with patch.object(controller.builder, "build", side_effect=build_with_freshness):
                    controller.tick(*args, can_control=True)
                self.assertEqual(controller.worker.stats()["accepted"], int(case == "current_static"))
                self.assertEqual(controller.router.consult_count, int(case == "current_static"))
                if case == "current_static":
                    self.assertTrue(backend.entered.wait(1))
                    self.assertTrue(controller.worker.drain(1))
                    self.assertEqual(len(backend.requests), 1)
                else:
                    self.assertEqual(backend.requests, [])

    def test_cpg_receipt_bound_stall_ignores_wait_release_rejection_and_wrong_receipt(self):
        for mode in ("accepted", "rejected", "wrong_receipt", "wait", "release_only", "shadow"):
            with self.subTest(mode=mode):
                controller = self.controller()
                for index in range(3):
                    frame, decision = index * 100, index + 1
                    stamp = FrameStamp(1, 1, frame)
                    controller._last_stamp = stamp
                    controller.progress.observe(_view(stamp), {})
                    if mode == "wait":
                        proposal = ActionProposal("skip", {}, 1, "cpg:incremental:wait", "incremental")
                    else:
                        keys = [] if mode == "release_only" else ["Space"]
                        proposal = ActionProposal("sequence", {"steps": [{"keys": keys, "duration_frames": 1}]},
                                                  1, "cpg:incremental:fire", "incremental")
                    action = SimpleNamespace(tool=proposal.tool, params=proposal.action_params(),
                                             meta={"reason": proposal.evidence})
                    controller.record_action(proposal, action, decision, shadow=mode == "shadow")
                    events = controller.progress.observe(_view(replace(stamp, frame=frame + 4)),
                        _receipt(frame, decision if mode != "wrong_receipt" else 999,
                                 ok=mode != "rejected", matched=True))
                    controller.bandit.observe(events, frame + 4)
                    controller.bandit.observe((), frame + 80)
                self.assertEqual(controller.bandit.stalled, mode == "accepted")

    def test_source_expiry_coverage_stops_at_30_not_mount_plus_30(self):
        orchestrator = _orchestrator()
        availability = PolicyAvailability(FrameStamp(1, 1, 0), 600, True, True, FrameStamp(1, 1, 120), 1)
        orchestrator.note_policy_availability(availability, at_s=6.0)
        self.assertEqual(orchestrator.coverage_snapshot()["policy_valid_until_s"], 30.0)
        orchestrator.begin_step(800, elapsed_s=40.0)
        orchestrator.end_step(0)
        snapshot = orchestrator.coverage_snapshot()
        self.assertEqual(snapshot["covered_s"], 24.0)
        self.assertAlmostEqual(snapshot["effective_policy_coverage"], .6)

    def test_all_roles_lost_missing_dispatch_and_cross_epoch_are_not_executable(self):
        controller = self.controller()
        stamp = FrameStamp(1, 1, 120)
        target = TargetHandle("hero", "hero", "hero", .5, .5, .1, .1, .9, 700, 1, 1, source_frame=120)
        binding = SemanticRoleBinding("hero", "hero", 1, 1, 0, 600, .9, "hero")
        controller._vlm_policy = CompiledPolicyArtifact(_spec(), FrameStamp(1, 1, 0), {"hero": binding})
        controller._turn_counts["vlm_policy_v2_mounted"] = 1
        controller._last_stamp = stamp
        controller._policy_availability_view = _view(stamp, (target,))
        controller._policy_executable_stamp = stamp
        self.assertTrue(controller.active_vlm_policy_mount(20).available)
        controller._policy_availability_view = _view(stamp)
        unavailable = controller.active_vlm_policy_mount(20)
        self.assertFalse(unavailable.roles_resolved)
        self.assertFalse(unavailable.executable)
        self.assertFalse(unavailable.available)
        controller._policy_availability_view = _view(stamp, (target,))
        controller._policy_executable_stamp = None
        self.assertFalse(controller.active_vlm_policy_mount(20).executable)
        controller._last_stamp = replace(stamp, episode_epoch=2)
        self.assertFalse(controller.active_vlm_policy_mount(20).available)
        orchestrator = _orchestrator()
        orchestrator.note_policy_availability(unavailable, at_s=6)
        orchestrator.begin_step(800, elapsed_s=40)
        orchestrator.end_step(0)
        self.assertEqual(orchestrator.coverage_snapshot()["covered_s"], 0)


if __name__ == "__main__":
    unittest.main()
