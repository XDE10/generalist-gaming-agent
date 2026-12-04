"""Early model assistance never manufactures verified control or budget."""
import unittest
from unittest.mock import patch

from src.game_compiler.competition_orchestrator import CompetitionOrchestrator


class CounterWorker:
    def __init__(self, accepted=0):
        self.accepted = accepted

    def stats(self):
        return {"accepted": self.accepted}

    def poll_events(self):
        return []


class ControlRecoveryTests(unittest.TestCase):
    def make(self, enabled=True):
        with patch.dict("os.environ", {"GGC_CONTROL_RECOVERY": str(int(enabled))}):
            orchestrator = CompetitionOrchestrator(clock=lambda: 0.)
        orchestrator.on_new_game("neutral", episode_budget_s=600.)
        worker = CounterWorker(12)
        orchestrator.bind_compile_worker(worker)
        return orchestrator, worker

    def step(self, orchestrator, seconds, **kwargs):
        result = orchestrator.begin_step(int(seconds * 20), elapsed_s=seconds, **kwargs)
        orchestrator.end_step(1.)
        return result

    def test_default_phase_and_no_control_claim_are_preserved(self):
        orchestrator, _ = self.make(False)
        result = self.step(orchestrator, 8, control_recovery_ready=True, controls_verified=True)
        self.assertEqual(result.phase, "BOOTSTRAP")
        self.assertFalse(result.allow_vlm_compile)
        self.assertFalse(orchestrator._scheduler.controls_verified)
        self.assertEqual(orchestrator._scheduler.config.bootstrap_end_s, 35.)
        self.assertTrue(self.step(orchestrator, 35).allow_vlm_compile)

    def test_early_compile_requires_ready_picture_elapsed_time_and_worker_accounting(self):
        orchestrator, _ = self.make()
        self.assertFalse(self.step(orchestrator, 7.8, control_recovery_ready=True).allow_vlm_compile)
        self.assertFalse(self.step(orchestrator, 8, control_recovery_ready=False).allow_vlm_compile)
        result = self.step(orchestrator, 8.2, control_recovery_ready=True)
        self.assertTrue(result.allow_vlm_compile)
        self.assertEqual(result.vlm_compile_kind, "control_recovery")
        self.assertIsNone(result.compile_grant)
        self.assertIsNone(result.exploit_refresh_remaining)
        self.assertFalse(orchestrator._scheduler.controls_verified)
        self.assertEqual(orchestrator.exploit_refresh_count, 0)
        orchestrator._control_recovery_accepted_start = None
        self.assertFalse(self.step(orchestrator, 9, control_recovery_ready=True).allow_vlm_compile)

    def test_only_worker_acceptance_spends_the_two_request_cap(self):
        orchestrator, worker = self.make()
        for t in (8, 8.2, 8.4):
            self.assertTrue(self.step(orchestrator, t, control_recovery_ready=True).allow_vlm_compile)
        worker.accepted += 1
        self.assertTrue(self.step(orchestrator, 9, control_recovery_ready=True).allow_vlm_compile)
        worker.accepted += 1
        self.assertFalse(self.step(orchestrator, 10, control_recovery_ready=True).allow_vlm_compile)
        orchestrator.on_new_game("next", episode_budget_s=600.)
        orchestrator.bind_compile_worker(worker)
        self.assertTrue(self.step(orchestrator, 8, control_recovery_ready=True).allow_vlm_compile)

    def test_verified_evidence_uses_existing_early_exit(self):
        orchestrator, _ = self.make()
        result = self.step(orchestrator, 8, control_recovery_ready=True, controls_verified=True)
        self.assertEqual(result.phase, "DISCOVERY")
        self.assertEqual(orchestrator._scheduler.phase_history[-1][2], "early_exit:system_id_complete")
        self.assertTrue(result.allow_vlm_compile)

    def test_bad_signals_or_reset_worker_count_fail_closed(self):
        orchestrator, worker = self.make()
        with self.assertRaises(ValueError):
            self.step(orchestrator, 8, control_recovery_ready="yes")
        worker.accepted = 0
        self.assertFalse(self.step(orchestrator, 8, control_recovery_ready=True).allow_vlm_compile)

    def test_refresh_settlement_uses_only_the_configured_coach_channel(self):
        from src.game_compiler.contracts import FrameStamp

        for enabled, expected, other in ((False, "compile", "coach"), (True, "coach", "compile")):
            with self.subTest(enabled=enabled), patch.dict("os.environ", {
                "GGC_EPISODE_MEMORY": str(int(enabled)), "GGC_PROGRAM_RUNTIME": "0",
            }):
                orchestrator, _ = self.make()
            grant = orchestrator.reserve_refresh({"stalled": True}, FrameStamp(1, 1, 100))
            self.assertIsNotNone(grant)
            self.assertFalse(orchestrator.note_compile_event(grant.grant_id, "request", "accepted", request_kind=other))
            for event in ("offered", "accepted", "started"):
                self.assertTrue(orchestrator.note_compile_event(grant.grant_id, "request", event, request_kind=expected))
            self.assertTrue(orchestrator.note_compile_event(grant.grant_id, "request", "completed", request_kind=expected,
                                                           charged_inference_s=1., measurement_kind="request_wall"))
            self.assertEqual(orchestrator.coverage_snapshot()["charged_inference_s_by_kind"], {"request_wall": 1.})
            self.assertEqual(orchestrator.exploit_refresh_count, 1)

    def test_host_cancellation_refunds_an_unaccepted_coach_grant(self):
        from src.game_compiler.contracts import FrameStamp

        with patch.dict("os.environ", {"GGC_EPISODE_MEMORY": "1", "GGC_PROGRAM_RUNTIME": "0"}):
            orchestrator, _ = self.make()
        grant = orchestrator.reserve_refresh({"stalled": True}, FrameStamp(1, 1, 100))
        self.assertTrue(orchestrator.note_compile_event(grant.grant_id, None, "rejected", reason="no_worker_acceptance"))
        self.assertEqual(orchestrator.exploit_refresh_count, 0)
        self.assertEqual(orchestrator.coverage_snapshot()["compile_grants"][-1]["terminal"], "rejected")

    def test_hero_switch_reproduces_the_prior_ambiguous_detector(self):
        from src.game_compiler.contracts import FrameStamp
        from src.game_compiler.hero_discovery import ActionHeroDiscoverer
        from tests.test_wave12_hero_discovery import _sprite

        frames = [_sprite((x, 84)) for x in (120, 128, 136)]
        frames[1][76:92, 160:184] = 215
        detectors = [ActionHeroDiscoverer(fine_grid=enabled) for enabled in (False, True)]
        for frame, (before, after) in enumerate(zip(frames, frames[1:]), 1):
            for detector in detectors:
                detector.observe_transition(before, after, key="D", stamp=FrameStamp(1, 1, frame))
        self.assertIsNone(detectors[0].hero)
        self.assertEqual(detectors[0].controls, {})
        self.assertIsNotNone(detectors[1].hero)
        self.assertIn("D", detectors[1].controls)
        with patch.dict("os.environ", {"GGC_HERO_FINE_GRID": "0"}):
            self.assertFalse(ActionHeroDiscoverer().fine_grid)


if __name__ == "__main__":
    unittest.main()
