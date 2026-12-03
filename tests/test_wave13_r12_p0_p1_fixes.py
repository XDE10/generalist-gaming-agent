"""Browser-free regressions for the five Wave 13 release fixes."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from threading import Event
from unittest.mock import patch

import numpy as np

from test_ggc_compiler_integration import make_observation, perception
from test_wave11_ui_state import TITLE_BUTTON, _choices, _playfield, _title
from test_wave12_cpg_v3_adapter import STAMP, _controls, _keys, _observation, _payload, _view
from test_wave12_orchestrator_wiring import FakeClock
from test_wave12_p1_p2_perception import _CompletedFlow, _Run, _flow, _panned_picture
from gga.protocol import validate

from src.action_ledger import ActionLedger
from src.chimera_agent import ChimeraAgent
from src.game_compiler.competition_orchestrator import CompetitionOrchestrator
from src.game_compiler.controller import CompilerController
from src.game_compiler.cpg_v3_adapter import CPGv3VLMAdapter
from src.game_compiler.flow_tracker import SparseFlowTracker
from src.game_compiler.safety_shield import SafetyShield
from src.ocr_helper import OCRBox, OCRResult, OCRStamp


class Wave13AgentTests(unittest.TestCase):
    def make_agent(self, *, mode="compiler", **options):
        agent = ChimeraAgent(mode=mode, enable_ocr=False, vlm_subprocess=False, **options)
        self.addCleanup(agent.close)
        return agent

    def make_orchestrated(self, **options):
        clock = FakeClock()
        orchestrator = CompetitionOrchestrator(clock=clock, rss_provider=lambda: 0, vram_provider=lambda: None)
        agent = self.make_agent(enable_orchestrator=True, orchestrator=orchestrator, **options)
        return agent, orchestrator, clock

    def test_anonymous_equal_first_observation_resets_cross_game_state(self):
        agent, orchestrator, _ = self.make_orchestrated(v11_perception=True)
        agent.step(make_observation(4), [])
        compiler = agent._compiler
        epoch = agent.ledger.episode_epoch
        menu_generation = agent.bootstrap.menu_generation
        ocr_generation = agent.ocr._generation
        flow_generation = compiler._perception.flow._generation
        old_run = agent.run_memory
        old_macro = compiler.macro
        old_scheduler = orchestrator._scheduler

        agent.game_memory.verified_controls["move_right"] = {"key": "ArrowRight"}
        old_macro._active = object()
        compiler._grid_edges[819] = {"right": 820}
        compiler._vlm_policy_cache[((320, 180), "previous")] = object()
        compiler._vlm_policy = object()
        compiler._ui_tracker._tried[("previous", "enter")] = 1
        agent.bootstrap.menu_generation += 4

        action = agent.step(make_observation(4), [])
        self.assertNotEqual(action.meta["reason"], "duplicate_observation")
        self.assertEqual(agent.ledger.episode_epoch, epoch + 1)
        self.assertEqual(agent.ledger.duplicate_frame_turns, 0)
        self.assertEqual(agent.game_memory.game_epoch, 1)
        self.assertEqual(agent.game_memory.verified_controls, {})
        self.assertIsNot(agent.run_memory, old_run)
        self.assertIsNot(compiler.macro, old_macro)
        self.assertFalse(compiler.macro.active)
        self.assertEqual(compiler._grid_edges, {})
        self.assertEqual(compiler._vlm_policy_cache, {})
        self.assertIsNone(compiler._vlm_policy)
        self.assertNotIn(("previous", "enter"), compiler._ui_tracker._tried)
        self.assertIsNot(orchestrator._scheduler, old_scheduler)
        self.assertEqual(agent.orchestrator_summary()["runtime_guard"]["completed_games"], 1)
        self.assertEqual(agent.bootstrap.menu_generation, menu_generation)
        self.assertGreater(agent.ocr._generation, ocr_generation)
        self.assertGreater(compiler._perception.flow._generation, flow_generation)

    def test_receipt_bearing_duplicates_and_same_game_relaunch(self):
        ledger = ActionLedger()
        first = ledger.on_observation(make_observation(4))
        ledger.record_intent("wait", {"duration_ms": 50}, source_frame=4, decision_id=7)
        duplicate = make_observation(4)
        receipt = {"tool": "wait", "ok": True, "received_frame": 5, "frame": 8}
        duplicate.last_action = receipt
        self.assertTrue(ledger.on_observation(duplicate)["duplicate_frame"])
        self.assertEqual(ledger.pending_source_frame, 4)

        current = make_observation(8)
        current.last_action = receipt
        self.assertEqual(ledger.on_observation(current)["receipt"]["matched_decision_id"], 7)
        self.assertTrue(ledger.on_observation(make_observation(8))["duplicate_frame"])
        restart = make_observation(12)
        restart.last_action = {"dropped": [{"code": "relaunch"}]}
        meta = ledger.on_observation(restart)
        self.assertTrue(meta["reloaded"])
        self.assertFalse(meta["new_game"])
        self.assertEqual(meta["episode_epoch"], first["episode_epoch"])
        self.assertEqual(meta["epoch"], first["epoch"] + 1)

    def test_first_clock_with_running_input_is_a_duplicate(self):
        ledger = ActionLedger()
        ledger.on_observation(make_observation(4))
        running = make_observation(4, held={"keys": ["ArrowRight"], "buttons": [], "pointer": None})
        self.assertTrue(ledger.on_observation(running)["duplicate_frame"])
        running = make_observation(4)
        running.program_left_s = 0.1
        self.assertTrue(ledger.on_observation(running)["duplicate_frame"])

    def test_rule_shield_only_vetoes_fallback_without_compiling(self):
        agent, orchestrator, clock = self.make_orchestrated(v11_perception=True)
        agent.step(make_observation(4), [])
        agent.bootstrap.active = False
        clock.now = 600.0
        vision = agent._compiler._perception
        with (patch.object(agent._compiler, "tick", wraps=agent._compiler.tick) as tick,
              patch.object(SafetyShield, "filter", wraps=SafetyShield.filter) as shield,
              patch.object(agent._compiler.worker, "offer") as offer,
              patch.object(vision, "observe_visual", wraps=vision.observe_visual) as visual,
              patch.object(agent, "_gameplay_fallback_action",
                           return_value=("click", {"x": 2, "y": 2}, "unguarded_fallback"))):
            action = agent.step(make_observation(8), [])
        self.assertEqual(orchestrator.summary()["runtime_guard"]["tier"], "RULE_SHIELD_ONLY")
        tick.assert_not_called()
        offer.assert_not_called()
        shield.assert_called_once()
        visual.assert_called_once()
        self.assertFalse(vision.flow_allowed)
        self.assertNotEqual(action.tool, "click")
        self.assertTrue(action.meta["reason"].startswith("safety_shield:"))
        self.assertEqual(validate(action.tool, action.params, 320, 180), action.params)

    def test_emergency_releases_held_inputs_once_and_aborts_macro(self):
        agent, orchestrator, clock = self.make_orchestrated(v11_perception=True)
        agent.step(make_observation(4), [])
        compiler = agent._compiler
        compiler.macro._active = object()
        clock.now = orchestrator.config.runtime_guard.total_wall_budget_s - 0.01
        held = {"keys": ["ArrowRight"], "buttons": ["left"], "pointer": None}
        with patch.object(agent.mod, "update", wraps=agent.mod.update) as perceive:
            release = agent.step(make_observation(8, held=held), [])
            self.assertEqual(agent.ledger.pending_source_frame, 8)
            followup = agent.step(make_observation(12, release, held=held), [])
        perceive.assert_not_called()
        self.assertFalse(compiler.macro.active)
        self.assertEqual(compiler.macro.abort_count, 1)
        self.assertEqual((release.tool, release.params, release.meta["reason"]),
                         ("wait", {"duration_ms": 50, "release_inputs": True}, "orchestrator_emergency_release"))
        self.assertEqual(validate(release.tool, release.params, 320, 180), release.params)
        self.assertEqual(followup.tool, "skip")

    def test_rule_action_hash_matches_frozen_wave12_trace(self):
        with patch.dict("os.environ", {"GGC_ORCHESTRATOR": "1", "GGC_V11_PERCEPTION": "1"}):
            agent = self.make_agent(mode="rule", enable_orchestrator=True, v11_perception=True)
        previous = None
        for frame in range(4, 89, 4):
            previous = agent.step(make_observation(frame, previous), [])
        self.assertEqual(agent.telemetry_summary()["action_hash"], "3c44e1dd50c3312d7bdd6e59")
        self.assertIsNone(agent.orchestrator_summary())


class CPGv3EvidenceRegressionTests(unittest.TestCase):
    def setUp(self):
        self.adapter = CPGv3VLMAdapter()

    def _compile(self, stamp, controls=None):
        return self.adapter.compile_vlm_response(
            json.dumps(_payload()), stamp=stamp, valid_mark_ids=("M1", "M2"),
            verified_controls=_controls(stamp) if controls is None else controls,
        )

    def _step(self, stamp, **changes):
        return self.adapter.step(stamp=stamp, observation=_observation(stamp, **changes),
                                 shield=SafetyShield(), view=_view(stamp))

    def test_older_source_cannot_replace_newer_same_generation_graph(self):
        original = self._compile(STAMP)
        fresh = self._compile(replace(STAMP, frame=16))
        current = replace(STAMP, frame=20)
        self.assertTrue(self.adapter.mount(fresh, current))
        self.assertTrue(original.is_current(current))
        self.assertFalse(self.adapter.mount(original, current))
        self.assertIs(self.adapter._mounted, fresh)
        self.assertEqual(self.adapter.stats().stale_artifacts_rejected, 1)

    def test_compile_cannot_authorize_unstamped_expired_or_wrong_epoch_keys(self):
        for invalid in ("unstamped", "expired", "episode_epoch", "scene_epoch"):
            with self.subTest(invalid=invalid):
                self.adapter.reset_for_new_game()
                if invalid == "unstamped":
                    proof = {"jump": "Space"}
                else:
                    proof = _controls(STAMP)
                    witness = proof["controls"]["jump"]
                    if invalid == "expired":
                        witness.update(source_frame=0, valid_until_frame=8)
                    else:
                        witness[invalid] += 1
                artifact = self._compile(STAMP, proof)
                self.assertTrue(self.adapter.mount(artifact, STAMP))
                self.assertIsNone(self._step(STAMP))

    def test_mount_rechecks_compile_witness_and_envelope_expiration(self):
        earlier = replace(STAMP, frame=4)
        for key in ("witness", "envelope"):
            with self.subTest(key=key):
                self.adapter.reset_for_new_game()
                proof = _controls(earlier)
                deadline = proof["controls"]["jump"] if key == "witness" else proof
                deadline["valid_until_frame"] = 8
                artifact = self._compile(earlier, proof)
                deadline["valid_until_frame"] = 44
                self.assertTrue(self.adapter.mount(artifact, STAMP))
                self.assertIsNone(self._step(STAMP))

    def test_dispatch_blocks_stale_witness_and_expiry_before_input_grid(self):
        for expiration, source_frame in ((8, 0), (15, 12), (16, 12)):
            with self.subTest(expiration=expiration):
                self.adapter.reset_for_new_game()
                self.assertTrue(self.adapter.mount(self._compile(STAMP), STAMP))
                proof = _controls(STAMP)
                proof["controls"]["jump"].update(
                    valid_until_frame=expiration, source_frame=source_frame,
                )
                proposal = self._step(STAMP, verified_controls=proof)
                if expiration < 16:
                    self.assertIsNone(proposal)
                else:
                    self.assertEqual(_keys(proposal), ["Space"])

    def test_delayed_pulse_cannot_use_control_that_expires_at_dispatch_grid(self):
        self.assertTrue(self.adapter.mount(self._compile(STAMP), STAMP))
        proof = _controls(STAMP)
        proof["controls"]["jump"]["valid_until_frame"] = 16
        self.assertIsNone(self._step(STAMP, verified_controls=proof, target_hit_frame=18))


class Wave13PerceptionTests(unittest.TestCase):
    @patch("src.game_compiler.controller.AsyncFlowWorker", _CompletedFlow)
    def test_camera_acceleration_with_lagged_flow_never_verifies_arrow_up(self):
        controller = CompilerController(None, v11_perception=True)
        self.addCleanup(controller.close)
        fixture = _Run(controller, fps=40)
        worker = controller._perception.flow
        texture = np.random.default_rng(13).integers(0, 256, fixture.image.shape, dtype=np.uint8)
        x = y = 0.
        for frame in range(0, 29, 4):
            if frame >= 8:
                worker.result = _flow(frame - 4, fixture.ledger.episode_epoch, previous_frame=frame - 8)
            # The actor never moves in world space. Camera motion changes only in the key windows.
            x += .004
            y -= .028 + (.024 if frame in (16, 28) else 0)
            fixture.sample(frame, send="ArrowUp" if frame in (8, 20) else None,
                           hero=(.50 + x, .80 + y), pickup=False, picture=_panned_picture(texture, x, y),
                           camera_confidence=.15, native_velocity=(.02, -.14))
        stamp = controller._last_stamp
        extractor = controller.builder.evidence
        self.assertEqual(extractor._prev.background_flow.source_frame, 24)
        self.assertGreaterEqual(controller.stats()["flow_bg_augmented"], 6)
        self.assertEqual(extractor._verified(stamp)[1], {})
        self.assertIsNone(controller.stats()["first_verified_control_emitted_frame"])

    def test_flow_budget_discards_inflight_work_but_keeps_pickup_telemetry(self):
        first_started, first_release, next_started = Event(), Event(), Event()

        def update(tracker, frame, epoch, picture):
            if frame == 0:
                first_started.set()
                if first_release.wait(3):
                    return _flow(frame, epoch)
            else:
                next_started.set()
            return None

        with patch.object(SparseFlowTracker, "update", update):
            controller = CompilerController(None, v11_perception=True)
            fixture = _Run(controller)
            try:
                fixture.sample(0, send="ArrowRight")
                self.assertTrue(first_started.wait(3))
                fixture.sample(4)
                controller.set_optical_flow_allowed(False)
                fixture.sample(8, hero=(.50, .50), pickup=False)
                fixture.sample(12, hero=(.50, .50), pickup=False)
                stats = controller.stats()
                self.assertEqual(stats["flow_offers"], 2)
                self.assertEqual(stats["visual_reward_pickup_events"], 1)
                self.assertEqual(stats["visual_reward_matched_pickup_events"], 1)
                self.assertEqual(stats["visual_reward_progress_signals"], 0)
                self.assertFalse(any(e.channel == "visual_progress" for e in controller.progress.recent()))

                controller.set_optical_flow_allowed(True)
                fixture.sample(16, hero=(.50, .50), pickup=False)
                first_release.set()
                self.assertTrue(next_started.wait(3))
                self.assertIsNone(controller._perception.flow.poll(
                    16, fixture.ledger.episode_epoch, max_age_frames=20,
                ))
                self.assertEqual(controller.stats()["flow_offers"], 3)
            finally:
                first_release.set()
                controller.close()


class RecoveryHandoffTests(unittest.TestCase):
    def test_ui_escape_requires_receipt_and_fresh_nonblocking_gameplay(self):
        for case in ("draft", "bazaar", "missing_receipt", "wrong_menu_generation", "stale_ocr",
                     "moving_demo", "title_carousel", "blocked", "motion_only"):
            with self.subTest(case=case):
                agent = ChimeraAgent(enable_ocr=False, mode="compiler", v11_perception=False,
                                     enable_orchestrator=False, vlm_subprocess=False)
                self.addCleanup(agent.close)
                agent.bootstrap.active = False
                agent.bootstrap.bootstrap_uncertain = True
                agent.mod.update = lambda obs, **_: perception(obs.frame, motion_ratio=.24)
                title = _title() if case in ("bazaar", "moving_demo", "title_carousel") else _choices(_playfield())

                def step(frame, picture, previous=None):
                    agent.mod._last_small_bgr = picture
                    return agent.step(make_observation(frame, previous, controls="Arrow keys move."), [])

                first = step(4, title)
                escape = step(8, title, first)
                self.assertEqual(escape.tool, "click")
                self.assertTrue(escape.meta["reason"].startswith("ui_state:"))
                if case == "wrong_menu_generation":
                    agent.bootstrap.menu_generation += 1
                receipt = None if case == "missing_receipt" else escape
                quiet = step(12, title, receipt)
                self.assertTrue(agent.bootstrap.bootstrap_uncertain)
                if case in ("draft", "bazaar"):
                    self.assertEqual(agent._compiler.recovery_ocr_min_frame(
                        agent.ledger, agent.bootstrap.menu_generation, 16, 4), 14)

                live = _playfield(1)
                hud_label = "Gold 0" if case == "bazaar" else "Score 12"
                hud = (OCRBox(hud_label, .98, .12, .08, .14, .04),)
                if case == "moving_demo":
                    x, y, w, h = TITLE_BUTTON
                    live[y:y + h, x:x + w] = title[y:y + h, x:x + w]
                elif case == "title_carousel":
                    hud += (OCRBox("PRESS ENTER TO START", .98, .5, .66, .25, .05),)
                elif case == "blocked":
                    live = _choices(live)
                elif case == "motion_only":
                    hud = ()
                source_frame = 12 if case == "stale_ocr" else 16
                ocr = OCRResult(OCRStamp(agent.ledger.episode_epoch, agent.bootstrap.menu_generation, source_frame),
                                hud, .3)
                intervening = step(16, live, quiet)
                self.assertTrue(agent.bootstrap.bootstrap_uncertain)
                with patch.object(agent.ocr, "poll_stamped", return_value=ocr):
                    verified = step(20, live, intervening)
                if case not in ("draft", "bazaar"):
                    self.assertTrue(verified.meta["boot_uncertain"])
                    self.assertFalse(any(row["state"] == "CONFIRMED" for row in agent.bootstrap.handoff_trace))
                    continue
                self.assertFalse(verified.meta["boot_uncertain"])
                note = agent.bootstrap.handoff_trace[-1]
                self.assertEqual(
                    (note["state"], note["issued_frame"], note["applied_frame"], note["ocr_src_frame"]),
                    ("CONFIRMED", 8, 12, 16),
                )
                next_step = step(24, live, verified)
                self.assertFalse(next_step.meta["boot_uncertain"])
                self.assertNotEqual(next_step.meta["reason"], "uncertain_observe_only")
