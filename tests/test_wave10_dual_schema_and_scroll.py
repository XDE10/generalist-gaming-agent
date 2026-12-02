"""Deterministic scrolling evidence and live dual-schema controller regressions."""

import json
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.action_ledger import ActionLedger
from src.game_compiler.compiler import AsyncCompilerWorker, HeuristicCompilerBackend
from src.game_compiler.contracts import CompileRequest, FrameStamp, TargetHandle
from src.game_compiler.controller import CompilerController
from src.game_compiler.evidence import evidence_record
from src.game_compiler.evidence_extractor import EvidenceSnapshot, OnlineEvidenceExtractor
from src.game_compiler.safety_shield import SafetyShield
from src.game_compiler.skills import SKILL_CATALOG
from src.neural_virtual_mod import TrackedEntity, VirtualModState


GGA_ROOT = Path(os.environ.get("GGA_ROOT", Path(__file__).resolve().parents[1] / "data"))
if (GGA_ROOT / "gga" / "protocol.py").is_file() and str(GGA_ROOT) not in sys.path:
    sys.path.insert(0, str(GGA_ROOT))


def _state(frame, **changes):
    return replace(VirtualModState(
        frame_idx=frame, elapsed_s=frame / 20, width=96, height=72, perception_mode="TRACKING",
        bg_vx=0., bg_vy=0., camera_causal_score=0., entities=[], hero_id=None, ttc_alerts=[],
        motion_ratio=.02, scene_cut=False, death_suspected=False, respawn_suspected=False,
        camera_confidence=.95, hazard_candidates_count=0, process_ms=0., picture_frame=frame,
    ), **changes)


def _observation(frame, *, receipt=None, program=()):
    return SimpleNamespace(
        frame=frame, elapsed_s=frame / 20, image=b"synthetic layout",
        info={"width": 96, "height": 72, "grid_frames": 4, "fps": 20,
              "controls": "Arrow keys move. Press Space to fire."},
        held={"keys": [], "buttons": [], "pointer": None}, last_action=receipt or {}, program=list(program),
    )


class _ScrollRun:
    def __init__(self):
        self.extractor = OnlineEvidenceExtractor()
        self.ledger = ActionLedger()
        self.previous_key = None
        self.y = .80
        self.picture = np.zeros((72, 96, 3), np.uint8)

    def sample(self, frame, *, send=None, relative_dy=0., confidence=.95, bg_vy=-.14, prior_buttons=()):
        self.y += bg_vy * .2 + relative_dy
        receipt = {"ok": True, "tool": "skip", "frame": frame, "received_frame": frame - 1}
        program = []
        if self.previous_key:
            receipt["tool"] = "sequence"
            program = [{"start_frame": frame, "end_frame": frame + 1, "keys": [self.previous_key],
                        "buttons": [], "x": None, "y": None}]
        obs = _observation(frame, receipt=receipt, program=program)
        obs.held["buttons"] = list(prior_buttons)
        self.ledger.on_observation(obs)
        stamp = FrameStamp(self.ledger.episode_epoch, 1, frame)
        hero = TargetHandle("track_1", "hero", "hero", .5, self.y, .04, .05, .92, frame + 4,
                            1, stamp.episode_epoch, source_frame=frame)
        out = self.extractor.extract(
            stamp, _state(frame, bg_vy=bg_vy, camera_confidence=confidence, motion_ratio=.2), self.ledger,
            brief="Arrow keys move.", move_keys=("ArrowUp", "ArrowDown"),
            targets=(hero,), small_bgr=self.picture, viewport=(96, 72),
        )
        steps = [{"keys": [send], "duration_frames": 1}, {"keys": [], "duration_frames": 0}]
        tool, params = ("sequence", {"steps": steps}) if send else ("skip", {})
        self.ledger.record_intent(tool, params, source_frame=frame, decision_id=frame)
        self.previous_key = send
        return out


class ScrollingEvidenceTests(unittest.TestCase):
    def test_both_vertical_controls_require_two_matching_compensated_trials(self):
        run = _ScrollRun()
        for index, (key, relative_dy) in enumerate((("ArrowUp", -.022), ("ArrowUp", -.022),
                                                     ("ArrowDown", .022), ("ArrowDown", .022))):
            frame = 4 + index * 12
            run.sample(frame, send=key)
            run.sample(frame + 4)
            out = run.sample(frame + 8, relative_dy=relative_dy)
            self.assertEqual(out.effect.decision_id, frame)
            self.assertAlmostEqual(out.effect.after - out.effect.before, abs(relative_dy))
            if index == 0:
                self.assertEqual(out.inputs["verified_controls"], {})
        controls = out.inputs["verified_controls"]["controls"]
        self.assertEqual({role: row["key"] for role, row in controls.items()},
                         {"move_up": "ArrowUp", "move_down": "ArrowDown"})
        for witness in controls.values():
            self.assertIn("camera_compensated", witness["provenance"])
            self.assertIn("neutral_baseline", witness["provenance"])

    def test_background_only_and_matching_neutral_drift_never_verify(self):
        for drift in (0., -.019):
            with self.subTest(drift=drift):
                run = _ScrollRun()
                for frame in (4, 16, 28):
                    run.sample(frame, send="ArrowUp", relative_dy=drift)
                    run.sample(frame + 4, relative_dy=drift)
                    out = run.sample(frame + 8, relative_dy=drift)
                    self.assertIsNone(out.effect)
                    self.assertEqual(out.inputs["verified_controls"], {})

    def test_low_confidence_or_inconsistent_camera_never_verifies(self):
        for confidence, velocity in ((.69, -.14), (.95, -.22)):
            with self.subTest(confidence=confidence, velocity=velocity):
                run = _ScrollRun()
                for frame in (4, 16):
                    run.sample(frame, send="ArrowUp")
                    run.sample(frame + 4)
                    out = run.sample(frame + 8, relative_dy=-.035, confidence=confidence, bg_vy=velocity)
                    self.assertIsNone(out.effect)
                    self.assertEqual(out.inputs["verified_controls"], {})

    def test_pressed_mouse_in_neutral_interval_blocks_scroll_attribution(self):
        run = _ScrollRun()
        for frame in (4, 16):
            run.sample(frame, send="ArrowUp", prior_buttons=("left",))
            run.sample(frame + 4)
            out = run.sample(frame + 8, relative_dy=-.04)
            self.assertIsNone(out.effect)
            self.assertEqual(out.inputs["verified_controls"], {})

    def test_camera_follow_can_start_during_a_key_exposure(self):
        run = _ScrollRun()
        noise = np.random.default_rng(10).integers(0, 256, (72, 96), dtype=np.uint8)
        run.picture = np.repeat(noise[:, :, None], 3, axis=2)
        for frame in (4, 16):
            run.sample(frame, send="ArrowDown", bg_vy=0.)
            run.sample(frame + 4, bg_vy=0.)
            run.picture = np.roll(run.picture, -3, axis=0)
            # The hero stays centered while the camera follows its downwards movement.
            out = run.sample(frame + 8, bg_vy=-3 / (72 * .2), relative_dy=3 / 72)
            self.assertEqual(out.effect.decision_id, frame)
        self.assertEqual(out.inputs["verified_controls"]["controls"]["move_down"]["key"], "ArrowDown")


def _policy():
    return {
        "schema": "ggc_policy_v2", "ttl_frames": 60, "model_class": "incremental",
        "weights": {"survive": 1., "reward": .8, "progress": .5, "explore": .3},
        "rules": [],
        "params": {"ttc_horizon_frames": 8, "dodge_margin_px": 16., "bfs_horizon": 8,
                   "bfs_budget_us": 2000, "roi_min_samples": 2, "stall_frames": 120},
    }


class _VLM:
    is_vlm = True

    def __init__(self, raw=None):
        self.raw = json.dumps(_policy()) if raw is None else raw
        self.requests = []

    def compile(self, request):
        self.requests.append(request)
        return self.raw


def _request(stamp):
    return CompileRequest("policy", stamp, "", "", (96, 72), {}, (), (), SKILL_CATALOG)


def _verified_action(stamp, *_args, **_kwargs):
    witness = evidence_record("verified_controls", stamp, {"key": "Space"}, confidence=.9, provenance=("pulse",))
    envelope = evidence_record("verified_controls", stamp, {"controls": {"action_btn": witness}},
                               confidence=.9, provenance=("pulse",))
    return EvidenceSnapshot(inputs={"verified_controls": envelope})


class DualSchemaTests(unittest.TestCase):
    def setUp(self):
        self.ledger = ActionLedger()
        self.bootstrap = SimpleNamespace(menu_generation=0, active=False, bootstrap_uncertain=False)
        env = patch.dict(os.environ, {"GGC_DISABLE_CPG": "0"})
        env.start()
        self.addCleanup(env.stop)

    def controller(self, backend, **kwargs):
        controller = CompilerController(backend=backend, route_policy="periodic", **kwargs)
        self.addCleanup(controller.close)
        evidence = patch.object(controller.builder.evidence, "extract", side_effect=_verified_action)
        evidence.start()
        self.addCleanup(evidence.stop)
        return controller

    def tick(self, controller, frame, *, layout="layout-a", cut=False):
        obs = _observation(frame)
        self.ledger.on_observation(obs)
        hero = TrackedEntity(1, .5, .5, 0., 0., .04, .05, .002, (0, 0, 0), age=4)
        state = _state(frame, hero_id=1, entities=[hero], scene_hash=layout, scene_cut=cut)
        return controller.tick(obs, self.ledger, state, None, self.bootstrap, None, can_control=True)

    def test_valid_policy_uses_live_evidence_and_shield_before_dispatch(self):
        backend = _VLM()
        controller = self.controller(backend)
        self.tick(controller, 4)
        self.assertTrue(controller.worker.drain(1))
        with (patch.object(SafetyShield, "filter", wraps=SafetyShield.filter) as guard,
              patch("src.game_compiler.controller.compile_heuristic_policy") as heuristic):
            proposal = self.tick(controller, 8)
        heuristic.assert_not_called()
        self.assertIs(guard.call_args.args[2], proposal)
        self.assertEqual(proposal.action_params()["steps"][0]["keys"], ["Space"])
        self.assertIn("vlm_policy_v2:incremental", proposal.evidence)
        self.assertEqual(controller._vlm_policy.stamp, backend.requests[0].stamp)
        self.assertEqual(controller._vlm_policy.expires_at_frame, 64)
        self.assertEqual(controller.stats()["vlm_policy_v2_mounted"], 1)
        self.assertEqual(controller.stats()["vlm_policy_v2_dispatched"], 0)
        action = SimpleNamespace(tool=proposal.tool, params=proposal.action_params(), meta={"reason": proposal.evidence})
        controller.record_action(proposal, action, 1, shadow=False)
        self.assertEqual(controller.stats()["vlm_policy_v2_dispatched"], 1)
        with patch.object(controller.builder.evidence, "extract", return_value=EvidenceSnapshot()):
            self.assertIsNone(self.tick(controller, 12))
        self.assertEqual(controller.stats()["vlm_policy_v2_dispatched"], 1)

    def test_illegal_policy_falls_back_and_legacy_macro_still_works(self):
        illegal = _policy()
        illegal["rules"] = [{"id": "fire", "when": {"fact": "gameplay_confirmed", "op": "eq", "value": True},
                             "action_kind": "fire_primary", "key": "F12"}]
        backend = _VLM(json.dumps(illegal))
        controller = self.controller(backend, compile_cooldown_frames=0)
        self.tick(controller, 4)
        self.assertTrue(controller.worker.drain(1))
        self.tick(controller, 8)
        self.assertIsNone(controller._vlm_policy)
        self.assertIsNotNone(controller._active_policy)
        self.assertEqual(controller.stats()["vlm_policy_v2_rejected"], 1)
        self.assertEqual(controller.stats()["recent_completions"][-1]["status"], "invalid")

        # The same worker remains usable and the old plan still reaches MacroRuntime.
        backend.raw = HeuristicCompilerBackend().compile(backend.requests[0])
        self.tick(controller, 28)
        self.assertTrue(controller.worker.drain(1))
        self.tick(controller, 32)
        self.assertEqual(controller.stats()["recent_completions"][-1]["status"], "ready")
        self.assertEqual(controller.stats()["plan_observe"], 1)
        self.assertEqual(controller.stats()["vlm_policy_v2_mounted"], 0)

    def test_policy_tags_and_nested_fields_are_strict(self):
        native = _policy()
        native["schema_version"] = native.pop("schema")
        worker = AsyncCompilerWorker(_VLM(json.dumps(native)))
        self.addCleanup(worker.close, 1)
        stamp = FrameStamp(1, 1, 4)
        self.assertTrue(worker.offer(_request(stamp)))
        self.assertTrue(worker.drain(1))
        result = worker.poll_result(stamp)
        self.assertTrue(result.schema_valid)
        self.assertIsNone(result.plan)
        self.assertEqual(result.compiled_policy.stamp, stamp)

        invalid = [dict(_policy(), schema_version="ggc_dsl_v1"), dict(_policy(), model_class=[]),
                   dict(_policy(), weights={**_policy()["weights"], "x": 100}),
                   dict(_policy(), params={**_policy()["params"], "coords": [15, 20]})]
        for raw in invalid:
            with self.subTest(raw=raw):
                bad_worker = AsyncCompilerWorker(_VLM(json.dumps(raw)))
                try:
                    self.assertTrue(bad_worker.offer(_request(stamp)))
                    self.assertTrue(bad_worker.drain(1))
                    result = bad_worker.poll_result(stamp)
                    self.assertEqual((result.output_schema, result.status), ("ggc_policy_v2", "invalid"))
                    self.assertIsNone(result.compiled_policy)
                finally:
                    bad_worker.close(1)

    def test_worker_discards_policy_from_a_wrong_epoch_or_expired_source(self):
        backend = _VLM()
        worker = AsyncCompilerWorker(backend)
        self.addCleanup(worker.close, 1)
        outcomes = ((FrameStamp(1, 2, 8), "stale"), (FrameStamp(2, 1, 8), "stale"),
                    (FrameStamp(1, 1, 64), "expired"), (FrameStamp(1, 1, 3), "stale"))
        for current, status in outcomes:
            with self.subTest(current=current):
                issued = FrameStamp(1, 1, 4)
                worker.invalidate_epoch()
                self.assertTrue(worker.offer(_request(issued)))
                self.assertTrue(worker.drain(1))
                result = worker.poll_result(current)
                self.assertEqual((result.output_schema, result.status), ("ggc_policy_v2", status))
                self.assertIsNone(result.compiled_policy)

    def test_inflight_or_completed_old_epoch_results_do_not_mount(self):
        for invalidate_episode in (False, True):
            with self.subTest(episode=invalidate_episode):
                self.ledger = ActionLedger()
                entered, release = Event(), Event()
                backend = _VLM()
                compile_now = backend.compile

                def blocked(request):
                    entered.set()
                    if not release.wait(2):
                        raise TimeoutError("test did not release backend")
                    return compile_now(request)

                backend.compile = blocked
                controller = self.controller(backend, max_consults_per_episode=1)
                self.addCleanup(release.set)
                self.tick(controller, 4)
                self.assertTrue(entered.wait(1))
                if invalidate_episode:
                    self.ledger.reset_game()
                    release.set()
                    self.assertTrue(controller.worker.drain(1))
                self.tick(controller, 8, cut=True)
                release.set()
                self.assertTrue(controller.worker.drain(1))
                self.assertIsNone(controller._vlm_policy)
                self.assertEqual(controller.stats()["vlm_policy_v2_rejected"], 1)

    def test_mounted_lease_expires_and_falls_back(self):
        controller = self.controller(_VLM(), max_consults_per_episode=1)
        self.tick(controller, 4)
        self.assertTrue(controller.worker.drain(1))
        self.assertIsNotNone(self.tick(controller, 8))
        self.assertIsNotNone(self.tick(controller, 60))
        self.assertIsNone(self.tick(controller, 64))
        self.assertIsNone(controller._vlm_policy)
        self.assertIsNotNone(controller._active_policy)

    def test_cache_crosses_scene_cuts_cooldown_blocks_novel_layouts_and_reset_clears(self):
        backend = _VLM()
        controller = self.controller(backend)
        self.tick(controller, 4)
        self.assertTrue(controller.worker.drain(1))
        self.tick(controller, 8)
        first = controller._vlm_policy

        self.tick(controller, 12, cut=True)
        cached = controller._vlm_policy
        self.assertIs(cached.spec, first.spec)
        self.assertEqual(cached.stamp.frame, 12)
        self.assertNotEqual(cached.stamp.scene_epoch, first.stamp.scene_epoch)
        self.assertIn("vlm_policy_v2:", self.tick(controller, 16).evidence)
        self.assertEqual(controller.stats()["vlm_policy_cache_hits"], 1)
        self.assertEqual(len(backend.requests), 1)

        self.tick(controller, 20, cut=True, layout="layout-b")
        self.tick(controller, 24, layout="layout-b")
        self.assertIsNone(controller._vlm_policy)
        self.assertGreaterEqual(controller.stats()["compile_cooldown_suppressed"], 1)
        self.assertEqual(len(backend.requests), 1)
        self.tick(controller, 64, layout="layout-b")
        self.assertTrue(controller.worker.drain(1))
        self.tick(controller, 68, layout="layout-b")
        self.assertEqual(len(backend.requests), 2)
        self.assertEqual(len(controller._vlm_policy_cache), 2)

        controller.reset_for_new_game()
        self.ledger.reset_game()
        self.assertIsNone(controller._vlm_policy)
        self.assertFalse(controller._vlm_policy_cache)
        self.assertIsNone(controller._last_compile_frame)
        self.tick(controller, 4)
        self.assertTrue(controller.worker.drain(1))
        self.assertEqual(len(backend.requests), 3)
        self.assertEqual(controller.stats()["vlm_policy_cache_hits"], 0)

    def test_cache_evicts_oldest_layout_and_episode_change_clears_it(self):
        backend = _VLM()
        controller = self.controller(backend, compile_cooldown_frames=0, max_consults_per_episode=100)
        for index in range(33):
            layout = f"layout-{index}"
            frame = 4 + index * 12
            self.tick(controller, frame, layout=layout, cut=True)
            self.tick(controller, frame + 4, layout=layout)
            self.assertTrue(controller.worker.drain(1))
            self.tick(controller, frame + 8, layout=layout)
        self.assertEqual(len(controller._vlm_policy_cache), 32)
        self.assertNotIn(((96, 72), "layout-0"), controller._vlm_policy_cache)
        self.assertIn(((96, 72), "layout-32"), controller._vlm_policy_cache)

        self.ledger.reset_game()
        self.tick(controller, 4, layout="layout-32")
        self.assertTrue(controller.worker.drain(1))
        self.assertIsNone(controller._vlm_policy)
        self.assertFalse(controller._vlm_policy_cache)
        self.assertEqual(controller.stats()["vlm_policy_cache_hits"], 0)


if __name__ == "__main__":
    unittest.main()
