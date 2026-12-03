"""Real host-component lifecycle fixtures; no GGA, browser, model, or soak run."""
from __future__ import annotations

from dataclasses import replace
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.run_32game_soak_check import (
    _r19_boundary_checks, _r19_cache_probes, _r19_has_stale_scope, _seed_r19_previous_game,
)
from src.action_ledger import ActionLedger
from src.game_compiler.contracts import ActionProposal, CompileRequest, FrameStamp, FrameView, TriState
from src.game_compiler.controller import CompilerController
from src.game_compiler.program_ir import validate_program_spec


FLAGS = {name: "1" for name in (
    "GGC_CONSULT_EFFECT_AUDIT", "GGC_QUEUE_CONTEXT", "GGC_TEMPORAL_EVIDENCE", "GGC_TEMPORAL_MOTION",
    "GGC_EPISODE_MEMORY", "GGC_TYPED_FACT_MEMORY", "GGC_CAUSAL_TRACKING", "GGC_PROGRAM_RUNTIME",
)}


class R19SoakContractTests(unittest.TestCase):
    def controller(self, *, enabled=True):
        flags = FLAGS if enabled else dict.fromkeys(FLAGS, "0")
        with patch.dict(os.environ, flags):
            compiler = CompilerController(None, v11_perception=False, hero_discovery=False,
                                          option_executor_enabled=False, learned_evidence_shadow=False)
        self.addCleanup(compiler.close)
        ledger = ActionLedger()
        ledger.on_observation(SimpleNamespace(frame=0, elapsed_s=0., info={"grid_frames": 4},
                                              held={"keys": [], "buttons": [], "pointer": None},
                                              program=[], last_action={}, program_left_s=0.))
        # Same initial scope that the real FrameViewBuilder supplies. The
        # helper then uses actual ActionLedger/host APIs, never a fake protocol.
        compiler._last_stamp = FrameStamp(ledger.episode_epoch, 1, 0)
        compiler._last_viewport = (160, 120)
        return compiler, ledger

    def test_populated_real_components_fail_before_reset_and_clear_after_reset(self):
        compiler, ledger = self.controller()
        spec, errors = validate_program_spec({
            "schema_version": "ggc_program_v1", "ttl_frames": 120, "max_wall_s": 10.,
            "initial_state": "observe", "registers": {},
            "states": {"observe": [{"when": True, "intent": {"kind": "release"}}]},
        })
        self.assertFalse(errors)
        self.assertTrue(compiler._program.install(spec, compiler._last_stamp, compiler._last_stamp,
                                                 ledger.epoch, "prior-program-lifecycle-fixture"))
        seeded = _seed_r19_previous_game(compiler, ledger, 4)
        self.assertTrue(seeded["accepted_receipt"])
        self.assertTrue(all(seeded["enabled"].values()))
        self.assertTrue(all(seeded["seeded"].values()))
        self.assertTrue(compiler._program.active, "The deferred sentinel must not erase the preexisting R18 program probe")
        self.assertTrue(ledger.last_receipt["matched"])
        self.assertEqual(compiler._control_metrics.stats()["accepted_non_skip_count"], 1)
        self.assertEqual(compiler._control_metrics.stats()["verified_effect_count"], 0)
        self.assertTrue(compiler._control_metrics._requests)
        self.assertTrue(compiler._control_metrics._decisions)
        self.assertGreater(compiler._tracking.stats()["track_count"], 0)
        self.assertTrue(compiler._queue_snapshot["steps"])
        self.assertIsNotNone(compiler._deferred_policy)
        self.assertIsNotNone(compiler._policy_request_id)
        self.assertGreater(compiler._coach.stats()["typed_fact_retained"], 0)
        self.assertFalse(any(_r19_boundary_checks(compiler, ledger.episode_epoch + 1).values()))
        caps = _r19_cache_probes(compiler)
        for name, (size, limit) in caps.items():
            self.assertLessEqual(size, limit, name)
        self.assertEqual(caps["r19_effect_requests"][1], 64)
        self.assertEqual(caps["r19_effect_decisions"][1], 128)
        self.assertEqual(caps["r19_typed_facts"][1], 32)
        self.assertEqual(caps["r19_typed_context_bytes"][1], 16384)
        compiler.reset_for_new_game()
        ledger.reset_game()
        self.assertTrue(all(_r19_boundary_checks(compiler, ledger.episode_epoch).values()))
        self.assertFalse(compiler._program.active)
        for name in ("r19_effect_requests", "r19_effect_decisions", "r19_queue_steps", "r19_deferred_policy",
                     "r19_policy_request_identity", "r19_tracking_tracks", "r19_typed_facts"):
            self.assertEqual(_r19_cache_probes(compiler)[name][0], 0, name)

    def test_tracking_scene_cut_rejects_old_scope_then_removes_seeded_tracks(self):
        compiler, ledger = self.controller()
        _seed_r19_previous_game(compiler, ledger, 4)
        tracker = compiler._tracking
        old = tracker._stamp
        changed = FrameStamp(old.episode_epoch, old.scene_epoch + 1, old.frame + 4)
        current = FrameView(changed, (160, 120), frozenset(), (),
                            {"scene_changed": TriState.TRUE}, {"elapsed_s": changed.frame / 20},
                            {"observation_freshness": {"source_advanced": True, "picture_source_frame": changed.frame,
                                                      "observed_frame": changed.frame, "track_measurement_frame": changed.frame}})
        owner = SimpleNamespace(_last_stamp=changed, _tracking=tracker, _queue_snapshot={},
                                _deferred_policy=None, _policy_request_id=None)
        self.assertTrue(_r19_has_stale_scope(owner, ledger.episode_epoch, ledger.epoch))
        snapshot = tracker.observe(current, None, document_epoch=ledger.epoch)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.tracks, ())
        self.assertFalse(_r19_has_stale_scope(owner, ledger.episode_epoch, ledger.epoch))

    def test_actual_request_and_dispatch_apis_respect_capacity_probes(self):
        compiler, ledger = self.controller()
        _seed_r19_previous_game(compiler, ledger, 4)
        stamp = compiler._tracking._stamp
        metrics = compiler._control_metrics
        request = CompileRequest("capacity-fixture", stamp, "", "", (160, 120), {}, (), (), (), consult_effect_audit=True)
        action = ActionProposal("sequence", {"steps": [{"keys": ["x"], "duration_frames": 4}]}, 4, "capacity-fixture")
        for index in range(140):
            metrics.request(replace(request, request_id=f"capacity-fixture-{index}"), True)
            metrics.dispatched(action, 10_000 + index, stamp.frame, 4, model_owned=False)
        probes = _r19_cache_probes(compiler)
        self.assertEqual(probes["r19_effect_requests"], (64, 64))
        self.assertEqual(probes["r19_effect_decisions"], (128, 128))
        self.assertGreater(metrics.stats()["request_trace_evictions"], 0)
        self.assertGreater(metrics.stats()["decision_trace_evictions"], 0)

    def test_disabled_features_are_reported_unexercised_and_do_not_seed_fake_state(self):
        compiler, ledger = self.controller(enabled=False)
        before = ledger._prev_obs_frame
        seeded = _seed_r19_previous_game(compiler, ledger, 4)
        self.assertFalse(any(seeded["enabled"].values()))
        self.assertEqual(seeded["seeded"], {})
        self.assertFalse(seeded["accepted_receipt"])
        self.assertEqual(ledger._prev_obs_frame, before)
        self.assertFalse(compiler._control_metrics._requests or compiler._control_metrics._decisions)
        self.assertIsNone(compiler._deferred_policy)


if __name__ == "__main__":
    unittest.main()
