"""Exercise the Wave 17 opt-ins through tick, protocol validation, and ActionLedger."""
from __future__ import annotations

import json
import os
from threading import Event, Thread
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gga.inputs import Inputs, schedule
from gga.protocol import validate
import numpy as np
import torch

from src.action_ledger import ActionLedger
from src.game_compiler.contracts import ActionProposal, CompileRequest, FrameStamp, FrameView, TargetHandle, TriState
from src.game_compiler import controller as controller_module
from src.game_compiler.controller import CompilerController
from src.game_compiler.evidence import evidence_record
from src.game_compiler.learned_evidence import (
    CandidatePrior, LearnedEvidencePrediction, LearnedEvidenceWorker, RoleControllabilityRiskNet,
)
from src.game_compiler.progress import ObservedEffect
from src.game_compiler.safety_shield import SafetyShield


VIEWPORT = (200, 160)
PICTURE = np.zeros((32, 48, 3), np.uint8)
CHARGE = {
    "kind": "hold_release_charge", "control_roles": ["primary_action"], "duration_frames": 3,
    "max_duration_frames": 20, "required_effect": "charge_released",
}
FALLBACK = ActionProposal("skip", {}, 1, "baseline")


class _Backend:
    is_vlm = True

    def __init__(self, options):
        self.options = options

    def compile(self, request):
        params = {
            "ttc_horizon_frames": 8, "dodge_margin_px": 16., "bfs_horizon": 8,
            "bfs_budget_us": 1200, "roi_min_samples": 2, "stall_frames": 120,
        }
        if self.options is not None:
            params["option_plan_v1"] = {"schema_version": "option_plan_v1", "options": self.options}
        return json.dumps({
            "schema_version": "ggc_policy_v2", "ttl_frames": 60, "model_class": "incremental",
            "weights": {"survive": 1., "reward": 1., "progress": 1., "explore": 0.},
            "params": params, "rules": [],
        })


class _Live:
    def __init__(self, case, *, controls=None, options=None, pointer=False, **flags):
        self.controller = CompilerController(_Backend(options), max_consults_per_episode=0,
                                             v11_perception=False, **flags)
        case.addCleanup(self.controller.close)
        self.ledger = ActionLedger()
        self.bindings = controls or {}
        self.pointer = pointer
        self.stamp = None
        self.view = None
        self.receipt = {}
        self.program = []
        self.position = None
        self.decision = 0
        # Feed public perception evidence at the FrameView boundary. Receipt
        # matching, program scheduling, policy compilation, and safety are live.
        self.controller.builder.build = self._build

    def _build(self, obs, ledger, state, ocr, bootstrap, picture, **kwargs):
        stamp = self.stamp

        def witness(payload):
            return (evidence_record("verified_controls", stamp, payload, confidence=.95, provenance=("causal_test",))
                    | payload)

        post = ledger.post_input(stamp.frame)
        targets = [TargetHandle("actor", "hero" if state.entities else "player_candidate",
                                "", .5, .5, .05, .05, .95, stamp.frame + 20,
                                stamp.scene_epoch, stamp.episode_epoch, source_frame=stamp.frame)]
        extra = {}
        if self.pointer:
            targets.extend(
                TargetHandle(handle, role, "", x, y, .07, .07, .95, stamp.frame + 20,
                             stamp.scene_epoch, stamp.episode_epoch, source_frame=stamp.frame)
                for handle, role, x, y in (("card", "source", .25, .3), ("slot", "destination", .65, .55))
            )
            extra = {"visible_costs": {"card": 3}, "legal_target_handles": ("slot",)}
        self.view = FrameView(
            stamp, VIEWPORT, frozenset({"keyboard", "mouse"}), tuple(targets),
            {"gameplay_confirmed": TriState.TRUE, "hazard_imminent": TriState.FALSE,
             "scene_changed": TriState.FALSE, "animation_active": TriState.FALSE,
             "running_program_safe": TriState.TRUE} | self.facts,
            {"visible_resource": 4},
            {"grid_frames": 4, "keys": post.keys, "buttons": post.buttons, "pointer": post.pointer,
             "program": self.controller.builder._program(obs.program, stamp.frame),
             "verified_controls": witness({"controls": {role: witness(binding) for role, binding in self.bindings.items()}}),
             **extra, **self.inputs},
        )
        return self.view

    def compile(self, frame=100):
        stamp = FrameStamp(self.ledger.episode_epoch, 1, frame)
        request = CompileRequest("live-test", stamp, "", "", VIEWPORT, {}, (), (), ())
        assert self.controller.worker.offer(request)
        assert self.controller.worker.drain(timeout=2)

    def tick(self, frame, *, scene=1, facts=None, inputs=None, effect=None, can_control=True, hero=True,
             picture=PICTURE, fallback=FALLBACK):
        program = [step for step in self.program if step["end_frame"] > frame]
        held = next((step for step in program if step["start_frame"] <= frame), {})
        if held.get("x") is not None:
            self.position = [held["x"], held["y"]]
        obs = SimpleNamespace(frame=frame, elapsed_s=frame / 20, info={"grid_frames": 4},
                              held={"keys": held.get("keys", []), "buttons": held.get("buttons", []),
                                    "pointer": self.position},
                              program=program, last_action=self.receipt)
        self.ledger.on_observation(obs)
        self.stamp = FrameStamp(self.ledger.episode_epoch, scene, frame)
        self.facts, self.inputs, self.receipt = facts or {}, inputs or {}, {}
        self.controller.builder.observed_effect = (
            ObservedEffect(self.stamp, effect, 0., 1., (frame - 4, frame), .95) if effect is not None else None
        )
        track = SimpleNamespace(eid=1, x=.5, y=.5, vx=0., vy=0., w=.05, h=.05)
        state = SimpleNamespace(picture_frame=frame, reused_picture=False, scene_cut=False,
                                respawn_suspected=False, hero_id=1, entities=(track,) if hero else ())
        return self.controller.tick(obs, self.ledger, state, None, SimpleNamespace(), picture,
                                    can_control=can_control, fallback=fallback, allow_recovery=False)

    def send(self, proposal, *, delayed=0):
        self.decision += 1
        tool = proposal.tool
        params = validate(tool, proposal.action_params(), *VIEWPORT)
        self.controller.record_action(proposal, SimpleNamespace(tool=tool, params=params, meta={}),
                                      self.decision, shadow=False)
        source = self.stamp.frame
        self.ledger.record_intent(tool, params, source_frame=source, decision_id=self.decision)
        start = (source // 4 + 1) * 4 + delayed
        self.receipt = {"ok": True, "tool": tool, "frame": start, "received_frame": source + 1}
        if tool == "sequence":
            steps = Inputs(SimpleNamespace(viewport=VIEWPORT)).steps(
                tool, params, baseline=(set(), set()), physical=(set(), set()),
            )
            starts, end, _ = schedule(steps, start, set(), set())
            self.program = [
                {**step, "start_frame": at, "end_frame": until, "buttons": step.get("buttons", [])}
                for step, at, until in zip(steps, starts, (*starts[1:], end + 100))
            ]
        elif tool == "wait" and params.get("release_inputs"):
            self.program = []
        return self.decision


class LiveWiringTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "GGC_OPTION_EXECUTOR": "0", "GGC_LEARNED_EVIDENCE_SHADOW": "0", "GGC_DISABLE_CPG": "0",
            "GGC_VLM_BRIEF_CONTROLS": "0",
        })
        env.start()
        self.addCleanup(env.stop)

    def assert_release(self, proposal, reason):
        self.assertEqual((proposal.tool, proposal.action_params()), ("wait", {"duration_ms": 50, "release_inputs": True}))
        self.assertEqual(proposal.evidence, f"option_abort:{reason}")

    def test_flags_off_match_baseline_and_explicit_false_overrides_env(self):
        controls = {"charge": {"key": "Space"}}
        default = _Live(self, controls=controls)
        with patch.dict(os.environ, {"GGC_OPTION_EXECUTOR": "1", "GGC_LEARNED_EVIDENCE_SHADOW": "1"}):
            explicit = _Live(self, controls=controls, option_executor_enabled=False, learned_evidence_shadow=False)
        with (
            patch.object(default.controller._policy_executor, "select_option", side_effect=AssertionError),
            patch.object(explicit.controller._policy_executor, "select_option", side_effect=AssertionError),
        ):
            for frame in (100, 104, 108):
                self.assertEqual(default.tick(frame), explicit.tick(frame))
                self.assertEqual(default.view.input_state, explicit.view.input_state)
            self.assertEqual(default.controller.stats(), explicit.controller.stats())
        self.assertFalse(any(key.startswith(("option_", "learned_shadow_")) for key in default.controller.stats()))

    def test_compiled_charge_plan_advances_in_order_and_through_shared_guard(self):
        with patch.dict(os.environ, {"GGC_OPTION_EXECUTOR": "1"}):
            run = _Live(self, controls={"primary_action": {"key": "Space"}, "action_btn": {"key": "Enter"}},
                        options=[CHARGE, CHARGE | {"control_roles": ["action_btn"]}])
        run.compile()
        with (
            patch.object(SafetyShield, "filter", wraps=SafetyShield.filter) as shield,
            patch.object(controller_module, "_execution_witness_reason",
                         wraps=controller_module._execution_witness_reason) as ttl,
        ):
            first = run.tick(100)
        self.assertIs(shield.call_args.args[2], first)
        self.assertEqual(ttl.call_args.args[3], 107)
        self.assertEqual([step["keys"] for step in first.action_params()["steps"]], [["Space"], ["Space"], []])
        decision = run.send(first)
        self.assertEqual(run.tick(104).evidence, "option_await_observation")
        run.send(run.tick(108, effect=decision))
        self.assertEqual(run.controller.stats()["option_completions"], 1)
        second = run.tick(112)
        self.assertEqual([step["keys"] for step in second.action_params()["steps"]], [["Enter"], ["Enter"], []])
        self.assertEqual(run.controller.stats()["option_steps_dispatched"], 1)
        run.send(second)
        self.assertEqual(run.controller.stats()["option_steps_dispatched"], 2)

    def test_pointer_select_then_apply_once_only_on_visible_transitions(self):
        run = _Live(self, pointer=True, controls={"pointer_select": {"button": "left"}}, option_executor_enabled=True)
        with patch.object(run.controller, "_guard_proposal", wraps=run.controller._guard_proposal) as guard:
            selected = run.tick(100)
            self.assertIs(guard.call_args.args[2], selected)
            self.assertEqual(selected.params["steps"][0]["x"], 50)
            run.send(selected)
            run.send(run.tick(104))
            waiting = run.tick(108)
            self.assertEqual(waiting.evidence, "option_await_observation")
            run.send(waiting)
            applied = run.tick(112, inputs={"selected_target_handle": "card"})
            self.assertIs(guard.call_args.args[2], applied)
            self.assertEqual(applied.params["steps"][0]["x"], 130)
            self.assertFalse(applied.params["steps"][-1]["buttons"])
        run.send(applied)
        run.send(run.tick(116, inputs={"selected_target_handle": "card"}))
        self.assertEqual(run.tick(120, inputs={"committed_target_handle": "slot"}).evidence, "option_completed")
        self.assertEqual(run.tick(124), FALLBACK)
        stats = run.controller.stats()
        self.assertEqual((stats["option_steps_dispatched"], stats["option_completions"], stats["option_aborts"]), (2, 1, 0))

    def test_cancels_with_release_on_harm_scene_pause_delayed_receipt_and_reset(self):
        scenarios = (
            ("interrupted_harm", {"facts": {"harmed": TriState.TRUE}}, 0),
            ("scene_changed", {"scene": 2}, 0),
            ("interrupted_pause", {"can_control": False}, 0),
            ("receipt_clock_mismatch", {}, 4),
            ("episode_reset", {}, 0),
        )
        for reason, tick_args, delay in scenarios:
            with self.subTest(reason=reason):
                run = _Live(self, controls={"charge": {"key": "Space"}}, option_executor_enabled=True)
                run.send(run.tick(100), delayed=delay)
                if reason == "episode_reset":
                    run.controller.reset_episode()
                release = run.tick(104 + delay, **tick_args)
                self.assert_release(release, reason)
                run.send(release)
                run.tick(108 + delay, **tick_args)
                self.assertEqual(run.view.input_state["keys"], ())
                self.assertEqual(run.view.input_state["buttons"], ())
                self.assertEqual(run.controller.stats()["option_abort_reasons"], {reason: 1})

    def test_never_dispatches_unregistered_unverified_or_expired_controls(self):
        invalid = _Live(self, options=[CHARGE | {"kind": "unregistered"}], option_executor_enabled=True)
        invalid.compile()
        self.assertEqual(invalid.tick(100), FALLBACK)
        self.assertFalse(invalid.controller._completions[-1]["schema_valid"])
        missing = _Live(self, options=[CHARGE], option_executor_enabled=True)
        missing.compile()
        self.assert_release(missing.tick(100), "control_unverified")
        stale = _Live(self, controls={"charge": {"key": "Space", "valid_until_frame": 105}},
                      option_executor_enabled=True)
        self.assert_release(stale.tick(100), "control_unverified")
        for run in (invalid, missing, stale):
            self.assertEqual(run.controller.stats()["option_steps_dispatched"], 0)

    def test_pointer_safety_shield_veto_is_respected(self):
        run = _Live(self, pointer=True, controls={"pointer_select": {"button": "left"}}, option_executor_enabled=True)
        self.assert_release(run.tick(100, hero=False), "safety_shield")
        self.assertEqual(run.controller.stats()["option_steps_dispatched"], 0)

    def test_default_shadow_model_runs_on_cpu_and_preserves_torch_rng(self):
        before = torch.random.get_rng_state()
        run = _Live(self, learned_evidence_shadow=True)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))
        self.assertEqual(run.tick(100), FALLBACK)
        worker = run.controller._learned_worker
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and worker.poll_latest(run.stamp) is None:
            time.sleep(.005)
        self.assertEqual(run.tick(104, picture=None), FALLBACK)
        stats = run.controller.stats()
        self.assertEqual((stats["learned_shadow_offers"], stats["learned_shadow_predictions"]), (1, 1))
        self.assertTrue(0 <= stats["learned_shadow_last_risk"] <= 1)

    def test_shadow_scene_and_terminal_reset_do_not_wait_for_worker_lock(self):
        run = _Live(self, learned_evidence_shadow=True)
        worker = run.controller._learned_worker
        held, release, unlocked = Event(), Event(), Event()

        def hold_lock():
            with worker._ready:
                held.set()
                release.wait(2)
            unlocked.set()

        holder = Thread(target=hold_lock, daemon=True)
        holder.start()
        try:
            self.assertTrue(held.wait(1))
            self.assertEqual(run.tick(100), FALLBACK)
            self.assertEqual(run.tick(104, scene=2), FALLBACK)
            run.controller.finish_episode()
            self.assertFalse(unlocked.is_set())
            self.assertEqual(run.controller.stats()["learned_shadow_offers"], 0)
        finally:
            release.set()
            holder.join(1)
        self.assertEqual(run.tick(108, scene=2), FALLBACK)
        self.assertEqual(run.controller.stats()["learned_shadow_offers"], 1)

    def test_async_shadow_drops_old_scene_and_cannot_promote_fake_hero(self):
        worker = LearnedEvidenceWorker(RoleControllabilityRiskNet(), device="cpu", model_manifest_sha="d" * 64)
        entered, release, old_finished, new_finished = Event(), Event(), Event(), Event()
        self.addCleanup(worker.close, 1)
        self.addCleanup(release.set)

        def predict(obs):
            if obs.stamp.scene_epoch == 1:
                entered.set()
                if not release.wait(2):
                    raise RuntimeError("shadow inference was never released")
                old_finished.set()
            else:
                new_finished.set()
            return LearnedEvidencePrediction(obs.stamp, (CandidatePrior({"hero": .999}, .999),), .999, "d" * 64)

        worker._predict = predict
        with patch.dict(os.environ, {"GGC_LEARNED_EVIDENCE_SHADOW": "1"}):
            run = _Live(self, learned_evidence_worker=worker)
        baseline = _Live(self)
        self.assertEqual(run.tick(100, hero=False), baseline.tick(100, hero=False))
        self.assertTrue(entered.wait(1))
        # The worker is still in inference while P0 advances and switches scenes.
        self.assertEqual(run.tick(104, scene=2, hero=False), baseline.tick(104, scene=2, hero=False))
        self.assertFalse(old_finished.is_set())
        self.assertGreaterEqual(run.controller.stats()["learned_shadow_stale_drops"], 1)
        self.assertEqual(run.controller.stats()["learned_shadow_predictions"], 0)
        release.set()
        self.assertTrue(new_finished.wait(1))
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline and worker.poll_latest(run.stamp) is None:
            time.sleep(.005)
        unverified = ActionProposal("sequence", {"steps": [{"keys": ["Space"], "duration_frames": 1},
                                                           {"keys": [], "duration_frames": 0}]}, 1, "unverified")
        observed = {"scene": 2, "picture": None, "hero": False, "fallback": unverified}
        shielded = baseline.tick(108, **observed)
        self.assertIn("safety_shield:unknown", shielded.evidence)
        self.assertEqual(run.tick(108, **observed), shielded)
        self.assertEqual(run.view.input_state["verified_controls"]["controls"], {})
        self.assertEqual(run.controller._game_memory.verified_controls, baseline.controller._game_memory.verified_controls)
        stats = run.controller.stats()
        self.assertEqual(stats["learned_shadow_offers"], 2)
        self.assertEqual(stats["learned_shadow_predictions"], 1)
        self.assertEqual(stats["learned_shadow_last_risk"], .999)
        run.controller.finish_episode()
        self.assertIsNone(worker.poll_latest(run.stamp))
        self.assertIsNone(run.controller.stats()["learned_shadow_last_risk"])
        run.controller.reset_episode()
        run.controller.close()
        self.assertFalse(worker._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
