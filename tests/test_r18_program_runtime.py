"""Typed program unit regressions; official protocol checks require real gga.

These CPU fixtures test contracts/state transactions, not gameplay or scores.
No replacement gga module or implementation of the official scheduler is used.
"""
from copy import deepcopy
from dataclasses import replace
import importlib.util
import json
import unittest

from src.game_compiler.contracts import FrameStamp, FrameView, TargetHandle, TriState
from src.game_compiler.evidence import evidence_record
from src.game_compiler.program_ir import PROGRAM_PROMPT, validate_program_spec
from src.game_compiler.program_runtime import ProgramRuntime, is_release_proposal


HAS_GGA = importlib.util.find_spec("gga") is not None


def operation(op, *args):
    return {"op": op, "args": list(args)}


def raw_program(**changes):
    return {
        "schema_version": "ggc_program_v1", "ttl_frames": 120, "max_wall_s": 30,
        "initial_state": "observe",
        "registers": {"seen": {"type": "number", "initial": 0, "min": 0, "max": 100},
                      "accepted": {"type": "number", "initial": 0, "min": 0, "max": 100}},
        "states": {"observe": [{"when": True, "intent": {"kind": "release"},
                                "observe_set": {"seen": operation("add", {"reg": "seen"}, 1)},
                                "accepted_set": {"accepted": operation("add", {"reg": "accepted"}, 1)}}]},
        **changes,
    }


def view(frame=100, *, scene=1, episode=1, fresh=True, metrics=None, inputs=None, targets=(), facts=None):
    stamp = FrameStamp(episode, scene, frame)
    controls = {name: evidence_record("verified_controls", stamp, {"key": key}, confidence=.9,
                                    provenance=("causal_probe",))
                for name, key in {"move_left": "a", "move_right": "d"}.items()}
    envelope = evidence_record("verified_controls", stamp, {"controls": controls},
                               confidence=.9, provenance=("causal_probe",))
    return FrameView(stamp, (160, 120), frozenset({"keyboard", "mouse"}), targets,
                     {"gameplay_confirmed": TriState.TRUE, "scene_changed": TriState.FALSE,
                      "running_program_safe": TriState.TRUE, "hazard_imminent": TriState.FALSE,
                      **(facts or {})},
                     {"elapsed_s": frame / 20, **(metrics or {})},
                     {"keys": (), "buttons": (), "program": (), "pointer": None,
                      "keys_known": True, "buttons_known": True, "program_known": True,
                      "grid_frames": 4, "allowed_move_keys": ("a", "d"),
                      "allowed_click_buttons": ("left",), "verified_controls": envelope,
                      "observation_freshness": {"source_advanced": fresh, "picture_source_frame": frame,
                                                "observed_frame": frame}, **(inputs or {})})


def installed(raw=None, *, frame=100, clock=lambda: 10., **kwargs):
    spec, errors = validate_program_spec(raw_program() if raw is None else raw)
    assert not errors, errors
    runtime = ProgramRuntime(clock=clock, **kwargs)
    assert runtime.install(spec, FrameStamp(1, 1, frame), FrameStamp(1, 1, frame), 0, "test-request")
    return runtime


def accepted_receipt(proposal, source=100, decision=1, **changes):
    return {"matched": True, "ok": True, "matched_decision_id": decision,
            "matched_tool": proposal.tool, "matched_params": proposal.action_params(),
            "source_frame": source, "target_frame": (source // 4 + 1) * 4,
            "received_frame": source + 1, "dropped": [], "notice": None,
            "invalid_reason": None, "replaced": False, **changes}


class ProgramIRTests(unittest.TestCase):
    def test_schema_roundtrip_is_typed_and_deeply_immutable(self):
        for raw in (raw_program(), json.dumps(raw_program()), json.dumps(raw_program()).encode()):
            with self.subTest(kind=type(raw).__name__):
                spec, errors = validate_program_spec(raw)
                self.assertEqual(errors, [])
                self.assertTrue(spec._validated)
                self.assertEqual(len(spec.program_hash), 64)
                with self.assertRaises(TypeError):
                    spec.registers["x"] = 1
                with self.assertRaises(TypeError):
                    spec.states["observe"][0].observe_set["seen"] = 1
        self.assertLessEqual(len(PROGRAM_PROMPT), 1600)

    def test_rejects_unbounded_untyped_and_identity_inputs(self):
        cases = [raw_program(ttl_frames=True), raw_program(max_wall_s=float("nan")),
                 raw_program(game_id="unavailable"), raw_program(initial_state="missing"),
                 raw_program(registers={f"r{i}": {"type": "bool", "initial": False} for i in range(9)}),
                 raw_program(states={"observe": [{"when": True, "intent": {"kind": "exec", "code": "pass"}}]}),
                 raw_program(states={"observe": [{"when": {"metric": "game_title"}, "intent": {"kind": "release"}}]}),
                 raw_program(states={"observe": [{"when": 1, "intent": {"kind": "release"}}]}),
                 raw_program(states={"observe": [{"when": operation("eq", True, 1), "intent": {"kind": "release"}}]}),
                 raw_program(states={"observe": [{"when": True, "intent": {"kind": "control", "control": "Space"}}]}),
                 raw_program(states={"observe": [{"when": True, "intent": {"kind": "keep"}, "next_state": "observe"}]}),
                 raw_program(states={"observe": [{"when": True, "intent": {"kind": "click", "control": "pointer_select",
                                                                                 "target": {"kind": "ui_region"}, "frames": 8}}]}),
                 raw_program(states={"observe": [{"when": True, "intent": {"kind": "release"},
                                                  "accepted_set": {"seen": False}}]})]
        deep = True
        for _ in range(12):
            deep = operation("not", deep)
        cases.append(raw_program(states={"observe": [{"when": deep, "intent": {"kind": "release"}}]}))
        for raw in cases:
            with self.subTest(raw=str(raw)[:160]):
                spec, errors = validate_program_spec(raw)
                self.assertIsNone(spec)
                self.assertTrue(errors)
        self.assertIsNone(validate_program_spec('{"schema_version":"x","schema_version":"y"}')[0])

    def test_unvalidated_dataclass_cannot_be_installed(self):
        spec, _ = validate_program_spec(raw_program())
        forged = replace(spec, ttl_frames=900000)
        self.assertFalse(ProgramRuntime().install(forged, FrameStamp(1, 1, 100), FrameStamp(1, 1, 100), 0, "r"))


class ProgramRuntimeTests(unittest.TestCase):
    def test_observation_and_receipt_updates_are_separate(self):
        runtime = installed()
        output = runtime.tick(view(), 0)
        self.assertTrue(is_release_proposal(output.proposal))
        self.assertEqual(dict(runtime.registers), {"seen": 1, "accepted": 0})
        self.assertTrue(runtime.mark_dispatched(output.proposal, 1, True))
        after = runtime.tick(view(104, fresh=False), 0, accepted_receipt(output.proposal))
        self.assertEqual(after.reason, "no_new_observation")
        self.assertEqual(dict(runtime.registers), {"seen": 1, "accepted": 1})
        runtime.tick(view(104, fresh=False), 0, accepted_receipt(output.proposal))
        self.assertEqual(runtime.registers["accepted"], 1)

    def test_undispatched_or_rejected_proposal_never_commits(self):
        runtime = installed()
        output = runtime.tick(view(), 0)
        runtime.tick(view(104, fresh=False), 0, accepted_receipt(output.proposal))
        self.assertEqual(runtime.registers["accepted"], 0)
        self.assertFalse(runtime.mark_dispatched(output.proposal, 1, False))
        released = runtime.tick(view(104, fresh=False), 0)
        self.assertEqual(released.reason, "action_rejected")
        self.assertTrue(is_release_proposal(released.proposal))
        self.assertFalse(runtime.active)

    def test_exact_receipt_replacing_prior_input_is_accepted(self):
        runtime = installed()
        output = runtime.tick(view(), 0)
        runtime.mark_dispatched(output.proposal, 1, True)
        runtime.tick(view(104, fresh=False), 0, accepted_receipt(output.proposal, replaced=True))
        self.assertEqual(runtime.registers["accepted"], 1)
        self.assertTrue(runtime.active)

    def test_duplicate_old_verdict_does_not_cancel_new_pending_dispatch(self):
        for verdict in ({"ok": True, "replaced": True}, {"ok": False, "replaced": False}):
            with self.subTest(verdict=verdict):
                runtime = installed()
                output = runtime.tick(view(), 0)
                runtime.mark_dispatched(output.proposal, 1, True)
                old = {"matched": False, "matched_decision_id": None, "target_frame": 100,
                       "received_frame": 97, "tool": "sequence", "invalid_reason": "duplicate_frame",
                       **verdict}
                result = runtime.tick(view(fresh=False), 0, old)
                self.assertEqual(result.reason, "await_receipt")
                self.assertTrue(runtime.active)
                runtime.tick(view(104, fresh=False), 0, accepted_receipt(output.proposal))
                self.assertEqual(runtime.registers["accepted"], 1)

    def test_new_foreign_receipt_cancels_owner_even_without_replaced_flag(self):
        runtime = installed()
        output = runtime.tick(view(), 0)
        runtime.mark_dispatched(output.proposal, 1, True)
        foreign = accepted_receipt(output.proposal, decision=2, tool="sequence")
        result = runtime.tick(view(104, fresh=False), 0, foreign)
        # The matching successor already owns input. Retire this program but
        # do not erase the successor with a delayed neutral replacement.
        self.assertFalse(result.release_requested)
        self.assertIsNone(result.proposal)
        self.assertFalse(runtime.active)
        self.assertEqual(result.reason, "ownership_changed_after_dispatch")
        self.assertEqual(runtime.registers["accepted"], 0)

    def test_input_failure_on_duplicate_packet_still_releases(self):
        runtime = installed()
        output = runtime.tick(view(), 0)
        runtime.mark_dispatched(output.proposal, 1, True)
        result = runtime.tick(view(fresh=False), 0, {"dropped": [{"code": "input_failed"}]})
        self.assertTrue(result.release_requested)

    def test_bad_receipts_fail_closed_and_release(self):
        changes = [{"ok": False}, {"matched_tool": "click"}, {"target_frame": 108},
                   {"received_frame": 104}, {"dropped": [{"code": "input_failed"}]},
                   {"notice": "reload"}, {"matched_params": {}}, {"source_frame": 96},
                   {"matched": False}, {"invalid_reason": "stale"}]
        for change in changes:
            with self.subTest(change=change):
                runtime = installed()
                output = runtime.tick(view(), 0)
                runtime.mark_dispatched(output.proposal, 1, True)
                result = runtime.tick(view(108, fresh=False), 0, accepted_receipt(output.proposal, **change))
                self.assertTrue(result.release_requested)
                self.assertEqual(runtime.registers["accepted"], 0)
                self.assertFalse(runtime.active)

    def test_frozen_receipt_params_keep_semantic_equality(self):
        runtime = installed()
        output = runtime.tick(view(), 0)
        runtime.mark_dispatched(output.proposal, 1, True)
        receipt_view = view(104, fresh=False, inputs={"receipt": accepted_receipt(output.proposal)})
        runtime.tick(receipt_view, 0, receipt_view.input_state["receipt"])
        self.assertEqual(runtime.registers["accepted"], 1)

    def test_dispatch_binds_host_checked_normalization_and_copies_parameters(self):
        runtime = installed()
        output = runtime.tick(view(), 0)
        # This fixture tests the controller/runtime contract, not gga's validator:
        # accepted_exact certifies the host's previously checked normalization.
        normalized = {"steps": [{"keys": [], "buttons": [], "duration_ms": 0}]}
        snapshot = deepcopy(normalized)
        self.assertTrue(runtime.mark_dispatched(output.proposal, 1, True, dispatched_params=normalized))
        normalized["steps"][0]["keys"].append("d")
        runtime.tick(view(104, fresh=False), 0, accepted_receipt(output.proposal, matched_params=snapshot))
        self.assertEqual(runtime.registers["accepted"], 1)
        self.assertTrue(runtime.active)

    def test_parameter_snapshot_cannot_authorize_a_rejected_dispatch(self):
        runtime = installed()
        output = runtime.tick(view(), 0)
        self.assertFalse(runtime.mark_dispatched(output.proposal, 1, False,
                                                 dispatched_params=output.proposal.action_params()))
        released = runtime.tick(view(104, fresh=False), 0, accepted_receipt(output.proposal))
        self.assertTrue(released.release_requested)
        self.assertEqual(runtime.registers["accepted"], 0)

    def test_new_picture_recomputes_condition_and_duplicate_does_not(self):
        raw = raw_program(states={"observe": [
            {"when": operation("lt", {"metric": "hero_cx"}, .5), "intent": {"kind": "release"},
             "observe_set": {"seen": 1}},
            {"when": True, "intent": {"kind": "release"}, "observe_set": {"seen": 2}},
        ]})
        runtime = installed(raw)
        first = runtime.tick(view(metrics={"hero_cx": .2}), 0)
        runtime.mark_dispatched(first.proposal, 1, True)
        second = runtime.tick(view(104, metrics={"hero_cx": .8}), 0, accepted_receipt(first.proposal))
        self.assertEqual(runtime.registers["seen"], 2)
        runtime.mark_dispatched(second.proposal, 2, True)
        runtime.tick(view(108, fresh=False, metrics={"hero_cx": .2}), 0,
                     accepted_receipt(second.proposal, source=104, decision=2))
        self.assertEqual(runtime.registers["seen"], 2)

    def test_unknown_numeric_evidence_never_becomes_zero(self):
        raw = raw_program(states={"observe": [{"when": operation("lt", {"metric": "hero_cx"}, .5),
                                                "intent": {"kind": "release"}, "observe_set": {"seen": 1}}]})
        for value in (None, float("nan"), float("inf")):
            with self.subTest(value=value):
                runtime = installed(raw)
                result = runtime.tick(view(metrics={"hero_cx": value}), 0)
                self.assertIsNone(result.proposal)
                self.assertEqual(runtime.registers["seen"], 0)

    def test_live_target_distance_is_bounded_and_stale_source_is_unknown(self):
        def target(kind, x, source):
            return TargetHandle(kind, kind, "", x, .5, .05, .05, .9, 120, source_frame=source)
        expr = operation("distance", {"target": {"kind": "hero"}, "field": "cx"}, .5,
                         {"target": {"kind": "hazard", "order": "nearest_hero"}, "field": "cx"}, .5)
        raw = raw_program(states={"observe": [{"when": operation("lt", expr, .25),
                                                "intent": {"kind": "release"}, "observe_set": {"seen": 1}}]})
        for source, expected in ((100, 1), (96, 0)):
            runtime = installed(raw)
            runtime.tick(view(targets=(target("hero", .4, 100), target("hazard", .5, source))), 0)
            self.assertEqual(runtime.registers["seen"], expected)

    def test_transaction_rolls_back_when_later_update_invalid(self):
        raw = raw_program()
        raw["states"]["observe"][0]["accepted_set"] = {"accepted": 1000}
        runtime = installed(raw)
        output = runtime.tick(view(), 0)
        self.assertEqual(output.reason, "register_bounds")
        self.assertEqual(dict(runtime.registers), {"seen": 0, "accepted": 0})
        self.assertTrue(is_release_proposal(output.proposal))

    def test_invalid_cadence_does_not_partially_commit(self):
        runtime = installed()
        result = runtime.tick(view(inputs={"grid_frames": None}), 0)
        self.assertTrue(result.release_requested)
        self.assertEqual(runtime.registers["seen"], 0)

    def test_scene_episode_document_and_clock_changes_release_even_stale_image(self):
        for changed, document in ((view(100, scene=2, fresh=False), 0),
                                  (view(100, episode=2, fresh=False), 0), (view(fresh=False), 1),
                                  (view(96, fresh=False), 0)):
            with self.subTest(stamp=changed.stamp, document=document):
                runtime = installed()
                runtime.tick(view(), 0)
                result = runtime.tick(changed, document)
                self.assertTrue(is_release_proposal(result.proposal))
                self.assertFalse(runtime.active)
        runtime = installed()
        runtime.tick(view(), 0)
        result = runtime.tick(view(fresh=False, metrics={"elapsed_s": 1}), 0)
        self.assertEqual(result.reason, "time_regression")

    def test_wall_deadline_and_frame_deadline_run_before_visual_dedup(self):
        now = [10.]
        runtime = installed(raw_program(max_wall_s=.1), clock=lambda: now[0])
        runtime.tick(view(), 0)
        now[0] = 10.2
        self.assertEqual(runtime.tick(view(fresh=False), 0).reason, "timeout")
        runtime = installed(raw_program(ttl_frames=8))
        runtime.tick(view(), 0)
        self.assertEqual(runtime.tick(view(108, fresh=False), 0).reason, "timeout")

    def test_missing_receipt_times_out_and_releases(self):
        runtime = installed()
        output = runtime.tick(view(), 0)
        runtime.mark_dispatched(output.proposal, 1, True)
        self.assertEqual(runtime.tick(view(112, fresh=False), 0).reason, "receipt_timeout")

    def test_old_result_rejection_preserves_live_program(self):
        runtime = installed()
        original = runtime.spec
        self.assertFalse(runtime.install(original, FrameStamp(1, 1, 96), FrameStamp(1, 1, 104), 0, "older"))
        self.assertFalse(runtime.install(original, FrameStamp(1, 1, 104), FrameStamp(1, 1, 104), 1, "wrong-doc",
                                         source_document_epoch=0))
        self.assertIs(runtime.spec, original)
        self.assertFalse(runtime.install(original, FrameStamp(1, 1, 100), FrameStamp(1, 1, 300), 0, "expired"))

    def test_replacement_releases_before_new_program_runs(self):
        runtime = installed()
        old = runtime.tick(view(), 0)
        runtime.mark_dispatched(old.proposal, 1, True)
        spec = runtime.spec
        self.assertTrue(runtime.install(spec, FrameStamp(1, 1, 104), FrameStamp(1, 1, 104), 0, "new"))
        result = runtime.tick(view(104), 0)
        self.assertEqual(result.reason, "replacement")
        self.assertTrue(is_release_proposal(result.proposal))
        self.assertEqual(runtime.registers["seen"], 0)
        self.assertTrue(runtime.active)

    def test_handoff_preserves_new_spec_and_waits_for_a_new_picture(self):
        runtime = installed()
        old = runtime.tick(view(), 0)
        runtime.mark_dispatched(old.proposal, 1, True)
        spec, errors = validate_program_spec(raw_program(ttl_frames=100))
        self.assertFalse(errors)
        self.assertTrue(runtime.install(spec, FrameStamp(1, 1, 104), FrameStamp(1, 1, 104), 0, "new"))
        self.assertTrue(runtime.require_handoff_release())
        # Coalesce the install replacement and prior owner's cleanup into one
        # neutral dispatch; an old receipt cannot change the newly installed state.
        result = runtime.tick(view(104), 0, accepted_receipt(old.proposal))
        self.assertEqual(result.reason, "owner_handoff")
        self.assertTrue(is_release_proposal(result.proposal))
        self.assertIs(runtime.spec, spec)
        self.assertEqual(runtime.state, "observe")
        self.assertEqual(dict(runtime.registers), {"seen": 0, "accepted": 0})
        self.assertFalse(runtime.stats()["pending_dispatch"])
        self.assertFalse(runtime.mark_dispatched(result.proposal, 2, True))
        self.assertEqual(runtime.tick(view(104, fresh=False), 0).reason, "no_new_observation")
        self.assertEqual(runtime.tick(view(104), 0).reason, "no_new_observation")
        following = runtime.tick(view(108), 0)
        self.assertEqual(following.reason, "proposed")
        self.assertEqual(dict(runtime.registers), {"seen": 1, "accepted": 0})

    def test_terminal_revoke_cannot_be_revived_by_handoff_or_repeated_receipt(self):
        runtime = installed()
        pending = runtime.tick(view(), 0)
        runtime.mark_dispatched(pending.proposal, 1, True)
        self.assertTrue(runtime.revoke("episode_terminal").release_requested)
        self.assertFalse(runtime.require_handoff_release())
        for current in (view(fresh=False), view(104, fresh=False), view(104)):
            self.assertEqual(runtime.tick(current, 0, accepted_receipt(pending.proposal)).reason, "inactive")
        self.assertEqual(runtime.registers["accepted"], 0)
        self.assertFalse(runtime.stats()["pending_dispatch"])

    def test_keep_requires_exact_owned_live_inputs(self):
        runtime = installed(raw_program(states={"observe": [{"when": True, "intent": {"kind": "keep"}}]}))
        result = runtime.tick(view(inputs={"keys": ("d",)}), 0)
        self.assertEqual(result.reason, "keep_without_owned_lease")
        self.assertTrue(result.release_requested)

    def test_operation_limit_rolls_back_and_releases(self):
        runtime = installed(max_operations=1)
        result = runtime.tick(view(), 0)
        self.assertEqual(result.reason, "evaluation_budget")
        self.assertEqual(runtime.registers["seen"], 0)
        self.assertTrue(result.release_requested)

    def test_consult_is_a_typed_handoff_and_release(self):
        runtime = installed(raw_program(states={"observe": [{"when": True, "intent": {"kind": "consult"}}]}))
        result = runtime.tick(view(), 0)
        self.assertTrue(result.request_consult)
        self.assertTrue(result.release_requested)
        self.assertFalse(runtime.active)

    def test_thirty_two_episode_resets_leave_no_registers_or_pending_receipt(self):
        runtime = installed()
        spec = runtime.spec
        for episode in range(1, 33):
            runtime.reset()
            stamp = FrameStamp(episode, 1, 100)
            self.assertTrue(runtime.install(spec, stamp, stamp, 0, f"episode-{episode}"))
            result = runtime.tick(view(episode=episode), 0)
            runtime.mark_dispatched(result.proposal, episode, True)
            self.assertEqual(runtime.registers["seen"], 1)
            self.assertEqual(runtime.registers["accepted"], 0)
            self.assertEqual(runtime.counts["installed"], 1)
        runtime.reset()
        self.assertEqual(dict(runtime.registers), {})
        self.assertFalse(runtime.stats()["pending_dispatch"])
        self.assertFalse(runtime.active)

    def test_missing_control_witness_fails_before_protocol_scheduling(self):
        runtime = installed(raw_program(states={"observe": [{"when": True, "intent": {
            "kind": "control", "control": "move_right", "frames": 2}}]}))
        result = runtime.tick(view(inputs={"verified_controls": {}}), 0)
        self.assertEqual(result.reason, "control_unverified")
        self.assertTrue(result.release_requested)

    @unittest.skipUnless(HAS_GGA, "real official gga package is required for scheduler validation")
    def test_control_lease_uses_actual_official_schedule_and_rechecks_release(self):
        from src.game_compiler.skills import program_timing
        from gga.protocol import validate

        runtime = installed(raw_program(states={"observe": [{"when": True, "intent": {
            "kind": "control", "control": "move_right", "frames": 2}}]}))
        current = view(inputs={"keys": ("d",)})
        result = runtime.tick(current, 0)
        self.assertEqual(result.reason, "proposed")
        proposal = result.proposal
        self.assertEqual(validate(proposal.tool, proposal.action_params(), *current.viewport), proposal.action_params())
        self.assertEqual(program_timing(current, proposal.tool, proposal.action_params(), 104)[0], proposal.lease_frames)
        self.assertEqual(proposal.action_params()["steps"][-1], {"keys": [], "buttons": [], "duration_frames": 0})

    @unittest.skipUnless(HAS_GGA, "real official gga package is required for scheduler validation")
    def test_ui_pointer_uses_host_target_without_inventing_button_control(self):
        from gga.protocol import validate

        target = TargetHandle("button", "ui_region", "", .6, .5, .1, .1, .9, 120, source_frame=100)
        runtime = installed(raw_program(states={"observe": [{"when": True, "intent": {
            "kind": "click", "control": "pointer_select", "target": {"kind": "ui_region"}}}]}))
        result = runtime.tick(view(targets=(target,)), 0)
        self.assertEqual(result.proposal.tool, "click")
        self.assertEqual(validate("click", result.proposal.action_params(), 160, 120),
                         {"x": 96, "y": 60, "button": "left"})


if __name__ == "__main__":
    unittest.main()
