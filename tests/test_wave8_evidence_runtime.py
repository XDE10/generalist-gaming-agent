"""Wave 8 evidence lifetimes, action-scoped macros and consultation budgets."""
from dataclasses import replace
import unittest

from test_ggc_compiler_integration import make_observation, make_screen, perception

from src.action_ledger import ActionLedger
from src.game_compiler.compiler import HeuristicCompilerBackend
from src.game_compiler.contracts import CompileRequest, FrameStamp, FrameView, TargetHandle, TriState
from src.game_compiler.dsl import ALLOWED_FACTS, FACT_REGISTRY
from src.game_compiler.evidence import EVIDENCE_TTL, current_record, evidence_record, verified_control
from src.game_compiler.frame_view import FrameViewBuilder
from src.game_compiler.macro import MacroRuntime
from src.game_compiler.router import UUBRRouter
from src.game_compiler.skills import SKILL_CATALOG, SkillExecutor
from src.ui_bootstrap import UIBootstrapEngine


def _record(field, stamp, **payload):
    return evidence_record(field, stamp, payload, confidence=.93, provenance=("visible_and_receipted",))


def _view(stamp, targets=(), evidence=None, **facts):
    return FrameView(
        stamp, (320, 180), frozenset({"mouse", "keyboard"}), targets,
        {"gameplay_confirmed": TriState.TRUE, "hazard_imminent": TriState.FALSE,
         "animation_active": TriState.FALSE, "input_effect_seen": TriState.UNKNOWN,
         "running_program_safe": TriState.TRUE, **facts},
        {},
        {"keys": (), "buttons": (), "program": (), "grid_frames": 4, "pointer_known": True,
         "allowed_click_buttons": ("left",), **(evidence or {})},
    )


class EvidenceLifetimeTests(unittest.TestCase):
    def test_each_ttl_uses_source_and_rejects_inflation_or_mismatched_epochs(self):
        self.assertEqual(dict(EVIDENCE_TTL), {
            "verified_controls": 40, "grid_evidence": 8, "drive_evidence": 4, "jump_evidence": 4,
            "phase_evidence": 4, "hover_evidence": 4, "aim_evidence": 2, "drag_evidence": 4,
        })
        source = FrameStamp(2, 4, 20)
        for field, ttl in EVIDENCE_TTL.items():
            with self.subTest(field=field):
                proof = _record(field, source)
                self.assertEqual(proof["valid_until_frame"], 20 + ttl)
                self.assertTrue(current_record(proof, field, replace(source, frame=20 + ttl)))
                self.assertFalse(current_record(proof, field, replace(source, frame=21 + ttl)))
                self.assertFalse(current_record(proof, field, replace(source, frame=19)))
                self.assertFalse(current_record(proof, field, replace(source, scene_epoch=5)))
                self.assertFalse(current_record(proof, field, replace(source, episode_epoch=3)))
                self.assertFalse(current_record(dict(proof, valid_until_frame=300), field, source))
                self.assertFalse(current_record(dict(proof, episode_epoch=None), field, source))
                self.assertFalse(current_record(dict(proof, confidence=float("nan")), field, source))

    def test_fresh_control_envelope_cannot_extend_an_individual_control(self):
        source, current = FrameStamp(1, 1, 12), FrameStamp(1, 1, 53)
        rows = {"move_left": _record("verified_controls", source, key="ArrowLeft"),
                "move_right": _record("verified_controls", current, key="ArrowRight")}
        controls = {"verified_controls": _record("verified_controls", current, controls=rows)}
        self.assertIsNone(verified_control(controls, current, "move_left"))
        self.assertEqual(verified_control(controls, current, "move_right"), "ArrowRight")

    def test_hover_leased_to_next_grid_with_same_epoch(self):
        source = FrameStamp(1, 2, 20)
        target = TargetHandle("button_1", "ocr_button", "Info", .5, .45, .12, .09, .91, 36, 2, 1)
        proof = _record("hover_evidence", source, target_handle=target.handle_id, hover_safe=True)
        runtime = SkillExecutor(require_online_evidence=True)
        for stamp, accepted in ((replace(source, frame=24), True), (replace(source, frame=25), False),
                                (replace(source, scene_epoch=3), False), (replace(source, episode_epoch=2), False)):
            with self.subTest(stamp=stamp):
                view = _view(stamp, (target,), {"hover_evidence": proof})
                action = runtime.propose("hover_and_scroll", view, {"operation": "hover"}, target_handle=target.handle_id)
                self.assertEqual(not action.abstained, accepted)

    def test_declared_facts_are_total_and_explicitly_produced(self):
        self.assertEqual(ALLOWED_FACTS, set(FACT_REGISTRY))
        self.assertEqual({name for name, definition in FACT_REGISTRY.items() if definition.wire_key != name}, set())
        ledger, boot, builder = ActionLedger(), UIBootstrapEngine(), FrameViewBuilder()
        boot.active = False
        obs = make_observation(4)
        ledger.on_observation(obs)
        view = builder.build(obs, ledger, perception(4), None, boot, make_screen())
        self.assertEqual(set(view.facts), ALLOWED_FACTS)
        active = {key: definition for key, definition in FACT_REGISTRY.items() if definition.status == "active"}
        self.assertTrue(all(d.producer in ("FrameViewBuilder", "OnlineEvidenceExtractor") and d.consumers
                            for d in active.values()))
        self.assertEqual(view.facts["gameplay_confirmed"], TriState.TRUE)
        self.assertTrue(all(view.facts[key] == TriState.UNKNOWN for key, definition in FACT_REGISTRY.items()
                            if definition.status == "reserved"))

    def test_local_short_lived_aim_closes_only_for_its_own_action_after_target_expiry(self):
        stamp = FrameStamp(1, 1, 20)
        target = TargetHandle("moving", "hazard", "target", .6, .5, .08, .08, .92, 28,
                              vx=.12, vy=0., source_frame=20)
        proof = _record("aim_evidence", stamp, handles=("moving",))
        start = _view(stamp, (target,), {"aim_evidence": proof}, input_effect_seen=TriState.TRUE)
        payload = {"handle_id": "moving", "kind": "hazard", "visible": True, "episode_epoch": 1,
                   "scene_epoch": 1, "expires_at_frame": 28, "vx": .12, "vy": 0.}
        request = CompileRequest("req", stamp, "", "", start.viewport, start.facts,
                                 (payload,), (), SKILL_CATALOG, capabilities=start.capabilities,
                                 evidence={"aim_evidence": proof, "grid_frames": 4})
        backend = HeuristicCompilerBackend()
        self.assertIsNone(backend.compile_action(replace(request, stamp=replace(stamp, frame=24))))
        plan = backend.compile_action(request)
        self.assertEqual([step.op for step in plan.primary.steps], ["call_skill", "observe_until"])
        runtime = MacroRuntime(SkillExecutor(require_online_evidence=True))
        self.assertTrue(runtime.start(plan, start, expires_at_frame=29))
        pulse = runtime.tick(start, {})
        self.assertEqual(pulse.skill_id, "aim_and_fire")
        self.assertTrue(runtime.mark_dispatched(pulse, 7))
        self.assertEqual(runtime.tick(_view(replace(stamp, frame=24)), {
            "ok": True, "matched": True, "matched_tool": "sequence",
            "source_frame": 20, "target_frame": 24, "matched_decision_id": 7,
        }).tool, "skip")
        earlier = _view(replace(stamp, frame=28), input_effect_seen=TriState.TRUE)
        self.assertEqual(runtime.tick(earlier, {}, effect_decisions=frozenset({8})).tool, "skip")
        self.assertEqual(runtime.complete_count, 0)
        after = _view(replace(stamp, frame=32), input_effect_seen=TriState.TRUE)
        self.assertIsNone(runtime.tick(after, {}, effect_decisions=frozenset({7})))
        self.assertEqual(runtime.effect_outcome, (7, True))


class ConsultationBudgetTests(unittest.TestCase):
    def test_normal_slots_and_gpu_leave_reserve_for_safe_emergencies(self):
        router = UUBRRouter(cooldown_frames=1)
        self.assertEqual((router.max_consults_per_episode, router.max_gpu_seconds_per_episode), (16, 6.))
        self.assertEqual((router.normal_consult_limit, router.normal_gpu_limit), (12, 4.5))
        for frame in range(12):
            stamp = FrameStamp(1, 1, frame)
            self.assertEqual(router.route(_view(stamp), (), has_valid_macro=False).mode, "REQUEST_COMPILE")
            self.assertTrue(router.mark_dispatched(frame))
            self.assertTrue(router.mark_finished(stamp, stamp, .25))
        stamp = FrameStamp(1, 1, 12)
        self.assertEqual(router.route(_view(stamp), (), has_valid_macro=False).mode, "REACTIVE")
        urgent = _view(stamp, plan_failed=TriState.TRUE)
        self.assertEqual(router.route(urgent, (), has_valid_macro=False).reason, "emergency_consult")
        hazard = _view(stamp, plan_failed=TriState.TRUE, hazard_imminent=TriState.TRUE)
        self.assertEqual(router.route(hazard, (), has_valid_macro=False).reason, "high_urgency_local_skill")
        self.assertEqual(router.route(urgent, (), has_valid_macro=False, measured_gpu_seconds=6).mode, "REACTIVE")
