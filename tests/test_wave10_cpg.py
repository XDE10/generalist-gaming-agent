"""Wave 10 controller regressions and deterministic NumPy collision scenes."""

from __future__ import annotations

import math
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.action_ledger import ActionLedger
from src.chimera_agent import ChimeraAgent
from src.game_compiler.contracts import ActionProposal, FrameStamp, FrameView, TargetHandle, TriState
from src.game_compiler.controller import CompilerController
from src.game_compiler.evidence import evidence_record
from src.game_compiler.policy_engine import PolicyDecision, PolicyExecutor, PolicyWorldState, compile_heuristic_policy
from src.game_compiler.progress import ProgressEvent
from src.neural_virtual_mod import NeuralVirtualMod, StaticProposal, TrackedEntity, VirtualModState


VIEWPORT = (200, 200)
STAMP = FrameStamp(1, 1, 4)
GGA_ROOT = Path(os.environ.get("GGA_ROOT", Path(__file__).resolve().parents[1] / "data"))
HAS_GGA = (GGA_ROOT / "gga" / "protocol.py").is_file()
if HAS_GGA and str(GGA_ROOT) not in sys.path:
    sys.path.insert(0, str(GGA_ROOT))


def _view(*, stamp=STAMP, targets=(), facts=None, inputs=None):
    return FrameView(
        stamp, VIEWPORT, frozenset({"keyboard", "mouse"}), targets,
        {
            "gameplay_confirmed": TriState.TRUE,
            "hazard_imminent": TriState.FALSE,
            "scene_changed": TriState.FALSE,
            "hero_locked": TriState.TRUE,
            "running_program_safe": TriState.TRUE,
            "animation_active": TriState.FALSE,
            **(facts or {}),
        },
        {},
        {
            "grid_frames": 4, "fps": 20, "keys": (), "buttons": (), "program": (), "pointer": None,
            "keys_known": True, "buttons_known": True, "program_known": True, "pointer_known": True,
            "allowed_move_keys": ("a", "d"), "allowed_click_buttons": ("left",),
            **(inputs or {}),
        },
    )


def _state(*, frame=STAMP.frame, entities=(), hero_id=None, alerts=(), static_proposals=()):
    return VirtualModState(
        frame_idx=frame, elapsed_s=frame / 20, width=VIEWPORT[0], height=VIEWPORT[1],
        perception_mode="TRACKING", bg_vx=0, bg_vy=0, camera_causal_score=0,
        entities=list(entities), hero_id=hero_id, ttc_alerts=list(alerts), motion_ratio=0.01,
        scene_cut=False, death_suspected=False, respawn_suspected=False,
        camera_confidence=0.9, hazard_candidates_count=sum(e.is_hazard_candidate for e in entities),
        process_ms=0, picture_frame=frame, static_proposals=list(static_proposals), scene_hash="abc",
    )


def _entity(eid, xy, velocity=(0, 0), **attributes):
    x, y = np.asarray(xy, dtype=float) / VIEWPORT
    vx, vy = np.asarray(velocity, dtype=float) / VIEWPORT
    return replace(TrackedEntity(eid, x, y, vx, vy, .04, .04, .0016, (0, 0, 0), age=4), **attributes)


def _target(kind, stamp=STAMP):
    return TargetHandle(
        kind, kind, "Continue" if kind == "ocr_button" else "unlabelled",
        .75, .65, .12, .08, .98, stamp.frame + 8, stamp.scene_epoch, stamp.episode_epoch,
        source_frame=stamp.frame,
    )


def _world(**overrides):
    world = PolicyWorldState(
        frame=4, cadence=4, viewport_wh=VIEWPORT, hero_xy=np.array([80., 80.]), hero_vel=np.zeros(2),
        verified_controls={}, threats=np.zeros((0, 5)), rewards=np.zeros((0, 3)), static_targets=(),
        hud_slope=0, min_ttc_frames=math.inf, modal_open=False, awaiting_commit=False,
        grid_hash=1, grid_valid_dirs={}, scene_hash=1, facts={},
    )
    return replace(world, **overrides)


def _pulse(key="d", *, frames=2, evidence="cpg:constant_velocity:advance"):
    return ActionProposal("sequence", {"steps": [
        {"keys": [key], "duration_frames": frames}, {"keys": [], "duration_frames": 0},
    ]}, frames, evidence)


def _observation(frame, *, dropped=()):
    return SimpleNamespace(
        frame=frame, elapsed_s=frame / 20, image=b"", frames=[], history=[],
        info={"width": VIEWPORT[0], "height": VIEWPORT[1], "grid_frames": 4, "fps": 20},
        held={"keys": [], "buttons": [], "pointer": None}, program=[],
        last_action={"dropped": list(dropped)} if dropped else {},
    )


class PolicyContractsTests(unittest.TestCase):
    def test_facts_have_three_distinct_truth_values(self):
        from src.game_compiler.policy_engine import fact_is_false, fact_is_true, fact_is_unknown

        for values, expected in (
            ((TriState.TRUE, "TRUE", True), (True, False, False)),
            ((TriState.FALSE, "FALSE", False), (False, True, False)),
            ((TriState.UNKNOWN, "UNKNOWN", None), (False, False, True)),
        ):
            for value in values:
                with self.subTest(value=value, type=type(value)):
                    facts = dict.fromkeys(("animation_active", "hazard_imminent", "on_ground", "phase_window_ready"), value)
                    self.assertEqual(tuple(check(facts, "hazard_imminent") for check in (
                        fact_is_true, fact_is_false, fact_is_unknown,
                    )), expected)
                    world = _world(facts=facts, verified_controls={"jump": {"key": "w"}, "move_left": {"key": "a"}})
                    spec = compile_heuristic_policy(world)
                    self.assertEqual(spec.model_class, "turn_based" if expected[0] else "constant_velocity")
                    self.assertEqual([rule.id for rule in spec.rules], ["p0_evade"] if expected[0] else [])
                    danger_spec = compile_heuristic_policy(_world(facts={"hazard_imminent": True}), "constant_velocity")
                    decision = PolicyExecutor().step(world, danger_spec)
                    self.assertEqual(decision.rule_id == "p0_evade", expected[0])
                    kinematic = replace(compile_heuristic_policy(world, "kinematic"), rules=())
                    jump = PolicyExecutor().step(world, kinematic)
                    self.assertEqual(jump.reason == "platform_jump", expected[0])
        self.assertTrue(fact_is_unknown({}, "hazard_imminent"))

    def test_missing_roles_abstain_for_each_keyboard_policy(self):
        for model, fields in (
            ("constant_velocity", {"facts": {"hazard_imminent": True}}),
            ("grid", {"grid_valid_dirs": {"right": 2}}),
            ("kinematic", {"facts": {"on_ground": True, "phase_window_ready": True}}),
            ("incremental", {}),
            ("ui_stack", {"modal_open": True}),
        ):
            with self.subTest(model=model):
                world = _world(verified_controls={"unrelated": {"key": "q"}}, **fields)
                decision = PolicyExecutor().step(world, compile_heuristic_policy(world, model))
                self.assertEqual(decision.tool, "skip")
                self.assertEqual(decision.params, {})

    def test_constant_velocity_tie_preserves_current_motion(self):
        world = _world(verified_controls={"move_left": {"key": "a"}, "move_right": {"key": "d"}})
        decision = PolicyExecutor().step(world, compile_heuristic_policy(world, "constant_velocity"))
        self.assertFalse(any(step.get("keys") for step in decision.params.get("steps", ())))

    def test_grid_walks_through_explored_nodes_to_nearest_frontier(self):
        world = _world(
            grid_valid_dirs={"right": 2, "up": 3},
            grid_adjacency={2: {"left": 1}, 3: {"down": 1, "right": 4}, 4: {"left": 3, "up": 5}},
            verified_controls={"move_right": {"key": "d"}, "move_left": {"key": "a"},
                               "move_up": {"key": "w"}, "move_down": {"key": "s"}},
        )
        executor = PolicyExecutor()
        executor.visited_hashes.update({1, 2, 3, 4})
        spec = compile_heuristic_policy(world, "grid")
        for node, key, dirs in ((1, "w", world.grid_valid_dirs), (3, "d", world.grid_adjacency[3]),
                                (4, "w", world.grid_adjacency[4])):
            decision = executor.step(replace(world, grid_hash=node, grid_valid_dirs=dirs), spec)
            self.assertEqual(decision.tool, "sequence")
            self.assertEqual(decision.params["steps"][0]["keys"], [key])
            self.assertEqual(decision.params["steps"][-1]["keys"], [])
        empty = replace(world, grid_valid_dirs={}, grid_adjacency={})
        self.assertEqual(PolicyExecutor().step(empty, spec).tool, "skip")


class FirstContactAndShieldTests(unittest.TestCase):
    def test_analytic_contact_is_before_closest_approach(self):
        from src.game_compiler.policy_engine import _min_ttc_for_action
        from src.game_compiler.safety_shield import first_contact_time

        self.assertAlmostEqual(first_contact_time(np.array([24., 0.]), np.array([-40., 0.]), 12.), .30)
        self.assertEqual(first_contact_time(np.array([4., 0.]), np.zeros(2), 12.), 0.)
        self.assertAlmostEqual(first_contact_time(np.array([24., 12.]), np.array([-40., 0.]), 12.), .60)
        self.assertTrue(math.isinf(first_contact_time(np.array([24., 13.]), np.array([-40., 0.]), 12.)))
        self.assertTrue(math.isinf(first_contact_time(np.array([24., 0.]), np.array([40., 0.]), 12.)))
        threats = np.array([[104., 80., -2., 0., 12.]])
        self.assertAlmostEqual(_min_ttc_for_action(np.array([80., 80.]), np.zeros(2), threats, np.zeros(2), 13, 0), 6.)

        mod = NeuralVirtualMod()
        hero = _entity(1, (80, 80), w=.042, h=0., causal_score=.9)
        threat = _entity(2, (104, 80), (-40, 0), w=.042, h=0.)
        mod._tracks = {hero.eid: hero, threat.eid: threat}
        hero_id, alerts = mod._compute_hero_and_ttc(VIEWPORT)
        self.assertEqual(hero_id, hero.eid)
        self.assertEqual([alert[0] for alert in alerts], [threat.eid])
        self.assertAlmostEqual(alerts[0][1], .30)

    def test_numpy_arcade_vetoes_all_144_predictable_contacts(self):
        from src.game_compiler.safety_shield import SafetyShield

        rng = np.random.default_rng(10)
        hero_xy = np.array([80., 80.])
        hero = _entity(1, hero_xy)
        button = _target("ocr_button")
        view = _view(targets=(button,))
        controls = {"move_right": {"key": "d"}, "move_left": {"key": "a"}}
        contact_radius = np.hypot(hero.w * VIEWPORT[0], hero.h * VIEWPORT[1]) + .018 * min(VIEWPORT)
        world = _world(
            verified_controls=controls, rewards=np.array([[130., 80., 1.]]), grid_valid_dirs={"right": 2},
            modal_open=True,
            static_targets=({"id": button.handle_id, "x": 150, "y": 130, "clickable": True},),
        )
        for model in ("turn_based", "incremental", "constant_velocity", "kinematic", "grid", "ui_stack"):
            decision = PolicyExecutor().step(world, compile_heuristic_policy(world, model))
            self.assertIn(decision.tool, {"click", "sequence"})
            if decision.tool == "sequence":
                self.assertEqual(decision.params["steps"][0]["keys"], ["d"])
            action = ActionProposal(decision.tool, decision.params, 2, f"cpg:{model}:{decision.reason}")
            self.assertEqual(SafetyShield.filter(view, _state(entities=(hero,), hero_id=1), action, controls), action)
            for index in range(24):
                t_contact = rng.uniform(.24, .43)
                speed = rng.uniform(38., 65.)
                angle = rng.uniform(-.08, .08)
                direction = np.array([np.cos(angle), np.sin(angle)])
                threat_xy = hero_xy + direction * (contact_radius + speed * t_contact)
                velocity = -direction * speed
                self.assertAlmostEqual(np.linalg.norm(threat_xy + velocity * t_contact - hero_xy), contact_radius)
                proxy = _entity(2, threat_xy, velocity, is_hazard_candidate=index % 2 == 0)
                alerts = () if proxy.is_hazard_candidate else ((2, t_contact, hero.x, hero.y),)
                state = _state(entities=(hero, proxy), hero_id=1, alerts=alerts)
                with self.subTest(model=model, index=index):
                    filtered = SafetyShield.filter(view, state, action, controls)
                    self.assertNotEqual((filtered.tool, filtered.action_params()), (action.tool, action.action_params()))
                    if filtered.tool == "sequence":
                        self.assertEqual(filtered.action_params()["steps"][0]["keys"], ["a"])
                        self.assertEqual(filtered.action_params()["steps"][-1]["keys"], [])

    def test_unknown_rejects_long_lease_and_blind_click(self):
        from src.game_compiler.safety_shield import SafetyShield

        view = _view(facts={"hero_locked": TriState.UNKNOWN, "scene_changed": TriState.TRUE})
        controls = {"move_right": {"key": "d"}}
        state = replace(_state(), scene_cut=True)
        for action in (_pulse(frames=12), ActionProposal("click", {"x": 80, "y": 80, "button": "left"}, 2, "macro")):
            with self.subTest(tool=action.tool):
                filtered = SafetyShield.filter(view, state, action, controls)
                self.assertIn(filtered.tool, {"wait", "skip", "sequence"})
                self.assertLessEqual(filtered.lease_frames, 3)

    def test_pre_grid_contact_releases_and_later_contact_enables_verified_evade(self):
        from src.game_compiler.safety_shield import SafetyShield

        view = _view(inputs={"keys": ("d",), "program": ({
            "start_frame": 4, "end_frame": 7, "keys": ("d",), "buttons": (), "x": None, "y": None,
        },)})
        hero = _entity(1, (80, 80), (80, 0))
        near = _entity(2, (104, 80), is_hazard_candidate=True)
        far = _entity(2, (120, 80), (-28, 0), is_hazard_candidate=True)
        controls = {"move_left": {"key": "a"}, "move_right": {"key": "d"}}
        release = SafetyShield.filter(view, _state(entities=(hero, near), hero_id=1), _pulse(), controls)
        self.assertEqual(release.tool, "wait")
        self.assertTrue(release.params.get("release_inputs"))
        evade = SafetyShield.filter(view, _state(entities=(hero, far), hero_id=1), _pulse(), controls)
        self.assertEqual(evade.tool, "sequence")
        self.assertEqual(evade.action_params()["steps"], [{"keys": ["a"], "duration_frames": 2},
                                                         {"keys": [], "duration_frames": 0}])

    def test_unsourced_moving_entity_stays_unclassified(self):
        from src.game_compiler.safety_shield import SafetyShield

        hero = _entity(1, (80, 80))
        unknown = _entity(2, (98, 80), (-40, 0))
        state = _state(entities=(hero, unknown), hero_id=1)
        action = _pulse()
        self.assertEqual(SafetyShield.filter(_view(), state, action, {"move_right": {"key": "d"}}), action)

    def test_new_pulse_can_cause_contact_with_a_stationary_track(self):
        from src.game_compiler.safety_shield import SafetyShield

        hero = _entity(1, (80, 80))
        obstacle = _entity(2, (97, 80), is_hazard_candidate=True)
        state = _state(entities=(hero, obstacle), hero_id=1)
        controls = {"move_left": {"key": "a"}, "move_right": {"key": "d"}}
        away = _pulse("a")
        toward = _pulse("d")
        self.assertEqual(SafetyShield.filter(_view(), state, away, controls), away)
        filtered = SafetyShield.filter(_view(), state, toward, controls)
        self.assertNotEqual(filtered.action_params(), toward.action_params())


class CompilerWaveTenTests(unittest.TestCase):
    def setUp(self):
        self.controller = CompilerController(None)
        self.addCleanup(self.controller.close)

    def test_policy_world_freezes_evidence_and_excludes_unproven_targets(self):
        witness = evidence_record("verified_controls", STAMP, {"key": "d"}, confidence=.95, provenance=("pulse",))
        envelope = evidence_record("verified_controls", STAMP, {"controls": {"move_right": witness}},
                                   confidence=.95, provenance=("pulse",))
        view = _view(targets=(_target("entity"), _target("ocr_button")),
                     inputs={"verified_controls": MappingProxyType(envelope)})
        self.assertIsInstance(view.input_state["verified_controls"]["controls"], MappingProxyType)
        hero = _entity(1, (80, 80))
        hazard = _entity(2, (110, 80), (-40, 0), is_hazard_candidate=True)
        alerted = _entity(3, (80, 115), (0, -40))
        unclassified = _entity(4, (81, 80))
        visual_rect = StaticProposal(11, .24, .63, .15, .1, .015, .99, (10, 20, 30), "ui_rect")
        state = _state(entities=(hero, hazard, alerted, unclassified), hero_id=1,
                       alerts=((3, .4, hero.x, hero.y),), static_proposals=(visual_rect,))
        with patch.object(self.controller._policy_executor, "step") as step:
            step.return_value = PolicyDecision("skip", {}, None, "constant_velocity", "fixture", 0.)
            self.controller._step_cpg_policy(view, state, STAMP)
        step.assert_called_once()
        world = step.call_args.args[0]
        self.assertIs(world.facts["hazard_imminent"], TriState.FALSE)
        self.assertEqual(set(world.verified_controls), {"move_right"})
        self.assertEqual(world.verified_controls["move_right"]["key"], "d")
        np.testing.assert_allclose(world.threats[:, :2], [[110., 80.], [80., 115.]])
        self.assertEqual(world.rewards.size, 0)
        self.assertEqual([t["id"] for t in world.static_targets if t["clickable"]], ["ocr_button"])

    def _tick(self, view, state):
        self.controller.builder.observed_effect = None
        obs = _observation(view.stamp.frame)
        ledger = ActionLedger()
        ledger.on_observation(obs)
        with (patch.object(self.controller.builder, "build", return_value=view),
              patch.object(self.controller.router, "route", return_value=SimpleNamespace(mode="REACTIVE", urgency="MED"))):
            return self.controller.tick(obs, ledger, state, None, SimpleNamespace(_dialogue_steps=[]), None, can_control=True)

    @unittest.skipUnless(HAS_GGA, "official GGA protocol is required for grid dispatch validation")
    def test_live_grid_learns_only_receipted_observed_edges(self):
        from gga.protocol import Action, validate

        def observe(frame, x, directions, events=()):
            stamp = FrameStamp(1, 1, frame)
            hero = _entity(1, (x, 80))
            target = replace(_target("hero", stamp), cx=hero.x, cy=hero.y)
            payloads = {
                "verified_controls": {"controls": {
                    f"move_{direction}": evidence_record("verified_controls", stamp, {"key": key},
                                                         confidence=.95, provenance=("pulse",))
                    for direction, key in (("left", "a"), ("right", "d"))
                }},
                "grid_evidence": {"directions": directions, "actor_handle": target.handle_id},
            }
            inputs = {field: evidence_record(field, stamp, payload, confidence=.95, provenance=("grid",))
                      for field, payload in payloads.items()}
            view = _view(stamp=stamp, targets=(target,), inputs=inputs)
            state = _state(frame=frame, entities=(hero,), hero_id=1)
            with patch.object(self.controller.progress, "observe", return_value=events):
                return self._tick(view, state)

        with patch.dict(os.environ, {"GGC_DISABLE_CPG": "0"}):
            first = observe(4, 80, ("right",))
            self.assertEqual(first.action_params()["steps"][0]["keys"], ["d"])
            self.controller.record_action(first, Action("sequence", validate("sequence", first.action_params(), *VIEWPORT)),
                                          5, shadow=False)
            origin = self.controller._pending_grid.origin.node
            pending = observe(8, 100, ("right",))
            self.assertEqual(pending.tool, "skip")
            self.assertIsNone(self.controller._grid_edges[origin]["right"])
            accepted = ProgressEvent("action_accepted", 0., 1., (4, 8), 5, .99)
            observe(12, 100, ("right",), (accepted,))
            self.assertIsInstance(self.controller._grid_edges[origin]["right"], int)

    @unittest.skipUnless(HAS_GGA, "official GGA protocol is required for lease and dispatch validation")
    def test_ablation_and_validated_dispatch_counts(self):
        controller = self.controller
        candidate = _pulse()
        view = _view()
        state = _state(entities=(_entity(1, (80, 80)),), hero_id=1)
        with patch.object(controller, "_step_cpg_policy", return_value=candidate) as cpg:
            with patch.dict(os.environ, {"GGC_DISABLE_CPG": "1"}):
                self.assertIsNone(self._tick(view, state))
            cpg.assert_not_called()
            with patch.dict(os.environ, {"GGC_DISABLE_CPG": "0"}):
                proposal = self._tick(view, state)
            cpg.assert_called_once()
        self.assertIsNotNone(proposal)
        agent = ChimeraAgent(enable_ocr=False)
        self.addCleanup(agent.close)
        valid = agent._safe_action(proposal.tool, proposal.action_params(), *VIEWPORT, {})
        refused = agent._safe_action("sequence", {"steps": [{"keys": ["invalid key"]}]}, *VIEWPORT, {})
        controller.record_action(proposal, valid, 1, shadow=True)
        controller.record_action(proposal, refused, 2, shadow=False)
        self.assertEqual(controller.stats().get("cpg_dispatched", 0), 0)
        controller.record_action(proposal, valid, 3, shadow=False)
        stats = controller.stats()
        self.assertEqual(stats.get("cpg_dispatched"), 1)
        self.assertEqual(stats.get("proposals_dispatched"), 1)
        self.assertGreaterEqual(stats.get("cpg_lease_rejected", 0), 1)
        self.assertGreaterEqual(stats.get("lease_reject:protocol_validation", 0), 1)
        with (patch.dict(os.environ, {"GGC_DISABLE_CPG": "0"}),
              patch.object(controller, "_step_cpg_policy", return_value=replace(candidate, lease_frames=1))):
            rejected = self._tick(view, state)
        self.assertEqual(rejected.tool, "skip")
        self.assertEqual(controller.stats().get("lease_reject:duration_exceeded"), 1)

    @unittest.skipUnless(HAS_GGA, "official GGA protocol is required for click dispatch validation")
    def test_dispatched_click_trials_persist_cool_down_and_reset_with_scene(self):
        from gga.protocol import Action, validate

        def tick(frame, scene=1):
            stamp = FrameStamp(1, scene, frame)
            view = _view(stamp=stamp, targets=(_target("ocr_button", stamp),))
            state = _state(frame=frame, entities=(_entity(1, (80, 80)),), hero_id=1)
            return self._tick(view, state)

        controller = self.controller
        with (patch.dict(os.environ, {"GGC_DISABLE_CPG": "0"}),
              patch.object(controller._policy_executor, "step", wraps=controller._policy_executor.step) as step):
            candidate = tick(4)
            self.assertEqual(candidate.tool, "click")
            controller.record_action(candidate, Action("click", validate("click", candidate.action_params(), *VIEWPORT)),
                                     1, shadow=False)

            for frame in (8, 12, 16):
                proposal = tick(frame)
                self.assertTrue(proposal is None or proposal.tool != "click")
                target = step.call_args.args[0].static_targets[0]
                self.assertEqual(target["samples"], 1)
                self.assertGreater(target["cooldown_until"], frame)

            retry = tick(20)
            self.assertEqual(retry.tool, "click")
            controller.record_action(retry, Action("click", validate("click", retry.action_params(), *VIEWPORT)),
                                     2, shadow=False)
            effect = ProgressEvent("effect_observed", 0., 1., (20, 24), 2, .95)
            gain = ProgressEvent("score_delta", 0., 6., (20, 24), 2, .95)
            with patch.object(controller.progress, "observe", return_value=(effect, gain)):
                tick(24)
            after_score = step.call_args.args[0].static_targets[0]
            self.assertEqual((after_score["samples"], after_score["delta_score"]), (2, 3.))

            self.assertEqual(tick(28, scene=2).tool, "click")
            fresh = step.call_args.args[0].static_targets[0]
            self.assertEqual((fresh["samples"], fresh["delta_score"], fresh["cooldown_until"]), (0, 0., 0))

    def test_macro_is_shielded_before_lease(self):
        view = _view(targets=(_target("ocr_button"),))
        state = _state(entities=(_entity(1, (80, 80)), _entity(2, (110, 80), (-50, 0), is_hazard_candidate=True)),
                       hero_id=1)
        macro = ActionProposal("click", {"x": 150, "y": 130, "button": "left"}, 2, "macro:click")
        with (patch.object(self.controller.macro, "tick", return_value=macro),
              patch("src.game_compiler.controller.program_lease", return_value=2) as lease):
            final = self._tick(view, state)
        self.assertIsNotNone(final)
        self.assertNotEqual(final.tool, "click")
        self.assertNotIn("click", [call.args[1] for call in lease.call_args_list])


@unittest.skipUnless(HAS_GGA, "official GGA protocol is required for the live agent lifecycle")
class RunMemoryTests(unittest.TestCase):
    def test_agent_keeps_live_run_reference_on_restart_and_new_game(self):
        agent = ChimeraAgent(enable_ocr=False)
        self.addCleanup(agent.close)
        original = agent.run_memory
        self.assertIsNotNone(original)
        self.assertIs(agent.game_memory.run, original)
        agent.game_memory.best_score_observed = 91.
        original.current_score = 23.
        original.visited_grid_hashes = frozenset({1, 2})
        with patch.object(agent.mod, "update", side_effect=lambda obs, **_: _state(frame=obs.frame)):
            agent.step(_observation(8), [])
            agent.step(_observation(12, dropped=({"code": "reload"},)), [])
            restarted = agent.run_memory
            self.assertIs(agent.game_memory.run, restarted)
            self.assertIsNot(restarted, original)
            self.assertEqual((restarted.run_index, restarted.start_frame), (1, 12))
            self.assertEqual(restarted.current_score, 0.)
            self.assertEqual(restarted.visited_grid_hashes, frozenset())
            self.assertEqual(agent.game_memory.best_score_observed, 91.)
            restarted.current_score = 37.
            agent.step(_observation(0), [])
        self.assertIs(agent.game_memory.run, agent.run_memory)
        self.assertIsNot(agent.run_memory, restarted)
        self.assertEqual((agent.run_memory.run_index, agent.run_memory.current_score), (0, 0.))
        self.assertEqual(agent.game_memory.best_score_observed, 0.)


class CarbonWaveTenAuditRegressionTests(unittest.TestCase):
    def test_shield_preserves_optimal_upstream_dodge_and_cold_start_escape(self):
        from src.game_compiler.safety_shield import SafetyShield

        hero = _entity(1, (80, 80))
        threat = _entity(2, (60, 112), (0, -40), is_hazard_candidate=True)
        state = _state(entities=(hero, threat), hero_id=1)
        view = _view()
        dodge = _pulse("d", frames=2, evidence="reflex_dodge")
        controls = {"move_left": {"key": "a"}, "move_right": {"key": "d"}}
        self.assertEqual(SafetyShield.filter(view, state, dodge, controls), dodge)
        self.assertEqual(SafetyShield.filter(view, state, dodge, {}), dodge)

    def test_shield_initial_overlap_allows_escape_and_vetoes_approach(self):
        from src.game_compiler.safety_shield import SafetyShield

        hero = _entity(1, (80, 80))
        overlapping = _entity(2, (88, 80), is_hazard_candidate=True)
        state = _state(entities=(hero, overlapping), hero_id=1)
        controls = {"move_left": {"key": "a"}, "move_right": {"key": "d"}}
        away = _pulse("a")
        toward = _pulse("d")
        self.assertEqual(SafetyShield.filter(_view(), state, away, controls), away)
        vetoed = SafetyShield.filter(_view(), state, toward, controls)
        self.assertEqual(vetoed.tool, "sequence")
        self.assertEqual(vetoed.action_params()["steps"][0]["keys"], ["a"])

    def test_gameplay_card_ocr_and_reused_picture_click_gate(self):
        from src.game_compiler.frame_view import FrameViewBuilder
        from src.game_compiler.safety_shield import SafetyShield

        builder = FrameViewBuilder()
        card_rect = StaticProposal(7, 0.50, 0.52, 0.18, 0.22, 0.0396, 0.95, (40, 40, 60), "ui_rect")
        ocr = SimpleNamespace(
            stamp=SimpleNamespace(episode_epoch=1, menu_epoch=0, source_frame=4),
            boxes=[
                SimpleNamespace(text="SWIFT", cx=0.50, cy=0.52, w=0.10, h=0.05, conf=0.96),
                SimpleNamespace(text="Click or Space to launch", cx=0.50, cy=0.72, w=0.34, h=0.05, conf=0.96),
                SimpleNamespace(text="SCORE: 120", cx=0.50, cy=0.05, w=0.18, h=0.04, conf=0.98),
            ],
        )
        obs = _observation(4)
        ledger = ActionLedger()
        ledger.on_observation(obs)
        state = replace(_state(frame=4, entities=(_entity(1, (80, 80)),), hero_id=1, static_proposals=(card_rect,)),
                        reused_picture=True)
        bootstrap = SimpleNamespace(active=False, bootstrap_uncertain=False, menu_generation=0, _dialogue_steps=[])
        builder.build(obs, ledger, state, ocr, bootstrap, None)
        obs8 = _observation(8)
        ledger.on_observation(obs8)
        state8 = replace(state, frame_idx=8, elapsed_s=8 / 20, picture_frame=8, reused_picture=True)
        view = builder.build(obs8, ledger, state8, ocr, bootstrap, None)
        by_label = {t.label: t.kind for t in view.targets if t.label}
        self.assertEqual(by_label.get("SWIFT"), "ocr_button")
        self.assertEqual(by_label.get("Click or Space to launch"), "ocr_button")
        self.assertEqual(by_label.get("SCORE: 120"), "ocr_text")

        unknown_view = replace(view, facts={**view.facts, "hero_locked": TriState.UNKNOWN})
        swift = next(t for t in view.targets if t.label == "SWIFT")
        click = ActionProposal("click", {"x": round(swift.cx * VIEWPORT[0]), "y": round(swift.cy * VIEWPORT[1]),
                                         "button": "left"}, 2, "cpg:ui_stack:modal_advance")
        self.assertEqual(SafetyShield.filter(unknown_view, state8, click, {}), click)
        stale_state = replace(state8, picture_frame=0)
        self.assertNotEqual(SafetyShield.filter(unknown_view, stale_state, click, {}).tool, "click")

    def test_vlm_backend_reaches_cpg_and_tracks_telemetry(self):
        from src.game_compiler.compiler import VLMCompilerBackend

        class _DummyVLM(VLMCompilerBackend):
            def __init__(self):
                pass

        controller = CompilerController(backend=_DummyVLM())
        self.addCleanup(controller.close)
        self.assertTrue(controller._cpg_enabled)

        witness = evidence_record("verified_controls", STAMP, {"key": "a"}, confidence=.95, provenance=("pulse",))
        envelope = evidence_record("verified_controls", STAMP, {"controls": {"move_left": witness}},
                                   confidence=.95, provenance=("pulse",))
        view = _view(inputs={"verified_controls": MappingProxyType(envelope)})
        hero = _entity(1, (80, 80))
        hazard = _entity(2, (96, 80), (-30, 0), is_hazard_candidate=True)
        state = _state(entities=(hero, hazard), hero_id=1)
        obs = _observation(STAMP.frame)
        ledger = ActionLedger()
        ledger.on_observation(obs)
        unsafe = _pulse("d", frames=2, evidence="cpg:constant_velocity:advance")
        with (patch.dict(os.environ, {"GGC_DISABLE_CPG": "0"}),
              patch.object(controller.builder, "build", return_value=view),
              patch.object(controller.router, "route", return_value=SimpleNamespace(mode="REACTIVE", urgency="MED")),
              patch.object(controller, "_step_cpg_policy", wraps=controller._step_cpg_policy) as spy,
              patch.object(controller.macro, "tick", return_value=unsafe)):
            out = controller.tick(obs, ledger, state, None, SimpleNamespace(_dialogue_steps=[]), None, can_control=True)
            self.assertIsNotNone(out)
            controller._step_cpg_policy(view, state, STAMP)
            self.assertGreaterEqual(spy.call_count, 1)
        stats = controller.stats()
        self.assertEqual(stats.get("first_verified_control_frame"), STAMP.frame)
        self.assertTrue(any(k.startswith("shield_veto:") for k in stats))

    @unittest.skipUnless(HAS_GGA, "official GGA protocol is required for grid self-loop and drag validation")
    def test_blocked_grid_self_loop_and_turn_based_drag_schema(self):
        from gga.protocol import Action, validate
        from src.game_compiler.skills import program_lease

        world = _world(static_targets=(
            {"id": "src", "x": 40, "y": 50, "clickable": True, "samples": 0, "drag_to": (120, 130)},
        ))
        drag_dec = PolicyExecutor().step(world, compile_heuristic_policy(world, "turn_based"))
        self.assertEqual(drag_dec.tool, "drag")
        self.assertEqual(set(drag_dec.params), {"x", "y", "x2", "y2", "button"})
        checked = validate("drag", drag_dec.params, *VIEWPORT)
        self.assertEqual((checked["x"], checked["x2"]), (40, 120))
        self.assertIsNotNone(program_lease(_view(), "drag", drag_dec.params, 8))

        controller = CompilerController(None)
        self.addCleanup(controller.close)

        def step_grid(frame, events=()):
            stamp = FrameStamp(1, 1, frame)
            hero = _entity(1, (80, 80))
            target = replace(_target("hero", stamp), cx=hero.x, cy=hero.y, source_frame=4)
            payloads = {
                "verified_controls": {"controls": {
                    "move_right": evidence_record("verified_controls", stamp, {"key": "d"}, confidence=.95, provenance=("pulse",)),
                    "move_up": evidence_record("verified_controls", stamp, {"key": "w"}, confidence=.95, provenance=("pulse",)),
                }},
                "grid_evidence": {"directions": ("right", "up"), "actor_handle": target.handle_id},
            }
            inputs = {k: evidence_record(k, stamp, v, confidence=.95, provenance=("grid",)) for k, v in payloads.items()}
            view = _view(stamp=stamp, targets=(target,), inputs=inputs)
            state = replace(_state(frame=frame, entities=(hero,), hero_id=1), reused_picture=frame > 4, picture_frame=4)
            obs = _observation(frame)
            ledger = ActionLedger()
            ledger.on_observation(obs)
            with (patch.object(controller.builder, "build", return_value=view),
                  patch.object(controller.router, "route", return_value=SimpleNamespace(mode="REACTIVE", urgency="MED")),
                  patch.object(controller.progress, "observe", return_value=events)):
                return controller.tick(obs, ledger, state, None, SimpleNamespace(_dialogue_steps=[]), None, can_control=True)

        with patch.dict(os.environ, {"GGC_DISABLE_CPG": "0"}):
            first = step_grid(4)
            controller.record_action(first, Action("sequence", validate("sequence", first.action_params(), *VIEWPORT)), 1, shadow=False)
            first_dir = controller._pending_grid.direction
            origin = controller._pending_grid.origin.node
            accepted = ProgressEvent("action_accepted", 0., 1., (4, 8), 1, .99)
            step_grid(8, (accepted,))
            step_grid(20)
            self.assertEqual(controller._grid_edges[origin][first_dir], origin)
            nxt = step_grid(24)
            self.assertEqual(nxt.tool, "sequence")
            other_key = "w" if first_dir == "right" else "d"
            self.assertEqual(nxt.action_params()["steps"][0]["keys"], [other_key])

    @unittest.skipUnless(HAS_GGA, "official GGA protocol is required for ChimeraAgent fallback")
    def test_rule_mode_ttc_isolation_and_compiler_fallback_dodge_away(self):
        rule_agent = ChimeraAgent(mode="rule", enable_ocr=False)
        comp_agent = ChimeraAgent(mode="compiler", enable_ocr=False)
        self.addCleanup(rule_agent.close)
        self.addCleanup(comp_agent.close)
        self.assertFalse(rule_agent.mod.first_contact_ttc)
        self.assertTrue(comp_agent.mod.first_contact_ttc)

        mod = NeuralVirtualMod(first_contact_ttc=True)
        hero = _entity(1, (100, 100), causal_score=0.9)
        receding = _entity(2, (106, 100), (60, 0))
        mod._tracks = {1: hero, 2: receding}
        _, alerts = mod._compute_hero_and_ttc(VIEWPORT)
        self.assertEqual(alerts, [])

        threat = _entity(3, (140, 100), (-80, 0), is_hazard_candidate=True)
        state = _state(frame=8, entities=(hero, threat), hero_id=1, alerts=((3, 0.25, hero.x, hero.y),))
        tool, params, _ = comp_agent._gameplay_fallback_action(_observation(8), state, "Arrow keys", VIEWPORT[0], VIEWPORT[1])
        self.assertEqual(tool, "sequence")
        self.assertIn(params["steps"][0]["keys"][0], ("ArrowLeft", "a"))


if __name__ == "__main__":
    unittest.main()
