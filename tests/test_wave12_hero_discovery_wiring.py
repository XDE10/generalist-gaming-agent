"""Receipt-backed pixel discovery without any native entity tracks."""

import os
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from scripts.build_submission_bundle import RUNTIME_FILES
from src.action_ledger import ActionLedger
from src.game_compiler.contracts import ActionProposal
from src.game_compiler.controller import CompilerController, RuleEvidenceController, _verified_controls
from src.ui_bootstrap import UIBootstrapEngine
from test_ggc_compiler_integration import make_observation, perception


class _Run:
    def __init__(self, controller):
        self.controller = controller
        self.ledger = ActionLedger()
        self.bootstrap = UIBootstrapEngine()
        self.bootstrap.active = False
        self.previous_key = None
        self.view = None

    def tick(self, frame, x, *, send=None, exposure=None, receipt_ok=True, replaced=False, reused=False,
             scene_cut=False, background=None):
        obs = make_observation(frame, controls="")
        if frame:
            key = self.previous_key
            obs.last_action = {"tool": "sequence" if key else "skip", "frame": frame,
                               "received_frame": frame - 1, "ok": receipt_ok, "replaced": replaced}
            if key:
                obs.program = [{"start_frame": frame, "end_frame": frame + 1, "keys": [exposure or key],
                                "buttons": [], "x": None, "y": None}]
        self.ledger.on_observation(obs)
        state = perception(frame, reused_picture=reused, scene_cut=scene_cut,
                           bg_vx=.15 if background is not None else 0.)
        picture = np.full((180, 320, 3), 32, dtype=np.uint8) if background is None else background.copy()
        picture[78:90, x - 7:x + 7] = 215
        build = self.controller.builder.build

        def capture_view(*args, **kwargs):
            self.view = build(*args, **kwargs)
            return self.view

        with patch.object(self.controller.builder, "build", side_effect=capture_view):
            self.controller.tick(obs, self.ledger, state, None, self.bootstrap, picture, can_control=False)
        params = {"steps": [{"keys": [send], "duration_frames": 1},
                            {"keys": [], "duration_frames": 0}]} if send else {}
        self.ledger.record_intent("sequence" if send else "skip", params, source_frame=frame, decision_id=frame)
        self.previous_key = send
        return self.view

    def discover_both_directions(self):
        return [self.tick(frame, x, send=key) for frame, x, key in (
            (0, 140, "ArrowRight"), (4, 140, "ArrowRight"), (8, 148, "ArrowLeft"),
            (12, 156, "ArrowLeft"), (16, 148, None), (20, 140, None),
        )]


class HeroDiscoveryWiringTests(unittest.TestCase):
    def controller(self, **kwargs):
        controller = CompilerController(None, v11_perception=False, **kwargs)
        self.addCleanup(controller.close)
        return controller

    def test_default_is_off_and_matches_explicit_override(self):
        with patch.dict(os.environ):
            os.environ.pop("GGC_HERO_DISCOVERY", None)
            default = self.controller()
            os.environ["GGC_HERO_DISCOVERY"] = "1"
            explicit = self.controller(hero_discovery=False)
            rule = RuleEvidenceController()
            self.assertEqual(rule.builder.evidence.hero_discovery_stats()["hero_discovery_mode"], "off")
        self.assertEqual(_Run(default).discover_both_directions(), _Run(explicit).discover_both_directions())
        for controller in (default, explicit):
            stats = controller.stats()
            self.assertEqual(stats["hero_discovery_mode"], "off")
            self.assertEqual(stats["hero_discovery_transitions"], 0)
            self.assertEqual(stats["evidence_reject:no_hero"], 6)
            self.assertIsNone(stats["first_verified_control_emitted_frame"])

    def test_shadow_collects_promotions_without_changing_views(self):
        with patch.dict(os.environ, {"GGC_HERO_DISCOVERY": "shadow"}):
            shadow = self.controller()
            off = self.controller(hero_discovery="0")
        self.assertEqual(_Run(shadow).discover_both_directions(), _Run(off).discover_both_directions())
        stats = shadow.stats()
        self.assertEqual(stats["hero_discovery_mode"], "shadow")
        self.assertEqual(stats["hero_discovery_transitions"], 5)
        self.assertEqual(stats["hero_discovery_heroes_promoted"], 1)
        self.assertEqual(stats["hero_discovery_controls_promoted"], 2)
        self.assertIsNone(stats["first_verified_control_emitted_frame"])

    def test_active_emits_verified_controls_with_zero_tracks(self):
        with patch.dict(os.environ, {"GGC_HERO_DISCOVERY": "1"}):
            controller = self.controller()
        views = _Run(controller).discover_both_directions()
        for view in views:
            self.assertTrue(all(
                target.handle_id == "pixel_actor" and target.kind == "hero" and target.is_current(view.stamp)
                for target in view.targets
            ))
        self.assertEqual(_verified_controls(views[2]), {})
        self.assertEqual(set(_verified_controls(views[3])), {"move_right"})
        controls = _verified_controls(views[-1])
        self.assertEqual({role: row["key"] for role, row in controls.items()},
                         {"move_right": "ArrowRight", "move_left": "ArrowLeft"})
        for row in controls.values():
            self.assertEqual(row["provenance"], ("action_hero_discovery",))
            self.assertGreaterEqual(row["confidence"], .75)
            self.assertGreaterEqual(row["trials"], 2)
        stats = controller.stats()
        self.assertEqual(stats["hero_discovery_mode"], "active")
        self.assertEqual(stats["hero_discovery_heroes_promoted"], 1)
        self.assertEqual(stats["hero_discovery_controls_promoted"], 2)
        self.assertEqual(stats["first_verified_control_emitted_frame"], 12)
        self.assertLess(stats["evidence_reject:no_hero"], 6)
        controller._step_cpg_policy(views[-1], perception(20), views[-1].stamp)
        self.assertEqual(controller.stats()["cpg_compiles"], 1)
        # Two independent receipted rightward trials establish the binding at
        # f12. A later explicit guard invocation at f20 must not restamp it.
        self.assertEqual(controller.stats()["first_verified_control_frame"], 12)

    @unittest.skipUnless(importlib.util.find_spec("gga") is not None,
                         "requires the real official gga scheduler; discovery is checked separately")
    def test_discovered_controls_pass_official_schedule_guard(self):
        controller = self.controller(hero_discovery=True)
        views = _Run(controller).discover_both_directions()
        pulse = ActionProposal("sequence", {"steps": [{"keys": ["ArrowRight"], "duration_frames": 1},
                                                       {"keys": [], "duration_frames": 0}]}, 1, "cpg:test")
        controller._step_cpg_policy(views[-1], perception(20), views[-1].stamp)
        self.assertIs(controller._guard_proposal(views[-1], perception(20), pulse, 20.), pulse)

    def test_scrolling_background_is_compensated_across_the_receipt_pair(self):
        controller = self.controller(hero_discovery=True)
        run = _Run(controller)
        gray = np.random.default_rng(42).integers(24, 80, (180, 320), dtype=np.uint8)
        texture = np.repeat(gray[:, :, None], 3, axis=2)
        for frame, x, key in ((0, 140, "ArrowLeft"), (4, 140, "ArrowLeft"),
                              (8, 132, None), (12, 124, None)):
            # The camera moves farther right than the sprite moves left.
            scroll = 10 * (frame // 4)
            view = run.tick(frame, x + scroll, send=key, background=np.roll(texture, scroll, axis=1))
        self.assertEqual({role: row["key"] for role, row in _verified_controls(view).items()},
                         {"move_left": "ArrowLeft"})

    def test_repeat_requires_matched_exposure_and_fresh_endpoints(self):
        for rejected in ({"receipt_ok": False}, {"replaced": True}, {"reused": True}):
            with self.subTest(rejected=rejected):
                controller = self.controller(hero_discovery=True)
                run = _Run(controller)
                run.tick(0, 140, send="ArrowRight")
                run.tick(4, 140, send="ArrowRight", **rejected)
                run.tick(8, 148)
                view = run.tick(12, 156)
                self.assertEqual(_verified_controls(view), {})
                self.assertEqual(controller.stats()["hero_discovery_controls_promoted"], 0)
        controller = self.controller(hero_discovery=True)
        run = _Run(controller)
        run.tick(0, 140, send="ArrowRight")
        run.tick(4, 140, send="ArrowRight", exposure="ArrowLeft")
        run.tick(8, 148)
        self.assertEqual(_verified_controls(run.tick(12, 156)), {})
        self.assertEqual(controller.stats()["hero_discovery_transitions"], 2)

    def test_without_known_neutral_baseline_no_controls_promote(self):
        controller = self.controller(hero_discovery=True)
        run = _Run(controller)
        run.tick(0, 140, send="ArrowRight", reused=True)
        run.tick(4, 140, send="ArrowRight")
        run.tick(8, 148)
        self.assertEqual(_verified_controls(run.tick(12, 156)), {})
        self.assertEqual(controller.stats()["hero_discovery_transitions"], 0)

    def test_restart_drops_discovery_without_inheriting_controls(self):
        controller = self.controller(hero_discovery=True)
        run = _Run(controller)
        run.discover_both_directions()
        controller.on_restart(20)
        self.assertIsNone(controller.builder.evidence._hero_discovery.hero)
        self.assertEqual(controller.builder.evidence._hero_discovery.controls, {})
        self.assertEqual(_verified_controls(run.tick(24, 140)), {})
        self.assertEqual(controller.stats()["cross_restart_controls_inherited"], 0)

    def test_scene_cut_drops_discovery_without_an_explicit_restart(self):
        controller = self.controller(hero_discovery=True)
        run = _Run(controller)
        views = run.discover_both_directions()
        self.assertEqual(len(_verified_controls(views[-1])), 2)
        self.assertEqual(_verified_controls(run.tick(24, 150, scene_cut=True)), {})
        self.assertEqual(_verified_controls(run.tick(28, 150)), {})
        self.assertIsNone(controller.builder.evidence._hero_discovery.hero)

    def test_32_games_clear_discoveries_and_telemetry(self):
        controller = self.controller(hero_discovery=True)
        for epoch in range(1, 33):
            with self.subTest(epoch=epoch):
                views = _Run(controller).discover_both_directions()
                self.assertEqual(_verified_controls(views[0]), {})
                self.assertEqual(len(_verified_controls(views[-1])), 2)
                self.assertEqual(controller.stats()["hero_discovery_transitions"], 5)
                controller.reset_for_new_game(game_epoch=epoch)
                discoverer = controller.builder.evidence._hero_discovery
                self.assertIsNone(discoverer.hero)
                self.assertEqual(discoverer.controls, {})
                stats = controller.stats()
                for counter in ("transitions", "heroes_promoted", "controls_promoted"):
                    self.assertEqual(stats[f"hero_discovery_{counter}"], 0)
                self.assertIsNone(stats["first_verified_control_emitted_frame"])

    def test_wave12_modules_are_packaged(self):
        for module in ("cpg_v3_adapter", "hero_discovery", "gesture_prober"):
            self.assertIn(f"src/game_compiler/{module}.py", RUNTIME_FILES)
