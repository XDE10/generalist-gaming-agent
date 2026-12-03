"""Wave 16 PR-2 public-observation causal counterexamples; no GGA substitutes.

The JPEG path executes real ActionLedger -> NVM -> FrameView -> discovery.
Native evidence fixtures execute the real ledger and extractor; they isolate
effect classification from the separately tested visual tracker. No weights,
network, game identifiers, or data/ writes are required by this module.
"""
from dataclasses import replace
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.action_ledger import ActionLedger
from src.game_compiler.contracts import FrameStamp, TargetHandle, TriState
from src.game_compiler.controller import CompilerController
from src.game_compiler.frame_view import FrameViewBuilder
from src.game_compiler.hero_discovery import ActionHeroDiscoverer
from src.game_compiler.ui_state import UIStateTracker
from src.neural_virtual_mod import NeuralVirtualMod, ObservationFreshness, TrackedEntity
from src.ocr_helper import OCRBox, OCRResult, OCRStamp
from src.ui_bootstrap import UIBootstrapEngine, parse_brief_clauses, tokenize_key_prompts
import test_bootstrap_handoff as bootstrap_fixtures
from test_evidence_extractor_and_scoring import EvidenceHarness
from test_ggc_compiler_integration import make_observation, perception
from test_wave11_ui_state import _playfield, _draw


def _jpeg(x):
    image = np.full((720, 1280, 3), 32, np.uint8)
    image[312:360, (x-7)*4:(x+7)*4] = 215
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return encoded.tobytes()


def _sprite(x, *, enemies=(), flash=False):
    image = np.full((180, 320), 32, np.uint8)
    image[78:90, x-7:x+7] = 215
    for ex, ey in enemies:
        image[ey-6:ey+6, ex-7:ex+7] = 215  # same colour is intentional
    if flash:
        image[145:154, 286:300] = 250
    return image


def _roles(view):
    return view.input_state.get("verified_controls", {}).get("controls", {})


def _text(frame, text, cy=.5, cx=.5, *, episode=0, scene=1):
    return TargetHandle("ocr_" + str(cy), "ocr_text", text, cx, cy, .5, .10, .99,
                        frame+8, scene, episode, source_frame=frame)


class FreshnessTests(unittest.TestCase):
    def test_early_move_late_static_four_jpegs_verify_two_controls_and_measurement_frames(self):
        ledger, mod, boot = ActionLedger(), NeuralVirtualMod(), UIBootstrapEngine()
        boot.active = False
        with patch.dict(os.environ, {"GGC_HERO_DISCOVERY": "1"}):
            builder = FrameViewBuilder()
        measured, rows = [], []
        update_tracks = mod._update_tracks

        def measured_update(*args, **kwargs):
            measured.append(mod._last_picture_frame)
            return update_tracks(*args, **kwargs)

        mod._update_tracks = measured_update
        previous_key, last_image = None, None
        for frame, x, send in ((0, 140, "ArrowRight"), (4, 140, "ArrowRight"),
                                (8, 148, "ArrowLeft"), (12, 156, "ArrowLeft"),
                                (16, 148, None), (20, 140, None)):
            image = _jpeg(x)
            receipt = {} if not frame else {"tool": "sequence" if previous_key else "skip", "frame": frame,
                                            "received_frame": frame-1, "ok": True, "replaced": False}
            program = ([{"start_frame": frame, "end_frame": frame+1, "keys": [previous_key],
                         "buttons": [], "x": None, "y": None},
                        {"start_frame": frame+1, "end_frame": frame+201, "keys": [],
                         "buttons": [], "x": None, "y": None}] if previous_key else [])
            obs = SimpleNamespace(frame=frame, elapsed_s=frame/20, image=image,
                                  frames=[(f/20, image) for f in range(max(0, frame-3), frame+1)], history=[],
                                  info={"width": 1280, "height": 720, "grid_frames": 4, "fps": 20, "controls": ""},
                                  program=program, held={"keys": [previous_key] if previous_key else [],
                                                         "buttons": [], "pointer": None}, last_action=receipt)
            ledger.on_observation(obs)
            state = mod.update(obs, ledger)
            view = builder.build(obs, ledger, state, None, boot, mod.last_small_bgr,
                                 track_frames=mod.recent_track_frames(max(0, frame-8)))
            self.assertTrue(state.freshness.is_current(frame, ledger.episode_epoch, ledger.epoch))
            self.assertEqual(state.freshness.decision_pixels_changed, image != last_image)
            self.assertEqual([row.frame_idx for row in mod.recent_track_frames(0)], measured)
            if frame:
                self.assertTrue(state.reused_picture)  # tail telemetry remains compatible
                self.assertTrue(state.freshness.tail_subframes_static)
                self.assertTrue(view.input_state["observation_freshness"]["source_advanced"])
            if state.freshness.track_measurement_frame != frame:
                for target in view.targets:
                    if target.handle_id.startswith("track_"):
                        self.assertIsNone(target.vx)
                        self.assertIsNone(target.vy)
            params = {"steps": [{"keys": [send], "duration_frames": 1},
                                {"keys": [], "duration_frames": 0}]} if send else {}
            ledger.record_intent("sequence" if send else "skip", params, source_frame=frame, decision_id=frame)
            previous_key, last_image = send, image
            rows.append((state, view))
        self.assertEqual(set(_roles(rows[-1][1])), {"move_left", "move_right"})
        self.assertEqual(rows[2][0].freshness.track_measurement_frame, 6)
        self.assertEqual(measured, [6, 10, 14, 18])
        self.assertEqual({row["effect_type"] for row in rows[-1][1].input_state["control_bindings"]}, {"translation"})

    def test_static_source_advances_but_duplicates_rollback_and_cross_epoch_do_not(self):
        ledger, mod, boot, builder = ActionLedger(), NeuralVirtualMod(), UIBootstrapEngine(), FrameViewBuilder()
        boot.active = False
        image = _jpeg(140)
        for frame in (0, 4):
            obs = make_observation(frame)
            obs.image, obs.frames = image, [(frame/20, image)]
            ledger.on_observation(obs)
            state = mod.update(obs, ledger)
            view = builder.build(obs, ledger, state, None, boot, mod.last_small_bgr)
            self.assertTrue(view.input_state["observation_freshness"]["source_advanced"])
        self.assertFalse(state.freshness.decision_pixels_changed)
        boot.menu_generation += 1
        old_menu_picture = builder.build(obs, ledger, state, None, boot, mod.last_small_bgr)
        self.assertFalse(old_menu_picture.input_state["observation_freshness"]["source_advanced"])
        duplicate = mod.update(obs, ledger)
        self.assertFalse(duplicate.freshness.source_advanced)
        stale = builder.build(obs, ledger, duplicate, None, boot, mod.last_small_bgr)
        self.assertFalse(stale.input_state["observation_freshness"]["source_advanced"])
        obs.frame, obs.elapsed_s = 8, .4
        obs.frames = [(3/20, image)]  # observation time advanced; source time went backwards
        ledger.on_observation(obs)
        rollback = mod.update(obs, ledger)
        self.assertFalse(rollback.freshness.is_current(8))
        self.assertEqual(rollback.picture_frame, 4)
        obs.frame, obs.elapsed_s = 12, .6
        obs.frames, obs.image = [(12/20, image)], _jpeg(188)
        ledger.on_observation(obs)
        wrong_image = mod.update(obs, ledger)
        self.assertTrue(wrong_image.freshness.source_advanced)
        self.assertFalse(wrong_image.freshness.picture_matches_observation)
        self.assertFalse(wrong_image.freshness.is_current(12))
        ledger.reset_game()
        view = FrameViewBuilder().build(obs, ledger, state, None, boot, mod.last_small_bgr)
        self.assertFalse(view.input_state["observation_freshness"]["source_advanced"])
        self.assertEqual(view.targets, ())

    def test_static_geometry_renews_without_retimestamping_an_old_velocity(self):
        ledger, boot, builder = ActionLedger(), UIBootstrapEngine(), FrameViewBuilder()
        boot.active = False
        entity = TrackedEntity(1, .4, .5, .3, -.1, .06, .06, .004, (20, 80, 100), age=6)
        for frame in (8, 12):
            obs = make_observation(frame)
            ledger.on_observation(obs)
            state = perception(frame, hero_id=1, entities=[entity], reused_picture=True,
                               freshness=ObservationFreshness(True, False, True, frame, frame,
                                                              ledger.episode_epoch, ledger.epoch, 6))
            view = builder.build(obs, ledger, state, None, boot, np.full((180, 320, 3), 32, np.uint8))
            actor = next(target for target in view.targets if target.kind == "hero")
            self.assertEqual(actor.source_frame, frame)  # current static geometry only
            self.assertIsNone(actor.vx)
            witness = view.input_state["target_witnesses"][0]
            self.assertEqual(witness["measurement_frame"], 6)
            self.assertFalse(witness["motion_measured"])

    def test_unmatched_track_prediction_is_not_a_measured_hero_position(self):
        ledger, mod = ActionLedger(), NeuralVirtualMod()
        first = make_observation(0)
        ledger.on_observation(first)
        mod.update(first, ledger)
        actor = TrackedEntity(1, .4, .5, .2, 0., .06, .06, .004, (20, 80, 100),
                              age=6, causal_score=.9, is_hero=True)
        mod._tracks = {1: actor}
        changed = make_observation(4)
        picture = cv2.imdecode(np.frombuffer(first.image, np.uint8), cv2.IMREAD_COLOR)
        picture[5:15, 5:15] = 230
        changed.image = cv2.imencode(".jpg", picture)[1].tobytes()
        changed.frames = [(4/20, changed.image)]
        ledger.on_observation(changed)
        with patch.object(mod, "_detect_moving_blobs", return_value=([], .01)), \
             patch.object(mod, "_estimate_ego_motion_ransac", return_value=(0., 0., .9)):
            mod.update(changed, ledger)
        self.assertGreater(actor.missed, 0)
        records = mod.recent_track_frames(4)
        self.assertEqual(len(records), 1)
        self.assertIsNone(records[0].hero_xy)
        self.assertEqual(records[0].entities, [])


class CausalEffectTests(unittest.TestCase):
    def test_native_translation_effect_at_plus_eight_survives_no_effect_at_plus_four(self):
        run = EvidenceHarness()
        x = .35
        for frame in range(4, 45, 4):
            if frame in (16, 40):
                x += .04
            out = run.tick(frame, (x, .5), send="ArrowRight" if frame in (4, 28) else None)
            if frame in (12, 36):
                self.assertIsNone(out.effect)
                self.assertIsNotNone(run.extractor._pending)
        self.assertEqual(out.inputs["verified_controls"]["controls"]["move_right"]["key"], "ArrowRight")
        traces = [trace for trace in run.extractor.action_effect_traces if trace.status == "observed"]
        self.assertEqual([(trace.applied_frame, trace.effect_frame) for trace in traces], [(8, 16), (32, 40)])
        self.assertTrue(all(trace.effect_type == "translation" for trace in traces))

    def test_hold_release_local_activation_is_receipt_owned_and_bounded(self):
        run = EvidenceHarness("Hold x to fire.")
        for frame in range(4, 53, 4):
            if frame in (16, 40):
                run.image[30:43, 40:57] ^= 220
            send = {"steps": [{"keys": ["x"], "duration_frames": 6},
                              {"keys": [], "duration_frames": 0}]} if frame in (4, 28) else None
            out = run.tick(frame, (.5, .5), send=send)
        self.assertEqual(out.inputs["verified_controls"]["controls"]["action_btn"]["key"], "x")
        traces = tuple(run.extractor.action_effect_traces)
        self.assertEqual(len(traces), 2)
        self.assertTrue(all(trace.applied_frame < trace.release_frame < trace.effect_frame <= trace.deadline_frame
                            for trace in traces))
        self.assertTrue(all(trace.effect_type == "local_activation" for trace in traces))
        for frame in range(56, 260, 4):
            run.tick(frame, (.5, .5), send="x")
        self.assertLessEqual(len(run.extractor.action_effect_traces), 32)
        self.assertLessEqual(len(run.extractor.control_bindings), 32)

    def test_discovery_uses_the_same_delayed_effect_trace_contract(self):
        from test_wave12_hero_discovery_wiring import _Run
        controller = CompilerController(None, hero_discovery=True, v11_perception=False)
        self.addCleanup(controller.close)
        run = _Run(controller)
        for frame, x, key in ((0, 140, None), (4, 140, "ArrowRight"), (8, 140, None),
                              (12, 140, None), (16, 148, None), (20, 148, "ArrowRight"),
                              (24, 148, None), (28, 148, None), (32, 156, None)):
            view = run.tick(frame, x, send=key)
        self.assertEqual(set(_roles(view)), {"move_right"})
        traces = tuple(controller.builder.evidence.action_effect_traces)
        self.assertEqual([(trace.applied_frame, trace.effect_frame) for trace in traces], [(8, 16), (24, 32)])
        self.assertTrue(all(trace.status == "observed" and trace.effect_type == "translation" for trace in traces))
        self.assertTrue(all(tuple(sorted(set(trace.observed_frames))) == trace.observed_frames for trace in traces))

    def test_unsupported_discrete_effect_remains_explicitly_unknown(self):
        run = EvidenceHarness("Press q to place a tower.")
        for frame in range(4, 33, 4):
            if frame in (12, 24):
                run.image[30:43, 40:57] ^= 220
            out = run.tick(frame, (.5, .5), send="q" if frame in (4, 16) else None)
        self.assertEqual(out.inputs["verified_controls"], {})
        self.assertEqual(out.inputs["control_bindings"], ())
        self.assertTrue(run.extractor.action_effect_traces)
        self.assertTrue(all(trace.effect_type == "unknown" for trace in run.extractor.action_effect_traces))

    def test_horizontal_jump_is_typed_without_claiming_a_safe_full_jump_arc(self):
        run = EvidenceHarness("Press Space to jump.")
        run.image[55:, 14:82] = 190
        x, y = .35, 53/72
        for frame in range(4, 53, 4):
            pose = y
            if frame in (16, 40):
                x += .06
                pose -= .10
            out = run.tick(frame, (x, pose), send="Space" if frame in (8, 32) else None)
        self.assertEqual(out.inputs["verified_controls"]["controls"]["jump_btn"]["key"], "Space")
        binding = next(binding for binding in out.inputs["control_bindings"] if binding["key"] == "Space")
        self.assertEqual(binding["effect_type"], "jump_impulse")
        self.assertNotIn("jump_evidence", out.inputs)  # takeoff is not a certified landing plan

    def test_rotation_has_local_silhouette_and_neutral_counterfactual(self):
        run = EvidenceHarness("Press a to rotate left.")
        angle = .45
        for frame in range(4, 37, 4):
            if frame in (12, 28):
                angle -= .4
            run.image[:] = 28
            center = (48, 36)
            offset = (round(6*np.cos(angle)), round(6*np.sin(angle)))
            cv2.line(run.image, (center[0]-offset[0], center[1]-offset[1]),
                     (center[0]+offset[0], center[1]+offset[1]), (215, 215, 215), 2)
            out = run.tick(frame, (.5, .5), send="a" if frame in (4, 20) else None)
        controls = out.inputs["verified_controls"].get("controls", {})
        self.assertIn("steer_left", controls)
        self.assertEqual(next(iter(run.extractor.control_bindings.values())).effect_type, "rotation")

    def test_camera_only_auto_motion_and_wrong_receipts_cannot_verify(self):
        for kind in ("auto", "camera_only", "wrong_receipt", "expired"):
            with self.subTest(kind=kind):
                run = EvidenceHarness()
                x = .3
                for frame in range(4, 65, 4):
                    if kind == "auto":
                        x += .025
                    elif frame in ((24, 56) if kind == "expired" else (16, 48)):
                        x += .05
                    out = run.tick(frame, (x, .5), send="ArrowRight" if frame in (4, 36) else None,
                                   camera=.18 if kind == "camera_only" else 0.,
                                   dropped=kind == "wrong_receipt" and frame in (8, 40))
                self.assertEqual(out.inputs["verified_controls"], {})
                self.assertFalse(run.extractor.control_bindings)
        # Continuous automatic rotation supplies no isolated counterfactual.
        run = EvidenceHarness("Press a to rotate left.")
        for frame in range(4, 41, 4):
            angle = -frame * .07
            run.image[:] = 28
            dx, dy = round(6*np.cos(angle)), round(6*np.sin(angle))
            cv2.line(run.image, (48-dx, 36-dy), (48+dx, 36+dy), (215, 215, 215), 2)
            out = run.tick(frame, (.5, .5), send="a" if frame in (4, 20) else None)
        self.assertEqual(out.inputs["verified_controls"], {})

    def test_discovery_local_candidates_use_neutral_baselines_and_do_not_swap_identity(self):
        discoverer = ActionHeroDiscoverer()
        # Ambient same-colour enemies and a remote flash cover the distractor
        # cells before and between the two independent actor pulses.
        before = _sprite(120, enemies=((235, 30), (45, 145)))
        neutral = _sprite(120, enemies=((243, 30), (53, 145)), flash=True)
        discoverer.observe_transition(before, neutral, key=None, stamp=FrameStamp(1, 1, 4), is_neutral=True)
        after = _sprite(128, enemies=((235, 30), (45, 145)))
        discoverer.observe_transition(neutral, after, key="D", stamp=FrameStamp(1, 1, 8))
        neutral = _sprite(128, enemies=((243, 30), (53, 145)), flash=True)
        discoverer.observe_transition(after, neutral, key=None, stamp=FrameStamp(1, 1, 12), is_neutral=True)
        after = _sprite(136, enemies=((235, 30), (45, 145)))
        discoverer.observe_transition(neutral, after, key="D", stamp=FrameStamp(1, 1, 16))
        self.assertIn("D", discoverer.controls)
        self.assertAlmostEqual(discoverer.hero.cx, 136/320, delta=.025)
        self.assertLessEqual(discoverer.last_candidate_count, 8)
        source = discoverer.controls["D"].verified_frame
        discoverer.observe_transition(after, after, key=None, stamp=FrameStamp(1, 1, 20), is_neutral=True)
        self.assertEqual(discoverer.hero.source_frame, 20)
        self.assertEqual(discoverer.controls["D"].verified_frame, source)
        # A stronger, distant same-colour actor is not allowed to steal identity.
        changed = _sprite(136, enemies=((265, 30), (45, 145)))
        discoverer.observe_transition(after, changed, key="A", stamp=FrameStamp(1, 1, 24))
        self.assertNotIn("A", discoverer.controls)
        self.assertAlmostEqual(discoverer.hero.cx, 136/320, delta=.025)

    def test_ambiguous_uncontrolled_objects_and_replayed_receipts_do_not_promote(self):
        discoverer = ActionHeroDiscoverer()
        for index in range(3):
            discoverer.observe_transition(_sprite(120+index*8, enemies=((250-index*8, 30),)),
                                          _sprite(128+index*8, enemies=((242-index*8, 30),)), key="D",
                                          stamp=FrameStamp(1, 1, 4*(index+1)))
        self.assertIsNone(discoverer.hero)
        self.assertEqual(discoverer.controls, {})
        from test_wave12_hero_discovery_wiring import _Run
        for rejected in ({"receipt_ok": False}, {"replaced": True}, {"exposure": "ArrowLeft"}):
            with self.subTest(rejected=rejected):
                controller = CompilerController(None, hero_discovery=True, v11_perception=False)
                try:
                    run = _Run(controller)
                    run.tick(0, 140, send="ArrowRight")
                    run.tick(4, 140, send="ArrowRight", **rejected)
                    run.tick(8, 148)
                    self.assertEqual(_roles(run.tick(12, 156)), {})
                finally:
                    controller.close()

    def test_disappearance_then_identical_empty_pictures_cannot_renew_actor_visibility(self):
        for loss in ("disappear", "occlude"):
            with self.subTest(loss=loss):
                discoverer = ActionHeroDiscoverer()
                discoverer.observe_transition(_sprite(120), _sprite(120), key=None,
                                              stamp=FrameStamp(1, 1, 4), is_neutral=True)
                for frame, x in ((8, 128), (12, 136)):
                    discoverer.observe_transition(_sprite(x-8), _sprite(x), key="D", stamp=FrameStamp(1, 1, frame))
                self.assertEqual(discoverer.hero.source_frame, 12)
                missing = np.full((180, 320), 32, np.uint8)
                if loss == "occlude":
                    missing[65:105, 110:165] = 90
                discoverer.observe_transition(_sprite(136), missing, key=None,
                                              stamp=FrameStamp(1, 1, 16), is_neutral=True)
                self.assertIsNone(discoverer.hero)
                for frame in (20, 24, 28):
                    discoverer.observe_transition(missing, missing, key=None,
                                                  stamp=FrameStamp(1, 1, frame), is_neutral=True)
                    self.assertIsNone(discoverer.hero)
                    self.assertEqual(discoverer.controls, {})
                # The old location is retained only for bounded re-identification,
                # and was never rewritten with an empty picture's frame stamp.
                self.assertEqual(discoverer._hero.source_frame, 12)

    def test_discovery_binding_keeps_real_unequal_displacements_not_copies_of_the_latest(self):
        discoverer = ActionHeroDiscoverer()
        discoverer.observe_transition(_sprite(120), _sprite(120), key=None,
                                      stamp=FrameStamp(1, 1, 0), is_neutral=True)
        discoverer.observe_transition(_sprite(120), _sprite(128), key="D", stamp=FrameStamp(1, 1, 4))
        discoverer.observe_transition(_sprite(128), _sprite(148), key="D", stamp=FrameStamp(1, 1, 8))
        control = discoverer.controls["D"]
        self.assertEqual(control.trials, 2)
        np.testing.assert_allclose(control.samples, (8/320, 20/320), atol=.002)
        self.assertNotEqual(control.samples[0], control.samples[1])
        # Native and discovery routes share this exact statistic at the public
        # typed-binding boundary; a grid consumer sees unequal measured steps.
        from src.game_compiler.evidence_extractor import OnlineEvidenceExtractor
        extractor = OnlineEvidenceExtractor(hero_discovery=True)
        extractor._hero_discovery = discoverer
        extractor._merge_discovered_controls(FrameStamp(1, 1, 8), {}, {})
        self.assertEqual(extractor.control_bindings["move_right", "D"].samples, control.samples)


class UIRecoveryTests(unittest.TestCase):
    def test_start_restart_and_ocr_share_whole_key_tokens(self):
        for token, expected in (("Space", "Space"), ("Spacebar", "Space"), ("Enter", "Enter"),
                                ("Return", "Enter"), ("Escape", "Escape"), ("p", "p")):
            with self.subTest(token=token):
                spec = parse_brief_clauses(f"Press {token} to start. After dying, press {token} to restart.")
                self.assertEqual(spec.start_keys, [expected])
                self.assertEqual(spec.restart_keys, [expected])
                self.assertEqual(UIBootstrapEngine._extract_screen_key_prompts(
                    [OCRBox(f"Press {token}", .99, .5, .5, .4, .1)])[0][0], expected)
                if token in {"Space", "Enter"}:
                    boot = UIBootstrapEngine()
                    boot.trigger_reentry()
                    for frame in (0, 4, 8, 12):
                        action = boot.step(np.full((180, 320, 3), 80, np.uint8),
                            f"Press Enter to start. After dying, press {token} to restart.",
                            320, 180, 0, False, frame/20, [], {}, frame=frame,
                            ocr_fresh=True, ocr_source_frame=frame)
                    self.assertEqual(action[:2], ("press_key", {"key": expected, "hold_ms": 100}))
        for word in ("speed", "energy", "spacecraft", "entry", "pause"):
            self.assertEqual(tokenize_key_prompts("Press " + word + " to start"), ())

    def test_delayed_dialogue_exits_only_after_two_independent_fresh_visual_sources(self):
        helper = bootstrap_fixtures.BootstrapAndLedgerHandoffTests()
        boot, menu, play = helper._start_static()
        helper._static_step(boot, menu, 8, "ENTER", verdict=bootstrap_fixtures._verdict("click", 8, 5))
        page = np.full_like(menu, 25)
        cv2.rectangle(page, (28, 38), (293, 140), (85, 85, 85), -1)
        cv2.rectangle(page, (237, 117), (289, 139), (175, 175, 175), -1)
        cv2.putText(page, "FIRST NOTE", (55, 90), cv2.FONT_HERSHEY_SIMPLEX, .64, (240, 240, 240), 2)
        cv2.putText(page, "NEXT", (240, 133), cv2.FONT_HERSHEY_SIMPLEX, .48, (240, 240, 240), 1)
        boxes = [OCRBox("NEXT", .98, .82, .72, .15, .075), OCRBox("FIRST NOTE", .99, .46, .48, .30, .06)]
        boot.step(page, "Click ENTER.", 1280, 720, 0, True, .6, frame=12, ocr_boxes=boxes, ocr_source_frame=12)
        boot.step(page, "Click ENTER.", 1280, 720, 0, True, .8, frame=16, ocr_boxes=boxes,
                  ocr_source_frame=16, last_action=bootstrap_fixtures._verdict("click", 16, 13))
        boot.step(page, "Click ENTER.", 1280, 720, 0, False, 1., frame=20, ocr_boxes=boxes, ocr_source_frame=20)
        self.assertIsNotNone(boot._dialogue_guard)
        self.assertEqual(boot._dialogue_guard.source_frame, 20)
        helper._static_step(boot, play, 24, "SCORE 1", source=24)
        self.assertTrue(boot.active or boot.bootstrap_uncertain)
        helper._static_step(boot, play, 28, "SCORE 1", source=28)
        self.assertFalse(boot.active)
        self.assertFalse(boot.bootstrap_uncertain)

    def test_ocr_omission_and_old_dialogue_cannot_confirm_gameplay(self):
        helper = bootstrap_fixtures.BootstrapAndLedgerHandoffTests()
        helper.test_dialogue_panel_does_not_turn_ocr_omission_into_gameplay()
        helper.test_delayed_dialogue_ocr_blocks_handoff_but_never_clicks_a_stale_position()
        helper.test_original_menu_after_apply_cannot_be_cleared_by_one_ocr_miss()
        helper.test_prompt_pixels_overrule_ocr_miss_and_animated_background()

    def test_pause_without_dimming_uses_stamped_ocr_and_visible_resume_key(self):
        tracker = UIStateTracker()
        field = _playfield()
        tracker.observe(0, field, hero_moved=True)
        paused = field.copy()
        cv2.putText(paused, "PAUSED", (115, 85), cv2.FONT_HERSHEY_SIMPLEX, .6, (250, 250, 250), 2)
        cv2.putText(paused, "Press P to resume", (90, 112), cv2.FONT_HERSHEY_SIMPLEX, .4, (250, 250, 250), 1)
        texts = (_text(4, "PAUSED", .45), _text(4, "Press P to resume", .62))
        snapshot = tracker.observe(4, paused, ocr_targets=texts)
        self.assertTrue(snapshot.is_blocking_ui)
        self.assertEqual(snapshot.resume_keys, ("p",))
        self.assertEqual(snapshot.guard.source_frame, 4)
        action = tracker.propose_escape(snapshot, allowed_keys=("p", "Enter"))
        self.assertEqual(action.params["key"], "p")
        missed = tracker.observe(8, paused, ocr_targets=())
        self.assertTrue(missed.is_blocking_ui)
        self.assertEqual(missed.guard.roi, snapshot.guard.roi)
        resumed = tracker.observe(12, field, hero_moved=True, ocr_targets=texts)
        self.assertFalse(resumed.is_blocking_ui)
        self.assertIsNone(resumed.guard)

    def test_stale_pause_ocr_changed_roi_board_and_three_handcards_are_not_modals(self):
        tracker = UIStateTracker()
        field = _playfield()
        tracker.observe(0, field, hero_moved=True)
        # There is no picture for source=2, and the current field is unpaused.
        snapshot = tracker.observe(8, field, ocr_targets=(_text(2, "PAUSED. Press P to resume"),))
        self.assertFalse(snapshot.is_blocking_ui)
        cards = field.copy()
        for box in ((55, 100, 58, 66), (130, 100, 58, 66), (205, 100, 58, 66)):
            _draw(cards, box, 180)
        for frame in range(12, 65, 4):
            snapshot = tracker.observe(frame, cards)
            self.assertFalse(snapshot.is_blocking_ui)
        board = np.full_like(field, 42)
        for x in range(30, 291, 26):
            cv2.line(board, (x, 20), (x, 155), (170, 170, 170), 1)
        for y in range(20, 156, 27):
            cv2.line(board, (30, y), (290, y), (170, 170, 170), 1)
        fresh = UIStateTracker()
        for frame in range(0, 41, 4):
            self.assertFalse(fresh.observe(frame, board).is_blocking_ui)

    def test_controller_recovery_really_receives_pause_ocr_and_keyboard_modal(self):
        controller = CompilerController(None, v11_perception=False)
        self.addCleanup(controller.close)
        ledger, boot = ActionLedger(), UIBootstrapEngine()
        boot.active = False
        field = _playfield()
        for frame in (0, 4, 8):
            obs = make_observation(frame, controls="Press arrow keys to move. Press P to resume.")
            ledger.on_observation(obs)
            state = perception(frame)
            if frame == 4:
                cv2.putText(field, "PAUSED", (115, 85), cv2.FONT_HERSHEY_SIMPLEX, .6, (250, 250, 250), 2)
                cv2.putText(field, "Press P to resume", (90, 112), cv2.FONT_HERSHEY_SIMPLEX, .4, (250, 250, 250), 1)
            ocr = None if frame == 0 else OCRResult(OCRStamp(ledger.episode_epoch, boot.menu_generation, frame),
                (OCRBox("PAUSED", .99, .5, .45, .3, .08),
                 OCRBox("Press P to resume", .99, .5, .62, .5, .08)), .1)
            view = controller.builder.build(obs, ledger, state, ocr, boot, field)
            view = controller._observe_recovery(view, state, field, ledger, boot, ocr, ())
        self.assertTrue(view.input_state["modal_open"])
        self.assertIn("p", view.input_state["ui_escape_keys"])
        self.assertEqual(controller._ui_snapshot.resume_keys, ("p",))


if __name__ == "__main__":
    unittest.main()
