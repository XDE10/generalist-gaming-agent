"""Wave 7 proof extraction, runtime integration and source provenance."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from test_ggc_compiler_integration import GGA_ROOT, make_observation, make_screen, perception
from src.action_ledger import ActionLedger
from src.chimera_agent import ChimeraAgent
from src.game_compiler.compiler import HeuristicCompilerBackend
from src.game_compiler.contracts import CompileRequest, FrameStamp, TargetHandle, TriState
from src.game_compiler.dsl import parse_validate
from src.game_compiler.evidence import evidence_record
from src.game_compiler.evidence_extractor import OnlineEvidenceExtractor
from src.game_compiler.progress import NumericHUDTracker, ProgressEvent, SkillPortfolioBandit
from src.game_compiler.skills import SKILL_CATALOG
from src.game_forge.wild_corpus import CorpusCollector, FORGE_MODAL_POOL, FORMAL_MANIFEST, export_corpus
from src.neural_virtual_mod import TrackedEntity
from src.ocr_helper import OCRBox, OCRResult, OCRStamp


def pulse(key):
    return [{"keys": [key], "duration_frames": 1}, {"keys": [], "duration_frames": 0}]


class EvidenceHarness:
    def __init__(self, brief="Use arrow keys to move.", *, cadence=4, mouse=False):
        self.extractor = OnlineEvidenceExtractor()
        self.ledger = ActionLedger()
        self.scene = 1
        self.brief = brief
        self.cadence = cadence
        self.capabilities = frozenset({"keyboard", "mouse"} if mouse else {"keyboard"})
        self.move_keys = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")
        self.image = np.full((72, 96, 3), 28, np.uint8)
        self.previous = None
        self.last_action = None

    def tick(self, frame, xy=None, *, send=None, kind="sequence", targets=(), motion=0., camera=0.,
             pointer=None, dropped=False, program_known=True):
        program, receipt = [], {}
        if self.last_action is not None:
            tool, params = self.last_action
            receipt = {"ok": True, "tool": tool, "frame": frame, "received_frame": frame - 1}
            if tool == "sequence":
                start = frame
                for step in params["steps"]:
                    duration = step["duration_frames"]
                    program.append({"start_frame": start, "end_frame": start + duration,
                                    "keys": step.get("keys", []), "buttons": step.get("buttons", []),
                                    "x": step.get("x"), "y": step.get("y")})
                    start += duration
            if dropped:
                receipt["dropped"] = [{"code": "input_failed"}]
        held = {"keys": [], "buttons": [], "pointer": pointer}
        if not program_known:
            held = {}
            program = []
        obs = SimpleNamespace(frame=frame, elapsed_s=frame / 20, info={"grid_frames": self.cadence},
                              last_action=receipt, held=held, program=program)
        self.ledger.on_observation(obs)
        stamp = FrameStamp(self.ledger.episode_epoch, self.scene, frame)
        rows = [self.target(stamp, *spec) for spec in targets]
        if xy is not None:
            rows.append(self.target(stamp, "track_1", "hero", *xy))
        start_ns = perf_counter_ns()
        evidence = self.extractor.extract(
            stamp, perception(frame, motion_ratio=motion, bg_vx=camera), self.ledger, brief=self.brief,
            move_keys=self.move_keys, capabilities=self.capabilities, targets=tuple(rows),
            pointer=pointer, pointer_known=program_known, viewport=(96, 72), small_bgr=self.image,
            cadence=self.cadence,
        )
        self.extract_ms = (perf_counter_ns() - start_ns) / 1e6
        params = {"steps": pulse(send)} if isinstance(send, str) else send
        self.last_action = ("skip", {}) if params is None else (kind, params)
        self.ledger.record_intent(*self.last_action, source_frame=frame, decision_id=frame)
        self.previous = frame
        return evidence

    def target(self, stamp, handle, kind, x, y, w=.04, h=.05, label=None):
        return TargetHandle(handle, kind, label or kind, x, y, w, h, .92, stamp.frame + 3 * self.cadence,
                            stamp.scene_epoch, stamp.episode_epoch, vx=.12, vy=0., source_frame=stamp.frame)


class OnlineEvidenceTests(unittest.TestCase):
    def test_controls_need_two_aligned_effects_and_reset_across_32_episodes(self):
        harness = EvidenceHarness()
        for _ in range(32):
            harness.ledger.reset_game()
            harness.previous = harness.last_action = None
            first = harness.tick(4, (.35, .5), send="ArrowRight")
            self.assertEqual(first.inputs["verified_controls"], {})
            self.assertEqual(first.facts["animation_active"], TriState.UNKNOWN)
            applied = harness.tick(8, (.35, .5))
            self.assertIsNone(applied.effect)
            first_effect = harness.tick(12, (.39, .5))
            self.assertEqual(first_effect.effect.decision_id, 4)
            self.assertEqual(first_effect.inputs["verified_controls"], {})
            harness.tick(16, (.39, .5), send="ArrowRight")
            harness.tick(20, (.39, .5))
            second = harness.tick(24, (.43, .5))
            controls = second.inputs["verified_controls"]["controls"]
            self.assertEqual(controls["move_right"]["key"], "ArrowRight")
            self.assertEqual(controls["move_right"]["source_frame"], 24)
            self.assertGreater(controls["move_right"]["confidence"], .8)
            self.assertEqual(second.inputs["observed_move_key"], "ArrowRight")
        harness.scene += 1
        self.assertEqual(harness.tick(28, (.43, .5)).inputs["verified_controls"], {})

    def test_refused_unknown_and_camera_motion_cannot_authorize_controls(self):
        harness = EvidenceHarness()
        harness.tick(4, (.35, .5), send="ArrowRight")
        harness.tick(8, (.35, .5))
        self.assertIsNone(harness.tick(12, (.40, .5), dropped=True).effect)
        harness.tick(16, (.40, .5), send="ArrowRight")
        harness.tick(20, (.40, .5), program_known=False)
        self.assertIsNone(harness.tick(24, (.45, .5)).effect)
        harness.tick(28, (.45, .5), send="ArrowRight")
        harness.tick(32, (.45, .5))
        final = harness.tick(36, (.50, .5), camera=.16)
        self.assertIsNone(final.effect)
        self.assertEqual(final.inputs["verified_controls"], {})

    def test_periodic_axis_and_measured_timing_control(self):
        harness = EvidenceHarness("Press Space to time the swing.", cadence=1)
        for frame in range(15):
            if frame in (3, 7):
                harness.image[18:33, 15:30] ^= 220
            x = (.33, .40, .47, .40)[frame % 4]
            current = harness.tick(frame, send="Space" if frame in (1, 5) else None,
                                   targets=(("track_2", "entity", x, .45),))
            if frame < 7:
                self.assertNotIn("phase_evidence", current.inputs)
        proof = current.inputs["phase_evidence"]
        self.assertEqual(proof["phase_source"], "track_2")
        self.assertEqual(proof["action_control_id"], "timing_btn")
        self.assertEqual(proof["latency_frames"], 1)
        self.assertEqual(proof["samples"][-1][0], 14)
        self.assertTrue(4 <= len(proof["samples"]) <= 8)
        self.assertTrue(all(-1 <= value <= 1 for _, value in proof["samples"]))

    def test_action_button_requires_local_visual_response(self):
        harness = EvidenceHarness("Press x to fire.")
        for frame in range(4, 25, 4):
            if frame in (12, 24):
                harness.image[30:43, 40:57] ^= 220
            current = harness.tick(frame, (.5, .5), send="x" if frame in (4, 16) else None)
        self.assertEqual(current.inputs["verified_controls"]["controls"]["action_btn"]["key"], "x")

    def test_hover_bounds_scroll_proof_and_aim_affordance(self):
        harness = EvidenceHarness("Use the mouse to shoot. Scroll the panel.", mouse=True)
        options = (("text_a", "ocr_text", .45, .37, .16, .05),
                   ("text_b", "ocr_text", .45, .61, .16, .05),
                   ("edge", "ocr_button", .03, .5),
                   ("track_3", "hazard", .73, .62),
                   ("track_4", "entity", .79, .32),
                   ("marked", "ocr_text", .79, .29, .09, .05, "Enemy"),
                   ("track_5", "entity", .24, .25))
        harness.image[12:63, 20:71] = 180
        panel = harness.tick(4, (.5, .5), pointer=(45, 35), targets=options)
        proof = panel.inputs["hover_evidence"]
        self.assertTrue(proof["hover_safe"])
        self.assertFalse(proof["scrollable"])
        self.assertNotEqual(proof["target_handle"], "edge")
        self.assertEqual(panel.inputs["aim_evidence"]["handles"], ("track_3", "track_4"))
        self.assertTrue(all(target.is_current(FrameStamp(harness.ledger.episode_epoch, 1, 4))
                            for target in panel.targets))
        # A wheel action with unchanged list pixels does not prove a scrollable container.
        harness.tick(8, (.5, .5), pointer=(45, 35), targets=options,
                     send={"x": 45, "y": 35, "dy": 100}, kind="scroll")
        harness.tick(12, (.5, .5), pointer=(45, 35), targets=options)
        unchanged = harness.tick(16, (.5, .5), pointer=(45, 35), targets=options)
        self.assertFalse(unchanged.inputs["hover_evidence"]["scrollable"])
        for y in range(17, 58):
            harness.image[y, 24:67] = 135 + y * 19 % 70
        harness.tick(20, (.5, .5), pointer=(45, 35), targets=options,
                     send={"x": 45, "y": 35, "dy": 100}, kind="scroll")
        harness.tick(24, (.5, .5), pointer=(45, 35), targets=options)
        harness.image[17:56, 24:67] = harness.image[19:58, 24:67].copy()
        verified = harness.tick(28, (.5, .5), pointer=(45, 35), targets=options)
        self.assertTrue(verified.inputs["hover_evidence"]["can_scroll_down"])
        self.assertNotIn("can_scroll_up", verified.inputs["hover_evidence"])
        missing = harness.tick(32, (.5, .5), targets=options, program_known=False)
        self.assertNotIn("hover_evidence", missing.inputs)

    def test_drag_target_requires_matching_same_track_displacement(self):
        harness = EvidenceHarness("Drag the object with the mouse.", mouse=True)
        start = (("track_2", "entity", .40, .50, .08, .08),)
        end = (("track_2", "entity", .46, .50, .08, .08),)
        drag = {"steps": [{"x": 38, "y": 36, "buttons": ["left"], "duration_frames": 1},
                          {"x": 44, "y": 36, "buttons": ["left"], "duration_frames": 1},
                          {"keys": [], "duration_frames": 0}]}
        first = harness.tick(4, targets=start, send=drag)
        self.assertNotIn("drag_evidence", first.inputs)
        harness.tick(8, targets=start)
        observed = harness.tick(12, targets=end)
        self.assertEqual(observed.inputs["drag_evidence"]["handles"], ("track_2",))
        self.assertEqual(observed.effect.decision_id, 4)

    def test_grid_requires_observed_pitch_and_clear_neighbor(self):
        harness = EvidenceHarness()
        harness.image[::12] = 220
        harness.image[:, ::12] = 220
        for frame, x in ((4,.3125),(8,.3125),(12,.4375),(16,.4375),(20,.4375),(24,.5625),(28,.5625),(32,.5625)):
            result = harness.tick(frame, (x, .41666), send="ArrowRight" if frame in (4,16) else None)
        self.assertEqual(result.facts["animation_active"], TriState.FALSE)
        self.assertEqual(result.inputs["grid_evidence"]["directions"], ("right",))
        blocked = harness.tick(36, (.5625,.41666), targets=(("track_2", "entity", .6875, .41666),))
        self.assertNotIn("grid_evidence", blocked.inputs)

    def test_jump_needs_verified_takeoff_same_support_and_landing(self):
        harness = EvidenceHarness("Press Space to jump.")
        harness.image[55:, 14:82] = 190
        y = 53 / 72
        for frame in range(4, 57, 4):
            pose = y - .10 if frame in (16, 40) else y - .05 if frame in (20, 44) else y
            current = harness.tick(frame, (.5, pose), send="Space" if frame in (8, 32) else None)
            if frame < 48:
                self.assertNotIn("jump_evidence", current.inputs)
        self.assertEqual(current.facts["on_ground"], TriState.TRUE)
        self.assertEqual(current.inputs["verified_controls"]["controls"]["jump_btn"]["key"], "Space")
        proof = current.inputs["jump_evidence"]
        self.assertEqual(proof["air_frames"], 12)
        self.assertEqual(proof["hold_frames"], {"tap": 1})
        self.assertTrue(proof["landing_safe"])

    def test_steering_requires_opposite_curvature_and_visible_lane(self):
        harness = EvidenceHarness("Use arrow keys to steer left and right.", cadence=1)
        harness.image[:, 25:72] = 160
        xs = [.53, .53, .53, .515, .515, .515, .50, .50, .50, .515, .515, .515, .53]
        ys = [.84 - f * .034 for f in range(len(xs))]
        for frame, (x, y) in enumerate(zip(xs, ys)):
            send = "ArrowLeft" if frame in (1,4) else "ArrowRight" if frame in (7,10) else None
            current = harness.tick(frame, (x, y), send=send)
        self.assertEqual(current.inputs["verified_controls"]["controls"]["steer_left"]["key"], "ArrowLeft")
        self.assertEqual(current.inputs["verified_controls"]["controls"]["steer_right"]["key"], "ArrowRight")
        proof = current.inputs["drive_evidence"]
        self.assertTrue(proof["steering_confirmed"])
        self.assertEqual(proof["safe_frames"], 1)

    def test_cpu_p95_including_bounded_visual_analysis(self):
        harness = EvidenceHarness("Use the mouse to shoot; arrows move.", mouse=True)
        harness.image = np.repeat(np.repeat(harness.image, 4, axis=0), 4, axis=1)
        harness.image[35:245, 24:310] = 185
        for x in range(40, 350, 26):
            harness.image[:, x:x + 3] = 120
        targets = (("label_a", "ocr_text", .38, .41), ("label_b", "ocr_button", .45, .61),
                   *(("track_" + str(i), "entity", .3 + i / 42, .44) for i in range(2, 12)))
        durations = []
        for i in range(540):
            harness.tick(4 * (i + 1), (.5,.5), pointer=(40, 35), targets=targets)
            if i >= 40:
                durations.append(harness.extract_ms)
        p95 = float(np.percentile(durations, 95))
        self.assertLess(p95, 4., f"CPU extractor p95 {p95:.3f} ms")


class Wave7ScoringIntegrationTests(unittest.TestCase):
    def test_heuristic_compiles_only_supported_options_and_respects_credit(self):
        stamp = FrameStamp(1, 1, 36)
        target = {"handle_id": "track_2", "kind": "hazard", "visible": True, "conf": .9,
                  "episode_epoch": 1, "scene_epoch": 1, "expires_at_frame": 48, "vx": .2, "vy": 0.}
        facts = {"gameplay_confirmed": "TRUE", "hazard_imminent": "FALSE", "animation_active": "FALSE"}
        def record(kind, payload):
            return evidence_record(kind, stamp, payload, confidence=.9, provenance=("visible_test_target",))

        request = CompileRequest("request", stamp, "", "", (320, 180), facts, (target,), (), SKILL_CATALOG,
                                 capabilities=frozenset({"mouse", "keyboard"}), category="static_board",
                                 evidence={"aim_evidence": record("aim_evidence", {"handles": ("track_2",)}),
                                           "grid_evidence": record("grid_evidence", {"directions": ("left",)}),
                                           "verified_controls": record("verified_controls", {"controls": {
                                               "move_left": record("verified_controls", {"key": "ArrowLeft"}),
                                           }})})
        backend = HeuristicCompilerBackend()
        raw = backend.compile(request)
        plan = parse_validate(raw, SKILL_CATALOG, issued_stamp=stamp, allowed_targets={"track_2"})
        self.assertEqual(plan.primary.steps[0].skill_id, "aim_and_fire")
        self.assertEqual(plan.primary.steps[0].target_handle, "track_2")
        self.assertEqual(plan.primary.steps[1].op, "observe_until")
        request = replace(request, option_preferences={"aim_visible_threat": -2.0})
        self.assertEqual(json.loads(backend.compile(request))["primary"]["option_id"], "grid_left")
        unsafe = replace(request, facts={**facts, "hazard_imminent": "UNKNOWN"})
        self.assertEqual(json.loads(backend.compile(unsafe))["primary"]["option_id"], "observe_scene")

    @unittest.skipUnless((GGA_ROOT / "gga" / "protocol.py").is_file(), "GGA API 1.3 required")
    def test_verified_probe_to_live_compiler_move_and_independent_effect(self):
        from gga.protocol import Observation, tools, validate

        width, height = (320, 180)

        def simulate(mode):
            agent = ChimeraAgent(mode=mode, enable_ocr=False)
            self.addCleanup(agent.close)
            agent.bootstrap.active = False
            agent.mod._last_small_bgr = np.full((72, 96, 3), 40, np.uint8)
            agent._gameplay_fallback_action = lambda obs, *_: (
                ("sequence", {"steps": pulse("ArrowRight")}, "coded_probe:ArrowRight")
                if obs.frame in (4, 16) else ("skip", {}, "rule_observe")
            )
            previous = None
            position, earned = .35, 0
            move_effect_frame = -1
            for frame in range(4, 49, 4):
                program = []
                if previous is not None and previous.tool == "sequence":
                    self.assertEqual(previous.params["steps"][0]["keys"], ["ArrowRight"])
                    program = [{"start_frame": frame, "end_frame": frame + 1, "keys": ["ArrowRight"],
                                "buttons": [], "x": None, "y": None}]
                    move_effect_frame = frame + 4
                if frame == move_effect_frame:
                    position += .04
                    if position >= .46:
                        earned = 10
                actor = TrackedEntity(1, position, .50, 0., 0., .04, .05, .01, (20,70,100), age=5)
                pickup = replace(actor, eid=2, x=.50)
                agent.mod.update = lambda obs, **_: perception(
                    obs.frame, hero_id=1, entities=[actor] if earned else [actor, pickup],
                )
                agent._poll_gameplay_ocr = lambda obs, state, frame, epoch, cadence: OCRResult(
                    OCRStamp(epoch, agent.bootstrap.menu_generation, frame),
                    (OCRBox(f"Score {earned}", .96, .10, .08, .13, .03),), .4,
                )
                obs = Observation(**vars(make_observation(frame, previous, program=program, controls="Arrow keys move.")))
                previous = agent.step(obs, tools(width, height))
                validate(previous.tool, previous.params, width, height)
                if agent._compiler is not None:
                    self.assertTrue(agent._compiler.worker.drain(2))
            return earned, agent._compiler

        rule_score, _ = simulate("rule")
        compiler_score, controller = simulate("compiler")
        self.assertGreater(compiler_score, rule_score)
        self.assertGreaterEqual(controller.macro.complete_count, 1)
        events = controller.progress.recent(64)
        gain = next(event for event in events if event.channel == "score_delta" and event.decision_id is not None)
        self.assertEqual(gain.after - gain.before, 10)
        self.assertTrue(any(event.channel == "effect_observed" and event.decision_id == gain.decision_id
                            for event in events))

    def test_terminal_uses_heading_and_retry_without_matching_instruction_text(self):
        agent = ChimeraAgent(enable_ocr=False)
        self.addCleanup(agent.close)
        fake = OCRResult(OCRStamp(1,1,20), (OCRBox("Press R to restart", .99,.5,.5,.3,.05),), .5)
        self.assertFalse(agent._terminal_screen(fake, 4))
        false_heading = replace(fake, boxes=(OCRBox("Avoid defeat to win", .99,.5,.5,.3,.05),))
        self.assertFalse(agent._terminal_screen(false_heading, 4))
        actual = replace(fake, boxes=(OCRBox("GAME OVER", .95,.5,.43,.3,.1),
                                      OCRBox("RETRY", .95,.5,.58,.09,.05)))
        self.assertTrue(agent._terminal_screen(actual, 4))

    @unittest.skipUnless((GGA_ROOT / "gga" / "protocol.py").is_file(), "GGA API 1.3 required")
    def test_confirmed_terminal_returns_retry_on_the_current_grid(self):
        from gga.protocol import Observation, tools

        agent = ChimeraAgent(enable_ocr=False, mode="compiler")
        self.addCleanup(agent.close)
        agent.bootstrap.active = False
        agent.mod._last_small_bgr = make_screen()
        agent.mod.update = lambda obs, **_: perception(obs.frame)
        agent._poll_gameplay_ocr = lambda obs, state, frame, epoch, cadence: OCRResult(
            OCRStamp(epoch, agent.bootstrap.menu_generation, frame),
            (OCRBox("GAME OVER", .95, .5, .40, .32, .08), OCRBox("RETRY", .97, .5, .59, .11, .05)),
            .4,
        )
        obs = Observation(**vars(make_observation(24, controls="Click Retry after game over.")))
        action = agent.step(obs, tools(320, 180))
        self.assertEqual(agent.bootstrap.reentry_count, 1)
        self.assertEqual(action.tool, "click")
        self.assertTrue(action.meta["reason"].startswith("bootstrap:ocr_"))
        self.assertEqual(agent.ledger.pending_source_frame, 24)

    def test_numeric_and_bandit_keep_weak_readings_uncredited(self):
        tracker = NumericHUDTracker()
        stamp = FrameStamp(1,1,4)
        low = OCRResult(OCRStamp(1,1,4), (OCRBox("SCORE 400", .42,.5,.06,.22,.04),), .5)
        self.assertFalse(tracker.observe(stamp, low))
        self.assertEqual(tracker.known["score_delta"], TriState.UNKNOWN)
        bandit = SkillPortfolioBandit(stall_attempts=1, outcome_frames=8)
        bandit.record_action(1, "aim_and_fire", 0)
        bandit.observe((ProgressEvent("action_accepted",0.,1.,(0,4),1,1.),
                        ProgressEvent("score_delta",0.,10.,(4,8),None,.9)), 8)
        self.assertTrue(bandit.stalled)
        self.assertLess(bandit.preferences(8)["aim_and_fire"], 0)

    def test_forge_modal_export_keeps_its_source_pool(self):
        from test_wild_js13k_and_corpus import _request

        collector = CorpusCollector("example", "cards", 42, "rule", source_pool=FORGE_MODAL_POOL,
                                    source_catalog="blindspot", mutate=False)
        request = _request(61, "dialog_modal")
        self.assertTrue(collector.add(request, source_phase="playing"))
        with TemporaryDirectory() as output:
            export_corpus(collector.captures, output, limit=1, workers=2)
            row = json.loads((Path(output) / FORMAL_MANIFEST).read_text(encoding="utf-8"))
            self.assertEqual(row["source_pool"], "forge_modal_augment")
            self.assertEqual(row["category"], "dialogue_modal")
            self.assertEqual(len(row["crop_boxes"]), 2)


if __name__ == "__main__":
    unittest.main()
