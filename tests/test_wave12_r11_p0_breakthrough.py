"""Fast, receipt-backed regression tests for Wave 12 compiler recovery."""

from unittest.mock import patch
import unittest

import cv2
import numpy as np

import test_ggc_compiler_integration as fixtures
from test_ggc_compiler_integration import make_observation, make_screen, perception
from test_wave10_cpg import _entity
from test_wave11_ui_state import _choices, _playfield
from gga.protocol import Action, validate

from src.action_ledger import ActionLedger
from src.chimera_agent import ChimeraAgent, _infer_move_keys
from src.game_compiler.contracts import TriState
from src.game_compiler.controller import CompilerController
from src.game_compiler.evidence_extractor import _REJECT_LIMIT, _candidate_keys
from src.game_compiler.frame_view import _controls
from src.game_compiler.safety_shield import SafetyShield, click_target
from src.neural_virtual_mod import TrackedEntity
from src.ocr_helper import OCRBox, OCRResult, OCRStamp
from src.ui_bootstrap import UIBootstrapEngine


NO_ARROWS = "The arrow keys do nothing. Use W/A/S/D to move, Space to start."
NO_MOUSE = "There is no mouse input. Arrow keys steer, Space bombs."
NO_KEYBOARD = "No keyboard. Move mouse to steer, click to jump."
LAUNCH = "Click or Space to launch. J / L move."
PLAYFIELD = _playfield()
STILL = np.full_like(PLAYFIELD, 88)


def _choice_fixture():
    image = _choices(PLAYFIELD)
    text = "Choose one"
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, .65, 2
    (width, height), _ = cv2.getTextSize(text, font, scale, thickness)
    rows, columns = image.shape[:2]
    x, y = (columns - width) // 2, 31
    cv2.putText(image, text, (x, y), font, scale, (244, 244, 244), thickness, cv2.LINE_AA)
    title = OCRBox(text, .99, (x + width / 2) / columns, (y - height / 2) / rows,
                   width / columns, height / rows)
    return image, title


CARDS, CHOICE_TITLE = _choice_fixture()
CARDS_JPEG = cv2.imencode(".jpg", CARDS)[1].tobytes()


class BriefParsingTests(unittest.TestCase):
    def test_r11_briefs(self):
        examples = (
            (NO_ARROWS, {"keyboard"}, dict(move_up=("w",), move_left=("a",), move_down=("s",), move_right=("d",))),
            (NO_MOUSE, {"keyboard"}, dict(move_up=("ArrowUp",), move_down=("ArrowDown",),
                                          steer_left=("ArrowLeft",), steer_right=("ArrowRight",), action_btn=("Space",))),
            (NO_KEYBOARD, {"mouse"}, {}),
            (LAUNCH, {"keyboard", "mouse"}, dict(move_left=("j",), move_right=("l",), action_btn=("Space",))),
            ("I/J/K/L to move", {"keyboard"}, dict(move_up=("i",), move_left=("j",), move_down=("k",), move_right=("l",))),
        )
        for brief, expected_capabilities, expected_semantics in examples:
            with self.subTest(brief=brief):
                capabilities, keys = _controls(brief, gameplay=True)
                self.assertEqual(capabilities, expected_capabilities)
                self.assertEqual(_candidate_keys(brief, keys), expected_semantics)
                self.assertEqual(set(_infer_move_keys(brief)), set(keys))

    def test_separators_and_local_negation(self):
        for group in ("W/A/S/D", "W, A, S, D", "W A S D"):
            with self.subTest(group=group):
                self.assertEqual(_infer_move_keys(f"Use {group} to move."), ("d", "s", "a", "w"))
        for group in ("A / D", "J L", "Z / X"):
            with self.subTest(group=group):
                self.assertEqual(_infer_move_keys(f"{group} move."), (group[-1].lower(), group[0].lower()))
        for negation in ("Without mouse", "It does not use the mouse", "The mouse is not used",
                         "Mouse is disabled", "Don't use the mouse"):
            brief = f"{negation}, but Z / X to fire. Press Space / Enter to jump."
            with self.subTest(negation=negation):
                capabilities, keys = _controls(brief, gameplay=True)
                self.assertEqual(capabilities, {"keyboard"})
                self.assertFalse(keys)
                self.assertEqual(_candidate_keys(brief, keys), {"action_btn": ("z", "x"), "jump_btn": ("Space", "Enter")})


class ControllerHarness:
    def __init__(self, *, viewport=(960, 540)):
        self.controller = CompilerController(None)
        self.ledger = ActionLedger()
        self.bootstrap = UIBootstrapEngine()
        self.bootstrap.active = False
        self.previous = None
        self.viewport = viewport
        self.offered = self.view = None

    def tick(self, frame, image, *, brief="Use arrow keys to move.", control=True, acknowledge=True,
             dispatch=True, send=None, held=None, program=None, **state_changes):
        if program is None:
            program = []
            if acknowledge and self.previous is not None and self.previous.tool == "sequence":
                start = frame
                for step in self.previous.params["steps"]:
                    end = start + step["duration_frames"]
                    program.append({"start_frame": start, "end_frame": end, "buttons": [], **step})
                    start = end
        obs = make_observation(frame, self.previous if acknowledge else None, controls=brief,
                               program=program, held=held)
        obs.info.update(width=self.viewport[0], height=self.viewport[1])
        if image is CARDS:
            obs.image, obs.frames = CARDS_JPEG, [(obs.elapsed_s, CARDS_JPEG)]
        self.ledger.on_observation(obs)
        ocr = state_changes.pop("ocr", None)
        self.state = perception(frame, **state_changes)
        if ocr is None and image is CARDS and self.state.picture_frame == frame and not self.state.reused_picture:
            stamp = OCRStamp(self.ledger.episode_epoch, self.bootstrap.menu_generation, frame)
            ocr = OCRResult(stamp, (CHOICE_TITLE,), 0.)
        with patch.object(SafetyShield, "filter", wraps=SafetyShield.filter) as shield:
            result = self.controller.tick(obs, self.ledger, self.state, ocr, self.bootstrap, image, can_control=control)
        self.view, _, self.offered, _ = shield.call_args.args if shield.called else (None, None, None, None)
        if send is not None:
            tool, params = "sequence", {"steps": [{"keys": [send], "duration_frames": 1},
                                                  {"keys": [], "duration_frames": 0}]}
        else:
            tool, params = (result.tool, result.action_params()) if result is not None and dispatch else ("skip", {})
        action = Action(tool, validate(tool, params, *self.viewport), {"reason": result.evidence if result else "test"})
        self.ledger.record_intent(action.tool, action.params, source_frame=frame, decision_id=frame)
        if result is not None and dispatch:
            self.controller.record_action(result, action, frame, shadow=False)
        self.previous = action
        return result


class ControllerTestCase(unittest.TestCase):
    def harness(self, **kwargs):
        harness = ControllerHarness(**kwargs)
        self.addCleanup(harness.controller.close)
        return harness


class RecoveryTests(ControllerTestCase):
    def test_uncertain_handoff_card_click_is_scaled_current_and_protocol_valid(self):
        harness = self.harness()
        harness.bootstrap.bootstrap_uncertain = True
        harness.tick(4, CARDS, brief=NO_MOUSE, control=False)
        escape = harness.tick(8, CARDS, brief=NO_MOUSE, control=False)
        self.assertEqual(escape.tool, "click")
        self.assertEqual(harness.controller._ui_snapshot.state, "upgrade_choice")
        view = harness.view
        self.assertTrue(view.input_state["modal_open"])
        self.assertTrue(view.input_state["awaiting_commit"])
        self.assertNotIn("mouse", view.capabilities)
        targets = [target for target in view.targets if target.kind == "ui_region"]
        self.assertEqual(len(targets), 3)
        self.assertTrue(all(target.source_frame == 8 and target.expires_at_frame == 12 for target in targets))
        self.assertIs(SafetyShield.filter(view, harness.state, escape, {}), escape)
        target = click_target(view, escape)
        box = next(candidate.bbox for candidate in harness.controller._ui_snapshot.candidates
                   if target.handle_id.endswith(candidate.candidate_id))
        x, y, w, h = (coordinate * 3 for coordinate in box)
        clean = validate(escape.tool, escape.action_params(), *view.viewport)
        self.assertTrue(x <= clean["x"] <= x + w and y <= clean["y"] <= y + h)
        self.assertEqual(harness.controller.stats()["ui_escape_dispatched"], 1)
        with patch.object(harness.controller._policy_executor, "step", wraps=harness.controller._policy_executor.step) as step:
            harness.controller._step_cpg_policy(view, harness.state, view.stamp)
        world = step.call_args.args[0]
        self.assertTrue(world.modal_open and world.awaiting_commit)
        self.assertEqual({t["id"] for t in world.static_targets}, {t.handle_id for t in targets})

    def test_chimera_compiler_step_dispatches_uncertain_ui_recovery(self):
        agent = ChimeraAgent(enable_ocr=False, mode="compiler")
        self.addCleanup(agent.close)
        agent.bootstrap.active = False
        agent.bootstrap.bootstrap_uncertain = True
        agent.mod._last_small_bgr = CARDS
        agent.mod.update = lambda obs, **_: perception(obs.frame)
        fixture = fixtures.ChimeraCompilerIntegrationTests()
        with (patch.object(fixtures, "make_screen", return_value=CARDS),
              patch.object(agent.ocr, "offer", return_value=True) as offer,
              patch.object(agent.ocr, "poll_stamped", return_value=None) as poll):
            first = fixture._step(agent, 4, controls=NO_MOUSE)
            self.assertEqual(first.meta["reason"], "uncertain_observe_only")
            stamp = OCRStamp(agent.ledger.episode_epoch, agent.bootstrap.menu_generation, 4)
            offer.assert_called_once_with(stamp, CARDS_JPEG, reduced=1)
            poll.return_value = OCRResult(stamp, (CHOICE_TITLE,), 0.)
            escape = fixture._step(agent, 8, before=first, controls=NO_MOUSE)
            poll.assert_called_with(stamp.episode_epoch, stamp.menu_epoch, min_frame=4)
        self.assertEqual(escape.tool, "click")
        self.assertTrue(escape.meta["reason"].startswith("ui_state:upgrade_choice:"))
        self.assertEqual(agent.telemetry_summary()["compiler_stats"]["ui_escape_dispatched"], 1)

    def test_collision_evade_preempts_escape_without_poisoning_feedback(self):
        harness = self.harness(viewport=(200, 200))
        harness.tick(4, CARDS)
        hero = _entity(1, (80, 80), (80, 0))
        hazard = _entity(2, (120, 80), (-28, 0), is_hazard_candidate=True)
        program = [{"start_frame": 8, "end_frame": 11, "keys": ["d"], "buttons": []}]
        verified = {"move_left": {"key": "a"}, "move_right": {"key": "d"}}
        with patch("src.game_compiler.controller._verified_controls", return_value=verified):
            evade = harness.tick(8, CARDS, entities=[hero, hazard], hero_id=1, program=program,
                                  held={"keys": ["d"], "buttons": [], "pointer": None})
        self.assertEqual(harness.offered.skill_id, "ui_escape")
        self.assertEqual(evade.evidence, "safety_shield:evade")
        self.assertEqual(evade.params["steps"][0]["keys"], ("a",))
        self.assertEqual(harness.controller.stats()["ui_escape_dispatched"], 0)
        tracker = harness.controller._ui_tracker
        harness.tick(12, PLAYFIELD, motion_ratio=.2)
        self.assertFalse(tracker._tried)
        self.assertFalse(tracker._working_hints)
        self.assertIsNone(tracker._pending)

    def test_matched_receipt_can_learn_escape_but_missing_receipt_cannot(self):
        for acknowledge in (True, False):
            with self.subTest(acknowledge=acknowledge):
                harness = self.harness()
                harness.bootstrap.bootstrap_uncertain = True
                harness.tick(4, CARDS, control=False)
                escape = harness.tick(8, CARDS, control=False)
                self.assertEqual(escape.tool, "click")
                tracker = harness.controller._ui_tracker
                harness.tick(12, CARDS, control=False, acknowledge=acknowledge)
                self.assertFalse(tracker._working_hints)
                self.assertEqual(tracker._pending is not None, acknowledge)
                harness.tick(16, PLAYFIELD, control=False, motion_ratio=.2)
                self.assertEqual(bool(tracker._working_hints), acknowledge)
                self.assertEqual(bool(tracker._tried), acknowledge)

    def test_standard_escape_key_adapter_after_card_candidates(self):
        harness = self.harness()
        harness.bootstrap.bootstrap_uncertain = True
        actions = [harness.tick(frame, CARDS, control=False) for frame in range(4, 36, 4)]
        attempts = [action for action in actions if action is not None and action.skill_id == "ui_escape"]
        self.assertEqual([action.tool for action in attempts], ["click", "click", "click", "sequence"])
        self.assertEqual(attempts[-1].params["steps"][0]["keys"], ("Space",))
        self.assertEqual(attempts[-1].params["steps"][-1]["keys"], ())

    def test_launch_requires_fresh_quiet_grids_and_uses_cooldown(self):
        harness = self.harness()
        for frame in (4, 8, 12):
            result = harness.tick(frame, STILL, brief=LAUNCH)
            self.assertTrue(result is None or result.skill_id != "launch_probe")
        launch = harness.tick(16, STILL, brief=LAUNCH)
        self.assertEqual(launch.skill_id, "launch_probe")
        self.assertEqual(launch.params["steps"][0]["keys"], ("Space",))
        self.assertEqual(launch.params["steps"][-1]["keys"], ())
        self.assertTrue(harness.view.input_state["awaiting_commit"])
        for frame in (20, 24, 28, 32):
            harness.tick(frame, STILL, brief=LAUNCH, picture_frame=frame - 4 if frame == 20 else frame)
        self.assertEqual(harness.controller.stats()["launch_probe_dispatched"], 1)

    def test_launch_click_requires_a_current_visual_button(self):
        harness = self.harness()
        brief = "Click to serve. J / L move."
        for frame in (4, 8, 12, 16):
            result = harness.tick(frame, STILL, brief=brief)
            self.assertTrue(result is None or result.skill_id != "launch_probe")
        ocr = OCRResult(OCRStamp(harness.ledger.episode_epoch, harness.bootstrap.menu_generation, 20),
                        (OCRBox("SERVE", .96, .65, .44, .1, .08),), 0.)
        launch = harness.tick(20, STILL, brief=brief, ocr=ocr)
        self.assertEqual((launch.skill_id, launch.tool), ("launch_probe", "click"))
        self.assertIsNotNone(click_target(harness.view, launch))

    def test_unknown_program_cannot_execute_a_grounded_modal_click(self):
        harness = self.harness()
        harness.bootstrap.bootstrap_uncertain = True
        harness.tick(4, CARDS, control=False)
        refused = harness.tick(8, CARDS, control=False, held={})
        self.assertEqual(harness.offered.skill_id, "ui_escape")
        self.assertEqual(refused.evidence, "safety_shield:unknown:release")
        self.assertEqual(harness.controller.stats()["ui_escape_dispatched"], 0)


class TelemetryAndIsolationTests(ControllerTestCase):
    def test_receipts_separate_verified_emission_from_policy_consumption(self):
        harness = self.harness()
        positions = (.35, .35, .39, .39, .39, .43)
        for frame, x in zip(range(4, 25, 4), positions):
            hero = TrackedEntity(1, x, .5, 0, 0, .04, .04, .0016, (0, 0, 0), age=4)
            harness.tick(frame, STILL, control=False, entities=[hero], hero_id=1,
                         send="ArrowRight" if frame in (4, 16) else None)
        stats = harness.controller.stats()
        self.assertEqual(stats["first_verified_control_emitted_frame"], 24)
        self.assertIsNone(stats["first_verified_control_frame"])
        self.assertEqual(stats["evidence_reject:single_sample_only"], 1)
        self.assertGreater(stats["evidence_reject:no_pending_action"], 0)
        harness.tick(28, STILL, entities=[hero], hero_id=1)
        stats = harness.controller.stats()
        self.assertEqual(stats["first_verified_control_emitted_frame"], 24)
        self.assertEqual(stats["first_verified_control_frame"], 28)
        harness.controller.reset_for_new_game()
        stats = harness.controller.stats()
        self.assertIsNone(stats["first_verified_control_emitted_frame"])
        self.assertIsNone(stats["first_verified_control_frame"])
        self.assertEqual(stats["evidence_reject:single_sample_only"], 0)

    def test_32_games_clear_ui_attempts_evidence_and_telemetry(self):
        harness = self.harness()
        controller = harness.controller
        tracker = controller._ui_tracker
        for game in range(32):
            with self.subTest(game=game):
                harness.ledger.reset_game()
                controller.reset_for_new_game(game + 1)
                harness.previous = None
                stats = controller.stats()
                self.assertTrue(all(value == 0 for key, value in stats.items() if key.startswith("evidence_reject:")))
                self.assertEqual([stats[key] for key in ("ui_escape_proposed", "ui_escape_dispatched", "ui_modal_frames",
                                                         "launch_probe_dispatched")], [0, 0, 0, 0])
                self.assertIsNone(stats["first_verified_control_emitted_frame"])
                self.assertIsNone(stats["first_verified_control_frame"])
                self.assertIsNone(tracker._last_snapshot)
                self.assertIsNone(tracker._pending)
                self.assertFalse(tracker._tried or tracker._working_hints)
                harness.tick(4, CARDS)
                escape = harness.tick(8, CARDS)
                self.assertEqual(escape.skill_id, "ui_escape")
                harness.tick(12, CARDS)
                harness.tick(16, PLAYFIELD, motion_ratio=.2)
                self.assertTrue(tracker._working_hints)
                self.assertGreater(controller.stats()["evidence_reject:no_hero"], 0)
                self.assertEqual(controller.stats()["ui_escape_dispatched"], 1)
        controller.on_restart(20)
        self.assertIsNone(tracker._last_snapshot)
        self.assertFalse(tracker._tried)
        self.assertTrue(tracker._working_hints)
        extractor = controller.builder.evidence
        extractor._reject_counts["no_hero"] = _REJECT_LIMIT - 1
        extractor._reject("no_hero")
        extractor._reject("no_hero")
        self.assertEqual(controller.stats()["evidence_reject:no_hero"], _REJECT_LIMIT)
        controller.reset_for_new_game(33)
        self.assertEqual(controller.stats()["evidence_reject:no_hero"], 0)


class RuleFreezeTests(unittest.TestCase):
    def test_rule_action_hash_matches_pre_wave12_baseline(self):
        fixture = fixtures.ChimeraCompilerIntegrationTests()
        for evidence_enabled in (False, True):
            with self.subTest(evidence_enabled=evidence_enabled):
                agent = ChimeraAgent(enable_ocr=False, mode="rule", evidence_enabled=evidence_enabled)
                self.addCleanup(agent.close)
                agent.bootstrap.active = False
                agent.mod._last_small_bgr = make_screen()
                hero = TrackedEntity(7, .5, .5, 0, 0, .06, .05, .01, (0, 0, 0), age=4)

                def read_perception(obs, **_):
                    alerts = [(8, .25, .8, .5)] if obs.frame == 20 else []
                    return perception(obs.frame, entities=[hero], hero_id=7, ttc_alerts=alerts)

                agent.mod.update = read_perception
                previous = None
                for index, brief in enumerate((NO_ARROWS, "Use WASD to move.", NO_KEYBOARD, LAUNCH)):
                    for turn in range(8):
                        previous = fixture._step(agent, 4 * (index * 8 + turn + 1), previous, controls=brief)
                self.assertEqual(agent._action_hasher.hexdigest(), "9e6e4993d10df245d4083729")


if __name__ == "__main__":
    unittest.main()
