"""Exercise the official single-Agent, many-game lifecycle without a browser."""

from __future__ import annotations

import json
import os
import sys
import time
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GGA_ROOT = Path(os.environ.get("GGA_ROOT", ROOT / "data")).resolve()
HAS_GGA = (GGA_ROOT / "gga" / "protocol.py").is_file()
if str(GGA_ROOT) not in sys.path:
    sys.path.insert(0, str(GGA_ROOT))

from src.chimera_agent import ChimeraAgent
from src.dynamics_identifier import ProbeSample
from src.game_compiler.compiler import BackendOutput
from src.game_compiler.contracts import TriState
from src.game_compiler.dsl import parse_validate
from src.game_compiler.skills import SKILL_CATALOG
from src.game_lifecycle import LifecycleState
from src.neural_virtual_mod import TrackedEntity
from src.ocr_helper import OCRBox, OCRStamp

VIEWPORTS = ((320, 180), (480, 480), (640, 640), (1280, 720), (1600, 900), (1600, 1000))
CONTROLS = (
    "Click PLAY. WASD moves.", "Press Space to start. Left and right steer.",
    "Click the ENTER rune at the lower right. Arrow keys move.",
    "Click to start. Drag the piece to aim and release.", "",
    "After the loading bar, press J to start. IJKL moves.",
)
OBSERVE_PLAN = json.dumps({
    "schema_version": "ggc_dsl_v1",
    "primary": {
        "option_id": "observe_for_change",
        "goal": "Observe this scene",
        "steps": [{"op": "call_skill", "skill_id": "observe", "max_frames": 4}],
        "postconditions": [{"fact": "animation_active", "expected": "TRUE"}],
    },
})
FORBIDDEN_PLAN = json.dumps({
    "schema_version": "ggc_dsl_v1",
    "primary": {
        "option_id": "forbidden_absolute_click",
        "goal": "Attempt an unsupported absolute click",
        "steps": [{"op": "call_skill", "skill_id": "activate_target", "args": {"x": 99, "y": 99}}],
        "postconditions": [{"fact": "animation_active", "expected": "TRUE"}],
    },
})


class ControlledBackend:
    def __init__(self):
        self.block_stamp = None
        self.entered = Event()
        self.release = Event()

    def compile(self, request):
        if request.stamp == self.block_stamp:
            self.entered.set()
            if not self.release.wait(3):
                raise TimeoutError("test did not release the old request")
            return BackendOutput(OBSERVE_PLAN, gpu_seconds=12.0)
        return FORBIDDEN_PLAN


def picture(size: tuple[int, int], episode: int) -> bytes:
    width, height = size
    bgr = np.full((height, width, 3), (30 + episode % 34, 43, 58), np.uint8)
    cv2.rectangle(bgr, (width // 3, height // 3), (width * 2 // 3, height * 2 // 3), (130, 175, 215), -1)
    cv2.putText(bgr, str(episode), (width // 12, height // 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 240, 250), 2)
    ok, encoded = cv2.imencode(".jpg", bgr)
    if not ok:
        raise RuntimeError("test JPEG encoding failed")
    return encoded.tobytes()


@unittest.skipUnless(HAS_GGA, "official API 1.3 is supplied via GGA_ROOT")
class SequentialAgentStabilityTests(unittest.TestCase):
    def agent(self, mode: str, backend=None, **options) -> ChimeraAgent:
        agent = ChimeraAgent(mode=mode, enable_ocr=False, capture_hud=True,
                             compiler_backend=backend, compiler_route="periodic", **options)
        self.addCleanup(agent.close)
        agent.ocr._enabled = True
        agent.ocr._detect_jpeg_bytes = lambda *_: [OCRBox("PLAY", 0.96, 0.5, 0.5, 0.32, 0.21)]
        return agent

    def step(self, agent, size, controls, jpeg, frame, previous=None, *, drop=None, terminal=False):
        from gga.protocol import Action, Observation, tools, validate

        receipt = {} if previous is None else {
            "tool": previous.tool, "ok": True, "frame": frame, "received_frame": frame - 3,
            "run_frame": frame - 3, "wall_latency_s": 0.001,
        }
        if drop is not None:
            receipt["dropped"] = [{"tool": previous.tool, "code": drop, "reason": "test boundary"}]
        obs = Observation(
            image=jpeg,
            frame=frame,
            elapsed_s=frame / 20,
            info={
                "width": size[0], "height": size[1], "fps": 20, "grid_frames": 4,
                "remaining_s": 0.0 if terminal else 600 - frame / 20,
                "controls": controls, "description": "Synthetic lifecycle contract",
            },
            frames=[] if terminal or frame == 0 else [(frame / 20, jpeg)],
            held={"keys": [], "buttons": [], "pointer": None},
            last_action=receipt,
        )
        action = agent.step(obs, tools(*size))
        self.assertIsInstance(action, Action)
        self.assertEqual(validate(action.tool, action.params, *size), action.params)
        return obs, action

    def ready_ocr(self, agent, min_frame):
        epoch, generation = agent.ledger.episode_epoch, agent.bootstrap.menu_generation
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            result = agent.ocr.poll_stamped(epoch, generation, min_frame=min_frame)
            if result is not None:
                return result
            time.sleep(0.001)
        self.fail("test OCR snapshot did not complete")

    def seed_visual_state(self, agent):
        agent.mod._tracks[99] = TrackedEntity(
            99, .25, .40, .1, 0, .05, .06, .003, (0, 130, 240), age=5, causal_score=.66,
        )
        agent.mod._camera_causal_score = .7
        agent.mod._suspected_hazard_prototypes.append(((0, 130, 240), .003))
        agent.mod._lifecycle.update(death_ui=True)
        agent.mod._lifecycle.update(death_ui=True)
        agent.dynamics.add(ProbeSample(dt_s=.05, action=(1, 0), displacement=(.01, 0)))
        self.assertEqual(agent.mod._lifecycle.state, LifecycleState.DEATH_SUSPECTED)
        self.assertEqual(agent.dynamics.estimate().samples, 1)
        self.assertTrue(agent.mod._forensic_ring)

    def assert_visual_reset(self, agent, width, height, frame):
        self.assertEqual((agent._last_state.width, agent._last_state.height), (width, height))
        self.assertEqual(agent.mod._camera_causal_score, 0.0)
        self.assertFalse(agent.mod._tracks)
        self.assertFalse(agent.mod._suspected_hazard_prototypes)
        self.assertEqual([entry.frame_idx for entry in agent.mod._forensic_ring], [frame])
        self.assertEqual(len(agent.mod._thumb_history), 1)
        self.assertEqual(agent.mod._lifecycle.state, LifecycleState.UNKNOWN)
        self.assertEqual(agent.dynamics.estimate().samples, 0)

    def seed_macro(self, controller, view):
        plan = parse_validate(OBSERVE_PLAN, SKILL_CATALOG, issued_stamp=view.stamp)
        self.assertTrue(controller.macro.start(plan, view))
        proposal = controller.macro.tick(view, {})
        self.assertIsNotNone(proposal)
        self.assertTrue(controller.macro.mark_dispatched(proposal, 999))
        self.assertEqual(controller.macro._calls_made, 1)

    def test_one_agent_per_mode_runs_thirty_two_sequential_episodes(self):
        from src.game_compiler.skill_cards import MECHANISMS, MechanismSignature, SkillOutcome

        anchor = MechanismSignature(capabilities=("mouse",), mechanics=("drag",),
                                    facts={"gameplay_confirmed": TriState.TRUE})
        mechanic_catalogue = sorted(MECHANISMS)
        for mode in ("rule", "shadow", "compiler"):
            backend = None if mode == "rule" else ControlledBackend()
            agent = self.agent(
                mode, backend, enable_skill_cards=mode != "rule",
                skill_card_mode="active" if mode == "compiler" else "shadow", skill_card_capacity=8,
            )
            controller = agent._compiler
            store = agent.skill_cards
            previous_epoch = 0
            old_generation = None
            for episode in range(32):
                with self.subTest(mode=mode, episode=episode):
                    size, controls = VIEWPORTS[episode % len(VIEWPORTS)], CONTROLS[episode % len(CONTROLS)]
                    jpeg = picture(size, episode)
                    self.assertIs(agent._compiler, controller)
                    self.assertIs(agent.skill_cards, store)
                    _, first = self.step(agent, size, controls, jpeg, 0)
                    epoch = agent.ledger.episode_epoch
                    self.assertEqual(epoch, previous_epoch + 1)
                    self.assertEqual(agent.ledger.epoch, 0)
                    self.assertEqual(agent.ledger.pending_source_frame, 0)
                    self.assertEqual(agent.ledger.receipt_hits, 0)
                    self.assertEqual(set(agent.ledger._pre_by_frame), {(0, 0)})
                    self.assertEqual(set(agent.ledger._post_by_frame), {(0, 0)})
                    self.assertTrue(agent.bootstrap.active)
                    self.assertFalse(agent.bootstrap.bootstrap_uncertain)
                    self.assertEqual(agent.bootstrap.reentry_count, 0)
                    self.assertTrue(all(row["frame"] == 0 for row in agent.bootstrap.handoff_trace))
                    if agent.bootstrap._awaiting_verification:
                        self.assertEqual(agent.bootstrap._action_sent_frame, 0)
                    self.assertEqual(agent._turn, 1)
                    self.assertEqual(len(agent._step_times_ms), 1)
                    self.assert_visual_reset(agent, *size, 0)
                    if old_generation is not None:
                        self.assertIsNone(agent.ocr.poll_stamped(*old_generation))
                    if controller is not None:
                        old_card = [card for card in store.suggest(anchor) if card.skill_id == "drag_throw"]
                        self.assertEqual([card.effects for card in old_card], [episode] if episode else [])
                        prior = store.ranking_prior(anchor)
                        if mode == "compiler" and episode:
                            self.assertGreater(prior["drag_throw"], 0)
                        else:
                            self.assertFalse(prior)
                        self.assertFalse(controller.macro.active)
                        self.assertEqual(controller.macro._calls_made, 0)
                        self.assertEqual(controller.stats()["macro_aborts"], 0)
                        self.assertEqual(controller.stats().get("plans_started", 0), 0)
                        self.assertFalse(controller.progress.recent())
                        self.assertIsNone(controller.progress._pending_effect)
                        self.assertEqual(controller.progress._prev_view.stamp.episode_epoch, epoch)
                        self.assertFalse(controller.progress._prev_view.targets)
                        self.assertLessEqual(controller.router.consult_count, 1)
                        self.assertTrue(controller.worker.drain(2))
                    else:
                        self.assertIsNone(store)
                        self.assertNotIn("compiler_stats", agent.telemetry_summary())

                    agent.ocr.offer(OCRStamp(epoch, agent.bootstrap.menu_generation, 0), jpeg)
                    self.ready_ocr(agent, 0)
                    _, action = self.step(agent, size, controls, jpeg, 4, first)
                    self.assertGreater(agent.ledger.receipt_hits, 0)
                    if controller is not None:
                        self.assertEqual(controller.stats()["recent_completions"][-1]["status"], "invalid")
                        self.assertFalse(controller.stats()["recent_completions"][-1]["schema_valid"])
                        self.assertEqual(controller.stats().get("proposals_dispatched", 0), 0)
                    self.assertNotEqual(action.meta["reason"], "forbidden_absolute_click")

                    if episode % 3 == 0:
                        self.seed_visual_state(agent)
                        old_generation = (epoch, agent.bootstrap.menu_generation)
                        old_frame = agent.ledger.epoch
                        _, action = self.step(agent, size, controls, jpeg, 8, action,
                                              drop="reload" if episode % 2 else "relaunch")
                        self.assertEqual(agent.ledger.episode_epoch, epoch)
                        self.assertEqual(agent.ledger.epoch, old_frame + 1)
                        self.assertEqual(agent.bootstrap.reentry_count, 1)
                        self.assertTrue(agent.bootstrap.active)
                        self.assertIsNone(agent.ocr.poll_stamped(*old_generation))
                        self.assert_visual_reset(agent, *size, 8)

                    frame = 900
                    # The perception, progress and input caches all held this episode when it ended.
                    agent.bootstrap.active = False
                    _, action = self.step(agent, size, controls, jpeg, frame)
                    if controller is not None:
                        self.assertTrue(controller.worker.drain(2))
                        self.assertTrue(controller.progress.recent())
                        view = controller.progress._prev_view
                        self.seed_macro(controller, view)
                        controller._turn_counts["plans_started"] += 1
                        store.record(SkillOutcome(anchor, "drag_throw", effect_observed=True))
                        different = MechanismSignature(
                            capabilities=("keyboard",),
                            mechanics=tuple(name for bit, name in enumerate(mechanic_catalogue)
                                            if episode & (1 << bit)),
                        )
                        store.record(SkillOutcome(different, "observe", effect_observed=False))
                        serialized = json.loads(store.to_json())["cards"]
                        self.assertLessEqual(len(serialized), 8)
                        self.assertNotIn("episode_epoch", json.dumps(serialized))
                        self.assertNotIn("handle_id", json.dumps(serialized))
                    self.seed_visual_state(agent)
                    old_generation = (epoch, agent.bootstrap.menu_generation)
                    self.assertTrue(agent.ocr.offer(OCRStamp(*old_generation, frame), jpeg))
                    self.ready_ocr(agent, frame)

                    self.assertLessEqual(len(agent.ledger._pre_by_frame), agent.ledger.max_frames)
                    self.assertLessEqual(len(agent.ledger._post_by_frame), agent.ledger.max_frames)
                    self.assertLessEqual(len(agent.mod._forensic_ring), agent.mod._forensic_ring.maxlen)
                    self.assertLessEqual(len(agent.mod._tracks), agent.mod.max_entities)
                    if episode % 2 == 0 or episode == 31:
                        offered = controller.worker.stats()["offered"] if controller is not None else 0
                        _, terminal = self.step(agent, size, controls, jpeg, frame + 4, action, terminal=True)
                        self.assertEqual((terminal.tool, terminal.meta["reason"]), ("skip", "episode_terminal"))
                        self.assertIsNone(agent.ledger.pending_source_frame)
                        self.assertIsNone(agent.ocr.poll_stamped(*old_generation))
                        if controller is not None:
                            self.assertFalse(controller.macro.active)
                            self.assertFalse(controller.worker.inflight)
                            self.assertEqual(controller.worker.stats()["offered"], offered)
                    previous_epoch = epoch
            agent.close()
            if controller is not None:
                self.assertFalse(controller.worker._thread.is_alive())

    def test_started_worker_result_cannot_enter_the_next_episode(self):
        backend = ControlledBackend()
        agent = self.agent("compiler", backend)
        self.addCleanup(backend.release.set)
        controller = agent._compiler
        size = (320, 180)
        original = picture(size, 1)
        self.step(agent, size, CONTROLS[0], original, 0)
        self.assertTrue(controller.worker.drain(2))
        last, _ = self.step(agent, size, CONTROLS[0], original, 4)
        self.assertTrue(controller.worker.drain(2))
        view = controller.progress._prev_view
        request = controller.builder.request(last, view, agent.mod.last_small_bgr, ())
        running = replace(request, stamp=replace(request.stamp, frame=8))
        backend.block_stamp = running.stamp
        self.assertTrue(controller.worker.offer(running))
        self.assertTrue(backend.entered.wait(2))
        stale_before = controller.worker.stats()["stale_results"]

        next_size = (480, 480)
        next_picture = picture(next_size, 2)
        _, initial = self.step(agent, next_size, CONTROLS[2], next_picture, 0)
        self.assertNotEqual(agent.ledger.episode_epoch, running.stamp.episode_epoch)
        self.assertEqual(agent.ledger.pending_source_frame, 0)
        self.assertEqual(initial.meta["boot_active"], True)
        backend.release.set()
        self.assertTrue(controller.worker.drain(2))
        self.assertGreater(controller.worker.stats()["stale_results"], stale_before)
        self.assertEqual(controller.worker.stats()["schema_valid"], 1)
        self.assertEqual(controller.worker.gpu_s, 12.0)
        self.assertEqual(controller.worker.gpu_seconds_for(agent.ledger.episode_epoch), 0.0)
        self.step(agent, next_size, CONTROLS[2], next_picture, 4, initial)
        self.assertEqual(controller.router.gpu_seconds, 0.0)
        self.assertFalse(controller.macro.active)
        self.assertEqual(controller.stats().get("proposals_dispatched", 0), 0)
        completion = controller.worker._result
        if completion is not None:
            self.assertEqual(completion[1].stamp.episode_epoch, agent.ledger.episode_epoch)

    def test_telemetry_working_set_stays_bounded_under_repeated_observations(self):
        agent = self.agent("rule")
        size = (80, 64)
        jpeg = picture(size, 0)
        self.step(agent, size, "", jpeg, 0)
        obs, _ = self.step(agent, size, "", jpeg, 4)
        for _ in range(3100):
            self.assertEqual(agent.step(obs, []).meta["reason"], "duplicate_observation")
        self.assertEqual(len(agent._step_times_ms), 3000)
        self.assertEqual(len(agent._mod_times_ms), 3000)
        self.assertEqual(agent.ledger.pending_source_frame, 4)
        self.assertEqual(agent.telemetry_summary()["duplicate_frame_turns"], 3100)


if __name__ == "__main__":
    unittest.main()
