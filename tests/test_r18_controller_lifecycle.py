"""R18 owner/arbitration regressions against real Chimera and GGA validation.

These checks require the installed official CPU runtime. Missing prerequisites
are explicit skips, never replaced by a counterfeit protocol module.
"""
from __future__ import annotations

import importlib.util
import io
import os
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from src.game_compiler.compiler import CompiledPolicyArtifact
from src.game_compiler.contracts import FrameStamp, TriState
from src.game_compiler.program_ir import validate_program_spec
from src.game_compiler.program_runtime import is_release_proposal, release_proposal
from src.game_compiler.policy_engine import validate_policy_spec

HAS_RUNTIME = all(importlib.util.find_spec(name) is not None for name in ("gga", "cv2"))
if HAS_RUNTIME:
    from gga.protocol import validate
    from src.chimera_agent import ChimeraAgent
    from src.game_compiler.competition_orchestrator import CompetitionOrchestrator


def observation(frame=4, *, remaining=600., held=None):
    image = Image.new("RGB", (320, 180), (34, 34, 34))
    ImageDraw.Draw(image).rectangle((60, 70, 258, 124), fill=(100, 140, 160))
    data = io.BytesIO()
    image.save(data, format="JPEG")
    jpeg = data.getvalue()
    return SimpleNamespace(
        frame=frame, elapsed_s=frame / 20, image=jpeg, frames=[(frame / 20, jpeg)], history=[],
        info={"width": 320, "height": 180, "controls": "Arrow keys move.", "grid_frames": 4,
              "fps": 20, "remaining_s": remaining}, program=[],
        held=held or {"keys": [], "buttons": [], "pointer": None}, last_action={},
    )


def program():
    return {"schema_version": "ggc_program_v1", "ttl_frames": 120, "max_wall_s": 10.,
            "initial_state": "watch", "registers": {},
            "states": {"watch": [{"when": True, "intent": {"kind": "release"}}]}}


@unittest.skipUnless(HAS_RUNTIME, "requires real installed gga and cv2; no substitute runtime")
class ControllerLifecycleTests(unittest.TestCase):
    def agent(self, **extra):
        with patch.dict(os.environ, {"GGC_PROGRAM_RUNTIME": "1", "GGC_TEMPORAL_EVIDENCE": "1",
                                     "GGC_EPISODE_MEMORY": "1", "GGC_CONTROL_RECOVERY": "1"}):
            result = ChimeraAgent(mode="compiler", enable_ocr=False, vlm_subprocess=False, **extra)
        self.addCleanup(result.close)
        return result

    def install(self, agent):
        compiler = agent._compiler
        spec, errors = validate_program_spec(program())
        self.assertEqual(errors, [])
        stamp = compiler._last_stamp or FrameStamp(agent.ledger.episode_epoch, 0, 4)
        self.assertTrue(compiler._program.install(spec, stamp, stamp, agent.ledger.epoch, "lifecycle"))
        return compiler

    def assert_release(self, action):
        expected = release_proposal("fixture")
        self.assertEqual(action.tool, expected.tool)
        self.assertEqual(action.params, validate(expected.tool, expected.action_params(), 320, 180))
        self.assertNotIn("validated_fallback", action.meta)

    def test_duplicate_packet_emergency_releases_even_without_held_inputs(self):
        clock = [0.]
        orchestrator = CompetitionOrchestrator(clock=lambda: clock[0], rss_provider=lambda: 0.,
                                               vram_provider=lambda: None)
        agent = self.agent(enable_orchestrator=True, orchestrator=orchestrator)
        agent.step(observation(), [])
        compiler = self.install(agent)
        clock[0] = orchestrator.config.runtime_guard.total_wall_budget_s + 1.
        action = agent.step(observation(), [])
        self.assert_release(action)
        self.assertIn("orchestrator_emergency_skip", action.meta["reason"])
        self.assertFalse(compiler._program.active)
        self.assertIsNone(compiler.take_program_release())
        self.assertEqual(compiler._control_metrics.stats()["model_dispatched"], 0)

    def test_same_turn_release_has_priority_over_bootstrap_command(self):
        agent = self.agent(enable_orchestrator=False)
        agent.step(observation(), [])
        compiler = self.install(agent)

        def discover_transition(*args, **kwargs):
            compiler._revoke_program("scene_changed")
            return compiler.take_program_release()

        with patch.object(agent.bootstrap, "step", return_value=("press_key", {"key": "Enter"}, "boot_fixture")), \
                patch.object(compiler, "tick", side_effect=discover_transition):
            action = agent.step(observation(8), [])
        self.assert_release(action)
        self.assertIn("scene_changed", action.meta["reason"])
        self.assertFalse(compiler._program.active)

    def test_terminal_packet_releases_future_program_and_clears_it(self):
        agent = self.agent(enable_orchestrator=False)
        agent.step(observation(), [])
        compiler = self.install(agent)
        action = agent.step(observation(8, remaining=0.), [])
        self.assert_release(action)
        self.assertFalse(compiler._program.active)
        self.assertIsNone(compiler.take_program_release())

    def test_owner_transition_is_drained_before_successor_action_not_next_packet(self):
        agent = self.agent(enable_orchestrator=False)
        agent.step(observation(), [])
        compiler = self.install(agent)
        handoff = compiler.prepare_selected_action("press_key", "boot_successor")
        self.assertTrue(is_release_proposal(handoff))
        self.assertFalse(compiler._program.active)
        self.assertIsNone(compiler.prepare_selected_action("press_key", "boot_successor"))
        self.assertIsNone(compiler.take_program_release())

    def test_program_install_consumes_old_option_release_before_new_decisions(self):
        agent = self.agent(enable_orchestrator=False)
        agent.step(observation(), [])
        compiler = agent._compiler
        compiler._allow_vlm_policy = True
        stamp = compiler._last_stamp
        raw = {"schema_version": "ggc_policy_v2", "ttl_frames": 120, "model_class": "unknown",
               "weights": {"survive": 1., "reward": .8, "progress": .5, "explore": .3}, "rules": [],
               "params": {"ttc_horizon_frames": 8, "dodge_margin_px": 16., "bfs_horizon": 8,
                          "bfs_budget_us": 2000, "roi_min_samples": 2, "stall_frames": 120,
                          "program_v1": program()}}
        spec, errors = validate_policy_spec(raw, program_runtime_enabled=True)
        self.assertEqual(errors, [])
        artifact = CompiledPolicyArtifact(spec, stamp, {})
        compiler._option = object()
        compiler._option_release = "old_owner"
        result = SimpleNamespace(compiled_policy=artifact, status="ready", schema_valid=True,
                                 telemetry={"document_epoch": agent.ledger.epoch}, request_id="new_program")
        compiler._accept_policy_result(result, stamp)
        self.assertTrue(compiler._program.active)
        self.assertIsNone(compiler._option)
        self.assertIsNone(compiler._option_release)
        view = compiler._policy_availability_view
        output = compiler._program.tick(replace(view, facts={**view.facts, "scene_changed": TriState.FALSE}),
                                        agent.ledger.epoch)
        self.assertTrue(is_release_proposal(output.proposal))
        self.assertTrue(compiler._program.active)
        self.assertEqual(compiler._control_metrics.stats()["receipt_confirmed_model_frames"], 0)


if __name__ == "__main__":
    unittest.main()
