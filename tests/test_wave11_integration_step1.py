"""Wave 11.9 Step-1 integration tests: subprocess VLM, cross-restart memory, and bundle completeness."""

from __future__ import annotations

import json
import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_submission_bundle
from src.chimera_agent import ChimeraAgent
from src.game_compiler.compiler import SubprocessVLMCompilerBackend
from src.game_compiler.contracts import CompileRequest, FrameStamp
from src.game_compiler.controller import CompilerController, _RestartEvidenceExtractor
from src.game_compiler.memory import GameMemory
from src.game_compiler.skills import SKILL_CATALOG


def _mock_vlm_policy_v2_factory():
    """Top-level spawnable factory returning a valid ggc_policy_v2 JSON spec."""

    def infer(_payload: dict) -> str:
        return json.dumps(
            {
                "schema": "ggc_policy_v2",
                "ttl_frames": 60,
                "model_class": "incremental",
                "weights": {"survive": 1.0, "reward": 0.8, "progress": 0.5, "explore": 0.3},
                "rules": [],
                "params": {
                    "ttc_horizon_frames": 8,
                    "dodge_margin_px": 16.0,
                    "bfs_horizon": 8,
                    "bfs_budget_us": 2000,
                    "roi_min_samples": 2,
                    "stall_frames": 120,
                },
            }
        )

    return infer


class TestWave11IntegrationStep1(unittest.TestCase):
    def test_subprocess_vlm_backend_spawn_and_clean_close(self) -> None:
        factory_path = f"{__name__}:_mock_vlm_policy_v2_factory"
        backend = SubprocessVLMCompilerBackend(
            backend_factory_path=factory_path,
            request_timeout_s=15.0,
        )
        ctrl = CompilerController(backend=backend, shadow=False)
        try:
            self.assertTrue(ctrl.stats()["vlm_subprocess_enabled"])
            stamp = FrameStamp(episode_epoch=1, scene_epoch=1, frame=40)
            req = CompileRequest(
                "req_subproc_v2",
                stamp,
                "",
                "",
                (320, 180),
                {"gameplay_confirmed": "TRUE"},
                (),
                (),
                SKILL_CATALOG,
            )
            self.assertTrue(ctrl.worker.offer(req))
            result = None
            deadline = time.monotonic() + 12.0
            while time.monotonic() < deadline and result is None:
                result = ctrl.worker.poll_result(stamp)
                if result is None:
                    time.sleep(0.02)
            self.assertIsNotNone(result, "Subprocess VLM did not return a compile result in time")
            self.assertIsNotNone(result.compiled_policy)
            self.assertEqual(result.compiled_policy.spec.model_class, "incremental")
            self.assertTrue(result.compiled_policy.is_current(stamp))
        finally:
            ctrl.close()
            self.assertIsNone(backend._client)

    def test_same_game_restart_inherits_controls_and_grid_while_new_game_wipes_all(self) -> None:
        memory = GameMemory()
        memory.on_new_game(1)
        memory.verified_controls["move_left"] = {
            "key": "ArrowLeft",
            "verified_frame": 24,
            "confidence": 0.92,
            "provenance": ("causal_control_probe",),
            "latency_frames": 1,
            "samples": (12.0, 12.5),
            "camera_compensated": False,
        }
        memory.verified_controls["move_right"] = {
            "key": "ArrowRight",
            "verified_frame": 32,
            "confidence": 0.90,
            "provenance": ("causal_control_probe",),
            "latency_frames": 1,
            "samples": (11.8, 12.2),
            "camera_compensated": False,
        }

        ctrl = CompilerController(backend=None, game_memory=memory, shadow=False)
        try:
            ctrl._remember_grid_edge(10, "right", 11)
            ctrl._remember_grid_edge(11, "left", 10)
            self.assertEqual(ctrl._grid_edges[10]["right"], 11)

            # Same-game restart should inherit verified_controls and preserve grid edges
            ctrl.on_restart(frame=200)
            self.assertEqual(ctrl.stats()["cross_restart_controls_inherited"], 2)
            self.assertEqual(ctrl._grid_edges[10]["right"], 11)

            extractor = ctrl._restart_evidence
            self.assertIsInstance(extractor, _RestartEvidenceExtractor)
            assert extractor is not None
            extractor._candidates = {"move_left": ("ArrowLeft",), "move_right": ("ArrowRight",)}
            stamp_life2 = FrameStamp(episode_epoch=1, scene_epoch=2, frame=220)
            keys, live = extractor._verified(stamp_life2)
            self.assertEqual(keys.get("move_left"), "ArrowLeft")
            self.assertEqual(keys.get("move_right"), "ArrowRight")
            self.assertIn("same_game_restart", live["move_left"]["provenance"])

            # Switching to a new game must wipe 100% of cross-game state (strict F13)
            ctrl.reset_for_new_game(game_epoch=2)
            self.assertEqual(len(memory.verified_controls), 0)
            self.assertEqual(len(ctrl._grid_edges), 0)
            self.assertEqual(len(ctrl._restart_grid_edges), 0)
            self.assertIsNone(ctrl._vlm_policy)
            self.assertEqual(len(ctrl._vlm_policy_cache), 0)
            keys_new, live_new = extractor._verified(FrameStamp(episode_epoch=2, scene_epoch=1, frame=12))
            self.assertEqual(keys_new, {})
            self.assertEqual(live_new, {})
        finally:
            ctrl.close()

    def test_rule_mode_unaffected_by_subprocess_env(self) -> None:
        with patch.dict(os.environ, {"GGC_VLM_SUBPROCESS": "1"}, clear=False):
            agent = ChimeraAgent(enable_ocr=False, mode="rule")
            try:
                self.assertEqual(agent.mode, "rule")
                self.assertIsNone(agent._compiler)
            finally:
                agent.close()

    def test_submission_bundle_includes_all_wave10_and_wave11_runtime_modules(self) -> None:
        expected = (
            "src/game_compiler/som.py",
            "src/game_compiler/vlm_server.py",
            "src/game_compiler/flow_tracker.py",
            "src/game_compiler/behaviors_v3.py",
            "src/game_compiler/attribution.py",
            "src/game_compiler/visual_reward.py",
            "src/game_compiler/topo_planner.py",
            "src/game_compiler/cpg_v3_graph.py",
            "src/game_compiler/ui_state.py",
            "src/game_compiler/runtime_guard.py",
        )
        runtime_set = set(build_submission_bundle.RUNTIME_FILES)
        for rel in expected:
            self.assertIn(rel, runtime_set, f"Missing {rel} in RUNTIME_FILES")
            self.assertTrue((ROOT / rel).is_file(), f"Expected file does not exist: {rel}")


if __name__ == "__main__":
    unittest.main()
