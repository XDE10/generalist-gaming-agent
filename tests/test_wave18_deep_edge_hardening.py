"""Regression coverage for the Wave 16–18 runtime boundaries."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from io import BytesIO

from scripts.build_submission_bundle import _artifact_root, build_bundle
from src.action_ledger import ActionLedger
from src.game_compiler.contracts import FrameStamp
from src.game_compiler.learned_evidence import (
    ACTION_DIM, LearnedEvidenceWorker, RoleControllabilityRiskNet,
)
from src.game_compiler.safety_shield import collect_contact_tracks
from src.neural_virtual_mod import NeuralVirtualMod


def _official_dataset() -> Path | None:
    package = importlib.util.find_spec("gga")
    if package is not None:
        for location in package.submodule_search_locations or ():
            dataset = Path(location).resolve().parent
            if (dataset / "kaggle_evaluation/gga/gga_inference_server.py").is_file():
                return dataset
    return None


_ALL_FLAGS_SMOKE = r"""
import dataclasses
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from PIL import Image, ImageDraw

dataset, bundle = map(Path, sys.argv[1:])
assert sys.flags.isolated and sys.flags.dont_write_bytecode and 'PYTHONPATH' not in os.environ
sys.path[:0] = [str(bundle), str(dataset)]

def deny_network(event, _args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.sendto'):
        raise RuntimeError('Isolated ZIP smoke test attempted networking')

sys.addaudithook(deny_network)
loader = dataset / 'kaggle_evaluation/gga/gga_inference_server.py'
spec = importlib.util.spec_from_file_location('official_gga_inference_server', loader)
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)

from gga import protocol
from src.game_compiler.option_executor import OptionExecutor
from src.game_compiler.vllm_backend import BackendRouteSpec

class OfflineBackend:
    is_vlm = True

    def compile(self, request):
        return json.dumps({'schema_version': 'ggc_dsl_v1', 'primary': {
            'option_id': 'observe_scene', 'goal': 'Observe the current scene',
            'steps': [{'op': 'call_skill', 'skill_id': 'observe', 'max_frames': 4}],
            'postconditions': [{'fact': 'animation_active', 'expected': 'TRUE'}],
        }})

# Replace the model transport while preserving the official entrypoint's
# route parsing, real controller, learned worker, and orchestration.
with patch.object(BackendRouteSpec, 'build', return_value=OfflineBackend()) as build:
    agent = official._load_agent(bundle)
    build.assert_called_once_with(require_ready=True)
try:
    controller = agent._compiler
    assert protocol.API_VERSION == '1.3'
    assert agent.mode == 'compiler' and agent._orchestrator is not None
    assert controller._option_enabled and controller._learned_shadow_enabled
    assert controller._learned_worker is not None
    assert controller.builder.evidence.hero_discovery_stats()['hero_discovery_mode'] == 'active'
    assert os.environ['GGC_VLM_BRIEF_CONTROLS'] == '1'

    width, height = 160, 120
    info = {'width': width, 'height': height, 'fps': 20, 'grid_frames': 4,
            'remaining_s': 10., 'description': 'Follow the path.', 'controls': 'Arrow keys move.'}
    tools = official._reconstruct_tools([dataclasses.asdict(tool) for tool in protocol.tools(width, height)])
    for frame in (4, 8, 12):
        buf = io.BytesIO()
        picture = Image.new('RGB', (width, height), (26, 21, 13))
        ImageDraw.Draw(picture).rectangle((20 + frame, 35, 40 + frame, 55), fill=(155, 70, 45))
        picture.save(buf, 'JPEG')
        jpeg = buf.getvalue()
        elapsed = frame / 20
        obs = official._reconstruct_observation({
            'image': jpeg, 'elapsed_s': elapsed, 'frame': frame, 'info': info,
            'frames': [(elapsed, jpeg)], 'held': {'keys': [], 'buttons': [], 'pointer': None},
        })
        action = agent.step(obs, tools)
        assert isinstance(action, protocol.Action)
        protocol.validate(action.tool, action.params, width, height)
        json.dumps(dataclasses.asdict(action), allow_nan=False)

    assert agent.telemetry_summary()['submission']['step_faults'] == 0
    required = ('frame_view', 'evidence_extractor', 'safety_shield', 'option_executor',
                'learned_evidence', 'hero_discovery', 'competition_orchestrator', 'vllm_backend')
    for name in required:
        assert f'src.game_compiler.{name}' in sys.modules, name
    for name, module in tuple(sys.modules.items()):
        if name.startswith('src.'):
            source = getattr(module, '__file__', None)
            assert source is None or Path(source).resolve().is_relative_to(bundle), name
    assert Path(sys.modules[official.AGENT_MODULE_NAME].__file__).resolve() == bundle / 'agent.py'
finally:
    agent.close()
"""


class AllFlagsBundleTests(unittest.TestCase):
    def test_official_loader_steps_all_five_flags_from_extracted_zip(self):
        dataset = _official_dataset()
        if dataset is None:
            self.skipTest("official API 1.3 dataset is unavailable")

        with tempfile.TemporaryDirectory(prefix="wave18-all-flags-", dir=_artifact_root()) as scratch:
            root = Path(scratch)
            archive = root / "submission.zip"
            build_bundle(root / "build", zip_path=archive)
            extracted = root / "extracted"
            with ZipFile(archive) as bundle:
                bundle.extractall(extracted)
            env = {key: value for key, value in os.environ.items()
                   if not key.upper().startswith("GGC_")
                   and key.upper() not in {"PYTHONPATH", "PYTHONHOME", "GGA_ROOT"}}
            env.update({
                "CHIMERA_MODE": "compiler", "GGC_VLM_ENGINE": "vllm",
                "GGC_VLM_ENDPOINT": "http://127.0.0.1:8000", "GGC_VLM_MODEL": "offline-fixture",
                "GGC_OPTION_EXECUTOR": "1", "GGC_LEARNED_EVIDENCE_SHADOW": "1",
                "GGC_ORCHESTRATOR": "1", "GGC_HERO_DISCOVERY": "1", "GGC_VLM_BRIEF_CONTROLS": "1",
                "GGC_EVAL_FAIL_FAST": "1", "KAGGLE_KERNEL_RUN_TYPE": "Interactive",
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "TMP": scratch, "TEMP": scratch, "TMPDIR": scratch,
            })
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", _ALL_FLAGS_SMOKE, str(dataset), str(extracted)],
                cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=45,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def _observation(frame, jpeg, *, elapsed=None, frames=None, **info):
    elapsed = frame / 20 if elapsed is None else elapsed
    return SimpleNamespace(
        image=jpeg, elapsed_s=elapsed, frame=frame,
        frames=[(elapsed, jpeg)] if frames is None else frames,
        info={"width": 80, "height": 60, "fps": 20, "grid_frames": 4, **info},
        held={"keys": [], "buttons": [], "pointer": None}, last_action={}, program=None,
    )


def _jpeg(color):
    buf = BytesIO()
    Image.new("RGB", (80, 60), color).save(buf, "JPEG")
    return buf.getvalue()


class RuntimeInputTests(unittest.TestCase):
    def test_missing_and_corrupt_frames_do_not_advance_picture_freshness(self):
        mod = NeuralVirtualMod()
        valid = _jpeg((10, 20, 30))
        first = mod.update(_observation(4, valid))
        self.assertEqual(first.picture_frame, 4)
        previous = mod.last_small_bgr.copy()
        for frame, jpeg, frames in (
            (8, b"", []), (12, b"\xff\xd8\x00", [(0.6, b"\xff\xd8\x00")]),
        ):
            with self.subTest(frame=frame):
                state = mod.update(_observation(frame, jpeg, frames=frames))
                self.assertEqual(state.picture_frame, 4)
                self.assertTrue(state.reused_picture)
                self.assertFalse(state.freshness.picture_matches_observation)
                np.testing.assert_array_equal(mod.last_small_bgr, previous)
        state = mod.update(_observation(16, _jpeg((150, 75, 35))))
        self.assertEqual(state.picture_frame, 16)
        self.assertTrue(state.freshness.picture_matches_observation)
        self.assertFalse(np.array_equal(mod.last_small_bgr, previous))

    def test_nonfinite_elapsed_cannot_forge_a_new_game_or_hide_a_rewind(self):
        ledger = ActionLedger()
        epoch = ledger.on_observation(_observation(40, b""))["episode_epoch"]
        for frame, elapsed in ((44, float("inf")), (48, 2.4), (52, float("nan"))):
            change = ledger.on_observation(_observation(frame, b"", elapsed=elapsed))
            self.assertEqual(change["episode_epoch"], epoch)
            self.assertFalse(change["new_game"])
        rewind = ledger.on_observation(_observation(56, b"", elapsed=0.2))
        self.assertTrue(rewind["new_game"])
        self.assertGreater(rewind["episode_epoch"], epoch)

    def test_nonfinite_contact_is_not_published_as_a_time_to_collision(self):
        tracks = collect_contact_tracks(
            SimpleNamespace(entities=(), ttc_alerts=[(1, float("nan")), (2, 0.2)]), (80, 60),
        )
        self.assertEqual(tracks.untracked_ttc, 0.2)


class LearnedWorkerBoundaryTests(unittest.TestCase):
    def test_invalid_inputs_stale_epochs_and_nonfinite_model_outputs(self):
        model = RoleControllabilityRiskNet()
        worker = LearnedEvidenceWorker(model, device="cpu", model_manifest_sha="untrained")
        self.addCleanup(worker.close, 5)
        stamp = FrameStamp(2, 1, 4)
        stale = FrameStamp(1, 10, 100)
        frame = np.full((24, 36, 3), 64, np.uint8)
        candidates = np.empty((0, 6), np.float32)
        action = np.zeros(ACTION_DIM, np.float32)
        for bad_frame, bad_candidates, bad_action in (
            (np.full(frame.shape, float("nan"), np.float32), candidates, action),
            (frame[:0], candidates, action),
            (frame, np.full((1, 6), float("inf"), np.float32), action),
            (frame, candidates, np.full(ACTION_DIM, float("inf"), np.float32)),
        ):
            self.assertFalse(worker.offer_observation(stamp, None, bad_frame, bad_candidates, bad_action))

        observed = Event()
        original = model.forward
        identical_frames = []

        def invalid_logits(prev, curr, *args):
            identical_frames.append(torch.equal(prev, curr))
            output = original(prev, curr, *args)
            output.risk_logits[0, 0, 0] = float("inf")
            observed.set()
            return output

        with patch.object(model, "forward", side_effect=invalid_logits), self.assertLogs(
            "src.game_compiler.learned_evidence", level="WARNING",
        ) as logged:
            self.assertTrue(worker.offer_observation(stamp, None, frame, candidates, action))
            self.assertTrue(observed.wait(5))
            deadline = monotonic() + 5
            while not logged.output and monotonic() < deadline:
                sleep(0.001)
        self.assertTrue(any("nonfinite learned evidence" in item for item in logged.output), logged.output)
        self.assertEqual(identical_frames, [True])
        self.assertIsNone(worker.poll_latest(stamp))

        next_stamp = FrameStamp(2, 1, 8)
        self.assertTrue(worker.offer_observation(next_stamp, None, frame, candidates, action))
        self.assertIsNone(worker.poll_latest(stale))
        self.assertFalse(worker.offer_observation(stale, None, frame, candidates, action))
        prediction = None
        deadline = monotonic() + 5
        while prediction is None and monotonic() < deadline:
            prediction = worker.poll_latest(next_stamp)
            if prediction is None:
                sleep(0.001)
        self.assertIsNotNone(prediction)
        self.assertEqual(prediction.stamp, next_stamp)
