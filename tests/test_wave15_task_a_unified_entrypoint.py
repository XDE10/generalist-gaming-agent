"""Wave 15 Task A: one submission-ZIP eval entry, run identity, and fail-fast."""
from __future__ import annotations

import gzip
import hashlib
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.chimera_agent  # noqa: E402 (pre-imported host modules must never leak into a ZIP worker)
import src.ocr_helper  # noqa: E402
from scripts.build_submission_bundle import build_bundle
from scripts.unified_eval_entrypoint import (
    EvalFailFastError,
    audit_eval_run_artifact,
    load_agent_from_zip,
    main,
    verify_step_signature,
)
from src.chimera_agent import ChimeraAgent
from src.ocr_helper import OfflineOCRHelper
from submission.agent import Agent


RULE_ENV = {
    "CHIMERA_MODE": "rule",
    "GGC_VLM_DIR": "",
    "GGC_VLM_ENGINE": "",
    "GGC_VLM_ENDPOINT": "",
    "GGC_EVAL_FAIL_FAST": "0",
}
COMPILER_ENV = {**RULE_ENV, "CHIMERA_MODE": "compiler"}


def _scratch() -> tempfile.TemporaryDirectory[str]:
    root = Path("D:/Codex/Artifacts/wave15-task-a-tests") if os.name == "nt" else Path(tempfile.gettempdir())
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="wave15-task-a-", dir=root)


def _ensure_gga() -> Path:
    candidates = []
    if os.environ.get("GGA_ROOT"):
        candidates.append(Path(os.environ["GGA_ROOT"]))
    candidates.append(ROOT / "data")
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True, timeout=2,
        )
        common = Path(result.stdout.strip())
        if common.is_absolute() and common.name == ".git":
            candidates.append(common.parent / "data")
    except (OSError, subprocess.SubprocessError):
        pass
    for candidate in candidates:
        if (candidate / "gga" / "protocol.py").is_file():
            resolved = candidate.resolve()
            if str(resolved) not in sys.path:
                sys.path.insert(0, str(resolved))
            return resolved
    raise AssertionError("official gga/protocol.py is required to check _safe_stop")


def _obs(frame: int) -> SimpleNamespace:
    return SimpleNamespace(
        frame=frame, elapsed_s=frame / 20, held={}, program=None,
        last_action={"ok": True} if frame else {}, info={"width": 320, "height": 240},
    )


def _git_head() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True, timeout=2,
    )
    return result.stdout.strip()


class StepSignatureGuardTests(unittest.TestCase):
    def test_signature_accepts_obs_and_tools_only(self):
        class Good:
            def step(self, obs, tools):
                return obs, tools

        class Short:
            def step(self, obs):
                return obs

        class Star:
            def step(self, obs, *tools):
                return obs, tools

        signature = verify_step_signature(Good())
        self.assertEqual(tuple(signature.parameters), ("obs", "tools"))
        with self.assertRaises(TypeError):
            verify_step_signature(Short())
        with self.assertRaises(TypeError):
            verify_step_signature(Star())


class SubmissionZipEntrypointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = _scratch()
        cls.root = Path(cls.scratch.name)
        cls.zip_path = cls.root / "submission.zip"
        cls.bundle = build_bundle(cls.root / "bundle", zip_path=cls.zip_path)

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def _load(self, *, env=None, fail_fast=False):
        patcher = patch.object(OfflineOCRHelper, "warmup", return_value="none")
        patcher.start()
        self.addCleanup(patcher.stop)
        loaded = load_agent_from_zip(self.zip_path, env_overrides=env or RULE_ENV, fail_fast=fail_fast)
        self.addCleanup(loaded.close)
        return loaded

    def _fault_bundle(self):
        # Fault injection belongs to the isolated ZIP, not a patch of host src.
        with zipfile.ZipFile(self.zip_path) as archive:
            payload = {name: archive.read(name) for name in archive.namelist()}
        payload["agent.py"] = payload["agent.py"].replace(
            b"return super().step(obs, tools)", b'raise ValueError("isolated bundle fault")', 1)
        document = json.loads(payload.pop("submission_manifest.json"))
        files = {name: {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
                 for name, data in sorted(payload.items())}
        canonical = (json.dumps(files, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
        document.update(files=files, bundle_sha256=hashlib.sha256(canonical).hexdigest(),
                        source_commit=None, source_dirty=True,
                        total_size_bytes=sum(len(data) for data in payload.values()))
        path = self.root / "fault.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in payload.items():
                archive.writestr(name, data)
            archive.writestr("submission_manifest.json", json.dumps(document))
        return path

    def test_verified_zip_loads_kaggle_entry_and_records_run_identity(self):
        loaded = self._load()
        self.assertEqual(tuple(inspect.signature(loaded.agent.step).parameters), ("obs", "tools"))
        verify_step_signature(loaded.agent)
        self.assertNotIn("gga_submission_agent", sys.modules)
        self.assertNotEqual(loaded.manifest.worker_pid, os.getpid())
        self.assertIs(sys.modules["src.chimera_agent"], src.chimera_agent)
        self.assertFalse(loaded.extract_dir.resolve().is_relative_to(ROOT.resolve()))

        manifest = loaded.manifest
        self.assertEqual(manifest.git_commit, _git_head())
        self.assertEqual(manifest.zip_sha256, hashlib.sha256(self.zip_path.read_bytes()).hexdigest())
        self.assertEqual(manifest.runtime_files_count, self.bundle["file_count"])
        self.assertGreater(manifest.runtime_files_count, 1)
        self.assertEqual(manifest.requested_mode, "rule")
        self.assertEqual(manifest.effective_mode, "rule")
        self.assertEqual(loaded.agent.mode, "rule")
        self.assertIsNone(manifest.fallback_reason)
        self.assertIsNone(manifest.compiler_backend)
        self.assertEqual(manifest.step_faults, 0)
        self.assertEqual(manifest.python_version, sys.version.split()[0])
        for key, value in RULE_ENV.items():
            self.assertEqual(manifest.ggc_env_flags[key], value)
        self.assertTrue(all(key.startswith(("GGC_", "CHIMERA_")) for key in manifest.ggc_env_flags))

        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, RULE_ENV):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(["--verify-zip", str(self.zip_path), "--expected-mode", "rule"])
        self.assertEqual(code, 0, stderr.getvalue())
        reported = json.loads(stdout.getvalue())
        self.assertEqual(reported["effective_mode"], "rule")
        self.assertEqual(reported["requested_mode"], "rule")
        self.assertEqual(reported["zip_sha256"], manifest.zip_sha256)
        self.assertEqual(reported["step_faults"], 0)

    def test_fail_fast_rejects_mode_fallback_and_step_fault_without_observe_only(self):
        with self.assertRaises(EvalFailFastError) as mismatch:
            self._load(env=COMPILER_ENV, fail_fast=True)
        self.assertIn("effective_mode 'rule'", str(mismatch.exception))
        self.assertIn("requested_mode 'compiler'", str(mismatch.exception))
        self.assertEqual(mismatch.exception.manifest.fallback_reason, "vlm_mount_missing")
        self.assertEqual(mismatch.exception.manifest.effective_mode, "rule")

        recorded = self._load(env=COMPILER_ENV, fail_fast=False)
        self.assertEqual(recorded.manifest.requested_mode, "compiler")
        self.assertEqual(recorded.manifest.effective_mode, "rule")
        self.assertEqual(recorded.manifest.fallback_reason, "vlm_mount_missing")
        self.assertEqual(recorded.manifest.step_faults, 0)

        loaded = load_agent_from_zip(self._fault_bundle(), env_overrides=RULE_ENV, fail_fast=True)
        self.addCleanup(loaded.close)
        verify_step_signature(loaded.agent)
        boom = patch.object(ChimeraAgent, "step", side_effect=RuntimeError("host patch must not leak"))
        with boom:
            with self.assertRaises(ValueError):
                loaded.agent.step(_obs(4), [])
            self.assertEqual(loaded.manifest.step_faults, 1)
            self.assertEqual(loaded.agent._step_faults, 1)
            with self.assertRaises(EvalFailFastError):
                loaded.agent.step(_obs(8), [])
        self.assertEqual(loaded.agent._step_faults, 1)

        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, COMPILER_ENV):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(["--verify-zip", str(self.zip_path), "--expected-mode", "compiler", "--fail-fast"])
        self.assertEqual(code, 1)
        self.assertIn("effective_mode", stderr.getvalue())
        cli_manifest = json.loads(stdout.getvalue())
        self.assertEqual(cli_manifest["requested_mode"], "compiler")
        self.assertEqual(cli_manifest["effective_mode"], "rule")
        self.assertEqual(cli_manifest["fallback_reason"], "vlm_mount_missing")

    def test_tampered_or_slipped_zip_is_rejected(self):
        with zipfile.ZipFile(self.zip_path) as archive:
            payload = {name: archive.read(name) for name in archive.namelist()}
        payload["agent.py"] = payload["agent.py"].replace(b"class Agent", b"class AgEnt", 1)
        tampered = self.root / "tampered.zip"
        with zipfile.ZipFile(tampered, "w") as archive:
            for name, data in payload.items():
                archive.writestr(name, data)
        with self.assertRaises(ValueError):
            load_agent_from_zip(tampered)

        slipped = self.root / "slipped.zip"
        with zipfile.ZipFile(slipped, "w") as archive:
            archive.writestr("../agent.py", b"class Agent:\n    def step(self, obs, tools):\n        return None\n")
            archive.writestr("submission_manifest.json", b"{}")
        with self.assertRaises(ValueError):
            load_agent_from_zip(slipped)


class FailFastGateTests(unittest.TestCase):
    def _agent(self, flag: str | None) -> Agent:
        _ensure_gga()
        env = {"CHIMERA_MODE": "rule", "GGC_VLM_DIR": ""}
        if flag is not None:
            env["GGC_EVAL_FAIL_FAST"] = flag
        self._env = patch.dict(os.environ, env)
        self._env.start()
        self.addCleanup(self._env.stop)
        if flag is None:
            os.environ.pop("GGC_EVAL_FAIL_FAST", None)
        warmup = patch.object(OfflineOCRHelper, "warmup", return_value="none")
        warmup.start()
        self.addCleanup(warmup.stop)
        agent = Agent()
        self.addCleanup(agent.close)
        return agent

    def test_default_and_zero_return_safe_stop(self):
        for flag in (None, "0"):
            with self.subTest(flag=flag):
                agent = self._agent(flag)
                failure = patch.object(ChimeraAgent, "step", side_effect=ValueError("do not expose"))
                failure.start()
                try:
                    action = agent.step(_obs(4), [])
                    expected = agent._safe_stop(_obs(4), "step_exception")
                    self.assertEqual(action.tool, expected.tool)
                    self.assertEqual(action.params, expected.params)
                    self.assertEqual(action.meta, expected.meta)
                    self.assertEqual(action.meta["reason"], "step_exception")
                    blocked = agent.step(_obs(8), [])
                    self.assertEqual(blocked.meta["reason"], "failed_episode_observe_only")
                    self.assertEqual(agent._step_faults, 1)
                    self.assertNotIn("do not expose", json.dumps(agent.telemetry_summary()["submission"]))
                finally:
                    failure.stop()
                    agent.close()

    def test_fail_fast_env_reraises_and_does_not_degrade(self):
        agent = self._agent("1")
        boom = patch.object(ChimeraAgent, "step", side_effect=ValueError("do not expose"))
        with boom as failure:
            with self.assertRaises(ValueError):
                agent.step(_obs(4), [])
            self.assertEqual(agent._step_faults, 1)
            self.assertEqual(agent._last_step_fault, "ValueError")
            with self.assertRaisesRegex(RuntimeError, r"step_faults=1"):
                agent.step(_obs(8), [])
            failure.assert_called_once()


class EvalArtifactAuditTests(unittest.TestCase):
    def setUp(self):
        self.scratch = _scratch()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)

    def _write(self, name: str, payload: object, *, gz: bool = False) -> Path:
        raw = json.dumps(payload).encode("utf-8")
        path = self.root / name
        path.write_bytes(gzip.compress(raw) if gz else raw)
        return path

    def test_agent_error_is_invalid_and_clean_stage2_is_valid(self):
        invalid = self._write("wild13.json", {
            "profile": "wild_eval",
            "runs": [{
                "status": "agent_error",
                "agent_errors": 4,
                "step_faults": 4,
                "error": "TypeError: Agent.step() takes 2 positional arguments but 3 were given",
            }],
        })
        verdict = audit_eval_run_artifact(invalid)
        self.assertFalse(verdict["valid"])
        self.assertEqual(
            verdict["invalid_reason"],
            "runs[0].status == 'agent_error'; runs[0].agent_errors=4; runs[0].step_faults=4",
        )

        clean = {
            "profile": "stage2_wild_js13k",
            "failures": 0,
            "generation_error_rate": 0.0,
            "illegal_binding_rate": 0.0,
            "fatal_runtime_errors": 0,
            "results": [{
                "mode": "compiler",
                "ok": True,
                "status": "ok",
                "agent_errors": 0,
                "step_faults": 0,
                "normalized_score": 0.25,
                "seed": 1,
                "viewport": [320, 240],
                "episode_frames": 600,
            }],
        }
        self.assertEqual(
            audit_eval_run_artifact(self._write("stage2_wild_js13k.json", clean)),
            {"valid": True, "invalid_reason": None},
        )
        self.assertEqual(
            audit_eval_run_artifact(self._write("stage2_forge_blindspot.json.gz", clean, gz=True)),
            {"valid": True, "invalid_reason": None},
        )
        contaminated = json.loads(json.dumps(clean))
        contaminated["results"].append({"mode": "rule", "ok": True, "status": "ok", "step_faults": 1})
        tainted = audit_eval_run_artifact(self._write("stage2_mixed.json", contaminated))
        self.assertFalse(tainted["valid"])
        self.assertEqual(tainted["invalid_reason"], "results[1].step_faults=1")


if __name__ == "__main__":
    unittest.main()
