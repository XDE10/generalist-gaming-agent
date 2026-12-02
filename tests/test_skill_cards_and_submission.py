"""Tests for bounded mechanism memory and the actual offline submission boundary."""

from __future__ import annotations

import builtins
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
GGA_ROOT = Path(os.environ.get("GGA_ROOT", ROOT / "data")).resolve()
HAS_GGA = (GGA_ROOT / "gga" / "protocol.py").is_file()
if str(GGA_ROOT) not in sys.path:
    sys.path.insert(0, str(GGA_ROOT))

from src.game_compiler.contracts import TriState


def _scratch():
    if "GGA_TEST_TMP" in os.environ:
        root = Path(os.environ["GGA_TEST_TMP"])
    elif os.name == "nt":
        root = Path("D:/Codex/Artifacts/skill-cards-submission-tests")
    else:
        root = Path(tempfile.gettempdir())
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="gga-skill-cards-", dir=root)


def _repository_agent_class():
    # The separately mounted official starter also ships submission/agent.py.
    spec = importlib.util.spec_from_file_location("tested_submission_entry", ROOT / "submission" / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Agent


_OFFICIAL_SMOKE = """
import importlib.util, io, json, sys
from pathlib import Path
from PIL import Image

dataset, bundle = map(Path, sys.argv[1:])
assert str(bundle) not in sys.path
sys.path.insert(0, str(dataset))
loader_path = dataset / "kaggle_evaluation" / "gga" / "gga_inference_server.py"
spec = importlib.util.spec_from_file_location("official_gga_inference_server", loader_path)
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)
from gga.protocol import Action, Observation, tools, validate

agent = official._load_agent(bundle)
try:
    with io.BytesIO() as buffer:
        Image.new("RGB", (320, 240), (50, 36, 24)).save(buffer, "JPEG")
        jpeg = buffer.getvalue()
    obs = official._reconstruct_observation({
        "image": jpeg, "elapsed_s": .2, "frame": 4,
        "info": {"width": 320, "height": 240, "fps": 20, "grid_frames": 4,
                 "remaining_s": 1.8, "controls": "Press Space to start."},
        "frames": [[.2, jpeg]], "held": {"keys": [], "buttons": [], "pointer": None},
    })
    assert isinstance(obs, Observation)
    action = agent.step(obs, tools(320, 240))
    assert isinstance(action, Action)
    assert validate(action.tool, action.params, 320, 240) == action.params
    module = sys.modules["src.chimera_agent"]
    assert Path(module.__file__).resolve().is_relative_to(bundle.resolve())
    print(json.dumps({
        "tool": action.tool,
        "submission": agent.telemetry_summary()["submission"],
        "ocr_backend": agent.ocr.backend_name,
        "compiler_started": agent._compiler is not None,
        "isolated_src": str(module.__file__),
    }))
finally:
    agent.close()
"""


class SkillCardStoreTests(unittest.TestCase):
    def test_shadow_never_influences_worker_and_active_needs_a_prior_episode(self):
        from src.game_compiler.skill_cards import MechanismSignature, SkillCardStore, SkillOutcome

        signature = MechanismSignature(
            capabilities=("keyboard",), mechanics=("discrete_step",),
            facts={"gameplay_confirmed": TriState.TRUE},
        )
        other = MechanismSignature(capabilities=("mouse",), mechanics=("drag",))
        outcome = SkillOutcome(signature, "grid_step", effect_observed=True)
        shadow = SkillCardStore(mode="shadow")
        active = SkillCardStore(mode="active")
        for store in (shadow, active):
            store.begin_episode()
            for _ in range(3):
                store.record(outcome)
            self.assertTrue(store.suggest(signature))
            self.assertFalse(store.ranking_prior(signature), "a just-learned card influenced the same episode")
            store.begin_episode()
        self.assertFalse(shadow.ranking_prior(signature))
        self.assertGreater(active.ranking_prior(signature)["grid_step"], 0)
        self.assertFalse(active.ranking_prior(other))

    def test_store_hard_capacity_registered_vocabulary_and_strict_serialization(self):
        from src.game_compiler.skill_cards import MECHANISMS, MechanismSignature, SkillCardStore, SkillOutcome

        store = SkillCardStore()
        catalog = sorted(MECHANISMS)
        for index in range(70):
            mechanics = tuple(name for bit, name in enumerate(catalog) if index & (1 << bit))
            key = MechanismSignature(capabilities=("keyboard",), mechanics=mechanics)
            store.record(SkillOutcome(key, "observe", effect_observed=False))
        artifact = json.loads(store.to_json())
        self.assertEqual(len(artifact["cards"]), 64)
        with self.assertRaises(ValueError):
            SkillCardStore(capacity=65)
        self.assertEqual(json.loads(SkillCardStore.from_json(store.to_json()).to_json()), artifact)
        forbidden = {
            "x", "y", "pointer", "coordinates", "handle_id", "target_id", "scene_hash", "game_id",
            "image_jpeg", "image_path", "image", "frame", "source_frame", "episode_epoch", "caption",
        }

        def walk(value):
            if isinstance(value, dict):
                yield from value
                for child in value.values():
                    yield from walk(child)
            if isinstance(value, list):
                for child in value:
                    yield from walk(child)

        self.assertTrue(forbidden.isdisjoint(walk(artifact)))
        with self.assertRaises(ValueError):
            MechanismSignature(capabilities=("keyboard",), mechanics=("s23_crate_vault",))
        with self.assertRaises(ValueError):
            MechanismSignature(facts={"game_id": TriState.TRUE})
        with self.assertRaises(ValueError):
            store.record(SkillOutcome(MechanismSignature(), "open_unregistered", effect_observed=True))
        with self.assertRaises(ValueError):
            SkillCardStore.from_json(store.to_json().rstrip()[:-1] + ', "cards":[]}')
        with self.assertRaises(ValueError):
            SkillCardStore.from_json(json.dumps({**artifact, "game_id": "hidden"}))

    def test_failure_and_abstention_without_observed_effect_cannot_create_positive_prior(self):
        from src.game_compiler.skill_cards import MechanismSignature, SkillCardStore, SkillOutcome

        key = MechanismSignature(capabilities=("mouse",), mechanics=("drag",))
        store = SkillCardStore(mode="active")
        store.record(SkillOutcome(key, "drag_throw", effect_observed=None, abstained=True))
        store.record(SkillOutcome(key, "drag_throw", effect_observed=False, failure_mode="no_effect"))
        store.record(SkillOutcome(key, "drag_throw", effect_observed=None, failure_mode="receipt_missing"))
        card = store.to_dict()["cards"][0]
        self.assertEqual(card["effects"], 0)
        self.assertEqual(card["effect_opportunities"], 1)
        self.assertEqual(card["abstentions"], 1)
        self.assertEqual(card["failure_counts"]["no_effect"], 1)
        self.assertEqual(card["failure_counts"]["receipt_missing"], 1)
        store.begin_episode()
        self.assertFalse(store.ranking_prior(key))

    def test_failure_backoff_is_bounded_and_uses_only_previous_episode_evidence(self):
        from src.game_compiler.skill_cards import MechanismSignature, SkillCardStore, SkillOutcome

        key = MechanismSignature(capabilities=("keyboard",), mechanics=("discrete_step",))
        for mode in ("shadow", "active"):
            with self.subTest(mode=mode):
                store = SkillCardStore(mode=mode)
                for _ in range(3):
                    store.record(SkillOutcome(key, "grid_step", effect_observed=False))
                self.assertEqual(store.failure_backoff(key, "grid_step"), 0)
                store.begin_episode()
                self.assertEqual(store.failure_backoff(key, "grid_step"), 4 if mode == "active" else 0)
                for _ in range(7):
                    store.record(SkillOutcome(key, "grid_step", abstained=True))
                self.assertEqual(store.failure_backoff(key, "grid_step"), 4 if mode == "active" else 0)
                store.begin_episode()
                self.assertEqual(store.failure_backoff(key, "grid_step"), 12 if mode == "active" else 0)


@unittest.skipUnless(HAS_GGA, "official API 1.3 is supplied via GGA_ROOT")
class SkillCardAgentTests(unittest.TestCase):
    def test_grounded_effect_transfers_to_active_but_not_shadow_skill_ranking(self):
        from PIL import Image, ImageDraw
        from gga.protocol import Observation, tools, validate
        from src.chimera_agent import ChimeraAgent
        from src.game_compiler.skills import SKILL_CATALOG

        plan = json.dumps({
            "schema_version": "ggc_dsl_v1",
            "primary": {
                "option_id": "single_step",
                "goal": "Step once after the board settles",
                "steps": [{"op": "call_skill", "skill_id": "grid_step", "max_frames": 4,
                           "args": {"direction": "right", "lockout_safe": True}}],
                "postconditions": [{"fact": "animation_active", "expected": "TRUE"}],
                "max_calls": 1,
            },
        })

        class Backend:
            def __init__(self):
                self.learning = True
                self.orders = []

            def compile(self, request):
                self.orders.append((request.stamp, request.allowed_skills))
                if request.facts.get("animation_active") != "FALSE":
                    return "{}"
                return plan if self.learning or request.allowed_skills[0] == "grid_step" else "{}"

        size = (320, 180)

        def encode(shift):
            image = Image.new("RGB", size, (29, 34, 39))
            ImageDraw.Draw(image).rectangle((65 + shift, 52, 240 + shift, 123), fill=(160, 190, 225))
            with io.BytesIO() as buffer:
                image.save(buffer, "JPEG")
                return buffer.getvalue()

        still, moved = encode(0), encode(42)

        def step(agent, jpeg, frame, previous=None):
            receipt = {} if previous is None else {
                "tool": previous.tool, "ok": True, "received_frame": frame - 3, "frame": frame,
            }
            # Distinct camera packets of the same quiet board are different
            # evidence from the official driver repeating an old JPEG payload.
            comment = str(frame).encode("ascii")
            jpeg = jpeg[:2] + b"\xff\xfe" + (len(comment) + 2).to_bytes(2, "big") + comment + jpeg[2:]
            obs = Observation(
                image=jpeg, elapsed_s=frame / 20, frame=frame,
                info={"width": size[0], "height": size[1], "fps": 20, "grid_frames": 4,
                      "controls": "Use arrow keys to move one tile at a time."},
                frames=[(frame / 20, jpeg)], last_action=receipt,
                held={"keys": [], "buttons": [], "pointer": None},
            )
            action = agent.step(obs, tools(*size))
            self.assertEqual(validate(action.tool, action.params, *size), action.params)
            self.assertTrue(agent._compiler.worker.drain(2))
            return action

        for mode in ("shadow", "active"):
            with self.subTest(skill_card_mode=mode):
                backend = Backend()
                agent = ChimeraAgent(
                    enable_ocr=False, mode="compiler", compiler_backend=backend, compiler_route="periodic",
                    enable_skill_cards=True, skill_card_mode=mode,
                )
                self.addCleanup(agent.close)
                agent.bootstrap.active = False
                agent._gameplay_fallback_action = lambda *_: ("skip", {}, "rule_fallback")
                action = None
                for frame in range(4, 93, 4):
                    action = step(agent, still, frame, action)
                    if action.tool == "sequence":
                        break
                else:
                    self.fail(f"first episode did not dispatch a validated grid skill: {agent._compiler.stats()}")
                self.assertIn("skill:grid_step:", action.meta["reason"])
                waiting = step(agent, still, frame + 4, action)
                self.assertEqual(waiting.tool, "skip")
                self.assertIn("await_effect", waiting.meta["reason"])
                self.assertFalse(any(card["effects"] for card in agent.skill_cards.to_dict()["cards"]))
                step(agent, moved, frame + 8, waiting)
                learned = agent.skill_cards.to_dict()["cards"]
                self.assertEqual([(card["skill_id"], card["effects"]) for card in learned], [("grid_step", 1)])
                self.assertTrue(all(order == SKILL_CATALOG for _, order in backend.orders))

                backend.learning = False
                backend.orders.clear()
                agent._reset_episode()
                agent.bootstrap.active = False
                followup = None
                for next_frame in range(4, 93, 4):
                    followup = step(agent, still, next_frame, followup)
                    if followup.tool == "sequence":
                        break
                if mode == "shadow":
                    self.assertEqual(followup.tool, "skip")
                    self.assertTrue(all(order == SKILL_CATALOG for _, order in backend.orders))
                    self.assertEqual(agent._compiler.stats().get("proposals_dispatched", 0), 0)
                else:
                    self.assertEqual(followup.tool, "sequence")
                    self.assertTrue(any(order[0] == "grid_step" for _, order in backend.orders))
                    self.assertEqual(set(backend.orders[-1][1]), set(SKILL_CATALOG))
                    self.assertEqual(agent._compiler.stats()["proposals_dispatched"], 1)
                    controller = agent._compiler
                    self.assertIsNotNone(controller._pending_card)
                    store = agent.skill_cards
                    step(agent, still, 0)
                    self.assertIsNone(controller._pending_card)
                    survivors = store.to_dict()["cards"]
                    self.assertEqual(sum(record["effects"] for record in survivors), 1)
                    self.assertEqual(sum(record["failure_counts"].get("interrupted", 0) for record in survivors), 1)
                agent.close()


class OfflineSubmissionTests(unittest.TestCase):
    @unittest.skipUnless(HAS_GGA, "official API 1.3 package unavailable")
    def test_step_failure_releases_program_and_resumes_only_at_episode_boundary(self):
        from gga.protocol import Observation, tools, validate
        from src.chimera_agent import ChimeraAgent
        from src.ocr_helper import OfflineOCRHelper

        Agent = _repository_agent_class()
        with patch.dict(os.environ, {"CHIMERA_MODE": "shadow"}), patch.object(OfflineOCRHelper, "warmup"):
            os.environ.pop("GGC_VLM_DIR", None)
            agent = Agent()
        worker = agent._compiler.worker
        self.addCleanup(agent.close)
        make_obs = lambda frame, held=None: Observation(
            image=b"", elapsed_s=frame / 20, frame=frame, held=held or {},
            info={"width": 320, "height": 240}, last_action={"ok": True} if frame else {},
        )
        tool_list = tools(320, 240)
        original_step = ChimeraAgent.step
        with patch.object(ChimeraAgent, "step", side_effect=ValueError("do not expose exception text")) as failure:
            action = agent.step(make_obs(4, {"keys": ["KeyW"]}), tool_list)
            self.assertEqual(action.tool, "wait")
            self.assertTrue(validate(action.tool, action.params, 320, 240)["release_inputs"])
            blocked = agent.step(make_obs(8), tool_list)
            self.assertEqual((blocked.tool, blocked.meta["reason"]), ("skip", "failed_episode_observe_only"))
            failure.assert_called_once()
        with patch.object(ChimeraAgent, "step", autospec=True, side_effect=original_step) as next_step:
            restored = agent.step(make_obs(0), tool_list)
            validate(restored.tool, restored.params, 320, 240)
            next_step.assert_called_once()
        telemetry = agent.telemetry_summary()["submission"]
        self.assertEqual((telemetry["step_faults"], telemetry["last_step_fault"]), (1, "ValueError"))
        self.assertNotIn("do not expose", json.dumps(telemetry))
        agent.close()
        agent.close()
        self.assertFalse(worker._thread.is_alive())
        self.assertEqual(agent.step(make_obs(0), tool_list).meta["reason"], "agent_closed")

    def test_ocr_warmup_failure_falls_back_or_disables_queue(self):
        from src.ocr_helper import OCRBox, OCRStamp, OfflineOCRHelper

        for secondary_available in (True, False):
            with self.subTest(secondary_available=secondary_available):
                helper = OfflineOCRHelper()
                self.addCleanup(helper.close)

                def primary():
                    helper._engine, helper._backend_name = object(), "rapidocr_openvino_v2"

                def secondary():
                    if secondary_available:
                        helper._engine, helper._backend_name = object(), "rapidocr_onnxruntime"

                boxes = [OCRBox("PLAY", 1.0, .5, .5, .2, .1)]
                with (
                    patch.object(helper, "_ensure_init", side_effect=primary) as init,
                    patch.object(helper, "_init_legacy", side_effect=secondary) as fallback,
                    patch.object(helper, "_run_engine_raw", side_effect=[RuntimeError(), boxes]),
                ):
                    expected = "rapidocr_onnxruntime" if secondary_available else "none"
                    self.assertEqual(helper.warmup(), expected)
                    self.assertEqual(helper.warmup(), expected)
                    init.assert_called_once()
                    fallback.assert_called_once()
                self.assertIs(helper.warmup_ok, secondary_available)
                if not secondary_available:
                    self.assertEqual(helper.warmup_error, "warmup_inference_failed")
                    self.assertFalse(helper.offer(OCRStamp(0, 0, 0), b"not scheduled"))

    def test_default_submission_does_not_enter_vlm_import_or_hardware_checks(self):
        from src.ocr_helper import OfflineOCRHelper

        Agent = _repository_agent_class()
        imports = []
        original = builtins.__import__

        def watch(name, *args, **kwargs):
            if name.startswith(("torch", "transformers")) or name.endswith("game_compiler.compiler"):
                imports.append(name)
            return original(name, *args, **kwargs)

        with patch.dict(os.environ), patch.object(OfflineOCRHelper, "warmup", return_value="none"):
            os.environ.pop("CHIMERA_MODE", None)
            os.environ.pop("GGC_VLM_DIR", None)
            with patch("builtins.__import__", side_effect=watch):
                agent = Agent()
            try:
                self.assertEqual(agent.mode, "rule")
                self.assertIsNone(agent._compiler)
                self.assertFalse(imports)
            finally:
                agent.close()

    def test_fake_hardware_mismatch_falls_back_and_exact_device_wires_local_backend(self):
        from src.game_compiler import compiler
        from src.ocr_helper import OfflineOCRHelper

        Agent = _repository_agent_class()
        class Backend:
            def compile(self, _request):
                raise AssertionError("warmup must not generate a plan")

        def fake_torch(name, memory, capability, bf16=True, count=1):
            gpu = SimpleNamespace(name=name, total_memory=memory * 2**30, major=capability[0], minor=capability[1])
            return SimpleNamespace(cuda=SimpleNamespace(
                is_available=lambda: True, device_count=lambda: count,
                get_device_properties=lambda index: gpu,
                is_bf16_supported=lambda: bf16,
            ))

        profile = "NVIDIA RTX PRO 6000 Blackwell"
        with _scratch() as temp:
            mount = Path(temp) / "mounted"
            mount.mkdir()
            for filename, content in (
                ("config.json", b'{"model_type":"qwen3_vl"}'),
                ("model.safetensors", b"metadata smoke only"),
                ("tokenizer.json", b"{}"),
                ("preprocessor_config.json", b"{}"),
                ("chat_template.jinja", b"{{ messages }}"),
            ):
                (mount / filename).write_bytes(content)
            with (
                patch.dict(os.environ, {"CHIMERA_MODE": "compiler", "GGC_VLM_DIR": str(mount)}),
                patch.object(OfflineOCRHelper, "warmup", return_value="none"),
                patch.object(compiler, "VLMCompilerBackend", return_value=Backend()) as load,
            ):
                for torch in (
                    fake_torch("NVIDIA GeForce RTX 5090", 32, (12, 0)),
                    fake_torch(profile, 96, (9, 0)), fake_torch(profile, 95, (12, 0), bf16=False),
                    fake_torch(profile, 96, (12, 0), count=2),
                ):
                    with patch.dict(sys.modules, torch=torch):
                        agent = Agent()
                    try:
                        verdict = agent.telemetry_summary()["submission"]
                        self.assertEqual(verdict["effective_mode"], "rule")
                        self.assertEqual(verdict["fallback_reason"], "hardware_unsupported")
                        load.assert_not_called()
                    finally:
                        agent.close()
                with patch.dict(sys.modules, torch=fake_torch(profile, 96, (12, 0))):
                    agent = Agent()
                try:
                    verdict = agent.telemetry_summary()["submission"]
                    self.assertEqual(verdict["effective_mode"], "compiler")
                    self.assertEqual(verdict["compiler_backend"], "vlm")
                    self.assertIsNone(verdict["fallback_reason"])
                    load.assert_called_once_with(mount)
                finally:
                    agent.close()

    def test_bundle_manifest_and_zip_cover_every_packaged_file(self):
        from scripts.build_submission_bundle import build_bundle, verify_bundle

        with _scratch() as temp:
            root = Path(temp)
            path, zip_path = root / "working", root / "submission.zip"
            manifest = build_bundle(path, zip_path=zip_path)
            saved = path / "submission_manifest.json"
            self.assertEqual(json.loads(saved.read_text(encoding="utf-8")), manifest)
            files = manifest["files"]
            self.assertTrue({"agent.py", "src/chimera_agent.py", "src/game_compiler/skill_cards.py"} <= set(files))
            self.assertEqual(
                {item.relative_to(path).as_posix() for item in path.rglob("*") if item.is_file()},
                {*files, saved.name},
            )
            with zipfile.ZipFile(zip_path) as zip_file:
                self.assertEqual(set(zip_file.namelist()), {*files, saved.name})
                self.assertEqual(zip_file.read(saved.name), saved.read_bytes())
                for name, metadata in files.items():
                    relative = Path(name)
                    self.assertFalse(relative.is_absolute())
                    self.assertNotIn("..", relative.parts)
                    self.assertNotIn(relative.parts[0], {"data", "games", "runs", "tests", ".venv"})
                    data = (path / relative).read_bytes()
                    self.assertEqual(zip_file.read(name), data)
                    self.assertEqual(metadata["sha256"], hashlib.sha256(data).hexdigest())
                    self.assertEqual(metadata["size_bytes"], len(data))
            second_zip = root / "replica.zip"
            self.assertEqual(build_bundle(root / "replica", zip_path=second_zip), manifest)
            self.assertEqual(zip_path.read_bytes(), second_zip.read_bytes())
            (path / "agent.py").write_bytes(b"# changed after the manifest was generated\n")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                verify_bundle(path)

    def test_model_mount_metadata_only_rejects_missing_or_wrong_shards(self):
        from scripts.build_submission_bundle import verify_model_mount

        with _scratch() as temp:
            mount = Path(temp) / "mounted"
            mount.mkdir()
            (mount / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "weight shards"):
                verify_model_mount(mount)
            shard = b"placeholder in a metadata-only test"
            (mount / "model.safetensors").write_bytes(shard)
            with self.assertRaisesRegex(ValueError, "mismatched"):
                verify_model_mount(mount, model_family="gemma4")
            for filename in ("tokenizer.json", "preprocessor_config.json"):
                (mount / filename).write_text("{}", encoding="utf-8")
            (mount / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
            evidence = verify_model_mount(mount, model_family="qwen3_vl")
            self.assertTrue(evidence["metadata_ready"])
            self.assertFalse(evidence["weights_loaded"])
            self.assertEqual(evidence["weight_files"], {"model.safetensors": len(shard)})
            (mount / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"linear.weight": "../outside.safetensors"}}), encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "shard references"):
                verify_model_mount(mount)

    @unittest.skipUnless(HAS_GGA, "official API 1.3 is supplied via GGA_ROOT")
    def test_bundle_verifier_runs_actual_official_loader_from_isolated_directory(self):
        from scripts.build_submission_bundle import build_bundle

        with _scratch() as temp:
            path = Path(temp) / "working"
            manifest = build_bundle(path, verify_isolated=True, gga_root=GGA_ROOT)
            evidence = manifest["verification"]
            self.assertEqual(evidence["status"], "passed")
            self.assertTrue(evidence["official_loader"])
            self.assertEqual(evidence["api_version"], "1.3")
            self.assertEqual(evidence["mode"], "rule")
            self.assertTrue(evidence["tool"])
            self.assertTrue(evidence["ocr_backend"])
            self.assertIn("cv2", evidence["dependencies"])
            self.assertIn("numpy", evidence["dependencies"])
            self.assertIn("PIL", evidence["dependencies"])
            stored = json.loads((path / "submission_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["verification"], evidence)

    @unittest.skipUnless(HAS_GGA, "official API 1.3 is supplied via GGA_ROOT")
    def test_explicit_compiler_with_missing_mount_falls_back_in_the_official_loader(self):
        from scripts.build_submission_bundle import build_bundle

        with _scratch() as temp:
            root = Path(temp)
            working = root / "working"
            build_bundle(working)
            env = {
                **os.environ,
                "CHIMERA_MODE": "compiler",
                "GGC_VLM_DIR": str(root / "unavailable-model"),
                "GGA_ROOT": str(GGA_ROOT),
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "KAGGLE_KERNEL_RUN_TYPE": "Interactive",
                "TMP": temp, "TEMP": temp, "TMPDIR": temp,
            }
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-W", "error", "-c", _OFFICIAL_SMOKE,
                 str(GGA_ROOT), str(working)],
                cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=45,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stderr, "")
            proof = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertEqual(proof["submission"]["requested_mode"], "compiler")
            self.assertEqual(proof["submission"]["effective_mode"], "rule")
            self.assertEqual(proof["submission"]["fallback_reason"], "vlm_mount_missing")
            self.assertFalse(proof["compiler_started"])
            self.assertTrue(Path(proof["isolated_src"]).is_relative_to(working))


if __name__ == "__main__":
    unittest.main()
