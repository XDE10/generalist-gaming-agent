"""CPU contracts for the pinned C0 profile; fixtures are not real model assets.

Only this test replaces public content hashes with tiny synthetic fixtures. The
production verifier has no switch to bypass its externally pinned trust root.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import select
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from src.game_compiler import qwen_profile as qp


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def safe_tensor(path: Path, tensors: dict[str, str]) -> None:
    header, payload = {}, b""
    widths = {"BF16": 2, "I32": 4, "I64": 8, "F8_E4M3": 1}
    for name, dtype in tensors.items():
        stop = len(payload) + widths[dtype]
        header[name] = {"dtype": dtype, "shape": [1], "data_offsets": [len(payload), stop]}
        payload += b"\0" * widths[dtype]
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    write_json(path.parent / "model.safetensors.index.json",
               {"weight_map": {name: path.name for name in tensors}})


class PinnedProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model, self.draft, self.bundle = [self.root / name for name in ("model", "draft", "bundle")]
        for directory in (self.model, self.draft, self.bundle / "wheels"):
            directory.mkdir(parents=True)
        self.tokenizer, self.token_map = b'{"fixture":"target tokenizer"}', b"fixture FR-Spec data"
        self.patch_data = {name: ("fixture " + name).encode() for name in qp.PATCHED_SOURCES}
        for patcher in (
            mock.patch.object(qp, "TOKENIZER_SHA256", digest(self.tokenizer)),
            mock.patch.object(qp, "TOKEN_MAP_SHA256", digest(self.token_map)),
            mock.patch.object(qp, "PATCHED_SOURCES", {n: digest(b) for n, b in self.patch_data.items()}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        config = {
            "model_type": "qwen4_exp", "architectures": ["Qwen4ExpForConditionalGeneration"],
            "language_model_only": False,
            "text_config": {**qp._TEXT_SIGNATURE, "dtype": "bfloat16"},
            "vision_config": {"out_hidden_size": 2560},
            "quantization_config": {"quant_method": "auto-round", "bits": 4, "group_size": 128,
                                    "sym": True, "data_type": "int", "packing_format": "auto_round:auto_gptq"},
        }
        write_json(self.model / "config.json", config)
        self.ple = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
        self.main_tensors = {
            "model.language_model.layers.0.mlp.experts.0.down_proj.qweight": "I32",
            "model.visual.patch_embed.proj.weight": "BF16", self.ple: "BF16",
        }
        safe_tensor(self.model / "model.safetensors", self.main_tensors)
        for name in qp._PROCESSOR_FILES:
            (self.model / name).write_bytes(self.tokenizer if name == "tokenizer.json" else b"{}")
        config = copy.deepcopy(config)
        config["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
        config["quantization_config"] = {
            "quant_method": "compressed-tensors", "format": "pack-quantized", "ignore": [],
            "config_groups": {"mtp_routed_experts": {
                "targets": ["RoutedExperts"], "input_activations": None, "output_activations": None,
                "weights": {"num_bits": 4, "group_size": 32, "symmetric": True,
                            "type": "int", "strategy": "group", "dynamic": False},
            }},
        }
        write_json(self.draft / "config.json", config)
        safe_tensor(self.draft / "model.safetensors", {
            "mtp.layers.0.mlp.experts.0.down_proj.weight_packed": "I32",
            "mtp.layers.0.mlp.experts.0.down_proj.weight_scale": "BF16",
            "mtp.layers.0.mlp.experts.0.down_proj.weight_shape": "I64", "mtp.fc_hidden.weight": "BF16",
        })
        # The released draft tokenizer differs: the view intentionally uses target metadata.
        (self.draft / "tokenizer.json").write_bytes(b'{"fixture":"different draft tokenizer"}')
        packages = {"sglang": qp.SGLANG_VERSION, "torch": "2.13.0+cu130", "transformers": "5.0.0", "uv": "0.10.0",
                    "flashinfer-jit-cache": "0.6.17+cu130", "flashinfer-cubin": "0.6.17",
                    "nvidia-cuda-nvcc": "13.0.88", "nvidia-cuda-crt": "13.0.88", "nvidia-nvvm": "13.0.88",
                    "nvidia-cuda-runtime": "13.0.96", "nvidia-cuda-cccl": "13.0.85"}
        for name, version in packages.items():
            wheel = self.bundle / "wheels" / f"{name}-{version}-py3-none-any.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr(f"{name}-{version}.dist-info/METADATA",
                                 f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
                if name == "sglang":
                    for path, data in self.patch_data.items():
                        archive.writestr(path, data)
                    archive.writestr("sglang/_core.cpython-312-x86_64-linux-gnu.so", b"fixture native extension")
                    archive.writestr("sglang/kernels/fixture.cu", b"fixture JIT source")
                if name == "uv":
                    archive.writestr("uv.data/scripts/uv", b"\x7fELFfixture binary")
        write_json(self.bundle / "packages.json", packages)
        (self.bundle / "requirements.lock").write_text("".join(f"{n}=={v}\n" for n, v in sorted(packages.items())))
        (self.bundle / "hot_tokens_64k.pt").write_bytes(self.token_map)
        self.runtime_manifest = {
            "format": 1, "source_repository": "https://github.com/jpezzulli/sglang-rtxpro6000",
            "source_revision": qp.PENNYROYAL_COMMIT, "sglang_version": qp.SGLANG_VERSION,
            "python_version": [3, 12], "soabi": "cpython-312-x86_64-linux-gnu", "machine": "x86_64",
            "libc": ["glibc", "2.35"], "packages": packages,
        }
        self.python, self.header = self.root / "python3.12", self.root / "Python.h"
        self.python.write_bytes(b"fixture CPython ELF")
        self.header.write_bytes(b"fixture Python.h")
        self.document = {
            "schema_version": qp.ASSET_SCHEMA, "profile_id": qp.PROFILE_ID,
            "model": {"path": str(self.model), "repo_id": qp.MODEL_ID, "revision": "a" * 40},
            "draft": {"path": str(self.draft), "repo_id": qp.DRAFT_ID, "revision": "b" * 40},
            "wheelhouse": {"path": str(self.bundle)},
            "python": {"executable": str(self.python), "sha256": qp.sha256_file(self.python),
                       "version": "3.12.13", "source": "fixture independently pinned interpreter",
                       "header": str(self.header), "header_sha256": qp.sha256_file(self.header)},
        }
        self.manifest = self.root / "assets.json"
        self.resign()

    def resign(self) -> None:
        for name, directory in (("model", self.model), ("draft", self.draft)):
            self.document[name]["files"] = {
                str(p.relative_to(directory)): {"size": p.stat().st_size, "sha256": qp.sha256_file(p)}
                for p in directory.rglob("*") if p.is_file()
            }
        self.runtime_manifest["files"] = {
            str(p.relative_to(self.bundle)): qp.sha256_file(p)
            for p in self.bundle.rglob("*") if p.is_file() and p != self.bundle / "manifest.json"
        }
        write_json(self.bundle / "manifest.json", self.runtime_manifest)
        self.document["wheelhouse"]["manifest_sha256"] = qp.sha256_file(self.bundle / "manifest.json")
        write_json(self.manifest, self.document)
        self.expected = qp.sha256_file(self.manifest)

    def verified(self):
        return qp.verify_qwen_manifest(self.manifest, self.expected)

    def recipe(self, assets=None, *, mtp=True):
        assets = assets or self.verified()
        runtime = {"sglang_module_version": "0.5.19", "packages": self.runtime_manifest["packages"]}
        with mock.patch.object(qp, "verify_installed_runtime", return_value=runtime), \
             mock.patch.object(qp, "_launch_environment", return_value={"HF_HUB_OFFLINE": "1"}):
            return qp.build_qwen_launch(assets, python_executable=self.python,
                                        work_dir=self.root / "work", mtp_enabled=mtp)

    def proof(self):
        assets = self.verified()
        argv, env, recipe = self.recipe(assets)
        live = {**recipe["server_expectations"], "startup_time": "2026-12-03T01:02:03Z"}
        model = {"model_path": str(self.model), "tokenizer_path": str(self.model),
                 "served_model_name": assets.served_model, "model_type": "qwen4_exp",
                 "architectures": ["Qwen4ExpForConditionalGeneration"], "has_image_understanding": True,
                 "load_format": "safetensors", "weight_version": "initial"}
        identity = {"pid": 123, "start_ticks": "999", "cmdline": argv}
        observed = qp.verify_live_server_info(live, assets, recipe, model_info=model)
        proof = {"schema_version": qp.PROOF_SCHEMA, "status": "ready", "profile_id": qp.PROFILE_ID,
                 "asset_manifest_sha256": assets.manifest_sha256, "model_id": assets.model_id,
                 "served_model": assets.served_model, "endpoint": recipe["endpoint"],
                 "launch": recipe, "process": identity, "observed_model_ids": [assets.served_model],
                 "observed_server_identity": observed}
        return assets, (argv, env, recipe), live, model, proof

    def test_external_trust_root_and_immutable_metadata(self):
        assets = self.verified()
        self.assertEqual(assets.served_model, qp.PROFILE_ID + "-" + self.expected[:12])
        metadata = assets.verified_metadata
        self.assertEqual(metadata["pennyroyal_commit"], qp.PENNYROYAL_COMMIT)
        self.assertEqual(metadata["ple_dtype"], "bfloat16")
        metadata["model_id"] = "forged"
        self.assertEqual(assets.verified_metadata["model_id"], qp.MODEL_ID)
        for expected in (None, "", "0" * 64):
            with self.subTest(expected=expected), self.assertRaises(qp.QwenProfileError):
                qp.verify_qwen_manifest(self.manifest, expected)

    def test_modified_asset_is_rejected(self):
        (self.model / "tokenizer.json").write_bytes(b"x" * len(self.tokenizer))
        with self.assertRaisesRegex(qp.QwenProfileError, "checksum mismatch"):
            self.verified()

    def test_self_consistent_wrong_quantization_is_rejected(self):
        config = json.loads((self.model / "config.json").read_bytes())
        config["quantization_config"]["group_size"] = 32
        write_json(self.model / "config.json", config)
        self.resign()
        with self.assertRaisesRegex(qp.QwenProfileError, "AutoRound"):
            self.verified()

    def test_self_consistent_wrong_architecture_is_rejected(self):
        config = json.loads((self.model / "config.json").read_bytes())
        config["architectures"] = ["Qwen3ForCausalLM"]
        write_json(self.model / "config.json", config)
        self.resign()
        with self.assertRaisesRegex(qp.QwenProfileError, "architecture"):
            self.verified()

    def test_target_ple_fp8_storage_is_rejected(self):
        safe_tensor(self.model / "model.safetensors", {**self.main_tensors, self.ple: "F8_E4M3"})
        self.resign()
        with self.assertRaisesRegex(qp.QwenProfileError, "BF16 storage"):
            self.verified()

    def test_draft_bad_quantization_group_is_rejected(self):
        config = json.loads((self.draft / "config.json").read_bytes())
        config["quantization_config"]["config_groups"]["mtp_routed_experts"]["weights"]["group_size"] = 128
        write_json(self.draft / "config.json", config)
        self.resign()
        with self.assertRaisesRegex(qp.QwenProfileError, "INT4/group32"):
            self.verified()

    def test_external_hash_does_not_override_known_tokenizer_or_map(self):
        for directory, name in ((self.model, "tokenizer.json"), (self.bundle, "hot_tokens_64k.pt")):
            original = (directory / name).read_bytes()
            (directory / name).write_bytes(b"arbitrary re-signed bytes")
            self.resign()
            with self.subTest(name=name), self.assertRaises(qp.QwenProfileError):
                self.verified()
            (directory / name).write_bytes(original)
            self.resign()

    def test_wrong_runtime_commit_even_with_correct_version_is_rejected(self):
        self.runtime_manifest["source_revision"] = "c" * 40
        self.resign()
        with self.assertRaisesRegex(qp.QwenProfileError, "revision/version/ABI"):
            self.verified()

    def test_offline_flashinfer_payload_packages_are_required(self):
        self.runtime_manifest["packages"].pop("flashinfer-jit-cache")
        self.resign()
        with self.assertRaisesRegex(qp.QwenProfileError, "offline FlashInfer"):
            self.verified()

    def test_pip_lock_cannot_smuggle_url_or_install_option(self):
        with (self.bundle / "requirements.lock").open("a") as stream:
            stream.write("--extra-index-url https://example.invalid/simple\n")
        self.resign()
        with self.assertRaisesRegex(qp.QwenProfileError, "URLs/options"):
            self.verified()

    def test_relabelled_unpatched_wheel_is_rejected(self):
        wheel = next((self.bundle / "wheels").glob("sglang-*.whl"))
        with zipfile.ZipFile(wheel) as archive:
            contents = {n: archive.read(n) for n in archive.namelist()}
        contents[next(iter(qp.PATCHED_SOURCES))] = b"wrong source but same package version"
        with zipfile.ZipFile(wheel, "w") as archive:
            for name, data in contents.items():
                archive.writestr(name, data)
        self.resign()
        with self.assertRaisesRegex(qp.QwenProfileError, "Pennyroyal patch"):
            self.verified()

    def test_shard_escape_and_unindexed_shard_are_rejected(self):
        path = self.model / "model.safetensors.index.json"
        index = json.loads(path.read_bytes())
        index["weight_map"][self.ple] = "../draft/model.safetensors"
        write_json(path, index)
        self.resign()
        with self.assertRaisesRegex(qp.QwenProfileError, "Unsafe relative"):
            self.verified()
        safe_tensor(self.model / "model.safetensors", self.main_tensors)
        (self.model / "extra.safetensors").write_bytes(b"unexpected checkpoint")
        self.resign()
        with self.assertRaisesRegex(qp.QwenProfileError, "Unindexed"):
            self.verified()

    def test_asset_symlink_cannot_escape_pinned_root(self):
        tokenizer = self.model / "tokenizer.json"
        outside = self.root / "tokenizer.json"
        outside.write_bytes(tokenizer.read_bytes())
        tokenizer.unlink()
        tokenizer.symlink_to(outside)
        self.resign()
        with self.assertRaisesRegex(qp.QwenProfileError, "symlink escapes"):
            self.verified()

    def test_draft_view_uses_target_tokenizer_and_preserves_source(self):
        assets = self.verified()
        before = (self.draft / "config.json").read_bytes()
        view = qp.prepare_draft_view(assets, self.root / "work")
        config = json.loads((view / "config.json").read_bytes())
        self.assertEqual(config["quantization_config"]["ignore"], [qp.DENSE_IGNORE])
        self.assertEqual(config["quantization_config"]["config_groups"]["mtp_routed_experts"]["targets"],
                         [qp.EXPERT_TARGET])
        self.assertEqual((view / "tokenizer.json").resolve(), self.model / "tokenizer.json")
        self.assertEqual((self.draft / "config.json").read_bytes(), before)
        self.assertEqual(qp.prepare_draft_view(assets, self.root / "work"), view)
        (view / "config.json").chmod(0o644)
        (view / "config.json").write_text("{}")
        with self.assertRaisesRegex(qp.QwenProfileError, "configuration was modified"):
            qp.prepare_draft_view(assets, self.root / "work")

    def test_verified_source_change_invalidates_reused_view(self):
        assets = self.verified()
        qp.prepare_draft_view(assets, self.root / "work")
        (self.draft / "config.json").write_text("{}")
        with self.assertRaisesRegex(qp.QwenProfileError, "repeat full verification"):
            qp.prepare_draft_view(assets, self.root / "work")

    def test_public_api_cannot_write_view_into_source_assets(self):
        assets = self.verified()
        for path in (self.model, self.model / "views", self.root):
            with self.subTest(path=path), self.assertRaisesRegex(qp.QwenProfileError, "overlaps"):
                qp.prepare_draft_view(assets, path)

    def test_installed_runtime_checks_payload_not_only_package_version(self):
        assets = self.verified()
        venv = self.root / "installed-venv"
        (venv / "bin").mkdir(parents=True)
        python = venv / "bin/python"
        python.write_bytes(self.python.read_bytes())
        site = venv / "lib/python3.12/site-packages"
        site.mkdir(parents=True)
        wheel = next((self.bundle / "wheels").glob("sglang-*.whl"))
        with zipfile.ZipFile(wheel) as archive:
            for name in archive.namelist():
                if name.startswith("sglang/"):
                    path = site / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(archive.read(name))
        for name in ("bin/nvcc", "include/cuda.h", "include/cuda_runtime.h", "nvvm/libdevice/libdevice.10.bc"):
            path = site / "nvidia/cu13" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture CUDA payload")
        info = {"implementation": "CPython", "version": "3.12.13", "soabi": self.runtime_manifest["soabi"],
                "machine": "x86_64", "libc": ["glibc", "2.36"], "prefix": str(venv), "header": str(self.header)}

        def fake_run(argv, **kwargs):
            code = argv[-1]
            if "platform.python_implementation" in code:
                return json.dumps(info)
            if "importlib.metadata" in code:
                return json.dumps({"packages": self.runtime_manifest["packages"], "site": str(site)})
            return "0.5.19\n"

        with mock.patch.object(qp, "_run", side_effect=fake_run):
            runtime = qp.verify_installed_runtime(assets, python)
            self.assertEqual(runtime["sglang_module_version"], "0.5.19")
            altered = site / next(iter(qp.PATCHED_SOURCES))
            altered.write_bytes(b"changed installed source; version metadata unchanged")
            with self.assertRaisesRegex(qp.QwenProfileError, "payload mismatch"):
                qp.verify_installed_runtime(assets, python)

    def test_offline_environment_ignores_python_injection_and_uv_config(self):
        with mock.patch.dict(os.environ, {"PYTHONPATH": "/untrusted", "LD_PRELOAD": "bad.so",
                                         "SGLANG_MAMBA_PREFILL_FINAL_ONLY": "0", "FLASHINFER_FAKE_OVERRIDE": "1"}):
            env = qp.offline_environment()
        self.assertNotIn("PYTHONPATH", env)
        self.assertNotIn("LD_PRELOAD", env)
        self.assertNotIn("SGLANG_MAMBA_PREFILL_FINAL_ONLY", env)
        self.assertNotIn("FLASHINFER_FAKE_OVERRIDE", env)
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "UV_OFFLINE", "PIP_NO_INDEX", "UV_NO_CONFIG"):
            self.assertEqual(env[name], "1")
        self.assertEqual(env["UV_PYTHON_DOWNLOADS"], "never")

    def test_process_receipt_compares_only_public_expected_environment(self):
        process = subprocess.Popen([sys.executable, "-I", "-c",
                                    "import time; print('ready', flush=True); time.sleep(15)"],
                                   env={"HF_HUB_OFFLINE": "1", "UNRELATED_PRIVATE_FIXTURE": "never serialize me"},
                                   stdout=subprocess.PIPE, text=True)
        try:
            # Popen may return while exec is still replacing /proc/cmdline.
            # Wait for this real child to finish startup; do not weaken the
            # production identity verifier's fail-closed liveness contract.
            self.assertTrue(select.select([process.stdout], [], [], 5)[0], "CPU child failed to start")
            self.assertEqual(process.stdout.readline(), "ready\n")
            identity = qp.process_identity(process.pid, expected_env={"HF_HUB_OFFLINE": "1"})
            self.assertEqual(identity["environment"], {"HF_HUB_OFFLINE": "1"})
            self.assertNotIn("never serialize me", json.dumps(identity))
            with self.assertRaisesRegex(qp.QwenProfileError, "environment differs"):
                qp.process_identity(process.pid, expected_env={"HF_HUB_OFFLINE": "0"})
        finally:
            process.terminate()
            process.wait(timeout=5)
            process.stdout.close()

    def test_install_is_local_only_and_existing_unattested_venv_fails(self):
        assets, commands = self.verified(), []

        def fake_run(argv, **kwargs):
            commands.append(argv)
            if argv[1] == "venv":
                (Path(argv[-1]) / "bin").mkdir(parents=True)
            return ""

        with mock.patch.object(qp, "verify_python_runtime", return_value={}), \
             mock.patch.object(qp, "verify_installed_runtime", return_value={}), \
             mock.patch.object(qp, "_run", side_effect=fake_run):
            python = qp.install_qwen_runtime(assets, self.root / "work")
            install = commands[-1]
            self.assertIn("--no-index", install)
            self.assertIn("--no-deps", install)
            self.assertEqual(install[install.index("--find-links") + 1], str(self.bundle / "wheels"))
            self.assertEqual(qp.install_qwen_runtime(assets, self.root / "work"), python)
            self.assertEqual(len(commands), 2)
            (python.parent.parent / "ggc-profile.json").unlink()
            with self.assertRaisesRegex(qp.QwenProfileError, "no matching provenance"):
                qp.install_qwen_runtime(assets, self.root / "work")

    def test_frozen_recipe_and_explicit_mtp_off_diagnostic(self):
        argv, _, metadata = self.recipe()
        for flag, expected in {"--context-length": "8192", "--max-running-requests": "1",
                               "--speculative-algorithm": "NEXTN", "--speculative-num-steps": "3",
                               "--speculative-num-draft-tokens": "4", "--speculative-eagle-topk": "1",
                               "--speculative-accept-threshold-single": "1.0",
                               "--speculative-accept-threshold-acc": "1.0"}.items():
            self.assertEqual(argv[argv.index(flag) + 1], expected)
        self.assertIn("--ple-offload-embedding", argv)
        self.assertEqual(json.loads(argv[argv.index("--default-chat-template-kwargs") + 1]),
                         {"enable_thinking": False})
        self.assertEqual(metadata["server_expectations"]["version"], "0.5.19")
        self.assertNotEqual(metadata["server_expectations"]["version"], qp.SGLANG_VERSION)
        self.assertTrue(metadata["c0"])
        off, _, offmeta = self.recipe(mtp=False)
        self.assertNotIn("--speculative-algorithm", off)
        self.assertFalse(offmeta["c0"])
        self.assertEqual(offmeta["control_variant"], "diagnostic_mtp_off")

    def test_runtime_receipt_bound_to_recipe_and_live_process(self):
        assets, recipe, _, _, proof = self.proof()
        path = self.root / "proof.json"
        write_json(path, proof)
        with mock.patch.object(qp, "build_qwen_launch", return_value=recipe), \
             mock.patch.object(qp, "process_identity", return_value=proof["process"]) as identity:
            metadata = qp.verify_runtime_proof(path, assets, endpoint=proof["endpoint"], served_model=assets.served_model)
            self.assertEqual(metadata["runtime_proof_sha256"], qp.sha256_file(path))
            identity.return_value = {**proof["process"], "start_ticks": "1000"}
            with self.assertRaisesRegex(qp.QwenProfileError, "stale/different"):
                qp.verify_runtime_proof(path, assets, endpoint=proof["endpoint"], served_model=assets.served_model)

    def test_receipt_cannot_omit_live_identity_or_substitute_requested_alias(self):
        assets, recipe, _, _, proof = self.proof()
        path = self.root / "proof.json"
        with mock.patch.object(qp, "build_qwen_launch", return_value=recipe), \
             mock.patch.object(qp, "process_identity", return_value=proof["process"]):
            for name, value in (("observed_server_identity", None), ("observed_model_ids", ["wrong"])):
                altered = {**proof, name: value}
                write_json(path, altered)
                with self.subTest(name=name), self.assertRaises(qp.QwenProfileError):
                    qp.verify_runtime_proof(path, assets, endpoint=proof["endpoint"], served_model=assets.served_model)

    def test_live_model_path_version_thinking_and_restart_are_enforced(self):
        assets, (_, _, recipe), live, model, proof = self.proof()
        for name, value in (("version", "unreviewed"), ("default_chat_template_kwargs", {"enable_thinking": True}),
                            ("model_path", str(self.draft)), ("served_model_name", "requested-but-not-served")):
            with self.subTest(name=name), self.assertRaises(qp.QwenProfileError):
                qp.verify_live_server_info({**live, name: value}, assets, recipe, model_info=model)
        with self.assertRaisesRegex(qp.QwenProfileError, "Live model path"):
            qp.verify_live_server_info(live, assets, recipe, model_info={**model, "model_path": str(self.draft)})
        with self.assertRaisesRegex(qp.QwenProfileError, "changed since"):
            qp.verify_live_server_info({**live, "startup_time": "restarted"}, assets,
                                      {**recipe, "observed_server_identity": proof["observed_server_identity"]},
                                      model_info=model)

    def test_cli_verify_does_not_install_or_probe_cuda(self):
        path = Path(__file__).resolve().parents[1] / "scripts/prepare_qwen_profile.py"
        spec = importlib.util.spec_from_file_location("r16_prepare_profile_fixture", path)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with mock.patch.object(cli, "_hardware", side_effect=AssertionError("GPU forbidden")), \
             mock.patch.object(cli, "install_qwen_runtime", side_effect=AssertionError("Install forbidden")), \
             mock.patch("builtins.print"):
            self.assertEqual(cli.main(["verify", "--manifest", str(self.manifest),
                                       "--expected-manifest-sha256", self.expected]), 0)
            self.assertEqual(cli.main(["verify", "--manifest", str(self.manifest),
                                       "--expected-manifest-sha256", "0" * 64]), 2)


if __name__ == "__main__":
    unittest.main()
