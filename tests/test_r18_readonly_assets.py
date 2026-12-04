"""Tiny CPU fixtures for pinned readonly-weight attestations, never real assets.

Successful readonly paths explicitly mock the OS mount flag because the test
workspace is writable.  Separate tests exercise the real writable rejection.
This verifies the decision logic, not a real immutable Kaggle mount deployment.
"""
from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

from src.game_compiler import qwen_profile as qp
from src.game_compiler.vllm_backend import BackendRouteSpec, LocalServerVLMCompilerBackend


_fixture_spec = importlib.util.spec_from_file_location(
    "r18_qwen_tiny_fixture", Path(__file__).with_name("test_r16_qwen_profile.py"))
_fixture_module = importlib.util.module_from_spec(_fixture_spec)
_fixture_spec.loader.exec_module(_fixture_module)


@contextmanager
def readonly_mount_fixture():
    with mock.patch.object(qp.os, "statvfs", return_value=SimpleNamespace(f_flag=os.ST_RDONLY)):
        yield


class ReadonlyAssetsTests(unittest.TestCase):
    def setUp(self):
        self.fixture = _fixture_module.PinnedProfileTests("test_external_trust_root_and_immutable_metadata")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root, self.model = self.fixture.root, self.fixture.model
        self.path, self.manifest_sha = self.fixture.manifest, self.fixture.expected
        self.snapshot = self.root / "readonly-snapshot.json"

    def prepare(self):
        with readonly_mount_fixture():
            assets = qp.verify_qwen_manifest(self.path, self.manifest_sha)
            result = qp.write_readonly_snapshot(assets, self.snapshot)
        return result

    def fast(self, proof):
        return qp.verify_qwen_manifest(self.path, self.manifest_sha,
                                      readonly_snapshot_path=self.snapshot,
                                      readonly_snapshot_sha256=proof["readonly_snapshot_sha256"])

    def no_weight_hash(self):
        original = qp.sha256_file

        def checked(path):
            if Path(path).suffix == ".safetensors":
                raise AssertionError("Startup attempted a full weight hash")
            return original(path)

        return mock.patch.object(qp, "sha256_file", side_effect=checked)

    def test_default_verification_still_hashes_all_weights(self):
        calls = []
        original = qp.sha256_file

        def record(path):
            calls.append(Path(path))
            return original(path)

        with mock.patch.object(qp, "sha256_file", side_effect=record):
            assets = qp.verify_qwen_manifest(self.path, self.manifest_sha)
        self.assertEqual(assets.verified_metadata["asset_verification_mode"], "full_sha256")
        self.assertEqual({path for path in calls if path.suffix == ".safetensors"},
                         {self.fixture.model / "model.safetensors", self.fixture.draft / "model.safetensors"})

    def test_readonly_snapshot_skips_weight_hashes_but_validates_complete_profile(self):
        proof = self.prepare()
        with readonly_mount_fixture(), self.no_weight_hash(), mock.patch.object(qp, "_index", wraps=qp._index) as index:
            assets = self.fast(proof)
        self.assertEqual(index.call_count, 2)
        self.assertEqual(assets.verified_metadata["asset_verification_mode"], "readonly_snapshot")
        self.assertEqual(assets.verified_metadata["readonly_snapshot_sha256"], proof["readonly_snapshot_sha256"])
        self.assertEqual(assets.manifest_sha256, self.manifest_sha)
        self.assertEqual(len(assets._records), len(self.fixture.verified()._records))

    def test_real_writable_mount_is_rejected_without_fallback_hash(self):
        proof = self.prepare()
        self.assertFalse(qp._readonly_mount(self.model))
        with self.no_weight_hash(), self.assertRaisesRegex(qp.QwenProfileError, "ST_RDONLY"):
            self.fast(proof)

    def test_unavailable_os_mount_proof_is_rejected(self):
        proof = self.prepare()
        with mock.patch.object(qp.os, "statvfs", side_effect=OSError("unavailable")), self.no_weight_hash(), \
                self.assertRaisesRegex(qp.QwenProfileError, "ST_RDONLY"):
            self.fast(proof)

    def test_snapshot_requires_both_arguments_and_correct_external_digest(self):
        proof = self.prepare()
        for options in ({"readonly_snapshot_path": self.snapshot},
                        {"readonly_snapshot_sha256": proof["readonly_snapshot_sha256"]},
                        {"readonly_snapshot_path": self.snapshot, "readonly_snapshot_sha256": "0" * 64},
                        {"readonly_snapshot_path": self.root / "missing.json",
                         "readonly_snapshot_sha256": proof["readonly_snapshot_sha256"]}):
            with self.subTest(options=options), readonly_mount_fixture(), self.no_weight_hash(), \
                    self.assertRaises(qp.QwenProfileError):
                qp.verify_qwen_manifest(self.path, self.manifest_sha, **options)

    def test_snapshot_content_tampering_and_partial_inventories_are_rejected(self):
        proof = self.prepare()
        saved = self.snapshot.read_bytes()
        for change in ("manifest", "root", "missing_weight", "extra_weight", "resolved_path", "digest"):
            with self.subTest(change=change):
                data = json.loads(saved)
                first = next(iter(data["weights"]))
                if change == "manifest":
                    data["asset_manifest_sha256"] = "0" * 64
                elif change == "root":
                    data["roots"]["model"] = str(self.root)
                elif change == "missing_weight":
                    del data["weights"][first]
                elif change == "extra_weight":
                    data["weights"]["model/extra.safetensors"] = data["weights"][first]
                elif change == "resolved_path":
                    data["weights"][first]["resolved_path"] = str(self.root / "elsewhere.safetensors")
                else:
                    data["weights"][first]["sha256"] = "0" * 64
                raw = json.dumps(data).encode()
                self.snapshot.write_bytes(raw)
                with readonly_mount_fixture(), self.no_weight_hash(), self.assertRaises(qp.QwenProfileError):
                    # Even a deliberately re-pinned malformed snapshot must not
                    # bypass binding to the independently pinned asset manifest.
                    self.fast({"readonly_snapshot_sha256": hashlib.sha256(raw).hexdigest()})
        self.snapshot.write_bytes(saved + b" ")
        with readonly_mount_fixture(), self.no_weight_hash(), self.assertRaisesRegex(qp.QwenProfileError, "checksum"):
            self.fast(proof)

    def test_weight_metadata_change_rejects_even_unchanged_content(self):
        proof = self.prepare()
        weight = self.model / "model.safetensors"
        before = weight.stat()
        os.utime(weight, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))
        with readonly_mount_fixture(), self.no_weight_hash(), self.assertRaisesRegex(qp.QwenProfileError, "metadata changed"):
            self.fast(proof)

    def test_same_size_replacement_is_rejected_by_inode(self):
        proof = self.prepare()
        weight = self.model / "model.safetensors"
        before = weight.stat()
        temporary = weight.with_suffix(".replacement")
        temporary.write_bytes(weight.read_bytes())
        os.utime(temporary, ns=(before.st_atime_ns, before.st_mtime_ns))
        temporary.replace(weight)
        with readonly_mount_fixture(), self.no_weight_hash(), self.assertRaisesRegex(qp.QwenProfileError, "metadata changed"):
            self.fast(proof)

    def test_non_weight_content_is_still_hashed(self):
        proof = self.prepare()
        tokenizer = self.model / "tokenizer.json"
        tokenizer.write_bytes(b"x" * tokenizer.stat().st_size)
        with readonly_mount_fixture(), self.no_weight_hash(), self.assertRaisesRegex(qp.QwenProfileError, "checksum mismatch"):
            self.fast(proof)

    def test_headers_are_still_parsed_in_fast_path(self):
        proof = self.prepare()
        # The writable test fixture can simulate content corruption hidden behind
        # restored metadata.  Such writes are forbidden on a real ST_RDONLY mount.
        weight = self.model / "model.safetensors"
        before = weight.stat()
        raw = bytearray(weight.read_bytes())
        raw[:8] = (1).to_bytes(8, "little")
        weight.write_bytes(raw)
        os.utime(weight, ns=(before.st_atime_ns, before.st_mtime_ns))
        with readonly_mount_fixture(), self.no_weight_hash(), self.assertRaisesRegex(qp.QwenProfileError, "header length"):
            self.fast(proof)

    def test_snapshot_cannot_be_created_from_writable_or_fast_only_verification(self):
        writable = qp.verify_qwen_manifest(self.path, self.manifest_sha)
        with readonly_mount_fixture(), self.assertRaisesRegex(qp.QwenProfileError, "full SHA256"):
            qp.write_readonly_snapshot(writable, self.snapshot)
        proof = self.prepare()
        with readonly_mount_fixture():
            fast = self.fast(proof)
            with self.assertRaisesRegex(qp.QwenProfileError, "full SHA256"):
                qp.write_readonly_snapshot(fast, self.root / "cannot-renew.json")

    def test_snapshot_cannot_overwrite_existing_or_modify_asset_roots(self):
        with readonly_mount_fixture():
            full = qp.verify_qwen_manifest(self.path, self.manifest_sha)
            with self.assertRaisesRegex(qp.QwenProfileError, "outside asset roots"):
                qp.write_readonly_snapshot(full, self.model / "snapshot.json")
            qp.write_readonly_snapshot(full, self.snapshot)
            with self.assertRaises(FileExistsError):
                qp.write_readonly_snapshot(full, self.snapshot)

    def test_full_verified_object_rejects_changes_before_snapshot_creation(self):
        with readonly_mount_fixture():
            full = qp.verify_qwen_manifest(self.path, self.manifest_sha)
            weight = self.model / "model.safetensors"
            prior = weight.stat()
            os.utime(weight, ns=(prior.st_atime_ns, prior.st_mtime_ns + 1_000_000))
            with self.assertRaisesRegex(qp.QwenProfileError, "changed"):
                qp.write_readonly_snapshot(full, self.snapshot)
        self.assertFalse(self.snapshot.exists())

    @staticmethod
    def script(name):
        location = Path(__file__).resolve().parents[1] / "scripts" / name
        spec = importlib.util.spec_from_file_location("r18_" + location.stem, location)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_cpu_preparation_refuses_visible_gpu_before_any_verification(self):
        script = self.script("prepare_r18_readonly_assets.py")
        with mock.patch.object(Path, "glob", return_value=iter([Path("/dev/nvidia0")])), \
                mock.patch.object(script, "verify_qwen_manifest") as verifier, \
                self.assertRaisesRegex(qp.QwenProfileError, "CPU before allocating"):
            script.prepare(self.path, self.manifest_sha, self.snapshot)
        verifier.assert_not_called()

    def test_launch_cli_requires_snapshot_before_hashing_or_gpu_preflight(self):
        script = self.script("prepare_qwen_profile.py")
        arguments = ["launch", "--manifest", str(self.path), "--expected-manifest-sha256", self.manifest_sha,
                     "--work-dir", str(self.root / "work")]
        with mock.patch.object(script, "verify_qwen_manifest") as verifier, \
                mock.patch.object(script, "_hardware") as hardware, redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as exit_info:
            script.main(arguments)
        self.assertEqual(exit_info.exception.code, 2)
        verifier.assert_not_called()
        hardware.assert_not_called()

    def test_cli_verify_propagates_snapshot_without_installer_or_gpu_calls(self):
        proof = self.prepare()
        script = self.script("prepare_qwen_profile.py")
        arguments = ["verify", "--manifest", str(self.path), "--expected-manifest-sha256", self.manifest_sha,
                     "--readonly-snapshot", str(self.snapshot),
                     "--readonly-snapshot-sha256", proof["readonly_snapshot_sha256"]]
        with readonly_mount_fixture(), self.no_weight_hash(), \
                mock.patch.object(script, "_hardware", side_effect=AssertionError("No GPU")), \
                mock.patch.object(script, "install_qwen_runtime", side_effect=AssertionError("No install")), \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(script.main(arguments), 0)
        self.assertEqual(json.loads(output.getvalue())["asset_verification_mode"], "readonly_snapshot")

    def route(self, proof):
        return BackendRouteSpec("http://127.0.0.1:8001", model=qp.PROFILE_ID + "-" + self.manifest_sha[:12],
                                profile_id=qp.PROFILE_ID, asset_manifest=str(self.path),
                                asset_manifest_sha256=self.manifest_sha, runtime_proof=str(self.root / "startup.json"),
                                strict_model_identity=True, chat_template_kwargs={"enable_thinking": False},
                                readonly_snapshot=str(self.snapshot),
                                readonly_snapshot_sha256=proof["readonly_snapshot_sha256"])

    def test_route_pins_snapshot_identity_and_propagates_it_to_verification(self):
        proof = self.prepare()
        route = self.route(proof)
        old = replace(route, readonly_snapshot=None, readonly_snapshot_sha256=None)
        self.assertNotEqual(route.sha256, old.sha256)
        env = route.submission_environment()
        self.assertEqual(BackendRouteSpec.from_environment(env).sha256, route.sha256)
        env["GGC_QWEN_READONLY_SNAPSHOT_SHA256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "disagrees"):
            BackendRouteSpec.from_environment(env)
        with readonly_mount_fixture(), self.no_weight_hash(), \
                mock.patch.object(qp, "verify_runtime_proof", return_value={
                    "effective": {"speculative_algorithm": "NEXTN"}, "runtime_proof_sha256": "a" * 64,
                    "launch_fingerprint": "b" * 64}) as runtime, \
                mock.patch.object(LocalServerVLMCompilerBackend, "ensure_ready", return_value=route.model) as ready, \
                mock.patch.object(LocalServerVLMCompilerBackend, "get_local", return_value=b"{}"), \
                mock.patch.object(qp, "verify_live_server_info", return_value={}) as live:
            backend = route.build()
        runtime.assert_called_once()
        ready.assert_called_once()
        live.assert_called_once()
        self.assertEqual(backend.runtime_profile["readonly_snapshot_sha256"], proof["readonly_snapshot_sha256"])
        self.assertEqual(backend.route_config_sha, route.sha256)

    def test_route_rejects_half_pair_relative_path_or_unprofiled_shortcut(self):
        proof = self.prepare()
        route = self.route(proof)
        for changes in ({"readonly_snapshot": None}, {"readonly_snapshot_sha256": None},
                        {"readonly_snapshot": "relative.json"}, {"readonly_snapshot_sha256": "bad"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(route, **changes)
        with self.assertRaisesRegex(ValueError, "explicit runtime profile"):
            BackendRouteSpec("http://127.0.0.1:8001", readonly_snapshot=str(self.snapshot),
                             readonly_snapshot_sha256=proof["readonly_snapshot_sha256"])


if __name__ == "__main__":
    unittest.main()
