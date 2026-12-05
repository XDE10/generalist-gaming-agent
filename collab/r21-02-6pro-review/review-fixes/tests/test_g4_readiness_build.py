"""Source-only postbuild tests. Never executes candidate code or accesses assets."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import build_g4_readiness as builder
REFERENCE = pathlib.Path(os.environ.get("GGA_TEST_SOURCE_BUNDLE", str(builder.DEFAULT_SOURCE_BUNDLE)))
PARENT = os.environ.get("GGA_TEST_PARENT_COMMIT", builder.DEFAULT_PARENT_COMMIT)
NOTEBOOK = os.environ.get("GGA_TEST_SOURCE_NOTEBOOK_SHA256", builder.DEFAULT_NOTEBOOK_SHA256)
MANIFEST = os.environ.get("GGA_TEST_SOURCE_MANIFEST_SHA256", builder.DEFAULT_MANIFEST_SHA256)


def file_hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


class ReadinessBuildTests(unittest.TestCase):
    def test_freshness_stage_is_a_separate_controlled_arm(self):
        with tempfile.TemporaryDirectory() as temp:
            output = pathlib.Path(temp) / "freshness"
            manifest = builder.build(REFERENCE, output, NOTEBOOK, PARENT, MANIFEST, stage="freshness")
            nb = json.loads((output / "entry.ipynb").read_bytes())
            self.assertEqual(manifest["readiness_stage"], "freshness")
            self.assertEqual(len(manifest["readiness_transforms"]), 1)
            self.assertIn("class CoachTurn:", builder.source(nb, 10))
            self.assertNotIn("_R21_CONTEXT_HISTORY_LIMIT", builder.source(nb, 13))
            self.assertIn("self._be_host.buttons[:10]", builder.source(nb, 13))

    def test_normal_optimized_exact_bytes_and_frozen_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            outputs = [pathlib.Path(temp) / "normal", pathlib.Path(temp) / "optimized"]
            for optimized, output in zip((False, True), outputs):
                argv = [sys.executable, "-B"] + (["-O"] if optimized else [])
                argv += [str(HERE / "build_g4_readiness.py"),
                         "--source-bundle", str(REFERENCE), "--source-notebook-sha256", NOTEBOOK,
                         "--source-manifest-sha256", MANIFEST,
                         "--parent-commit", PARENT, "--output", str(output)]
                result = subprocess.run(argv, capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(file_hashes(outputs[0]), file_hashes(outputs[1]))
            before = json.loads((REFERENCE / "entry.ipynb").read_bytes())
            after = json.loads((outputs[0] / "entry.ipynb").read_bytes())
            changed = {i for i, pair in enumerate(zip(before["cells"], after["cells"]))
                       if pair[0] != pair[1]}
            self.assertEqual(changed, {10, 13})
            self.assertEqual(builder.source(before, 20), builder.source(after, 20))
            self.assertEqual(builder.protected_geometry(builder.source(before, 13)),
                             builder.protected_geometry(builder.source(after, 13)))
            for name in builder.MODULES:
                self.assertEqual((REFERENCE / "agent_modules" / (name + ".py")).read_bytes(),
                                 (outputs[0] / "agent_modules" / (name + ".py")).read_bytes())
            manifest = json.loads((outputs[0] / "manifest.json").read_bytes())
            self.assertEqual(manifest["cpu_release_status"], "BLOCK_NEW_BUILD_UNRELEASED")
            self.assertFalse(manifest["production_dependency_closure_verified"])
            proof = manifest["readiness_proof"]
            actual = [{"cell": i, "sha256": hashlib.sha256(builder.source(after, i).encode()).hexdigest()}
                      for i, c in enumerate(after["cells"][:20]) if c["cell_type"] == "code"]
            self.assertEqual(actual, proof["retained_code_sha256"])
            self.assertEqual(proof["frozen_cell20_sha256"],
                             hashlib.sha256(builder.source(before, 20).encode()).hexdigest())

    def test_corrupted_export_is_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as temp:
            frozen = pathlib.Path(temp) / "frozen"
            shutil.copytree(REFERENCE, frozen)
            with (frozen / "agent.py").open("ab") as stream:
                stream.write(b"\n# unregistered mutation\n")
            output = pathlib.Path(temp) / "new"
            with self.assertRaisesRegex(ValueError, "source manifest export mismatch"):
                builder.build(frozen, output, NOTEBOOK, PARENT, MANIFEST)
            self.assertFalse(output.exists())

    def test_wrong_source_pin_and_source_overlap_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            output = pathlib.Path(temp) / "new"
            with self.assertRaisesRegex(ValueError, "frozen notebook identity mismatch"):
                builder.build(REFERENCE, output, "0" * 64, PARENT, MANIFEST)
            self.assertFalse(output.exists())
            with self.assertRaisesRegex(ValueError, "overlaps frozen source"):
                builder.build(REFERENCE, REFERENCE / "nested-output", NOTEBOOK, PARENT, MANIFEST)

    def test_coherent_preamble_and_manifest_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            frozen = pathlib.Path(temp) / "frozen"
            shutil.copytree(REFERENCE, frozen)
            agent = frozen / "agent.py"
            agent.write_bytes(b"# changed export preamble\n" + agent.read_bytes())
            manifest = json.loads((frozen / "manifest.json").read_bytes())
            manifest["agent_export_sha256"] = hashlib.sha256(agent.read_bytes()).hexdigest()
            (frozen / "manifest.json").write_text(json.dumps(manifest))
            output = pathlib.Path(temp) / "new"
            with self.assertRaisesRegex(ValueError, "frozen manifest identity mismatch"):
                builder.build(frozen, output, NOTEBOOK, PARENT, MANIFEST)
            self.assertFalse(output.exists())

    def test_source_module_symlink_cannot_escape_even_with_matching_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            frozen = pathlib.Path(temp) / "frozen"
            shutil.copytree(REFERENCE, frozen)
            module = frozen / "agent_modules" / "o1_actions.py"
            outside = pathlib.Path(temp) / "outside.py"
            outside.write_bytes(module.read_bytes())
            module.unlink()
            try:
                module.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation unavailable in this CPU environment")
            output = pathlib.Path(temp) / "new"
            with self.assertRaisesRegex(ValueError, "symlink escapes"):
                builder.build(frozen, output, NOTEBOOK, PARENT, MANIFEST)
            self.assertFalse(output.exists())

    def test_empty_retained_prefix_is_not_an_identity_proof(self):
        with tempfile.TemporaryDirectory() as temp:
            frozen = pathlib.Path(temp) / "frozen"
            shutil.copytree(REFERENCE, frozen)
            notebook = frozen / "entry.ipynb"
            nb = json.loads(notebook.read_bytes())
            _, proof = builder.literal_assignment(builder.source(nb, 20), "generic_proof")
            proof["retained_code_sha256"] = []
            builder.set_source(nb, 20, builder.replace_literal(builder.source(nb, 20), "generic_proof", proof))
            notebook.write_bytes(json.dumps(nb).encode())
            notebook_sha = hashlib.sha256(notebook.read_bytes()).hexdigest()
            manifest_path = frozen / "manifest.json"
            manifest = json.loads(manifest_path.read_bytes())
            manifest["candidate_sha256"] = notebook_sha
            manifest_path.write_bytes(json.dumps(manifest).encode())
            manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            output = pathlib.Path(temp) / "new"
            with self.assertRaisesRegex(ValueError, "retained-prefix mismatch"):
                builder.build(frozen, output, notebook_sha, PARENT, manifest_sha)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

