"""Exercise the offline notebook dispatch and complete Kaggle upload staging."""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import prepare_kaggle_uploads


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "ggc_blackwell_bench.ipynb"
CORPUS = ROOT / "runs" / "cpg_eval_48.tar.gz"


def _notebook_code():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return notebook, {
        cell["id"]: compile("".join(cell["source"]), "<cell>", "exec")
        for cell in notebook["cells"] if cell["cell_type"] == "code"
    }


def _data_snapshot():
    data = ROOT / "data"
    return {
        path.relative_to(data): (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
        if path.is_file() else None
        for path in data.rglob("*")
    }


class Wave12KagglePackagingTests(unittest.TestCase):
    def test_notebook_compiles_every_code_cell(self):
        notebook, code = _notebook_code()
        self.assertEqual(notebook["nbformat"], 4)
        self.assertEqual(notebook["nbformat_minor"], 5)
        self.assertEqual(notebook["metadata"]["kernelspec"]["language"], "python")
        self.assertEqual(len(code), sum(cell["cell_type"] == "code" for cell in notebook["cells"]))
        self.assertTrue(code)

    def test_notebook_dispatches_cpg_v3_with_offline_mounts(self):
        _, code = _notebook_code()
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            mounts = work / "input"
            archive = mounts / "datasets" / "upload" / CORPUS.name
            archive.parent.mkdir(parents=True)
            archive.touch()  # The notebook passes the archive through to the CLI.
            for family in ("qwen3_vl", "gemma4"):
                checkpoint = mounts / "models" / family / "transformers" / "weights" / "1"
                checkpoint.mkdir(parents=True)
                (checkpoint / "config.json").write_text(json.dumps({"model_type": family}), encoding="utf-8")
                for name in ("model.safetensors", "tokenizer.json", "processor_config.json", "chat_template.jinja"):
                    (checkpoint / name).write_bytes(b"{}")

            env = {key: value for key, value in os.environ.items() if not key.startswith("GGC_")}
            env.update(GGC_REPO_DIR=str(ROOT), GGC_RUN_MODE="cpg_v3_eval", GGC_REPORT_DIR=str(work / "reports"),
                       GGC_RESUME="1")
            real_rglob = Path.rglob

            def rglob(path, pattern):
                return real_rglob(mounts if path == Path("/kaggle/input") else path, pattern)

            with patch.dict(os.environ, env, clear=True), patch.object(Path, "rglob", rglob):
                with patch("subprocess.run") as run, redirect_stdout(io.StringIO()):
                    namespace = {}
                    for cell in code.values():
                        exec(cell, namespace)
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
            run.assert_called_once_with(
                [sys.executable, "-B", str(ROOT / "scripts" / "ggc_blackwell_bench.py"),
                 "--cpg-v3-eval", str(archive), "--report-dir", env["GGC_REPORT_DIR"],
                 "--quantization", "nf4", "--max-visual-tokens", "4096",
                 "--model", f"gemma4={mounts / 'models/gemma4/transformers/weights/1'}",
                 "--model", f"qwen3_vl={mounts / 'models/qwen3_vl/transformers/weights/1'}", "--resume"],
                cwd=ROOT, check=True,
            )

    def test_stage_upload_cli_verifies_every_file_and_preserves_data(self):
        before = _data_snapshot()
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "upload"
            replica = Path(temp) / "replica"
            out.mkdir()
            for directory in (out, replica):
                result = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "scripts" / "prepare_kaggle_uploads.py"),
                     "stage-upload", "--out-dir", str(directory), "--json"],
                    cwd=temp, capture_output=True, text=True, encoding="utf-8", timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
                report = json.loads(result.stdout)
                self.assertEqual(report["status"], "ok")
                self.assertEqual(Path(report["upload_manifest_path"]), directory / "upload_manifest.json")

            upload = json.loads((out / "upload_manifest.json").read_text(encoding="utf-8"))
            names = {"submission.zip", "submission_manifest.json", "dataset-metadata.json", NOTEBOOK.name}
            if CORPUS.is_file():
                names.add(CORPUS.name)
                self.assertEqual((out / CORPUS.name).read_bytes(), CORPUS.read_bytes())
            self.assertEqual(set(upload["files"]), names)
            self.assertEqual({path.name for path in out.iterdir()}, names | {"upload_manifest.json"})
            self.assertEqual((out / NOTEBOOK.name).read_bytes(), NOTEBOOK.read_bytes())
            for name, record in upload["files"].items():
                with self.subTest(file=name):
                    data = (out / name).read_bytes()
                    self.assertEqual(record, {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)})
            with zipfile.ZipFile(out / "submission.zip") as archive:
                self.assertIsNone(archive.testzip())
                manifest_bytes = archive.read("submission_manifest.json")
                self.assertEqual(manifest_bytes, (out / "submission_manifest.json").read_bytes())
                bundle = json.loads(manifest_bytes)
                self.assertIn("agent.py", bundle["files"])
                self.assertEqual(set(archive.namelist()), set(bundle["files"]) | {"submission_manifest.json"})
                for name, record in bundle["files"].items():
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), record["sha256"], name)
            self.assertEqual((out / "submission.zip").read_bytes(), (replica / "submission.zip").read_bytes())
            self.assertEqual((out / "upload_manifest.json").read_bytes(), (replica / "upload_manifest.json").read_bytes())
            self.assertEqual(set(Path(temp).iterdir()), {out, replica})
        self.assertEqual(_data_snapshot(), before)

    def test_stage_upload_allows_checkout_without_optional_cpg_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            notebook = root / "notebooks" / NOTEBOOK.name
            notebook.parent.mkdir()
            notebook.write_bytes(NOTEBOOK.read_bytes())
            out = root / "upload"
            with patch.object(prepare_kaggle_uploads, "ROOT", root):
                prepare_kaggle_uploads.stage_upload(
                    out_dir=out, owner="test", slug="upload", title="Offline upload", public=False,
                )
            upload = json.loads((out / "upload_manifest.json").read_text(encoding="utf-8"))
            self.assertNotIn(CORPUS.name, upload["files"])
            self.assertEqual((out / NOTEBOOK.name).read_bytes(), NOTEBOOK.read_bytes())


if __name__ == "__main__":
    unittest.main()
