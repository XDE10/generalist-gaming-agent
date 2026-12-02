#!/usr/bin/env python3
"""Tests for prepare_kaggle_uploads.py"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import prepare_kaggle_uploads as pku

PYTHON = sys.executable


def _sha256(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _make_submission_zip(
    tmp: Path,
    *,
    extra_name: str | None = None,
    extra_data: bytes | None = None,
    tamper_agent: bool = False,
) -> tuple[Path, Path]:
    agent = b"# synthetic agent\nprint('ok')\n"
    if tamper_agent:
        agent = b"# tampered\n"

    files = {"agent.py": agent}
    file_records = {name: {"sha256": _sha256(data), "size_bytes": len(data)} for name, data in files.items()}

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
        if extra_name and extra_data is not None:
            zf.writestr(extra_name, extra_data)

    zip_bytes = buf.getvalue()
    zip_path = tmp / "submission.zip"
    zip_path.write_bytes(zip_bytes)

    manifest = {
        "format": "ggc_submission_bundle_v1",
        "submission_zip_sha256": _sha256(zip_bytes),
        "file_count": len(files),
        "files": file_records,
        "total_size_bytes": len(agent),
    }
    manifest_path = tmp / "submission_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return zip_path, manifest_path


def _make_corpus_tar(tmp: Path, *, corrupt: bool = False) -> Path:
    tar_path = tmp / "vlm_corpus.tar.gz"
    if corrupt:
        tar_path.write_bytes(b"not a gzip tar")
        return tar_path

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.addfile(tarfile.TarInfo(name="requests.jsonl"), io.BytesIO(b"{}\n{}\n"))
        tf.addfile(
            tarfile.TarInfo(name="split/calibration_requests.jsonl"),
            io.BytesIO(b"{}\n"),
        )
        tf.addfile(tarfile.TarInfo(name="frames/a.png"), io.BytesIO(b"\x89PNG\r\n"))
        tf.addfile(tarfile.TarInfo(name="frames/b.PNG"), io.BytesIO(b"\x89PNG\r\n"))
    tar_path.write_bytes(buf.getvalue())
    return tar_path


class StageBundleTests(unittest.TestCase):
    def test_stage_bundle_ok(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            zip_path, manifest_path = _make_submission_zip(tmp)
            out_dir = tmp / "staging"
            report = pku.stage_bundle(
                bundle_zip=zip_path,
                manifest_path=manifest_path,
                out_dir=out_dir,
                owner="xde10",
                slug="ggc-submission",
                title="GGC Submission",
                public=False,
            )
            self.assertEqual(report["status"], "ok")
            self.assertTrue((out_dir / "submission.zip").is_file())
            self.assertTrue((out_dir / "submission_manifest.json").is_file())
            meta = json.loads((out_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["id"], "xde10/ggc-submission")
            self.assertEqual(meta["title"], "GGC Submission")
            self.assertTrue(meta["isPrivate"])
            self.assertIn("licenses", meta)
            self.assertIn("create", report["kaggle"])

    def test_rejects_zip_sha_mismatch(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            zip_path, manifest_path = _make_submission_zip(tmp)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["submission_zip_sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                pku.stage_bundle(
                    bundle_zip=zip_path,
                    manifest_path=manifest_path,
                    out_dir=tmp / "out",
                    owner="xde10",
                    slug="s",
                    title="t",
                    public=False,
                )
            self.assertIn("SHA-256 mismatch", str(ctx.exception))

    def test_rejects_sensitive_file(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            zip_path, manifest_path = _make_submission_zip(
                tmp, extra_name=".env", extra_data=b"SECRET=1\n"
            )
            # Recompute zip hash in manifest after adding .env
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["submission_zip_sha256"] = _sha256(zip_path.read_bytes())
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaises(ValueError) as ctx:
                pku.stage_bundle(
                    bundle_zip=zip_path,
                    manifest_path=manifest_path,
                    out_dir=tmp / "out",
                    owner="xde10",
                    slug="s",
                    title="t",
                    public=False,
                )
            self.assertIn("forbidden", str(ctx.exception).lower())

    def test_public_flag_in_metadata(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            zip_path, manifest_path = _make_submission_zip(tmp)
            out_dir = tmp / "staging"
            pku.stage_bundle(
                bundle_zip=zip_path,
                manifest_path=manifest_path,
                out_dir=out_dir,
                owner="xde10",
                slug="pub",
                title="Public DS",
                public=True,
            )
            meta = json.loads((out_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
            self.assertFalse(meta["isPrivate"])


class StageCorpusTests(unittest.TestCase):
    def test_stage_corpus_ok(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            tar_path = _make_corpus_tar(tmp)
            out_dir = tmp / "corpus_stage"
            report = pku.stage_corpus(
                corpus_tar=tar_path,
                out_dir=out_dir,
                owner="xde10",
                slug="vlm-corpus",
                title="VLM Corpus",
                public=False,
            )
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["requests_jsonl_count"], 1)
            self.assertEqual(report["calibration_requests_jsonl_count"], 1)
            self.assertEqual(report["png_count"], 2)
            cm = json.loads((out_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(cm["corpus_sha256"], report["corpus_sha256"])
            self.assertEqual(cm["format"], "ggc_vlm_corpus_manifest_v1")

    def test_rejects_corrupt_tar(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            tar_path = _make_corpus_tar(tmp, corrupt=True)
            with self.assertRaises(ValueError) as ctx:
                pku.stage_corpus(
                    corpus_tar=tar_path,
                    out_dir=tmp / "out",
                    owner="xde10",
                    slug="s",
                    title="t",
                    public=False,
                )
            self.assertIn("Corrupt", str(ctx.exception))


class CliJsonTests(unittest.TestCase):
    def test_cli_json_output(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            zip_path, manifest_path = _make_submission_zip(tmp)
            out_dir = tmp / "staging"
            proc = subprocess.run(
                [
                    PYTHON,
                    str(ROOT / "prepare_kaggle_uploads.py"),
                    "stage-bundle",
                    "--bundle-zip",
                    str(zip_path),
                    "--manifest",
                    str(manifest_path),
                    "--out-dir",
                    str(out_dir),
                    "--slug",
                    "cli-test",
                    "--title",
                    "CLI",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            doc = json.loads(proc.stdout)
            self.assertEqual(doc["status"], "ok")
            self.assertEqual(doc["command"], "stage-bundle")
            self.assertIn("kaggle", doc)

    def test_cli_json_error(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            zip_path, manifest_path = _make_submission_zip(tmp)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["submission_zip_sha256"] = "f" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            proc = subprocess.run(
                [
                    PYTHON,
                    str(ROOT / "prepare_kaggle_uploads.py"),
                    "stage-bundle",
                    "--bundle-zip",
                    str(zip_path),
                    "--manifest",
                    str(manifest_path),
                    "--out-dir",
                    str(tmp / "out"),
                    "--slug",
                    "x",
                    "--title",
                    "y",
                    "--json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1)
            doc = json.loads(proc.stdout)
            self.assertEqual(doc["status"], "error")


class MetadataSchemaTests(unittest.TestCase):
    def test_dataset_metadata_fields(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            zip_path, manifest_path = _make_submission_zip(tmp)
            out_dir = tmp / "staging"
            pku.stage_bundle(
                bundle_zip=zip_path,
                manifest_path=manifest_path,
                out_dir=out_dir,
                owner="owner1",
                slug="my-slug",
                title="My Title",
                public=False,
            )
            meta = json.loads((out_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(set(meta.keys()), {"title", "id", "licenses", "isPrivate"})
            self.assertEqual(meta["id"], "owner1/my-slug")
            self.assertIsInstance(meta["licenses"], list)
            self.assertEqual(meta["licenses"][0]["name"], "CC0-1.0")


if __name__ == "__main__":
    unittest.main()