#!/usr/bin/env python3
"""Stage and validate Kaggle dataset uploads locally (no network by default)."""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST_NAME = "submission_manifest.json"
ZIP_MANIFEST_KEY = "submission_zip_sha256"
CORPUS_MANIFEST_NAME = "corpus_manifest.json"
STAGED_ZIP_NAME = "submission.zip"
STAGED_CORPUS_NAME = "vlm_corpus.tar.gz"
LARGE_LOG_BYTES = 1_048_576
LOG_SUFFIXES = (".log", ".log.gz", ".log.txt")

FORBIDDEN_BASENAMES = frozenset({".env", "kaggle.json"})
FORBIDDEN_GLOBS = ("*.token", "*.key")
SENSITIVE_OUTSIDE_DATA_GLOBS = (
    "credentials.json",
    "secrets.json",
    "*.pem",
    "id_rsa",
    "id_rsa.*",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return doc


def _basename_posix(name: str) -> str:
    return PurePosixPath(name.replace("\\", "/")).name


def _in_data_prefix(name: str) -> bool:
    norm = name.replace("\\", "/").lstrip("/")
    return norm == "data" or norm.startswith("data/")


def _matches_glob(basename: str, pattern: str) -> bool:
    return fnmatch.fnmatch(basename, pattern)


def _forbidden_reason(zip_name: str, uncompressed_size: int) -> str | None:
    base = _basename_posix(zip_name)
    lower_base = base.lower()

    if base in FORBIDDEN_BASENAMES or lower_base in FORBIDDEN_BASENAMES:
        return f"forbidden credential file: {zip_name}"

    for pattern in FORBIDDEN_GLOBS:
        if _matches_glob(base, pattern) or _matches_glob(lower_base, pattern):
            return f"forbidden secret file: {zip_name}"

    if not _in_data_prefix(zip_name):
        for pattern in SENSITIVE_OUTSIDE_DATA_GLOBS:
            if _matches_glob(base, pattern) or _matches_glob(lower_base, pattern):
                return f"sensitive file outside data/: {zip_name}"

    if any(lower_base.endswith(sfx) for sfx in LOG_SUFFIXES) and uncompressed_size > LARGE_LOG_BYTES:
        return f"large log file ({uncompressed_size} bytes): {zip_name}"

    return None


def _scan_zip_forbidden(archive: zipfile.ZipFile) -> list[str]:
    violations: list[str] = []
    for info in archive.infolist():
        if info.is_dir():
            continue
        reason = _forbidden_reason(info.filename, info.file_size)
        if reason:
            violations.append(reason)
    return violations


def _verify_zip_against_manifest(archive: zipfile.ZipFile, manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    files = manifest.get("files")
    if not isinstance(files, dict):
        return errors

    names = {n.replace("\\", "/") for n in archive.namelist() if not n.endswith("/")}
    for rel, meta in sorted(files.items()):
        rel_norm = rel.replace("\\", "/")
        if rel_norm not in names:
            errors.append(f"manifest file missing from zip: {rel_norm}")
            continue
        if not isinstance(meta, dict):
            continue
        expected = meta.get("sha256")
        if not isinstance(expected, str):
            continue
        with archive.open(rel_norm) as handle:
            actual = _sha256_bytes(handle.read())
        if actual != expected:
            errors.append(f"content hash mismatch for {rel_norm}")
    return errors


def _dataset_metadata(
    *,
    owner: str,
    slug: str,
    title: str,
    public: bool,
    description: str | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "title": title,
        "id": f"{owner}/{slug}",
        "licenses": [{"name": "CC0-1.0"}],
        "isPrivate": not public,
    }
    if description:
        doc["subtitle"] = description
    return doc


def _write_dataset_metadata(path: Path, meta: dict[str, Any]) -> None:
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _kaggle_commands(out_dir: Path, *, version_message: str) -> dict[str, str]:
    out = out_dir.resolve()
    return {
        "create": f"kaggle datasets create -p {out}",
        "version": f'kaggle datasets version -p {out} -m "{version_message}"',
    }


def stage_bundle(
    *,
    bundle_zip: Path,
    manifest_path: Path,
    out_dir: Path,
    owner: str,
    slug: str,
    title: str,
    public: bool,
) -> dict[str, Any]:
    bundle_zip = bundle_zip.resolve()
    manifest_path = manifest_path.resolve()
    out_dir = out_dir.resolve()

    if not bundle_zip.is_file():
        raise FileNotFoundError(f"Bundle ZIP not found: {bundle_zip}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = _load_json(manifest_path)
    zip_sha = _sha256_file(bundle_zip)
    expected_zip = manifest.get(ZIP_MANIFEST_KEY)
    expected_bundle = manifest.get("bundle_sha256")
    if expected_zip is not None:
        if not isinstance(expected_zip, str) or not re.fullmatch(r"[a-f0-9]{64}", expected_zip):
            raise ValueError(f"Manifest missing valid {ZIP_MANIFEST_KEY}")
        if zip_sha != expected_zip:
            raise ValueError(
                f"submission.zip SHA-256 mismatch: expected {expected_zip}, got {zip_sha}"
            )
    elif isinstance(expected_bundle, str) and re.fullmatch(r"[a-f0-9]{64}", expected_bundle):
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError("Manifest with bundle_sha256 must include non-empty files mapping")
        canonical = (json.dumps(files, indent=2, sort_keys=True) + "\n").encode("utf-8")
        actual_bundle = _sha256_bytes(canonical)
        if actual_bundle != expected_bundle:
            raise ValueError(
                f"bundle_sha256 mismatch: expected {expected_bundle}, got {actual_bundle}"
            )
    else:
        raise ValueError(f"Manifest missing valid {ZIP_MANIFEST_KEY} or bundle_sha256")

    report: dict[str, Any] = {
        "command": "stage-bundle",
        "status": "ok",
        "submission_zip_sha256": zip_sha,
        "manifest_path": str(manifest_path),
        "bundle_zip": str(bundle_zip),
        "out_dir": str(out_dir),
        "dataset_id": f"{owner}/{slug}",
        "is_private": not public,
        "violations": [],
        "file_checks": [],
    }

    try:
        with zipfile.ZipFile(bundle_zip, "r") as archive:
            report["violations"] = _scan_zip_forbidden(archive)
            if report["violations"]:
                raise ValueError("ZIP contains forbidden files")
            report["file_checks"] = _verify_zip_against_manifest(archive, manifest)
            if report["file_checks"]:
                raise ValueError("ZIP contents disagree with manifest file fingerprints")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid or corrupt ZIP: {bundle_zip}") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    dest_zip = out_dir / STAGED_ZIP_NAME
    dest_manifest = out_dir / MANIFEST_NAME
    shutil.copy2(bundle_zip, dest_zip)
    shutil.copy2(manifest_path, dest_manifest)

    meta = _dataset_metadata(owner=owner, slug=slug, title=title, public=public)
    meta_path = out_dir / "dataset-metadata.json"
    _write_dataset_metadata(meta_path, meta)

    report["staged_files"] = [STAGED_ZIP_NAME, MANIFEST_NAME, "dataset-metadata.json"]
    report["dataset_metadata"] = meta
    report["kaggle"] = _kaggle_commands(out_dir, version_message=f"Update {slug}")
    return report


def _count_tar_members(archive: tarfile.TarFile) -> dict[str, Any]:
    requests = 0
    calibration = 0
    requests_records = 0
    calibration_records = 0
    png = 0
    members: list[str] = []

    for member in archive.getmembers():
        if not member.isfile():
            continue
        name = member.name.replace("\\", "/")
        members.append(name)
        base = PurePosixPath(name).name.lower()
        lower = name.lower()
        extracted = archive.extractfile(member)
        if extracted is None:
            raise ValueError(f"Unable to read tar member: {member.name}")
        is_jsonl = base.endswith(".jsonl")
        if is_jsonl:
            data = extracted.read()
            line_count = sum(1 for ln in data.splitlines() if ln.strip())
            if "calibration" in base:
                calibration += 1
                calibration_records += line_count
            elif "requests" in base:
                requests += 1
                requests_records += line_count
        else:
            while extracted.read(1024 * 1024):
                pass
        if lower.endswith(".png"):
            png += 1

    return {
        "member_count": len(members),
        "requests_jsonl_count": requests,
        "requests_record_count": requests_records,
        "calibration_requests_jsonl_count": calibration,
        "calibration_record_count": calibration_records,
        "png_count": png,
    }


def stage_corpus(
    *,
    corpus_tar: Path,
    out_dir: Path,
    owner: str,
    slug: str,
    title: str,
    public: bool,
) -> dict[str, Any]:
    corpus_tar = corpus_tar.resolve()
    out_dir = out_dir.resolve()

    if not corpus_tar.is_file():
        raise FileNotFoundError(f"Corpus archive not found: {corpus_tar}")

    corpus_sha = _sha256_file(corpus_tar)
    report: dict[str, Any] = {
        "command": "stage-corpus",
        "status": "ok",
        "corpus_sha256": corpus_sha,
        "corpus_tar": str(corpus_tar),
        "out_dir": str(out_dir),
        "dataset_id": f"{owner}/{slug}",
        "is_private": not public,
    }

    try:
        with tarfile.open(corpus_tar, "r:gz") as archive:
            stats = _count_tar_members(archive)
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise ValueError(f"Corrupt or unreadable corpus tar.gz: {corpus_tar}") from exc

    report.update(stats)

    corpus_manifest = {
        "format": "ggc_vlm_corpus_manifest_v1",
        "corpus_sha256": corpus_sha,
        "archive_name": STAGED_CORPUS_NAME,
        **stats,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    dest_tar = out_dir / STAGED_CORPUS_NAME
    shutil.copy2(corpus_tar, dest_tar)

    manifest_path = out_dir / CORPUS_MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(corpus_manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    meta = _dataset_metadata(owner=owner, slug=slug, title=title, public=public)
    meta_path = out_dir / "dataset-metadata.json"
    _write_dataset_metadata(meta_path, meta)

    report["corpus_manifest"] = corpus_manifest
    report["staged_files"] = [STAGED_CORPUS_NAME, CORPUS_MANIFEST_NAME, "dataset-metadata.json"]
    report["dataset_metadata"] = meta
    report["kaggle"] = _kaggle_commands(out_dir, version_message=f"Update {slug}")
    return report


def _emit(report: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
        return
    print(f"[{report.get('command')}] status={report.get('status')}")
    print(f"  dataset: {report.get('dataset_id')} (private={report.get('is_private')})")
    print(f"  out_dir: {report.get('out_dir')}")
    kaggle = report.get("kaggle") or {}
    if kaggle.get("create"):
        print(f"  run: {kaggle['create']}")
    if kaggle.get("version"):
        print(f"  run: {kaggle['version']}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report")
    sub = parser.add_subparsers(dest="command", required=True)

    bundle = sub.add_parser("stage-bundle", help="Stage submission.zip for Kaggle dataset upload")
    bundle.add_argument("--bundle-zip", type=Path, required=True)
    bundle.add_argument("--manifest", type=Path, required=True)
    bundle.add_argument("--out-dir", type=Path, required=True)
    bundle.add_argument("--owner", default="xde10")
    bundle.add_argument("--slug", required=True)
    bundle.add_argument("--title", required=True)
    bundle.add_argument("--public", action="store_true", help="Create a public dataset (default: private)")
    bundle.add_argument("--json", action="store_true", help=argparse.SUPPRESS)

    corpus = sub.add_parser("stage-corpus", help="Stage VLM corpus tar.gz for Kaggle dataset upload")
    corpus.add_argument("--corpus-tar", type=Path, required=True)
    corpus.add_argument("--out-dir", type=Path, required=True)
    corpus.add_argument("--owner", default="xde10")
    corpus.add_argument("--slug", required=True)
    corpus.add_argument("--title", required=True)
    corpus.add_argument("--public", action="store_true")
    corpus.add_argument("--json", action="store_true", help=argparse.SUPPRESS)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    as_json = bool(getattr(args, "json", False))
    try:
        if args.command == "stage-bundle":
            report = stage_bundle(
                bundle_zip=args.bundle_zip,
                manifest_path=args.manifest,
                out_dir=args.out_dir,
                owner=args.owner,
                slug=args.slug,
                title=args.title,
                public=args.public,
            )
        elif args.command == "stage-corpus":
            report = stage_corpus(
                corpus_tar=args.corpus_tar,
                out_dir=args.out_dir,
                owner=args.owner,
                slug=args.slug,
                title=args.title,
                public=args.public,
            )
        else:
            raise ValueError(f"Unknown command: {args.command}")
    except (FileNotFoundError, ValueError) as exc:
        if as_json:
            print(json.dumps({"status": "error", "error": str(exc), "command": args.command}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    _emit(report, as_json=as_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())