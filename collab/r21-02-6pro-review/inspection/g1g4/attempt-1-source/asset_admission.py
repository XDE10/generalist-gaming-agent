"""Fail-closed metadata/path admission. This module never reads asset contents.

An explicit approval record and a resolved path are both required. Hash strings
are checked for shape here; verifying bytes must happen ONLY after admission.
Archive members are inspected through names/modes, never extracted here.
"""
from __future__ import annotations

import re
import stat
import unicodedata
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

SEALED = re.compile(
    r"(?:^|[^a-z0-9])s(?:24|25|26|27|28|29|30)(?:$|[^0-9])"
    r"|forge_holdout_blindspot|wild_holdout_primary|replicated_holdout"
    r"|(?:^|[^a-z0-9])pulse(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
HASH = re.compile(r"[0-9a-f]{64}\Z")


class AdmissionError(ValueError):
    pass


def reject_sealed(*identities: str) -> None:
    for value in identities:
        text = unicodedata.normalize("NFKC", str(value)).replace("\\", "/")
        # Source URIs can carry escaped identities. Repeated encoding is not a
        # way to give a forbidden origin a different admission identity.
        for _ in range(4):
            decoded = unquote(text)
            if decoded == text:
                break
            text = unicodedata.normalize("NFKC", decoded).replace("\\", "/")
        if unquote(text) != text:
            raise AdmissionError("ambiguous repeated encoding in identity/path")
        if SEALED.search(text):
            raise AdmissionError("sealed identity/path")


def _check_metadata(value, depth: int = 0) -> None:
    """Check nested origin/cache metadata too; scalar whitelist flags are not proof."""
    if depth > 16:
        raise AdmissionError("metadata nesting exceeds admission limit")
    if isinstance(value, str):
        reject_sealed(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise AdmissionError("metadata keys must be strings")
            reject_sealed(key)
            _check_metadata(item, depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_metadata(item, depth + 1)
    elif value is not None and not isinstance(value, (bool, int, float)):
        raise AdmissionError("metadata must contain JSON-compatible values")


_WINDOWS_RESERVED = re.compile(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?\Z", re.IGNORECASE)


def _relative_path(text: str, *, directory: bool = False) -> tuple[PurePosixPath, str]:
    if not isinstance(text, str) or not text:
        raise AdmissionError("path must be a nonempty string")
    normalized = text.replace("\\", "/")
    body = normalized[:-1] if directory and normalized.endswith("/") else normalized
    p = PurePosixPath(body)
    if (not body or not p.parts or p.is_absolute() or ".." in p.parts or ":" in body
            or p.as_posix() != body or any(c in body for c in "*?[]")
            or any(ord(c) < 32 or ord(c) == 127 for c in body)):
        raise AdmissionError("path must be normalized, relative, and free of globs/control characters")
    if any(part.endswith((".", " ")) or _WINDOWS_RESERVED.fullmatch(part) for part in p.parts):
        raise AdmissionError("path has a platform-dependent alias")
    return p, body + ("/" if directory else "")


def admit(record: dict, approved: dict[str, dict], root: Path) -> Path:
    """Return an allowed regular file path without opening it.

    approved maps canonical asset_id to an independently supplied approval
    record. Copying a record's own `approved` flag is intentionally insufficient.
    `source`, `relative_path`, `sha256`, and `approval_ref` must all agree.
    """
    if not isinstance(record, dict):
        raise AdmissionError("record must be an object")
    ident = record.get("asset_id")
    fields = ("asset_id", "source", "relative_path", "sha256", "approval_ref", "mechanism")
    if not all(isinstance(record.get(k), str) and record[k] for k in fields):
        raise AdmissionError("missing identity/source/path/hash/approval")
    _check_metadata(record)
    if not isinstance(approved, dict) or ident not in approved:
        raise AdmissionError("identity absent from explicit approval list")
    approval = approved[ident]
    if not isinstance(approval, dict):
        raise AdmissionError("approval record must be an object")
    _check_metadata(approval)
    if any(record[k] != approval.get(k) for k in fields):
        raise AdmissionError("approval record does not bind this exact asset")
    if not HASH.fullmatch(record["sha256"]):
        raise AdmissionError("sha256 must be 64 lowercase hexadecimal digits")
    mechanism = re.sub(r"[-_\s]+", "", unicodedata.normalize("NFKC", record["mechanism"]).lower())
    if mechanism == "match3" and record["source"] != "synthetic_batch2:S37_prism_match3":
        raise AdmissionError("match3 source is not the explicitly admitted S37 source")
    rel, _ = _relative_path(record["relative_path"])
    base = Path(root).resolve(strict=True)
    candidate = base.joinpath(*rel.parts)
    resolved = candidate.resolve(strict=True)
    reject_sealed(str(candidate), str(resolved))
    if not resolved.is_relative_to(base):
        raise AdmissionError("resolved path escapes approved root")
    # Disallow aliases entirely: symlinks can target a different file after the
    # check and before a caller opens it. Hard links also need an explicit origin.
    cur = base
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise AdmissionError("symlink in asset path")
    meta = resolved.stat()
    if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
        raise AdmissionError("asset must be a regular unaliased file")
    return resolved


def admit_archive_inventory(members: list[dict], allowed_names: set[str]) -> None:
    """Validate ZIP central-directory metadata before any member is read."""
    if not isinstance(members, list) or not isinstance(allowed_names, set):
        raise AdmissionError("archive inventory must be a list with an explicit allowed-name set")
    for allowed in allowed_names:
        if not isinstance(allowed, str):
            raise AdmissionError("allowed archive names must be strings")
        reject_sealed(allowed)
        _, canonical = _relative_path(allowed, directory=allowed.endswith("/"))
        if canonical != allowed:
            raise AdmissionError("archive manifest names must use canonical POSIX paths")
    seen, targets = set(), set()
    for m in members:
        if not isinstance(m, dict) or not isinstance(m.get("name"), str):
            raise AdmissionError("archive member must have a string name")
        _check_metadata(m)
        raw_name = m["name"]
        is_dir = raw_name.endswith("/")
        p, name = _relative_path(raw_name, directory=is_dir)
        if name != raw_name:
            raise AdmissionError("archive member must use canonical POSIX path separators")
        target = unicodedata.normalize("NFKC", p.as_posix()).casefold()
        if name in seen or target in targets:
            raise AdmissionError("duplicate archive member")
        if name not in allowed_names:
            raise AdmissionError("archive member absent from explicit manifest")
        mode = m.get("mode", 0)
        if isinstance(mode, bool) or not isinstance(mode, int) or mode < 0:
            raise AdmissionError("invalid archive mode")
        kind = stat.S_IFMT(mode)
        if kind not in {0, stat.S_IFREG, stat.S_IFDIR}:
            raise AdmissionError("archive symlink or special file")
        if (kind == stat.S_IFDIR and not is_dir) or (kind == stat.S_IFREG and is_dir):
            raise AdmissionError("archive member type/name mismatch")
        flags = m.get("flag_bits", 0)
        if isinstance(flags, bool) or not isinstance(flags, int) or flags < 0:
            raise AdmissionError("invalid archive flags")
        if flags & 1:
            raise AdmissionError("encrypted archive member")
        if not is_dir and p.suffix.lower() in {".zip", ".tar", ".gz", ".bz2", ".xz", ".7z"}:
            raise AdmissionError("nested archive requires its own admission review")
        seen.add(name)
        targets.add(target)
    if seen != allowed_names:
        raise AdmissionError("manifest member missing")
