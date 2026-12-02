"""Export real lockstep observation snapshots for the multimodal compiler benchmark."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from PIL import Image, ImageStat, UnidentifiedImageError

from ..game_compiler.contracts import CompileRequest
from ..telemetry_json import dumps as report_json_dumps

DATASET_VERSION = "ggc_multimodal_v2"
FORMAL_MANIFEST = "compile_requests_v2_multimodal.jsonl"
CALIBRATION_MANIFEST = "compile_requests_v2_calibration_11.jsonl"
CATEGORIES = (
    "menu_ambiguity", "dialog_modal", "static_board", "continuous_action", "low_contrast_icon_only",
)
_PHASES = {"loading", "menu", "playing", "gameover"}
_ICON_BRIEF = re.compile(r"\b(?:icon|glyph|symbol)[\s-]only\b|\b(?:no text|without text|unlettered)\b", re.I)


def _wire(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _wire(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_wire(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_wire(item) for item in sorted(value)]
    return value


def _crops_valid(boxes: tuple) -> bool:
    return len(boxes) == 2 and boxes[0] != boxes[1] and all(
        isinstance(box, (tuple, list)) and len(box) == 4
        and all(type(n) in (int, float) and math.isfinite(n) for n in box)
        and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1
        for box in boxes
    )


def _category_hint(request: CompileRequest) -> tuple[str, str]:
    if any(witness.get("reason") == "modal_ambiguity" for witness in request.crop_witnesses):
        return "dialog_modal", "scored_modal_crop"
    if request.category in CATEGORIES:
        return request.category, "frame_view"
    return "", ""


@dataclass(frozen=True)
class CorpusCapture:
    """A process-transferable record of one current observation and its builder evidence."""

    game_id: str
    family: str
    seed: int
    mode: str
    source_phase: str | None
    category_hint: str
    category_basis: str
    source_sha256: str
    image_jpeg: bytes
    request_json: str


class CorpusCollector:
    """Store bounded, category-aware candidates without decoding or writing in the play loop."""

    def __init__(self, game_id: str, family: str, seed: int, mode: str, max_candidates: int = 120):
        if type(max_candidates) is not int or max_candidates < 1:
            raise ValueError("max_candidates must be a positive integer")
        self.game_id = game_id
        self.family = family
        self.seed = seed
        self.mode = mode
        self.max_candidates = max_candidates
        self._captures: dict[str, CorpusCapture] = {}
        self._by_category: Counter[str] = Counter()

    @property
    def captures(self) -> tuple[CorpusCapture, ...]:
        return tuple(self._captures.values())

    def add(self, request: CompileRequest, *, source_phase: str | None = None) -> bool:
        stamp = request.stamp
        image = request.image_jpeg
        if not image or not _crops_valid(request.crop_boxes) or any(
            type(n) is not int or n < 0 for n in (stamp.episode_epoch, stamp.scene_epoch, stamp.frame)
        ):
            return False
        if len(request.viewport) != 2 or any(type(n) is not int or n < 1 for n in request.viewport):
            return False
        category, basis = _category_hint(request)
        if not category:
            return False
        if source_phase is not None and source_phase not in _PHASES:
            raise ValueError(f"Unknown source phase: {source_phase!r}")
        image_digest = hashlib.sha256(image).hexdigest()
        if image_digest in self._captures:
            return False

        # Retain some observations from a later, less-sampled category even if
        # the earlier part of the episode filled the buffer with menu shots.
        victim = None
        if len(self._captures) >= self.max_candidates:
            most = max(self._by_category.values())
            victim = max(
                (old for old in self._captures.values() if
                 self._by_category[old.category_hint] == most
                 and (self._by_category[category] < most or category == old.category_hint)),
                key=lambda old: old.source_sha256,
            )
            if victim.category_hint == category and image_digest >= victim.source_sha256:
                return False

        payload = {
            "builder_request_id": request.request_id,
            "schema_version": request.schema_version,
            "stamp": {"episode_epoch": stamp.episode_epoch, "scene_epoch": stamp.scene_epoch, "frame": stamp.frame},
            "brief_description": request.brief_description,
            "brief_controls": request.brief_controls,
            "viewport": request.viewport,
            "facts": request.facts,
            "targets": request.targets,
            "recent_progress": request.recent_progress,
            "allowed_skills": request.allowed_skills,
            "capabilities": request.capabilities,
            "scene_hash": request.scene_hash,
            "ledger": request.ledger,
            "crop_boxes": request.crop_boxes,
            "crop_witnesses": request.crop_witnesses,
            "source_timestamp_s": request.source_timestamp_s,
            "crop_compute_ms": request.crop_compute_ms,
        }
        snapshot = report_json_dumps(_wire(payload), ensure_ascii=False, separators=(",", ":"))
        capture = CorpusCapture(self.game_id, self.family, self.seed, self.mode, source_phase,
                                category, basis, image_digest, image, snapshot)
        if victim is not None:
            del self._captures[victim.source_sha256]
            self._by_category[victim.category_hint] -= 1
        self._captures[image_digest] = capture
        self._by_category[category] += 1
        return True


@dataclass(frozen=True)
class _Prepared:
    capture: CorpusCapture
    payload: dict[str, Any]
    pixel_sha256: str
    category: str
    basis: str
    luminosity_span: int


def _inspect(capture: CorpusCapture) -> _Prepared | None:
    payload = json.loads(capture.request_json)
    try:
        with Image.open(io.BytesIO(capture.image_jpeg)) as image:
            if image.format != "JPEG" or list(image.size) != payload["viewport"]:
                return None
            rgb = image.convert("RGB")
    except (UnidentifiedImageError, OSError):
        return None
    pixels = hashlib.sha256()
    pixels.update(f"{rgb.width}x{rgb.height}:".encode("ascii"))
    pixels.update(rgb.tobytes())
    luma = rgb.convert("L").resize((64, 64), Image.Resampling.BOX)
    cumulative = 0
    low = high = 0
    for level, count in enumerate(luma.histogram()):
        cumulative += count
        if cumulative < 4096 * .05:
            low = level + 1
        if cumulative >= 4096 * .95:
            high = level
            break
    span = high - low
    category, basis = capture.category_hint, capture.category_basis
    variation = ImageStat.Stat(luma).stddev[0]
    if variation < .5:
        return None
    if category != "dialog_modal" and variation >= 1.5:
        short_text_or_icons = bool(_ICON_BRIEF.search(
            f"{payload['brief_description']} {payload['brief_controls']}"
        )) and not any(str(target.get("kind", "")).startswith("ocr_") for target in payload["targets"])
        if short_text_or_icons:
            category, basis = "low_contrast_icon_only", "icon_only_brief_and_no_ocr_targets"
        elif 5 <= span <= 44:
            category, basis = "low_contrast_icon_only", "measured_luma_span"
    return _Prepared(capture, payload, pixels.hexdigest(), category, basis, span)


def _capture_key(candidate: _Prepared) -> tuple:
    cap, stamp = candidate.capture, candidate.payload["stamp"]
    return (cap.family, cap.game_id, cap.seed, cap.mode, stamp["episode_epoch"],
            stamp["scene_epoch"], stamp["frame"], cap.source_sha256)


def _balanced(candidates: Iterable[_Prepared]) -> Iterable[_Prepared]:
    groups: dict[str, dict[tuple[str, str], deque[_Prepared]]] = defaultdict(lambda: defaultdict(deque))
    for candidate in sorted(candidates, key=_capture_key):
        groups[candidate.category][(candidate.capture.family, candidate.capture.game_id)].append(candidate)
    families: Counter[str] = Counter()
    games: Counter[tuple[str, str]] = Counter()
    while groups:
        for category in CATEGORIES:
            if category not in groups:
                continue
            group = groups[category]
            key = min(group, key=lambda item: (families[item[0]], games[item], item))
            selected = group[key].popleft()
            families[key[0]] += 1
            games[key] += 1
            if not group[key]:
                del group[key]
            if not group:
                del groups[category]
            yield selected


def _atomic_write(path: Path, content: bytes) -> None:
    with tempfile.NamedTemporaryFile(prefix="ggc-corpus-", suffix=".tmp", dir=path.parent, delete=False) as file:
        scratch = Path(file.name)
        try:
            file.write(content)
        except BaseException:
            file.close()
            scratch.unlink(missing_ok=True)
            raise
    try:
        os.replace(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)


def _emit(candidate: _Prepared, out_dir: Path) -> dict[str, Any]:
    cap = candidate.capture
    with Image.open(io.BytesIO(cap.image_jpeg)) as jpg, io.BytesIO() as buffer:
        jpg.convert("RGB").save(buffer, "PNG", compress_level=4)
        png = buffer.getvalue()
    relative = Path("images") / f"{candidate.pixel_sha256}.png"
    _atomic_write(out_dir / relative, png)
    stamp = candidate.payload["stamp"]
    source_name = (
        f"memory://wild_js13k/{quote(cap.game_id, safe='')}/{cap.seed}/{quote(cap.mode, safe='')}/"
        f"{stamp['episode_epoch']}-{stamp['scene_epoch']}-{stamp['frame']}-{cap.source_sha256}.jpg"
    )
    return {
        **candidate.payload,
        "dataset_version": DATASET_VERSION,
        "request_id": f"wild_{candidate.pixel_sha256}",
        "category": candidate.category,
        "image_path": relative.as_posix(),
        "image_sha256": hashlib.sha256(png).hexdigest(),
        "image_size": candidate.payload["viewport"],
        "capture": {
            "source_game_id": cap.game_id,
            "source_game_family": cap.family,
            "source_mode": cap.mode,
            "source_seed": cap.seed,
            "source_mutate": None,
            "source_phase": cap.source_phase,
            "source_frame": stamp["frame"],
            "source_file": source_name,
            "source_sha256": cap.source_sha256,
            "pixel_sha256": candidate.pixel_sha256,
            "stamp_kind": "live",
            "category_basis": candidate.basis,
            "luma_p95_minus_p05": candidate.luminosity_span,
        },
    }


def _manifest(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    body = "".join(report_json_dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    _atomic_write(path, body.encode("utf-8"))


def export_corpus(
    captures: Iterable[CorpusCapture], out_dir: str | Path, *, limit: int = 300, workers: int = 4,
) -> dict[str, Any]:
    """Deduplicate observation pixels, balance explicit categories and write real visual inputs."""
    if type(limit) is not int or limit < 1 or type(workers) is not int or workers < 1:
        raise ValueError("limit and workers must be positive integers")
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    captures = list(captures)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        prepared = [candidate for candidate in pool.map(_inspect, captures) if candidate is not None]
        distinct: dict[str, _Prepared] = {}
        available = Counter(candidate.category for candidate in prepared)
        # Prefer the rarer evidence first for duplicate pixels, followed by
        # directly observed phases and stable source ordering.
        for candidate in sorted(prepared, key=lambda row: (
            available[row.category], row.capture.source_phase is None, _capture_key(row),
        )):
            distinct.setdefault(candidate.pixel_sha256, candidate)
        selected = list(_balanced(distinct.values()))
        formal = list(pool.map(lambda item: _emit(item, out_dir), selected[:limit]))
        calibration = (
            list(pool.map(lambda item: _emit(item, out_dir), selected[limit:limit + 11]))
            if len(selected) >= limit + 11 else []
        )

    manifest = out_dir / FORMAL_MANIFEST
    calibration_path = out_dir / CALIBRATION_MANIFEST
    if calibration:
        for idx, row in enumerate(calibration):
            row["calibration_stage"] = "cold" if idx == 0 else "warmup"
        _manifest(calibration_path, calibration)
    _manifest(manifest, formal)
    if not calibration:
        calibration_path.unlink(missing_ok=True)
    coverage = Counter(row["category"] for row in formal)
    families = Counter(row["capture"]["source_game_family"] for row in formal)
    return {
        "manifest": str(manifest),
        "calibration_manifest": str(calibration_path) if calibration else None,
        "written": len(formal),
        "target_met": len(formal) >= limit,
        "offered": len(captures),
        "invalid_image": len(captures) - len(prepared),
        "unique_images": len(selected),
        "duplicates": len(prepared) - len(selected),
        "categories": dict(sorted(coverage.items())),
        "families": dict(sorted(families.items())),
        "missing_categories": [category for category in CATEGORIES if category not in coverage],
    }
