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
from dataclasses import dataclass, replace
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
WILD_POOL = "wild_js13k"
FORGE_MODAL_POOL = "forge_modal_augment"
DIALOGUE_MODAL = "dialogue_modal"
_EXPORT_CATEGORIES = (*CATEGORIES, DIALOGUE_MODAL)
_PHASES = {"loading", "menu", "playing", "gameover"}
_ICON_BRIEF = re.compile(
    r"\b(?:icon|glyph|symbol)[\s-]only\b|\b(?:no text|no written words|without text|unlettered)\b", re.I,
)
_MODAL_BRIEF = re.compile(
    r"\b(?:cards?|choices?|choose|pick|dialog(?:ue)?|shop|upgrades?|pages?|scroll|wheel|options?)\b", re.I,
)
_CHOICE = re.compile(r"\b(?:choose|select|pick|draft)\s+(?:one|a|an|your|\d+|from)\b", re.I)
_SHOP = re.compile(r"\b(?:scroll|wheel|below the fold|shop|buy|purchase|upgrades|owned)\b", re.I)
_HAND = re.compile(r"\b(?:end turn|draw|discard|energy|mana|hand)\b", re.I)
_FORGE_MODAL_REASONS = frozenset({
    "multi_page_dialogue", "choice_panel", "card_hand", "shop_panel", "scored_modal_crop", "icon_navigation",
})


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


def _icon_group(image: Any) -> tuple[float, float, float, float] | None:
    """Find compact, aligned foreground symbols on menus without relying on their palette."""
    import cv2
    import numpy as np

    if image is None or getattr(image, "ndim", 0) != 3 or not image.size:
        return None
    width, height = 192, 144
    gray = cv2.cvtColor(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 36, 90)
    _, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(edges, np.ones((2, 2), np.uint8)))
    symbols = [tuple(int(v) for v in row[:4]) for row in stats[1:]
               if 3 <= row[2] <= .15 * width and 4 <= row[3] <= .18 * height
               and row[4] >= 8 and .12 * height <= row[1] <= .84 * height]
    for _, y, _, h in symbols[:28]:
        band = [part for part in symbols if abs(part[1] + part[3] / 2 - y - h / 2) <= 4]
        if len(band) >= 3:
            x0, x1 = min(x for x, _, _, _ in band), max(x + w for x, _, w, _ in band)
            if x1 - x0 >= .12 * width:
                return x0 / width, min(y for _, y, _, _ in band) / height, x1 / width, max(
                    y + h for _, y, _, h in band) / height
    return None


def classify_forge_modal(
    request: CompileRequest, *, source_phase: str | None, boxes: Iterable[Any], image: Any = None,
) -> tuple[str, tuple[float, float, float, float]] | None:
    """Classify observed Forge UI and return the source region for a semantic crop."""
    from ..ui_bootstrap import _DIALOGUE_PAGE, _dialogue_controls

    if source_phase not in {"menu", "playing", "gameover"}:
        return None
    text = [box for box in list(boxes)[:64] if .65 <= box.conf <= 1
            and .02 <= box.cx <= .98 and .02 <= box.cy <= .98 and 0 < box.w <= 1 and 0 < box.h <= 1]
    labels = [box.text for box in text]
    scored = next((witness["box"] for witness in request.crop_witnesses
                   if witness.get("reason") == "modal_ambiguity" and "box" in witness), None)
    dialogue, button = _dialogue_controls(text)
    choice = [box for box in text if _CHOICE.search(box.text)]
    hand = [box for box in text if _HAND.search(box.text)]
    shop = [box for box in text if _SHOP.search(box.text)]
    if source_phase != "gameover" and dialogue and button is not None and (
        any(_DIALOGUE_PAGE.search(label) for label in labels)
        or sum(len(label.split()) >= 5 for label in labels) >= 2
    ):
        mechanism, region = "multi_page_dialogue", text
    elif source_phase != "gameover" and choice and len(text) >= 4:
        mechanism, region = "choice_panel", text
    elif source_phase == "playing" and len(hand) >= 3 and any(
        re.search(r"\bend turn\b", box.text, re.I) for box in hand
    ):
        mechanism, region = "card_hand", hand
    elif source_phase == "playing" and len(shop) >= 2 and len(text) >= 5:
        mechanism, region = "shop_panel", shop
    elif scored is not None and source_phase != "gameover":
        return "scored_modal_crop", tuple(scored)
    elif source_phase in {"menu", "gameover"} and not text and _ICON_BRIEF.search(
        f"{request.brief_description} {request.brief_controls}"
    ):
        icons = _icon_group(image)
        return ("icon_navigation", icons) if icons is not None else None
    else:
        return None
    # Give the model both the choices and their shared context. An independent
    # overview-detail crop is retained by the caller.
    return mechanism, (
        max(0., min(box.cx - box.w / 2 for box in region) - .045),
        max(0., min(box.cy - box.h / 2 for box in region) - .06),
        min(1., max(box.cx + box.w / 2 for box in region) + .045),
        min(1., max(box.cy + box.h / 2 for box in region) + .06),
    )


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
    source_pool: str = WILD_POOL
    source_forge_catalog: str | None = None
    source_mutate: bool | None = None


class CorpusCollector:
    """Store bounded, category-aware candidates without decoding or writing in the play loop."""

    def __init__(
        self, game_id: str, family: str, seed: int, mode: str, max_candidates: int = 120,
        *, source_pool: str = WILD_POOL, source_catalog: str | None = None, mutate: bool | None = None,
    ):
        if type(max_candidates) is not int or max_candidates < 1:
            raise ValueError("max_candidates must be a positive integer")
        if source_pool == FORGE_MODAL_POOL:
            if source_catalog not in {"main", "blindspot"} or type(mutate) is not bool:
                raise ValueError("Forge captures must specify a catalog and variant")
        elif source_pool != WILD_POOL or source_catalog is not None or mutate is not None:
            raise ValueError("Wild and Forge capture provenance must stay separate")
        self.game_id = game_id
        self.family = family
        self.seed = seed
        self.mode = mode
        self.max_candidates = max_candidates
        self.source_pool = source_pool
        self.source_catalog = source_catalog
        self.mutate = mutate
        self._captures: dict[str, CorpusCapture] = {}
        self._by_category: Counter[str] = Counter()

    @property
    def captures(self) -> tuple[CorpusCapture, ...]:
        return tuple(self._captures.values())

    def add_forge_modal(self, request: CompileRequest, *, source_phase: str, boxes: Iterable[Any], image: Any) -> bool:
        if self.source_pool != FORGE_MODAL_POOL:
            raise ValueError("Forge modal samples require the Forge source pool")
        classified = classify_forge_modal(request, source_phase=source_phase, boxes=boxes, image=image)
        if classified is None or not _crops_valid(request.crop_boxes):
            return False
        from ..game_compiler.frame_view import _bounded_box, _iou

        mechanism, region = classified
        modal = _bounded_box(region, request.viewport) if mechanism != "scored_modal_crop" else region
        detail_index = min(range(2), key=lambda index: _iou(modal, request.crop_boxes[index]))
        detail = request.crop_boxes[detail_index]
        if modal == detail:
            return False
        detail_witness = next((witness for witness in request.crop_witnesses if witness.get("box") == detail), {})
        return self.add(replace(
            request, category=DIALOGUE_MODAL, crop_boxes=(modal, detail),
            crop_witnesses=({"box": modal, "reason": mechanism}, detail_witness),
        ), source_phase=source_phase)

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
        if self.source_pool == FORGE_MODAL_POOL:
            basis = next((witness["reason"] for witness in request.crop_witnesses
                          if witness.get("reason") in _FORGE_MODAL_REASONS), basis)
            if basis not in _FORGE_MODAL_REASONS or source_phase not in {"menu", "playing", "gameover"}:
                return False
            category = DIALOGUE_MODAL
        bucket = basis if self.source_pool == FORGE_MODAL_POOL else category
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
            def old_bucket(capture):
                return capture.category_basis if self.source_pool == FORGE_MODAL_POOL else capture.category_hint

            victim = max(
                (old for old in self._captures.values() if
                 self._by_category[old_bucket(old)] == most
                 and (self._by_category[bucket] < most or bucket == old_bucket(old))),
                key=lambda old: old.source_sha256,
            )
            if old_bucket(victim) == bucket and image_digest >= victim.source_sha256:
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
            "evidence": request.evidence,
            "crop_boxes": request.crop_boxes,
            "crop_witnesses": request.crop_witnesses,
            "source_timestamp_s": request.source_timestamp_s,
            "crop_compute_ms": request.crop_compute_ms,
        }
        snapshot = report_json_dumps(_wire(payload), ensure_ascii=False, separators=(",", ":"))
        capture = CorpusCapture(self.game_id, self.family, self.seed, self.mode, source_phase,
                                category, basis, image_digest, image, snapshot,
                                self.source_pool, self.source_catalog, self.mutate)
        if victim is not None:
            del self._captures[victim.source_sha256]
            self._by_category[old_bucket(victim)] -= 1
        self._captures[image_digest] = capture
        self._by_category[bucket] += 1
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
    if category not in {"dialog_modal", DIALOGUE_MODAL} and variation >= 1.5:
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
    return (cap.source_forge_catalog or "", cap.family, cap.game_id, cap.seed, cap.mode, bool(cap.source_mutate),
            stamp["episode_epoch"], stamp["scene_epoch"], stamp["frame"], cap.source_sha256)


def _balanced(candidates: Iterable[_Prepared]) -> Iterable[_Prepared]:
    groups: dict[str, dict[tuple[str, str], deque[_Prepared]]] = defaultdict(lambda: defaultdict(deque))
    for candidate in sorted(candidates, key=_capture_key):
        groups[candidate.category][(candidate.capture.family, candidate.capture.game_id)].append(candidate)
    families: Counter[str] = Counter()
    games: Counter[tuple[str, str]] = Counter()
    while groups:
        for category in _EXPORT_CATEGORIES:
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
    scope = (f"/{cap.source_forge_catalog}/mutate={int(cap.source_mutate)}"
             if cap.source_pool == FORGE_MODAL_POOL else "")
    source_name = (
        f"memory://{cap.source_pool}{scope}/{quote(cap.game_id, safe='')}/{cap.seed}/{quote(cap.mode, safe='')}/"
        f"{stamp['episode_epoch']}-{stamp['scene_epoch']}-{stamp['frame']}-{cap.source_sha256}.jpg"
    )
    return {
        **candidate.payload,
        "dataset_version": DATASET_VERSION,
        "request_id": f"{'forge_modal' if cap.source_pool == FORGE_MODAL_POOL else 'wild'}_{candidate.pixel_sha256}",
        "source_pool": cap.source_pool,
        "category": candidate.category,
        "image_path": relative.as_posix(),
        "image_sha256": hashlib.sha256(png).hexdigest(),
        "image_size": candidate.payload["viewport"],
        "capture": {
            "source_game_id": cap.game_id,
            "source_game_family": cap.family,
            "source_mode": cap.mode,
            "source_seed": cap.seed,
            "source_mutate": cap.source_mutate,
            **({"source_forge_catalog": cap.source_forge_catalog, "evaluation_only": True}
               if cap.source_pool == FORGE_MODAL_POOL else {}),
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
    pools = {capture.source_pool for capture in captures}
    if len(pools) > 1 or pools - {WILD_POOL, FORGE_MODAL_POOL}:
        raise ValueError("Export source pools independently, then merge the written manifests")
    forge_only = pools == {FORGE_MODAL_POOL}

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
            if not forge_only and len(selected) >= limit + 11 else []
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
        "missing_categories": [category for category in ((DIALOGUE_MODAL,) if forge_only else CATEGORIES)
                               if category not in coverage],
    }


def _read_export(root: Path, name: str, source_pool: str) -> list[dict[str, Any]]:
    rows = []
    with (root / name).open(encoding="utf-8") as manifest:
        for line in manifest:
            if not line.strip():
                continue
            row = json.loads(line)
            capture = row["capture"]
            pool = row.get("source_pool", WILD_POOL)
            if (row["dataset_version"] != DATASET_VERSION or pool != source_pool
                    or not capture["source_file"].startswith(f"memory://{source_pool}/")):
                raise ValueError(f"Unexpected source pool or dataset version in {root / name}")
            if source_pool == FORGE_MODAL_POOL and (
                row["category"] != DIALOGUE_MODAL or capture.get("evaluation_only") is not True
                or capture.get("source_forge_catalog") not in {"main", "blindspot"}
                or type(capture.get("source_mutate")) is not bool or capture.get("category_basis") not in _FORGE_MODAL_REASONS
            ):
                raise ValueError(f"Invalid Forge modal provenance in {root / name}")
            if not _crops_valid(tuple(row["crop_boxes"])):
                raise ValueError(f"Invalid crop geometry for {row['request_id']}")
            rows.append({**row, "source_pool": pool})
    return rows


def _check_export_image(entry: tuple[Path, dict]) -> tuple[Path, dict]:
    root, row = entry
    relative = Path(row["image_path"])
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root) or path.suffix != ".png":
        raise ValueError(f"Invalid screenshot path: {relative}")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Screenshot checksum mismatch: {path}")
    with Image.open(io.BytesIO(content)) as image:
        if image.format != "PNG" or list(image.size) != row["viewport"] or row["image_size"] != row["viewport"]:
            raise ValueError(f"Screenshot dimensions or format disagree with the observation: {path}")
        pixels = hashlib.sha256(f"{image.width}x{image.height}:".encode("ascii"))
        pixels.update(image.convert("RGB").tobytes())
    if pixels.hexdigest() != row["capture"]["pixel_sha256"]:
        raise ValueError(f"Screenshot pixel checksum mismatch: {path}")
    return path, {**row, "image_path": f"images/{row['image_sha256']}.png"}


def _identities(row: dict) -> tuple[str, ...]:
    capture = row["capture"]
    return row["request_id"], row["image_sha256"], capture["source_sha256"], capture["pixel_sha256"], capture["source_file"]


def _balanced_modal_rows(entries: Iterable[tuple[Path, dict]]) -> Iterable[tuple[Path, dict]]:
    groups: dict[tuple[str, str, str, str], deque[tuple[Path, dict]]] = defaultdict(deque)
    for entry in sorted(entries, key=lambda item: (
        item[1]["capture"]["source_seed"], item[1]["capture"]["source_frame"], item[1]["request_id"],
    )):
        capture = entry[1]["capture"]
        key = (capture["category_basis"], capture["source_forge_catalog"], capture["source_game_family"],
               capture["source_game_id"])
        groups[key].append(entry)
    # Rotate subtypes, catalogs and families before taking more frames from the
    # same game. Selection remains deterministic across worker/shard ordering.
    balance: Counter[tuple[str, ...]] = Counter()
    while groups:
        key = min(groups, key=lambda item: (*(balance[item[:end]] for end in range(1, 5)), item))
        yield groups[key].popleft()
        for end in range(1, 5):
            balance[key[:end]] += 1
        if not groups[key]:
            del groups[key]


def merge_modal_corpus(
    wild_dir: str | Path, forge_dirs: Iterable[str | Path], out_dir: str | Path, *,
    limit: int = 60, minimum: int = 40, workers: int = 4,
) -> dict[str, Any]:
    """Keep the frozen wild formal/calibration split and add an isolated Forge evaluation pool."""
    if any(type(n) is not int for n in (limit, minimum, workers)) or not 1 <= minimum <= limit or workers < 1:
        raise ValueError("Expected 1 <= minimum <= limit and a positive worker count")
    wild = Path(wild_dir).resolve()
    forge = tuple(dict.fromkeys(Path(directory).resolve() for directory in forge_dirs))
    output = Path(out_dir).resolve()
    if not forge or wild in forge or output in (wild, *forge):
        raise ValueError("Supply separate wild, Forge and output directories")
    initial = _read_export(wild, FORMAL_MANIFEST, WILD_POOL)
    calibration = _read_export(wild, CALIBRATION_MANIFEST, WILD_POOL)
    if not initial or [row.get("calibration_stage") for row in calibration] != ["cold", *(["warmup"] * 10)]:
        raise ValueError("Wild export must have formal requests and its original 11-row calibration split")
    supplemental = [(root, row) for root in forge for row in _read_export(root, FORMAL_MANIFEST, FORGE_MODAL_POOL)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        verified = list(pool.map(_check_export_image, [*((wild, row) for row in initial + calibration), *supplemental]))
        wild_rows = verified[:len(initial)]
        calibration_rows = verified[len(initial):len(initial) + len(calibration)]
        seen = [set() for _ in range(5)]

        def add(row):
            identifiers = _identities(row)
            if any(value in bucket for value, bucket in zip(identifiers, seen, strict=True)):
                return False
            for value, bucket in zip(identifiers, seen, strict=True):
                bucket.add(value)
            return True

        for _, row in (*wild_rows, *calibration_rows):
            if not add(row):
                raise ValueError("Frozen wild formal and calibration captures must be distinct")
        distinct = []
        for entry in _balanced_modal_rows(verified[len(initial) + len(calibration):]):
            if add(entry[1]):
                distinct.append(entry)
                if len(distinct) == limit:
                    break
        if len(distinct) < minimum:
            raise ValueError(f"Only {len(distinct)} distinct Forge dialogue_modal captures, require {minimum}")

        (output / "images").mkdir(parents=True, exist_ok=True)

        def copy(entry):
            path, row = entry
            _atomic_write(output / row["image_path"], path.read_bytes())

        list(pool.map(copy, [*wild_rows, *calibration_rows, *distinct]))
    formal = [row for _, row in (*wild_rows, *distinct)]
    _manifest(output / FORMAL_MANIFEST, formal)
    _manifest(output / CALIBRATION_MANIFEST, (row for _, row in calibration_rows))
    by_pool = defaultdict(Counter)
    for row in formal:
        by_pool[row["source_pool"]][row["category"]] += 1
    return {
        "manifest": str(output / FORMAL_MANIFEST), "written": len(formal),
        "calibration_written": len(calibration_rows), "dialogue_modal": len(distinct),
        "by_source_pool": {pool: dict(counts) for pool, counts in by_pool.items()},
        "target_met": len(distinct) >= limit,
    }


def _run_forge_modal_case(case, interval: int) -> tuple[tuple[CorpusCapture, ...], str | None]:
    from ..game_compiler.frame_view import FrameViewBuilder
    from ..neural_virtual_mod import decode_jpeg_bgr
    from ..ocr_helper import OfflineOCRHelper
    from .lockstep_adapter import load_forge_catalog, run_episode
    from .wild_js13k_runner import _snapshot_request

    spec = load_forge_catalog(case.holdout)[case.game_id]
    builder = FrameViewBuilder()
    snapshots: dict[str, tuple[CompileRequest, str]] = {}
    last_phase, last_frame = None, -interval

    def capture(obs, agent, phase):
        nonlocal last_phase, last_frame
        if phase == "loading" or (phase == last_phase and obs.frame - last_frame < interval):
            return
        last_phase, last_frame = phase, obs.frame
        if not obs.image:
            return
        digest = hashlib.sha256(obs.image).hexdigest()
        if digest in snapshots:
            return
        request = _snapshot_request(builder, obs, agent)
        if request is not None and _crops_valid(request.crop_boxes):
            snapshots[digest] = request, phase

    result = run_episode(case, capture=capture)
    if not result.ok:
        return (), result.error or "Forge lockstep capture failed"
    collector = CorpusCollector(case.game_id, str(spec.get("genre") or "unknown").casefold(), case.seed, case.mode,
                                max_candidates=24, source_pool=FORGE_MODAL_POOL, source_catalog=case.holdout,
                                mutate=case.mutate)
    # OCR is run on the saved observation outside the play loop so no stale
    # menu text or extra OCR work can affect the captured policy trajectory.
    ocr = OfflineOCRHelper()
    try:
        for request, phase in snapshots.values():
            bgr = decode_jpeg_bgr(request.image_jpeg)
            collector.add_forge_modal(request, source_phase=phase, boxes=ocr.detect_sync(bgr), image=bgr)
    finally:
        ocr.close()
    return collector.captures, None


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Capture and combine evaluation-only Forge modal screenshots")
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture-forge-modal", help="record real Forge lockstep observations on Colab")
    capture.add_argument("--catalog", choices=("main", "blindspot", "both"), default="both")
    capture.add_argument("--variant", choices=("base", "mutate", "both"), default="both")
    capture.add_argument("--seed", action="append", type=int, help="repeat to sample independent runs (default: 42)")
    capture.add_argument("--frames", type=int, default=1200)
    capture.add_argument("--interval", type=int, default=20, help="frames between samples in the same phase")
    capture.add_argument("--mode", choices=("rule", "compiler"), default="rule")
    capture.add_argument("--limit", type=int, default=120, help="maximum modal requests to export for merging")
    merge = commands.add_parser("merge-modal", help="add Forge exports to the frozen wild corpus")
    merge.add_argument("--wild", required=True, type=Path, help="wild corpus directory or existing .tar.gz archive")
    merge.add_argument("--forge", type=Path, action="append", required=True, help="repeat for each Forge capture shard")
    merge.add_argument("--limit", type=int, default=60, help="target number of supplementary modal screenshots")
    merge.add_argument("--minimum", type=int, default=40, help="minimum number of unique supplementary screenshots")
    for command in (capture, merge):
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.limit < 1:
        parser.error("workers and limit must be positive")
    if args.command == "merge-modal":
        wild = args.wild
        if wild.is_file():
            from scripts.ggc_blackwell_bench import resolve_corpus_source

            wild = resolve_corpus_source(wild).parent
        report = merge_modal_corpus(wild, args.forge, args.out, limit=args.limit, minimum=args.minimum,
                                    workers=args.workers)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from itertools import product

        from .lockstep_adapter import ForgeCase, load_forge_catalog
        from .wild_js13k_runner import _init_worker

        seeds = args.seed or [42]
        if any(not 0 <= seed < 2**32 for seed in seeds) or args.frames < 8 or args.interval < 4:
            parser.error("expected unsigned seeds, at least 8 frames and an interval of at least 4 frames")
        catalogs = ("main", "blindspot") if args.catalog == "both" else (args.catalog,)
        variants = (False, True) if args.variant == "both" else (args.variant == "mutate",)
        cases = []
        for catalog in catalogs:
            candidates = []
            for game_id, spec in load_forge_catalog(catalog).items():
                brief = f"{spec['description']} {spec['controls']}"
                if _MODAL_BRIEF.search(brief) or _ICON_BRIEF.search(brief):
                    candidates.append(game_id)
            cases.extend(ForgeCase(game_id, mutate=mutate, seed=seed, episode_frames=args.frames,
                                   mode=args.mode, holdout=catalog)
                         for game_id, mutate, seed in product(candidates, variants, dict.fromkeys(seeds)))
        if not cases:
            parser.error("No potential modal scenarios in the selected Forge catalogs")
        captures = []
        failures = []
        with ProcessPoolExecutor(max_workers=min(len(cases), args.workers), initializer=_init_worker,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            pending = {pool.submit(_run_forge_modal_case, case, args.interval): case for case in cases}
            for future in as_completed(pending):
                case = pending[future]
                try:
                    records, error = future.result()
                except Exception as exc:
                    records, error = (), f"{type(exc).__name__}: {exc}"
                captures.extend(records)
                if error is not None:
                    failures.append({"catalog": case.holdout, "game": case.game_id, "seed": case.seed,
                                     "mutate": case.mutate, "error": error})
                if records or error:
                    print(f"{case.holdout}/{case.game_id} seed={case.seed} mutate={int(case.mutate)} "
                          f"modal={len(records)} {error or ''}".rstrip(), flush=True)
        report = export_corpus(captures, args.out, limit=args.limit, workers=args.workers)
        report["episode_failures"] = failures
        report["cases"] = len(cases)
    print(report_json_dumps(report, indent=2, ensure_ascii=False))
    return int(args.command == "capture-forge-modal" and (not report["written"] or bool(report["episode_failures"])))


if __name__ == "__main__":
    # Import the canonical module so captured records and process-pool functions
    # retain an importable module identity under the spawn start method.
    from .wild_corpus import main as corpus_main

    raise SystemExit(corpus_main())
