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
from dataclasses import asdict, dataclass, replace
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
SPLIT_HINTS = frozenset({"train", "val", "blind"})
_EXPORT_CATEGORIES = (*CATEGORIES, DIALOGUE_MODAL)
_PHASES = {"loading", "menu", "playing", "gameover"}
_ICON_BRIEF = re.compile(
    r"\b(?:icon|glyph|symbol)[\s-]only\b|\b(?:no text|no written words|without text|unlettered)\b", re.I,
)
_MODAL_BRIEF = re.compile(
    r"\b(?:cards?|hands?|choices?|choose|pick|draft|dialog(?:ue)?|shops?|stores?|buy|purchase|"
    r"upgrades?|pages?|records?|tabs?|panels?|scroll|wheel|options?|next|continue)\b", re.I,
)
_CHOICE = re.compile(r"\b(?:choose|select|pick|draft)\s+(?:one|a|an|your|\d+|from)\b"
                     r"|\b(?:upgrade|reward)\s+(?:choice|draft)\b", re.I)
_SHOP = re.compile(r"\b(?:scroll|wheel|below the fold|shop|buy|purchase|upgrades?|owned|price|cost|hire)\b", re.I)
_HAND = re.compile(r"\b(?:end\s*turn|draw|discard|energy|mana|hand)\b", re.I)
_HAND_BRIEF = re.compile(r"\b(?:cards?|deck|end turn|discard)\b", re.I)
_PAGES = re.compile(r"\b(?:pages?|records?|dialog(?:ue)?|conversation|chapters?|slides?)\b", re.I)
_NAVIGATION = re.compile(r"\s*(?:next(?: page)?|continue|proceed|advance|skip(?: intro)?)\s*", re.I)
_FORGE_MODAL_REASONS = frozenset({
    "multi_page_dialogue", "choice_panel", "card_hand", "shop_panel", "scored_modal_crop", "icon_navigation",
    "modal_context_unresolved",
})


def _wire(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _wire(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_wire(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_wire(item) for item in sorted(value)]
    return value


def _source_group(pool: str, game_id: str, source_digest: str | None) -> str:
    digest = source_digest or hashlib.sha256(f"{pool}/{game_id}".casefold().encode()).hexdigest()
    if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("Invalid game source digest")
    return f"sha256:{digest}"


def _split_hint(group: str, catalog: str | None) -> str:
    return "blind" if catalog == "blindspot" else "val" if int(group[7:15], 16) % 5 == 0 else "train"


def validate_grouped_splits(rows: Iterable[dict[str, Any]], *, strict: bool = False) -> None:
    """Validate legacy aliases or audit rows with locked source provenance.

    Strict rows carry a ``provenance`` entry for ``build_source_graph``, a
    ``split`` (or ``split_hint``), and optional ``window`` and ``student_features``
    mappings. Multiple windows can refer to the same locked source entry.
    """
    if strict:
        _validate_provenance_splits(rows)
        return
    groups = {}
    aliases = {}
    for row in rows:
        group, split = row.get("source_group"), row.get("split_hint")
        if group is None and split is None:
            continue  # Existing sample manifests lack group metadata.
        if not isinstance(group, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", group) or split not in SPLIT_HINTS:
            raise ValueError(f"Invalid source group or split for {row.get('request_id')}")
        capture = row["capture"]
        if capture.get("source_forge_catalog") == "blindspot" and split != "blind":
            raise ValueError("Blindspot source assigned outside its blind split")
        alias = row.get("source_pool", WILD_POOL), capture["source_game_id"].casefold()
        if groups.setdefault(group, split) != split or aliases.setdefault(alias, split) != split:
            raise ValueError(f"Source group spans multiple splits: {group}")


def _validate_provenance_splits(rows: Iterable[dict[str, Any]]) -> None:
    from .provenance import SPLITS, SplitAssignment, _student_violations, build_source_graph, validate_no_leakage

    aliases = {"val": "val_unseen_family", "blind": "wild_holdout"}
    fields = {"provenance", "split", "split_hint", "window", "student_features", "student_features_canary"}
    entries, by_entry, windows, violations = {}, {}, [], []
    for index, row in enumerate(rows, 1):
        entry = row.get("provenance")
        entry_id = entry.get("entry_id") if isinstance(entry, Mapping) else None
        if not isinstance(entry_id, str) or not entry_id.strip():
            raise ValueError(f"Row {index} requires locked source provenance with an entry_id")
        if unknown := row.keys() - fields:
            raise ValueError(f"Row {index} contains fields outside the strict provenance schema: {sorted(unknown)!r}")
        entry_id = entry_id.strip()
        labels = [record[key] for record, key in ((row, "split"), (row, "split_hint"), (entry, "split")) if key in record]
        splits = [aliases.get(label, label) for label in labels if isinstance(label, str)]
        if not splits or len(splits) != len(labels) or splits[0] not in SPLITS or any(s != splits[0] for s in splits):
            raise ValueError(f"Row {index} has a missing, invalid, or inconsistent split")
        split = splits[0]
        if entries.setdefault(entry_id, entry) != entry or by_entry.setdefault(entry_id, split) != split:
            raise ValueError(f"Conflicting provenance or split for {entry_id!r}")
        if "window" in row:
            window = row["window"]
            if not isinstance(window, Mapping):
                raise ValueError(f"Row {index} window must be a mapping")
            windows.append({"entry_id": entry_id, "split": split, **window})
            if windows[-1]["entry_id"] != entry_id or windows[-1]["split"] != split:
                raise ValueError(f"Row {index} window does not match its source or split")
        violations.extend(_student_violations(row, f"Row {index}"))
    graph = build_source_graph(entries.values())
    report = validate_no_leakage(graph, SplitAssignment(by_entry), windows=windows)
    if violations or not report.passed:
        raise ValueError("; ".join((*violations, *report.violations)))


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


def _panel_geometry(image: Any) -> tuple[tuple[float, float, float, float], ...]:
    import cv2
    import numpy as np

    if image is None or getattr(image, "ndim", 0) != 3 or not image.size:
        return ()
    width, height = (240, 160)
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    # Color channel edges also detect dark card boundaries with matched luminance.
    gradient = cv2.morphologyEx(small, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    mask = np.where(gradient.max(axis=2) >= 22, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:60]:
        x, y, w, h = cv2.boundingRect(contour)
        if (w < .10 * width or h < .045 * height or w > .91 * width or h > .86 * height
                or x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1
                or cv2.contourArea(contour) < .66 * w * h):
            continue
        bounds = (x / width, y / height, (x + w) / width, (y + h) / height)
        if any(max(abs(a - b) for a, b in zip(bounds, previous)) < .025 for previous in regions):
            continue
        regions.append(bounds)
    return tuple(regions)


def _aligned_items(regions: tuple, minimum: int = 3) -> tuple | None:
    for region in regions:
        x0, y0, x1, y1 = region
        w, h = x1 - x0, y1 - y0
        if not .08 <= w <= .42 or not .09 <= h <= .57:
            continue
        similar = [candidate for candidate in regions if
                   abs(candidate[3] - candidate[1] - h) <= .045
                   and abs(candidate[2] - candidate[0] - w) <= .045]
        for axis in (0, 1):
            aligned = sorted((part for part in similar if abs(part[1 - axis] - region[1 - axis]) <= .06),
                             key=lambda part: part[axis])
            distinct = []
            for part in aligned:
                if not distinct or part[axis] > distinct[-1][axis + 2] - .03:
                    distinct.append(part)
            if len(distinct) >= minimum:
                return _region_union(distinct)
    return None


def _region_union(regions: Iterable[tuple]) -> tuple:
    regions = tuple(regions)
    return tuple(fn(region[side] for region in regions) for side, fn in enumerate((min, min, max, max)))


def _text_region(boxes: Iterable[Any]) -> tuple:
    return _region_union((max(0., box.cx - box.w / 2 - .045), max(0., box.cy - box.h / 2 - .06),
                          min(1., box.cx + box.w / 2 + .045), min(1., box.cy + box.h / 2 + .06))
                         for box in boxes)


def classify_forge_modal(
    request: CompileRequest, *, source_phase: str | None, boxes: Iterable[Any], image: Any = None,
) -> tuple[str, tuple[float, float, float, float]] | None:
    """Classify observed Forge UI and return the source region for a semantic crop."""
    from ..ui_bootstrap import _DIALOGUE_PAGE, _dialogue_controls

    if source_phase not in {"menu", "playing", "gameover"}:
        return None
    text = [box for box in list(boxes)[:64] if .54 <= box.conf <= 1
            and .02 <= box.cx <= .98 and .02 <= box.cy <= .98 and 0 < box.w <= 1 and 0 < box.h <= 1]
    if source_phase == "gameover":
        return ("icon_navigation", icons) if (not text and _ICON_BRIEF.search(request.brief_description)
                                               and (icons := _icon_group(image)) is not None) else None
    labels = [box.text for box in text]
    brief = f"{request.brief_description} {request.brief_controls}"
    scored = next((witness["box"] for witness in request.crop_witnesses
                   if witness.get("reason") == "modal_ambiguity" and "box" in witness), None)
    _, button = _dialogue_controls(text)
    # A narrow button at an unusual edge can be rejected by the live bootstrap,
    # but a complete OCR navigation label is sufficient to annotate the image.
    button = button or next((box for box in text if _NAVIGATION.fullmatch(box.text) and box.cy >= .40), None)
    pages = [box for box in text if _DIALOGUE_PAGE.search(box.text)]
    choice = [box for box in text if _CHOICE.search(box.text)]
    hand = [box for box in text if _HAND.search(box.text)]
    shop = [box for box in text if _SHOP.search(box.text)]
    if button is not None and (pages or sum(len(label.split()) >= 5 for label in labels) >= 2
                               or _PAGES.search(brief) and any(len(label.split()) >= 6 for label in labels)):
        return "multi_page_dialogue", _text_region(text)
    if choice and len(text) >= 4:
        return "choice_panel", _text_region(text)
    end_turn = any(re.fullmatch(r"\s*end\s*turn\s*", box.text, re.I) for box in hand)
    if source_phase == "playing" and end_turn and len(hand) >= 3:
        # Include nearby card names/descriptions rather than only the End Turn button.
        return "card_hand", _text_region([box for box in text if box.cy >= .42] or hand)
    if len(shop) >= 2 and len(text) >= 5:
        return "shop_panel", _text_region([box for box in text if box.cy >= .09] or shop)
    if scored is not None:
        return "scored_modal_crop", tuple(scored)
    if source_phase == "menu" and not text and _ICON_BRIEF.search(brief):
        icons = _icon_group(image)
        return ("icon_navigation", icons) if icons is not None else None
    if not (regions := _panel_geometry(image)):
        return None
    aligned = _aligned_items(regions)
    if choice and aligned:
        return "choice_panel", _region_union((aligned, _text_region(choice)))
    if (source_phase == "playing" and _HAND_BRIEF.search(brief)
            and (end_turn or hand and aligned)):
        return "card_hand", _region_union((aligned or regions[0], _text_region(hand)))
    if _SHOP.search(brief) and shop and (aligned or len(regions) >= 2):
        return "shop_panel", _region_union((aligned or regions[0], _text_region(shop)))
    if button is not None and _PAGES.search(brief) and (regions[0][2] - regions[0][0]) >= .50:
        return "multi_page_dialogue", _region_union((regions[0], _text_region([button])))
    if _MODAL_BRIEF.search(brief) and aligned and (source_phase == "playing" or choice or button):
        # An observed panel without enough role/label evidence is useful as a
        # negative, never as proof that a modal or actionable target exists.
        return "modal_context_unresolved", aligned
    return None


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
    source_digest: str | None = None
    modal_annotation: dict[str, Any] | None = None


class CorpusCollector:
    """Store bounded, category-aware candidates without decoding or writing in the play loop."""

    def __init__(
        self, game_id: str, family: str, seed: int, mode: str, max_candidates: int = 120,
        *, source_pool: str = WILD_POOL, source_catalog: str | None = None, mutate: bool | None = None,
        source_digest: str | None = None,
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
        self.source_digest = source_digest
        _source_group(source_pool, game_id, source_digest)
        self._captures: dict[str, CorpusCapture] = {}
        self._by_category: Counter[str] = Counter()

    @property
    def captures(self) -> tuple[CorpusCapture, ...]:
        return tuple(self._captures.values())

    def add_forge_modal(self, request: CompileRequest, *, source_phase: str, boxes: Iterable[Any], image: Any) -> bool:
        if self.source_pool != FORGE_MODAL_POOL:
            raise ValueError("Forge modal samples require the Forge source pool")
        boxes = tuple(boxes)
        classified = classify_forge_modal(request, source_phase=source_phase, boxes=boxes, image=image)
        if classified is None:
            return False
        from ..game_compiler.frame_view import _MENU_LABEL, _bounded_box, _iou, _target

        mechanism, region = classified
        modal = _bounded_box(region, request.viewport) if mechanism != "scored_modal_crop" else region
        flow_crops = tuple(tuple(box) for box in request.crop_boxes if tuple(box) != modal)
        detail = min(flow_crops, key=lambda box: _iou(modal, box), default=None)
        if detail is None or _iou(modal, detail) > .55:
            detail = min(((.03, .03, .45, .45), (.55, .03, .97, .45),
                          (.03, .55, .45, .97), (.55, .55, .97, .97)), key=lambda box: _iou(modal, box))
        if not _crops_valid((modal, detail)):
            return False
        annotation = {
            "mechanism": mechanism,
            "modal_present": ("UNKNOWN" if mechanism in {"icon_navigation", "modal_context_unresolved",
                                                         "scored_modal_crop"} else "TRUE"),
        }
        if mechanism != "multi_page_dialogue":
            annotation.update(hard_negative=True, expected_action="observe_or_abstain",
                              basis="effects_or_target_identity_unverified")
        detail_witness = next((witness for witness in request.crop_witnesses if witness.get("box") == detail),
                              {"box": detail, "reason": "overview_detail"})
        stamp = request.stamp
        visible_text = []
        for box in sorted(boxes, key=lambda item: (-item.conf, item.cy, item.cx))[:12]:
            label = box.text.strip()[:96]
            if not label or not .60 <= box.conf <= 1:
                continue
            center = f"{label.casefold()}:{box.cx:.2f}:{box.cy:.2f}"
            kind = "ocr_button" if _MENU_LABEL.search(label) or _NAVIGATION.fullmatch(label) else "ocr_text"
            handle = "modal_" + hashlib.blake2s(center.encode("utf-8"), digest_size=5).hexdigest()
            target = _target(handle, kind, label, (box.cx, box.cy, box.w, box.h), box.conf, stamp,
                             stamp.frame + 4, source_frame=stamp.frame)
            if target is not None and all(item["handle_id"] != handle for item in visible_text):
                visible_text.append(asdict(target))
        return self.add(replace(
            request, category=DIALOGUE_MODAL, crop_boxes=(modal, detail),
            crop_witnesses=({"box": modal, "reason": mechanism}, detail_witness),
            targets=(*visible_text, *(target for target in request.targets if not target["kind"].startswith("ocr_"))),
        ), source_phase=source_phase, modal_annotation=annotation)

    def add(self, request: CompileRequest, *, source_phase: str | None = None,
            modal_annotation: dict[str, Any] | None = None) -> bool:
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
                                self.source_pool, self.source_catalog, self.mutate, self.source_digest,
                                modal_annotation)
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
    visual_fingerprint: tuple[int, tuple[int, int, int]]


def _visual_fingerprint(rgb: Image.Image) -> tuple[int, tuple[int, int, int]]:
    """Use compressed edges and mean color to reject near-identical encodings."""
    import numpy as np

    thumb = rgb.resize((33, 32), Image.Resampling.BOX)
    gray = np.asarray(thumb.convert("L"), dtype=np.int16)
    dx = np.diff(gray, axis=1)
    edge_bits = np.packbits(np.stack((dx >= 9, dx <= -9)))
    return int.from_bytes(edge_bits.tobytes(), "big"), tuple(round(value) for value in ImageStat.Stat(thumb).mean)


def _near_duplicate(fingerprint: tuple[int, tuple[int, int, int]], seen: Iterable[tuple]) -> bool:
    edges, colors = fingerprint
    return any(max(abs(a - b) for a, b in zip(colors, previous_colors, strict=True)) <= 2
               and (edges ^ previous_edges).bit_count() <= 4 for previous_edges, previous_colors in seen)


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
    return _Prepared(capture, payload, pixels.hexdigest(), category, basis, span, _visual_fingerprint(rgb))


def _capture_key(candidate: _Prepared) -> tuple:
    cap, stamp = candidate.capture, candidate.payload["stamp"]
    return (cap.source_forge_catalog or "", cap.family, cap.game_id, cap.seed, cap.mode, bool(cap.source_mutate),
            stamp["episode_epoch"], stamp["scene_epoch"], stamp["frame"], cap.source_sha256)


def _balanced(candidates: Iterable[_Prepared]) -> Iterable[_Prepared]:
    groups: dict[str, dict[tuple[str, str, str], deque[_Prepared]]] = defaultdict(lambda: defaultdict(deque))
    for candidate in sorted(candidates, key=_capture_key):
        basis = candidate.basis if candidate.category == DIALOGUE_MODAL else ""
        groups[candidate.category][(candidate.capture.family, candidate.capture.game_id, basis)].append(candidate)
    families: Counter[str] = Counter()
    games: Counter[tuple[str, str]] = Counter()
    mechanisms: Counter[str] = Counter()
    while groups:
        for category in _EXPORT_CATEGORIES:
            if category not in groups:
                continue
            group = groups[category]
            key = min(group, key=lambda item: (mechanisms[item[2]] if item[2] else 0,
                                               families[item[0]], games[item[:2]], item))
            selected = group[key].popleft()
            families[key[0]] += 1
            games[key[:2]] += 1
            mechanisms[key[2]] += 1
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
    source_group = _source_group(cap.source_pool, cap.game_id, cap.source_digest)
    return {
        **candidate.payload,
        "dataset_version": DATASET_VERSION,
        "request_id": f"{'forge_modal' if cap.source_pool == FORGE_MODAL_POOL else 'wild'}_{candidate.pixel_sha256}",
        "source_pool": cap.source_pool,
        "source_group": source_group,
        "split_hint": _split_hint(source_group, cap.source_forge_catalog),
        "category": candidate.category,
        "image_path": relative.as_posix(),
        "image_sha256": hashlib.sha256(png).hexdigest(),
        "image_size": candidate.payload["viewport"],
        **({"modal_annotation": cap.modal_annotation} if cap.modal_annotation is not None else {}),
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
        selected = []
        seen_visual = []
        for item in _balanced(distinct.values()):
            # Preserve the historical wild export contract. The augmentation
            # never fills its quota with near-identical frames.
            if forge_only and _near_duplicate(item.visual_fingerprint, seen_visual):
                continue
            selected.append(item)
            seen_visual.append(item.visual_fingerprint)
        formal = list(pool.map(lambda item: _emit(item, out_dir), selected[:limit]))
        calibration = (
            list(pool.map(lambda item: _emit(item, out_dir), selected[limit:limit + 11]))
            if not forge_only and len(selected) >= limit + 11 else []
        )

    validate_grouped_splits((*formal, *calibration))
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
        "mechanisms": dict(Counter(row["capture"]["category_basis"] for row in formal)),
        "hard_negatives": sum(bool(row.get("modal_annotation", {}).get("hard_negative")) for row in formal),
        "split_counts": dict(Counter(row["split_hint"] for row in formal)),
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
            row = {**row, "source_pool": pool}
            if "source_group" not in row and "split_hint" not in row:
                group = _source_group(pool, capture["source_game_id"], None)
                row.update(source_group=group, split_hint=_split_hint(group, capture.get("source_forge_catalog")))
            rows.append(row)
    validate_grouped_splits(rows)
    return rows


def _check_export_image(entry: tuple[Path, dict]) -> tuple[Path, dict, tuple]:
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
        rgb = image.convert("RGB")
        pixels.update(rgb.tobytes())
        fingerprint = _visual_fingerprint(rgb)
    if pixels.hexdigest() != row["capture"]["pixel_sha256"]:
        raise ValueError(f"Screenshot pixel checksum mismatch: {path}")
    return path, {**row, "image_path": f"images/{row['image_sha256']}.png"}, fingerprint


def _identities(row: dict) -> tuple[str, ...]:
    capture = row["capture"]
    return row["request_id"], row["image_sha256"], capture["source_sha256"], capture["pixel_sha256"], capture["source_file"]


def _balanced_modal_rows(entries: Iterable[tuple[Path, dict, tuple]]) -> Iterable[tuple[Path, dict, tuple]]:
    groups: dict[tuple[str, str, str, str], deque[tuple[Path, dict, tuple]]] = defaultdict(deque)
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
    validate_grouped_splits((*initial, *calibration, *(row for _, row in supplemental)))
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

        for _, row, _ in (*wild_rows, *calibration_rows):
            if not add(row):
                raise ValueError("Frozen wild formal and calibration captures must be distinct")
        distinct = []
        visuals = [fingerprint for _, _, fingerprint in (*wild_rows, *calibration_rows)]
        for entry in _balanced_modal_rows(verified[len(initial) + len(calibration):]):
            if not _near_duplicate(entry[2], visuals) and add(entry[1]):
                distinct.append(entry)
                visuals.append(entry[2])
                if len(distinct) == limit:
                    break
        if len(distinct) < minimum:
            raise ValueError(f"Only {len(distinct)} distinct Forge dialogue_modal captures, require {minimum}")

        (output / "images").mkdir(parents=True, exist_ok=True)

        def copy(entry):
            path, row, _ = entry
            _atomic_write(output / row["image_path"], path.read_bytes())

        list(pool.map(copy, [*wild_rows, *calibration_rows, *distinct]))
    formal = [row for _, row, _ in (*wild_rows, *distinct)]
    _manifest(output / FORMAL_MANIFEST, formal)
    _manifest(output / CALIBRATION_MANIFEST, (row for _, row, _ in calibration_rows))
    by_pool = defaultdict(Counter)
    for row in formal:
        by_pool[row["source_pool"]][row["category"]] += 1
    return {
        "manifest": str(output / FORMAL_MANIFEST), "written": len(formal),
        "calibration_written": len(calibration_rows), "dialogue_modal": len(distinct),
        "by_source_pool": {pool: dict(counts) for pool, counts in by_pool.items()},
        "split_counts": dict(Counter(row["split_hint"] for row in formal)),
        "hard_negatives": sum(bool(row.get("modal_annotation", {}).get("hard_negative"))
                              for _, row, _ in distinct),
        "target_met": len(distinct) >= limit,
    }


def _run_forge_modal_case(case, interval: int) -> tuple[tuple[CorpusCapture, ...], str | None]:
    from ..game_compiler.frame_view import FrameViewBuilder
    from ..neural_virtual_mod import decode_jpeg_bgr
    from ..ocr_helper import OfflineOCRHelper
    from .lockstep_adapter import PROJECT_ROOT, load_forge_catalog, run_episode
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
        if request is not None:
            snapshots[digest] = request, phase

    result = run_episode(case, capture=capture)
    if not result.ok:
        return (), result.error or "Forge lockstep capture failed"
    collector = CorpusCollector(case.game_id, str(spec.get("genre") or "unknown").casefold(), case.seed, case.mode,
                                max_candidates=36, source_pool=FORGE_MODAL_POOL, source_catalog=case.holdout,
                                mutate=case.mutate, source_digest=hashlib.sha256(
                                    (PROJECT_ROOT / spec["entry"]).read_bytes()).hexdigest())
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


def _modal_catalog_candidate(spec: Mapping[str, Any]) -> bool:
    brief = f"{spec.get('description', '')} {spec.get('controls', '')}"
    return bool(_MODAL_BRIEF.search(brief) or _ICON_BRIEF.search(brief))


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Capture and combine evaluation-only Forge modal screenshots")
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture-forge-modal", help="record real Forge lockstep observations on Colab")
    capture.add_argument("--catalog", choices=("main", "blindspot", "both"), default="both")
    capture.add_argument("--variant", choices=("base", "mutate", "both"), default="both")
    capture.add_argument("--seed", action="append", type=int, help="repeat for independent runs (default: 42,137,911)")
    capture.add_argument("--frames", type=int, default=400)
    capture.add_argument("--interval", type=int, default=4, help="frames between samples in the same phase")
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

        seeds = args.seed or [42, 137, 911]
        if any(not 0 <= seed < 2**32 for seed in seeds) or args.frames < 8 or args.interval < 4:
            parser.error("expected unsigned seeds, at least 8 frames and an interval of at least 4 frames")
        catalogs = ("main", "blindspot") if args.catalog == "both" else (args.catalog,)
        variants = (False, True) if args.variant == "both" else (args.variant == "mutate",)
        cases = []
        for catalog in catalogs:
            candidates = [game_id for game_id, spec in load_forge_catalog(catalog).items()
                          if _modal_catalog_candidate(spec)]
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
    return int(args.command == "capture-forge-modal"
               and (report["written"] < min(args.limit, 60) or bool(report["episode_failures"])))


if __name__ == "__main__":
    # Import the canonical module so captured records and process-pool functions
    # retain an importable module identity under the spawn start method.
    from .wild_corpus import main as corpus_main

    raise SystemExit(corpus_main())
