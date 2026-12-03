"""Build immutable compiler observations from the agent's public perception."""
from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any, Mapping

import cv2
import numpy as np

from .contracts import CompileRequest, FrameStamp, FrameView, TargetHandle, TriState
from .evidence_extractor import (
    OnlineEvidenceExtractor, _candidate_keys, arrow_directions, control_clauses, has_negated_keyboard, launch_keys,
    movement_keys,
)
from .facts import FACT_REGISTRY
from .progress import ProgressEvent
from .skills import SKILL_CATALOG

_MOUSE = re.compile(r"\b(?:mouse|cursor|pointer|click|drag)\b", re.I)
_KEYBOARD = re.compile(r"\b(?:key(?:s|board)?|press|wasd|arrows?|space|enter)\b", re.I)
_MENU_ONLY = re.compile(r"\b(?:to (?:start|begin|restart|retry)|play\s+button|start\s+menu)\b", re.I)
_MENU_LABEL = re.compile(
    r"\b(?:play|start|begin|enter|continue|retry|restart|launch|deploy|cast off|muster|stoke|go)\b", re.I,
)
_GAMEPLAY_BUTTON_LABEL = re.compile(
    r"\b(?:end\s+turn|next(?:\s+page)?|skip|confirm|ok|accept|claim|deal|serve|buy|upgrade|choose|select|pick"
    r"|click\s+(?:to|or|a|the|here))\b",
    re.I,
)
_PASSIVE_HUD_LABEL = re.compile(
    r"^(?:score|best(?:\s+score)?|hi(?:gh)?\s*score|points?|pts|hp|health|hearts?|life|lives|wave|round"
    r"|level|lv|stage|time|timer|gold|cash|coins?|credits?|energy|mana|ammo|fuel|draw|discard|balls?|reputation"
    r"|owned|counter\s+clear)\b|^\d+(?:\s*/\s*\d+)?$",
    re.I,
)
_EVIDENCE_BUDGET = 12
_PROGRAM_BUDGET = 16
_UI_CUE = re.compile(r"\b(?:choose|select|pick|upgrade|confirm|menu|settings|page|next|back|shop|continue)\b|\?", re.I)
_GRID_SIDE = 4
_THUMB_SIZE = (64, 48)
_BIN_OFFSETS = np.arange(_GRID_SIDE**2, dtype=np.uint16)[:, None] * 16


def _controls(brief: str, *, gameplay: bool = False, legacy: bool = False) -> tuple[frozenset[str], tuple[str, ...]]:
    if legacy:
        if gameplay:
            brief = " ".join(clause for clause in re.split(r"[.!?;]", brief) if not _MENU_ONLY.search(clause))
        arrows = arrow_directions(brief)
        keys = [f"Arrow{direction.title()}" for direction in ("up", "down", "left", "right") if direction in arrows]
        if re.search(r"\bwasd\b", brief, re.I):
            keys.extend(("w", "s", "a", "d"))
    else:
        keys = [key for _, group in movement_keys(brief, gameplay=gameplay) for key in group]
        brief = ". ".join(control_clauses(brief, gameplay=gameplay))
    capabilities = set()
    if keys or _KEYBOARD.search(brief) or (not legacy and _candidate_keys(brief, ())):
        capabilities.add("keyboard")
    if _MOUSE.search(brief):
        capabilities.add("mouse")
    return frozenset(capabilities), tuple(keys)


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float, np.floating)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _target(handle_id, kind, label, position, confidence, stamp, expires, velocity=(None, None), *, source_frame=None):
    cx, cy, width, height = map(_number, position)
    if (None in (cx, cy, width, height) or not 0.0 <= cx <= 1.0 or not 0.0 <= cy <= 1.0
            or not 0.0 < width <= 1.0 or not 0.0 < height <= 1.0):
        return None
    return TargetHandle(
        handle_id, kind, label[:96], cx, cy, width, height, confidence, expires,
        stamp.scene_epoch, stamp.episode_epoch, vx=_number(velocity[0]), vy=_number(velocity[1]),
        source_frame=stamp.frame if source_frame is None else source_frame,
        label_hash=hashlib.blake2s(label.encode("utf-8"), digest_size=5).hexdigest(),
    )


def _receipt_summary(receipt: Mapping[str, Any], frame: int, keys, buttons, program) -> dict[str, Any]:
    seen = receipt.get("has_receipt") is True
    dropped = bool(receipt.get("dropped"))
    replaced = bool(receipt.get("replaced"))
    ok = receipt.get("ok")
    target, source = receipt.get("target_frame"), receipt.get("source_frame")
    applied = (
        seen and receipt.get("matched") is True and ok is True and not dropped
        and type(target) is int and type(source) is int and 0 <= source < target <= frame
    )
    tool = receipt.get("tool")
    if tool not in {"skip", "wait", "press_key", "hold_keys", "key_down", "key_up", "click", "move", "scroll", "drag", "sequence"}:
        tool = None
    program_state = "UNKNOWN"
    if keys is not None and buttons is not None and program is not None:
        program_state = "active" if keys or buttons or any(step["keys"] or step["buttons"] for step in program) else "released"
    return {
        "last_action": tool if seen and tool is not None else "UNKNOWN",
        "ok": "TRUE" if seen and ok is True else "FALSE" if seen and ok is False else "UNKNOWN",
        "dropped": "TRUE" if dropped else "FALSE" if seen else "UNKNOWN",
        "replaced": "TRUE" if replaced else "FALSE" if seen else "UNKNOWN",
        "effective_frame": target if applied else "UNKNOWN",
        "program_state": program_state,
    }


class FrameViewBuilder:
    """Track scene generations, exact input knowledge and bounded visual evidence."""

    def __init__(self, *, evidence_enabled: bool = True, legacy_controls: bool = False) -> None:
        self._brief: str | None = None
        self._legacy_controls = legacy_controls
        self.evidence = OnlineEvidenceExtractor(legacy_controls=legacy_controls) if evidence_enabled else None
        self.reset()

    def reset(self) -> None:
        if self.evidence is not None:
            self.evidence.reset()
            self.evidence.reset_reject_counts()
        self.observed_effect = None
        self._generation = None
        self._scene_epoch = 0
        self._last_scene_cut: int | None = None
        self._scene_start = -1
        self._scene_hash = ""
        self._previous_thumb: np.ndarray | None = None
        self._animation = TriState.UNKNOWN
        self._quiet_samples = 0
        self._running_tool: str | None = None
        self._entity_targets: tuple[TargetHandle, ...] = ()

    @staticmethod
    def _stamp_hash(obs: Any, small_bgr: np.ndarray | None) -> str:
        if small_bgr is not None and small_bgr.size:
            blob = cv2.resize(small_bgr, (16, 12), interpolation=cv2.INTER_AREA).tobytes()
        else:
            blob = (getattr(obs, "image", b"") or b"")[:32768]
        return hashlib.blake2s(blob, digest_size=12).hexdigest()

    def build(
        self, obs: Any, ledger: Any, state: Any, ocr_result: Any, bootstrap: Any,
        small_bgr: np.ndarray | None = None, *, plan_failed: bool = False, track_frames: tuple = (),
        freshness: Any = None,
    ) -> FrameView:
        info = obs.info or {}
        frame = int(obs.frame or 0)
        viewport = int(info.get("width", state.width)), int(info.get("height", state.height))
        cadence = max(1, int(info.get("grid_frames", 4)))
        freshness = freshness if freshness is not None else getattr(state, "freshness", None)
        is_current = state.picture_frame == frame
        source_advanced = (freshness.is_current(frame, ledger.episode_epoch, ledger.epoch)
                           if freshness is not None else is_current and not state.reused_picture)
        generation = (ledger.episode_epoch, ledger.epoch, bootstrap.menu_generation, bootstrap.active,
                      bootstrap.bootstrap_uncertain, state.death_suspected, state.respawn_suspected)
        new_source_generation = self._generation is None or self._generation[:2] != generation[:2]
        cut = is_current and state.scene_cut and self._last_scene_cut != frame
        changed = generation != self._generation or cut
        if changed:
            self._generation = generation
            self._scene_epoch += 1
            self._scene_start = frame
            self._scene_hash = self._stamp_hash(obs, small_bgr if is_current else None)
            self._previous_thumb = None
            self._animation = TriState.UNKNOWN
            self._quiet_samples = 0
            self._running_tool = None
            self._entity_targets = ()
            if new_source_generation:
                self._last_observed_frame = -1
        source_advanced = bool(source_advanced and frame > getattr(self, "_last_observed_frame", -1))
        if source_advanced:
            self._last_observed_frame = frame
        # Current geometry and new causal observations both require monotonic,
        # same-generation source time. Pixel equality alone rejects neither.
        is_current = is_current and source_advanced
        if cut:
            self._last_scene_cut = frame
        stamp = FrameStamp(ledger.episode_epoch, self._scene_epoch, frame)

        brief = str(info.get("controls", ""))[:1024]
        if brief != self._brief:
            self._brief = brief
            self._capabilities, self._move_keys = _controls(brief, legacy=self._legacy_controls)
            self._play_capabilities, self._play_move_keys = _controls(brief, gameplay=True, legacy=self._legacy_controls)
            if not self._legacy_controls:
                self._launch_keys = launch_keys(brief)
                self._no_keyboard = has_negated_keyboard(brief)
        post = ledger.post_input(frame)
        program = self._program(getattr(obs, "program", None), frame)
        receipt = ledger.last_receipt
        if program == ():
            self._running_tool = None
        elif receipt.get("matched") is True and receipt.get("matched_tool") != "skip":
            self._running_tool = receipt.get("matched_tool")
        elif receipt.get("dropped") or receipt.get("ok") is False:
            self._running_tool = None

        metrics = {"elapsed_s": float(obs.elapsed_s)}
        if is_current:
            metrics["motion_ratio"] = state.motion_ratio
            metrics["ttc_alert_count"] = float(len(state.ttc_alerts))
            metrics["motion_evidence"] = float(source_advanced)
            if not changed and source_advanced:
                # A key pulse can be ignored by a game while its previous step still animates.
                if state.motion_ratio <= 0.012:
                    self._quiet_samples += 1
                    if self._quiet_samples >= 2:
                        self._animation = TriState.FALSE
                else:
                    self._quiet_samples = 0
                    self._animation = TriState.TRUE if state.motion_ratio >= 0.025 else TriState.UNKNOWN
            self._motion_tiles(small_bgr, metrics)

        stable = is_current and not state.scene_cut and not state.death_suspected and not state.respawn_suspected
        confirmed = stable and not bootstrap.active and not bootstrap.bootstrap_uncertain
        # Losing a source sample does not turn an established gameplay brief
        # back into menu controls (e.g. "click to start").
        gameplay_controls = not bootstrap.active and not bootstrap.bootstrap_uncertain
        capabilities = self._play_capabilities if gameplay_controls else self._capabilities
        move_keys = self._play_move_keys if gameplay_controls else self._move_keys
        targets = self._targets(state, ocr_result, bootstrap, stamp, cadence, stable, freshness=freshness)
        hero = next((target for target in targets if target.kind == "hero"), None)
        if hero is not None:
            metrics.update({"hero_cx": hero.cx, "hero_cy": hero.cy})
        online_facts, online_inputs = {}, {}
        self.observed_effect = None
        if self.evidence is not None:
            online = self.evidence.extract(
                stamp, state, ledger, brief=brief, move_keys=move_keys, capabilities=capabilities, targets=targets,
                pointer=post.pointer, pointer_known=post.pointer_known, viewport=viewport, small_bgr=small_bgr,
                cadence=cadence, gameplay=confirmed, picture_current=is_current, track_frames=track_frames,
            )
            self.observed_effect = online.effect
            online_facts, online_inputs = online.facts, online.inputs
            if "animation_active" in online_facts:
                self._animation = online_facts["animation_active"]
            targets = (*targets, *online.targets)
            if hero is None:
                # Online discovery can lock the actor only after targets are merged.
                online_hero = next(
                    (target for target in online.targets if target.kind == "hero" and target.is_current(stamp)),
                    None,
                )
                if online_hero is not None:
                    hero = online_hero
                    metrics["hero_cx"] = hero.cx
                    metrics["hero_cy"] = hero.cy
        nearest = self._nearest_threat(state, targets, hero, metrics) if is_current else None
        if nearest is not None:
            hazard_imminent = TriState.TRUE if nearest <= 0.45 else TriState.FALSE
        elif stable and (bootstrap.active or hero is not None or self._animation == TriState.FALSE):
            hazard_imminent = TriState.FALSE
        else:
            hazard_imminent = TriState.UNKNOWN

        keys = post.keys if post.keys_known else None
        buttons = post.buttons if post.buttons_known else None
        inputs_known = keys is not None and buttons is not None and post.pointer_known and program is not None
        live_steps = [step for step in program or () if step["keys"] or step["buttons"]]
        if not inputs_known:
            running_safe = TriState.UNKNOWN
        elif not live_steps:
            running_safe = TriState.TRUE if not (keys or buttons) else TriState.FALSE
        else:
            running_safe = (TriState.TRUE if all(step["end_frame"] <= frame + cadence for step in live_steps)
                            else TriState.FALSE)

        facts = dict.fromkeys(FACT_REGISTRY, TriState.UNKNOWN)
        facts.update({
            "gameplay_confirmed": TriState.TRUE if confirmed else TriState.UNKNOWN,
            "hazard_imminent": hazard_imminent,
            "animation_active": self._animation if stable else TriState.UNKNOWN,
            "hero_locked": TriState.TRUE if hero is not None else TriState.UNKNOWN,
            "target_visible": TriState.TRUE if targets else TriState.UNKNOWN,
            "scene_changed": TriState.TRUE if changed else TriState.FALSE,
            "plan_failed": TriState.TRUE if plan_failed else TriState.FALSE,
            "running_program_safe": running_safe,
            **online_facts,
        })
        input_state = {
            "keys": keys, "buttons": buttons, "pointer": post.pointer if post.pointer_known else None,
            "program": program, "running_tool": self._running_tool, "grid_frames": cadence,
            "keys_known": post.keys_known, "buttons_known": post.buttons_known,
            "pointer_known": post.pointer_known, "program_known": program is not None,
            "allowed_move_keys": move_keys, "allowed_click_buttons": ("left",),
            "ledger": _receipt_summary(receipt, frame, keys, buttons, program),
            "observation_freshness": {
                "source_advanced": source_advanced,
                "decision_pixels_changed": (freshness.decision_pixels_changed if freshness is not None
                                             else is_current and not state.reused_picture),
                "tail_subframes_static": (freshness.tail_subframes_static if freshness is not None
                                           else bool(state.reused_picture)),
                "picture_source_frame": state.picture_frame,
                "observed_frame": frame,
                "track_measurement_frame": (freshness.track_measurement_frame if freshness is not None
                                             else frame if is_current else None),
            },
            **online_inputs,
        }
        if not self._legacy_controls:
            input_state.update({
                "move_key_directions": dict(movement_keys(brief, gameplay=confirmed)),
                "brief_launch_keys": self._launch_keys,
                "brief_no_keyboard": self._no_keyboard,
            })
        return FrameView(stamp, viewport, capabilities, targets, facts, metrics, input_state)

    @staticmethod
    def _program(program: Any, frame: int) -> tuple[dict, ...] | None:
        if not isinstance(program, (list, tuple)) or len(program) > _PROGRAM_BUDGET:
            return None
        bounded = []
        for step in program:
            if not isinstance(step, dict):
                return None
            start, end = step.get("start_frame"), step.get("end_frame")
            keys, buttons = step.get("keys"), step.get("buttons")
            x, y = step.get("x"), step.get("y")
            if (type(start) is not int or type(end) is not int or end < start
                    or not isinstance(keys, (list, tuple)) or not isinstance(buttons, (list, tuple))
                    or not all(isinstance(key, str) for key in (*keys, *buttons))
                    or (x is not None or y is not None) and (type(x) is not int or type(y) is not int)):
                return None
            if end >= frame:
                bounded.append({"start_frame": start, "end_frame": end, "keys": tuple(keys),
                                "buttons": tuple(buttons), "x": x, "y": y})
        return tuple(bounded)

    def _targets(self, state, ocr, bootstrap, stamp, cadence, stable, *, freshness=None) -> tuple[TargetHandle, ...]:
        targets = []
        legacy_static = (freshness is None and state.reused_picture and state.picture_frame == stamp.frame
                         and not state.scene_cut and not state.death_suspected and not state.respawn_suspected)
        geometry_visible = stable or legacy_static
        in_gameplay = geometry_visible and not bootstrap.active and not bootstrap.bootstrap_uncertain
        ui_rects = tuple(
            prop for prop in (getattr(state, "static_proposals", None) or ())
            if getattr(prop, "kind_hint", "") == "ui_rect"
        ) if in_gameplay else ()
        if (geometry_visible and ocr is not None and ocr.stamp.episode_epoch == stamp.episode_epoch
                and ocr.stamp.menu_epoch == bootstrap.menu_generation
                and self._scene_start <= ocr.stamp.source_frame <= stamp.frame
                and stamp.frame - ocr.stamp.source_frame <= 2 * cadence):
            for box in ocr.boxes[:_EVIDENCE_BUDGET]:
                confidence = _number(box.conf)
                label = box.text.strip()
                if confidence is None or not .65 <= confidence <= 1 or not label:
                    continue
                inside_ui_card = (
                    in_gameplay and .06 <= box.cx <= .94 and .06 <= box.cy <= .94
                    and not _PASSIVE_HUD_LABEL.search(label)
                    and any(
                        abs(box.cx - rect.x) <= rect.w * 0.5 + 0.02
                        and abs(box.cy - rect.y) <= rect.h * 0.5 + 0.02
                        for rect in ui_rects
                    )
                )
                is_button = bool(
                    _MENU_LABEL.search(label)
                    or (in_gameplay and (_GAMEPLAY_BUTTON_LABEL.search(label) or inside_ui_card))
                )
                kind = "ocr_button" if is_button else "ocr_text"
                anchor = f"{label.casefold()}:{box.cx:.2f}:{box.cy:.2f}"
                handle = "ocr_" + hashlib.blake2s(anchor.encode(), digest_size=5).hexdigest()
                target = _target(handle, kind, label, (box.cx, box.cy, box.w, box.h),
                                 confidence, stamp, ocr.stamp.source_frame + 2 * cadence,
                                 source_frame=ocr.stamp.source_frame)
                if target is not None and all(target.handle_id != item.handle_id for item in targets):
                    targets.append(target)

        if not stable or bootstrap.active or bootstrap.bootstrap_uncertain:
            if (freshness is None and state.reused_picture and state.picture_frame == stamp.frame
                    and not bootstrap.active and not bootstrap.bootstrap_uncertain
                    and not state.scene_cut and not state.death_suspected and not state.respawn_suspected):
                # Legacy producers cannot certify a new static source. Keep
                # their old handles only until the original lease expires.
                targets.extend(target for target in self._entity_targets if target.is_current(stamp))
            return tuple(targets)
        if freshness is None and state.reused_picture:
            targets.extend(target for target in self._entity_targets if target.is_current(stamp))
            return tuple(targets[:_EVIDENCE_BUDGET])
        hazard_ids = {alert[0] for alert in state.ttc_alerts}
        tracked = []
        for entity in state.entities[:_EVIDENCE_BUDGET]:
            if entity.age < 2 or entity.missed:
                continue
            kind = (
                "hero" if entity.eid == state.hero_id else
                "hazard" if entity.eid in hazard_ids or getattr(entity, "is_hazard_candidate", False) else "entity"
            )
            measured_frame = freshness.track_measurement_frame if freshness is not None else stamp.frame
            # A track's motion belongs to its heavy measurement frame, which
            # can precede the final static subframe. Renew visible geometry
            # only; do not copy an old speed onto the current picture stamp.
            measured_speed = (measured_frame == stamp.frame and entity.age >= 3
                              and (state.camera_confidence >= .25 or state.motion_ratio <= .04))
            target = _target(
                f"track_{entity.eid}", kind, kind, (entity.x, entity.y, entity.w, entity.h),
                min(.95, .60 + .055 * entity.age), stamp, stamp.frame + 3 * cadence,
                (entity.vx, entity.vy) if measured_speed else (None, None),
            )
            if target is not None:
                tracked.append(target)
        self._entity_targets = tuple(tracked)
        # Keep the controlled actor available even when the OCR result is dense.
        actor = tuple(target for target in tracked if target.kind == "hero")
        others = tuple(target for target in tracked if target.kind != "hero")
        return (*actor, *targets[:6], *others)[:_EVIDENCE_BUDGET]

    @staticmethod
    def _nearest_threat(state, targets, hero, metrics) -> float | None:
        alerts = [(ttc, eid) for eid, ttc, *_ in state.ttc_alerts if _number(ttc) is not None and ttc >= 0]
        if not alerts:
            return None
        ttc, eid = min(alerts)
        metrics["nearest_ttc_s"] = float(ttc)
        hazard = next((target for target in targets if target.handle_id == f"track_{eid}"), None)
        if hero is not None and hazard is not None:
            metrics.update({"nearest_hazard_dx": hazard.cx - hero.cx, "nearest_hazard_dy": hazard.cy - hero.cy,
                            "nearest_hazard_cx": hazard.cx, "nearest_hazard_cy": hazard.cy})
        return float(ttc)

    def _motion_tiles(self, small_bgr, metrics) -> None:
        if small_bgr is None or not small_bgr.size:
            return
        thumb = cv2.cvtColor(cv2.resize(small_bgr, (24, 16), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        previous, self._previous_thumb = self._previous_thumb, thumb
        if previous is None:
            return
        tiles = cv2.absdiff(previous, thumb).reshape(4, 4, 6, 4).mean(axis=(1, 3))
        for i, cell in enumerate(np.argsort(tiles, axis=None)[-4:][::-1]):
            row, col = divmod(int(cell), 6)
            if tiles[row, col] < 4:
                continue
            metrics[f"motion_x_{i}"] = (col + .5) / 6
            metrics[f"motion_y_{i}"] = (row + .5) / 4
            metrics[f"motion_strength_{i}"] = min(1.0, float(tiles[row, col]) / 45)

    def request(
        self, obs: Any, view: FrameView, small_bgr: np.ndarray | None, progress: tuple[ProgressEvent, ...],
        *, allowed_skills: tuple[str, ...] = SKILL_CATALOG, option_preferences: Mapping[str, float] | None = None,
        include_crops: bool = True,
    ) -> CompileRequest | None:
        image = getattr(obs, "image", None)
        if type(image) is not bytes or not image:
            return None
        stamp = view.stamp
        info = obs.info or {}
        if view.facts["gameplay_confirmed"] != TriState.TRUE:
            category = "menu_ambiguity"
        elif view.facts["animation_active"] == TriState.FALSE:
            category = "static_board"
        else:
            category = "continuous_action"
        crop_start = time.perf_counter()
        crops = select_scored_crops(view, small_bgr) if include_crops else ()
        crop_compute_ms = (time.perf_counter() - crop_start) * 1000
        return CompileRequest(
            f"{stamp.episode_epoch}:{stamp.scene_epoch}:{stamp.frame}", stamp,
            str(info.get("description", ""))[:512], str(info.get("controls", ""))[:512],
            view.viewport, {fact: value.value for fact, value in view.facts.items()},
            tuple(asdict(target) for target in view.targets), tuple(asdict(event) for event in progress[-8:]),
            allowed_skills, crop_boxes=tuple(crop.box for crop in crops),
            image_jpeg=image, capabilities=view.capabilities, scene_hash=self._scene_hash, category=category,
            ledger=view.input_state.get("ledger", {}), crop_witnesses=tuple(asdict(crop) for crop in crops),
            source_timestamp_s=_number(getattr(obs, "elapsed_s", None)), crop_compute_ms=crop_compute_ms,
            evidence={key: view.input_state[key] for key in (
                "verified_controls", "observed_move_key", "move_direction", "grid_evidence", "aim_evidence",
                "drag_evidence", "phase_evidence", "hover_evidence", "drive_evidence", "jump_evidence", "grid_frames",
            ) if key in view.input_state},
            option_preferences=option_preferences or {},
        )


CropBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class ScoredCrop:
    box: CropBox
    reason: str
    score: float
    thumbnail_hash: str


def _bounded_box(box: CropBox, viewport: tuple[int, int]) -> CropBox:
    x0, y0, x1, y1 = box
    width = min(1., max(1.16 * (x1 - x0), 96 / max(96, viewport[0])))
    height = min(1., max(1.16 * (y1 - y0), 96 / max(96, viewport[1])))
    scale = min(1., math.sqrt(.55 / (width * height)))
    width, height = width * scale, height * scale
    left = max(0., min(1. - width, (x0 + x1 - width) / 2))
    top = max(0., min(1. - height, (y0 + y1 - height) / 2))
    return left, top, left + width, top + height


def _around(targets: tuple[TargetHandle, ...], viewport: tuple[int, int]) -> CropBox:
    return _bounded_box((
        min(t.cx - t.w / 2 for t in targets),
        min(t.cy - t.h / 2 for t in targets),
        max(t.cx + t.w / 2 for t in targets),
        max(t.cy + t.h / 2 for t in targets),
    ), viewport)


def _contains(box: CropBox, x: float, y: float) -> bool:
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _iou(first: CropBox, second: CropBox) -> float:
    a = max(0., min(first[2], second[2]) - max(first[0], second[0]))
    b = max(0., min(first[3], second[3]) - max(first[1], second[1]))
    overlap = a * b
    total = (first[2] - first[0]) * (first[3] - first[1]) + (second[2] - second[0]) * (second[3] - second[1])
    return overlap / (total - overlap) if overlap else 0.


def _tiles(gray: np.ndarray) -> np.ndarray:
    return gray.reshape(4, 12, 4, 16).transpose(0, 2, 1, 3).reshape(16, 192)


def _crop_features(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Cap the input to the thumbnail operation even when a caller supplies the original viewport.
    stride = max(1, max(image.shape[:2]) // 320)
    preview = cv2.resize(image[::stride, ::stride], _THUMB_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    values = (_tiles(gray) // 16 + _BIN_OFFSETS).ravel()
    frequencies = np.bincount(values, minlength=256).reshape(16, 16) / 192.
    entropy = -np.sum(frequencies * np.log2(np.maximum(frequencies, 1 / 192)), axis=1) / 4.
    vertical = cv2.absdiff(gray[:, 1:], gray[:, :-1]) > 22
    horizontal = cv2.absdiff(gray[1:, :], gray[:-1, :]) > 22
    edges = np.zeros(gray.shape, dtype=np.uint8)
    edges[:, 1:] = vertical
    edges[1:, :] |= horizontal
    density = _tiles(edges).mean(axis=1)
    structure = (.55 * entropy + .45 * density) * np.where(density > .65, .55, 1.)
    return gray, structure.reshape(4, 4), vertical.mean(axis=0), horizontal.mean(axis=1)


def _grid_lines(signal: np.ndarray, *, min_lines: int = 4) -> tuple[np.ndarray, float] | None:
    peaks = np.flatnonzero(signal >= max(.16, float(signal.mean()) * 1.35))
    if peaks.size < min_lines:
        return None
    runs = np.split(peaks, np.flatnonzero(np.diff(peaks) > 1) + 1)
    centers = np.array([(r[0] + r[-1]) / 2 for r in runs if len(r) <= 3])
    if centers.size < min_lines:
        return None
    gaps = np.diff(centers)
    spacing = float(np.median(gaps))
    if spacing < 2 or np.count_nonzero(np.abs(gaps - spacing) <= max(1., spacing * .24)) < .75 * gaps.size:
        return None
    return centers, spacing


def _grid_span(signal: np.ndarray) -> tuple[float, float] | None:
    lines = _grid_lines(signal)
    if lines is None:
        return None
    centers, spacing = lines
    size = len(signal) + 1
    return (centers[0] - spacing) / size, (centers[-1] + spacing) / size


def _grid_cells(signal: np.ndarray) -> tuple[tuple[float, float], ...]:
    lines = _grid_lines(signal, min_lines=3)
    if lines is None:
        return ()
    centers, spacing = lines
    size = len(signal) + 1
    return tuple(((left + right + 1) / (2 * size), (right - left) / size)
                 for left, right in zip(centers, centers[1:])
                 if abs(right - left - spacing) <= max(1., spacing * .24))


def playfield_click_candidates(
    view: FrameView, picture: np.ndarray | None, effect_frame: int,
) -> tuple[TargetHandle, ...]:
    """Ground exploratory clicks in board cells or current visible objects."""
    stamp = view.stamp
    live = tuple(t for t in view.targets if t.is_current(stamp))
    blocked = tuple(t for t in live if t.kind in {"hero", "hazard", "ocr_button", "ocr_text", "ui_region", "option"})
    regions = []
    if (isinstance(picture, np.ndarray) and picture.dtype == np.uint8 and picture.ndim == 3
            and picture.shape[2] == 3 and min(picture.shape[:2]) >= 3):
        gray, _, columns, rows = _crop_features(picture)
        if view.facts.get("animation_active") != TriState.TRUE:
            regions.extend((x, y, w, h, .8) for y, h in _grid_cells(rows) for x, w in _grid_cells(columns))
    else:
        gray = None
    regions.extend((t.cx, t.cy, t.w, t.h, t.conf) for t in live
                   if t.kind in {"entity", "pickup"} and t.conf >= .75 and t.source_frame == stamp.frame
                   and t.expires_at_frame >= effect_frame)
    if not regions and gray is not None:
        height, width = gray.shape
        edges = cv2.Canny(gray, 35, 85)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = sorted((cv2.boundingRect(contour) for contour in contours), key=lambda box: -box[2] * box[3])
        regions.extend(((x + w / 2) / width, (y + h / 2) / height, w / width, h / height, .7)
                       for x, y, w, h in boxes if min(w, h) >= 3 and w * h <= .12 * width * height)

    candidates = {}
    for x, y, w, h, confidence in regions:
        if not (.08 <= x <= .92 and .08 <= y <= .92 and 0 < w <= .4 and 0 < h <= .4):
            continue
        if any(abs(x - target.cx) <= target.w / 2 + .02 and abs(y - target.cy) <= target.h / 2 + .02
               for target in blocked):
            continue
        # Spatial IDs keep cooldowns stable across small detection jitter and bound per-scene history.
        handle = f"playfield:{int(16 * x)}:{int(16 * y)}"
        candidates.setdefault(handle, TargetHandle(
            handle, "playfield_region", "playfield_region", x, y, w, h, confidence,
            effect_frame, stamp.scene_epoch, stamp.episode_epoch, source_frame=stamp.frame,
        ))
    return tuple(candidates.values())


def _candidate_rois(
    view: FrameView, live: tuple[TargetHandle, ...], columns: np.ndarray, rows: np.ndarray,
    motion: tuple[tuple[float, float, float], ...],
) -> tuple[list[tuple[CropBox, str, float]], CropBox | None]:
    candidates = []
    viewport = view.viewport
    buttons = tuple(t for t in live if t.kind in {"ocr_button", "option"} and t.conf >= .65)[:6]
    text = tuple(t for t in live if t.kind in {"ocr_button", "ocr_text", "option"} and t.conf >= .65)
    titles = tuple(t for t in text if _UI_CUE.search(t.label))[:2]
    if len(buttons) >= 2 and (
        max(t.cy for t in buttons) - min(t.cy for t in buttons) <= .18
        or max(t.cx for t in buttons) - min(t.cx for t in buttons) <= .16
    ):
        modal = _around((*buttons, *titles), viewport)
        if all(_contains(modal, t.cx, t.cy) for t in buttons):
            candidates.append((modal, "modal_ambiguity", 1.))

    for target in buttons:
        button_box = _around((target,), viewport)
        candidates.append((button_box, "ui_navigation", target.conf))
    if len(text) >= 3:
        panel = max(
            (tuple(t for t in text if abs(t.cx - lead.cx) <= .13) for lead in text),
            key=len,
        )
        if len(panel) >= 3 and max(t.cy for t in panel) - min(t.cy for t in panel) >= .12:
            candidates.append((_around(panel, viewport), "ui_navigation", .95))

    grid_x, grid_y = _grid_span(columns), _grid_span(rows)
    if grid_x is not None and grid_y is not None and view.facts.get("animation_active") != TriState.TRUE:
        grid = _bounded_box((grid_x[0], grid_y[0], grid_x[1], grid_y[1]), viewport)
        candidates.append((grid, "static_board", 1.))

    hero = next((t for t in live if t.kind == "hero" and t.conf >= .65), None)
    hazards = [t for t in live if t.kind == "hazard" and t.conf >= .65]
    forced = None
    if hero is not None and hazards:
        x = view.metrics.get("nearest_hazard_cx", hero.cx)
        y = view.metrics.get("nearest_hazard_cy", hero.cy)
        nearest = sorted(hazards, key=lambda t: ((t.cx - x) ** 2 + (t.cy - y) ** 2, t.handle_id))[:3]
        for count in range(len(nearest), 0, -1):
            group = (hero, *nearest[:count])
            hazard_box = _around(group, viewport)
            if all(_contains(hazard_box, t.cx, t.cy) for t in group):
                candidates.append((hazard_box, "dynamic_hazard", 1.))
                if view.facts.get("hazard_imminent") == TriState.TRUE:
                    forced = hazard_box
                break

    for x, y, strength in motion:
        box = _bounded_box((x - .12, y - .14, x + .12, y + .14), viewport)
        candidates.append((box, "dynamic_hazard" if forced is not None else "overview_detail", strength))
    return candidates, forced


def _tile_bounds(box: CropBox, width: int, height: int) -> tuple[int, int, int, int]:
    return int(box[0] * width), int(box[1] * height), math.ceil(box[2] * width), math.ceil(box[3] * height)


def select_scored_crops(view: FrameView, small_bgr: np.ndarray | None) -> tuple[ScoredCrop, ...]:
    """Score bounded evidence regions on the small view; retain their source geometry."""
    if small_bgr is None or getattr(small_bgr, "ndim", 0) != 3 or not small_bgr.size:
        return ()
    gray, structure, columns, rows = _crop_features(small_bgr)
    live = tuple(t for t in view.targets[:32] if t.is_current(view.stamp))
    motion = tuple(
        (x, y, view.metrics.get(f"motion_strength_{index}", .35)) for index in range(4)
        if (x := view.metrics.get(f"motion_x_{index}")) is not None
        and (y := view.metrics.get(f"motion_y_{index}")) is not None
    )
    candidates, forced = _candidate_rois(view, live, columns, rows, motion)
    # Reserve secondary detail for an uncovered tile when the evidence candidates overlap.
    for index in np.argsort(-structure, axis=None, kind="stable")[:6]:
        row, col = divmod(int(index), _GRID_SIDE)
        box = _bounded_box((col / 4, row / 4, (col + 1) / 4, (row + 1) / 4), view.viewport)
        candidates.append((box, "overview_detail", .0))

    receipt = view.input_state.get("ledger", {})
    pointer = view.input_state.get("pointer")
    related_pointer = None
    if (
        receipt.get("last_action") in {"click", "move", "scroll", "drag"} and type(receipt.get("effective_frame")) is int
        and isinstance(pointer, (tuple, list)) and len(pointer) == 2
        and all(type(v) is int for v in pointer) and min(view.viewport) > 0
    ):
        related_pointer = pointer[0] / view.viewport[0], pointer[1] / view.viewport[1]
    ranked = []
    for box, reason, relevance in candidates:
        x0, y0, x1, y1 = _tile_bounds(box, 4, 4)
        visual = float(structure[y0:y1, x0:x1].mean())
        covered = [t for t in live if _contains(box, t.cx, t.cy)]
        words = min(1., sum(t.conf for t in covered if t.kind.startswith("ocr_") or t.kind == "option") / 2)
        objects = min(1., sum(t.conf for t in covered if not t.kind.startswith("ocr_")) / 3)
        novelty = max((change for x, y, change in motion if _contains(box, x, y)), default=0.)
        action = related_pointer is not None and _contains(box, *related_pointer)
        score = .24 * visual + .22 * words + .18 * objects + .16 * novelty + .12 * action + .08 * relevance
        if box == forced:
            ttc = _number(view.metrics.get("nearest_ttc_s"))
            score += max(.65, 1. - ttc) if ttc is not None else .65
        thumb_box = _tile_bounds(box, gray.shape[1], gray.shape[0])
        a, b, c, d = thumb_box
        digest = hashlib.blake2s(gray[b:d, a:c].tobytes(), digest_size=8).hexdigest()
        ranked.append(ScoredCrop(box, reason, score, digest))

    ranked.sort(key=lambda candidate: -candidate.score)
    first = ranked[0]
    options = []
    for a, b in combinations(ranked, 2):
        if forced is not None and a.box != forced and b.box != forced:
            continue
        overlap = _iou(a.box, b.box)
        if overlap > .55:
            continue
        redundancy = a.thumbnail_hash == b.thumbnail_hash or a.reason == b.reason == "overview_detail"
        score = a.score + b.score - .65 * overlap - .15 * redundancy
        # A confirmed hazard stays in the first crop. The modal remains the second if spatially feasible.
        if forced is not None and b.reason == "modal_ambiguity":
            score += 1.
        options.append((score, a, b))
    if not options:
        return (first,)
    _, first, second = max(options, key=lambda result: result[0])
    return first, second


def select_controlled_crops(view: FrameView, small_bgr: np.ndarray | None) -> tuple[CropBox, ...]:
    return tuple(crop.box for crop in select_scored_crops(view, small_bgr))
