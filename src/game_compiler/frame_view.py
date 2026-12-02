"""Build immutable compiler observations from the agent's public perception."""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict
from typing import Any

import cv2
import numpy as np

from .contracts import CompileRequest, FrameStamp, FrameView, TargetHandle, TriState
from .progress import ProgressEvent
from .skills import SKILL_CATALOG

_MOUSE = re.compile(r"\b(?:mouse|cursor|pointer|click|drag)\b", re.I)
_KEYBOARD = re.compile(r"\b(?:key(?:s|board)?|press|wasd|arrows?|space|enter)\b", re.I)
_ARROWS = re.compile(r"\b(?:arrow\s*keys?|arrows)\b", re.I)
_DIRECTIONS = r"up|down|left|right"
_RESTRICTED_ARROWS = re.compile(
    rf"\b((?:{_DIRECTIONS})(?:\s*(?:[/,]|and|or)\s*(?:{_DIRECTIONS}))*)\s+"
    r"(?:arrows?|keys?|move|steer|slide|turn)\b", re.I,
)
_MENU_ONLY = re.compile(r"\b(?:to (?:start|begin|restart|retry)|play\s+button|start\s+menu)\b", re.I)
_MENU_LABEL = re.compile(
    r"\b(?:play|start|begin|enter|continue|retry|restart|launch|deploy|cast off|muster|stoke|go)\b", re.I,
)
_EVIDENCE_BUDGET = 12
_PROGRAM_BUDGET = 16


def _controls(brief: str, *, gameplay: bool = False) -> tuple[frozenset[str], tuple[str, ...]]:
    if gameplay:
        brief = " ".join(clause for clause in re.split(r"[.!?;]", brief) if not _MENU_ONLY.search(clause))
    keys = []
    restricted = _RESTRICTED_ARROWS.findall(brief)
    arrows = {key.capitalize() for group in restricted for key in re.findall(_DIRECTIONS, group, re.I)}
    arrows.update(key.capitalize() for key in re.findall(r"\bArrow(Up|Down|Left|Right)\b", brief, re.I))
    if not arrows and _ARROWS.search(brief):
        arrows.update(("Up", "Down", "Left", "Right"))
    keys.extend(f"Arrow{direction}" for direction in ("Up", "Down", "Left", "Right") if direction in arrows)
    if re.search(r"\bwasd\b", brief, re.I):
        keys.extend(("w", "s", "a", "d"))
    capabilities = set()
    if keys or _KEYBOARD.search(brief):
        capabilities.add("keyboard")
    if _MOUSE.search(brief):
        capabilities.add("mouse")
    return frozenset(capabilities), tuple(keys)


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float, np.floating)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _target(handle_id, kind, label, position, confidence, stamp, expires, velocity=(None, None)):
    cx, cy, width, height = map(_number, position)
    if (None in (cx, cy, width, height) or not 0.0 <= cx <= 1.0 or not 0.0 <= cy <= 1.0
            or not 0.0 < width <= 1.0 or not 0.0 < height <= 1.0):
        return None
    return TargetHandle(
        handle_id, kind, label[:96], cx, cy, width, height, confidence, expires,
        stamp.scene_epoch, stamp.episode_epoch, vx=_number(velocity[0]), vy=_number(velocity[1]),
    )


class FrameViewBuilder:
    """Track scene generations, exact input knowledge and bounded visual evidence."""

    def __init__(self) -> None:
        self._brief: str | None = None
        self.reset()

    def reset(self) -> None:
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
        small_bgr: np.ndarray | None = None, *, plan_failed: bool = False,
    ) -> FrameView:
        info = obs.info or {}
        frame = int(obs.frame or 0)
        viewport = int(info.get("width", state.width)), int(info.get("height", state.height))
        cadence = max(1, int(info.get("grid_frames", 4)))
        is_current = state.picture_frame == frame
        generation = (ledger.episode_epoch, ledger.epoch, bootstrap.menu_generation, bootstrap.active,
                      bootstrap.bootstrap_uncertain, state.death_suspected, state.respawn_suspected)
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
        if cut:
            self._last_scene_cut = frame
        stamp = FrameStamp(ledger.episode_epoch, self._scene_epoch, frame)

        brief = str(info.get("controls", ""))[:1024]
        if brief != self._brief:
            self._brief = brief
            self._capabilities, self._move_keys = _controls(brief)
            self._play_capabilities, self._play_move_keys = _controls(brief, gameplay=True)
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
            metrics["motion_evidence"] = float(not state.reused_picture)
            if not changed and not state.reused_picture:
                # A key pulse can be ignored by a game while its previous step still animates.
                if state.motion_ratio <= 0.012:
                    self._quiet_samples += 1
                    if self._quiet_samples >= 2:
                        self._animation = TriState.FALSE
                else:
                    self._quiet_samples = 0
                    self._animation = TriState.TRUE if state.motion_ratio >= 0.025 else TriState.UNKNOWN
            self._motion_tiles(small_bgr, metrics)

        stable = is_current and not state.scene_cut and not state.death_suspected
        confirmed = stable and not bootstrap.active and not bootstrap.bootstrap_uncertain
        capabilities = self._capabilities if not confirmed else self._play_capabilities
        move_keys = self._move_keys if not confirmed else self._play_move_keys
        targets = self._targets(state, ocr_result, bootstrap, stamp, cadence, stable)
        hero = next((target for target in targets if target.kind == "hero"), None)
        if hero is not None:
            metrics.update({"hero_cx": hero.cx, "hero_cy": hero.cy})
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

        facts = {
            "gameplay_confirmed": TriState.TRUE if confirmed else TriState.UNKNOWN,
            "hazard_imminent": hazard_imminent,
            "animation_active": self._animation if stable else TriState.UNKNOWN,
            "hero_locked": TriState.TRUE if hero is not None else TriState.UNKNOWN,
            "target_visible": TriState.TRUE if targets else TriState.UNKNOWN,
            "target_resolved": TriState.UNKNOWN,
            "scene_changed": TriState.TRUE if changed else TriState.FALSE,
            "plan_failed": TriState.TRUE if plan_failed else TriState.FALSE,
            "running_program_safe": running_safe,
        }
        input_state = {
            "keys": keys, "buttons": buttons, "pointer": post.pointer if post.pointer_known else None,
            "program": program, "running_tool": self._running_tool, "grid_frames": cadence,
            "keys_known": post.keys_known, "buttons_known": post.buttons_known,
            "pointer_known": post.pointer_known, "program_known": program is not None,
            "allowed_move_keys": move_keys, "allowed_click_buttons": ("left",),
        }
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

    def _targets(self, state, ocr, bootstrap, stamp, cadence, stable) -> tuple[TargetHandle, ...]:
        targets = []
        if (stable and ocr is not None and ocr.stamp.episode_epoch == stamp.episode_epoch
                and ocr.stamp.menu_epoch == bootstrap.menu_generation
                and self._scene_start <= ocr.stamp.source_frame <= stamp.frame
                and stamp.frame - ocr.stamp.source_frame <= 2 * cadence):
            for box in ocr.boxes[:_EVIDENCE_BUDGET]:
                confidence = _number(box.conf)
                label = box.text.strip()
                if confidence is None or not .65 <= confidence <= 1 or not label:
                    continue
                kind = "ocr_button" if _MENU_LABEL.search(label) else "ocr_text"
                anchor = f"{label.casefold()}:{box.cx:.2f}:{box.cy:.2f}"
                handle = "ocr_" + hashlib.blake2s(anchor.encode(), digest_size=5).hexdigest()
                target = _target(handle, kind, label, (box.cx, box.cy, box.w, box.h),
                                 confidence, stamp, ocr.stamp.source_frame + 2 * cadence)
                if target is not None and all(target.handle_id != item.handle_id for item in targets):
                    targets.append(target)

        if not stable or bootstrap.active or bootstrap.bootstrap_uncertain:
            return tuple(targets)
        if state.reused_picture:
            targets.extend(target for target in self._entity_targets if target.is_current(stamp))
            return tuple(targets[:_EVIDENCE_BUDGET])
        hazard_ids = {alert[0] for alert in state.ttc_alerts}
        tracked = []
        for entity in state.entities[:_EVIDENCE_BUDGET]:
            if entity.age < 2 or entity.missed:
                continue
            kind = (
                "hero" if entity.eid == state.hero_id else
                "hazard" if entity.eid in hazard_ids else "entity"
            )
            target = _target(
                f"track_{entity.eid}", kind, kind, (entity.x, entity.y, entity.w, entity.h),
                min(.95, .60 + .055 * entity.age), stamp, stamp.frame + 3 * cadence, (entity.vx, entity.vy),
            )
            if target is not None:
                tracked.append(target)
        self._entity_targets = tuple(tracked)
        return tuple((*targets, *tracked)[:_EVIDENCE_BUDGET])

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

    def request(
        self, obs: Any, view: FrameView, small_bgr: np.ndarray | None, progress: tuple[ProgressEvent, ...],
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
        return CompileRequest(
            f"{stamp.episode_epoch}:{stamp.scene_epoch}:{stamp.frame}", stamp,
            str(info.get("description", ""))[:512], str(info.get("controls", ""))[:512],
            view.viewport, {fact: value.value for fact, value in view.facts.items()},
            tuple(asdict(target) for target in view.targets), tuple(asdict(event) for event in progress[-8:]),
            SKILL_CATALOG, crop_boxes=select_controlled_crops(view, small_bgr),
            image_jpeg=image, capabilities=view.capabilities, scene_hash=self._scene_hash, category=category,
        )


def _around(targets: tuple[TargetHandle, ...]) -> tuple[float, float, float, float]:
    left = min(t.cx - t.w / 2 for t in targets)
    top = min(t.cy - t.h / 2 for t in targets)
    right = max(t.cx + t.w / 2 for t in targets)
    bottom = max(t.cy + t.h / 2 for t in targets)
    x_padding = max(.035, (.22 - (right - left)) / 2)
    y_padding = max(.035, (.22 - (bottom - top)) / 2)
    return max(0., left - x_padding), max(0., top - y_padding), min(1., right + x_padding), min(1., bottom + y_padding)


def _intersects(first, second) -> bool:
    return max(first[0], second[0]) < min(first[2], second[2]) and max(first[1], second[1]) < min(first[3], second[3])


def select_controlled_crops(
    view: FrameView, small_bgr: np.ndarray | None,
) -> tuple[tuple[float, float, float, float], ...]:
    """Select at most two disjoint evidence crops with no game-specific coordinates."""
    if small_bgr is None or getattr(small_bgr, "ndim", 0) != 3 or not small_bgr.size:
        return ()
    live = [target for target in view.targets if target.is_current(view.stamp)]
    candidates = []
    if view.facts.get("gameplay_confirmed") != TriState.TRUE:
        menus = sorted((target for target in live if target.kind == "ocr_button" and target.conf >= .65),
                       key=lambda target: (-target.conf, target.handle_id))
        candidates.extend(_around((target,)) for target in menus)
    else:
        hero = next((target for target in live if target.kind == "hero"), None)
        hazards = [target for target in live if target.kind == "hazard"]
        if hero is not None:
            x = view.metrics.get("nearest_hazard_cx", hero.cx)
            y = view.metrics.get("nearest_hazard_cy", hero.cy)
            nearest = min(hazards, key=lambda target: (target.cx - x) ** 2 + (target.cy - y) ** 2,
                          default=None)
            candidates.append(_around((hero, nearest) if nearest is not None else (hero,)))
    for index in range(4):
        x = view.metrics.get(f"motion_x_{index}")
        y = view.metrics.get(f"motion_y_{index}")
        if x is not None and y is not None:
            candidates.append((max(0., x - .125), max(0., y - .15), min(1., x + .125), min(1., y + .15)))

    selected = []
    for candidate in candidates:
        if not any(_intersects(candidate, previous) for previous in selected):
            selected.append(candidate)
        if len(selected) == 2:
            break
    return tuple(selected)
