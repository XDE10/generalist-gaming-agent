"""Shared deterministic P0 skills using current, verified input capabilities."""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Mapping

from .contracts import ActionProposal, FrameView, TargetHandle, TriState

SKILL_CATALOG: tuple[str, ...] = (
    "observe", "activate_target", "reactive_move", "aim_and_fire", "grid_step", "drag_throw",
)
CLICKABLE_KINDS = {"ocr_button", "ui_region", "entity", "pickup"}
AIMABLE_KINDS = {"entity", "hazard"}
DRAGGABLE_KINDS = {"entity", "pickup", "ui_region"}
MOVE_KEYS = (
    ("ArrowLeft", "a", -1, 0), ("ArrowRight", "d", 1, 0),
    ("ArrowUp", "w", 0, -1), ("ArrowDown", "s", 0, 1),
)
GRID_KEYS = {
    "up": ("ArrowUp", "w"), "down": ("ArrowDown", "s"),
    "left": ("ArrowLeft", "a"), "right": ("ArrowRight", "d"),
}


def can_preserve_inputs(view: FrameView) -> bool:
    safe = view.facts.get("running_program_safe", TriState.UNKNOWN)
    if safe == TriState.TRUE:
        return True
    state = view.input_state
    return safe == TriState.UNKNOWN and all(
        state.get(field) == () and state.get(f"{field}_known", True) is True
        for field in ("keys", "buttons", "program")
    )


def release_inputs(evidence: str, skill_id: str = "") -> ActionProposal:
    return ActionProposal("wait", {"duration_ms": 50, "release_inputs": True}, 1, evidence, skill_id)


def _abstain(skill_id: str, reason: str) -> ActionProposal:
    return ActionProposal("skip", {}, 1, f"abstain:{reason}", skill_id, abstained=True)


def _finite_in_range(value: Any, low: float, high: float) -> bool:
    return type(value) in (int, float) and low <= value <= high


def next_grid_frame(view: FrameView) -> int | None:
    cadence = view.input_state.get("grid_frames", 4)
    if type(cadence) is not int or cadence < 1:
        return None
    return (view.stamp.frame // cadence + 1) * cadence


def program_lease(view: FrameView, tool: str, params: dict[str, Any], effect_frame: int) -> int | None:
    """Return the longest compiled lease across the current and remaining held states."""
    if tool not in ("sequence", "click") or not can_preserve_inputs(view):
        return None
    state = view.input_state
    if any(
        not isinstance(state.get(name), tuple) or state.get(f"{name}_known", True) is not True
        for name in ("keys", "buttons", "program")
    ):
        return None
    try:
        from gga.inputs import Inputs, schedule
        from gga.protocol import validate

        pointer = state.get("pointer")
        held_states = [(state["keys"], state["buttons"], pointer)]
        for step in state["program"]:
            if step.get("x") is not None and step.get("y") is not None:
                pointer = (step["x"], step["y"])
            if step["end_frame"] >= effect_frame:
                held_states.append((step["keys"], step["buttons"], pointer))

        checked = validate(tool, params, *view.viewport)
        compiler = Inputs(SimpleNamespace(viewport=view.viewport))
        worst = 0
        for held_keys, held_buttons, pointer in held_states:
            keys, buttons = set(held_keys), set(held_buttons)
            steps = compiler.steps(tool, checked, baseline=(keys, buttons), physical=(keys, buttons))
            if steps[-1].get("keys") or steps[-1].get("buttons"):
                return None
            starts, end, _ = schedule(steps, effect_frame, keys, buttons, pointer)
            worst = max(worst, max(starts[-1], end) - effect_frame)
    except (ImportError, KeyError, TypeError, ValueError):
        return None
    return worst


class SkillExecutor:
    """Stateless, deterministic P0 skill executor shared identically by Rule and Compiler."""

    def propose(
        self,
        skill_id: str,
        view: FrameView,
        args: Mapping[str, Any] | None = None,
        *,
        target_handle: str | None = None,
        max_frames: int = 4,
    ) -> ActionProposal | None:
        cfg = {} if args is None else args
        commit = cfg.get("max_commit_frames", max_frames)
        if type(max_frames) is not int or max_frames < 1 or type(commit) is not int or commit < 1:
            return _abstain(skill_id, "invalid_lease")
        cap_frames = min(max_frames, commit, 4)

        if skill_id == "observe":
            if not can_preserve_inputs(view):
                return release_inputs("skill:observe:safe_release", skill_id)
            return ActionProposal("skip", {}, cap_frames, "skill:observe", skill_id)

        if skill_id == "activate_target":
            if "mouse" not in view.capabilities:
                return _abstain(skill_id, "no_mouse_capability")
            if cap_frames < 2:
                return _abstain(skill_id, "click_exceeds_lease")
            target = self._resolve_target(view, target_handle)
            if target is None:
                return _abstain(skill_id, "target_missing_or_stale")
            if not self._trusted_target(target, CLICKABLE_KINDS):
                return _abstain(skill_id, "target_untrusted")
            btn = cfg.get("button", "left")
            if btn not in ("left", "right", "middle") or btn not in view.input_state.get("allowed_click_buttons", ("left",)):
                return _abstain(skill_id, "unmapped_button")
            point = self._pointer_location(view, target.cx, target.cy)
            if point is None:
                return _abstain(skill_id, "invalid_viewport")
            return ActionProposal(
                tool="click",
                params={**point, "button": btn},
                lease_frames=2,
                evidence=f"skill:activate_target:{target.handle_id}",
                skill_id="activate_target",
            )

        if skill_id == "reactive_move":
            if view.facts.get("gameplay_confirmed") != TriState.TRUE:
                return _abstain(skill_id, "gameplay_unconfirmed")
            if "keyboard" not in view.capabilities:
                return _abstain(skill_id, "no_keyboard_capability")
            move_keys = view.input_state.get("allowed_move_keys", ())
            if not isinstance(move_keys, (tuple, frozenset)) or not move_keys:
                return _abstain(skill_id, "controls_unmapped")

            hazard_dx = view.metrics.get("nearest_hazard_dx")
            hazard_dy = view.metrics.get("nearest_hazard_dy")
            ttc_s = view.metrics.get("nearest_ttc_s")
            margin = cfg.get("safety_margin", 0.45)
            danger = view.facts.get("hazard_imminent", TriState.UNKNOWN)
            if not _finite_in_range(margin, 0.05, 2.0):
                return _abstain(skill_id, "invalid_safety_margin")
            if danger == TriState.TRUE or _finite_in_range(ttc_s, 0.0, margin):
                if not (
                    _finite_in_range(hazard_dx, -math.inf, math.inf)
                    and _finite_in_range(hazard_dy, -math.inf, math.inf)
                    and -math.inf < hazard_dx < math.inf and -math.inf < hazard_dy < math.inf
                ):
                    return _abstain(skill_id, "hazard_direction_unknown")
                escapes = (
                    (-hazard_dx * dx - hazard_dy * dy, key)
                    for arrows, wasd, dx, dy in MOVE_KEYS
                    for key in (arrows, wasd) if key in move_keys
                )
                strength, key = max(escapes, default=(0.0, ""))
                if strength <= 0:
                    return _abstain(skill_id, "unmapped_escape_key")
                return self._pulse(key, min(cap_frames, 2), "dodge")

            key = view.input_state.get("observed_move_key")
            if danger == TriState.FALSE and key and key in move_keys and cfg.get("key_hint", key) == key:
                if any(key in (arrows, wasd) for arrows, wasd, _, _ in MOVE_KEYS):
                    return self._pulse(key, cap_frames, "local_evidence")
            return _abstain(skill_id, "no_move_evidence")

        if skill_id == "grid_step":
            return self._grid_step(view, cfg, cap_frames)
        if skill_id in ("aim_and_fire", "drag_throw"):
            return self._pointer_skill(skill_id, view, cfg, target_handle, min(max_frames, commit))
        return None

    def _grid_step(self, view: FrameView, cfg: Mapping[str, Any], max_frames: int) -> ActionProposal:
        skill_id = "grid_step"
        if view.facts.get("gameplay_confirmed") != TriState.TRUE or "keyboard" not in view.capabilities:
            return _abstain(skill_id, "keyboard_gameplay_unconfirmed")
        if cfg.get("lockout_safe") is not True or view.facts.get("animation_active") != TriState.FALSE:
            return _abstain(skill_id, "animation_lockout_unverified")
        direction = cfg.get("direction")
        candidates = GRID_KEYS.get(direction, ()) if isinstance(direction, str) else ()
        allowed = view.input_state.get("allowed_move_keys", ())
        key = next((key for key in candidates if key in allowed), None) if isinstance(allowed, (tuple, frozenset)) else None
        if key is None:
            return _abstain(skill_id, "direction_unmapped")
        return self._bounded_sequence(
            skill_id, view, [{"keys": [key], "duration_frames": 1}], max_frames, direction,
        )

    def _pointer_skill(
        self, skill_id: str, view: FrameView, cfg: Mapping[str, Any], target_handle: str | None, max_frames: int,
    ) -> ActionProposal:
        if view.facts.get("gameplay_confirmed") != TriState.TRUE or "mouse" not in view.capabilities:
            return _abstain(skill_id, "mouse_gameplay_unconfirmed")
        allowed = view.input_state.get("allowed_click_buttons", ("left",))
        if not isinstance(allowed, (tuple, frozenset)) or "left" not in allowed:
            return _abstain(skill_id, "left_button_unmapped")
        target = self._resolve_target(view, target_handle)
        effect_frame = next_grid_frame(view)
        if target is None or effect_frame is None or target.expires_at_frame < effect_frame:
            return _abstain(skill_id, "target_missing_or_stale")
        kinds = AIMABLE_KINDS if skill_id == "aim_and_fire" else DRAGGABLE_KINDS
        if not self._trusted_target(target, kinds):
            return _abstain(skill_id, "target_untrusted")

        if skill_id == "aim_and_fire":
            fire = cfg.get("fire_frames")
            prediction = cfg.get("prediction_s", 0.0)
            if type(fire) is not int or not 1 <= fire <= 4 or not _finite_in_range(prediction, 0.0, 0.25):
                return _abstain(skill_id, "invalid_fire_arguments")
            x, y = target.cx, target.cy
            if prediction:
                if not all(type(speed) in (float, int) and -math.inf < speed < math.inf for speed in (target.vx, target.vy)):
                    return _abstain(skill_id, "target_velocity_unknown")
                try:
                    x += target.vx * prediction
                    y += target.vy * prediction
                except OverflowError:
                    return _abstain(skill_id, "target_velocity_unknown")
            point = self._pointer_location(view, x, y)
            if point is None:
                return _abstain(skill_id, "aim_outside_viewport")
            steps = [{**point, "buttons": ["left"], "duration_frames": fire}]
        else:
            dx, dy, hold = cfg.get("dx_norm"), cfg.get("dy_norm"), cfg.get("hold_frames")
            if type(hold) is not int or not 1 <= hold <= 4 or not all(
                _finite_in_range(offset, -0.5, 0.5) for offset in (dx, dy)
            ):
                return _abstain(skill_id, "invalid_drag_arguments")
            start = self._pointer_location(view, target.cx, target.cy)
            end = self._pointer_location(view, target.cx + dx, target.cy + dy)
            if start is None or end is None or start == end:
                return _abstain(skill_id, "drag_geometry_unverified")
            steps = [
                {**start, "buttons": ["left"], "duration_frames": hold},
                {**end, "buttons": ["left"], "duration_frames": 1},
            ]
        return self._bounded_sequence(skill_id, view, steps, max_frames, target.handle_id)

    @staticmethod
    def _bounded_sequence(
        skill_id: str, view: FrameView, steps: list[dict[str, Any]], max_frames: int, evidence: str,
    ) -> ActionProposal:
        neutral = {"keys": [], "buttons": [], "duration_frames": 0}
        # The opening release guarantees a new edge even when the key or button
        # is held at dispatch. The final release also cancels watchdog holds.
        params = {"steps": [neutral, *steps, neutral]}
        effect_frame = next_grid_frame(view)
        lease = None if effect_frame is None else program_lease(view, "sequence", params, effect_frame)
        risk_limit = 8 if view.facts.get("hazard_imminent") == TriState.FALSE else 4
        if lease is None or not 1 <= lease <= min(max_frames, risk_limit):
            return _abstain(skill_id, "irrevocable_prefix_unproven")
        return ActionProposal("sequence", params, lease, f"skill:{skill_id}:{evidence}", skill_id)

    @staticmethod
    def _trusted_target(target: TargetHandle, kinds: set[str]) -> bool:
        return (
            target.kind in kinds and _finite_in_range(target.conf, 0.60, 1.0)
            and all(_finite_in_range(point, 0.0, 1.0) for point in (target.cx, target.cy))
            and all(_finite_in_range(size, 1e-6, 1.0) for size in (target.w, target.h))
        )

    @staticmethod
    def _pointer_location(view: FrameView, x: float, y: float) -> dict[str, int] | None:
        w, h = view.viewport
        if w < 1 or h < 1 or not all(_finite_in_range(point, 0.0, 1.0) for point in (x, y)):
            return None
        return {"x": min(w - 1, int(x * w)), "y": min(h - 1, int(y * h))}

    @staticmethod
    def _pulse(key: str, frames: int, reason: str) -> ActionProposal:
        return ActionProposal(
            tool="sequence",
            params={"steps": [{"keys": [key], "duration_frames": frames}, {"keys": [], "duration_frames": 0}]},
            lease_frames=frames,
            evidence=f"skill:reactive_move:{reason}:{key}",
            skill_id="reactive_move",
        )

    @staticmethod
    def _resolve_target(view: FrameView, handle_id: str | None) -> TargetHandle | None:
        if not handle_id or view.facts.get("target_visible") == TriState.FALSE:
            return None
        matches = [target for target in view.targets if target.handle_id == handle_id and target.is_current(view.stamp)]
        return matches[0] if len(matches) == 1 else None
