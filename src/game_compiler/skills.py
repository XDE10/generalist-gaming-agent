"""Shared deterministic P0 skills using current, verified input capabilities."""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Mapping

from .contracts import ActionProposal, FrameView, TargetHandle, TriState
from .evidence import current_record, verified_control

SKILL_CATALOG: tuple[str, ...] = (
    "observe", "activate_target", "reactive_move", "aim_and_fire", "grid_step", "drag_throw",
    "steer_drive", "platform_jump", "phase_timing", "hover_and_scroll",
)
CLICKABLE_KINDS = {"ocr_button", "ui_region", "entity", "pickup"}
AIMABLE_KINDS = {"entity", "hazard"}
DRAGGABLE_KINDS = {"entity", "pickup", "ui_region"}
ACTOR_KINDS = {"hero", "player_candidate"}
REGION_KINDS = {"region", "ui_region"}
PHASE_SOURCE_KINDS = {"entity", "hazard", "region", "ui_region", "text", "ocr_text"}
HOVER_KINDS = {"ocr_button", "button", "region", "ui_region", "text", "ocr_text"}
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
    timing = program_timing(view, tool, params, effect_frame)
    return timing[0] if timing is not None else None


def program_timing(
    view: FrameView, tool: str, params: dict[str, Any], effect_frame: int,
) -> tuple[int, int] | None:
    """Return the longest lease and the latest frame the action uses its target."""
    if tool not in ("sequence", "click", "scroll", "drag"):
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
        release_only = tool == "sequence" and all(
            not step.get("keys") and not step.get("buttons") and "x" not in step and "y" not in step
            for step in checked["steps"]
        )
        if not release_only and not can_preserve_inputs(view):
            return None
        compiler = Inputs(SimpleNamespace(viewport=view.viewport))
        worst = 0
        target_frame = effect_frame
        for held_keys, held_buttons, pointer in held_states:
            keys, buttons = set(held_keys), set(held_buttons)
            steps = compiler.steps(tool, checked, baseline=(keys, buttons), physical=(keys, buttons))
            if steps[-1].get("keys") or steps[-1].get("buttons"):
                return None
            starts, end, _ = schedule(steps, effect_frame, keys, buttons, pointer)
            worst = max(worst, max(starts[-1], end) - effect_frame)
            if tool == "click":
                # The click fixes its coordinates at button-down. Release does not retarget.
                press = next((start for start, step in zip(starts, steps) if "x" in step and "y" in step), None)
                if press is None:
                    return None
                target_frame = max(target_frame, press)
    except (ImportError, KeyError, TypeError, ValueError):
        return None
    return worst, target_frame if tool == "click" else effect_frame + worst


def _current_evidence(view: FrameView, field: str) -> Mapping[str, Any]:
    return current_record(view.input_state.get(field), field, view.stamp)


def _control_key(view: FrameView, control_id: Any) -> str | None:
    return verified_control(view.input_state, view.stamp, control_id) if isinstance(control_id, str) else None


def _key_steps(holds: list[tuple[str, int]]) -> list[dict[str, Any]]:
    steps = []
    previous = 0
    for until in sorted({frames for _, frames in holds}):
        steps.append({"keys": [key for key, frames in holds if frames > previous],
                      "duration_frames": until - previous})
        previous = until
    return steps


def _predict_phase(samples: Any, phase: str, current_frame: int, needed: int, tolerance: int) -> int | None:
    """Extrapolate the last measured period with an explicit sample-gap error bound."""
    if not isinstance(samples, tuple) or not 4 <= len(samples) <= 8 or any(
        not isinstance(sample, tuple) or len(sample) != 2 or type(sample[0]) is not int
        or sample[0] < 0 or not _finite_in_range(sample[1], -1.0, 1.0)
        for sample in samples
    ):
        return None
    frames, values = zip(*samples)
    if frames[-1] != current_frame or any(a >= b for a, b in zip(frames, frames[1:])):
        return None
    events: list[tuple[int, int]] = []
    if phase == "open_window":
        if not all(value in (0, 1) for value in values):
            return None
        events = [(frames[i], frames[i] - frames[i - 1] - 1)
                  for i in range(1, len(frames)) if values[i - 1] == 0 and values[i] == 1]
    else:
        for i in range(1, len(frames) - 1):
            rise, fall = values[i] - values[i - 1], values[i + 1] - values[i]
            peak = rise > .001 and fall < -.001
            trough = rise < -.001 and fall > .001
            if (peak and phase in ("peak", "falling")) or (trough and phase in ("trough", "rising")):
                gap_error = max(frames[i] - frames[i - 1], frames[i + 1] - frames[i]) - 1
                events.append((frames[i], gap_error))
    if len(events) < 2:
        return None
    periods = [b[0] - a[0] for a, b in zip(events, events[1:])]
    period = periods[-1]
    error = max(gap for _, gap in events) + max(periods) - min(periods)
    if error > tolerance:
        return None
    last = events[-1][0]
    cycles = max(1, (needed - last + period // 2) // period)
    predicted = last + cycles * period
    return predicted if abs(predicted - needed) + error <= tolerance else None


class SkillExecutor:
    """Stateless, deterministic P0 skill executor shared identically by Rule and Compiler."""

    def __init__(self, *, require_online_evidence: bool = False) -> None:
        self._require_online_evidence = require_online_evidence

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
            if self._require_online_evidence and key != _control_key(
                view, f"move_{view.input_state.get('move_direction')}",
            ):
                return _abstain(skill_id, "movement_control_unverified")
            if danger == TriState.FALSE and key and key in move_keys and cfg.get("key_hint", key) == key:
                if any(key in (arrows, wasd) for arrows, wasd, _, _ in MOVE_KEYS):
                    return self._pulse(key, cap_frames, "local_evidence")
            return _abstain(skill_id, "no_move_evidence")

        if skill_id == "grid_step":
            return self._grid_step(view, cfg, cap_frames)
        if skill_id in ("aim_and_fire", "drag_throw"):
            return self._pointer_skill(skill_id, view, cfg, target_handle, min(max_frames, commit))
        if skill_id == "steer_drive":
            return self._steer_drive(view, cfg, target_handle, cap_frames)
        if skill_id == "platform_jump":
            return self._platform_jump(view, cfg, target_handle, cap_frames)
        if skill_id == "phase_timing":
            return self._phase_timing(view, cfg, target_handle, cap_frames)
        if skill_id == "hover_and_scroll":
            return self._hover_and_scroll(view, cfg, target_handle, cap_frames)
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
        verified = _control_key(view, f"move_{direction}")
        proof = _current_evidence(view, "grid_evidence")
        if self._require_online_evidence and (
                verified not in candidates or direction not in proof.get("directions", ())
                or not self._live_target(view, proof.get("actor_handle"), ACTOR_KINDS)):
            return _abstain(skill_id, "current_grid_neighbor_unverified")
        if verified in candidates:
            candidates = (verified,)
        key = next((key for key in candidates if key in allowed), None) if isinstance(allowed, (tuple, frozenset)) else None
        if key is None:
            return _abstain(skill_id, "direction_unmapped")
        return self._bounded_sequence(
            skill_id, view, [{"keys": [key], "duration_frames": 1}], max_frames, direction,
        )

    def _steer_drive(
        self, view: FrameView, cfg: Mapping[str, Any], target_handle: str | None, max_frames: int,
    ) -> ActionProposal:
        skill_id = "steer_drive"
        if not self._has_confirmed_keyboard(view) or view.facts.get("hazard_imminent") != TriState.FALSE:
            return _abstain(skill_id, "driving_safety_unconfirmed")
        proof = _current_evidence(view, "drive_evidence")
        lane = proof.get("lane_handle")
        if (target_handle is not None and target_handle != lane
                or not self._live_target(view, lane, REGION_KINDS)
                or not self._live_target(view, proof.get("vehicle_handle"), ACTOR_KINDS | {"entity"})):
            return _abstain(skill_id, "vehicle_or_lane_unverified")
        sign, confirmed = proof.get("steer_sign"), proof.get("steering_confirmed")
        lane_error, heading_error = proof.get("lane_error"), proof.get("heading_error")
        safe_frames = proof.get("safe_frames")
        if (
            type(sign) is not int or sign not in (-1, 1) or type(confirmed) is not bool
            or not all(_finite_in_range(n, -1.0, 1.0) for n in (lane_error, heading_error))
            or type(safe_frames) is not int or safe_frames < 1
        ):
            return _abstain(skill_id, "steering_calibration_unverified")

        steering = cfg.get("steering")
        throttle, brake = cfg.get("throttle", "coast"), cfg.get("brake", "none")
        horizon, curvature = cfg.get("horizon_frames", 2), cfg.get("curvature_goal", "hold")
        if (
            steering not in ("left", "neutral", "right") or throttle not in ("coast", "low", "medium", "high")
            or brake not in ("none", "light", "firm") or (throttle != "coast" and brake != "none")
            or type(horizon) is not int or not 1 <= horizon <= 4
            or curvature not in ("reduce", "hold", "increase")
        ):
            return _abstain(skill_id, "invalid_drive_arguments")
        cap = min(horizon, max_frames, 4 if confirmed else 1)
        error = 0.7 * lane_error + 0.3 * heading_error
        direction = "neutral" if abs(error) < 0.05 else "left" if error < 0 else "right"
        if steering != direction:
            return _abstain(skill_id, "steering_conflicts_with_lane_evidence")
        holds = []
        if direction != "neutral":
            key_direction = "left" if error * sign < 0 else "right"
            key = _control_key(view, proof.get(f"{key_direction}_control_id"))
            if key is None:
                return _abstain(skill_id, "steering_control_unmapped")
            gain = {"reduce": 0.75, "hold": 1.0, "increase": 1.25}[curvature]
            holds.append((key, max(1, min(cap, math.ceil(abs(error) * gain * cap)))))
        if throttle != "coast" or brake != "none":
            control = "throttle" if brake == "none" else "brake"
            key = _control_key(view, proof.get(f"{control}_control_id"))
            power = {"low": 1, "medium": 2, "high": 4, "light": 1, "firm": 2}
            if not confirmed or key is None or any(key == held for held, _ in holds):
                return _abstain(skill_id, "drive_control_unverified")
            holds.append((key, min(cap, power[throttle if brake == "none" else brake])))
        if not holds:
            return _abstain(skill_id, "no_drive_correction")
        return self._bounded_sequence(skill_id, view, _key_steps(holds), min(cap, safe_frames), direction)

    def _platform_jump(
        self, view: FrameView, cfg: Mapping[str, Any], target_handle: str | None, max_frames: int,
    ) -> ActionProposal:
        skill_id = "platform_jump"
        if not self._has_confirmed_keyboard(view) or view.facts.get("on_ground") != TriState.TRUE:
            return _abstain(skill_id, "ground_contact_unconfirmed")
        proof = _current_evidence(view, "jump_evidence")
        if (
            target_handle != proof.get("platform_handle") or not self._live_target(view, target_handle, REGION_KINDS | {"platform"})
            or not self._live_target(view, proof.get("actor_handle"), ACTOR_KINDS)
            or proof.get("reachable") is not True or proof.get("landing_safe") is not True
        ):
            return _abstain(skill_id, "landing_path_unverified")
        style, lateral = cfg.get("jump_style"), cfg.get("lateral_direction", "none")
        control = cfg.get("jump_control_id")
        air_budget, air_frames = cfg.get("max_air_frames", 8), proof.get("air_frames")
        if (
            style not in ("tap", "hold_short", "hold_long") or lateral not in ("none", "left", "right")
            or type(cfg.get("require_landing", True)) is not bool or type(air_budget) is not int
            or not 1 <= air_budget <= 16 or type(air_frames) is not int or not 1 <= air_frames <= air_budget
        ):
            return _abstain(skill_id, "jump_horizon_unverified")
        key = _control_key(view, control) if control == proof.get("jump_control_id") else None
        holds = proof.get("hold_frames")
        duration = holds.get(style) if isinstance(holds, Mapping) else None
        allowed = {"tap": (1,), "hold_short": (2, 3), "hold_long": (3, 4)}[style]
        if key is None or type(duration) is not int or duration not in allowed or duration > air_frames:
            return _abstain(skill_id, "jump_control_unverified")
        commands = [(key, duration)]
        if lateral != "none":
            side = _control_key(view, proof.get(f"{lateral}_control_id"))
            lateral_safe = proof.get("lateral_safe", ())
            if not isinstance(lateral_safe, (tuple, frozenset)) or lateral not in lateral_safe or side is None or side == key:
                return _abstain(skill_id, "lateral_jump_unverified")
            commands.append((side, min(2, duration)))
        return self._bounded_sequence(skill_id, view, _key_steps(commands), max_frames, style)

    def _phase_timing(
        self, view: FrameView, cfg: Mapping[str, Any], target_handle: str | None, max_frames: int,
    ) -> ActionProposal:
        skill_id = "phase_timing"
        if not self._has_confirmed_keyboard(view):
            return _abstain(skill_id, "keyboard_gameplay_unconfirmed")
        proof = _current_evidence(view, "phase_evidence")
        source = self._live_target(view, target_handle, PHASE_SOURCE_KINDS)
        if source is None or target_handle != proof.get("phase_source"):
            return _abstain(skill_id, "phase_source_unverified")
        control, action = cfg.get("action_control_id"), cfg.get("action_kind")
        phase = cfg.get("target_phase")
        tolerance, wait_limit = cfg.get("tolerance_frames", 1), cfg.get("max_wait_frames", 8)
        key = _control_key(view, control) if control == proof.get("action_control_id") else None
        frame, effect = view.stamp.frame, next_grid_frame(view)
        latency, source_frame = proof.get("latency_frames"), proof.get("source_frame")
        cadence = view.input_state.get("grid_frames", 4)
        if (key is None or effect is None or type(source_frame) is not int or type(latency) is not int
                or latency != (source_frame // cadence + 1) * cadence - source_frame):
            return _abstain(skill_id, "phase_control_or_latency_unverified")
        if self._require_online_evidence and phase != proof.get("target_phase"):
            return _abstain(skill_id, "phase_target_changed")
        if (
            action not in ("tap", "release", "confirm") or phase not in ("rising", "peak", "falling", "trough", "open_window")
            or type(tolerance) is not int or not 0 <= tolerance <= 2
            or type(wait_limit) is not int or not 1 <= wait_limit <= 40
        ):
            return _abstain(skill_id, "invalid_phase_arguments")
        if action == "release" and not self._can_release_key(view, key, effect):
            return _abstain(skill_id, "phase_release_state_unverified")
        keys = [] if action == "release" else [key]
        proposal = self._bounded_sequence(skill_id, view, [{"keys": keys, "duration_frames": 1}], max_frames, phase)
        if proposal.abstained:
            return proposal
        # For a one-frame tap, any conflict-induced lease extension also delays the press.
        last_possible_start = effect + proposal.lease_frames - 1
        predictions = {
            _predict_phase(proof.get("samples"), phase, source_frame, start + 1, tolerance)
            for start in range(effect, last_possible_start + 1)
        }
        if None in predictions or len(predictions) != 1 or source.expires_at_frame < last_possible_start:
            return _abstain(skill_id, "phase_window_unproven")
        predicted = next(iter(predictions))
        if not 0 < predicted - frame <= wait_limit:
            return _abstain(skill_id, "phase_window_outside_horizon")
        return proposal

    def _hover_and_scroll(
        self, view: FrameView, cfg: Mapping[str, Any], target_handle: str | None, max_frames: int,
    ) -> ActionProposal:
        skill_id = "hover_and_scroll"
        if "mouse" not in view.capabilities or view.input_state.get("pointer_known") is not True:
            return _abstain(skill_id, "pointer_state_unverified")
        proof = _current_evidence(view, "hover_evidence")
        target = self._live_target(view, target_handle, HOVER_KINDS)
        if (
            target is None or target_handle != proof.get("target_handle") or proof.get("hover_safe") is not True
            or not (0.06 <= target.cx <= 0.94 and 0.06 <= target.cy <= 0.94)
        ):
            return _abstain(skill_id, "hover_target_unverified")
        point = self._pointer_location(view, target.cx, target.cy)
        operation, dwell = cfg.get("operation"), cfg.get("hover_observe_frames", 2)
        if (
            point is None or operation not in ("hover", "scroll_up", "scroll_down")
            or type(dwell) is not int or not 1 <= dwell <= 4
            or cfg.get("scroll_extent", "small") != "small"
            or cfg.get("expected_reveal", "none") not in ("tooltip", "highlight", "page_change", "none")
        ):
            return _abstain(skill_id, "invalid_hover_arguments")
        if operation == "hover":
            return self._bounded_sequence(
                skill_id, view, [{**point, "duration_frames": min(dwell, max_frames)}], max_frames, target.handle_id,
            )
        direction = "up" if operation == "scroll_up" else "down"
        if proof.get("scrollable") is not True or proof.get(f"can_scroll_{direction}") is not True:
            return _abstain(skill_id, "scroll_container_unverified")
        effect = next_grid_frame(view)
        params = {**point, "dy": -100 if direction == "up" else 100}
        lease = None if effect is None else program_lease(view, "scroll", params, effect)
        if lease is None or lease > 1:
            return _abstain(skill_id, "scroll_prefix_unproven")
        return ActionProposal("scroll", params, 1, f"skill:{skill_id}:{operation}:{target.handle_id}", skill_id)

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
        field = "aim_evidence" if skill_id == "aim_and_fire" else "drag_evidence"
        if self._require_online_evidence and target_handle not in _current_evidence(view, field).get("handles", ()):
            return _abstain(skill_id, "current_pointer_affordance_unverified")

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
                    if self._require_online_evidence and type(target.source_frame) is int:
                        prediction = max(prediction, (effect_frame - target.source_frame) / 20)
                        if prediction > .25:
                            return _abstain(skill_id, "target_prediction_too_far")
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
    def _has_confirmed_keyboard(view: FrameView) -> bool:
        return "keyboard" in view.capabilities and view.facts.get("gameplay_confirmed") == TriState.TRUE

    @classmethod
    def _live_target(cls, view: FrameView, handle: str | None, kinds: set[str]) -> TargetHandle | None:
        target = cls._resolve_target(view, handle)
        effect = next_grid_frame(view)
        if target is None or effect is None or target.expires_at_frame < effect or not cls._trusted_target(target, kinds):
            return None
        source_frame = getattr(target, "source_frame", None)
        if source_frame is not None and (type(source_frame) is not int or not 0 <= source_frame <= view.stamp.frame):
            return None
        return target

    @staticmethod
    def _can_release_key(view: FrameView, key: str, effect: int) -> bool:
        state = view.input_state
        program = state.get("program")
        if (
            state.get("keys") != (key,) or state.get("buttons") != () or not isinstance(program, tuple)
            or any(state.get(f"{field}_known", True) is not True for field in ("keys", "buttons", "program"))
        ):
            return False
        if not program:
            return True
        active_steps = [
            step for step in program if isinstance(step, Mapping) and type(step.get("start_frame")) is int
            and type(step.get("end_frame")) is int and step["start_frame"] < effect <= step["end_frame"]
        ]
        return bool(active_steps) and all(
            step.get("keys") == (key,) and step.get("buttons") == () for step in active_steps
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


_MOUSE_BUTTONS = ("left", "middle", "right")


def _animation_clear(view: FrameView) -> bool:
    return view.facts.get("animation_active") == TriState.FALSE


def _real(value: Any) -> float | None:
    if type(value) not in (int, float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _pixel(view: FrameView, x: float, y: float) -> tuple[int, int] | None:
    width, height = view.viewport
    if type(width) is not int or type(height) is not int or width < 1 or height < 1:
        return None
    ax, ay = _real(x), _real(y)
    if ax is None or ay is None:
        return None
    return int(min(width - 1, max(0, round(ax)))), int(min(height - 1, max(0, round(ay))))


def _accepted_key(key: Any) -> bool:
    if not isinstance(key, str) or not key:
        return False
    try:
        from gga.protocol import valid_key
    except ImportError:
        return len(key) <= 32
    return valid_key(key)


def _button_allowed(view: FrameView, button: str) -> bool:
    if button not in _MOUSE_BUTTONS or "mouse" not in view.capabilities:
        return False
    allowed = view.input_state.get("allowed_click_buttons", ("left",))
    return isinstance(allowed, (tuple, frozenset, list, set)) and button in allowed


def _key_allowed(view: FrameView, key: str, *, movement: bool = False) -> bool:
    if "keyboard" not in view.capabilities or not _accepted_key(key):
        return False
    if not movement:
        return True
    allowed = view.input_state.get("allowed_move_keys")
    if isinstance(allowed, (tuple, frozenset, list, set)) and allowed:
        return key in allowed
    return True


def _hold_frames(value: Any, limit: int) -> int | None:
    return value if type(value) is int and 1 <= value <= limit else None


def _release_step() -> dict[str, Any]:
    return {"keys": [], "buttons": [], "duration_frames": 0}


def _held_step(
    keys: list[str], buttons: list[str], frames: int, point: tuple[int, int] | None = None,
) -> dict[str, Any]:
    step: dict[str, Any] = {"keys": list(keys), "buttons": list(buttons), "duration_frames": frames}
    if point is not None:
        step["x"], step["y"] = point
    return step


def _commit_sequence(
    view: FrameView,
    steps: list[dict[str, Any]],
    skill_id: str,
    state: Any,
    verified_controls: Mapping[str, Any] | None,
) -> ActionProposal:
    """Validate one complete sequence, then keep it only if the shield does too."""
    if not _animation_clear(view):
        return _abstain(skill_id, "animation_lock")
    width, height = view.viewport
    if type(width) is not int or type(height) is not int or width < 1 or height < 1:
        return _abstain(skill_id, "invalid_viewport")
    try:
        from gga.protocol import validate

        checked = validate("sequence", {"steps": steps}, width, height)
    except (ImportError, TypeError, ValueError):
        return _abstain(skill_id, "protocol_rejected")
    lease = sum(int(step.get("duration_frames") or 0) for step in checked["steps"])
    proposal = ActionProposal("sequence", checked, max(1, lease), f"skill:{skill_id}:composite", skill_id)
    if state is None:
        return proposal
    from .safety_shield import SafetyShield

    filtered = SafetyShield.filter(view, state, proposal, {} if verified_controls is None else verified_controls)
    if filtered is None:
        return _abstain(skill_id, "shield_rejected")
    if filtered.tool != proposal.tool or filtered.action_params() != proposal.action_params():
        return filtered
    return proposal


def compose_move_aim_fire(
    view: FrameView,
    x: float,
    y: float,
    *,
    move_key: str | None = None,
    button: str = "left",
    hold_frames: int = 2,
    state: Any = None,
    verified_controls: Mapping[str, Any] | None = None,
) -> ActionProposal:
    """One sequence: keyboard movement, pointer aim, button hold, then a clean release."""
    skill_id = "compose_move_aim_fire"
    hold = _hold_frames(hold_frames, 2)
    point = _pixel(view, x, y)
    keys = [move_key] if move_key else []
    if (
        hold is None or point is None or not _button_allowed(view, button)
        or (move_key is not None and not _key_allowed(view, move_key, movement=True))
    ):
        return _abstain(skill_id, "invalid_move_aim_fire")
    steps = [_held_step(keys, [button], hold, point), _release_step()]
    return _commit_sequence(view, steps, skill_id, state, verified_controls)


def compose_hover_key(
    view: FrameView,
    x: float,
    y: float,
    key: str,
    *,
    hold_frames: int = 1,
    state: Any = None,
    verified_controls: Mapping[str, Any] | None = None,
) -> ActionProposal:
    """One sequence: pointer hover and a keyboard tap together, then release both."""
    skill_id = "compose_hover_key"
    hold = _hold_frames(hold_frames, 2)
    point = _pixel(view, x, y)
    if hold is None or point is None or "mouse" not in view.capabilities or not _key_allowed(view, key):
        return _abstain(skill_id, "invalid_hover_key")
    steps = [_held_step([key], [], hold, point), _release_step()]
    return _commit_sequence(view, steps, skill_id, state, verified_controls)


def compose_press_release_edge(
    view: FrameView,
    *,
    key: str | None = None,
    button: str | None = None,
    hold_frames: int = 2,
    state: Any = None,
    verified_controls: Mapping[str, Any] | None = None,
) -> ActionProposal:
    """Press, hold, and release as three explicit edges in one sequence."""
    skill_id = "compose_press_release_edge"
    hold = _hold_frames(hold_frames, 4)
    keys = [key] if key else []
    buttons = [button] if button else []
    if (
        hold is None or not (keys or buttons)
        or (key is not None and not _key_allowed(view, key))
        or (button is not None and not _button_allowed(view, button))
    ):
        return _abstain(skill_id, "invalid_press_release")
    steps = [_held_step(keys, buttons, 1), _held_step(keys, buttons, hold), _release_step()]
    return _commit_sequence(view, steps, skill_id, state, verified_controls)


def compose_drag_hold(
    view: FrameView,
    x: float,
    y: float,
    x2: float,
    y2: float,
    *,
    button: str = "left",
    hold_frames: int = 2,
    state: Any = None,
    verified_controls: Mapping[str, Any] | None = None,
) -> ActionProposal:
    """Press, move while the button stays down, and release in one sequence."""
    skill_id = "compose_drag_hold"
    hold = _hold_frames(hold_frames, 4)
    start, end = _pixel(view, x, y), _pixel(view, x2, y2)
    if hold is None or start is None or end is None or start == end or not _button_allowed(view, button):
        return _abstain(skill_id, "invalid_drag_hold")
    steps = [
        _held_step([], [button], hold, start),
        _held_step([], [button], 1, end),
        _release_step(),
    ]
    return _commit_sequence(view, steps, skill_id, state, verified_controls)
