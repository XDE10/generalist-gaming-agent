"""Frame-addressed behavior planners for the GGA action protocol."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from math import copysign, hypot, isfinite, sqrt
from numbers import Integral, Real
from typing import Any

import numpy as np

from .contracts import ActionProposal


@dataclass(frozen=True)
class BehaviorPlan(ActionProposal):
    """Action proposal with planner metadata kept outside the wire parameters."""

    reason: str = ""
    hold_frames: int = 0
    scheduled_start_frame: int | None = None
    actual_start_frame: float | None = None
    expected_end_frame: float | None = None
    timing_error_frames: float | None = None
    intercept_time_frames: float | None = None
    lead_xy: tuple[float, float] | None = None
    candidate_id: str | None = None


def _skip(reason: str) -> BehaviorPlan:
    return BehaviorPlan("skip", {}, 1, f"abstain:{reason}", abstained=True, reason=reason)


def _sequence(steps: list[dict[str, Any]], hold: int, reason: str, **metadata: Any) -> BehaviorPlan:
    lease = sum(step["duration_frames"] for step in steps)
    return BehaviorPlan("sequence", {"steps": steps}, lease, f"cpg_v3:{reason}",
                        reason=reason, hold_frames=hold, **metadata)


def _click(x: int, y: int, reason: str, **metadata: Any) -> BehaviorPlan:
    return BehaviorPlan("click", {"x": x, "y": y, "button": "left"}, 1, f"cpg_v3:{reason}",
                        reason=reason, hold_frames=1, **metadata)


def _verified_keymap(verified_controls: Mapping[str, Any]) -> dict[str, str]:
    controls = verified_controls.get("controls", verified_controls)
    if not isinstance(controls, Mapping):
        return {}
    keys = {}
    for role, evidence in controls.items():
        if isinstance(evidence, Mapping):
            if evidence.get("verified", True) is not True:
                continue
            key = evidence.get("key")
        else:
            key = evidence
        if isinstance(key, str) and key:
            keys[role] = key
    return keys


_DIRECTIONS = (
    ("up", 0, -1, ("move_up",)),
    ("down", 0, 1, ("move_down",)),
    ("left", -1, 0, ("move_left",)),
    ("right", 1, 0, ("move_right",)),
    ("up_left", -1, -1, ("move_up", "move_left")),
    ("up_right", 1, -1, ("move_up", "move_right")),
    ("down_left", -1, 1, ("move_down", "move_left")),
    ("down_right", 1, 1, ("move_down", "move_right")),
)
_DIAGONAL_SCALE = sqrt(0.5)


def _positive_int(value: int) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value > 0


def _valid_frame(value: int) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def _finite_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _allows_mouse(capabilities: Collection[str]) -> bool:
    if isinstance(capabilities, Mapping):
        return capabilities.get("mouse") is True
    return not isinstance(capabilities, str) and "mouse" in capabilities


def plan_eight_way_move(
    verified_controls: Mapping[str, Any], target_vector: tuple[float, float],
    safe_directions: Collection[str | tuple[int, int]] | None = None, *, hold_frames: int = 2,
) -> BehaviorPlan:
    """Pick the verified heading with the largest forward projection in screen coordinates.

    A safety set names complete headings (e.g. ``up_right`` or ``(1, -1)``).
    The two individual cardinal headings do not certify their diagonal.
    """
    dx, dy = target_vector
    if not (_finite_number(dx) and _finite_number(dy) and _positive_int(hold_frames)):
        return _skip("invalid_movement")
    dx, dy = float(dx), float(dy)
    scale = max(abs(dx), abs(dy))
    if scale == 0:
        return _skip("at_target")
    dx, dy = dx / scale, dy / scale
    keymap = _verified_keymap(verified_controls)
    best_projection = 0.0
    best_keys: list[str] = []
    for name, vx, vy, roles in _DIRECTIONS:
        if safe_directions is not None and not (
            name in safe_directions or (vx, vy) in safe_directions or f"move_{name}" in safe_directions
        ):
            continue
        projection = vx * dx + vy * dy
        if vx and vy:
            projection *= _DIAGONAL_SCALE
        if projection <= best_projection:
            continue
        keys = [keymap[role] for role in roles if role in keymap]
        if len(keys) != len(roles) or len({key.casefold() for key in keys}) != len(keys):
            continue
        best_projection, best_keys = projection, keys
    if not best_keys:
        return _skip("no_safe_verified_direction")
    hold = int(hold_frames)
    return _sequence([{"keys": best_keys, "duration_frames": hold},
                      {"keys": [], "duration_frames": 0}], hold, "eight_way_move")


def _intercept_time(rx: float, ry: float, vx: float, vy: float, speed: float) -> float | None:
    distance = hypot(rx, ry)
    if distance == 0:
        return 0.0
    if not isfinite(distance):
        return None
    # Rescale distance and speed independently before solving the quadratic.
    speed_scale = max(abs(vx), abs(vy), speed)
    ux, uy, shot = vx / speed_scale, vy / speed_scale, speed / speed_scale
    target_speed = hypot(ux, uy)
    a = (target_speed - shot) * (target_speed + shot)
    nx, ny = rx / distance, ry / distance
    projection = nx * ux + ny * uy
    if a == 0:
        return (-0.5 / projection) * (distance / speed_scale) if projection < 0 else None
    lateral = abs(nx * uy - ny * ux)
    if lateral > shot:
        return None
    # q/a and 1/q avoid cancellation for the root near the linear solution.
    discriminant = (shot - lateral) * (shot + lateral)
    q = -(projection + copysign(sqrt(discriminant), projection))
    if q == 0:
        return None
    roots = q / a, 1 / q
    return min((root * (distance / speed_scale) for root in roots if root >= 0), default=None)


def _viewport_valid(viewport_wh: tuple[int, int]) -> bool:
    return len(viewport_wh) == 2 and all(_positive_int(size) for size in viewport_wh)


def _clip_pointer(x: float, y: float, viewport_wh: tuple[int, int]) -> tuple[float, float]:
    xmax, ymax = (float(size - 1) for size in viewport_wh)
    return float(np.clip(x, 0.0, xmax)), float(np.clip(y, 0.0, ymax))


def plan_pointer_aim_or_drag(
    capabilities: Collection[str], hero_xy: tuple[float, float], target_xy: tuple[float, float],
    target_vel: tuple[float, float] = (0.0, 0.0), projectile_speed_px_per_frame: float | None = None,
    *, viewport_wh: tuple[int, int], mode: str = "aim_click", hold_frames: int = 1,
    drag_start_xy: tuple[float, float] | None = None, drag_end_xy: tuple[float, float] | None = None,
) -> BehaviorPlan:
    """Plan a click or a button program using pixel positions and frame velocities.

    A charge holds at its destination unless an explicit drag start is supplied.
    A vector drag starts at the hero by default and releases one frame after moving.
    The intercept is computed before viewport clipping and pixel rounding.
    """
    if not _allows_mouse(capabilities):
        return _skip("no_mouse_capability")
    if mode not in {"aim_click", "charge_release", "drag_vector"}:
        return _skip("unknown_pointer_mode")
    hx, hy = hero_xy
    tx, ty = target_xy
    vx, vy = target_vel
    if not (_viewport_valid(viewport_wh) and _positive_int(hold_frames)
            and all(_finite_number(value) for value in (hx, hy, tx, ty, vx, vy))):
        return _skip("invalid_pointer_geometry")
    hx, hy, tx, ty, vx, vy = map(float, (hx, hy, tx, ty, vx, vy))

    t_hit = None
    use_target_point = drag_end_xy is None or mode == "aim_click"
    if projectile_speed_px_per_frame is not None and mode != "drag_vector" and use_target_point:
        speed = projectile_speed_px_per_frame
        if not _finite_number(speed) or speed <= 0:
            return _skip("invalid_projectile_speed")
        t_hit = _intercept_time(tx - hx, ty - hy, vx, vy, float(speed))
        if t_hit is None or not isfinite(t_hit):
            return _skip("no_intercept")
        tx, ty = tx + vx * t_hit, ty + vy * t_hit

    end_xy = (tx, ty) if use_target_point else drag_end_xy
    start_xy = drag_start_xy
    if start_xy is None:
        start_xy = hero_xy if mode == "drag_vector" else end_xy
    if not all(_finite_number(value) for value in (*start_xy, *end_xy)):
        return _skip("invalid_pointer_geometry")
    end = _clip_pointer(*end_xy, viewport_wh)
    metadata = {"intercept_time_frames": t_hit, "lead_xy": end}
    x1, y1 = map(round, end)
    if mode == "aim_click":
        return _click(x1, y1, mode, **metadata)

    x0, y0 = map(round, _clip_pointer(*start_xy, viewport_wh))
    moves = (x0, y0) != (x1, y1)
    if mode == "drag_vector" and not moves:
        return _skip("collapsed_drag_vector")
    hold = int(hold_frames)
    steps = [
        {"keys": [], "buttons": [], "duration_frames": 1},
        {"keys": [], "buttons": ["left"], "x": x0, "y": y0, "duration_frames": hold},
    ]
    if moves:
        steps.append({"keys": [], "buttons": ["left"], "x": x1, "y": y1, "duration_frames": 1})
    steps.append({"keys": [], "buttons": [], "duration_frames": 0})
    return _sequence(steps, hold, mode, **metadata)


def plan_timed_pulse(
    current_frame: int, cadence: int, target_hit_frame: float, action_key: str, hold_frames: int,
    input_latency_frames: float = 0.0, *, verified_controls: Mapping[str, Any],
) -> BehaviorPlan:
    """Place a verified press in the next decision grid's half-open frame window.

    A fresh press at offset zero assumes the action key is up at dispatch.
    """
    if not isinstance(action_key, str) or action_key not in _verified_keymap(verified_controls).values():
        return _skip("unverified_action_key")
    if not (_valid_frame(current_frame) and _positive_int(cadence) and _positive_int(hold_frames)
            and hold_frames <= 3 and _finite_number(target_hit_frame)
            and _finite_number(input_latency_frames) and input_latency_frames >= 0):
        return _skip("invalid_pulse_timing")
    next_grid = (int(current_frame) // int(cadence) + 1) * int(cadence)
    offset = round(target_hit_frame - next_grid - input_latency_frames)
    if offset < 0:
        return _skip("missed_window")
    if offset >= cadence:
        return _skip("wait_for_window")

    hold = int(hold_frames)
    steps = [{"keys": [], "duration_frames": offset}] if offset else []
    steps.extend([{"keys": [action_key], "duration_frames": hold}, {"keys": [], "duration_frames": 0}])
    scheduled = next_grid + offset
    actual = scheduled + input_latency_frames
    return _sequence(
        steps, hold, "timed_pulse", scheduled_start_frame=scheduled, actual_start_frame=actual,
        expected_end_frame=actual + hold, timing_error_frames=actual - target_hit_frame,
    )


class TimingCalibrator:
    """Smooth observed input delay relative to the nominal key step, in frames."""

    def __init__(self, alpha: float = 0.25, input_latency_frames: float = 0.0) -> None:
        if not (_finite_number(alpha) and 0 < alpha <= 1 and _finite_number(input_latency_frames)
                and input_latency_frames >= 0):
            raise ValueError("invalid latency calibration parameters")
        self.alpha = float(alpha)
        self.input_latency_frames = float(input_latency_frames)

    def update(
        self, receipt: Mapping[str, Any], plan: BehaviorPlan, *, program: Iterable[Mapping[str, Any]] = (),
    ) -> float:
        """Read an actual key-step start, optionally paired with a GGA play receipt.

        Pass an observed ``actual_start_frame`` or an input program step's
        ``start_frame``. With GGA's raw receipt, pass the corresponding observed
        program to read the single press step. ``frame`` is its grid boundary.
        """
        scheduled = plan.scheduled_start_frame
        if (scheduled is None or receipt.get("ok", True) is not True
                or receipt.get("tool", "sequence") != "sequence"
                or receipt.get("dropped") or receipt.get("notice")):
            return self.input_latency_frames
        observed = receipt.get("actual_start_frame", receipt.get("start_frame"))
        grid_frame = receipt.get("frame")
        if observed is None and receipt.get("ok") is True and _valid_frame(grid_frame):
            active_steps = [step for step in program if step.get("keys") or step.get("buttons")]
            if len(active_steps) == 1:
                step = active_steps[0]
                start, end = step.get("start_frame"), step.get("end_frame")
                if (len(step.get("keys") or ()) == 1 and not step.get("buttons")
                        and _valid_frame(start) and _valid_frame(end)
                        and start >= grid_frame and end - start == plan.hold_frames):
                    observed = start
        if _valid_frame(observed) and observed >= scheduled:
            delay = observed - scheduled
            self.input_latency_frames += self.alpha * (delay - self.input_latency_frames)
        return self.input_latency_frames


_INTERACTION_EVIDENCE = {"ocr_button", "verified_affordance", "confirmed_click"}


class ModalProgressor:
    """Select evidenced modal targets and remember scene-local failed attempts."""

    def __init__(self, ttl_frames: int = 16, *, max_attempts_per_scene: int | None = None) -> None:
        if not _positive_int(ttl_frames) or (
            max_attempts_per_scene is not None and not _positive_int(max_attempts_per_scene)
        ):
            raise ValueError("invalid modal retry limits")
        self.ttl_frames = int(ttl_frames)
        self.max_attempts_per_scene = max_attempts_per_scene
        self.reset()

    def reset(self) -> None:
        self.scene_epoch: int | None = None
        self.attempt_count = 0
        self._last_attempt: dict[str, int] = {}
        self._blacklisted_until: dict[str, int] = {}

    def plan(
        self, candidates: Iterable[Mapping[str, Any]], current_frame: int, scene_epoch: int, *,
        capabilities: Collection[str], viewport_wh: tuple[int, int] | None = None,
    ) -> BehaviorPlan:
        """Use pixel ``x, y`` or, with a viewport, normalized ``cx, cy``.

        Candidates are tried in supplied order. Call ``record_failure`` for a
        dispatched plan whose target failed to produce the expected transition.
        """
        if scene_epoch != self.scene_epoch:
            self.reset()
            self.scene_epoch = scene_epoch
        if not _allows_mouse(capabilities):
            return _skip("no_mouse_capability")
        if self.max_attempts_per_scene is not None and self.attempt_count >= self.max_attempts_per_scene:
            return _skip("scene_attempt_limit")
        if not _valid_frame(current_frame) or (viewport_wh is not None and not _viewport_valid(viewport_wh)):
            return _skip("invalid_modal_geometry")
        self._blacklisted_until = {
            target: until for target, until in self._blacklisted_until.items() if current_frame < until
        }
        for candidate in candidates:
            evidence = candidate.get("evidence_kind")
            if (not isinstance(evidence, str) or evidence not in _INTERACTION_EVIDENCE
                    or candidate.get("visible", True) is not True
                    or candidate.get("scene_epoch", scene_epoch) != scene_epoch):
                continue
            expires = candidate.get("expires_at_frame", current_frame)
            if not _valid_frame(expires) or current_frame > expires:
                continue
            x, y = candidate.get("x"), candidate.get("y")
            if x is None and y is None and viewport_wh is not None:
                cx, cy = candidate.get("cx"), candidate.get("cy")
                if not all(_finite_number(value) and 0 <= value <= 1 for value in (cx, cy)):
                    continue
                w, h = viewport_wh
                x, y = min(w - 1, int(cx * w)), min(h - 1, int(cy * h))
            if not all(_finite_number(value) and value >= 0 for value in (x, y)):
                continue
            x, y = round(x), round(y)
            if viewport_wh is not None and (x >= viewport_wh[0] or y >= viewport_wh[1]):
                continue
            candidate_id = candidate.get("handle_id", candidate.get("candidate_id", f"{x}:{y}"))
            if not isinstance(candidate_id, str) or not candidate_id or candidate_id in self._blacklisted_until:
                continue
            self.attempt_count += 1
            self._last_attempt[candidate_id] = int(current_frame)
            return _click(x, y, evidence, candidate_id=candidate_id)
        return _skip("no_verified_modal_target")

    def record_failure(self, candidate_id: str, current_frame: int, scene_epoch: int) -> None:
        attempted = self._last_attempt.get(candidate_id)
        if (scene_epoch == self.scene_epoch and attempted is not None
                and _valid_frame(current_frame) and current_frame >= attempted):
            self._last_attempt.pop(candidate_id)
            self._blacklisted_until[candidate_id] = int(current_frame) + self.ttl_frames
