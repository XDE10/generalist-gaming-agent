"""Bounded, receipt-driven execution over the compiler's public frame contracts.

Callers submit each proposal once and correlate its observed schedule with the
returned action ID. The policy and shield retain dispatch authority.
"""
from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import count
from math import hypot, isfinite
from statistics import median
from time import perf_counter_ns
from typing import Any, Literal, TypeAlias

from gga.inputs import _keys_of, schedule
from gga.protocol import valid_key, validate

from .contracts import ActionProposal, FrameStamp, FrameView, TargetHandle, TriState
from .evidence import current_record, verified_control
from .skills import compose_drag_hold, compose_move_aim_fire, compose_press_release_edge, next_grid_frame
from .topo_planner import DIRECTIONS, is_push_deadlock

LiveTarget: TypeAlias = TargetHandle
Unknown = TriState.UNKNOWN
OptionKind = Literal["hold_release_charge", "run_and_jump", "move_aim_fire"]
Relation = Literal["role", "nearest_to_hero", "highest_score_gain", "matching_kind", "relative_offset"]
ExecutionStage = Literal["ready", "await_receipt", "await_effect", "wait_selected", "wait_commit", "terminal"]
TerminationReason = Literal[
    "completed", "timeout", "interrupted_harm", "interrupted_pause", "scene_changed",
    "receipt_clock_mismatch", "target_lost", "resource_insufficient", "target_illegal",
    "control_unverified", "unsafe_movement", "action_rejected",
]

_SCHEMA = "option_plan_v1"
_MAX_HORIZON = 32
_LATERAL = frozenset({"move_left", "move_right"})
_MOVEMENT = _LATERAL | {"move_up", "move_down"}
_MECHANISMS = {
    "hold_release_charge": (2, 5, (frozenset({"charge", "charge_button", "primary_action", "action_btn"}),),
                            "charge_released"),
    "run_and_jump": (1, 8, (_LATERAL, frozenset({"jump", "jump_btn"})), "jumped"),
    "move_aim_fire": (1, 2, (_MOVEMENT, frozenset({"fire", "fire_btn", "primary_action"})), "fired"),
}
_RELATIONS = ("role", "nearest_to_hero", "highest_score_gain", "matching_kind", "relative_offset")
_ACTORS = {"hero", "player_candidate"}
_ACTION_IDS = count(1)


def _number(value: Any) -> bool:
    return type(value) is float and isfinite(value) or type(value) is int and value.bit_length() <= 53


def _integer(value: Any, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def _role(value: Any) -> bool:
    return (isinstance(value, str) and 1 <= len(value) <= 32 and value[0].isascii()
            and value[0].isalpha() and value.replace("_", "").isascii()
            and value.replace("_", "").isalnum())


@dataclass(frozen=True)
class TargetSelector:
    """A semantic filter, optionally ranked relative to a live anchor."""

    role: str
    relation: Relation = "role"
    anchor_role: str | None = None
    offset: tuple[float, float] | None = None  # normalized displacement from the anchor
    tolerance: float = .05

    def __post_init__(self) -> None:
        anchored = self.relation in ("matching_kind", "relative_offset")
        if not _role(self.role) or self.relation not in _RELATIONS:
            raise ValueError("invalid_selector_role_or_relation")
        if (anchored and not _role(self.anchor_role)) or (not anchored and self.anchor_role is not None):
            raise ValueError("invalid_selector_anchor")
        if self.relation == "relative_offset":
            if not (isinstance(self.offset, tuple) and len(self.offset) == 2
                    and all(_number(v) and -1 <= v <= 1 for v in self.offset)):
                raise ValueError("invalid_relative_offset")
        elif self.offset is not None or self.tolerance != .05:
            raise ValueError("unexpected_selector_offset_or_tolerance")
        if not _number(self.tolerance) or not 0 < self.tolerance <= .25:
            raise ValueError("invalid_selector_tolerance")


@dataclass(frozen=True)
class OptionSpec:
    """A fixed mechanism with a horizon measured from the first live view."""

    kind: OptionKind
    control_roles: tuple[str, ...]
    duration_frames: int
    max_duration_frames: int
    required_effect: str
    target_selector: TargetSelector | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in _MECHANISMS:
            raise ValueError("unverified_primitive")
        low, high, slots, effect = _MECHANISMS[self.kind]
        if not (isinstance(self.control_roles, tuple) and len(self.control_roles) == len(slots)
                and all(isinstance(role, str) and role in allowed for role, allowed in zip(self.control_roles, slots))):
            raise ValueError("unverified_control_role")
        if not _integer(self.duration_frames, low, high):
            raise ValueError("invalid_duration_frames")
        if not _integer(self.max_duration_frames, self.duration_frames + 2, _MAX_HORIZON):
            raise ValueError("invalid_max_duration_frames")
        if self.required_effect != effect:
            raise ValueError("invalid_required_effect")
        if self.kind == "move_aim_fire":
            if not isinstance(self.target_selector, TargetSelector):
                raise ValueError("target_selector_required")
        elif self.target_selector is not None:
            raise ValueError("unexpected_target_selector")


@dataclass(frozen=True)
class OptionPlanV1:
    options: tuple[OptionSpec, ...]
    schema_version: Literal["option_plan_v1"] = _SCHEMA


def _object(raw: Any, required: set[str], optional: set[str]) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("expected_object")
    if raw.keys() - (required | optional):
        raise ValueError("unknown_fields")
    if required - raw.keys():
        raise ValueError("missing_fields")
    return raw


def _json_object(pairs: list[tuple[str, Any]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate_fields")
    return result


def _parse_option(raw: Any) -> OptionSpec:
    fields = _object(raw, {"kind", "control_roles", "duration_frames", "max_duration_frames", "required_effect"},
                     {"target_selector"}).copy()
    roles = fields["control_roles"]
    if not isinstance(roles, (tuple, list)) or not 1 <= len(roles) <= 2:
        raise ValueError("unverified_control_role")
    fields["control_roles"] = tuple(roles)
    if "target_selector" in fields:
        selector = _object(fields["target_selector"], {"role"}, {"relation", "anchor_role", "offset", "tolerance"}).copy()
        if isinstance(selector.get("offset"), list) and len(selector["offset"]) == 2:
            selector["offset"] = tuple(selector["offset"])
        fields["target_selector"] = TargetSelector(**selector)
    return OptionSpec(**fields)


def validate_option_plan_v1(raw: Any) -> tuple[OptionPlanV1 | None, list[str]]:
    """Parse the closed DSL. Physical bindings are checked against live evidence at dispatch."""
    try:
        if isinstance(raw, (bytes, str)):
            if len(raw) > 8192:
                return None, ["plan_too_large"]
            raw = json.loads(raw, object_pairs_hook=_json_object)
        fields = _object(raw, {"schema_version", "options"}, set())
        if fields["schema_version"] != _SCHEMA:
            return None, ["bad_schema_version"]
        if not isinstance(fields["options"], (tuple, list)) or not 1 <= len(fields["options"]) <= 8:
            return None, ["invalid_option_count"]
    except json.JSONDecodeError:
        return None, ["invalid_json"]
    except (ValueError, RecursionError) as exc:
        return None, [str(exc) if not isinstance(exc, (UnicodeError, RecursionError)) else "invalid_json"]

    options, errors = [], []
    for index, candidate in enumerate(fields["options"]):
        try:
            options.append(_parse_option(candidate))
        except ValueError as exc:
            errors.append(f"options[{index}]:{exc}")
    return (None, errors) if errors else (OptionPlanV1(tuple(options)), [])


def _live_targets(view: FrameView) -> tuple[LiveTarget, ...]:
    return tuple(target for target in view.targets if target.is_current(view.stamp)
                 and _number(target.conf) and .60 <= target.conf <= 1
                 and (target.source_frame is None or _integer(target.source_frame, 0, view.stamp.frame))
                 and all(_number(v) and 0 <= v <= 1 for v in (target.cx, target.cy)))


def _with_role(targets: tuple[LiveTarget, ...], view: FrameView, role: str) -> list[LiveTarget]:
    roles = view.input_state.get("target_roles", {})
    return [target for target in targets if target.kind == role or (
        isinstance(roles, Mapping) and roles.get(target.handle_id) == role
    )]


def _hero(targets: tuple[LiveTarget, ...]) -> LiveTarget | Literal[TriState.UNKNOWN]:
    actors = [target for target in targets if target.kind in _ACTORS]
    return actors[0] if len(actors) == 1 else Unknown


def _offset(target: LiveTarget, anchor: LiveTarget) -> tuple[float, float]:
    return round(target.cx - anchor.cx, 12), round(target.cy - anchor.cy, 12)


def resolve_selector(selector: TargetSelector, view: FrameView) -> LiveTarget | Literal[TriState.UNKNOWN]:
    """Bind only to visible current handles. Ambiguous identity selectors stay unknown."""
    targets = _live_targets(view)
    candidates = _with_role(targets, view, selector.role)
    if selector.relation == "role":
        return candidates[0] if len(candidates) == 1 else Unknown
    if selector.relation == "highest_score_gain":
        gains = view.input_state.get("score_gains", {})
        if not isinstance(gains, Mapping):
            return Unknown
        scored = [target for target in candidates if _number(gains.get(target.handle_id))]
        return min(scored, key=lambda target: (-gains[target.handle_id], target.handle_id), default=Unknown)

    if selector.relation == "nearest_to_hero":
        anchor = _hero(targets)
    else:
        anchors = _with_role(targets, view, selector.anchor_role)
        anchor = anchors[0] if len(anchors) == 1 else Unknown
    if anchor is Unknown:
        return Unknown
    dx, dy = selector.offset or (0.0, 0.0)
    ranked = []
    for target in candidates:
        if target.handle_id == anchor.handle_id or (selector.relation == "matching_kind" and target.kind != anchor.kind):
            continue
        x, y = _offset(target, anchor)
        distance = hypot(x - dx, y - dy)
        if selector.relation != "relative_offset" or distance <= selector.tolerance:
            ranked.append((distance, target.handle_id, target))
    return min(ranked, key=lambda entry: entry[:2])[2] if ranked else Unknown


@dataclass(frozen=True)
class ExecutionReceipt:
    """Observed first and final edges, correlated by the dispatch adapter."""

    action_id: int
    actual_start_frame: int
    actual_end_frame: int
    ok: bool = True
    committed: bool = False


@dataclass(frozen=True)
class EffectObservation:
    action_id: int
    kind: str
    stamp: FrameStamp


@dataclass(frozen=True)
class OptionStepOutput:
    proposal: ActionProposal | None
    active_option: OptionSpec | None
    stage: ExecutionStage
    elapsed_frames: int
    termination_reason: TerminationReason | None = None
    action_id: int | None = None
    planned_start_frame: int | None = None
    planned_end_frame: int | None = None


@dataclass(frozen=True)
class _Dispatch:
    action_id: int
    start: int
    end: int

    def matches(self, receipt: ExecutionReceipt, observed: int) -> bool:
        return (receipt.ok is True and type(receipt.actual_start_frame) is int
                and type(receipt.actual_end_frame) is int
                and receipt.actual_start_frame == self.start and receipt.actual_end_frame == self.end <= observed)

    def confirms(self, effect: EffectObservation | None, kind: str, stamp: FrameStamp) -> bool:
        return (effect is not None and effect.action_id == self.action_id and effect.kind == kind
                and effect.stamp.same_generation(stamp) and self.end <= effect.stamp.frame <= stamp.frame)


def _sequence(view: FrameView, steps: list[dict[str, Any]], skill: str) -> ActionProposal:
    checked = validate("sequence", {"steps": steps}, *view.viewport)
    return ActionProposal("sequence", checked, max(1, sum(step["duration_frames"] for step in steps)),
                          f"option_plan_v1:{skill}", skill)


def _release() -> dict[str, Any]:
    return {"keys": [], "buttons": [], "duration_frames": 0}


def _hold(keys: list[str], buttons: list[str], duration: int, point: tuple[int, int] | None = None) -> dict:
    step = {"keys": keys, "buttons": buttons, "duration_frames": duration}
    if point is not None:
        step.update(x=point[0], y=point[1])
    return step


def _pixel(view: FrameView, target: LiveTarget) -> tuple[int, int]:
    width, height = view.viewport
    return min(width - 1, round(target.cx * width)), min(height - 1, round(target.cy * height))


def _neutral(view: FrameView) -> bool:
    return all(view.input_state.get(name) == () and view.input_state.get(f"{name}_known", True) is True
               for name in ("keys", "buttons", "program"))


def _key(view: FrameView, role: str, through: int) -> str | None:
    key = verified_control(view.input_state, view.stamp, role, through_frame=through)
    return key if "keyboard" in view.capabilities and key and valid_key(key) else None


def _button(view: FrameView, role: str, through: int) -> str | None:
    envelope = current_record(view.input_state.get("verified_controls"), "verified_controls", view.stamp,
                              through_frame=through)
    controls = envelope.get("controls", {})
    witness = current_record(controls.get(role) if isinstance(controls, Mapping) else None,
                             "verified_controls", view.stamp, through_frame=through)
    button = witness.get("button")
    allowed = view.input_state.get("allowed_click_buttons", ("left",))
    return button if ("mouse" in view.capabilities and button in ("left", "middle", "right")
                      and isinstance(allowed, (tuple, frozenset)) and button in allowed) else None


def _safe_move(view: FrameView, key: str) -> bool:
    allowed = view.input_state.get("allowed_move_keys")
    return (view.facts.get("hazard_imminent") == TriState.FALSE
            and (allowed is None or isinstance(allowed, (tuple, frozenset)) and key in allowed))


class _Execution:
    def __init__(self, horizon: int, option: OptionSpec | None = None) -> None:
        self.active_option = option
        self.stage: ExecutionStage = "ready"
        self.elapsed_frames = 0
        self.termination_reason: TerminationReason | None = None
        self._started: FrameStamp | None = None
        self._horizon = horizon
        self._dispatch: _Dispatch | None = None
        self._acknowledged = False
        self._effect_observed = False

    def _output(self, proposal: ActionProposal | None = None, dispatch: _Dispatch | None = None) -> OptionStepOutput:
        return OptionStepOutput(proposal, self.active_option, self.stage, self.elapsed_frames, self.termination_reason,
                                dispatch.action_id if dispatch else None, dispatch.start if dispatch else None,
                                dispatch.end if dispatch else None)

    def _finish(self, view: FrameView, reason: TerminationReason) -> OptionStepOutput:
        self.stage, self.termination_reason, self.active_option = "terminal", reason, None
        self._dispatch = None
        release = None if reason == "completed" else _sequence(view, [_release()], "release")
        return self._output(release)

    def _check(
        self, view: FrameView, receipt: ExecutionReceipt | None, harmed: bool, paused: bool,
    ) -> TerminationReason | None:
        stamp = view.stamp
        if self._started is None:
            self._started = stamp
        if not self._started.same_generation(stamp) or view.facts.get("scene_changed") == TriState.TRUE:
            return "scene_changed"
        elapsed = stamp.frame - self._started.frame
        if elapsed < self.elapsed_frames:
            return "receipt_clock_mismatch"
        self.elapsed_frames = elapsed
        if harmed:
            return "interrupted_harm"
        if paused:
            return "interrupted_pause"
        if self._dispatch is not None and receipt is not None and receipt.action_id == self._dispatch.action_id:
            if not self._dispatch.matches(receipt, stamp.frame):
                return "receipt_clock_mismatch"
            self._acknowledged = True
        return "timeout" if elapsed >= self._horizon else None

    def _send(self, view: FrameView, proposal: ActionProposal, start: int, waiting: ExecutionStage) -> OptionStepOutput:
        if proposal.abstained or proposal.tool != "sequence":
            return self._finish(view, "action_rejected")
        steps = proposal.action_params()["steps"]
        _, end, _ = schedule(steps, start, set(), set())
        if end >= self._started.frame + self._horizon:
            return self._finish(view, "timeout")
        self._dispatch = _Dispatch(next(_ACTION_IDS), start, end)
        self._acknowledged = False
        self._effect_observed = False
        self.stage = waiting
        return self._output(proposal, self._dispatch)

    def _confirmed(self, effect: EffectObservation | None, kind: str, stamp: FrameStamp) -> bool:
        if self._dispatch is not None and self._dispatch.confirms(effect, kind, stamp):
            self._effect_observed = True
        return self._acknowledged and self._effect_observed


class OptionExecutor(_Execution):
    """One typed option. Its release edge is queued with the bounded hold."""

    def __init__(self, spec: OptionSpec) -> None:
        super().__init__(spec.max_duration_frames, spec)
        self._aim_handle: str | None = None

    def advance(
        self, view: FrameView, receipt: ExecutionReceipt | None = None, effect: EffectObservation | None = None,
        *, harmed: bool = False, paused: bool = False,
    ) -> OptionStepOutput:
        spec = self.active_option
        if spec is None:
            return self._output()
        reason = self._check(view, receipt, harmed, paused)
        if reason is not None:
            return self._finish(view, reason)
        if self.stage != "ready":
            if self._aim_handle is not None and view.stamp.frame < self._dispatch.end:
                target = resolve_selector(spec.target_selector, view)
                if (target is Unknown or target.handle_id != self._aim_handle
                        or target.expires_at_frame < self._dispatch.end):
                    return self._finish(view, "target_lost")
            if self._confirmed(effect, spec.required_effect, view.stamp):
                return self._finish(view, "completed")
            if self._acknowledged:
                self.stage = "await_effect"
            return self._output()

        start = next_grid_frame(view)
        if start is None or not _neutral(view) or view.facts.get("animation_active") != TriState.FALSE:
            return self._finish(view, "action_rejected")
        duration = spec.duration_frames
        through = start + duration
        role = spec.control_roles[0]
        key = _key(view, role, through)
        if spec.kind == "hold_release_charge":
            button = _button(view, role, through)
            if (key is None) == (button is None):
                return self._finish(view, "control_unverified")
            proposal = compose_press_release_edge(view, key=key, button=button, hold_frames=duration - 1)
        else:
            if key is None:
                return self._finish(view, "control_unverified")
            if not _safe_move(view, key):
                return self._finish(view, "unsafe_movement")
            second_role = spec.control_roles[1]
            if spec.kind == "run_and_jump":
                jump = _key(view, second_role, through)
                if jump is None:
                    return self._finish(view, "control_unverified")
                steps = [_hold([key, jump], [], 1)]
                # The harness also collapses aliases such as "1" and "!".
                if len(_keys_of(steps[0])) != 2:
                    return self._finish(view, "control_unverified")
                if duration > 1:
                    steps.append(_hold([key], [], duration - 1))
                steps.append(_release())
                proposal = _sequence(view, steps, spec.kind)
            else:
                target = resolve_selector(spec.target_selector, view)
                if target is Unknown or target.expires_at_frame < through:
                    return self._finish(view, "target_lost")
                button = _button(view, second_role, through)
                if button is None:
                    return self._finish(view, "control_unverified")
                proposal = compose_move_aim_fire(view, *_pixel(view, target), move_key=key, button=button,
                                                 hold_frames=duration)
                self._aim_handle = target.handle_id
        return self._send(view, proposal, start, "await_receipt")


class PointerTransaction(_Execution):
    """Select, confirm selection, apply once, and confirm the visible commit.

    Producers supply ``metrics['visible_resource']``, ``input_state['visible_costs']``
    by live source ID, and ``input_state['legal_target_handles']`` for the apply.
    An explicit unknown resource fact vetoes any accompanying numeric reading.
    """

    def __init__(
        self, source_selector: TargetSelector, target_selector: TargetSelector, *, max_duration_frames: int = 24,
        movement_tolerance: float = .10, control_role: str = "pointer_select", mode: Literal["apply", "drag"] = "apply",
    ) -> None:
        if not _integer(max_duration_frames, 4, _MAX_HORIZON):
            raise ValueError("invalid_transaction_deadline")
        if not _number(movement_tolerance) or not 0 <= movement_tolerance <= .25:
            raise ValueError("invalid_movement_tolerance")
        if control_role not in ("pointer_select", "pointer_apply", "pointer_drag") or mode not in ("apply", "drag"):
            raise ValueError("unverified_pointer_primitive")
        super().__init__(max_duration_frames)
        self.source_selector, self.target_selector = source_selector, target_selector
        self._tolerance, self._control_role, self._mode = movement_tolerance, control_role, mode
        self._initial: tuple[LiveTarget, LiveTarget] | None = None
        self._commit_id: int | None = None
        self._spent = False

    @property
    def spent(self) -> bool:
        return self._spent

    def advance(
        self, view: FrameView, receipt: ExecutionReceipt | None = None, effect: EffectObservation | None = None,
        *, harmed: bool = False, paused: bool = False,
    ) -> OptionStepOutput:
        # A commit can be delivered after a timeout or a scene transition. Keep
        # the spend recorded even when the receipt's timing invalidates the plan.
        if (receipt is not None and self._commit_id is not None and receipt.action_id == self._commit_id
                and receipt.ok is True and receipt.committed is True):
            self._spent = True
        if self.termination_reason is not None:
            return self._output()
        reason = self._check(view, receipt, harmed, paused)
        if reason is not None:
            return self._finish(view, reason)

        source = resolve_selector(self.source_selector, view)
        target = resolve_selector(self.target_selector, view)
        if source is Unknown or target is Unknown or source.handle_id == target.handle_id:
            return self._finish(view, "target_lost")
        if self._initial is None:
            self._initial = source, target
        elif any(old.handle_id != live.handle_id or old.kind != live.kind
                 or hypot(*_offset(live, old)) > self._tolerance
                 for old, live in zip(self._initial, (source, target))):
            return self._finish(view, "target_lost")

        if self.stage == "wait_commit":
            confirmed = self._confirmed(effect, "committed", view.stamp)
            if self._spent and confirmed:
                return self._finish(view, "completed")
            return self._output()
        if self.stage == "wait_selected" and not self._confirmed(effect, "selected", view.stamp):
            return self._output()

        resource = view.metrics.get("visible_resource")
        costs = view.input_state.get("visible_costs", {})
        cost = costs.get(source.handle_id) if isinstance(costs, Mapping) else None
        if (view.facts.get("visible_resource", TriState.TRUE) != TriState.TRUE
                or not (_number(cost) and _number(resource) and 0 <= cost <= resource)):
            return self._finish(view, "resource_insufficient")
        selecting = self.stage == "ready"
        if not selecting:
            legal = view.input_state.get("legal_target_handles", ())
            if not isinstance(legal, (tuple, frozenset)) or target.handle_id not in legal:
                return self._finish(view, "target_illegal")
        start = next_grid_frame(view)
        if start is None or not _neutral(view) or view.facts.get("animation_active") != TriState.FALSE:
            return self._finish(view, "action_rejected")
        drag = not selecting and self._mode == "drag"
        through = start + (2 if drag else 1)
        if min(source.expires_at_frame, target.expires_at_frame) < through:
            return self._finish(view, "target_lost")
        button = _button(view, self._control_role, through)
        if button is None:
            return self._finish(view, "control_unverified")
        if drag:
            proposal = compose_drag_hold(view, *_pixel(view, source), *_pixel(view, target), button=button, hold_frames=1)
        else:
            point = _pixel(view, source if selecting else target)
            proposal = _sequence(view, [_hold([], [button], 1, point), _release()], "pointer_transaction")
        result = self._send(view, proposal, start, "wait_selected" if selecting else "wait_commit")
        if not selecting:
            self._commit_id = result.action_id
        return result


GridCell: TypeAlias = tuple[int, int]
GridAction = Literal["left", "right", "up", "down"]
Motion = Literal["step", "airborne", "coast"]


@dataclass(frozen=True)
class LocalGridState:
    """A recognized local board. ``floor`` includes occupied walkable cells."""

    hero: GridCell
    floor: frozenset[GridCell]
    boxes: frozenset[GridCell]
    goals: frozenset[GridCell]


_GRID_ACTIONS = {(-1, 0): "left", (1, 0): "right", (0, -1): "up", (0, 1): "down"}


def plan_local_grid_action(
    state: LocalGridState, *, budget_us: int = 1500, max_nodes: int = 96,
) -> GridAction | None:
    """Return a bounded BFS first step to a solution or observed improvement."""
    if not _integer(budget_us, 1, 1800) or not _integer(max_nodes, 1, 128):
        raise ValueError("invalid_local_search_budget")
    deadline = perf_counter_ns() + budget_us * 1000
    hero, floor, boxes, goals = state.hero, state.floor, state.boxes, state.goals
    if not (0 < len(floor) <= 64 and 0 <= len(boxes) <= len(goals) <= 6 and goals
            and hero in floor and hero not in boxes and boxes <= floor and goals <= floor):
        return None
    walls = {(x + dx, y + dy) for x, y in floor for dx, dy in DIRECTIONS if (x + dx, y + dy) not in floor}

    def distance(cell: GridCell) -> int:
        return min(abs(cell[0] - x) + abs(cell[1] - y) for x, y in goals)

    def score(position: GridCell, occupancy: frozenset[GridCell]) -> int:
        return sum(map(distance, occupancy)) if occupancy else distance(position)

    best_score = score(hero, boxes)
    if best_score == 0:
        return None
    best = None
    initial = hero, frozenset(boxes)
    seen = {initial}
    frontier = deque([(initial, None)])
    while frontier and len(seen) < max_nodes and perf_counter_ns() < deadline:
        ((x, y), current), first = frontier.popleft()
        for dx, dy in DIRECTIONS:
            if len(seen) >= max_nodes or perf_counter_ns() >= deadline:
                return best
            neighbor = x + dx, y + dy
            if neighbor not in floor:
                continue
            new_boxes = current
            if neighbor in current:
                destination = neighbor[0] + dx, neighbor[1] + dy
                if destination not in floor or is_push_deadlock(walls, goals, neighbor, (dx, dy), current):
                    continue
                new_boxes = (current - {neighbor}) | {destination}
            child = neighbor, new_boxes
            if child in seen:
                continue
            seen.add(child)
            action = first or _GRID_ACTIONS[dx, dy]
            cost = score(neighbor, new_boxes)
            if cost == 0:
                return action
            if cost < best_score:
                best_score, best = cost, action
            frontier.append((child, action))
    return best


@dataclass(frozen=True)
class DynamicsPosterior:
    estimate: float
    lower: float
    upper: float
    sample_count: int
    age_frames: int


@dataclass(frozen=True)
class RelativeDynamics:
    offsets: Mapping[str, tuple[float, float]]
    posterior: Mapping[str, DynamicsPosterior]


class LocalDynamicsAdapter:
    """Learn only from receipt-aligned motion relative to a stable observed anchor.

    ``motion`` is a producer's observed interval classification. Airborne and
    coast estimates require two successive intervals of the same classification.
    """

    def __init__(self, *, ttl_frames: int = 12) -> None:
        if not _integer(ttl_frames, 1, 40):
            raise ValueError("invalid_dynamics_ttl")
        self._ttl = ttl_frames
        self._samples: dict[str, deque[tuple[int, float]]] = {}
        self._last: tuple[FrameStamp, str, str, tuple[float, float]] | None = None
        self._velocity: tuple[Motion, int, float, float] | None = None

    def _learn(self, motion: Motion, frame: int, dt: int, dx: float, dy: float) -> None:
        previous = self._velocity
        vx, vy = dx / dt, dy / dt
        self._velocity = motion, dt, vx, vy
        sample = None
        if motion == "step":
            sample = "step_size", hypot(dx, dy)
        elif previous is not None and previous[0] == motion:
            _, last_dt, last_x, last_y = previous
            gap = (last_dt + dt) / 2
            if motion == "airborne" and (last_y or vy):
                sample = "gravity", (vy - last_y) / gap
            elif motion == "coast":
                old_speed, new_speed = hypot(last_x, last_y), hypot(vx, vy)
                if old_speed > 0 and new_speed <= old_speed and last_x * vx + last_y * vy >= 0:
                    sample = "drag", (new_speed / old_speed) ** (1 / gap)
        if sample is not None:
            name, value = sample
            self._samples.setdefault(name, deque(maxlen=5)).append((frame, value))

    def observe(
        self, view: FrameView, *, anchor: TargetSelector | None = None, receipt: ExecutionReceipt | None = None,
        motion: Motion | None = None,
    ) -> RelativeDynamics:
        targets = _live_targets(view)
        hero = _hero(targets)
        origin = hero if anchor is None else resolve_selector(anchor, view)
        frame = view.stamp.frame
        offsets = {} if origin is Unknown else {target.handle_id: _offset(target, origin) for target in targets}
        current = None
        if origin is not Unknown and hero is not Unknown and origin.handle_id != hero.handle_id:
            current = view.stamp, origin.handle_id, hero.handle_id, _offset(hero, origin)
        last = self._last
        posterior = {}
        self._last = current
        if (last is None or current is None or not last[0].same_generation(view.stamp)
                or last[1:3] != current[1:3] or frame < last[0].frame):
            self._samples.clear()
            self._velocity = None
            return RelativeDynamics(offsets, posterior)
        dt = frame - last[0].frame
        if (0 < dt <= self._ttl and motion in ("step", "airborne", "coast") and receipt is not None
                and receipt.ok is True and receipt.actual_start_frame == last[0].frame
                and receipt.actual_end_frame == frame):
            dx = round(current[3][0] - last[3][0], 12)
            dy = round(current[3][1] - last[3][1], 12)
            if dx or dy:
                self._learn(motion, frame, dt, dx, dy)
            else:
                self._velocity = None
        elif dt:
            self._velocity = None
        for name, samples in self._samples.items():
            while samples and frame - samples[0][0] >= self._ttl:
                samples.popleft()
            if samples:
                values = [value for _, value in samples]
                posterior[name] = DynamicsPosterior(median(values), min(values), max(values), len(values),
                                                    frame - samples[-1][0])
        return RelativeDynamics(offsets, posterior)
