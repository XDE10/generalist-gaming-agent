"""Validated finite-state policy routing over Wave 11 perception and behaviors."""
from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import hypot, isfinite
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from .attribution import EntitySignature, ExposureEvent, NoOpInterval, RewardAttributor
from .behaviors_v3 import (
    BehaviorPlan, ModalProgressor, _allows_mouse, _finite_number, plan_eight_way_move,
    plan_pointer_aim_or_drag, plan_timed_pulse,
)
from .compiler import decode_json_output
from .contracts import ActionProposal, FrameStamp, TriState
from .dsl import DSLValidationError
from .evidence import current_record
from .flow_tracker import FlowSnapshot
from .grid_puzzle_solver import BoundedSlidePlanner, CyclicRotationPlanner, MatchSwapPlanner
from .policy_engine import ALLOWED_FACTS, MAX_JSON_BYTES, fact_is_false, fact_is_true
from .safety_shield import first_contact_time
from .som import MAX_SOM_MARKS, MarkItem
from .topo_planner import Direction, GridNode, NodeState, WorldTopoMap, is_push_deadlock
from .visual_reward import VisualRewardSummary

if TYPE_CHECKING:
    from .gesture_prober import GeneralistGestureController


SCHEMA_VERSION = "ggc_policy_v3"
OPTIONAL_V3_NODES = frozenset({"hold_release", "throttle_sustain", "drag_vector", "puzzle_step"})
_DEFAULT_NODES = frozenset({
    "observe", "probe", "evade", "pursue_8way", "pointer_aim", "timed_window",
    "navigate_topo", "modal_interact", "wait",
})
ALLOWED_V3_NODES = _DEFAULT_NODES | OPTIONAL_V3_NODES
ALLOWED_V3_FACTS = ALLOWED_FACTS | {
    "reward_visible", "pointer_target_visible", "topo_available", "modal_open", "observation_ready",
}
_DEFAULT_WEIGHTS = MappingProxyType({"survive": 1.0, "reward": 0.8, "progress": 0.5, "explore": 0.3})
_NODE_GOAL = {
    "evade": "survive", "pursue_8way": "reward", "pointer_aim": "reward",
    "timed_window": "progress", "modal_interact": "progress", "navigate_topo": "explore",
    "probe": "explore",
    "hold_release": "progress", "throttle_sustain": "progress", "drag_vector": "reward",
    "puzzle_step": "progress",
}
_GRAPH_FIELDS = {"schema_version", "nodes", "initial_node", "edges", "goal_weights", "ttl_frames"}
_EDGE_FIELDS = {"src", "dst", "when_fact", "when_op", "when_value", "priority"}
_STATIC_NODE_STATES = {NodeState.BLOCKED, NodeState.FREE, NodeState.GOAL}
_CARDINAL_NAMES = {(1, 0): "right", (-1, 0): "left", (0, 1): "down", (0, -1): "up"}
_CARDINAL_DIRECTIONS = {name: direction for direction, name in _CARDINAL_NAMES.items()}
_TIMED_ACTION_ROLES = ("primary_action", "action_btn", "jump", "jump_btn")
_INPUT_FPS = 20  # The lockstep input program advances in 50 ms frames.
_BOOL_STATES = {True: TriState.TRUE, False: TriState.FALSE}


@dataclass(frozen=True, slots=True)
class CPGv3Edge:
    src: str
    dst: str
    when_fact: str
    when_op: str
    when_value: bool | str
    priority: int = 0


@dataclass(frozen=True, slots=True)
class CPGv3GraphSpec:
    nodes: tuple[str, ...]
    edges: tuple[CPGv3Edge, ...]
    initial_node: str = "observe"
    goal_weights: Mapping[str, float] = field(default_factory=lambda: _DEFAULT_WEIGHTS)
    ttl_frames: int = 2400
    schema_version: str = SCHEMA_VERSION


def validate_cpg_v3_graph(raw: bytes | str | dict[str, Any]) -> tuple[CPGv3GraphSpec | None, list[str]]:
    """Parse a closed JSON schema and return ``(spec, errors)`` as in policy v2.

    Conditions admit only booleans and the canonical spelling of a TriState.
    Missing facts can match ``eq UNKNOWN`` and never satisfy ``ne``.
    """
    try:
        if isinstance(raw, bytes):
            if len(raw) > MAX_JSON_BYTES:
                return None, ["graph JSON exceeds the size limit"]
            raw = raw.decode("utf-8")
        if isinstance(raw, dict):
            raw = json.dumps(raw, allow_nan=False)
        if isinstance(raw, str) and (len(raw) > MAX_JSON_BYTES or len(raw.encode("utf-8")) > MAX_JSON_BYTES):
            return None, ["graph JSON exceeds the size limit"]
        doc = decode_json_output(raw)
    except (DSLValidationError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        return None, [str(exc)]
    if doc.keys() != _GRAPH_FIELDS or doc["schema_version"] != SCHEMA_VERSION:
        return None, ["invalid graph fields or schema version"]

    nodes, initial = doc["nodes"], doc["initial_node"]
    if (not isinstance(nodes, list) or not 1 <= len(nodes) <= len(ALLOWED_V3_NODES)
            or any(type(node) is not str or node not in ALLOWED_V3_NODES for node in nodes)
            or len(set(nodes)) != len(nodes) or initial not in nodes):
        return None, ["invalid graph nodes or initial_node"]
    ttl = doc["ttl_frames"]
    if type(ttl) is not int or not 60 <= ttl <= 2400:
        return None, ["ttl_frames must be an integer in 60..2400"]

    weights = doc["goal_weights"]
    if (not isinstance(weights, dict) or not weights or weights.keys() - _DEFAULT_WEIGHTS.keys()
            or any(type(weight) not in (int, float) or not 0 <= weight <= 1 for weight in weights.values())
            or not any(weights.values())):
        return None, ["goal_weights must use known modes, weights in 0..1, and a positive weight"]

    raw_edges = doc["edges"]
    if not isinstance(raw_edges, list) or len(raw_edges) > 16:
        return None, ["edges must be an array of at most 16 transitions"]
    edges = []
    for i, edge in enumerate(raw_edges):
        if not isinstance(edge, dict) or edge.keys() != _EDGE_FIELDS:
            return None, [f"edges[{i}] has invalid fields"]
        value = edge["when_value"]
        if (edge["src"] not in nodes or edge["dst"] not in nodes
                or type(edge["when_fact"]) is not str or edge["when_fact"] not in ALLOWED_V3_FACTS
                or edge["when_op"] not in ("eq", "ne")
                or not (type(value) is bool or type(value) is str and value in tuple(TriState))
                or type(edge["priority"]) is not int):
            return None, [f"edges[{i}] has an invalid node, fact, comparison, or priority"]
        edges.append(CPGv3Edge(**edge))
    spec = CPGv3GraphSpec(tuple(nodes), tuple(edges), initial, MappingProxyType(weights), ttl)
    return spec, []


def build_default_v3_graph() -> CPGv3GraphSpec:
    """Reassess each new observation, with hazards ahead of routine actions."""
    routes = (
        ("evade", "hazard_imminent", 3),
        ("modal_interact", "modal_open", 2),
        ("timed_window", "phase_window_ready", 1),
        ("pointer_aim", "pointer_target_visible", 0),
        ("pursue_8way", "reward_visible", 0),
        ("navigate_topo", "topo_available", 0),
    )
    edges = (
        *(CPGv3Edge("observe", node, fact, "eq", True, priority) for node, fact, priority in routes),
        *(CPGv3Edge(node, "observe", "observation_ready", "eq", True) for node, _, _ in routes),
    )
    return CPGv3GraphSpec(tuple(sorted(_DEFAULT_NODES)), edges)


@dataclass(frozen=True, slots=True)
class CPGv3Entity:
    """Current screen track with pixel position, velocity per input frame and radius."""

    xy: tuple[float, float]
    signature: EntitySignature | str | None = None
    velocity: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.0
    track_id: str | int | None = None


@dataclass(frozen=True, slots=True)
class CPGv3SokobanState:
    hero_position: GridNode
    walls: Collection[GridNode]
    goals: Collection[GridNode]
    boxes: Collection[GridNode]


@dataclass(frozen=True, slots=True)
class CPGv3Observation:
    """Inputs for a decision frame. Topo cells are classified world-grid nodes.

    Marks have normalized geometry and velocity per second. Track IDs must be
    scoped to the given scene. Attribution intervals and topo action feedback
    come from verified observations of actual executed inputs.

    Optional nodes take gesture targets and recognized puzzle state from this
    observation. Match cell boxes map (row, column) to pixel (left, top, right, bottom).
    """

    frame: int
    cadence: int = 4
    viewport_wh: tuple[int, int] = (0, 0)
    capabilities: Collection[str] = frozenset()
    verified_controls: Mapping[str, Any] = field(default_factory=dict)
    hero_xy: tuple[float, float] | None = None
    hero_vel: tuple[float, float] = (0.0, 0.0)
    threats: Sequence[CPGv3Entity] = ()
    rewards: Sequence[CPGv3Entity] = ()
    facts: Mapping[str, Any] = field(default_factory=dict)
    modal_candidates: tuple[Mapping[str, Any], ...] = ()
    flow_snapshot: FlowSnapshot | None = None
    visual_summary: VisualRewardSummary | None = None
    target_hit_frame: float | None = None
    sokoban_state: CPGv3SokobanState | None = None
    episode_epoch: int = 0
    scene_epoch: int = 0
    topo_cells: Mapping[GridNode, str] = field(default_factory=dict)
    topo_state_version: int | None = None
    topo_attempted_direction: Direction | None = None
    pointer_target: CPGv3Entity | None = None
    projectile_speed_px_per_frame: float | None = None
    pointer_mode: str = "aim_click"
    pointer_hold_frames: int = 1
    drag_start_xy: tuple[float, float] | None = None
    drag_end_xy: tuple[float, float] | None = None
    probe_direction: Direction | None = None
    timed_action_role: str | None = None
    pulse_hold_frames: int = 1
    input_latency_frames: float | None = None
    safe_directions: Collection[str | Direction] | None = None
    no_op_intervals: tuple[NoOpInterval, ...] = ()
    exposures: tuple[ExposureEvent, ...] = ()
    marks: tuple[MarkItem, ...] = ()
    mark_signatures: Mapping[str, EntitySignature | str] = field(default_factory=dict)
    contact_signature: EntitySignature | str | None = None
    hold_release_role: str | None = None
    hold_release_xy: tuple[float, float] | None = None
    target_distance_px: float | None = None
    steer_role: str | None = None
    throttle_hold_frames: int = 8
    drag_steps: int = 4
    slide_grid: Sequence[Sequence[int]] | None = None
    slide_goal: Sequence[Sequence[int]] | None = None
    match_grid: Sequence[Sequence[int]] | None = None
    match_cell_bboxes: Mapping[tuple[int, int], tuple[float, float, float, float]] = field(default_factory=dict)
    current_deg: float | None = None
    target_deg: float | None = None
    step_deg: float | None = None
    angular_drift_deg: float = 0.0
    tolerance_deg: float = 5.0


@dataclass(frozen=True, slots=True)
class _SceneSample:
    frame: int
    signatures: Mapping[str | int, EntitySignature | str | None]
    contact: EntitySignature | str | None


def _skip(reason: str) -> BehaviorPlan:
    return BehaviorPlan("skip", {}, 1, f"cpg_v3:abstain:{reason}", abstained=True, reason=reason)


def _signature_key(signature: EntitySignature | str | None) -> str | None:
    if isinstance(signature, EntitySignature):
        return signature.sig_key
    return signature if isinstance(signature, str) and signature.strip() else None


def _edge_matches(edge: CPGv3Edge, facts: Mapping[str, Any]) -> bool:
    if fact_is_true(facts, edge.when_fact):
        actual = TriState.TRUE
    elif fact_is_false(facts, edge.when_fact):
        actual = TriState.FALSE
    else:
        actual = TriState.UNKNOWN
    expected = _BOOL_STATES.get(edge.when_value, edge.when_value)
    if edge.when_op == "eq":
        return actual == expected
    return actual is not TriState.UNKNOWN and actual != expected


def _view_available(obs: CPGv3Observation) -> bool:
    return len(obs.viewport_wh) == 2 and all(type(size) is int and size > 0 for size in obs.viewport_wh)


def verified_control_entries(
    verified_controls: Mapping[str, Any], stamp: FrameStamp, *, through_frame: int | None = None,
) -> dict[str, Mapping[str, Any]]:
    """Return same-generation witnesses valid through the requested dispatch frame."""
    if not isinstance(verified_controls, Mapping):
        return {}
    field = "verified_controls"
    envelope = current_record(verified_controls, field, stamp) if "controls" in verified_controls else None
    controls = verified_controls if envelope is None else envelope.get("controls")
    entries = {}
    if isinstance(controls, Mapping):
        for role, value in controls.items():
            entry = current_record(value, field, stamp)
            key = entry.get("key")
            if (isinstance(role, str) and isinstance(key, str) and key.strip()
                    and entry.get("verified", True) is True and not entry.get("contradicted")):
                expiry = entry["valid_until_frame"]
                if envelope is not None:
                    expiry = min(expiry, envelope["valid_until_frame"])
                if through_frame is None or through_frame <= expiry:
                    entries[role] = entry if expiry == entry["valid_until_frame"] else dict(
                        entry, valid_until_frame=expiry,
                    )
    return entries


def _bounded_grid(grid: Sequence[Sequence[int]], side_limit: int) -> bool:
    if isinstance(grid, Mapping) or not 1 <= len(grid) <= side_limit:
        return False
    columns = len(grid[0])
    return 1 <= columns <= side_limit and all(len(row) == columns for row in grid)


def _cell_center(
    box: tuple[float, float, float, float] | None, viewport: tuple[int, int],
) -> tuple[int, int] | None:
    if box is None or len(box) != 4 or not all(_finite_number(coord) for coord in box):
        return None
    left, top, right, bottom = box
    width, height = viewport
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        return None
    x, y = int((left + right) / 2), int((top + bottom) / 2)
    return (x, y) if left <= x < right and top <= y < bottom else None


def _mark_entities(obs: CPGv3Observation) -> tuple[CPGv3Entity, ...]:
    if not obs.marks or not _view_available(obs):
        return ()
    width, height = obs.viewport_wh
    return tuple(
        CPGv3Entity((mark.x * width, mark.y * height), obs.mark_signatures[mark.mark_id],
                    (mark.vx * width / _INPUT_FPS, mark.vy * height / _INPUT_FPS),
                    hypot(mark.w * width, mark.h * height) / 2, mark.mark_id)
        for mark in obs.marks[:MAX_SOM_MARKS] if mark.mark_id in obs.mark_signatures
    )


class CPGv3Runtime:
    """Fuse current evidence, follow validated graph edges, and return a BehaviorPlan.

    The built-in graph can renew its TTL online. Installed graphs abstain on
    expiry until the caller installs a fresh spec. Receipts remain the caller's
    responsibility; issuing a plan alone proves neither a click nor movement.
    """

    def __init__(self, spec: CPGv3GraphSpec | None = None, *, flow_max_age_frames: int = 10,
                 threat_horizon_s: float = 0.4, visual_min_confidence: float = 0.55) -> None:
        if (flow_max_age_frames < 1 or not isfinite(threat_horizon_s) or threat_horizon_s <= 0
                or not 0 <= visual_min_confidence <= 1):
            raise ValueError("invalid fusion thresholds")
        self._initial_spec = self._checked_spec(spec) if spec is not None else build_default_v3_graph()
        self._renew_default = spec is None
        self.flow_max_age_frames = flow_max_age_frames
        self.threat_horizon_s = threat_horizon_s
        self.visual_min_confidence = visual_min_confidence
        self.attributor = RewardAttributor()
        self.topo_map = WorldTopoMap()
        self.modal_progressor = ModalProgressor()
        self._gesture_controller: GeneralistGestureController | None = None
        self._match_planner = MatchSwapPlanner()
        self._rotation_planner = CyclicRotationPlanner()
        self.reset_game()

    @property
    def gesture_controller(self) -> GeneralistGestureController:
        """Expose receipt calibration when the optional GGA gesture support is used."""
        if self._gesture_controller is None:
            from .gesture_prober import GeneralistGestureController

            self._gesture_controller = GeneralistGestureController()
        return self._gesture_controller

    @staticmethod
    def _checked_spec(spec: CPGv3GraphSpec) -> CPGv3GraphSpec:
        checked, errors = validate_cpg_v3_graph({
            "schema_version": spec.schema_version, "initial_node": spec.initial_node,
            "nodes": list(spec.nodes), "goal_weights": dict(spec.goal_weights), "ttl_frames": spec.ttl_frames,
            "edges": [{key: getattr(edge, key) for key in _EDGE_FIELDS} for edge in spec.edges],
        })
        if checked is None:
            raise ValueError("; ".join(errors))
        return checked

    def _activate(self, spec: CPGv3GraphSpec, *, renew: bool, frame: int | None = None) -> None:
        self.spec = spec
        self.state = spec.initial_node
        self._graph_start = frame
        self._renew_graph = renew
        self._edges = {
            node: tuple(sorted(
                (edge for edge in spec.edges if edge.src == node),
                key=lambda edge: (edge.priority, spec.goal_weights.get(_NODE_GOAL.get(edge.dst, ""), 0.0)),
                reverse=True,
            )) for node in spec.nodes
        }

    def install_graph(self, spec: CPGv3GraphSpec, *, frame: int | None = None) -> None:
        """Replace the active policy without losing world evidence."""
        self._activate(self._checked_spec(spec), renew=False, frame=frame)

    def _clear_transient(self, frame: int) -> None:
        self._frame_floor = frame
        self._last_frame: int | None = None
        self._generation: tuple[int, int] | None = None
        self._last_flow_frame: int | None = None
        self._pending_camera_dx = self._pending_camera_dy = 0.0
        self._samples: deque[_SceneSample] = deque()
        self._last_visual_frame: int | None = None
        self.modal_progressor.reset()
        self._slide_planner.reset()
        self.state = self.spec.initial_node

    def on_restart(self, frame: int) -> None:
        """Retain stable cell classifications and attribution across runs of one game."""
        self.attributor.on_restart()
        static = [(cell, entry.state) for cell, entry in self.topo_map.nodes.items()
                  if entry.state in _STATIC_NODE_STATES]
        self.topo_map.reset_game()
        for cell, state in static:
            self.topo_map.mark_node(cell, state)
        if self._gesture_controller is not None:
            self._gesture_controller.on_restart()
        self._clear_transient(frame)
        if self._renew_graph:
            self._graph_start = frame

    def reset_game(self) -> None:
        """Return to the configured initial graph and drop all learned state."""
        self.attributor.reset_game()
        self.topo_map.reset_game()
        if self._gesture_controller is not None:
            self._gesture_controller.on_new_game()
        self._slide_planner = BoundedSlidePlanner()
        self._activate(self._initial_spec, renew=self._renew_default)
        self._clear_transient(0)

    def record_modal_failure(self, candidate_id: str, frame: int, scene_epoch: int, *,
                             episode_epoch: int | None = None) -> None:
        if episode_epoch is None or self._generation == (episode_epoch, scene_epoch):
            self.modal_progressor.record_failure(candidate_id, frame, scene_epoch)

    def _observe_topology(self, obs: CPGv3Observation, flow: FlowSnapshot | None) -> None:
        if flow is not None and (self._last_flow_frame is None or flow.source_frame > self._last_flow_frame):
            prior = self._last_flow_frame if self._last_flow_frame is not None else self._last_frame
            gap = max(1, flow.source_frame - prior) if prior is not None else 1
            camera = flow.camera
            if camera.confidence > 0 and all(isfinite(value) for value in (camera.dx, camera.dy)):
                self._pending_camera_dx -= camera.dx * gap
                self._pending_camera_dy -= camera.dy * gap
            self._last_flow_frame = flow.source_frame
        if obs.hero_xy is not None and _view_available(obs):
            width, height = obs.viewport_wh
            version = obs.topo_state_version
            if version is not None and version < self.topo_map.state_version:
                version = None
            self.topo_map.observe_frame(
                (obs.hero_xy[0] / width, obs.hero_xy[1] / height),
                (self._pending_camera_dx, self._pending_camera_dy),
                obs.topo_attempted_direction, state_version=version,
            )
            self._pending_camera_dx = self._pending_camera_dy = 0.0
        for cell, state in obs.topo_cells.items():
            self.topo_map.mark_node(cell, state)

    def _attribute(self, obs: CPGv3Observation, entities: tuple[CPGv3Entity, ...]) -> None:
        for interval in obs.no_op_intervals:
            if self._frame_floor <= interval.start_frame < interval.end_frame <= obs.frame + 1:
                self.attributor.record_noop(interval)
        for event in obs.exposures:
            if self._frame_floor <= event.start_frame < event.end_frame <= obs.frame + 1:
                self.attributor.record_exposure(event)

        signatures: dict[str | int, str | None] = {}
        contacts = set()
        for entity in entities:
            key = _signature_key(entity.signature)
            if entity.track_id is not None:
                old = signatures.setdefault(entity.track_id, key)
                if old != key:
                    signatures[entity.track_id] = None
            if obs.hero_xy is not None and hypot(
                entity.xy[0] - obs.hero_xy[0], entity.xy[1] - obs.hero_xy[1],
            ) <= entity.radius:
                contacts.add(key)
        contact = _signature_key(obs.contact_signature)
        if contact is None and len(contacts) == 1:
            contact = next(iter(contacts))
        self._samples.append(_SceneSample(obs.frame, signatures, contact))
        # A flash can settle after up to four disturbed visual observations.
        earliest = max(self._frame_floor, obs.frame - max(self.flow_max_age_frames, 5 * obs.cadence))
        while self._samples and self._samples[0].frame < earliest:
            self._samples.popleft()

        summary = obs.visual_summary
        if (summary is None or not earliest <= summary.frame <= obs.frame
                or self._last_visual_frame is not None and summary.frame <= self._last_visual_frame):
            return
        self._last_visual_frame = summary.frame
        for event in summary.events:
            pickup = event.kind == "pickup_vanish" and event.polarity == 1
            harm = event.kind == "screen_flash_harm" and event.polarity == -1
            if not (pickup or harm) or not self.visual_min_confidence <= event.confidence <= 1:
                continue
            onset = event.details.get("disappearance_frame" if pickup else "onset_frame", event.frame)
            if type(onset) is not int or not earliest <= onset <= event.frame <= summary.frame:
                continue
            sample = next((item for item in reversed(self._samples) if item.frame <= onset), None)
            if sample is None:
                continue
            signature = sample.contact
            if pickup:
                ids = event.details.get("entities", ())
                if len(ids) != 1 or ids[0] is None:
                    continue
                # On disappearance the track may already be absent from the current sample.
                signature = next((item.signatures[ids[0]] for item in reversed(self._samples)
                                  if onset - obs.cadence <= item.frame <= onset and ids[0] in item.signatures), None)
            if signature is not None and onset - sample.frame <= obs.cadence:
                self.attributor.record_exposure(ExposureEvent(
                    signature, onset, event.frame + 1,
                    score_delta=float(pickup), health_delta=-float(harm),
                ))

    def _roles(self, candidates: tuple[CPGv3Entity, ...], threats: Sequence[CPGv3Entity],
               ) -> tuple[list[CPGv3Entity], list[CPGv3Entity]]:
        rewards = []
        hazards = list(threats)
        threat_ids = {entity.track_id for entity in threats if entity.track_id is not None}
        roles = {}
        for entity in candidates:
            key = _signature_key(entity.signature)
            if key is None or entity.track_id in threat_ids or entity in threats:
                continue
            if key not in roles:
                roles[key] = self.attributor.belief_for(key).role
            if roles[key] == "reward":
                rewards.append(entity)
            elif roles[key] == "hazard":
                hazards.append(entity)
        return rewards, hazards

    def _imminent_threats(self, obs: CPGv3Observation, hazards: list[CPGv3Entity],
                          flow: FlowSnapshot | None) -> tuple[list[CPGv3Entity], bool]:
        imminent = []
        if obs.hero_xy is not None and hazards:
            xy = np.asarray([entity.xy for entity in hazards]) - obs.hero_xy
            velocity = np.asarray([entity.velocity for entity in hazards]) - obs.hero_vel
            radius = np.asarray([entity.radius for entity in hazards])
            times = first_contact_time(xy, velocity, radius)
            imminent.extend(entity for entity, time in zip(hazards, times, strict=True)
                            if time <= self.threat_horizon_s * _INPUT_FPS)
        urgent = False
        if flow is not None:
            width, height = obs.viewport_wh
            age_frames = obs.frame - flow.source_frame
            age_s = age_frames / _INPUT_FPS
            for cluster in flow.clusters:
                ttc = cluster.ttc_looming_s
                if ttc is None or not isfinite(ttc) or not 0 <= ttc <= self.threat_horizon_s + age_s:
                    continue
                urgent = True
                if _view_available(obs):
                    imminent.append(CPGv3Entity(((cluster.x + cluster.vx * age_frames) * width,
                                                 (cluster.y + cluster.vy * age_frames) * height)))
        return imminent, urgent or bool(imminent)

    def _advance(self, facts: dict[str, Any], topo_direction: Callable[[], Direction | None]) -> None:
        for edge in self._edges[self.state]:
            if edge.when_fact == "topo_available" and "topo_available" not in facts:
                facts["topo_available"] = topo_direction() is not None
            if _edge_matches(edge, facts):
                self.state = edge.dst
                return

    @staticmethod
    def _topo_plan(obs: CPGv3Observation, direction: Direction | None) -> BehaviorPlan:
        if direction is None:
            return _skip("no_topological_route")
        puzzle = obs.sokoban_state
        if puzzle is not None:
            box = (puzzle.hero_position[0] + direction[0], puzzle.hero_position[1] + direction[1])
            if box in puzzle.walls or (box in puzzle.boxes and is_push_deadlock(
                puzzle.walls, puzzle.goals, box, direction, puzzle.boxes,
            )):
                return _skip("sokoban_deadlock")
        name = _CARDINAL_NAMES[direction]
        if obs.safe_directions is not None and not any(
            option in obs.safe_directions for option in (direction, name, f"move_{name}")
        ):
            return _skip("no_safe_verified_direction")
        return plan_eight_way_move(obs.verified_controls, direction, (direction,))

    @staticmethod
    def _timed_plan(obs: CPGv3Observation) -> BehaviorPlan:
        if obs.target_hit_frame is None:
            return _skip("no_timing_target")
        controls = obs.verified_controls.get("controls", obs.verified_controls)
        if not isinstance(controls, Mapping):
            return _skip("no_verified_timed_control")
        roles = (obs.timed_action_role,) if obs.timed_action_role is not None else _TIMED_ACTION_ROLES
        choices = set()
        for role in roles:
            entry = controls.get(role)
            latency = obs.input_latency_frames
            if isinstance(entry, Mapping):
                if entry.get("verified", True) is not True:
                    continue
                if latency is None:
                    latency = entry.get("latency_frames", 0.0)
                entry = entry.get("key")
            if isinstance(entry, str) and entry:
                latency = 0.0 if latency is None else latency
                if not isinstance(latency, Real) or isinstance(latency, bool) or not isfinite(latency) or latency < 0:
                    return _skip("invalid_pulse_timing")
                choices.add((entry, latency))
        if len(choices) != 1:
            return _skip("ambiguous_timed_control" if choices else "no_verified_timed_control")
        key, latency = choices.pop()
        return plan_timed_pulse(obs.frame, obs.cadence, obs.target_hit_frame, key,
                                obs.pulse_hold_frames, latency, verified_controls=obs.verified_controls)

    def _gesture_proposal(self, node: str, obs: CPGv3Observation,
                          keys: Mapping[str, str]) -> ActionProposal | None:
        mouse = _allows_mouse(obs.capabilities)
        if node == "drag_vector":
            if not mouse or obs.drag_start_xy is None or obs.drag_end_xy is None:
                return None
            return self.gesture_controller.propose_drag_vector(
                start_xy=obs.drag_start_xy, end_xy=obs.drag_end_xy, viewport=obs.viewport_wh, steps=obs.drag_steps,
            )
        if node == "throttle_sustain":
            throttle = keys.get("throttle")
            steer = keys.get(obs.steer_role) if obs.steer_role is not None else None
            if throttle is None or (obs.steer_role is not None and steer is None):
                return None
            return self.gesture_controller.propose_throttle_sustain(
                throttle_key=throttle, steer_key=steer, hold_frames=obs.throttle_hold_frames,
            )
        xy = obs.hold_release_xy
        if xy is not None:
            if not mouse or obs.hold_release_role is not None:
                return None
            key = None
        else:
            roles = (obs.hold_release_role,) if obs.hold_release_role is not None else _TIMED_ACTION_ROLES
            candidates = {keys[role] for role in roles if role in keys}
            if len(candidates) != 1:
                return None
            key = candidates.pop()
        return self.gesture_controller.propose_hold_release(
            key=key, mouse_xy=xy, viewport=obs.viewport_wh, target_distance_px=obs.target_distance_px,
        )

    def _puzzle_proposal(self, obs: CPGv3Observation, keys: Mapping[str, str]) -> ActionProposal | None:
        if obs.match_grid is not None and obs.slide_grid is None:
            if (not _allows_mouse(obs.capabilities) or not isinstance(obs.match_cell_bboxes, Mapping)
                    or not obs.match_cell_bboxes
                    or not _bounded_grid(obs.match_grid, 8)):
                return None
            swap = self._match_planner.best_swap(obs.match_grid)
            if swap is None:
                return None
            first = _cell_center(obs.match_cell_bboxes.get(swap.cell_a), obs.viewport_wh)
            second = _cell_center(obs.match_cell_bboxes.get(swap.cell_b), obs.viewport_wh)
            if first is None or second is None or first == second:
                return None
            return ActionProposal("sequence", {"steps": [
                {"keys": [], "buttons": ["left"], "x": first[0], "y": first[1], "duration_frames": 1},
                {"keys": [], "buttons": [], "duration_frames": 1},
                {"keys": [], "buttons": ["left"], "x": second[0], "y": second[1], "duration_frames": 1},
                {"keys": [], "buttons": [], "duration_frames": 0},
            ]}, 3, "cpg_v3:match_swap")

        if not any(f"move_{name}" in keys for name in _CARDINAL_DIRECTIONS):
            return None
        if obs.slide_grid is not None:
            if (not _bounded_grid(obs.slide_grid, 4)
                    or (obs.slide_goal is not None and not _bounded_grid(obs.slide_goal, 4))):
                return None
            slide = self._slide_planner.next_move(obs.slide_grid, obs.slide_goal)
            if slide is None:
                return None
            name = slide.direction
        else:
            if not all(_finite_number(angle) for angle in (obs.current_deg, obs.target_deg, obs.step_deg)):
                return None
            turn = self._rotation_planner.plan_turn(
                current_deg=obs.current_deg, target_deg=obs.target_deg, step_deg=obs.step_deg,
                angular_drift_deg=obs.angular_drift_deg, tolerance_deg=obs.tolerance_deg,
            )
            if not turn.steps:
                return None
            name = turn.direction
        direction = _CARDINAL_DIRECTIONS[name]
        if obs.safe_directions is not None and not any(
            option in obs.safe_directions for option in (direction, name, f"move_{name}")
        ):
            return None
        # Re-observe after a single pulse, including when rotation needs several turns.
        return plan_eight_way_move(keys, direction, (direction,), hold_frames=1)

    def _optional_plan(self, node: str, obs: CPGv3Observation) -> BehaviorPlan:
        if not _view_available(obs):
            return _skip("invalid_viewport")
        stamp = FrameStamp(obs.episode_epoch, obs.scene_epoch, obs.frame)
        dispatch_frame = (obs.frame // obs.cadence + 1) * obs.cadence
        keys = {role: entry["key"] for role, entry in verified_control_entries(
            obs.verified_controls, stamp, through_frame=dispatch_frame,
        ).items()}
        try:
            from gga.protocol import validate

            proposal = (self._puzzle_proposal(obs, keys) if node == "puzzle_step"
                        else self._gesture_proposal(node, obs, keys))
            if proposal is None or proposal.abstained:
                return _skip(f"{node}_unavailable")
            params = validate(proposal.tool, proposal.action_params(), *obs.viewport_wh)
        except (ImportError, TypeError, ValueError, OverflowError):
            return _skip(f"invalid_{node}_input")
        return BehaviorPlan(proposal.tool, params, proposal.lease_frames, proposal.evidence,
                            reason=node, hold_frames=proposal.lease_frames)

    def _dispatch(self, obs: CPGv3Observation, rewards: list[CPGv3Entity],
                  hazards: list[CPGv3Entity], hazard_imminent: bool,
                  topo_direction: Direction | None, timed_plan: BehaviorPlan | None) -> BehaviorPlan:
        node = self.state
        if node == "modal_interact":
            candidates = (item for item in obs.modal_candidates if item.get("episode_epoch", obs.episode_epoch)
                          == obs.episode_epoch)
            return self.modal_progressor.plan(candidates, obs.frame, obs.scene_epoch,
                                             capabilities=obs.capabilities, viewport_wh=obs.viewport_wh)
        if node in {"observe", "wait"}:
            return _skip(node)
        if hazard_imminent and node != "evade":
            return _skip("imminent_hazard")
        if node in OPTIONAL_V3_NODES:
            return self._optional_plan(node, obs)
        if node == "timed_window":
            return timed_plan if timed_plan is not None else self._timed_plan(obs)
        if node == "probe":
            if obs.probe_direction is None or obs.safe_directions is None:
                return _skip("no_verified_probe")
            return plan_eight_way_move(obs.verified_controls, obs.probe_direction,
                                      obs.safe_directions, hold_frames=1)
        if obs.hero_xy is None:
            return _skip("no_hero_position")
        if node == "navigate_topo":
            return self._topo_plan(obs, topo_direction)
        if node == "pointer_aim":
            target = obs.pointer_target
            if target is None:
                return _skip("no_pointer_target")
            return plan_pointer_aim_or_drag(
                obs.capabilities, obs.hero_xy, target.xy, target.velocity, obs.projectile_speed_px_per_frame,
                viewport_wh=obs.viewport_wh, mode=obs.pointer_mode, hold_frames=obs.pointer_hold_frames,
                drag_start_xy=obs.drag_start_xy, drag_end_xy=obs.drag_end_xy,
            )
        targets = hazards if node == "evade" else rewards
        if not targets:
            return _skip("no_imminent_threat" if node == "evade" else "no_confirmed_reward")
        hx, hy = obs.hero_xy
        target = min(targets, key=lambda item: hypot(item.xy[0] - hx, item.xy[1] - hy))
        dx, dy = target.xy[0] - hx, target.xy[1] - hy
        vector = (-dx, -dy) if node == "evade" else (dx, dy)
        return plan_eight_way_move(obs.verified_controls, vector, obs.safe_directions)

    def step(self, obs: CPGv3Observation) -> BehaviorPlan:
        """Advance the FSM and dispatch one plan, with one extra edge allowed via observe."""
        if type(obs.frame) is not int or obs.frame < self._frame_floor or type(obs.cadence) is not int or obs.cadence < 1:
            return _skip("invalid_observation_frame")
        if obs.hero_xy is not None and (len(obs.hero_xy) != 2 or not all(isfinite(coord) for coord in obs.hero_xy)):
            obs = replace(obs, hero_xy=None)
        generation = obs.episode_epoch, obs.scene_epoch
        if self._generation is not None and generation != self._generation:
            if generation < self._generation:
                return _skip("stale_observation_generation")
            if generation[0] != self._generation[0]:
                if self._gesture_controller is not None:
                    self._gesture_controller.on_new_game()
                self._slide_planner = BoundedSlidePlanner()
            self.topo_map.reset_game()
            self._clear_transient(obs.frame)
        if self._last_frame is not None and obs.frame <= self._last_frame:
            return _skip("stale_observation_frame")
        self._generation = generation

        flow = obs.flow_snapshot
        if (flow is not None and (flow.episode_epoch != obs.episode_epoch or flow.source_frame < self._frame_floor
                or not 0 <= obs.frame - flow.source_frame <= self.flow_max_age_frames
                or self._last_flow_frame is not None and flow.source_frame < self._last_flow_frame)):
            flow = None
        self._observe_topology(obs, flow)
        self._last_frame = obs.frame
        candidates = (*obs.rewards, *_mark_entities(obs))
        pointer = (obs.pointer_target,) if obs.pointer_target is not None else ()
        self._attribute(obs, (*candidates, *obs.threats, *pointer))
        rewards, hazards = self._roles(candidates, obs.threats)
        imminent, hazard_imminent = self._imminent_threats(obs, hazards, flow)
        hazard_imminent |= fact_is_true(obs.facts, "hazard_imminent")

        if self._graph_start is None:
            self._graph_start = obs.frame
        if not 0 <= obs.frame - self._graph_start < self.spec.ttl_frames:
            if not self._renew_graph:
                return _skip("graph_expired")
            self._graph_start = obs.frame
            self.state = self.spec.initial_node

        topo_route = None
        topo_searched = False

        def next_direction() -> Direction | None:
            nonlocal topo_route, topo_searched
            if not topo_searched and obs.hero_xy is not None and _view_available(obs):
                topo_route = self.topo_map.plan_next_direction()
                topo_searched = True
            return topo_route

        timed_plan = None
        if obs.target_hit_frame is not None and not hazard_imminent:
            timed_plan = self._timed_plan(obs)
        facts = dict(obs.facts)
        facts.pop("topo_available", None)
        if hazard_imminent:
            facts["hazard_imminent"] = True
        facts.update({
            "observation_ready": True,
            "reward_visible": bool(rewards),
            "pointer_target_visible": obs.pointer_target is not None,
            "phase_window_ready": facts.get("phase_window_ready", timed_plan is not None and not timed_plan.abstained),
            "modal_open": facts.get("modal_open", bool(obs.modal_candidates)),
        })
        previous = self.state
        self._advance(facts, next_direction)
        if previous != "observe" and self.state == "observe":
            self._advance(facts, next_direction)
        direction = next_direction() if self.state == "navigate_topo" and not hazard_imminent else None
        plan = self._dispatch(obs, rewards, imminent, hazard_imminent, direction, timed_plan)
        return replace(plan, skill_id=self.state)
