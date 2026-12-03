"""Frame-leased bridge from CPG v3 model responses to the CPU graph runtime."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from threading import Lock
from types import MappingProxyType
from typing import Any

import numpy as np
from PIL import Image

from . import cpg_v3_prompt, som
from .compiler import decode_json_output, resolve_semantic_entities, semantic_bindings_from_roles
from .contracts import ActionProposal, FrameStamp, FrameView, TargetHandle
from .cpg_v3_graph import (
    ALLOWED_V3_FACTS, ALLOWED_V3_NODES, OPTIONAL_V3_NODES, SCHEMA_VERSION,
    CPGv3Entity, CPGv3GraphSpec, CPGv3Observation, CPGv3Runtime, validate_cpg_v3_graph, verified_control_entries,
)
from .dsl import DSLValidationError
from .policy_engine import PolicySpec, validate_policy_spec
from .safety_shield import ContactTracks, SafetyShield


_ACTION_NODES = {
    "evade_max_ttc": "evade",
    "chase_reward": "pursue_8way",
    "fire_primary": "pointer_aim",
    "explore_roi": "probe",
    "grid_advance": "navigate_topo",
    "platform_jump": "timed_window",
    "commit_turn": "modal_interact",
    "ui_affordance": "modal_interact",
    "heuristic_default": "pursue_8way",
}


@dataclass(frozen=True, slots=True)
class CPGv3CompiledArtifact:
    stamp: FrameStamp
    ttl_frames: int
    raw_valid: bool
    repaired: bool
    dropped_fabricated_marks: int
    graph_spec: CPGv3GraphSpec
    role_assignments: Mapping[str, str]
    role_bindings: Mapping[str, Any] = field(default_factory=dict)
    _control_records: Mapping[str, Mapping[str, Any]] = field(default_factory=dict, repr=False, compare=False)
    _session: object | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "role_assignments", MappingProxyType(dict(self.role_assignments)))
        object.__setattr__(self, "role_bindings", MappingProxyType(dict(self.role_bindings)))
        object.__setattr__(self, "_control_records", MappingProxyType({
            role: MappingProxyType(dict(witness, provenance=tuple(witness["provenance"])))
            for role, witness in self._control_records.items()
        }))

    def is_current(self, stamp: FrameStamp) -> bool:
        return self.stamp.same_generation(stamp) and 0 <= stamp.frame - self.stamp.frame < self.ttl_frames


@dataclass(frozen=True, slots=True)
class CPGv3AdapterStats:
    prompts_built: int = 0
    parses_raw_valid: int = 0
    parses_repaired: int = 0
    parses_rejected: int = 0
    fabricated_marks_dropped: int = 0
    graphs_mounted: int = 0
    stale_artifacts_rejected: int = 0
    steps_executed: int = 0  # Calls into the runtime, including runtime abstentions.
    steps_abstained: int = 0  # Step calls yielding no action or a skip.
    shield_vetoes: int = 0


def _plain_mark_map(marks: Sequence[som.MarkItem | Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    mark_map = {}
    for idx, item in enumerate(marks[:som.MAX_SOM_MARKS], 1):
        if isinstance(item, som.MarkItem):
            mark_id = item.mark_id or f"M{idx}"
            info = {"bbox_norm": [item.x, item.y, item.w, item.h], "vel_norm": [item.vx, item.vy],
                    "kind_hint": item.kind_hint, "text": item.text}
        else:
            mark_id = str(item.get("mark_id") or f"M{idx}")
            info = {
                "bbox_norm": [max(lo, min(1.0, float(item.get(key, default))))
                              for key, lo, default in (("x", 0.0, 0.5), ("y", 0.0, 0.5),
                                                       ("w", 0.01, 0.05), ("h", 0.01, 0.05))],
                "vel_norm": [float(item.get("vx", 0.0)), float(item.get("vy", 0.0))],
                "kind_hint": item.get("kind_hint", "entity"),
                "text": item.get("text", ""),
            }
        mark_map.setdefault(mark_id, info)
    return mark_map


def _compile_graph(policy: PolicySpec) -> CPGv3GraphSpec | None:
    edges = []
    action_nodes: dict[str, None] = {}
    for priority, rule in enumerate(policy.rules):
        node = _ACTION_NODES[rule.action_kind]
        action_nodes[node] = None
        edges.append({"src": "observe", "dst": node, "when_fact": rule.when_fact,
                      "when_op": rule.when_op, "when_value": rule.when_value, "priority": -priority})
    # The runtime follows one extra edge via observe, so every action rechecks rule order each frame.
    edges.extend({"src": node, "dst": "observe", "when_fact": "observation_ready",
                  "when_op": "eq", "when_value": True, "priority": 0} for node in action_nodes)
    scale = max(1.0, *policy.weights.values())
    spec, _ = validate_cpg_v3_graph({
        "schema_version": SCHEMA_VERSION, "nodes": ["observe", *action_nodes], "initial_node": "observe",
        "edges": edges, "goal_weights": {name: weight / scale for name, weight in policy.weights.items()},
        "ttl_frames": policy.ttl_frames,
    })
    return spec


def _contact_tracks(observation: CPGv3Observation, fps: float) -> ContactTracks:
    hero = np.asarray(observation.hero_xy, dtype=float) if observation.hero_xy is not None else None
    velocity = np.asarray(observation.hero_vel, dtype=float) * fps
    if hero is not None and (hero.shape != (2,) or not np.isfinite(hero).all() or not np.isfinite(velocity).all()):
        hero = None
    threats = np.asarray([
        (*entity.xy, entity.velocity[0] * fps, entity.velocity[1] * fps, entity.radius)
        for entity in observation.threats
    ], dtype=float).reshape(-1, 5)
    valid = np.isfinite(threats).all(axis=1) & (threats[:, 4] >= 0)
    return ContactTracks(hero, velocity, threats[valid], frozenset(), np.inf, not valid.all())


class CPGv3VLMAdapter:
    """Compile model policy hints while keeping live action evidence in the runtime."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._runtime = CPGv3Runtime()
        self._counts: Counter[str] = Counter()
        self._mounted: CPGv3CompiledArtifact | None = None
        self._mounted_keys: dict[str, str] = {}
        self._latest_stamp: tuple[int, int, int] | None = None
        self._session = object()

    def stats(self) -> CPGv3AdapterStats:
        with self._lock:
            return CPGv3AdapterStats(**self._counts)

    def build_prompt_bundle(
        self, *, stamp: FrameStamp, image_bgr: np.ndarray, marks: Sequence[Any],
        facts: Mapping[str, Any], verified_controls: Mapping[str, Any], brief: str = "",
        use_som: bool = True, few_shot_k: int = 3, graph_output: bool = False,
    ) -> dict[str, Any]:
        """Return processor messages, BGR pixels and visible IDs. Opt in to graph JSON for optional nodes."""
        with self._lock:
            session = self._session
        if use_som:
            overlay, mark_map = som.render_som(Image.fromarray(image_bgr[..., ::-1]), marks)
            rendered = np.asarray(overlay)[..., ::-1].copy()
        else:
            mark_map = _plain_mark_map(marks)
            rendered = image_bgr.copy()
        world = dict(facts)
        if brief:
            world["brief"] = brief
        world["verified_controls"] = {
            role: entry["key"] for role, entry in verified_control_entries(verified_controls, stamp).items()
        }
        messages = cpg_v3_prompt.build_cpg_v3_messages(world, mark_map, use_som=use_som, few_shot=False)
        if graph_output:
            messages[0]["content"][0]["text"] = (
                "Choose behavior nodes for the live CPU controller. Return one JSON object with "
                f'schema_version "{SCHEMA_VERSION}", nodes, initial_node, edges, goal_weights, and ttl_frames. '
                f"Allowed nodes: {', '.join(sorted(ALLOWED_V3_NODES))}. "
                "Set initial_node to a listed node. Supply up to 16 edges with src, dst, when_fact, "
                "when_op (eq or ne), when_value (TRUE, FALSE or UNKNOWN), and integer priority. "
                f"Allowed facts: {', '.join(sorted(ALLOWED_V3_FACTS))}. "
                "Use weights in 0..1 for survive, reward, progress or explore, with a positive weight. "
                "Set ttl_frames to an integer in 60..2400. All keys, coordinates and recognized puzzle "
                "state come from live observations. Omit them from the graph."
            )
        else:
            examples = []
            for example in cpg_v3_prompt.select_few_shot(world, few_shot_k):
                examples.extend((
                    {"role": "user", "content": [{"type": "text", "text": example.input_text}]},
                    {"role": "assistant", "content": [{"type": "text", "text": example.output_text}]},
                ))
            messages[1:1] = examples
        valid_mark_ids = frozenset(json.loads(messages[-1]["content"][-1]["text"])["marks"])
        with self._lock:
            if session is self._session:
                self._counts["prompts_built"] += 1
        return {"stamp": stamp, "messages": messages, "image_bgr": rendered, "valid_mark_ids": valid_mark_ids}

    def compile_vlm_response(
        self, raw_text: str, *, stamp: FrameStamp, valid_mark_ids: Collection[str],
        verified_controls: Mapping[str, Any],
    ) -> CPGv3CompiledArtifact | None:
        """Accept a strict graph or repair and compile the legacy prompt policy."""
        with self._lock:
            session = self._session
        artifact = None
        dropped = 0
        try:
            graph = validate_cpg_v3_graph(raw_text)[0] if isinstance(raw_text, str) else None
            raw_valid = graph is not None
            roles = {}
            if graph is not None and isinstance(raw_text, str):
                try:
                    parsed = decode_json_output(raw_text)
                except DSLValidationError:
                    parsed = None
                if isinstance(parsed, dict) and isinstance(parsed.get("roles"), dict):
                    roles = parsed["roles"]
            if graph is None:
                report = cpg_v3_prompt.repair_cpg_v3_json_report(raw_text, valid_mark_ids)
                dropped = len(report.dropped_mark_ids)
                if report.parsed and not report.errors:
                    doc = json.loads(report.text)
                    policy, _ = validate_policy_spec(doc["policy"])
                    graph = _compile_graph(policy) if policy is not None else None
                    roles = doc["roles"]
                    if graph is not None and not report.repairs:
                        try:
                            raw_valid = decode_json_output(raw_text) == doc
                        except DSLValidationError:
                            pass
            if graph is not None:
                role_bindings = {}
                if isinstance(roles, dict) and roles:
                    role_bindings = semantic_bindings_from_roles(roles, stamp, graph.ttl_frames)
                artifact = CPGv3CompiledArtifact(
                    stamp, graph.ttl_frames, raw_valid, not raw_valid, dropped, graph, roles,
                    role_bindings=role_bindings,
                    _control_records=verified_control_entries(verified_controls, stamp), _session=session,
                )
        except (ValueError, RecursionError):
            pass
        with self._lock:
            if session is not self._session:
                return None
            self._counts["fabricated_marks_dropped"] += dropped
            if artifact is None:
                self._counts["parses_rejected"] += 1
            else:
                self._counts["parses_raw_valid" if artifact.raw_valid else "parses_repaired"] += 1
        return artifact

    def _accept_stamp(self, stamp: FrameStamp) -> bool:
        key = stamp.episode_epoch, stamp.scene_epoch, stamp.frame
        if self._latest_stamp is not None and key < self._latest_stamp:
            return False
        self._latest_stamp = key
        return True

    def mount(self, artifact: CPGv3CompiledArtifact, current_stamp: FrameStamp) -> bool:
        with self._lock:
            mounted = self._mounted
            older_source = (
                mounted is not None and mounted.stamp.same_generation(artifact.stamp)
                and artifact.stamp.frame < mounted.stamp.frame
            )
            if (not self._accept_stamp(current_stamp) or artifact._session is not self._session
                    or not artifact.is_current(current_stamp) or older_source):
                self._counts["stale_artifacts_rejected"] += 1
                return False
            self._runtime.install_graph(artifact.graph_spec, frame=artifact.stamp.frame)
            self._mounted = artifact
            # A usable graph can outlive the key witnesses that it was compiled against.
            self._mounted_keys = {
                role: entry["key"]
                for role, entry in verified_control_entries(artifact._control_records, current_stamp).items()
            }
            self._counts["graphs_mounted"] += 1
            return True

    @staticmethod
    def _mark_targets(marks: Sequence[Any], stamp: FrameStamp) -> tuple[TargetHandle, ...]:
        targets = []
        for item in marks or ():
            if isinstance(item, som.MarkItem):
                mark_id, x, y, w, h, vx, vy = item.mark_id, item.x, item.y, item.w, item.h, item.vx, item.vy
            elif isinstance(item, Mapping):
                mark_id = item.get("mark_id")
                x, y, w, h = (item.get(key, default) for key, default in (("x", 0.5), ("y", 0.5), ("w", 0.05), ("h", 0.05)))
                vx, vy = item.get("vx", 0.0), item.get("vy", 0.0)
            else:
                continue
            if not isinstance(mark_id, str) or not mark_id:
                continue
            try:
                coords = [float(value) for value in (x, y, w, h, vx, vy)]
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(value) for value in coords):
                continue
            px, py, pw, ph, pvx, pvy = coords
            if not (0 < pw <= 1 and 0 < ph <= 1):
                continue
            targets.append(TargetHandle(
                mark_id, "entity", mark_id, px, py, pw, ph, 1.0, stamp.frame + 1,
                stamp.scene_epoch, stamp.episode_epoch, source_frame=stamp.frame, vx=pvx, vy=pvy,
            ))
        return tuple(targets)

    def _with_semantic_roles(self, artifact: CPGv3CompiledArtifact, observation: CPGv3Observation,
                             view: FrameView | None) -> CPGv3Observation:
        bindings = artifact.role_bindings
        if not bindings:
            return observation
        stamp = FrameStamp(observation.episode_epoch, observation.scene_epoch, observation.frame)
        targets = list(view.targets) if view is not None else []
        seen = {target.handle_id for target in targets}
        for target in self._mark_targets(observation.marks, stamp):
            if target.handle_id not in seen:
                targets.append(target)
                seen.add(target.handle_id)
        if not targets:
            return observation
        viewport = view.viewport if view is not None and min(view.viewport) > 0 else observation.viewport_wh
        entities = resolve_semantic_entities(bindings, stamp, tuple(targets), viewport, 20.0)
        if not entities:
            return observation
        hero = observation.hero_xy
        if hero is None:
            heroes = [entity for entity in entities if entity.role == "hero"]
            if heroes:
                best = max(heroes, key=lambda entity: (entity.confidence, entity.mark_id))
                hero = (best.x, best.y)
        hazard_ids = {entity.handle_id for entity in entities if entity.role == "hazard"}
        reward_ids = {entity.handle_id for entity in entities if entity.role == "reward"}
        threats = tuple(item for item in observation.threats if item.track_id not in reward_ids)
        rewards = tuple(item for item in observation.rewards if item.track_id not in hazard_ids)
        seen_threats = {item.track_id for item in threats}
        seen_rewards = {item.track_id for item in rewards}
        threats += tuple(
            CPGv3Entity((entity.x, entity.y), velocity=(entity.vx, entity.vy), radius=entity.radius,
                        track_id=entity.handle_id)
            for entity in entities if entity.role == "hazard" and entity.handle_id not in seen_threats
        )
        rewards += tuple(
            CPGv3Entity((entity.x, entity.y), velocity=(entity.vx, entity.vy), radius=entity.radius,
                        track_id=entity.handle_id)
            for entity in entities if entity.role == "reward" and entity.handle_id not in seen_rewards
        )
        return replace(observation, hero_xy=hero, threats=threats, rewards=rewards)

    def step(
        self, *, stamp: FrameStamp, observation: CPGv3Observation, shield: SafetyShield | None = None,
        view: FrameView | None = None, shield_state: Any = None, fps: float = 20.0,
        tracks: ContactTracks | None = None,
    ) -> ActionProposal | None:
        """Run an observation with matching provenance and optionally apply the live shield."""
        with self._lock:
            artifact = self._mounted
            if (not isinstance(observation, CPGv3Observation)
                    or stamp != FrameStamp(observation.episode_epoch, observation.scene_epoch, observation.frame)
                    or type(observation.cadence) is not int or observation.cadence < 1
                    or (view is not None and (view.stamp != stamp
                                               or view.input_state.get("grid_frames", 4) != observation.cadence))):
                self._counts["steps_abstained"] += 1
                return None
            if not self._accept_stamp(stamp) or artifact is None:
                self._counts["steps_abstained"] += 1
                return None
            if not artifact.is_current(stamp):
                self._mounted = None
                self._mounted_keys.clear()
                self._counts["stale_artifacts_rejected"] += 1
                self._counts["steps_abstained"] += 1
                return None
            cadence = observation.cadence
            dispatch_frame = (stamp.frame // cadence + 1) * cadence
            controls = {
                role: entry for role, entry in verified_control_entries(
                    observation.verified_controls, stamp, through_frame=dispatch_frame,
                ).items() if self._mounted_keys.get(role) == entry["key"]
            }
            observed = self._with_semantic_roles(artifact, observation, view)
            # Causal witnesses stay on `controls`. A role label cannot add a key.
            plan = self._runtime.step(replace(observed, verified_controls=controls))
            proposal: ActionProposal | None = plan
            if (view is not None and plan.skill_id in OPTIONAL_V3_NODES
                    and (plan.tool == "drag" or any("x" in step for step in plan.params.get("steps", ())))
                    and (view.viewport != observation.viewport_wh or "mouse" not in view.capabilities)):
                proposal = None
            press_frame = plan.scheduled_start_frame
            # Timed pulses can press after the grid where their sequence takes effect.
            if press_frame is not None and any(
                entry["valid_until_frame"] < press_frame and
                any(entry["key"] in step.get("keys", ()) for step in plan.params.get("steps", ()))
                for entry in controls.values()
            ):
                proposal = None
            self._counts["steps_executed"] += 1
            if shield is not None and view is not None:
                if shield_state is None and tracks is None:
                    tracks = _contact_tracks(observation, fps)
                guarded = shield.filter(view, shield_state, proposal, controls, fps=fps, tracks=tracks)
                if guarded is not proposal:
                    self._counts["shield_vetoes"] += 1
                proposal = guarded
            if proposal is None or proposal.abstained or proposal.tool == "skip":
                self._counts["steps_abstained"] += 1
            return None if proposal is not None and proposal.abstained else proposal

    def on_restart(self) -> None:
        with self._lock:
            self._runtime.on_restart(0)
            self._mounted = None
            self._mounted_keys.clear()
            self._latest_stamp = None
            self._session = object()

    def reset_for_new_game(self) -> None:
        with self._lock:
            self._runtime.reset_game()
            self._mounted = None
            self._mounted_keys.clear()
            self._latest_stamp = None
            self._session = object()
            self._counts.clear()
