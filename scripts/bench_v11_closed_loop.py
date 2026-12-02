"""CPU-only closed-loop benchmark for the Wave 11 decision stack.

The worlds render NumPy screenshots and provide simulated upstream sensor
observations (tracks, controls, and visible cells). They own physics and scoring.
The shared driver consumes those observations and executes CPG's wire actions.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import hypot
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.game_compiler.attribution import EntitySignature, ExposureEvent, NoOpInterval
from src.game_compiler.behaviors_v3 import BehaviorPlan
from src.game_compiler.cpg_v3_graph import (
    CPGv3Entity,
    CPGv3Observation,
    CPGv3Runtime,
    CPGv3SokobanState,
    build_default_v3_graph,
)
from src.game_compiler.flow_tracker import SparseFlowTracker
from src.game_compiler.runtime_guard import DegradeTier, RuntimeGuard
from src.game_compiler.topo_planner import Direction, NodeState
from src.game_compiler.ui_state import UIStateTracker
from src.game_compiler.visual_reward import VisualRewardDetector

WIDTH, HEIGHT = 128, 96
VIEWPORT = (WIDTH, HEIGHT)
CADENCE = 6
INPUT_FPS = 20
SEED = 118
SOAK_GAMES = 32
P95_LIMIT_MS = 5.0
MOVE_KEYS = {"move_up": "w", "move_down": "s", "move_left": "a", "move_right": "d"}
Point = tuple[float, float]
Box = tuple[int, int, int, int]


def _paint(image: np.ndarray, box: Box, shade: int) -> None:
    x, y, width, height = box
    image[y:y + height, x:x + width] = shade


def _dot(image: np.ndarray, point: Point, shade: int, radius: int = 2) -> None:
    x, y = map(round, point)
    image[max(0, y - radius):min(HEIGHT, y + radius + 1),
          max(0, x - radius):min(WIDTH, x + radius + 1)] = shade


def _inside(point: Point, box: Box) -> bool:
    x, y, width, height = box
    return x <= point[0] < x + width and y <= point[1] < y + height


def _direction(keys: tuple[str, ...]) -> Direction:
    return int("d" in keys) - int("a" in keys), int("s" in keys) - int("w" in keys)


@dataclass(frozen=True)
class Inputs:
    presses: tuple[tuple[int, tuple[str, ...]], ...] = ()
    click: Point | None = None

    @property
    def direction(self) -> Direction | None:
        return next((direction for _, keys in self.presses
                     if (direction := _direction(keys)) != (0, 0)), None)

    def __bool__(self) -> bool:
        return bool(self.presses) or self.click is not None


class InputQueue:
    """Dispatch sequences on the next decision grid using their wire durations."""

    def __init__(self) -> None:
        self.pending: list[tuple[int, tuple[str, ...]]] = []

    def advance(self, frame: int, plan: BehaviorPlan) -> Inputs:
        click = None
        if plan.tool == "click":
            click = plan.params["x"], plan.params["y"]
        elif plan.tool == "sequence":
            start = frame + CADENCE
            for step in plan.params["steps"]:
                duration = step["duration_frames"]
                if step["keys"] and duration > 0:
                    self.pending.append((start, tuple(step["keys"])))
                start += duration
        elif plan.tool != "skip":
            raise ValueError(f"Unsupported benchmark input {plan.tool!r}")
        cutoff = frame + CADENCE
        due = tuple(sorted(item for item in self.pending if item[0] <= cutoff))
        self.pending = [item for item in self.pending if item[0] > cutoff]
        return Inputs(due, click)


@dataclass(frozen=True)
class View:
    image: np.ndarray
    score_text: str | None
    health: int
    decision: CPGv3Observation


@dataclass(frozen=True)
class Feedback:
    contact: CPGv3Entity | None = None
    restarted: bool = False


class World:
    turns = 32
    controls: Mapping[str, object] = {}
    capabilities: frozenset[str] = frozenset()
    has_hud = True
    hero: Point | None = None

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.turn = self.score = 0
        self.health = 10
        self.events: Counter[str] = Counter()
        noise = self.rng.integers(54, 148, (HEIGHT // 3, WIDTH // 4), dtype=np.uint8)
        self.background = noise.repeat(3, axis=0).repeat(4, axis=1)

    def view(self) -> View:
        return View(self.render(), str(self.score) if self.has_hud else None, self.health,
                    CPGv3Observation(self.turn * CADENCE, CADENCE, VIEWPORT, self.capabilities,
                                     self.controls, self.hero, **self.sensors()))

    def sensors(self) -> dict:
        return {}

    def render(self) -> np.ndarray:
        return self.background.copy()

    def advance(self, inputs: Inputs) -> Feedback:
        self.turn += 1
        return Feedback()


class PickupField(World):
    turns = 40
    controls = MOVE_KEYS

    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        lane = int(self.rng.integers(56, 65))
        self.hero = (lane, 60)
        self.signature = EntitySignature.from_buckets("bright_cross", "small_sprite")
        # The first three offers pass through the starting position on both runs,
        # providing real contact outcomes before the policy knows the sprite's role.
        positions = [self.hero] * 3 + [(lane + dx, 60) for dx in (24, -22, 26, -18)]
        self.offers = dict(zip((3, 7, 11, 16, 22, 28, 34), positions, strict=True))
        self.pickups: dict[int, CPGv3Entity] = {}
        self.burst: Point | None = None

    def sensors(self) -> dict:
        return {"rewards": tuple(self.pickups.values())}

    def render(self) -> np.ndarray:
        image = super().render()
        self.draw_actors(image)
        return image

    def draw_actors(self, image: np.ndarray) -> None:
        _dot(image, self.hero, 26)
        for pickup in self.pickups.values():
            x, y = map(round, pickup.xy)
            image[y - 2:y + 3, x] = 246
            image[y, x - 2:x + 3] = 246
        if self.burst is not None:
            x, y = self.burst
            for dx, dy in ((-4, -4), (4, -4), (-4, 4), (4, 4)):
                _dot(image, (x + dx, y + dy), 250, 0)

    def advance(self, inputs: Inputs) -> Feedback:
        self.burst = None
        if inputs.direction is not None:
            dx, dy = inputs.direction
            x, y = self.hero
            self.hero = (min(WIDTH - 8, max(8, x + 6 * dx)), min(HEIGHT - 8, max(8, y + 6 * dy)))
        contact = next((item for item in self.pickups.values()
                        if hypot(self.hero[0] - item.xy[0], self.hero[1] - item.xy[1]) <= 3), None)
        if contact is not None:
            del self.pickups[contact.track_id]
            self.burst = contact.xy
            self.score += 1
            self.events["pickups"] += 1
        super().advance(inputs)
        if self.turn in self.offers:
            self.pickups[self.turn] = CPGv3Entity(self.offers[self.turn], self.signature, radius=4,
                                                    track_id=self.turn)
        return Feedback(contact)


class ZeroHudVisualPickup(PickupField):
    has_hud = False


class ScrollingShooter(PickupField):
    controls = {role: key for role, key in MOVE_KEYS.items() if role in {"move_left", "move_right"}}

    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.hazard_lane = self.hero[0] + 2

    def hazard(self) -> CPGv3Entity | None:
        if not 12 <= self.turn <= 22:
            return None
        return CPGv3Entity((self.hazard_lane, 47 + 4 * (self.turn - 12)),
                           velocity=(0, 4 / CADENCE), radius=8, track_id="projectile")

    def sensors(self) -> dict:
        hazard = self.hazard()
        return {**super().sensors(), "threats": (hazard,) if hazard is not None else ()}

    def render(self) -> np.ndarray:
        image = np.roll(self.background, 6 * self.turn, axis=0)
        self.draw_actors(image)
        if (hazard := self.hazard()) is not None:
            _dot(image, hazard.xy, 205, 3)
        return image

    def advance(self, inputs: Inputs) -> Feedback:
        feedback = super().advance(inputs)
        hazard = self.hazard()
        if hazard is not None and hypot(self.hero[0] - hazard.xy[0], self.hero[1] - hazard.xy[1]) <= hazard.radius:
            self.health -= 1
            self.score -= 1
            self.events["hazard_hits"] += 1
        return feedback


class MazeSokoban(World):
    turns = 16
    controls = MOVE_KEYS

    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        mirror = bool(self.rng.integers(2))

        def cell(x: int, y: int) -> Direction:
            return (19 - x if mirror else x), y

        floor = {cell(x, y) for x, y in (
            (3, 7), (4, 7), (5, 7), (3, 6), (5, 6), (6, 6), (3, 5), (4, 5),
            (5, 5), (6, 5), (7, 5), (8, 5), (9, 5), (6, 4),
        )}
        self.walls = {cell(x, y) for x in range(2, 11) for y in range(3, 9)} - floor
        self.player, self.box, self.goal, self.corner = (cell(*xy) for xy in ((3, 7), (6, 5), (9, 5), (6, 4)))
        self.cells = {position: NodeState.FREE for position in floor}
        self.cells.update(dict.fromkeys(self.walls, NodeState.BLOCKED))
        self.cells[self.goal] = NodeState.GOAL
        self.hero = self.center(self.player)

    @staticmethod
    def center(cell: Direction) -> Point:
        x, y = cell
        return (x + 0.5) * WIDTH / 20, (y + 0.5) * HEIGHT / 20

    def sensors(self) -> dict:
        return {"topo_cells": self.cells, "topo_state_version": self.events["pushes"],
                "sokoban_state": CPGv3SokobanState(self.player, self.walls, {self.goal}, {self.box})}

    def render(self) -> np.ndarray:
        image = np.full((HEIGHT, WIDTH), 54, dtype=np.uint8)
        for wall in self.walls:
            _dot(image, self.center(wall), 110)
        _dot(image, self.center(self.goal), 208)
        _dot(image, self.center(self.box), 163)
        _dot(image, self.hero, 250, 1)
        return image

    def advance(self, inputs: Inputs) -> Feedback:
        if inputs.direction is not None and self.box != self.goal:
            dx, dy = inputs.direction
            target = self.player[0] + dx, self.player[1] + dy
            if target == self.box:
                destination = target[0] + dx, target[1] + dy
                if destination not in self.walls:
                    self.box = destination
                    self.events["pushes"] += 1
                    if destination == self.goal:
                        self.score += 10
                    if destination == self.corner:
                        self.events["corner_deadlocks"] += 1
            if target not in self.walls and target != self.box:
                self.player = target
                self.hero = self.center(target)
        return super().advance(inputs)


class RoguelikeModalUpgrade(World):
    turns = 39
    capabilities = frozenset({"mouse"})
    cards = tuple((x, 25, 23, 46) for x in (20, 52, 84))
    retry = (50, 61, 28, 13)

    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.stage = "active"
        self.stage_turn = 0
        self.hero = (22, 49)

    def render(self) -> np.ndarray:
        image = np.roll(self.background, self.stage_turn * 3, axis=1)
        _dot(image, self.hero, 230)
        if self.stage == "upgrade":
            image //= 4
            for index, (x, y, w, h) in enumerate(self.cards):
                _paint(image, (x, y, w, h), 219)
                _paint(image, (x + 2, y + 2, w - 4, h - 4), 120 + index * 10)
                _paint(image, (x + 6, y + 10, 11, 8), 193)
        elif self.stage == "defeat":
            image = self.background // 4
            _paint(image, (23, 20, 82, 62), 187)
            _paint(image, (25, 22, 78, 58), 108)
            _paint(image, (41, 37, 46, 3), 176)
            _paint(image, self.retry, 238)
        return image

    def advance(self, inputs: Inputs) -> Feedback:
        restarted = False
        if self.stage in {"active", "upgraded"}:
            self.score += 1
            self.hero = (self.hero[0] + 2, self.hero[1])
            if self.stage_turn == 3 and not self.events["restarts"]:
                self.stage = "upgrade" if self.stage == "active" else "defeat"
                self.stage_turn = -1
        elif self.stage == "upgrade" and inputs.click is not None:
            if any(_inside(inputs.click, card) for card in self.cards):
                self.events["upgrades"] += 1
                self.stage, self.stage_turn = "upgraded", -1
        elif self.stage == "defeat" and self.stage_turn >= 12 and inputs.click is not None:
            if _inside(inputs.click, self.retry):
                self.events["restarts"] += 1
                self.stage, self.stage_turn = "active", -1
                restarted = True
        self.stage_turn += 1
        super().advance(inputs)
        return Feedback(restarted=restarted)


class RhythmTimedPulse(World):
    turns = 32
    latency_frames = 2
    controls = {"jump": {"key": "Space", "latency_frames": latency_frames}}

    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        start = int(self.rng.integers(3, 6))
        # At 20 Hz the press must start one frame (50 ms) inside the grid.
        self.notes = tuple(turn * CADENCE + 1 + self.latency_frames for turn in range(start, 31, 6))
        self.hit: set[int] = set()

    def sensors(self) -> dict:
        future = next((note for note in self.notes if note > self.turn * CADENCE), None)
        return {"target_hit_frame": future, "timed_action_role": "jump"}

    def render(self) -> np.ndarray:
        image = np.full((HEIGHT, WIDTH), 62, dtype=np.uint8)
        _paint(image, (18, 60, 92, 3), 160)
        note = self.sensors()["target_hit_frame"]
        if note is not None:
            _dot(image, (64, max(6, 61 - (note - self.turn * CADENCE) * 2)), 235)
        return image

    def advance(self, inputs: Inputs) -> Feedback:
        for frame, keys in inputs.presses:
            actual = frame + self.latency_frames
            if "Space" in keys and actual in self.notes and actual not in self.hit:
                self.hit.add(actual)
                self.score += 1
                self.events["50ms_hits"] += int(frame % CADENCE == 1)
        return super().advance(inputs)


class MovingPointerIntercept(World):
    turns = 24
    capabilities = frozenset({"mouse"})
    hero = (28, 72)
    speed = 17.0

    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.start_x = int(self.rng.integers(37, 56))
        self.hit: set[int] = set()

    def target(self) -> CPGv3Entity | None:
        wave, age = divmod(self.turn, 4)
        if wave in self.hit or age > 1:
            return None
        direction = 1 if wave % 2 == 0 else -1
        x = self.start_x if direction > 0 else WIDTH - self.start_x
        velocity = (3.0 * direction, 0.0)
        return CPGv3Entity((x + age * CADENCE * velocity[0], 25.0),
                           velocity=velocity, radius=1.5, track_id=wave)

    def sensors(self) -> dict:
        return {"pointer_target": self.target(), "projectile_speed_px_per_frame": self.speed}

    def render(self) -> np.ndarray:
        image = super().render()
        _dot(image, self.hero, 24, 3)
        if (target := self.target()) is not None:
            _dot(image, target.xy, 243)
        return image

    def advance(self, inputs: Inputs) -> Feedback:
        if inputs.click is not None and (target := self.target()) is not None:
            dx, dy = inputs.click[0] - self.hero[0], inputs.click[1] - self.hero[1]
            distance = hypot(dx, dy)
            if distance:
                # Test closest approach of the projectile and target over one grid.
                rx, ry = target.xy[0] - self.hero[0], target.xy[1] - self.hero[1]
                vx = self.speed * dx / distance - target.velocity[0]
                vy = self.speed * dy / distance - target.velocity[1]
                t = min(CADENCE, max(0, (rx * vx + ry * vy) / (vx * vx + vy * vy)))
                if hypot(rx - t * vx, ry - t * vy) <= target.radius:
                    self.hit.add(target.track_id)
                    self.score += 1
                    self.events["lead_hits"] += int(hypot(
                        inputs.click[0] - target.xy[0], inputs.click[1] - target.xy[1],
                    ) > target.radius)
        return super().advance(inputs)


ARCHETYPES: dict[str, type[World]] = {
    "scrolling_shooter": ScrollingShooter,
    "maze_sokoban": MazeSokoban,
    "roguelike_modal_upgrade": RoguelikeModalUpgrade,
    "rhythm_timed_pulse": RhythmTimedPulse,
    "moving_pointer_intercept": MovingPointerIntercept,
    "zero_hud_visual_pickup": ZeroHudVisualPickup,
}


def _normalized(xy: Point) -> Point:
    return xy[0] / WIDTH, xy[1] / HEIGHT


def _visual_tracks(tracks: tuple[CPGv3Entity, ...]) -> tuple[dict, ...]:
    return tuple({"xy": _normalized(track.xy), "track_id": track.track_id} for track in tracks)


def _hud_delta(previous: View, current: View) -> int | None:
    if previous.score_text is None or current.score_text is None:
        return None
    return int(current.score_text) - int(previous.score_text)


IDLE = BehaviorPlan("skip", {}, 1, "idle", abstained=True)
DEFAULT_GRAPH = build_default_v3_graph()
GRAPH_WITHOUT_MAP_ROUTE = replace(
    DEFAULT_GRAPH, edges=tuple(edge for edge in DEFAULT_GRAPH.edges if edge.dst != "navigate_topo"),
)


class ClosedLoop:
    """One set of production modules reused across all worlds and resets."""

    def __init__(self, guard: RuntimeGuard) -> None:
        self.guard = guard
        self.ui = UIStateTracker(downsample_hw=(HEIGHT, WIDTH))
        self.visual = VisualRewardDetector()
        self.flow = SparseFlowTracker(width=80, max_corners=32, fps=INPUT_FPS)
        self.runtime = CPGv3Runtime()
        # These bounded caches have no public size methods. Measure their
        # actual contents and use the modules' public APIs to reset them.
        self.cache_probes = {
            "ui_state": lambda: len(self.ui._history) + len(self.ui._tried) + len(self.ui._working_hints),
            "visual_reward": lambda: len(self.visual._hashes) + self.visual._visited_count,
            "flow_tracker": lambda: int(self.flow._previous is not None) + len(self.flow._previous_clusters),
            "topo_planner": lambda: len(self.runtime.topo_map.nodes) + len(self.runtime.topo_map._dead_ends),
            "cpg_v3_graph": lambda: len(self.runtime._samples) + len(self.runtime.modal_progressor._last_attempt),
            "attribution": lambda: len(self.runtime.attributor._windows) + len(self.runtime.attributor._prior),
        }
        for name, probe in self.cache_probes.items():
            self.guard.register_cache_probe(name, probe)
        self.on_new_game(0)

    def on_new_game(self, epoch: int) -> None:
        self.ui.on_new_game()
        self.visual.reset_game()
        self.flow.reset()
        self.runtime.reset_game()
        self.epoch = epoch
        self.scene_epoch = 0
        self.screen: str | None = None
        self.queue = InputQueue()
        self.previous: View | None = None
        self.feedback = Feedback()
        self.previous_contact = False
        self.previous_visual_contact = False
        self.inputs = Inputs()
        self.last_plan = IDLE
        self.signals: Counter[str] = Counter()

    def step(self, world: World) -> float:
        frame = world.turn * CADENCE
        directive = self.guard.begin_step(frame)
        try:
            self._step(world, frame, directive.tier, directive.allow_optical_flow)
        finally:
            elapsed = self.guard.end_step()
        return elapsed

    def _step(self, world: World, frame: int, tier: DegradeTier, allow_flow: bool) -> None:
        view = world.view()
        obs = view.decision
        previous = self.previous
        if previous is None and not obs.topo_cells:
            # Keep camera compensation in all worlds. A navigation route
            # requires observed cells before it may issue exploration inputs.
            self.runtime.install_graph(GRAPH_WITHOUT_MAP_ROUTE, frame=frame)
        if self.feedback.restarted:
            self.ui.on_restart()
            self.visual.on_restart()
            self.flow.reset()
            self.runtime.on_restart(frame)
            self.queue = InputQueue()
        old_tracks = _visual_tracks(tuple(previous.decision.rewards)) if previous is not None else None
        hero = _normalized(obs.hero_xy) if obs.hero_xy is not None else None
        visual = self.visual.update(frame, view.image, hero, old_tracks, _visual_tracks(tuple(obs.rewards)))
        visual_contact = any(event.kind == "pickup_vanish" for event in visual.events)
        self.signals["visual_pickups"] += visual_contact
        delta = _hud_delta(previous, view) if previous is not None else None
        ui = self.ui.observe(
            frame, view.image, action_taken=self.last_plan.tool, score_changed=bool(delta),
            reward_event=visual.reward_signal > 0,
            hero_moved=previous is not None and obs.hero_xy != previous.decision.hero_xy,
        )
        screen = ui.screen_hash if ui.is_blocking_ui else None
        if screen is not None:
            self.signals[ui.state] += 1
        if screen != self.screen:
            self.scene_epoch += 1
            self.screen = screen
            self.flow.reset()
        elif screen is not None and self.last_plan.candidate_id is not None:
            self.runtime.record_modal_failure(self.last_plan.candidate_id, frame, self.scene_epoch,
                                              episode_epoch=self.epoch)
        flow = self.flow.update(frame, self.epoch, view.image) if allow_flow and screen is None else None
        if flow is not None and flow.scrolling_detected:
            self.signals["scrolling_frames"] += 1
        else:
            flow = None
        candidates = tuple({
            "candidate_id": item.candidate_id,
            "x": item.center_xy[0], "y": item.center_xy[1],
            "evidence_kind": "verified_affordance", "scene_epoch": self.scene_epoch,
        } for item in ui.candidates if item.kind in {"upgrade_card", "primary_button", "dialog_confirm", "close_icon"})
        exposures, controls = self._outcomes(previous, view, delta)
        obs = replace(
            obs, episode_epoch=self.epoch, scene_epoch=self.scene_epoch, modal_candidates=candidates,
            flow_snapshot=flow, visual_summary=visual if view.score_text is None else None,
            topo_attempted_direction=self.inputs.direction,
            no_op_intervals=controls, exposures=exposures,
        )
        if tier < DegradeTier.RULE_SHIELD_ONLY:
            self.last_plan = self.runtime.step(obs)
        else:
            self.last_plan = IDLE
        if not self.last_plan.abstained:
            self.signals[self.last_plan.skill_id] += 1
        self.inputs = self.queue.advance(frame, self.last_plan)
        self.previous_contact = self.feedback.contact is not None
        self.previous_visual_contact = visual_contact
        self.feedback = world.advance(self.inputs)
        self.previous = view

    def _outcomes(
        self, previous: View | None, view: View, delta: int | None,
    ) -> tuple[tuple[ExposureEvent, ...], tuple[NoOpInterval, ...]]:
        if previous is None:
            return (), ()
        start, end = previous.decision.frame, view.decision.frame
        damage = view.health - previous.health
        contact = self.feedback.contact
        # The visual detector and CPG own reward attribution when the HUD is absent.
        if contact is not None and (delta is not None or damage) and contact.signature is not None:
            return (ExposureEvent(contact.signature, start, end, delta or 0, damage),), ()
        # A confirmed visual exposure includes the confirmation frame. The
        # next receipt must not reuse that frame as an independent control.
        if not (self.inputs or contact or self.previous_contact or self.previous_visual_contact or damage):
            return (), (NoOpInterval(start, end, delta or 0),)
        return (), ()


@dataclass
class Episode:
    score: int
    events: dict[str, int]
    latencies: list[float] = field(default_factory=list)
    error: str | None = None


def _play(
    world: World, loop: ClosedLoop | None = None, peak_cache_sizes: dict[str, int] | None = None,
) -> Episode:
    latencies = []
    error = None
    try:
        for _ in range(world.turns):
            if loop is None:
                world.advance(Inputs())
            else:
                latencies.append(loop.step(world))
                if peak_cache_sizes is not None:
                    for name, probe in loop.cache_probes.items():
                        peak_cache_sizes[name] = max(peak_cache_sizes[name], probe())
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    events = dict(world.events)
    if loop is not None:
        events.update(loop.signals)
        events["reward_roles"] = sum(belief.role == "reward" for belief in loop.runtime.attributor.beliefs.values())
        events["camera_compensated"] = int(abs(loop.runtime.topo_map.cam_y) > 0.1)
    return Episode(world.score, events, latencies, error)


def _p95(latencies: list[float]) -> float:
    return float(np.percentile(latencies, 95)) if latencies else 0.0


REQUIRED_EVENTS = {
    "scrolling_shooter": ("scrolling_frames", "camera_compensated", "evade", "pursue_8way", "reward_roles"),
    "maze_sokoban": ("navigate_topo", "pushes"),
    "roguelike_modal_upgrade": ("upgrade_choice", "game_over_overlay", "modal_interact", "upgrades", "restarts"),
    "rhythm_timed_pulse": ("timed_window", "50ms_hits"),
    "moving_pointer_intercept": ("pointer_aim", "lead_hits"),
    "zero_hud_visual_pickup": ("visual_pickups", "reward_roles", "pursue_8way"),
}


def _result(name: str, idle: Episode, active: Episode) -> dict:
    delta = active.score - idle.score
    events = active.events
    errors = [episode.error for episode in (idle, active) if episode.error is not None]
    if delta <= 0:
        errors.append("idle baseline was not beaten")
    missing = [event for event in REQUIRED_EVENTS[name] if not events.get(event)]
    if missing:
        errors.append("missing closed-loop evidence: " + ", ".join(missing))
    if name == "scrolling_shooter" and events.get("hazard_hits", 0) >= idle.events.get("hazard_hits", 0):
        errors.append("hazard avoidance did not reduce collisions")
    if name == "maze_sokoban" and events.get("corner_deadlocks"):
        errors.append("box entered the corner deadlock")
    return {
        "archetype": name, "idle_score": idle.score, "v11_score": active.score, "delta": delta,
        "step_p95_ms": _p95(active.latencies), "status": "PASS" if not errors else "FAIL",
        "idle_events": idle.events, "v11_events": active.events, "errors": errors,
    }


def run_archetype(name: str, *, seed: int = SEED) -> dict:
    """Run the idle and Wave 11 policies from identical seeded initial states."""
    world = ARCHETYPES[name]
    idle = _play(world(seed))
    active = _play(world(seed), ClosedLoop(RuntimeGuard(clock=perf_counter, cuda_cleanup=False)))
    return _result(name, idle, active)


def run_reset_soak(*, seed: int = SEED) -> dict:
    """Run 32 complete episodes on one stack, checking the real caches at each reset."""
    guard = RuntimeGuard(clock=perf_counter, cuda_cleanup=False)
    loop = ClosedLoop(guard)
    names = tuple(ARCHETYPES)
    latencies = []
    errors = []
    dirty_resets = []
    peak_cache_sizes = dict.fromkeys(loop.cache_probes, 0)
    max_tier = DegradeTier.FULL
    for game in range(SOAK_GAMES):
        name = names[game % len(names)]
        episode = _play(ARCHETYPES[name](seed + game), loop, peak_cache_sizes)
        latencies.extend(episode.latencies)
        if episode.error is not None:
            errors.append(f"game {game + 1} ({name}): {episode.error}")
        # begin_step starts the first episode. Each boundary closes an episode
        # and samples the caches after their owners' new-game hooks have run.
        loop.on_new_game(game + 1)
        report = guard.on_new_game()
        if report is None:
            continue
        max_tier = max(max_tier, report.max_tier_reached)
        if report.registered_cache_sizes != dict.fromkeys(loop.cache_probes, 0):
            dirty_resets.append({"game": game + 1, "cache_sizes": report.registered_cache_sizes})

    summary = guard.summary()
    leaks = guard.detect_memory_leaks()
    step_p95 = _p95(latencies)
    completed = summary["completed_games"]
    required_steps = sum(ARCHETYPES[names[game % len(names)]].turns for game in range(SOAK_GAMES))
    passed = (
        completed == SOAK_GAMES and len(latencies) == required_steps and all(peak_cache_sizes.values())
        and not (errors or leaks or dirty_resets or summary["total_deadline_misses"])
        and max_tier == DegradeTier.FULL and step_p95 < P95_LIMIT_MS
    )
    return {
        "games": completed, "steps": len(latencies), "crashes": len(errors), "errors": errors, "leaks": leaks,
        "dirty_resets": dirty_resets, "peak_cache_sizes": peak_cache_sizes,
        "deadline_misses": summary["total_deadline_misses"], "max_tier_reached": max_tier,
        "step_p95_ms": step_p95, "status": "PASS" if passed else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path, help="write the benchmark report to this path")
    args = parser.parse_args(argv)

    results = [run_archetype(name) for name in ARCHETYPES]
    soak = run_reset_soak()
    print(f"{'archetype':26} | {'idle_score':>10} | {'v11_score':>9} | {'delta':>5} | {'step_p95_ms':>11} | status")
    for row in results:
        values = (row["archetype"], row["idle_score"], row["v11_score"], row["delta"], row["step_p95_ms"], row["status"])
        print("{:26} | {:>10} | {:>9} | {:>+5} | {:>11.3f} | {}".format(*values))
        for error in row["errors"]:
            print(f"  {error}")
    tier = soak["max_tier_reached"].name
    print(f"32-game soak {soak['status']} | {soak['games']} games | {soak['crashes']} crashes | "
          f"{len(soak['leaks'])} leaks | {tier} | step P95 {soak['step_p95_ms']:.3f} ms")
    passed = soak["status"] == "PASS" and all(result["status"] == "PASS" for result in results)
    if args.json_out is not None:
        report = {"seed": SEED, "passed": passed, "archetypes": results,
                  "soak": {**soak, "max_tier_reached": tier}}
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
