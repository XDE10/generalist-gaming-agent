"""Evaluator-side mechanism adapters and the R14 paired upper-bound suite."""
from __future__ import annotations

import hashlib
import io
import math
import random
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from PIL import Image, ImageDraw

from . import source_teacher as teacher
from .provenance import SourceGraph, SplitAssignment, validate_no_leakage


FAMILIES = ("timing_window", "kinematic_charge_jump", "pointer_transaction")
HORIZONS = (1, 4, 12, 40, 80, 160)
SCORE_HORIZON = 40
VIEWPORT = (96, 72)
FPS = 20
STUDENT_FILE = "student_windows.jsonl"
TRUTH_FILE = "teacher_truth.jsonl"

Program = teacher.ActionProgram
Step = teacher.ActionStep
NOOP = teacher.NOOP
Observer = Callable[[Any, Mapping[str, Any]], Awaitable[teacher.TeacherState]]
PublicPolicy = Callable[[dict], Program]
_PairedFrames = dict[int, tuple[teacher.TeacherState, teacher.TeacherState]]
_paired_frames: ContextVar[dict[Program, _PairedFrames] | None] = ContextVar("paired_frames", default=None)


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _program(*steps: Step) -> Program:
    return Program(steps)


class _MechanismAdapter(teacher.SourceTeacherAdapter):
    fixture: type

    def __init__(self, factory=None, *, observer: Observer | None = None):
        super().__init__(self.fixture_session if factory is None else factory)
        self._observer = observer

    @contextmanager
    def fixture_session(self, seed: int):
        yield self.fixture(seed)

    async def observe_privileged(self, page: Any, stamp: Mapping[str, Any]) -> teacher.TeacherState:
        if self._observer is None:
            if not isinstance(page, self.fixture):
                raise ValueError("a source runtime requires a lockstep observer")
            state = page.state()
        else:
            state = await self._observer(page, stamp)
        if (stamp.get("sample_phase") not in {"pre", "post"}
                or type(stamp.get("document_epoch")) is not int
                or type(stamp.get("episode_frame")) is not int
                or state.frame != stamp["episode_frame"] or state.phase != stamp.get("phase")
                or state.score != stamp.get("score") or state.rng != stamp.get("rng")):
            raise ValueError("source state does not match the lockstep stamp and RNG witness")
        return state

    def collect_recoveries(self, checkpoint: teacher.Checkpoint,
                           horizons: Sequence[int] = HORIZONS) -> teacher.CounterfactualBatch:
        paired: dict[Program, _PairedFrames] = defaultdict(dict)
        token = _paired_frames.set(paired)
        try:
            batch = teacher.collect_counterfactuals(self, checkpoint, horizons=horizons)
        finally:
            _paired_frames.reset(token)
        names = self.named_programs(checkpoint.state)
        programs = {name: asdict(action) for name, action in names.items()}
        records = []
        for row in batch.records:
            name = next((name for name, program in programs.items() if program == row["action_program"]), None)
            if name is not None and row["legal"] and row["state_match"]:
                horizon = row["horizon_frames"]
                trace = paired[names[name]]
                labels = self.mechanism_labels(name, row["effect"], trace, horizon, checkpoint.state)
                row = {**row, "mechanism": name, "mechanism_labels": labels}
            records.append(row)
        return replace(batch, records=tuple(records))

    def label_transition(self, before, actual_receipt, after, *, noop_after=None):
        effect = super().label_transition(before, actual_receipt, after, noop_after=noop_after)
        paired = _paired_frames.get()
        # The collector invokes this hook after matching both runs of each branch.
        if paired is not None and effect["eligible"] and actual_receipt.program != NOOP:
            paired[actual_receipt.program][after.frame - before.frame] = (after, noop_after)
        return effect

    def legal_candidate_programs(self, state: teacher.TeacherState) -> tuple[Program, ...]:
        return (NOOP, *self.named_programs(state).values())


class KinematicChargeJumpTeacherAdapter(_MechanismAdapter):
    """Propose a stationary charge or a running approach through the action gateway."""

    def named_programs(self, state: teacher.TeacherState) -> dict[str, Program]:
        source = state.replay_state["source"]
        if state.phase != "playing" or not source["grounded"]:
            return {}
        x, _ = state.effects["translation"]
        pickups = source["pickups"]
        if not pickups:
            return {}
        target_x = min(pickups, key=lambda pickup: abs(pickup[1] - x))[1]
        direction = ("ArrowRight" if target_x >= x else "ArrowLeft",)
        return {
            "hold_release_charge": _program(Step(4, keys=("Space",)), Step(16, keys=direction), Step(0)),
            "run_and_jump": _program(Step(3, keys=(*direction, "Space")), Step(13, keys=direction), Step(0)),
        }

    @staticmethod
    def mechanism_labels(name: str, effect: dict, trace: _PairedFrames, horizon: int, start: teacher.TeacherState) -> dict:
        actual, reference = trace[horizon]
        labels = {"kind": name, "effect_kinds": effect["kind_multihot"],
                  "trajectory_point": {"position": actual.effects["translation"],
                                       "noop_position": reference.effects["translation"],
                                       "charge": actual.effects["charge"], "score": actual.score}}
        latency = effect["latency_by_kind"]
        if "charge" in latency:
            first_charge = latency["charge"]
            end = min(horizon + 1, latency.get("release", horizon + 1))
            labels["charge"] = {
                "latency_frames": first_charge,
                "observed_hold_frames": end - first_charge,
                "zero_translation": end > first_charge and all(
                    a.effects["translation"] == b.effects["translation"]
                    for a, b in (trace[offset] for offset in range(first_charge, end))
                ),
            }
        return labels


@dataclass(frozen=True)
class PointerTarget:
    instance_id: int
    x: float
    y: float
    dx: float
    frame: int
    expires: int

    def point_at(self, frame: int) -> tuple[float, float] | None:
        x = self.x + (frame - self.frame) * self.dx
        if self.frame <= frame < self.expires and 0.06 <= x <= 0.94 and 0.06 <= self.y <= 0.94:
            return x, self.y
        return None


class PointerTransactionTeacherAdapter(_MechanismAdapter):
    """Plan affordable, fresh selection and single-commit pointer programs."""

    def named_programs(self, state: teacher.TeacherState) -> dict[str, Program]:
        source = state.replay_state["source"]
        if state.phase != "playing" or source["balance"] < source["cost"] or source["target"] is None:
            return {}
        target = PointerTarget(**source["target"])
        select_delay = int("left" in state.replay_state["held"]["buttons"])
        apply_frame = max(state.frame + select_delay + 2, source["ready_frame"])
        point = target.point_at(apply_frame)
        if point is None or apply_frame - state.frame > 16:
            return {}
        select = Step(1, buttons=("left",), pointer_norm=tuple(source["selector"]))
        release_held = (Step(1),) if select_delay else ()
        return {
            "pointer_transaction": _program(*release_held, select,
                                             Step(apply_frame - state.frame - select_delay - 1),
                                             Step(1, buttons=("left",), pointer_norm=point), Step(0)),
            "select": _program(*release_held, select, Step(0)),
        }

    @staticmethod
    def mechanism_labels(name: str, effect: dict, trace: _PairedFrames, horizon: int, start: teacher.TeacherState) -> dict:
        deltas, latency = effect["effect_deltas"], effect["latency_by_kind"]
        stages = {}
        if deltas.get("selection") == 1:
            stages["select"] = latency["selection"]
        current, reference = trace[horizon]
        actual = current.effects["placement_commit"]
        noop = reference.effects["placement_commit"]
        initial = start.effects["placement_commit"]
        if "placement_commit" in latency and actual["places"] - noop["places"] == 1:
            stages["place"] = latency["placement_commit"]
        if stages.get("place", 0) > stages.get("select", math.inf) and all(
            actual["spends"] - paired["spends"] == 1 and actual["spent"] - paired["spent"] == actual["cost"]
            for paired in (initial, noop)
        ):
            stages["spend_once"] = stages["place"]
        return {"kind": "pointer_transaction", "stages": stages,
                "trajectory_point": {"balance": current.replay_state["source"]["balance"],
                                     "noop_balance": reference.replay_state["source"]["balance"],
                                     "placements": actual["places"], "spends": actual["spends"]}}


class _Fixture:
    """Deterministic source model with a stamped input queue and shared RNG stream."""

    def __init__(self, seed: int, *, game_id="", title="", source_path="", extra_render_rng=False):
        self.game_id, self.title, self.source_path = game_id, title, source_path
        self._rng = random.Random(seed)
        self._calls = []
        self._extra_render_rng = extra_render_rng
        self.pending = []
        self.frame = self.score = self.render_noise = 0
        self.phase = "playing"
        self.keys = self.buttons = self.events = ()
        self.pointer = None

    def _draw(self, site):
        value = self._rng.getrandbits(32)
        self._calls.append((self.frame, site, f"{value:08x}"))
        return value

    def step(self, program):
        receipt = None
        if program is not None:
            receipt = teacher.ActionReceipt(program, self.frame)
            if program.steps:
                self.pending = []
                due = self.frame
                for step in program.steps:
                    self.pending.append((due, step))
                    due += step.duration_frames

        self.events = ()
        while self.pending and self.pending[0][0] == self.frame:
            _, step = self.pending.pop(0)
            if step.pointer_norm is not None:
                self.pointer = step.pointer_norm
            if self.phase == "playing":
                self.apply_input(step)
            self.keys, self.buttons = step.keys, step.buttons

        self.frame += 1
        logic = self._draw("logic.tick")
        if self.phase == "playing":
            self.tick(logic)
        self.render_noise = self._draw("render.particle") % 12
        if self._extra_render_rng and self.diverge_render():
            self._draw("render.extra")
        return receipt

    def state(self):
        entities = tuple(teacher.EntityState(instance, role, _normalize_box(rect))
                         for instance, role, rect, _ in self.shapes())
        return teacher.TeacherState(
            self.frame, self.phase, self.score, entities, self.effects(),
            teacher.RNGWitness(_sha(teacher.canonical_json(self._rng.getstate())), tuple(self._calls)),
            {"source": self.source(), "clock": self.frame, "scene": self.phase, "storage": {},
             "held": {"keys": self.keys, "buttons": self.buttons, "pointer_norm": self.pointer},
             "pending": [(due, asdict(step)) for due, step in self.pending], "render": self.render_noise},
            self.events,
        )

    def public_frame(self):
        image = Image.new("RGB", VIEWPORT, (22 + self.render_noise, 25, 36))
        draw = ImageDraw.Draw(image)
        for _, _, rect, color in self.shapes():
            draw.rectangle(rect, fill=color)
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        return teacher.PublicFrame(self.frame, stream.getvalue())


def _pixel_box(x, y, radius):
    width, height = VIEWPORT
    cx, cy = round(x * width), round(y * height)
    return (max(0, cx - radius), max(0, cy - radius), min(width - 1, cx + radius), min(height - 1, cy + radius))


def _normalize_box(rect):
    left, top, right, bottom = rect
    width, height = VIEWPORT
    return left / width, top / height, (right - left + 1) / width, (bottom - top + 1) / height


class _KinematicSource(_Fixture):
    controls = "Arrow keys move. Hold Space to charge. Release Space to jump."
    floor = 0.79

    def __init__(self, seed, **kwargs):
        super().__init__(seed, **kwargs)
        self.x, self.y = 0.19, self.floor
        self.vy = 0.0
        self.grounded = True
        self.charge = self.releases = self.impulse = 0
        self.hazard_x = 0.53
        self.pickups = [(3, 0.52, 0.32), (4, 0.60, 0.44)]

    def apply_input(self, step):
        if "Space" in self.keys and "Space" not in step.keys and self.grounded and self.charge:
            self.impulse = self.charge
            self.vy = -0.068 - 0.014 * self.charge
            self.charge = 0
            self.releases += 1
            self.grounded = False

    def tick(self, logic):
        if self.grounded and "Space" in self.keys:
            self.charge = min(6, self.charge + 1)
        direction = int("ArrowRight" in self.keys) - int("ArrowLeft" in self.keys)
        self.x = min(0.93, max(0.07, self.x + 0.037 * direction))
        if not self.grounded:
            self.vy += 0.014
            self.y += self.vy
            if self.y >= self.floor:
                self.y, self.vy, self.grounded = self.floor, 0.0, True
        self.hazard_x = 0.36 + 0.18 * math.cos(self.frame / 8) + (logic % 7 - 3) / 1000
        if math.dist((self.x, self.y), (self.hazard_x, self.floor)) < 0.08:
            self.phase, self.events = "gameover", ("damage", "death")
        else:
            remaining = [item for item in self.pickups if math.dist((self.x, self.y), item[1:]) >= 0.072]
            self.score += len(self.pickups) - len(remaining)
            self.pickups = remaining

    def diverge_render(self):
        return "Space" in self.keys

    def effects(self):
        return {"translation": (self.x, self.y), "charge": self.charge, "release": self.releases,
                "vertical_impulse": self.impulse, "UI_transition": self.phase}

    def source(self):
        return {"grounded": self.grounded, "vy": self.vy, "hazard_x": self.hazard_x,
                "pickups": tuple(self.pickups), "spawn_count": 4}

    def shapes(self):
        yield 1, "hero", _pixel_box(self.x, self.y, 3), (128, 232, 173 - self.charge * 7)
        yield 2, "hazard", _pixel_box(self.hazard_x, self.floor, 4), (236, 90, 76)
        for instance, x, y in self.pickups:
            yield instance, "reward", _pixel_box(x, y, 2), (240, 209, 105)
        yield 5, "neutral", (0, 62, 95, 67), (74, 79, 97)


class _PointerSource(_Fixture):
    controls = "Click an available upgrade to select it, then click its moving target to apply."
    selector = (0.19, 0.23)
    cost = 2

    def __init__(self, seed, *, balance=3, ready_frame=11, expires=21, **kwargs):
        super().__init__(seed, **kwargs)
        self.balance, self.ready_frame, self.expires = balance, ready_frame, expires
        self.target = PointerTarget(3, 0.56 + (seed % 5) / 100, 0.43, 0.012, 0, expires)
        self.selected_target = None
        self.selections = self.places = self.spends = self.spent = 0

    def apply_input(self, step):
        if "left" not in step.buttons or "left" in self.buttons or self.pointer is None:
            return
        target = self.target.point_at(self.frame)
        if math.dist(self.pointer, self.selector) <= 0.06:
            if self.balance >= self.cost and target is not None:
                self.selected_target = self.target.instance_id
                self.selections += 1
                return
        elif (target is not None and self.selected_target == self.target.instance_id
              and math.dist(self.pointer, target) <= 0.05 and self.frame >= self.ready_frame
              and self.balance >= self.cost):
            self.selected_target = None
            self.balance -= self.cost
            self.places += 1
            self.spends += 1
            self.spent += self.cost
            self.score += 1
            self.ready_frame = self.frame + 7
            return
        self.events = ("failed_action",)

    def tick(self, logic):
        if self.frame >= self.expires:
            self.selected_target = None
        if self.frame >= self.expires + 4 and not self.places:
            self.phase, self.events = "gameover", ("death",)

    def diverge_render(self):
        return "left" in self.buttons

    def effects(self):
        return {"selection": self.selections, "UI_transition": self.phase,
                "placement_commit": {"places": self.places, "spends": self.spends,
                                     "spent": self.spent, "cost": self.cost}}

    def source(self):
        point = self.target.point_at(self.frame)
        target = replace(self.target, x=point[0], frame=self.frame) if point is not None else None
        return {"balance": self.balance, "cost": self.cost, "ready_frame": self.ready_frame,
                "target": asdict(target) if target else None, "selector": self.selector,
                "selected_target": self.selected_target, "expires": self.expires, "spawn_count": 3}

    def shapes(self):
        yield 1, "hero", _pixel_box(0.46, 0.72, 5), (126, 229, 170 + 35 * bool(self.places))
        yield 2, "ui_button", _pixel_box(*self.selector, 4), (163, 186 + 42 * bool(self.selected_target), 240)
        point = self.target.point_at(self.frame)
        if point is not None:
            yield 3, "interactable", _pixel_box(*point, 4), (239, 189, 104)


KinematicChargeJumpTeacherAdapter.fixture = _KinematicSource
PointerTransactionTeacherAdapter.fixture = _PointerSource


def _pixel_candidates(image_bytes: bytes) -> list[dict]:
    """Class-agnostic proposals from connected foreground pixels in the public RGB frame."""
    with Image.open(io.BytesIO(image_bytes)) as image:
        width, height = image.size
        pixels = list(image.convert("RGB").getdata())
    background = pixels[0]
    seen = bytearray(len(pixels))
    boxes = []
    for start, color in enumerate(pixels):
        if seen[start] or color == background:
            continue
        queue = [start]
        seen[start] = 1
        left, right, top, bottom = width, 0, height, 0
        for index in queue:
            y, x = divmod(index, width)
            left, right = min(left, x), max(right, x)
            top, bottom = min(top, y), max(bottom, y)
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                neighbor = ny * width + nx
                if 0 <= nx < width and 0 <= ny < height and not seen[neighbor] and pixels[neighbor] == color:
                    seen[neighbor] = 1
                    queue.append(neighbor)
        if len(queue) >= 4:
            boxes.append({"bbox_norm": [left / width, top / height,
                                        (right - left + 1) / width, (bottom - top + 1) / height]})
    return boxes


def build_mechanism_student_window(window_id: str, sample_id: str, frames: Sequence[teacher.PublicFrame], *,
                                   anchor_frame: int, viewport_wh: Sequence[int], fps: int,
                                   exposures: Sequence[teacher.PublicExposure] = (),
                                   official_control_text: str = "") -> dict:
    """Extract proposals from the anchor screenshot and project only public history."""
    if not frames or frames[-1].frame != anchor_frame:
        raise ValueError("candidate detection requires an anchor screenshot")
    return teacher.build_student_window(
        window_id, sample_id, frames, anchor_frame=anchor_frame, viewport_wh=viewport_wh, fps=fps,
        exposures=exposures, official_control_text=official_control_text,
        candidate_geometry=_pixel_candidates(frames[-1].image),
    )


def _idle(public: dict) -> Program:
    return NOOP


@dataclass(frozen=True)
class UpperBoundTrial:
    """A pre-decision public capture and matching locked evaluator checkpoint."""

    adapter: teacher.SourceTeacherAdapter
    checkpoint: teacher.Checkpoint
    student_window: dict
    observed_states: tuple[teacher.TeacherState, ...]
    executor: Callable[[dict, teacher.TeacherState], Program]
    executor_programs: tuple[Program, ...]
    normalize: Callable[[float], float]
    baseline: PublicPolicy = _idle
    source_entry: str = ""


def _capture_fixture(engine, controls, episode_id):
    frames, states, receipts, exposures = [], [], [], []
    for index in range(8):
        frames.append(engine.public_frame())
        states.append(engine.state())
        if index < 7:
            receipt = engine.step(NOOP)
            receipts.append(receipt)
            exposures.append(teacher.PublicExposure(receipt.frame, engine.frame, engine.keys, engine.buttons,
                                                      engine.pointer, receipt.ok, receipt.dropped))
    window_id = uuid5(episode_id, "window").hex
    sample_id = uuid5(episode_id, "sample").hex
    window = build_mechanism_student_window(window_id, sample_id, frames, anchor_frame=frames[-1].frame,
                                            viewport_wh=VIEWPORT, fps=FPS, exposures=exposures,
                                            official_control_text=controls)
    return window, tuple(states), tuple(receipts)


def _fixture_trial(family, seed):
    if family == "timing_window":
        from scripts.collect_source_teacher_data import CONTROLS, SyntheticPulse, synthetic_session

        adapter = teacher.PulseTeacherAdapter(synthetic_session)
        engine, controls, max_score = SyntheticPulse(seed), CONTROLS, 1
    elif family == "kinematic_charge_jump":
        adapter = KinematicChargeJumpTeacherAdapter()
        engine, controls, max_score = adapter.fixture(seed), adapter.fixture.controls, 2
    else:
        adapter = PointerTransactionTeacherAdapter()
        engine, controls, max_score = adapter.fixture(seed), adapter.fixture.controls, 1

    episode = uuid5(NAMESPACE_URL, f"r14-cpu/{family}/{seed}")
    window, states, receipts = _capture_fixture(engine, controls, episode)
    checkpoint = teacher.Checkpoint(seed, states[-1], receipts, episode_uuid=episode.hex)
    legal = adapter.legal_candidate_programs(checkpoint.state)
    chosen = legal[-1] if family == "timing_window" else legal[1]
    return UpperBoundTrial(adapter, checkpoint, window, states, lambda public, truth: chosen,
                           (NOOP, chosen), lambda raw: raw / max_score)


def _paired_trial(trial: UpperBoundTrial, student: PublicPolicy):
    adapter, checkpoint = trial.adapter, trial.checkpoint
    state = checkpoint.state
    public = teacher.student_model_input(trial.student_window)
    if (not trial.observed_states or [s.frame - state.frame for s in trial.observed_states] != public["frame_offsets"]
            or trial.observed_states[-1].digest != state.digest):
        raise ValueError("public window and private states must end at the same checkpoint")
    baseline = teacher.run_student_policy(trial.student_window, trial.baseline)
    learned = teacher.run_student_policy(trial.student_window, student)
    current = trial.executor(public, state)
    legal = adapter.legal_candidate_programs(state)
    if current not in trial.executor_programs or any(action not in legal for action in trial.executor_programs):
        raise ValueError("O1 must use the constrained executor's legal program set")
    if baseline not in legal or learned not in legal:
        raise ValueError("B and S must submit legal gateway programs")
    batch = (adapter.collect_recoveries(checkpoint) if isinstance(adapter, _MechanismAdapter)
             else teacher.collect_counterfactuals(adapter, checkpoint, horizons=HORIZONS))
    scores = {}
    comparison = (row for row in batch.records if row["horizon_frames"] == SCORE_HORIZON)
    for action, row in zip(dict.fromkeys((NOOP, *legal)), comparison, strict=True):
        if row["state_match"]:
            score = trial.normalize(state.score + row["delta_raw_score"])
            if not math.isfinite(score):
                raise ValueError("normalization returned a nonfinite score")
            scores[action] = score
    # Failed branches are retained as evidence. An incomplete search has no O2 score.
    report = {
        "checkpoint_id": batch.sibling_group_id,
        "scores": {"B": scores.get(baseline), "O1": scores.get(current),
                   "O2": max(scores.values()) if len(scores) == len(set(legal)) else None,
                   "S": scores.get(learned)},
        "restricted_oracle_score": max((scores[action] for action in trial.executor_programs if action in scores),
                                       default=None),
        "noop_score": scores.get(NOOP), "label_integrity": batch.label_integrity,
    }
    target = batch.private_target(trial.observed_states, state.frame)
    # The collector defaults to its first intervention. Use the O1 intervention
    # when verified so the trained effect corresponds to the benchmark action.
    for row in batch.records:
        if row["state_match"] and row["horizon_frames"] == SCORE_HORIZON and row["action_program"] == asdict(current):
            target["effect"] = row["effect"]
            target["annotation_confidence"] = row["effect"]["causal_confidence"]
            break
    return report, target


def _metadata(family, graph, assignment, trial):
    if graph is None:
        source = Path(__file__).read_bytes()
        if family == "timing_window":
            from scripts import collect_source_teacher_data

            source += Path(collect_source_teacher_data.__file__).read_bytes()
        digest = _sha(source + family.encode())
        return {"source_tree_sha256": digest, "family_component_id": digest, "engine_lineage": "python_cpu_fixture",
                "split": "train", "adapter_sha256": _sha(source + Path(teacher.__file__).read_bytes()),
                "clock_contract_sha256": _sha(source), "normalization_sha256": _sha(b"fixture maximum-score v1")}
    node = graph.nodes[trial.source_entry]
    return {"source_tree_sha256": node.runtime_tree_sha256, "family_component_id": graph.family_components[node.entry_id],
            "engine_lineage": node.engine_lineage, "split": assignment.by_entry[node.entry_id],
            "adapter_sha256": node.adapter_sha256, "normalization_sha256": node.normalization_sha256,
            "clock_contract_sha256": node.clock_contract_sha256}


def _evaluate_case(case, *, student, graph, assignment):
    family, candidate = case
    trial = candidate if isinstance(candidate, UpperBoundTrial) else _fixture_trial(family, candidate)
    report, target = _paired_trial(trial, student)
    checkpoint, window = trial.checkpoint, trial.student_window
    meta = _metadata(family, graph, assignment, trial)
    truth = {
        "window_id": window["window_id"], "sample_id": window["sample_id"],
        "meta": {**meta, "schema": teacher.SCHEMA, "mechanism_family": family,
                 "episode_uuid": checkpoint.episode_uuid, "seed": checkpoint.seed,
                 "checkpoint_digest": checkpoint.state.digest, "rollout_branch_group": report["checkpoint_id"]},
        "runtime_metadata": {"episode_epoch": 0, "scene_epoch": 0},
        "private_target": target,
    }
    return family, trial.source_entry, window, truth, report


def _write_shards(output_dir, results):
    output_dir.mkdir(parents=True, exist_ok=True)
    student_path, truth_path = output_dir / STUDENT_FILE, output_dir / TRUTH_FILE
    with student_path.open("wb") as student, truth_path.open("wb") as truth:
        for _, _, window, labels, _ in results:
            student.write(teacher.canonical_json(window) + b"\n")
            truth.write(teacher.canonical_json(labels) + b"\n")
    return {STUDENT_FILE: student_path, TRUTH_FILE: truth_path}


def run_three_mechanism_upper_bound_suite(
    output_dir: str | Path, *, seeds: Sequence[int] = tuple(range(20)), student: PublicPolicy | None = None,
    trials: Mapping[str, Sequence[UpperBoundTrial]] | None = None, source_graph: SourceGraph | None = None,
    split_assignment: SplitAssignment | None = None, box_audit: tuple[int, int] = (0, 0),
    effect_audit: tuple[int, int] = (0, 0), workers: int = 3,
) -> dict:
    """Run the four paired arms and export training shards in deterministic row order.

    The default CPU source models are a smoke benchmark. Scaling requires locked
    source trials, disjoint source components and the R14 score and audit gates.
    Supply an actual public-input policy for S when evaluating a trained student.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be positive")
    if trials is None:
        if (source_graph is not None or split_assignment is not None or not seeds
                or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("fixture trials require distinct unsigned 32-bit seeds")
        cases = [(family, seed) for family in FAMILIES for seed in seeds]
    else:
        if source_graph is None or split_assignment is None or set(trials) != set(FAMILIES):
            raise ValueError("source trials require all three mechanisms and locked provenance")
        cases = [(family, trial) for family in FAMILIES for trial in trials[family]]
        if any(not trials[family] for family in FAMILIES) or any(
            trial.source_entry not in source_graph.nodes or trial.source_entry not in split_assignment.by_entry
            for _, trial in cases
        ):
            raise ValueError("each mechanism needs source trials assigned to a split")

    evaluate = partial(_evaluate_case, student=_idle if student is None else student,
                       graph=source_graph, assignment=split_assignment)
    if workers == 1:
        results = list(map(evaluate, cases))
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(evaluate, cases))

    by_family, components = defaultdict(list), defaultdict(set)
    windows, samples, groups, source_windows = set(), set(), set(), []
    for family, entry, window, truth, report in results:
        meta = truth["meta"]
        window_id, sample_id, group = window["window_id"], window["sample_id"], report["checkpoint_id"]
        if window_id in windows or sample_id in samples or group in groups or not meta["episode_uuid"]:
            raise ValueError("shards require unique window, sample and branch IDs, and an episode ID")
        windows.add(window_id)
        samples.add(sample_id)
        groups.add(group)
        by_family[family].append(report)
        components[family].add(meta["family_component_id"])
        source_windows.append({"window_id": window_id, "entry_id": entry, "split": meta["split"],
                               "episode_id": meta["episode_uuid"], "checkpoint_id": meta["checkpoint_digest"],
                               "counterfactual_group_id": group, "student_features": window["student_input"]})
    if source_graph is not None:
        audit = validate_no_leakage(source_graph, split_assignment, windows=source_windows)
        if not audit.passed:
            raise ValueError("source leakage audit failed: " + "; ".join(audit.violations))
    if not any(truth["meta"]["split"] == "train" for _, _, _, truth, _ in results):
        raise ValueError("training shards require a nonempty train split")

    families = {}
    for family, reports in by_family.items():
        gate = teacher.upper_bound_stop_gate(reports)
        valid = [report["scores"] for report in reports if all(v is not None for v in report["scores"].values())]
        scores = {arm: sum(row[arm] for row in valid) / len(valid) if valid else None for arm in ("B", "O1", "O2", "S")}
        families[family] = {**gate, "scores": scores, "trials": reports}
    pooled = teacher.upper_bound_stop_gate([r for rows in by_family.values() for r in rows],
                                           box_audit=box_audit, effect_audit=effect_audit)
    rng_verified = all(report["label_integrity"]["paired_records"] == report["label_integrity"]["total_records"]
                       for _, _, _, _, report in results)
    independent = sum(map(len, components.values())) == len(set.union(*components.values()))
    score_passed = sum(result["score_gate_passed"] for result in families.values()) >= 2
    go = source_graph is not None and independent and score_passed and rng_verified and pooled["label_integrity"]["passed"]
    return {"families": families, "score_gate_passed": score_passed, "rng_verified": rng_verified,
            "label_integrity": pooled["label_integrity"], "decision": "GO" if go else "NO_GO",
            "continue_collection": go, "evidence_scope": "cpu_fixtures" if source_graph is None else "locked_sources",
            "student_is_reference": student is None, "rows": len(results), "shards": _write_shards(Path(output_dir), results)}
