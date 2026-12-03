"""Collect offline dual-shard examples from a deterministic CPU pulse fixture."""
from __future__ import annotations

import argparse
import base64
import hashlib
import inspect
import io
import json
import math
import os
import random
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from itertools import islice
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.game_forge import source_teacher as teacher


VIEWPORT = (96, 72)
FPS = 20
WINDOW_FRAMES = 8
CONTROLS = "Move the pointer. Hold left mouse to charge. Release to fire."
STUDENT_FILE = "student_windows.jsonl"
TEACHER_FILE = "teacher_truth.jsonl"
MANIFEST_FILE = "collection_manifest.json"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class SyntheticPulse:
    """Exercise pointer movement, charge/release, and delayed pulse scoring."""

    def __init__(self, seed, *, extra_render_rng=False, game_id="fixture",
                 title="fixture", source_path="fixture"):
        self.game_id, self.title, self.source_path = game_id, title, source_path
        self.random = random.Random(seed)
        self.rng_calls = []
        self.extra_render_rng = extra_render_rng
        self.frame = 0
        self.hero = (0.5, 0.5)
        self.hazard = (0.68, 0.5)
        self.pointer = None
        self.keys = ()
        self.buttons = ()
        self.pending = []
        self.phase = "playing"
        self.score = 0
        self.lives = 3
        self.contact_ready = 0
        self.charge = 0
        self.releases = 0
        self.pulses = []
        self.selection = 0
        self.placements = 0
        self.render_noise = 0
        self.events = ()

    def _draw_random(self, site):
        value = self.random.getrandbits(32)
        self.rng_calls.append((self.frame, site, f"{value:08x}"))
        return value

    def _set_input(self, step):
        left_down = "left" in step.buttons and "left" not in self.buttons
        left_up = "left" not in step.buttons and "left" in self.buttons
        if step.pointer_norm is not None:
            self.pointer = tuple(step.pointer_norm)
        if self.phase == "gameover" and left_down and self.pointer is not None:
            if math.dist(self.pointer, (0.5, 0.5)) < 0.13:
                self.phase, self.lives, self.score = "playing", 3, 0
                self.hero, self.contact_ready = (0.5, 0.5), self.frame + 12
        if self.phase == "playing":
            if left_up and self.charge:
                self.releases += 1
                self.pulses.append((self.frame + 6, self.hero, 0.09 + 0.025 * self.charge))
            if left_up or left_down:
                self.charge = 0
            if "1" in step.keys and "1" not in self.keys:
                self.selection = 1
            if "Enter" in step.keys and "Enter" not in self.keys and self.selection:
                self.placements += 1
        self.keys, self.buttons = tuple(step.keys), tuple(step.buttons)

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

        while self.pending and self.pending[0][0] == self.frame:
            _, step = self.pending.pop(0)
            self._set_input(step)

        self.frame += 1
        self.events = ()
        drift = (self._draw_random("logic.swarm") % 7 - 3) / 1000
        self.hazard = (0.66 + 0.028 * math.cos(self.frame / 3),
                       0.5 + 0.04 * math.sin(self.frame / 3) + drift)
        if self.phase == "playing":
            if self.pointer is not None:
                self.hero = tuple(x + (p - x) * 0.2 for x, p in zip(self.hero, self.pointer))
            if "left" in self.buttons:
                self.charge += 1
            due = [pulse for pulse in self.pulses if pulse[0] < self.frame]
            self.score += sum(math.dist(center, self.hazard) <= radius for _, center, radius in due)
            self.pulses = [pulse for pulse in self.pulses if pulse[0] >= self.frame]
            if self.frame >= self.contact_ready and math.dist(self.hero, self.hazard) < 0.045:
                self.lives -= 1
                self.contact_ready = self.frame + 6
                self.events = ("damage",)
                if self.lives == 0:
                    self.phase, self.events = "gameover", ("damage", "death")
        self.render_noise = self._draw_random("render.particle") % 12
        if self.extra_render_rng:
            self._draw_random("render.extra")
        return receipt

    def state(self):
        entities = (
            teacher.EntityState(1, "hero", self._box(self._ellipse(self.hero, 5))),
            teacher.EntityState(2, "hazard", self._box(self._ellipse(self.hazard, 3))),
            teacher.EntityState(3, "neutral", self._box((8, 7, 12, 10))),
        )
        if self.phase == "gameover":
            entities += (teacher.EntityState(4, "ui_button", self._box((36, 30, 60, 42))),)
        effects = {
            "translation": self.hero, "charge": self.charge, "release": self.releases,
            "selection": self.selection, "placement_commit": self.placements,
            "UI_transition": self.phase,
        }
        replay_state = {
            "timers": {"contact_ready": self.contact_ready, "pulses": tuple(self.pulses)},
            "held": {"keys": self.keys, "buttons": self.buttons, "pointer_norm": self.pointer},
            "pending": [(frame, asdict(step)) for frame, step in self.pending],
            "scene": self.phase, "spawn_count": 2, "storage": {}, "lives": self.lives,
            "render_noise": self.render_noise,
        }
        return teacher.TeacherState(
            self.frame, self.phase, self.score, entities, effects,
            teacher.RNGWitness(_sha256(teacher.canonical_json(self.random.getstate())), tuple(self.rng_calls)),
            replay_state, self.events,
        )

    @staticmethod
    def _ellipse(center, radius):
        width, height = VIEWPORT
        x, y = round(center[0] * width), round(center[1] * height)
        return x - radius, y - radius, x + radius, y + radius

    @staticmethod
    def _box(bounds):
        width, height = VIEWPORT
        left, top, right, bottom = bounds
        left, top = max(0, left), max(0, top)
        right, bottom = min(width - 1, right), min(height - 1, bottom)
        return left / width, top / height, (right - left + 1) / width, (bottom - top + 1) / height

    def public_frame(self):
        image = Image.new("RGB", VIEWPORT, (24 + self.render_noise, 25, 36))
        draw = ImageDraw.Draw(image)
        draw.rectangle((8, 7, 12, 10), fill=(147, 151, 163))
        for center, radius, color in (
            (self.hero, 5, (133, 239, 174)), (self.hazard, 3, (242, 90, 76)),
        ):
            draw.ellipse(self._ellipse(center, radius), fill=color)
        if self.charge:
            draw.ellipse(self._ellipse(self.hero, min(22, 5 + self.charge)), outline=(195, 236, 125))
        if self.phase == "gameover":
            draw.rectangle((36, 30, 60, 42), fill=(218, 220, 234))
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        return teacher.PublicFrame(self.frame, stream.getvalue())


@contextmanager
def synthetic_session(seed):
    yield SyntheticPulse(seed)


def _provenance():
    fixture = (inspect.getsource(SyntheticPulse), VIEWPORT, FPS, CONTROLS)
    clock = inspect.getsource(SyntheticPulse.step) + inspect.getsource(SyntheticPulse._draw_random)
    return {
        "schema": teacher.SCHEMA,
        "source_tree_sha256": _sha256(teacher.canonical_json(fixture)),
        "family_component_id": "synthetic_pointer_charge",
        "engine_lineage": "python_cpu_fixture",
        "split": "train",
        "adapter_sha256": _sha256(Path(teacher.__file__).read_bytes()),
        "clock_sha256": _sha256(clock.encode("utf-8")),
        "normalization_sha256": _sha256(b"synthetic fixture raw points; no score normalization"),
    }


def _capture_window(engine, window_id, sample_id, warmup=()):
    frames, states, receipts, exposures = [], [], [], []
    for index in range(WINDOW_FRAMES):
        frames.append(engine.public_frame())
        states.append(engine.state())
        if index < WINDOW_FRAMES - 1:
            receipt = engine.step(warmup[index] if index < len(warmup) else teacher.NOOP)
            receipts.append(receipt)
            exposures.append(teacher.PublicExposure(
                receipt.frame, engine.frame, engine.keys, engine.buttons, engine.pointer,
                receipt.ok, receipt.dropped,
            ))
    row = teacher.build_student_window(
        window_id, sample_id, frames, anchor_frame=frames[-1].frame, viewport_wh=VIEWPORT,
        fps=FPS, exposures=exposures, official_control_text=CONTROLS,
    )
    return row, states, receipts


def _collect_window(metadata, seed):
    episode_uuid = str(uuid5(NAMESPACE_URL, f"source-teacher-cpu/episode/{seed}"))
    window_id = uuid5(NAMESPACE_URL, f"source-teacher-cpu/window/{seed}").hex
    sample_id = uuid5(NAMESPACE_URL, f"source-teacher-cpu/sample/{seed}").hex
    step = teacher.ActionStep
    variants = (
        teacher.NOOP,
        teacher.ActionProgram((step(1, pointer_norm=(0.35, 0.55)),)),
        teacher.ActionProgram((step(WINDOW_FRAMES, buttons=("left",), pointer_norm=(0.5, 0.5)),)),
        teacher.ActionProgram((step(4, buttons=("left",), pointer_norm=(0.5, 0.5)), step(0))),
    )
    student, states, receipts = _capture_window(
        SyntheticPulse(seed), window_id, sample_id, (variants[seed % len(variants)],),
    )
    state = states[-1]
    checkpoint = teacher.Checkpoint(seed, state, tuple(receipts), "decision", episode_uuid)
    adapter = teacher.PulseTeacherAdapter(synthetic_session)
    batch = teacher.collect_counterfactuals(adapter, checkpoint)
    truth = {
        "window_id": window_id, "sample_id": sample_id,
        "meta": {
            **metadata, "episode_uuid": episode_uuid, "checkpoint_digest": state.digest,
            "rollout_branch_group": batch.sibling_group_id, "seed": seed,
        },
        "runtime_metadata": {"episode_epoch": 0, "scene_epoch": 0},
        "private_target": batch.private_target(states, state.frame),
    }
    return student, truth, batch.label_integrity


def _write_row(stream, row):
    stream.write(teacher.canonical_json(row) + b"\n")


def _read_rows(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def _verify_shards(directory, manifest):
    if set(manifest["files"]) != {STUDENT_FILE, TEACHER_FILE}:
        raise ValueError("Manifest must identify exactly the two shards")
    for name, info in manifest["files"].items():
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"Shard digest mismatch: {name}")
    windows, samples, groups = set(), set(), set()
    for student, truth in zip(_read_rows(directory / STUDENT_FILE), _read_rows(directory / TEACHER_FILE), strict=True):
        model_input = teacher.student_model_input(student)
        for blob in model_input["rgb_frames"]:
            with Image.open(io.BytesIO(base64.b64decode(blob))) as image:
                if image.mode != "RGB" or list(image.size) != model_input["viewport_wh"]:
                    raise ValueError("Frame is inconsistent with the public RGB viewport")
                image.verify()
        window_id, sample_id = student["window_id"], student["sample_id"]
        if (window_id, sample_id) != (truth["window_id"], truth["sample_id"]):
            raise ValueError("Student and teacher shard join failed")
        group = truth["meta"]["rollout_branch_group"]
        if window_id in windows or sample_id in samples or group in groups:
            raise ValueError("Duplicate student window or teacher group")
        windows.add(window_id)
        samples.add(sample_id)
        groups.add(group)
        target = truth["private_target"]
        if truth["meta"]["schema"] != manifest["schema"] or not target["counterfactuals"]:
            raise ValueError("Missing teacher schema or counterfactuals")
        if any(record["sibling_group_id"] != group for record in target["counterfactuals"]):
            raise ValueError("Counterfactual sibling crosses groups")
    declared_counts = (manifest["student_windows"], manifest["teacher_truth"], manifest["max_windows"],
                       *(info["rows"] for info in manifest["files"].values()))
    if any(len(windows) != count for count in declared_counts):
        raise ValueError("Shard row count mismatch")


def _check_private_invariance(seed):
    baseline, *_ = _capture_window(SyntheticPulse(seed), "0" * 32, "1" * 32)
    changed, *_ = _capture_window(
        SyntheticPulse(seed, game_id="private_id_canary", title="private_title_canary",
                       source_path="private/path/canary"), "0" * 32, "1" * 32,
    )
    if teacher.canonical_json(baseline) != teacher.canonical_json(changed):
        raise ValueError("Private identity influenced the student window")

    def pixel_policy(public):
        with Image.open(io.BytesIO(base64.b64decode(public["rgb_frames"][-1]))) as image:
            pixels = image.load()
            hazard_x = next(x for x in range(image.width) for y in range(image.height)
                            if pixels[x, y] == (242, 90, 76))
            x = 0.25 if hazard_x > image.width / 2 else 0.75
        return teacher.ActionProgram((teacher.ActionStep(1, pointer_norm=(x, 0.5)),))

    baseline_action = teacher.run_student_policy(baseline, pixel_policy)
    changed_action = teacher.run_student_policy(changed, pixel_policy)
    if teacher.canonical_json(asdict(baseline_action)) != teacher.canonical_json(asdict(changed_action)):
        raise ValueError("Private identity influenced the student action")


def _windows(metadata, mode, seed, max_windows):
    seeds = ((seed + index) % 2**32 for index in range(max_windows))
    collect = partial(_collect_window, metadata)
    workers = min(4, os.cpu_count() or 1, max_windows)
    if mode == "smoke" or max_windows < 32 or workers == 1:
        yield from map(collect, seeds)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while batch := tuple(islice(seeds, 2 * workers)):
            yield from pool.map(collect, batch)


def _collect(directory, mode, seed, max_windows, self_check):
    metadata = _provenance()
    integrity = Counter()
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="staging-", dir=directory) as staging:
        staging = Path(staging)
        with (staging / STUDENT_FILE).open("wb") as students, (staging / TEACHER_FILE).open("wb") as truths:
            for student, truth, verified in _windows(metadata, mode, seed, max_windows):
                _write_row(students, student)
                _write_row(truths, truth)
                integrity.update(verified)
        files = {}
        for name in (STUDENT_FILE, TEACHER_FILE):
            with (staging / name).open("rb") as stream:
                files[name] = {"rows": max_windows, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
        manifest = {
            "schema": metadata["schema"], "mode": mode, "scope": "synthetic_cpu",
            "seed": seed, "max_windows": max_windows, "student_windows": max_windows,
            "teacher_truth": max_windows, "zero_private_field_leakage": True,
            "self_check": self_check, "label_integrity": dict(integrity), "files": files,
        }
        _verify_shards(staging, manifest)
        if self_check:
            _check_private_invariance(seed)
            if (not integrity["paired_records"]
                    or integrity["checkpoints_verified"] != integrity["checkpoints_total"]
                    or integrity["receipts_verified"] != integrity["receipts_total"]
                    or integrity["paired_records"] != integrity["total_records"]):
                raise ValueError("Synthetic self-check did not produce fully verified labels")
        (staging / MANIFEST_FILE).write_bytes(teacher.canonical_json(manifest) + b"\n")
        for name in (STUDENT_FILE, TEACHER_FILE, MANIFEST_FILE):
            (staging / name).replace(directory / name)
    manifest = json.loads((directory / MANIFEST_FILE).read_bytes())
    _verify_shards(directory, manifest)
    return manifest


def _default_out_dir():
    base = Path("D:/Codex/Artifacts") if os.name == "nt" else Path(tempfile.gettempdir())
    base = base / "wave17-pr5-source-teacher"
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="collection-", dir=base))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "collect"), default="smoke")
    parser.add_argument("--out-dir", type=Path, help="Directory for the JSONL shards and manifest")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-windows", type=int, help="Number of windows (smoke: 4, collect: 64)")
    parser.add_argument("--self-check", action="store_true", help="Require verified labels and test identity isolation")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be an unsigned 32-bit integer")
    count = args.max_windows if args.max_windows is not None else {"smoke": 4, "collect": 64}[args.mode]
    if not 1 <= count <= 2**32:
        parser.error("--max-windows must be between 1 and 4294967296")
    directory = (args.out_dir or _default_out_dir()).resolve()
    try:
        manifest = _collect(directory, args.mode, args.seed, count, args.self_check)
    except (OSError, ValueError) as exc:
        print(f"Collection failed: {exc}", file=sys.stderr)
        return 1
    print(f"Synthetic CPU collection wrote {manifest['student_windows']} paired windows to {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
