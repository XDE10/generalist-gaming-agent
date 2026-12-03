"""CPU counterexamples for the source teacher and its public observation boundary."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

from PIL import Image, PngImagePlugin

from src.game_forge.source_teacher import (
    NOOP,
    ActionProgram,
    ActionReceipt,
    ActionStep,
    Checkpoint,
    EntityState,
    PublicExposure,
    PublicFrame,
    PulseTeacherAdapter,
    RNGWitness,
    TeacherState,
    build_student_window,
    canonical_json,
    collect_counterfactuals,
    public_frame_from_lockstep,
    run_student_policy,
    student_model_input,
    validate_student_window,
)


ROOT = Path(__file__).resolve().parents[1]
WINDOW_ID = UUID(int=1).hex
SAMPLE_ID = UUID(int=2).hex
EPISODE_ID = UUID(int=3).hex
CHARGE = ActionProgram((ActionStep(1, buttons=("left",)),))
SELECT = ActionProgram((ActionStep(1, keys=("ArrowUp",)),))
PLACE = ActionProgram((ActionStep(1, keys=("Enter",)),))
INEFFECTIVE = ActionProgram((ActionStep(1, keys=("ArrowRight",)),))
VIEWPORT = (8, 6)


def _digest(data):
    return hashlib.sha256(canonical_json(data)).hexdigest()


class _DeterministicGame:
    """A drifting hero, stationary controls, and one shared logic/render RNG."""

    def __init__(self, seed, *, leak_on=None, drop_on=None, die_when_idle=False, identity=None):
        self.frame = 0
        self.random = random.Random(seed)
        self.calls = []
        self.leak_on = leak_on
        self.drop_on = drop_on
        self.die_when_idle = die_when_idle
        self.identity = identity or {}
        self.score = 0.0
        self.phase = "playing"
        self.charge = 0
        self.selection = 0
        self.placed = 0
        self.held = ActionStep(1)

    def _draw(self, call_site):
        value = self.random.getrandbits(32)
        self.calls.append((self.frame, call_site, _digest(value)))

    def step(self, program):
        incoming_frame = self.frame
        self.frame += 1
        self._draw("logic")
        if program is not None and program == self.leak_on:
            self._draw("render.extra_emp_arc")
        self._draw("render")
        if program is not None and program != self.drop_on and program.steps:
            self.held = program.steps[0]
        if self.held.buttons == ("left",):
            self.charge += 1
            self.score += 0.2
        elif self.held.keys == ("ArrowUp",):
            self.selection += 1
            self.score += 0.5
        elif self.held.keys == ("Enter",):
            self.placed += 1
            self.score += 0.8
        if self.die_when_idle and self.frame >= 3 and not self.charge:
            self.phase = "gameover"
        self.held = ActionStep(1)
        if program is not None:
            return ActionReceipt(program, incoming_frame, dropped=program == self.drop_on)
        return None

    def state(self):
        x = 0.1 + self.frame * 0.01
        entities = (
            EntityState(1, "hero", (x, 0.2, 0.1, 0.1)),
            EntityState(2, "hazard", (0.5, 0.3, 0.1, 0.1), visible=False, label_observable=False),
            EntityState(3, "reward", (0.7, 0.3, 0.1, 0.1)),
            EntityState(4, "interactable", (0.2, 0.6, 0.1, 0.1)),
            EntityState(5, "neutral", (0.3, 0.6, 0.1, 0.1)),
            EntityState(6, "ui_button", (0.4, 0.6, 0.1, 0.1)),
        )
        return TeacherState(
            self.frame,
            self.phase,
            self.score,
            entities,
            {
                "translation": (x, 0.2),
                "charge": self.charge,
                "selection": self.selection,
                "placement_commit": self.placed,
            },
            RNGWitness(_digest(self.random.getstate()), tuple(self.calls)),
            {
                "timers": [self.frame],
                "held": {"keys": self.held.keys, "buttons": self.held.buttons},
                "scene": self.phase,
                "spawn_count": len(entities),
                "storage": {"score": self.score},
                **self.identity,
            },
            ("death",) if self.phase == "gameover" else (),
        )


class _FixtureAdapter(PulseTeacherAdapter):
    def __init__(self, actions, *, game_type=_DeterministicGame, **options):
        self.actions = actions

        @contextmanager
        def factory(seed):
            yield game_type(seed, **options)

        super().__init__(factory)

    def legal_candidate_programs(self, state):
        return self.actions


def _checkpoint(**options):
    game = _DeterministicGame(17, **options)
    receipt = game.step(NOOP)
    return Checkpoint(17, game.state(), history=(receipt,), episode_uuid=EPISODE_ID)


def _image(color):
    with io.BytesIO() as stream:
        Image.new("RGB", VIEWPORT, color).save(stream, format="PNG")
        return stream.getvalue()


def _window(*, frames=None, exposures=None, window_id=WINDOW_ID, sample_id=SAMPLE_ID):
    if frames is None:
        frames = (PublicFrame(0, _image("black")), PublicFrame(1, _image("white")))
    if exposures is None:
        exposures = (PublicExposure(0, 1, keys=("ArrowRight",)),)
    return build_student_window(
        window_id,
        sample_id,
        frames,
        anchor_frame=1,
        viewport_wh=VIEWPORT,
        fps=20,
        exposures=exposures,
        official_control_text="Move the pointer and hold the left button.",
    )


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class SourceTeacherTests(unittest.TestCase):
    def test_render_rng_leak_rejects_the_paired_label_and_recovery(self):
        actions = (NOOP, CHARGE)
        checkpoint = _checkpoint(die_when_idle=True)
        valid = collect_counterfactuals(
            _FixtureAdapter(actions, die_when_idle=True), checkpoint, actions, horizons=(1, 4)
        )
        rejected = collect_counterfactuals(
            _FixtureAdapter(actions, leak_on=CHARGE, die_when_idle=True), checkpoint, actions, horizons=(1, 4)
        )

        assert valid.effect["eligible"]
        assert valid.recovery_program is not None
        assert not rejected.effect["eligible"]
        assert not rejected.effect["controllable"]
        assert "rng" in rejected.effect["reason"].lower()
        assert rejected.recovery_program is None
        assert rejected.recovery_subgoal is None
        assert sum(row["state_match"] for row in valid.records) > sum(row["state_match"] for row in rejected.records)


    def test_rng_witness_rejects_equal_count_calls_in_a_different_order(self):
        class SwappedRenderGame(_DeterministicGame):
            def step(self, program):
                receipt = super().step(program)
                if program == CHARGE:
                    self.calls[-2:] = reversed(self.calls[-2:])
                return receipt

        adapter = _FixtureAdapter((NOOP, CHARGE), game_type=SwappedRenderGame)
        batch = collect_counterfactuals(adapter, _checkpoint(), horizons=(1,))
        assert not batch.effect["eligible"]
        assert "rng" in batch.effect["reason"].lower()


    def test_repeated_branch_requires_the_same_state_even_with_matching_rng(self):
        class NondeterministicGame(_DeterministicGame):
            reset_count = 0

            def __init__(self, seed):
                super().__init__(seed)
                NondeterministicGame.reset_count += 1
                self.variant = NondeterministicGame.reset_count % 2

            def step(self, program):
                receipt = super().step(program)
                if program == CHARGE:
                    self.score += self.variant
                return receipt

        adapter = _FixtureAdapter((NOOP, CHARGE), game_type=NondeterministicGame)
        batch = collect_counterfactuals(adapter, _checkpoint(), horizons=(1,))
        assert not batch.effect["eligible"]
        assert batch.effect["reason"] == "paired_state_mismatch"


    def test_dropped_receipt_cannot_supervise_a_control_effect(self):
        adapter = _FixtureAdapter((NOOP, CHARGE), drop_on=CHARGE)
        batch = collect_counterfactuals(adapter, _checkpoint(), horizons=(1, 4))
        assert not batch.effect["eligible"]
        assert not batch.effect["controllable"]
        assert batch.recovery_program is None


    def test_checkpoint_replay_detects_private_state_drift_without_visible_change(self):
        checkpoint = _checkpoint()
        for field in ("timers", "held", "scene", "spawn_count", "storage"):
            with self.subTest(field=field):
                changed = replace(checkpoint.state, replay_state={**checkpoint.state.replay_state, field: "drift"})
                stale = replace(checkpoint, state=changed)
                assert checkpoint.state.entities == stale.state.entities
                assert checkpoint.state.rng == stale.state.rng
                batch = collect_counterfactuals(_FixtureAdapter((NOOP, CHARGE)), stale, horizons=(1,))
                assert not batch.effect["eligible"]
                assert all(not row["state_match"] for row in batch.records)
                assert batch.recovery_program is None


    def test_noop_ambient_motion_and_inert_input_are_never_controllable(self):
        checkpoint = _checkpoint()
        adapter = _FixtureAdapter((NOOP, INEFFECTIVE))
        batch = collect_counterfactuals(adapter, checkpoint, horizons=(1, 4))

        ambient = _DeterministicGame(17)
        before = ambient.state().entities[0].bbox_norm
        ambient.step(NOOP)
        assert ambient.state().entities[0].bbox_norm != before
        assert batch.effect["eligible"]
        assert not batch.effect["controllable"]
        assert batch.effect["kind_multihot"] == []
        assert all(not row["effect"]["controllable"] for row in batch.records)


    def test_stall_requires_accepted_input_and_no_progress_in_the_playing_scene(self):
        class StationaryGame(_DeterministicGame):
            def __init__(self, seed, *, phase="playing"):
                super().__init__(seed)
                self.phase = phase

            def state(self):
                state = super().state()
                stationary = replace(state.entities[0], bbox_norm=(0.1, 0.2, 0.1, 0.1))
                return replace(state, entities=(stationary, *state.entities[1:]),
                               effects={**state.effects, "translation": (0.1, 0.2)})

        for phase, program, is_stall in (("playing", INEFFECTIVE, True), ("playing", NOOP, False),
                                         ("menu", INEFFECTIVE, False)):
            game = StationaryGame(17, phase=phase)
            receipt = game.step(program)
            for _ in range(4):
                game.step(None)
            checkpoint = Checkpoint(17, game.state(), history=(receipt,), trigger="stall", episode_uuid=EPISODE_ID)
            adapter = _FixtureAdapter((NOOP, CHARGE), game_type=StationaryGame, phase=phase)
            batch = collect_counterfactuals(adapter, checkpoint, horizons=(1,))
            assert ("stall" in batch.failure_events) == is_stall
            assert batch.effect["eligible"] == is_stall


    def test_zero_translation_controls_keep_their_typed_effect(self):
        for program, kind in ((CHARGE, "charge"), (SELECT, "selection"), (PLACE, "placement_commit")):
            with self.subTest(kind=kind):
                adapter = _FixtureAdapter((NOOP, program))
                batch = collect_counterfactuals(adapter, _checkpoint(), horizons=(1, 4))
                assert batch.effect["eligible"]
                assert batch.effect["controllable"]
                assert batch.effect["kind_multihot"] == [kind]
                assert batch.effect["latency_frames"] == 1


    def test_release_keeps_its_latency_when_the_score_arrives_later(self):
        release = ActionProgram((ActionStep(1, pointer_norm=(0.5, 0.5)),))

        class DelayedGame(_DeterministicGame):
            def __init__(self, seed):
                super().__init__(seed)
                self.release_frame = None

            def step(self, program):
                receipt = super().step(program)
                if program == release:
                    self.release_frame = self.frame
                if self.release_frame is not None and self.frame == self.release_frame + 2:
                    self.score += 1
                return receipt

            def state(self):
                state = super().state()
                return replace(state, effects={**state.effects, "release": int(self.release_frame is not None)},
                               replay_state={**state.replay_state, "release_frame": self.release_frame})

        game = DelayedGame(17)
        receipt = game.step(NOOP)
        checkpoint = Checkpoint(17, game.state(), history=(receipt,), episode_uuid=EPISODE_ID)
        batch = collect_counterfactuals(_FixtureAdapter((NOOP, release), game_type=DelayedGame), checkpoint,
                                       horizons=(1, 4))
        branches = [row for row in batch.records if row["effect"]["controllable"]]
        assert [row["reward_latency_frames"] for row in branches] == [None, 3]
        assert [row["delta_raw_score"] for row in branches] == [0, 1]
        assert batch.effect["kind_multihot"] == ["release"]
        assert batch.effect["latency_frames"] == 1


    def test_future_teacher_state_is_confined_to_the_private_target(self):
        checkpoint = _checkpoint(die_when_idle=True)
        window = _window()
        before_branch = canonical_json(student_model_input(window))
        batch = collect_counterfactuals(
            _FixtureAdapter((NOOP, CHARGE), die_when_idle=True), checkpoint, horizons=(1, 4)
        )
        private = batch.private_target((checkpoint.state,), checkpoint.state.frame)

        assert any(row["death"] for row in private["counterfactuals"])
        assert any(row["delta_raw_score"] > 0 for row in private["counterfactuals"])
        assert canonical_json(student_model_input(window)) == before_branch
        assert before_branch == canonical_json(student_model_input(_window()))
        assert b"death" not in canonical_json(window)
        assert b"delta_raw_score" not in canonical_json(window)
        assert b"teacher_instance_id" not in canonical_json(window)

        with self.assertRaises(ValueError):
            _window(frames=(PublicFrame(1, _image("white")), PublicFrame(2, _image("red"))))
        with self.assertRaises(ValueError):
            _window(exposures=(PublicExposure(1, 2),))


    def test_student_sanitizer_rejects_untrusted_fields_even_nested(self):
        for private_key in ("game_id", "title", "source_path", "dom", "future_timestamp"):
            with self.subTest(private_key=private_key):
                window = _window()
                window["student_input"]["actual_exposure"][0][private_key] = "private canary"
                with self.assertRaises(ValueError):
                    validate_student_window(window)


    def test_student_frames_reject_encoded_nonpixels_and_incorrect_viewport(self):
        with io.BytesIO() as buffer:
            Image.new("RGB", (1, 1)).save(buffer, format="PNG")
            wrong_dimensions = buffer.getvalue()
        for payload in (b'{"dom": "private canary"}', wrong_dimensions):
            window = _window()
            window["frame_blobs"][0] = base64.b64encode(payload).decode("ascii")
            with self.assertRaises(ValueError):
                validate_student_window(window)


    def test_building_the_student_window_strips_private_png_metadata(self):
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("source_path", "D:/secret-canary/index.html")
        with io.BytesIO() as buffer:
            Image.new("RGB", VIEWPORT, "black").save(buffer, format="PNG", pnginfo=metadata)
            frame_with_metadata = buffer.getvalue()
        window = _window(frames=(PublicFrame(0, frame_with_metadata), PublicFrame(1, _image("white"))))
        assert b"secret-canary" in frame_with_metadata
        assert canonical_json(window) == canonical_json(_window())


    def test_private_identity_and_epoch_renumbering_leave_input_and_action_byte_identical(self):
        proof = []

        def policy(model_input):
            assert model_input["frame_offsets"] == [-1, 0]
            assert model_input["actual_exposure"][0]["keys"] == ["ArrowRight"]
            return CHARGE if len(model_input["rgb_frames"]) == 2 else NOOP

        for index, identity in enumerate((
            {"game_id": "private-A", "title": "Secret title A", "source_path": "C:/secret-a/index.html"},
            {"game_id": "private-B", "title": "Secret title B", "source_path": "D:/secret-b/index.html"},
        )):
            checkpoint = _checkpoint(identity=identity)
            frames = []
            for frame, color in enumerate(("black", "white")):
                obs = SimpleNamespace(frame=frame, image=_image(color), info=identity)
                stamp = {
                    "episode_frame": frame,
                    "sample_phase": "pre",
                    "document_epoch": [10, 99][index],
                    "url": identity["source_path"],
                    "score": checkpoint.state.score,
                }
                frames.append(public_frame_from_lockstep(obs, stamp))
            window = _window(frames=frames, window_id=UUID(int=10 + index).hex, sample_id=UUID(int=12 + index).hex)
            if index == 1:
                window["frame_blobs"].reverse()
                window["student_input"]["rgb_frames"].reverse()
            student_bytes = canonical_json(student_model_input(window))
            assert run_student_policy(window, policy) == CHARGE
            action_bytes = canonical_json(run_student_policy(window, policy).to_tool(VIEWPORT))
            proof.append((student_bytes, action_bytes))
            for value in identity.values():
                assert value.encode() not in student_bytes
                assert value.encode() not in action_bytes
        assert proof[0] == proof[1]


    def test_lockstep_boundary_rejects_post_input_or_wrong_frame_truth(self):
        obs = SimpleNamespace(frame=1, image=_image("white"))
        for phase, frame in (("post", 1), ("pre", 2)):
            with self.subTest(phase=phase, frame=frame):
                stamp = {"episode_frame": frame, "sample_phase": phase, "document_epoch": 0}
                with self.assertRaises(ValueError):
                    public_frame_from_lockstep(obs, stamp)

    def test_lockstep_recorder_keeps_source_observation_private_and_rejects_a_stale_document(self):
        from src.game_forge.lockstep_adapter import _TruthRecorder
        from src.game_forge.source_teacher import install_lockstep_source_observer

        class FakePage:
            frame = 4
            source_time_origin = 100

            async def evaluate(self, script):
                common = {"document_frame": 50 + self.frame, "phase": "playing", "score": 2.0}
                if "source_state:" in script:
                    return {
                        **common, "document_time_origin": self.source_time_origin,
                        "entities": [{"instance_id": 1, "role": "hero", "bbox_norm": [0.2, 0.3, 0.2, 0.2]}],
                        "effects": {"charge": 3}, "source_state": {"private_canary": "source only"},
                        "failure_events": [],
                    }
                return {**common, "document_time_origin": 100, "url": "http://local-fixture/",
                        "viewport": list(VIEWPORT), "canvas_wh": list(VIEWPORT),
                        "canvas_css_wh": list(VIEWPORT), "best_score": 2.0}

        async def witness_at(browser, stamp):
            return RNGWitness("private-rng-digest"), {
                "timers": [], "held": {}, "storage": {}, "clock": stamp["episode_frame"], "render": [],
            }

        async def capture():
            page = FakePage()
            browser = SimpleNamespace(page=page, episode_frame=4)
            recorder = _TruthRecorder(browser, list(VIEWPORT), 20)
            recorder.expected_url = "http://local-fixture/"
            adapter = _FixtureAdapter((NOOP, CHARGE))
            with ExitStack() as stack:
                private = install_lockstep_source_observer(stack, recorder, adapter, witness_at)
                await recorder.sample("pre")
                source_state = private[(0, 4, "pre")]
                assert source_state.replay_state["source"]["private_canary"] == "source only"
                assert source_state.effects["charge"] == 3
                public_stamp = recorder.by_frame[(4, "pre")]
                assert "rng" not in public_stamp and "replay_state" not in public_stamp
                assert "private_canary" not in canonical_json(public_stamp).decode("ascii")

                browser.episode_frame = page.frame = 5
                page.source_time_origin = 101
                await recorder.sample("pre")
                assert (5, "pre") in recorder.by_frame
                assert (0, 5, "pre") not in private
                assert recorder.errors == ["pre source truth frame 5: ValueError"]

        asyncio.run(capture())


    def test_counterfactual_siblings_share_a_group_across_actions_and_horizons(self):
        adapter = _FixtureAdapter((NOOP, CHARGE, SELECT))
        batch = collect_counterfactuals(adapter, _checkpoint(), horizons=(1, 4))
        assert {record["sibling_group_id"] for record in batch.records} == {batch.sibling_group_id}
        assert {record["horizon_frames"] for record in batch.records} == {1, 4}
        assert len({record["sample_id"] for record in batch.records}) == len(batch.records)
        assert len(batch.records) == 6


    def test_verified_multiframe_roles_keep_visibility_and_motion_in_private_shard(self):
        game = _DeterministicGame(17)
        before = game.state()
        receipt = game.step(NOOP)
        after = game.state()
        checkpoint = Checkpoint(17, after, history=(receipt,), episode_uuid=EPISODE_ID)
        batch = collect_counterfactuals(_FixtureAdapter((NOOP, CHARGE)), checkpoint, horizons=(1,))
        entities = batch.private_target((before, after), after.frame)["entities"]
        assert {label["role"] for label in entities} == {"hero", "hazard", "reward", "interactable", "neutral", "ui_button"}
        assert {label["frame_offset"] for label in entities} == {-1, 0}
        hero = next(label for label in entities if label["role"] == "hero" and label["frame_offset"] == 0)
        dx, dy = hero["screen_velocity_per_frame"]
        self.assertAlmostEqual(dx, 0.01)
        self.assertAlmostEqual(dy, 0.0)
        hidden = [label for label in entities if label["role"] == "hazard"]
        assert len(hidden) == 2
        assert all(not label["visible"] and not label["label_observable"] for label in hidden)


    def test_oracle_arms_use_the_same_checkpoint_with_public_only_student_inputs(self):
        from src.game_forge.source_teacher import compare_upper_bounds

        identity = {"game_id": "private fixture"}
        checkpoint = _checkpoint(identity=identity)
        adapter = _FixtureAdapter((NOOP, CHARGE, SELECT, PLACE), identity=identity)
        policy_inputs = []

        def baseline(public):
            policy_inputs.append(canonical_json(public))
            return NOOP

        def executor(public, state):
            policy_inputs.append(canonical_json(public))
            assert state.replay_state["game_id"] == "private fixture"
            return CHARGE

        def student(public):
            policy_inputs.append(canonical_json(public))
            return SELECT

        report = compare_upper_bounds(
            adapter,
            checkpoint,
            _window(),
            baseline=baseline,
            executor=executor,
            student=student,
            executor_programs=(NOOP, CHARGE),
            horizon=1,
            normalize=float,
        )
        for arm, score in {"B": 0.0, "O1": 0.2, "O2": 0.8, "S": 0.5}.items():
            self.assertAlmostEqual(report["scores"][arm], score)
        self.assertAlmostEqual(report["oracle_lift"], 0.8)
        self.assertAlmostEqual(report["executor_gap"], 0.6)
        assert report["continue_collection"] is False
        assert len(policy_inputs) == 3
        assert policy_inputs[0] == policy_inputs[1] == policy_inputs[2]
        assert b"private fixture" not in policy_inputs[0]

    def test_stop_gate_requires_both_oracle_lifts_and_verified_label_audits(self):
        from src.game_forge.source_teacher import upper_bound_stop_gate

        trial = {
            "scores": {"B": 0.1, "O1": 0.15, "O2": 0.25, "S": 0.1},
            "noop_score": 0.1,
            "restricted_oracle_score": 0.15,
            "label_integrity": {
                "checkpoints_verified": 8, "checkpoints_total": 8,
                "receipts_verified": 8, "receipts_total": 8,
                "paired_records": 4, "total_records": 4,
            },
        }
        trials = [{**trial, "checkpoint_id": str(index)} for index in range(25)]
        audits = {"replay_audit": (200, 200), "box_audit": (190, 200), "effect_audit": (475, 500)}
        assert upper_bound_stop_gate(trials, **audits)["continue_collection"]
        assert not upper_bound_stop_gate(trials, box_audit=(190, 200), effect_audit=(475, 500))[
            "continue_collection"
        ]

        weak_labels = upper_bound_stop_gate(trials, **{**audits, "box_audit": (189, 200)})
        assert weak_labels["score_gate_passed"]
        assert not weak_labels["label_integrity"]["passed"]
        assert not weak_labels["continue_collection"]

        weak_trials = [{**row, "scores": {**row["scores"], "O2": 0.24}} for row in trials]
        weak_lift = upper_bound_stop_gate(weak_trials, **audits)
        assert weak_lift["label_integrity"]["passed"]
        assert not weak_lift["score_gate_passed"]
        assert not weak_lift["continue_collection"]
        idle = [{**row, "noop_score": row["scores"]["O2"]} for row in trials]
        assert not upper_bound_stop_gate(idle, **audits)["score_gate_passed"]


    def test_cli_self_check_writes_a_verified_dual_shard_manifest(self):
        artifact_root = Path("D:/Codex/Artifacts") if os.name == "nt" else None
        with tempfile.TemporaryDirectory(dir=artifact_root, prefix="wave17-teacher-test-") as directory:
            out = Path(directory)
            process = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "collect_source_teacher_data.py"),
                 "--mode", "smoke", "--out-dir", str(out), "--seed", "17", "--max-windows", "3", "--self-check"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )
            assert process.returncode == 0, process.stdout + process.stderr
            manifest = json.loads((out / "collection_manifest.json").read_text(encoding="utf-8"))
            students = _read_jsonl(out / "student_windows.jsonl")
            teachers = _read_jsonl(out / "teacher_truth.jsonl")

            assert manifest["schema"] == "causal_roles_v1"
            assert manifest["zero_private_field_leakage"] is True
            assert manifest["self_check"] is True
            assert manifest["student_windows"] == manifest["teacher_truth"] == len(students) == len(teachers) == 3
            for filename, rows in (("student_windows.jsonl", students), ("teacher_truth.jsonl", teachers)):
                assert manifest["files"][filename]["rows"] == len(rows)
                assert manifest["files"][filename]["sha256"] == hashlib.sha256((out / filename).read_bytes()).hexdigest()
            assert {(row["window_id"], row["sample_id"]) for row in students} == {
                (row["window_id"], row["sample_id"]) for row in teachers
            }
            for student_row in students:
                validate_student_window(student_row)
                assert not ({"private_target", "meta", "runtime_metadata"} & student_row.keys())
            for teacher_row in teachers:
                assert "entities" in teacher_row["private_target"]
                assert "counterfactuals" in teacher_row["private_target"]
                assert "student_input" not in teacher_row


if __name__ == "__main__":
    unittest.main()
