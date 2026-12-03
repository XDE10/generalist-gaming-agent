"""Exercise the CPG v3 bridge with real prompt, runtime and shield components."""

from __future__ import annotations

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from math import ceil
from threading import Event
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from src.game_compiler import cpg_v3_prompt
from src.game_compiler.attribution import ExposureEvent, NoOpInterval
from src.game_compiler.contracts import ActionProposal, FrameStamp, FrameView, TriState
from src.game_compiler.cpg_v3_adapter import CPGv3AdapterStats, CPGv3VLMAdapter
from src.game_compiler.cpg_v3_graph import CPGv3Entity, CPGv3Observation
from src.game_compiler.evidence import evidence_record
from src.game_compiler.safety_shield import SafetyShield
from src.game_compiler.som import MarkItem


VIEWPORT = (160, 120)
STAMP = FrameStamp(1, 2, 12)
CONTROLS = {"jump": {"key": "Space", "verified": True}, "move_right": "d"}
MARKS = (
    MarkItem("M1", 0.25, 0.5, 0.08, 0.1, kind_hint="hero"),
    {"mark_id": "M2", "x": 0.7, "y": 0.6, "vx": -0.2, "kind_hint": "entity"},
)


def _rule(rule_id, fact, action, value="TRUE"):
    return {"id": rule_id, "when": {"fact": fact, "op": "eq", "value": value}, "action_kind": action}


def _payload(*, rules=None, roles=None, ttl=60):
    return {
        "policy": {
            "schema_version": cpg_v3_prompt.SCHEMA_VERSION, "model_class": "kinematic", "ttl_frames": ttl,
            "weights": {**cpg_v3_prompt.DEFAULT_WEIGHTS, "survive": 1.6},
            "params": dict(cpg_v3_prompt.DEFAULT_PARAMS),
            "rules": [_rule("jump", "on_ground", "platform_jump")] if rules is None else rules,
        },
        "roles": {"M1": "hero", "M2": "hazard"} if roles is None else roles,
    }


def _controls(stamp, entries=CONTROLS):
    def stamped(payload):
        return evidence_record("verified_controls", stamp, payload, confidence=1.0, provenance=("fixture",))

    return stamped({"controls": {
        role: stamped(value if isinstance(value, dict) else {"key": value})
        for role, value in entries.items()
    }})


def _observation(stamp=STAMP, **changes):
    return replace(CPGv3Observation(
        frame=stamp.frame, episode_epoch=stamp.episode_epoch, scene_epoch=stamp.scene_epoch,
        viewport_wh=VIEWPORT, verified_controls=_controls(stamp), facts={"on_ground": True},
        hero_xy=(40, 60), target_hit_frame=(stamp.frame // 4 + 1) * 4, timed_action_role="jump",
    ), **changes)


def _view(stamp):
    return FrameView(stamp, VIEWPORT, frozenset({"keyboard"}), (), {"scene_changed": TriState.FALSE}, {},
                     {"grid_frames": 4, "keys": (), "buttons": (), "program": ()})


def _keys(proposal):
    return [key for step in proposal.params.get("steps", ()) for key in step.get("keys", ())]


class CPGv3VLMAdapterTests(unittest.TestCase):
    def setUp(self):
        self.adapter = CPGv3VLMAdapter()

    def _compile(self, *, stamp=STAMP, raw=None, valid_mark_ids=("M1", "M2"), controls=None):
        return self.adapter.compile_vlm_response(
            json.dumps(_payload()) if raw is None else raw, stamp=stamp,
            valid_mark_ids=valid_mark_ids, verified_controls=_controls(stamp) if controls is None else controls,
        )

    def _mount(self, *, stamp=STAMP, raw=None):
        artifact = self._compile(stamp=stamp, raw=raw)
        self.assertIsNotNone(artifact)
        self.assertTrue(self.adapter.mount(artifact, stamp))
        return artifact

    def _step(self, stamp=STAMP, **changes):
        return self.adapter.step(stamp=stamp, observation=_observation(stamp, **changes))

    def test_plain_and_som_round_trip_from_dirty_model_output(self):
        image = np.full((VIEWPORT[1], VIEWPORT[0], 3), (7, 20, 130), dtype=np.uint8)
        original = image.copy()
        for som_enabled, few_shots in ((False, 0), (True, 4)):
            with self.subTest(som=som_enabled):
                self.adapter.reset_for_new_game()
                bundle = self.adapter.build_prompt_bundle(
                    stamp=STAMP, image_bgr=image, marks=MARKS, facts={"on_ground": TriState.TRUE},
                    verified_controls=_controls(STAMP), brief="Jump window on the next grid", use_som=som_enabled,
                    few_shot_k=few_shots,
                )
                self.assertEqual(bundle["stamp"], STAMP)
                self.assertEqual(len(bundle["messages"]), 2 + 2 * few_shots)
                turn = bundle["messages"][-1]["content"]
                self.assertEqual(turn[0], {"type": "image"})
                prompt = json.loads(turn[1]["text"])
                self.assertEqual(prompt["arm"], "som" if som_enabled else "no_som")
                self.assertEqual(prompt["world"]["on_ground"], "TRUE")
                self.assertEqual(prompt["world"]["verified_controls"]["jump"], "Space")
                self.assertEqual(prompt["world"]["brief"], "Jump window on the next grid")
                self.assertEqual(bundle["valid_mark_ids"], {"M1", "M2"})
                self.assertEqual("box_norm" in prompt["marks"]["M1"], not som_enabled)
                self.assertEqual(np.array_equal(bundle["image_bgr"], image), not som_enabled)
                np.testing.assert_array_equal(bundle["image_bgr"][0, 0], original[0, 0])
                np.testing.assert_array_equal(image, original)

                raw = f'<think>{{"roles": {{"void": "hero"}}}}</think>\nProse.\n```json\n{json.dumps(_payload())}\n```'
                artifact = self._compile(raw=raw, valid_mark_ids=bundle["valid_mark_ids"])
                self.assertIsNotNone(artifact)
                self.assertFalse(artifact.raw_valid)
                self.assertTrue(artifact.repaired)
                self.assertEqual(dict(artifact.role_assignments), {"M1": "hero", "M2": "hazard"})
                self.assertEqual(artifact.graph_spec.schema_version, "ggc_policy_v3")
                self.assertEqual(artifact.graph_spec.goal_weights["survive"], 1.0)
                self.assertEqual(artifact.graph_spec.goal_weights["reward"], 0.5)
                self.assertTrue(self.adapter.mount(artifact, STAMP))
                proposal = self._step()
                self.assertIsInstance(proposal, ActionProposal)
                self.assertEqual((proposal.tool, proposal.skill_id, _keys(proposal)),
                                 ("sequence", "timed_window", ["Space"]))
                self.assertEqual(self.adapter.stats(), CPGv3AdapterStats(
                    prompts_built=1, parses_repaired=1, graphs_mounted=1, steps_executed=1,
                ))

    def test_allowlist_excludes_marks_omitted_from_the_live_turn(self):
        marks = [MarkItem(f"M{i}" + "X" * 450, 0.25, 0.5, 0.1, 0.1) for i in range(24)]
        bundle = self.adapter.build_prompt_bundle(
            stamp=STAMP, image_bgr=np.zeros((8, 8, 3), dtype=np.uint8), marks=marks,
            facts={}, verified_controls={}, use_som=False, few_shot_k=0,
        )
        prompt = json.loads(bundle["messages"][-1]["content"][-1]["text"])
        self.assertEqual(bundle["valid_mark_ids"], set(prompt["marks"]))
        self.assertGreater(len(bundle["valid_mark_ids"]), 0)
        self.assertEqual(len(bundle["valid_mark_ids"]) + prompt["omitted"], 24)

    def test_fabricated_marks_illegal_roles_and_model_keys_cannot_reach_runtime(self):
        valid_rule = {**_rule("jump", "on_ground", "platform_jump"), "keys": ["F9"]}
        raw_rule = _rule("raw_key", "on_ground", "press_F9")
        payload = _payload(rules=[raw_rule, valid_rule],
                           roles={"M1": "hero", "M2": "boss_admin", "M404": "hazard"})
        payload["policy"]["params"]["jump_key"] = "F9"
        payload["verified_controls"] = {"jump": "F9"}
        artifact = self._mount(raw=json.dumps(payload))
        self.assertEqual(dict(artifact.role_assignments), {"M1": "hero"})
        self.assertEqual(artifact.dropped_fabricated_marks, 1)
        self.assertEqual(len(artifact.graph_spec.edges), 2)
        self.assertNotIn("F9", repr(artifact.graph_spec))
        self.assertEqual(_keys(self._step()), ["Space"])
        self.assertEqual(self.adapter.stats().fabricated_marks_dropped, 1)
        with self.assertRaises(TypeError):
            artifact.role_assignments["M404"] = "hero"

    def test_controls_must_match_compile_and_live_evidence(self):
        compile_controls = _controls(STAMP, {"jump": {"key": "F9", "verified": False}, "move_right": "d"})
        artifact = self._compile(controls=compile_controls)
        self.assertTrue(self.adapter.mount(artifact, STAMP))
        self.assertIsNone(self._step(verified_controls=_controls(STAMP, {"jump": "F9"})))
        next_frame = replace(STAMP, frame=13)
        self._mount(stamp=next_frame)
        for frame, controls in enumerate((
            {"jump": "F9"}, {}, {"jump": {"key": "Space", "verified": False}},
            {"jump": {"key": "Space", "contradicted": True}},
        ), start=13):
            stamp = replace(STAMP, frame=frame)
            self.assertIsNone(self._step(stamp, verified_controls=_controls(stamp, controls)))
        self.assertEqual(_keys(self._step(replace(STAMP, frame=17))), ["Space"])

    def test_strict_parse_and_unrepairable_responses(self):
        clean = self._compile()
        self.assertTrue(clean.raw_valid)
        self.assertFalse(clean.repaired)
        illegal_field = _payload()
        illegal_field["policy"]["rules"][0]["when"]["key"] = "F9"
        self.assertTrue(self._compile(raw=json.dumps(illegal_field)).repaired)
        zero_weights = _payload()
        zero_weights["policy"]["weights"] = dict.fromkeys(cpg_v3_prompt.WEIGHT_KEYS, 0)
        no_model = _payload()
        del no_model["policy"]["model_class"]
        for raw in ("", "<think>no answer</think>", "[1,2]", json.dumps(zero_weights), json.dumps(no_model)):
            with self.subTest(raw=raw[:30]):
                self.assertIsNone(self._compile(raw=raw))
        self.assertEqual(self.adapter.stats(), CPGv3AdapterStats(
            parses_raw_valid=1, parses_repaired=1, parses_rejected=5,
        ))

    def test_rule_order_and_re_evaluation_follow_live_facts(self):
        payload = _payload(rules=[
            _rule("probe", "target_visible", "explore_roi"),
            _rule("jump", "on_ground", "platform_jump"),
        ])
        self._mount(raw=json.dumps(payload))
        first = self._step(facts={"target_visible": True, "on_ground": True},
                           probe_direction=(1, 0), safe_directions={"right"})
        self.assertEqual((first.skill_id, _keys(first)), ("probe", ["d"]))
        second = self._step(replace(STAMP, frame=13), facts={"target_visible": False, "on_ground": True})
        self.assertEqual((second.skill_id, _keys(second)), ("timed_window", ["Space"]))
        self.assertIsNone(self._step(replace(STAMP, frame=14), facts={"on_ground": False}))

    def test_stale_episode_scene_future_source_and_ttl_on_mount(self):
        for stamp in (
            replace(STAMP, episode_epoch=2), replace(STAMP, scene_epoch=3),
            replace(STAMP, frame=11), replace(STAMP, frame=72),
        ):
            with self.subTest(stamp=stamp):
                self.adapter.reset_for_new_game()
                artifact = self._compile()
                self.assertFalse(artifact.is_current(stamp))
                self.assertFalse(self.adapter.mount(artifact, stamp))
                self.assertIsNone(self._step(stamp))
                self.assertEqual(self.adapter.stats().stale_artifacts_rejected, 1)
                self.assertEqual(self.adapter.stats().graphs_mounted, 0)

    def test_late_mount_keeps_source_deadline_and_cannot_roll_back(self):
        artifact = self._compile()
        last = replace(STAMP, frame=71)
        self.assertTrue(artifact.is_current(last))
        self.assertTrue(self.adapter.mount(artifact, replace(STAMP, frame=51)))
        self.assertEqual(_keys(self._step(last)), ["Space"])
        self.assertIsNone(self._step(replace(STAMP, frame=72)))
        self.assertFalse(self.adapter.mount(artifact, last))
        self.assertIsNone(self._step(last))
        self.assertEqual(self.adapter.stats().steps_executed, 1)

    def test_step_requires_current_epoch_and_matching_observation_and_view(self):
        for current in (replace(STAMP, episode_epoch=2), replace(STAMP, scene_epoch=3)):
            with self.subTest(current=current):
                self.adapter.reset_for_new_game()
                artifact = self._mount()
                self.assertIsNone(self.adapter.step(stamp=STAMP, observation=_observation(current)))
                self.assertIsNone(self.adapter.step(stamp=STAMP, observation=_observation(STAMP),
                                                    shield=SafetyShield(), view=_view(current)))
                self.assertEqual(self.adapter.stats().steps_executed, 0)
                self.assertIsNone(self._step(current))
                self.assertFalse(self.adapter.mount(artifact, STAMP))
                self.assertIsNone(self._step(STAMP))
                self.assertEqual(self.adapter.stats().stale_artifacts_rejected, 2)

    def test_shield_vetoes_collision_outside_runtime_horizon(self):
        self._mount()
        hazard = CPGv3Entity((54, 60), velocity=(-1, 0), radius=4)
        self.assertEqual(_keys(self._step(threats=(hazard,))), ["Space"])
        stamp = replace(STAMP, frame=13)
        guarded = self.adapter.step(stamp=stamp, observation=_observation(stamp, threats=(hazard,)),
                                    shield=SafetyShield(), view=_view(stamp))
        self.assertIsNotNone(guarded)
        self.assertEqual(guarded.tool, "skip")
        self.assertIn("safety_shield:collision", guarded.evidence)
        self.assertEqual(self.adapter.stats().shield_vetoes, 1)

    def test_restart_keeps_causal_beliefs_and_32_game_resets_clear_them(self):
        start_stamp = FrameStamp(0, 0, 0)
        reward_policy = json.dumps(_payload(rules=[_rule("collect", "target_visible", "chase_reward")],
                                            roles={"M2": "reward"}))
        candidate = CPGv3Entity((90, 60), "same-signature", track_id="M2")
        observation = {"facts": {"target_visible": True}, "rewards": (candidate,)}
        for game in range(32):
            with self.subTest(game=game):
                artifact = self._mount(stamp=start_stamp, raw=reward_policy)
                self.assertIsNone(self._step(start_stamp, **observation))
                self._step(replace(start_stamp, frame=12), **observation,
                           no_op_intervals=tuple(NoOpInterval(frame, frame + 4) for frame in (0, 4, 8)))
                for frame in (12, 16, 20):
                    proposal = self._step(replace(start_stamp, frame=frame + 4), **observation,
                                          exposures=(ExposureEvent("same-signature", frame, frame + 4, score_delta=8),))
                self.assertEqual(_keys(proposal), ["d"])

                self.adapter.on_restart()
                self.assertEqual(self.adapter.stats().graphs_mounted, 1)
                self.assertIsNone(self._step(start_stamp, **observation))
                self.assertFalse(self.adapter.mount(artifact, start_stamp))
                restarted = self._mount(stamp=start_stamp, raw=reward_policy)
                self.assertEqual(_keys(self._step(start_stamp, **observation)), ["d"])

                self.adapter.reset_for_new_game()
                self.assertEqual(self.adapter.stats(), CPGv3AdapterStats())
                self.assertFalse(self.adapter.mount(restarted, start_stamp))
                self.assertIsNone(self._step(start_stamp, **observation))

    def test_compile_in_flight_cannot_cross_reset(self):
        entered = Event()
        complete = Event()
        repair = cpg_v3_prompt.repair_cpg_v3_json_report

        def delayed_repair(*args):
            entered.set()
            if not complete.wait(3):
                raise TimeoutError("test did not release repair")
            return repair(*args)

        with patch.object(cpg_v3_prompt, "repair_cpg_v3_json_report", delayed_repair), ThreadPoolExecutor(1) as pool:
            pending = pool.submit(self._compile)
            try:
                self.assertTrue(entered.wait(3))
                self.adapter.reset_for_new_game()
            finally:
                complete.set()
            self.assertIsNone(pending.result(timeout=3))
        self.assertEqual(self.adapter.stats(), CPGv3AdapterStats())

    def test_cpu_step_p95_below_two_ms_for_100_mounted_steps(self):
        self._mount(raw=json.dumps(_payload(ttl=600)))
        shield = SafetyShield()
        latencies = []
        for frame in range(STAMP.frame, STAMP.frame + 100):
            stamp = replace(STAMP, frame=frame)
            observation, view = _observation(stamp), _view(stamp)
            start = perf_counter_ns()
            proposal = self.adapter.step(stamp=stamp, observation=observation, shield=shield, view=view)
            latencies.append((perf_counter_ns() - start) / 1_000_000)
            self.assertEqual(_keys(proposal), ["Space"])
        p95 = sorted(latencies)[ceil(0.95 * len(latencies)) - 1]
        print(f"\nCPG v3 adapter CPU step P95 ({len(latencies)} shielded steps): {p95:.3f} ms", flush=True)
        self.assertLess(p95, 2.0)
        self.assertEqual(self.adapter.stats().steps_executed, 100)


if __name__ == "__main__":
    unittest.main()
