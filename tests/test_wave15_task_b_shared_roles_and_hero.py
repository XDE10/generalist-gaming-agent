"""Wave 15 Task B: semantic roles change motion, and a discovered hero is consumed."""

from __future__ import annotations

import json
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from neural_virtual_mod import TrackedEntity

from src.game_compiler.behaviors_v3 import BehaviorPlan
from src.game_compiler.compiler import (
    POLICY_V2_THREE_SHOT_EXAMPLES, CompiledPolicyArtifact, DSLValidationError,
    _validate_compiled_policy, semantic_bindings_from_roles,
)
from src.game_compiler.contracts import FrameStamp, FrameView, TargetHandle, TriState
from src.game_compiler.controller import CompilerController, PolicyExecutor, _verified_controls
from src.game_compiler.cpg_v3_adapter import CPGv3VLMAdapter
from src.game_compiler.cpg_v3_graph import CPGv3Observation
from src.game_compiler.evidence import evidence_record
from test_ggc_compiler_integration import perception
from test_wave12_cpg_v3_adapter import MARKS, _controls, _payload
from test_wave12_hero_discovery_wiring import _Run


STAMP = FrameStamp(3, 4, 48)
SPEC = {
    "schema_version": "ggc_policy_v2", "ttl_frames": 600, "model_class": "constant_velocity",
    "weights": {"survive": 0.2, "reward": 1.6, "progress": 0.0, "explore": 0.0},
    "params": {
        "ttc_horizon_frames": 8, "dodge_margin_px": 24.0, "bfs_horizon": 8,
        "bfs_budget_us": 1500, "roi_min_samples": 2, "stall_frames": 120,
    },
    "rules": [{
        "id": "r_reward", "when": {"fact": "gameplay_confirmed", "op": "eq", "value": "TRUE"},
        "action_kind": "chase_reward",
    }],
}


def _entity(eid, x):
    return TrackedEntity(eid, x, 0.5, 0.0, 0.0, 0.08, 0.1, 0.008, (40, 40, 40), 4, 0)


def _handle(mark, cx):
    return TargetHandle(
        mark, "entity", mark, cx, 0.5, 0.08, 0.1, 0.9, 80,
        STAMP.scene_epoch, STAMP.episode_epoch, source_frame=STAMP.frame,
    )


def _controls_view(stamp):
    def stamped(payload):
        return evidence_record("verified_controls", stamp, payload, confidence=0.9, provenance=("fixture",))

    return stamped({"controls": {
        "move_left": stamped({"key": "ArrowLeft"}),
        "move_right": stamped({"key": "ArrowRight"}),
    }})


def _view(stamp=STAMP, targets=None):
    return FrameView(
        stamp, (320, 240), frozenset({"keyboard"}),
        () if targets is None else tuple(targets),
        {"gameplay_confirmed": TriState.TRUE, "hazard_imminent": TriState.FALSE},
        {"fps": 20.0},
        {"verified_controls": _controls_view(stamp), "grid_frames": 4},
    )


def _compile(document, stamp=STAMP):
    raw = document if isinstance(document, str) else json.dumps(document)
    return _validate_compiled_policy(raw, stamp)


def _keys(proposal):
    if proposal is None:
        return ()
    steps = proposal.params.get("steps") or ()
    if not steps:
        return ()
    return tuple(steps[0].get("keys") or ())


class SharedRolesAndHeroTests(unittest.TestCase):
    def setUp(self):
        self.controller = CompilerController(None, v11_perception=False)
        self.addCleanup(self.controller.close)
        self.state = perception(
            STAMP.frame, hero_id=1, width=320, height=240,
            entities=[_entity(1, 0.5), _entity(2, 0.15), _entity(3, 0.85)],
        )
        self.view = _view(targets=(_handle("M1", 0.12), _handle("M2", 0.88)))
        self.spec = _compile(SPEC).spec

    def _act(self, roles, *, view=None, state=None, stamp=None):
        stamp = self.view.stamp if stamp is None else stamp
        bindings = semantic_bindings_from_roles(roles, stamp, 600) if roles else {}
        self.controller._vlm_policy = CompiledPolicyArtifact(self.spec, stamp, bindings)
        self.controller._policy_executor = PolicyExecutor()
        np.random.seed(0)
        return self.controller._step_cpg_policy(self.view if view is None else view, self.state if state is None else state, stamp)

    def test_role_swap_changes_direction_and_ignored_bindings_do_not(self):
        before = _verified_controls(self.view)
        left = _keys(self._act({"M1": "reward", "M2": "hazard"}))
        right = _keys(self._act({"M1": "hazard", "M2": "reward"}))
        self.assertEqual(left, ("ArrowLeft",))
        self.assertEqual(right, ("ArrowRight",))
        self.assertNotEqual(left, right)
        self.assertEqual(_verified_controls(self.view), before)
        self.assertEqual(set(before), {"move_left", "move_right"})

        swapped = _compile({**SPEC, "roles": {"M1": "hazard", "M2": "reward"}})
        other = _compile({"policy": SPEC, "roles": {"M1": "reward", "M2": "hazard"}})
        self.assertEqual(swapped.spec, other.spec)
        self.assertEqual(swapped.spec, self.spec)

        baseline = _keys(self._act({}))
        ignored = (
            {"M1": {"role": "reward", "valid_until": STAMP.frame - 1}, "M2": "hazard"},
            {"M1": {"role": "reward", "source_frame": STAMP.frame + 5}, "M2": "hazard"},
            {"M1": {"role": "reward", "scene_epoch": STAMP.scene_epoch + 1}, "M2": "hazard"},
            {"M1": {"role": "reward", "episode_epoch": STAMP.episode_epoch + 1}, "M2": "hazard"},
            {"M404": "reward", "M405": "hazard"},
            {"M1": "ui_button", "M2": "neutral"},
        )
        for roles in ignored:
            self.assertEqual(_keys(self._act(roles)), baseline)
        only_left = _keys(self._act({"M1": "reward"}))
        self.assertEqual(_keys(self._act({"M1": "reward", "M404": "hazard"})), only_left)
        self.assertEqual(only_left, ("ArrowLeft",))

        tracked = perception(
            STAMP.frame, hero_id=1, width=320, height=240,
            entities=[_entity(1, 0.5), _entity(2, 0.15), _entity(3, 0.85)],
        )
        bare = _view(targets=())
        self.assertEqual(_keys(self._act({"track_2": "reward", "track_3": "hazard"}, view=bare, state=tracked)), ("ArrowLeft",))
        self.assertEqual(_keys(self._act({"track_2": "hazard", "track_3": "reward"}, view=bare, state=tracked)), ("ArrowRight",))

    def test_validator_accepts_roles_and_rejects_unknown_fields(self):
        stamped = _compile({
            **SPEC,
            "roles": {"M1": {"role": "hazard", "confidence": 0.8, "valid_until": STAMP.frame + 10}},
        })
        binding = stamped.role_bindings["M1"]
        self.assertEqual(binding.role, "hazard")
        self.assertEqual(binding.episode_epoch, STAMP.episode_epoch)
        self.assertEqual(binding.scene_epoch, STAMP.scene_epoch)
        self.assertEqual(binding.source_frame, STAMP.frame)
        self.assertEqual(binding.valid_until, STAMP.frame + 10)
        self.assertEqual(binding.confidence, 0.8)
        self.assertEqual(_compile({**SPEC, "roles": {}}).role_bindings, {})
        for example in POLICY_V2_THREE_SHOT_EXAMPLES:
            artifact = _compile(example[1])
            self.assertEqual(artifact.role_bindings, {})
        with self.assertRaises(DSLValidationError) as extra:
            _compile({**SPEC, "notes": "extra"})
        self.assertEqual(str(extra.exception), "Unexpected policy fields")
        with self.assertRaises(DSLValidationError) as illegal:
            _compile({**SPEC, "roles": {"M1": "dragon"}})
        self.assertEqual(str(illegal.exception), "Invalid semantic role")
        with self.assertRaises(DSLValidationError) as folded:
            _compile({**SPEC, "roles": {"M1": "Hero"}})
        self.assertEqual(str(folded.exception), "Invalid semantic role")
        with self.assertRaises(DSLValidationError) as nested:
            _compile({**SPEC, "roles": {"M1": {"role": "hero", "note": "no"}}})
        self.assertEqual(str(nested.exception), "Unexpected policy fields")

    def test_discovered_hero_locks_the_view_and_changes_chase(self):
        with patch.dict(os.environ, {"GGC_HERO_DISCOVERY": "1"}):
            controller = CompilerController(None, v11_perception=False)
        self.addCleanup(controller.close)
        run = _Run(controller)
        view = run.discover_both_directions()[-1]
        heroes = [target for target in view.targets if target.kind == "hero"]
        self.assertEqual(view.facts["hero_locked"], TriState.TRUE)
        self.assertEqual(len(heroes), 1)
        hero = heroes[0]
        self.assertTrue(hero.is_current(view.stamp))
        self.assertEqual((hero.episode_epoch, hero.scene_epoch), (view.stamp.episode_epoch, view.stamp.scene_epoch))
        self.assertLessEqual(hero.source_frame, view.stamp.frame)
        self.assertGreaterEqual(hero.expires_at_frame, view.stamp.frame)
        self.assertFalse(any(target.handle_id.startswith("track_") for target in view.targets))
        self.assertIsNone(perception(view.stamp.frame).hero_id)

        pickup = TargetHandle(
            "coin", "pickup", "coin", 0.18, hero.cy, 0.06, 0.08, 0.9, view.stamp.frame + 40,
            view.stamp.scene_epoch, view.stamp.episode_epoch, source_frame=view.stamp.frame,
        )
        locked = replace(view, targets=(*view.targets, pickup))
        spec = _compile(SPEC, locked.stamp).spec
        controller._vlm_policy = CompiledPolicyArtifact(spec, locked.stamp)
        controller._policy_executor = PolicyExecutor()
        self.assertEqual(_keys(controller._step_cpg_policy(locked, perception(locked.stamp.frame), locked.stamp)), ("ArrowLeft",))

        expired_stamp = FrameStamp(view.stamp.episode_epoch, view.stamp.scene_epoch, hero.expires_at_frame + 1)
        expired = replace(locked, stamp=expired_stamp)
        controller._policy_executor = PolicyExecutor()
        self.assertEqual(_keys(controller._step_cpg_policy(expired, perception(expired_stamp.frame), expired_stamp)), ("ArrowRight",))

        cut = run.tick(view.stamp.frame + 4, 140, scene_cut=True)
        self.assertEqual(cut.facts["hero_locked"], TriState.UNKNOWN)
        self.assertFalse(any(target.kind == "hero" and target.is_current(cut.stamp) for target in cut.targets))

    def test_v3_adapter_projects_roles_without_new_controls(self):
        adapter = CPGv3VLMAdapter()
        stamp = FrameStamp(1, 2, 12)

        def compiled(roles):
            return adapter.compile_vlm_response(
                json.dumps(_payload(roles=roles)), stamp=stamp, valid_mark_ids=("M1", "M2"),
                verified_controls=_controls(stamp),
            )

        artifact = compiled({"M1": "hazard", "M2": "reward"})
        self.assertTrue(adapter.mount(artifact, stamp))
        seen = []

        def capture(observation):
            seen.append(observation)
            return BehaviorPlan("skip", {}, 1, "cpg_v3:abstain:probe", abstained=True)

        observation = CPGv3Observation(
            frame=stamp.frame, episode_epoch=stamp.episode_epoch, scene_epoch=stamp.scene_epoch,
            viewport_wh=(160, 120), verified_controls=_controls(stamp), hero_xy=(40.0, 60.0), marks=MARKS,
            cadence=4,
        )
        view = FrameView(
            stamp, (160, 120), frozenset({"keyboard"}), (), {}, {"fps": 20.0}, {"grid_frames": 4},
        )
        with patch.object(adapter._runtime, "step", side_effect=capture):
            adapter.step(stamp=stamp, observation=observation, view=view)
        self.assertEqual(seen[0].hero_xy, (40.0, 60.0))
        self.assertIn("M1", {item.track_id for item in seen[0].threats})
        self.assertIn("M2", {item.track_id for item in seen[0].rewards})
        self.assertEqual(set(seen[0].verified_controls), {"jump", "move_right"})

        swapped = compiled({"M1": "reward", "M2": "hazard"})
        self.assertTrue(adapter.mount(swapped, stamp))
        bare = replace(observation, hero_xy=None)
        with patch.object(adapter._runtime, "step", side_effect=capture):
            adapter.step(stamp=stamp, observation=bare, view=view)
        self.assertEqual(set(seen[1].verified_controls), set(seen[0].verified_controls))
        self.assertIn("M2", {item.track_id for item in seen[1].threats})
        self.assertIn("M1", {item.track_id for item in seen[1].rewards})
        hero_only = compiled({"M1": "hero"})
        self.assertTrue(adapter.mount(hero_only, stamp))
        with patch.object(adapter._runtime, "step", side_effect=capture):
            adapter.step(stamp=stamp, observation=bare, view=view)
        self.assertEqual(seen[2].hero_xy, (40.0, 60.0))
        self.assertEqual(set(seen[2].verified_controls), set(seen[0].verified_controls))


if __name__ == "__main__":
    unittest.main()
