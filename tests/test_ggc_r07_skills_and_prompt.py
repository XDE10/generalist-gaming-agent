"""Tests for R07 Phase 1-2 Prompt Compiler, 4 new orthogonal skills, and <3ms 2-Cropper."""
from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.game_compiler.compiler import (
    SYSTEM_PROMPT_V1,
    THREE_SHOT_EXAMPLES,
    VLMCompilerBackend,
    deterministic_repair,
    reject_thinking_prefix,
    serialize_compact_state,
)
from src.game_compiler.contracts import CompileRequest, FrameStamp, FrameView, TargetHandle, TriState
from src.game_compiler.dsl import DSLValidationError, parse_validate
from src.game_compiler.evidence import EVIDENCE_TTL, evidence_record
from src.game_compiler.frame_view import select_scored_crops
from src.game_compiler.skills import SKILL_CATALOG, SkillExecutor


def _base_stamp(frame: int = 20) -> FrameStamp:
    return FrameStamp(episode_epoch=1, scene_epoch=2, frame=frame)


def _make_view(
    *,
    frame: int = 20,
    facts: dict[str, TriState] | None = None,
    capabilities: frozenset[str] = frozenset({"keyboard", "mouse"}),
    targets: tuple[TargetHandle, ...] = (),
    input_state: dict | None = None,
) -> FrameView:
    stamp = _base_stamp(frame)
    default_facts = {
        "gameplay_confirmed": TriState.TRUE,
        "hazard_imminent": TriState.FALSE,
        "on_ground": TriState.TRUE,
        "target_visible": TriState.TRUE,
        "animation_active": TriState.FALSE,
    }
    if facts:
        default_facts.update(facts)
    default_input = {
        "keys": (),
        "buttons": (),
        "program": (),
        "keys_known": True,
        "buttons_known": True,
        "program_known": True,
        "pointer_known": True,
        "grid_frames": 4,
        "verified_controls": {
            "steer_left": "ArrowLeft",
            "steer_right": "ArrowRight",
            "throttle": "ArrowUp",
            "brake": "ArrowDown",
            "jump_btn": "Space",
            "move_left": "ArrowLeft",
            "move_right": "ArrowRight",
            "timing_btn": "Space",
        },
    }
    if input_state:
        default_input.update(input_state)
    for field in EVIDENCE_TTL:
        if field not in default_input:
            continue
        payload = default_input[field]
        if field == "verified_controls":
            payload = {"controls": {control: evidence_record(
                field, stamp, {"key": key}, confidence=.95, provenance=("matched_test_action",),
            ) for control, key in payload.items()}}
        default_input[field] = evidence_record(field, stamp, payload, confidence=.95,
                                               provenance=("test_observation",),
                                               source_frame=payload.get("source_frame"))
    return FrameView(
        stamp=stamp,
        viewport=(1280, 720),
        capabilities=capabilities,
        facts=default_facts,
        metrics={"frame_ms": 5.0},
        targets=targets,
        input_state=default_input,
    )


def _th(
    handle_id: str,
    kind: str,
    cx: float,
    cy: float,
    w: float,
    h: float,
    conf: float,
    *,
    label: str = "",
    expires_at_frame: int = 32,
    scene_epoch: int = 2,
    episode_epoch: int = 1,
) -> TargetHandle:
    return TargetHandle(
        handle_id=handle_id,
        kind=kind,
        label=label,
        cx=cx,
        cy=cy,
        w=w,
        h=h,
        conf=conf,
        expires_at_frame=expires_at_frame,
        scene_epoch=scene_epoch,
        episode_epoch=episode_epoch,
    )


class R07FourNewSkillsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.executor = SkillExecutor()

    def test_ten_skills_registered_in_catalog(self) -> None:
        expected = {
            "observe", "activate_target", "reactive_move",
            "aim_and_fire", "grid_step", "drag_throw",
            "steer_drive", "platform_jump", "phase_timing", "hover_and_scroll",
        }
        self.assertTrue(expected.issubset(set(SKILL_CATALOG)))

    def test_steer_drive_executes_bounded_release_and_abstains_without_calibration(self) -> None:
        vehicle = _th("veh_0", "hero", 0.5, 0.7, 0.08, 0.10, 0.9)
        lane = _th("lane_0", "region", 0.5, 0.5, 0.4, 0.8, 0.9)
        view = _make_view(
            targets=(vehicle, lane),
            input_state={
                "drive_evidence": {
                    "source_frame": 20, "episode_epoch": 1, "scene_epoch": 2,
                    "vehicle_handle": "veh_0", "lane_handle": "lane_0",
                    "steer_sign": 1, "steering_confirmed": True,
                    "lane_error": -0.4, "heading_error": -0.2, "safe_frames": 4,
                    "left_control_id": "steer_left", "right_control_id": "steer_right",
                    "throttle_control_id": "throttle",
                },
            },
        )
        prop = self.executor.propose(
            "steer_drive", view,
            {"steering": "left", "throttle": "low", "brake": "none", "horizon_frames": 2, "curvature_goal": "hold"},
            target_handle="lane_0", max_frames=4,
        )
        self.assertFalse(prop.abstained, prop.evidence)
        self.assertEqual(prop.tool, "sequence")
        self.assertEqual(dict(prop.params["steps"][-1]), {"keys": (), "buttons": (), "duration_frames": 0})
        self.assertLessEqual(prop.lease_frames, 4)

        # Unverified calibration -> must ABSTAIN
        bad_view = _make_view(targets=(vehicle, lane), input_state={})
        abstain = self.executor.propose(
            "steer_drive", bad_view, {"steering": "left"}, target_handle="lane_0", max_frames=4,
        )
        self.assertTrue(abstain.abstained)

    def test_platform_jump_executes_and_abstains_when_airborne(self) -> None:
        actor = _th("hero_0", "hero", 0.3, 0.7, 0.06, 0.08, 0.95)
        plat = _th("plat_0", "platform", 0.5, 0.55, 0.20, 0.04, 0.90)
        jump_ev = {
            "source_frame": 20, "episode_epoch": 1, "scene_epoch": 2,
            "actor_handle": "hero_0", "platform_handle": "plat_0",
            "reachable": True, "landing_safe": True, "air_frames": 6,
            "jump_control_id": "jump_btn", "right_control_id": "move_right",
            "lateral_safe": ("right",), "hold_frames": {"tap": 1, "hold_short": 2, "hold_long": 3},
        }
        view = _make_view(targets=(actor, plat), input_state={"jump_evidence": jump_ev})
        prop = self.executor.propose(
            "platform_jump", view,
            {"jump_style": "hold_short", "lateral_direction": "right", "jump_control_id": "jump_btn", "max_air_frames": 8},
            target_handle="plat_0", max_frames=4,
        )
        self.assertFalse(prop.abstained, prop.evidence)
        self.assertEqual(prop.tool, "sequence")
        self.assertEqual(dict(prop.params["steps"][-1]), {"keys": (), "buttons": (), "duration_frames": 0})

        airborne = _make_view(
            facts={"on_ground": TriState.UNKNOWN},
            targets=(actor, plat),
            input_state={"jump_evidence": jump_ev},
        )
        abstain = self.executor.propose(
            "platform_jump", airborne,
            {"jump_style": "tap", "jump_control_id": "jump_btn"},
            target_handle="plat_0", max_frames=4,
        )
        self.assertTrue(abstain.abstained)

    def test_phase_timing_and_hover_and_scroll_guards(self) -> None:
        pend = _th("pend_0", "entity", 0.5, 0.4, 0.06, 0.06, 0.9)
        # Missing phase samples -> fail-closed ABSTAIN
        view = _make_view(
            targets=(pend,),
            input_state={
                "phase_evidence": {
                    "source_frame": 20, "episode_epoch": 1, "scene_epoch": 2,
                    "phase_source": "pend_0", "action_control_id": "timing_btn",
                    "latency_frames": 4, "samples": (),
                },
            },
        )
        abstain_phase = self.executor.propose(
            "phase_timing", view,
            {"action_control_id": "timing_btn", "action_kind": "tap", "target_phase": "peak"},
            target_handle="pend_0", max_frames=4,
        )
        self.assertTrue(abstain_phase.abstained)

        # Hover & scroll on interior target vs unsafe viewport edge
        shop = _th("shop_0", "region", 0.5, 0.5, 0.3, 0.5, 0.9)
        edge = _th("edge_0", "region", 0.02, 0.5, 0.04, 0.2, 0.9)
        hover_view = _make_view(
            targets=(shop, edge),
            input_state={
                "hover_evidence": {
                    "source_frame": 20, "episode_epoch": 1, "scene_epoch": 2,
                    "target_handle": "shop_0", "hover_safe": True,
                    "scrollable": True, "can_scroll_down": True, "can_scroll_up": False,
                },
            },
        )
        hover_prop = self.executor.propose(
            "hover_and_scroll", hover_view,
            {"operation": "hover", "hover_observe_frames": 2, "expected_reveal": "tooltip"},
            target_handle="shop_0", max_frames=4,
        )
        self.assertFalse(hover_prop.abstained, hover_prop.evidence)
        scroll_prop = self.executor.propose(
            "hover_and_scroll", hover_view,
            {"operation": "scroll_down", "scroll_extent": "small", "expected_reveal": "page_change"},
            target_handle="shop_0", max_frames=4,
        )
        self.assertFalse(scroll_prop.abstained, scroll_prop.evidence)
        self.assertEqual(scroll_prop.tool, "scroll")

        # Cannot scroll up when can_scroll_up is False
        abstain_up = self.executor.propose(
            "hover_and_scroll", hover_view,
            {"operation": "scroll_up", "scroll_extent": "small"},
            target_handle="shop_0", max_frames=4,
        )
        self.assertTrue(abstain_up.abstained)


class R07PromptAndRepairTests(unittest.TestCase):
    def test_three_shot_examples_validate_strictly(self) -> None:
        self.assertIn("ggc_dsl_v1", SYSTEM_PROMPT_V1)
        self.assertEqual(len(THREE_SHOT_EXAMPLES), 3)
        stamp = _base_stamp(10)
        for idx, (_in, ex_out) in enumerate(THREE_SHOT_EXAMPLES):
            allowed_targets = {"ocr_0": 40, "opt_a": 40, "opt_b": 40}
            plan = parse_validate(ex_out, SKILL_CATALOG, issued_stamp=stamp, allowed_targets=allowed_targets)
            self.assertEqual(plan.schema_version, "ggc_dsl_v1", f"shot {idx}")

    def test_compact_serializer_strips_pixel_coords_and_caps_targets(self) -> None:
        targets = tuple(
            {
                "handle_id": f"t_{i}",
                "kind": "ocr_button" if i < 2 else "entity",
                "label": f"  Long   Button Label   Number {i} " + ("X" * 60),
                "conf": 0.91234,
                "cx": 0.5,
                "cy": 0.5,
                "x": 640,
                "y": 360,
                "expires_at_frame": 40,
            }
            for i in range(15)
        )
        req = CompileRequest(
            request_id="req_1",
            stamp=_base_stamp(20),
            viewport=(1280, 720),
            brief_description="Collect keys and open doors.",
            brief_controls="Arrow keys move.",
            category="menu_ambiguity",
            allowed_skills=("activate_target", "observe"),
            capabilities=frozenset({"keyboard", "mouse"}),
            facts={"gameplay_confirmed": TriState.FALSE},
            targets=targets,
            recent_progress=(),
        )
        payload = json.loads(serialize_compact_state(req))
        self.assertEqual(len(payload["targets"]), 8)
        for item in payload["targets"]:
            self.assertLessEqual(len(item.get("label", "")), 48)
            for forbidden in ("cx", "cy", "x", "y", "w", "h"):
                self.assertNotIn(forbidden, item)

    def test_thinking_prefix_rejected_and_deterministic_repair_preserves_safety(self) -> None:
        for bad in (
            "<think>Let me analyze</think>{\"schema_version\":\"ggc_dsl_v1\"}",
            "```json\n{\"schema_version\":\"ggc_dsl_v1\"}\n```",
            "Here is the plan: {}",
        ):
            with self.assertRaises(DSLValidationError):
                reject_thinking_prefix(bad)

        # Repair strips benign extra keys and normalizes case, then validates
        noisy = json.dumps({
            "schema_version": "ggc_dsl_v1",
            "extra_note": "should be stripped",
            "primary": {
                "option_id": "wait_play",
                "goal": "Wait for gameplay",
                "comment": "ignored",
                "steps": [{"op": "OBSERVE_UNTIL", "args": {"wait_fact": "gameplay_confirmed"}, "max_frames": 4, "debug": 1}],
                "postconditions": [{"fact": "gameplay_confirmed", "expected": "true", "note": "x"}],
            },
        })
        repaired = deterministic_repair(noisy)
        plan = parse_validate(repaired, SKILL_CATALOG, issued_stamp=_base_stamp(20))
        self.assertEqual(plan.primary.option_id, "wait_play")

        # Coordinate violation MUST NOT be silently stripped by repair!
        coord_bad = json.dumps({
            "schema_version": "ggc_dsl_v1",
            "primary": {
                "option_id": "bad_click",
                "goal": "Click coords",
                "steps": [{"op": "call_skill", "skill_id": "activate_target", "x": 120, "y": 240, "max_frames": 2}],
                "postconditions": [{"fact": "gameplay_confirmed", "expected": "TRUE"}],
            },
        })
        with self.assertRaises(DSLValidationError):
            parse_validate(deterministic_repair(coord_bad), SKILL_CATALOG, issued_stamp=_base_stamp(20))

    def test_gemma4_adapter_omits_enable_thinking_kwarg(self) -> None:
        seen_kwargs = {}

        class _GemmaProcessor:
            def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True):
                seen_kwargs["messages"] = messages
                seen_kwargs["tokenize"] = tokenize
                return "gemma_prompt"

        class _DummyModel:
            class _Emb:
                class _W:
                    device = "cpu"
                weight = _W()
            def get_input_embeddings(self):
                return self._Emb()

        backend = VLMCompilerBackend(processor=_GemmaProcessor(), model=_DummyModel(), model_family="gemma4", use_three_shot=True)
        out = backend._apply_template([{"role": "system", "content": SYSTEM_PROMPT_V1}])
        self.assertEqual(out, "gemma_prompt")
        self.assertFalse(seen_kwargs["tokenize"])

    def test_select_scored_crops_cpu_p95_under_3ms(self) -> None:
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        frame[40:90, 80:160] = 200
        frame[100:150, 200:280] = 150
        targets = (
            _th("btn_0", "ocr_button", 0.35, 0.35, 0.16, 0.08, 0.9, label="PLAY", expires_at_frame=40),
            _th("haz_0", "hazard", 0.72, 0.65, 0.08, 0.08, 0.85, expires_at_frame=40),
        )
        view = _make_view(targets=targets)
        times_ms = []
        for _ in range(30):
            t0 = time.perf_counter()
            crops = select_scored_crops(view, frame)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertLessEqual(len(crops), 2)
        p95 = float(np.percentile(times_ms, 95))
        self.assertLess(p95, 3.0, f"select_scored_crops CPU P95={p95:.2f}ms exceeded 3ms budget")


if __name__ == "__main__":
    unittest.main()
