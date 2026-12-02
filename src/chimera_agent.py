"""Unified competition submission entry: ChimeraAgent implementing `Agent.step(obs, tools) -> Action`.

Used identically by:
- Official 4-game local lockstep runner (`src/local_observe.py`)
- 40-environment Game Forge OOD lockstep benchmark (`src/game_forge/runner.py`)
- Kaggle offline submission (`submission/agent.py` thin wrapper)

Maintains strict P0 <130ms responsiveness:
- Frame-accurate `ActionLedger` for zero-erasure input attribution
- 20Hz light / 10Hz heavy `NeuralVirtualMod` (with uniform 1/8 gray light frames)
- Clause-parsed + async offline OCR for bootstrap, HUD and terminal screens
- Shadow `DynamicsIdentifier` & protocol-validated safe fallback policy
"""
from __future__ import annotations

import math
import re
import time
from collections import deque
from typing import Any

try:
    from .action_ledger import ActionLedger
    from .dynamics_identifier import DynamicsIdentifier
    from .neural_virtual_mod import NeuralVirtualMod, VirtualModState, decode_jpeg_bgr
    from .ocr_helper import OCRStamp, OfflineOCRHelper
    from .ui_bootstrap import TERMINAL_UI, UIBootstrapEngine
except ImportError:
    from action_ledger import ActionLedger
    from dynamics_identifier import DynamicsIdentifier
    from neural_virtual_mod import NeuralVirtualMod, VirtualModState, decode_jpeg_bgr
    from ocr_helper import OCRStamp, OfflineOCRHelper
    from ui_bootstrap import TERMINAL_UI, UIBootstrapEngine

_END_HEADING = re.compile(r"(?:game\s*over|defeat|victory|you (?:died|lose|win)|(?:final )?results|final score(?:\s*[:=]?\s*\d+)?)")
_RETRY_LABEL = re.compile(r"(?:play again|try again|retry|restart|press \w+ to (?:retry|restart|play again))")
_STRONG_END = re.compile(r"(?:game\s*over|defeat|you (?:died|lose))")


def _infer_move_keys(controls: str) -> tuple[str, ...]:
    c = (controls or "").lower()
    if "wasd" in c:
        return ("d", "s", "a", "w")
    if "arrow" in c or "left and right" in c:
        return ("ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp")
    return ()


class ChimeraAgent:
    """Single-instance multi-game generalist agent conforming to GGA API 1.3."""

    def __init__(
        self,
        enable_ocr: bool = True,
        sync_ocr_on_menu: bool = False,
        mode: str = "rule",
        capture_hud: bool = False,
        compiler_backend: Any = None,
        compiler_route: str = "uubr",
        enable_skill_cards: bool = False,
        skill_card_mode: str = "shadow",
        skill_card_capacity: int = 64,
    ) -> None:
        if mode not in {"rule", "shadow", "compiler"}:
            raise ValueError(f"unknown ChimeraAgent mode {mode!r}")
        if mode == "rule" and compiler_backend is not None:
            raise ValueError("a compiler backend requires shadow or compiler mode")
        self.mode = mode
        self.ledger = ActionLedger()
        self.mod = NeuralVirtualMod(proc_width=240, max_entities=32, capture_hud=capture_hud)
        self.bootstrap = UIBootstrapEngine()
        self.dynamics = DynamicsIdentifier()
        self.ocr = OfflineOCRHelper(enabled=enable_ocr)
        # Real offline inference warmup in Agent.__init__() BEFORE game 1 clock starts!
        if enable_ocr:
            self.ocr.warmup()
        self.sync_ocr_on_menu = sync_ocr_on_menu
        self._turn: int = 0
        self._last_state: VirtualModState | None = None
        self._bootstrap_done_frame: int | None = None
        self._bootstrap_done_elapsed_s: float | None = None
        self._bootstrap_actions: list[str] = []
        # One ten-minute API 1.3 episode at five decisions per second.
        self._step_times_ms: deque[float] = deque(maxlen=3000)
        self._mod_times_ms: deque[float] = deque(maxlen=3000)
        self._episode_ended = False
        self._hero_lock_turns: int = 0
        self._ttc_alert_turns: int = 0
        self._restarts: int = 0
        self._gameplay_ocr_frame = -100
        self._gameplay_observed_frame: int | None = None
        self._gameplay_scene_start = 0
        self._terminal_witness: tuple[int, str, float, float] | None = None
        self.skill_cards = None
        if enable_skill_cards:
            if __package__:
                from .game_compiler.skill_cards import SkillCardStore
            else:
                from game_compiler.skill_cards import SkillCardStore
            self.skill_cards = SkillCardStore(mode=skill_card_mode, capacity=skill_card_capacity)
            self.skill_cards.begin_episode()
        self._compiler = None
        if mode != "rule":
            if __package__:
                from .game_compiler.controller import CompilerController
            else:
                from game_compiler.controller import CompilerController
            self._compiler = CompilerController(compiler_backend, compiler_route, skill_cards=self.skill_cards,
                                                shadow=mode == "shadow")

    def _reset_episode(self, *, reset_ledger: bool = True) -> None:
        if reset_ledger:
            self.ledger.reset_game()
        self.mod.reset()
        self.bootstrap.reset(preserve_reentry_count=False)
        self.dynamics = DynamicsIdentifier()
        self.ocr.reset_generation()
        self._turn = 0
        self._last_state = None
        self._bootstrap_done_frame = None
        self._bootstrap_done_elapsed_s = None
        self._bootstrap_actions.clear()
        self._step_times_ms.clear()
        self._mod_times_ms.clear()
        self._hero_lock_turns = 0
        self._ttc_alert_turns = 0
        self._restarts = 0
        self._gameplay_ocr_frame = -100
        self._gameplay_observed_frame = None
        self._gameplay_scene_start = 0
        self._terminal_witness = None
        self._episode_ended = False
        if self._compiler is not None:
            self._compiler.reset_episode()
        if self.skill_cards is not None:
            self.skill_cards.begin_episode()

    def close(self) -> None:
        try:
            if self._compiler is not None:
                self._compiler.close()
        finally:
            self.ocr.close()

    def _record_bootstrap_skill(self, candidate: Any, controls: str, frame: int) -> None:
        if candidate is None or candidate.tool != "click" or not self.bootstrap.handoff_trace:
            return
        result = self.bootstrap.handoff_trace[-1]
        applied = result.get("applied_frame")
        if result["state"] != "CONFIRMED" or type(applied) is not int or applied >= frame:
            return
        if __package__:
            from .game_compiler.frame_view import _controls
            from .game_compiler.skill_cards import SkillOutcome, mechanism_signature
        else:
            from game_compiler.frame_view import _controls
            from game_compiler.skill_cards import SkillOutcome, mechanism_signature

        capabilities, _ = _controls(controls)
        facts = {"target_visible": "TRUE"} if candidate.source.startswith("ocr_") else {}
        signature = mechanism_signature(capabilities | {"mouse"}, controls, facts,
                                        multi_step_menu=bool(self.bootstrap._dialogue_steps))
        self.skill_cards.record(SkillOutcome(signature, "activate_target", effect_observed=True))

    def _safe_action(self, tool: str, params: dict[str, Any], width: int, height: int, meta: dict[str, Any]) -> Any:
        from gga.protocol import Action, validate

        try:
            clean = validate(tool, params, width, height)
            return Action(tool, clean, meta)
        except Exception as exc:
            return Action("skip", {}, {**meta, "validated_fallback": str(exc)[:80]})

    def _gameplay_fallback_action(self, obs: Any, st: VirtualModState, controls: str, w: int, h: int) -> tuple[str, dict[str, Any], str]:
        """Lightweight P0 coded-probe + TTC dodge fallback policy (zero VLM)."""
        move_keys = _infer_move_keys(controls)
        if not move_keys:
            return ("skip", {}, "movement_controls_unknown")
        # 1. Immediate TTC perpendicular dodge if Hero & TTC alert are present
        if st.hero_id is not None and st.ttc_alerts:
            eid, ttc_s, ix, iy = st.ttc_alerts[0]
            hero = next((e for e in st.entities if e.eid == st.hero_id), None)
            if hero is not None and ttc_s <= 0.45:
                dx = ix - hero.x
                dy = iy - hero.y
                # Escape away from projected impact
                escape_key = move_keys[2] if dx > 0 else move_keys[0]
                if abs(dx) < abs(dy) * 0.5:
                    escape_key = move_keys[3] if dy > 0 else move_keys[1]
                return (
                    "sequence",
                    {"steps": [{"keys": [escape_key], "duration_frames": 3}, {"keys": [], "duration_frames": 0}]},
                    f"p0_ttc_dodge:{escape_key}",
                )

        # 2. Balanced coded control probing (+X, empty, -X, empty, +Y, empty, -Y, empty)
        #    for clean lagged hero/camera/dynamics identification without pinning keys!
        phase = self._turn % 8
        if phase == 0:
            k = move_keys[0]
            return ("sequence", {"steps": [{"keys": [k], "duration_frames": 4}, {"keys": [], "duration_frames": 0}]}, f"coded_probe:{k}")
        if phase == 2:
            k = move_keys[2] if len(move_keys) > 2 else move_keys[0]
            return ("sequence", {"steps": [{"keys": [k], "duration_frames": 4}, {"keys": [], "duration_frames": 0}]}, f"coded_probe:{k}")
        if phase == 4:
            k = move_keys[1] if len(move_keys) > 1 else move_keys[0]
            return ("sequence", {"steps": [{"keys": [k], "duration_frames": 4}, {"keys": [], "duration_frames": 0}]}, f"coded_probe:{k}")
        if phase == 6:
            k = move_keys[3] if len(move_keys) > 3 else move_keys[0]
            return ("sequence", {"steps": [{"keys": [k], "duration_frames": 4}, {"keys": [], "duration_frames": 0}]}, f"coded_probe:{k}")
        return ("skip", {}, "coded_probe_quiet")

    def _terminal_screen(self, result: Any, cadence: int) -> bool:
        """Require a terminal heading plus a retry affordance or repeated strong heading."""
        if result is None:
            return False
        source = result.stamp.source_frame
        labels = [(re.sub(r"\s+", " ", box.text.casefold().strip(" \t!.:")), box)
                  for box in result.boxes[:48] if box.conf >= .79 and .12 <= box.cx <= .88
                  and .12 <= box.cy <= .88]
        retry = [(text, box) for text, box in labels if _RETRY_LABEL.fullmatch(text)]
        headings = [(text, box) for text, box in labels if _END_HEADING.fullmatch(text)
                    and (TERMINAL_UI.search(text) or text.startswith(("you ", "final ", "results")))]
        if not headings:
            if self._terminal_witness is not None and source > self._terminal_witness[0]:
                self._terminal_witness = None
            return False
        text, box = max(headings, key=lambda candidate: candidate[1].conf)
        if any(other.cy >= box.cy and abs(box.cx - other.cx) <= .30 for _, other in retry):
            return True
        previous = self._terminal_witness
        self._terminal_witness = source, text, box.cx, box.cy
        return (previous is not None and _STRONG_END.fullmatch(text) is not None and box.conf >= .90
                and 0 < source - previous[0] <= 4 * cadence and text == previous[1]
                and abs(box.cx - previous[2]) <= .04 and abs(box.cy - previous[3]) <= .04)

    def _poll_gameplay_ocr(self, obs: Any, state: VirtualModState, frame: int, epoch: int, cadence: int) -> Any:
        previous = self._gameplay_observed_frame
        if state.scene_cut or previous is None:
            self._gameplay_scene_start = frame
            self._terminal_witness = None
        menu_epoch = self.bootstrap.menu_generation
        result = self.ocr.poll_stamped(epoch, menu_epoch, min_frame=max(self._gameplay_scene_start, frame - 2 * cadence))
        if result is not None and result.stamp.source_frame > frame:
            result = None
        stride = 2 * cadence if self._compiler is not None or self._terminal_witness is not None else 3 * cadence
        self._gameplay_observed_frame = frame
        continuous = previous is not None and 0 < frame - previous <= 2 * cadence
        if (state.scene_cut or continuous) and frame - self._gameplay_ocr_frame >= stride:
            self.ocr.offer(OCRStamp(epoch, menu_epoch, frame), obs.image, reduced=2)
            self._gameplay_ocr_frame = frame
        return result

    def step(self, obs: Any, tools: list[Any]) -> Any:
        t0 = time.perf_counter()
        info = obs.info or {}
        w = int(info.get("width", 1280) or 1280)
        h = int(info.get("height", 720) or 720)
        controls = str(info.get("controls", ""))
        cadence = max(1, int(info.get("grid_frames", 4) or 4))
        terminal = info.get("remaining_s") == 0.0
        if self._episode_ended and not terminal:
            self._reset_episode()
        ledger_meta = self.ledger.on_observation(obs)
        if ledger_meta["new_game"]:
            self._reset_episode(reset_ledger=False)
        if terminal:
            self.ledger.finish_episode()
            if not self._episode_ended:
                self._episode_ended = True
                self.ocr.reset_generation()
                if self._compiler is not None:
                    self._compiler.finish_episode()
            return self._safe_action("skip", {}, w, h, {"reason": "episode_terminal"})
        if ledger_meta["reloaded"]:
            self._restarts += 1
            self.bootstrap.trigger_reentry()
            self.ocr.reset_generation()
            self.dynamics = DynamicsIdentifier()
            self._bootstrap_done_frame = None
            self._bootstrap_done_elapsed_s = None
            self._gameplay_ocr_frame = -100
            self._gameplay_observed_frame = None
            self._gameplay_scene_start = ledger_meta["frame"]
            self._terminal_witness = None

        # 2. Authoritative ActionLedger commit + 20Hz/10Hz NeuralVirtualMod perception
        st = self.mod.update(obs, ledger=self.ledger)
        self._last_state = st
        self._mod_times_ms.append(st.process_ms)
        if st.hero_id is not None:
            self._hero_lock_turns += 1
        if st.ttc_alerts:
            self._ttc_alert_turns += 1

        # 3. UI Bootstrap (non-blocking stamped offline OCR — zero JPEG decode on P0 thread!)
        curr_frame = ledger_meta["frame"]
        episode_epoch = ledger_meta["episode_epoch"]
        self.bootstrap.note_receipt(curr_frame, cadence, receipt=ledger_meta["receipt"])
        boot_cmd = None
        ocr_res = None
        terminal_ocr = None
        duplicate = ledger_meta["duplicate_frame"]
        if not duplicate and not self.bootstrap.active and st.picture_frame == curr_frame:
            ocr_res = self._poll_gameplay_ocr(obs, st, curr_frame, episode_epoch, cadence)
            if self._terminal_screen(ocr_res, cadence):
                terminal_ocr = ocr_res
                self.bootstrap.trigger_reentry()
                self._restarts += 1
                self.ocr.reset_generation()
                self._gameplay_scene_start = curr_frame
                self._gameplay_observed_frame = None
                self._terminal_witness = None
                self.dynamics = DynamicsIdentifier()
        if not duplicate and self.bootstrap.active and self.mod.last_small_bgr is not None and st.picture_frame == curr_frame:
            menu_ep = self.bootstrap.menu_generation
            ocr_age_grids = 3 if self.bootstrap._awaiting_verification else 2
            min_f = max(self.bootstrap.ocr_min_frame, curr_frame - ocr_age_grids * cadence)
            ocr_res = terminal_ocr or self.ocr.poll_stamped(episode_epoch, menu_ep, min_frame=min_f)
            ocr_boxes = list(ocr_res.boxes) if ocr_res is not None else []
            ocr_fresh = ocr_res is not None
            ocr_src_frame = ocr_res.stamp.source_frame if ocr_res is not None else None
            ocr_stale = (ocr_res is None) or (curr_frame - ocr_res.stamp.source_frame >= cadence)

            if self.sync_ocr_on_menu and terminal_ocr is None:
                if ocr_stale or st.scene_cut or self.bootstrap._awaiting_verification:
                    full_bgr = decode_jpeg_bgr(obs.image, reduced=1)
                    ocr_boxes = self.ocr.detect_sync(full_bgr)
                    ocr_fresh = True
                    ocr_src_frame = curr_frame

            card_candidate = self.bootstrap._pending_candidate if self.skill_cards is not None else None
            boot_cmd = self.bootstrap.step(
                self.mod.last_small_bgr,
                controls,
                w,
                h,
                st.motion_ratio,
                st.scene_cut,
                float(obs.elapsed_s),
                ocr_boxes=ocr_boxes,
                frame=curr_frame,
                ocr_fresh=ocr_fresh,
                ocr_source_frame=ocr_src_frame,
                cadence=cadence,
            )
            if card_candidate is not None and not self.bootstrap.active and not self.bootstrap.bootstrap_uncertain:
                self._record_bootstrap_skill(card_candidate, controls, curr_frame)
            if (
                self.bootstrap.active and not self.sync_ocr_on_menu
                and (ocr_stale or st.scene_cut or menu_ep != self.bootstrap.menu_generation)
                and curr_frame >= self.bootstrap.ocr_min_frame
            ):
                new_stamp = OCRStamp(
                    episode_epoch=episode_epoch,
                    menu_epoch=self.bootstrap.menu_generation,
                    source_frame=curr_frame,
                )
                self.ocr.offer(new_stamp, obs.image, reduced=1, roi=self.bootstrap.menu_ocr_roi(controls))

        if not self.bootstrap.active and self._bootstrap_done_frame is None:
            self._bootstrap_done_frame = curr_frame
            self._bootstrap_done_elapsed_s = round(float(obs.elapsed_s), 2)

        if duplicate:
            tool_name, params, reason = ("skip", {}, "duplicate_observation")
        elif boot_cmd is not None:
            tool_name, params, reason = boot_cmd
            if len(self._bootstrap_actions) < 12:
                self._bootstrap_actions.append(reason)
        elif self.bootstrap.active:
            tool_name, params, reason = ("skip", {}, "bootstrap_wait_fresh_picture")
        elif self.bootstrap.bootstrap_uncertain:
            # UNCERTAIN handoff NEVER gains continuous directional probing authority!
            tool_name, params, reason = ("skip", {}, "uncertain_observe_only")
        elif st.picture_frame != curr_frame:
            tool_name, params, reason = ("skip", {}, "gameplay_wait_fresh_picture")
        else:
            tool_name, params, reason = self._gameplay_fallback_action(obs, st, controls, w, h)

        compiler_proposal = None
        if self._compiler is not None and not duplicate:
            compiler_proposal = self._compiler.tick(
                obs, self.ledger, st, ocr_res, self.bootstrap, self.mod.last_small_bgr,
                can_control=(
                    boot_cmd is None and not self.bootstrap.active and not self.bootstrap.bootstrap_uncertain
                    and st.picture_frame == curr_frame
                ),
                track_frames=self.mod.recent_track_frames(curr_frame - 8 * cadence),
            )
            if self.mode == "compiler" and compiler_proposal is not None and boot_cmd is None:
                tool_name, params, reason = (compiler_proposal.tool, compiler_proposal.action_params(),
                                             compiler_proposal.evidence)

        # Protocol-validate BEFORE recording ledger intent so refused/fallback actions are recorded truthfully!
        action = self._safe_action(
            tool_name,
            params,
            w,
            h,
            {
                "reason": reason,
                "mode": st.perception_mode,
                "hero_id": st.hero_id,
                "boot_active": self.bootstrap.active,
                "boot_uncertain": self.bootstrap.bootstrap_uncertain,
                "picture_frame": st.picture_frame,
                "applied_bootstrap_frame": self.bootstrap._action_applied_frame,
            },
        )
        if not duplicate:
            self.ledger.record_intent(action.tool, action.params, source_frame=curr_frame, decision_id=self._turn)
            if compiler_proposal is not None:
                self._compiler.record_action(compiler_proposal, action, self._turn, shadow=self.mode == "shadow")
        step_ms = (time.perf_counter() - t0) * 1000.0
        action.meta["step_ms"] = round(step_ms, 2)
        self._step_times_ms.append(step_ms)
        self._turn += 1
        return action

    def telemetry_summary(self) -> dict[str, Any]:
        import numpy as np

        st = self._last_state
        summary = {
            "turns": self._turn,
            "bootstrap_active": self.bootstrap.active,
            "bootstrap_uncertain": self.bootstrap.bootstrap_uncertain,
            "bootstrap_done_frame": self._bootstrap_done_frame,
            "bootstrap_done_elapsed_s": self._bootstrap_done_elapsed_s,
            "bootstrap_attempts": self.bootstrap.attempt_idx,
            "bootstrap_actions": list(self._bootstrap_actions),
            "ocr_backend": self.ocr.backend_name,
            "p50_step_ms": round(float(np.percentile(self._step_times_ms, 50)) if self._step_times_ms else 0.0, 2),
            "p95_step_ms": round(float(np.percentile(self._step_times_ms, 95)) if self._step_times_ms else 0.0, 2),
            "p99_step_ms": round(float(np.percentile(self._step_times_ms, 99)) if self._step_times_ms else 0.0, 2),
            "p50_mod_ms": round(float(np.percentile(self._mod_times_ms, 50)) if self._mod_times_ms else 0.0, 2),
            "hero_lock_turns": self._hero_lock_turns,
            "ttc_alert_turns": self._ttc_alert_turns,
            "restarts": self._restarts,
            "grid_hits": self.ledger.grid_hits,
            "grid_misses": self.ledger.grid_misses,
            "receipt_hits": self.ledger.receipt_hits,
            "receipt_misses": self.ledger.receipt_misses,
            "receipt_mismatch_count": self.ledger.receipt_mismatch_count,
            "no_receipt_turns": self.ledger.no_receipt_turns,
            "duplicate_frame_turns": self.ledger.duplicate_frame_turns,
            "obs_skipped_grids": self.ledger.obs_skipped_grids,
            "refused_count": self.ledger.refused_count,
            "dropped_count": self.ledger.dropped_count,
            "replaced_count": self.ledger.replaced_count,
            "handoff_trace": list(self.bootstrap.handoff_trace),
            "last_mode": st.perception_mode if st else None,
        }
        if self._compiler is not None:
            summary["compiler_stats"] = self._compiler.stats()
        if self.skill_cards is not None:
            summary["skill_cards"] = self.skill_cards.stats()
        return summary
