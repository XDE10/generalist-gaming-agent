"""Unified competition submission entry: ChimeraAgent implementing `Agent.step(obs, tools) -> Action`.

Used identically by:
- Official 4-game local lockstep runner (`src/local_observe.py`)
- 40-environment Game Forge OOD lockstep benchmark (`src/game_forge/runner.py`)
- Kaggle offline submission (`submission/agent.py` thin wrapper)

Maintains strict P0 <130ms responsiveness:
- Frame-accurate `ActionLedger` for zero-erasure input attribution
- 20Hz light / 10Hz heavy `NeuralVirtualMod` (with uniform 1/8 gray light frames)
- Clause-parsed + async offline OCR `UIBootstrapEngine` (OCR runs only during bootstrap)
- Shadow `DynamicsIdentifier` & protocol-validated safe fallback policy
"""
from __future__ import annotations

import math
import time
from typing import Any

try:
    from .action_ledger import ActionLedger
    from .dynamics_identifier import DynamicsIdentifier
    from .neural_virtual_mod import NeuralVirtualMod, VirtualModState, decode_jpeg_bgr
    from .ocr_helper import OfflineOCRHelper
    from .ui_bootstrap import UIBootstrapEngine
except ImportError:
    from action_ledger import ActionLedger
    from dynamics_identifier import DynamicsIdentifier
    from neural_virtual_mod import NeuralVirtualMod, VirtualModState, decode_jpeg_bgr
    from ocr_helper import OfflineOCRHelper
    from ui_bootstrap import UIBootstrapEngine


def _infer_move_keys(controls: str) -> list[str]:
    c = (controls or "").lower()
    if "wasd" in c:
        return ["d", "s", "a", "w"]
    if "arrow" in c or "left and right" in c:
        return ["ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp"]
    return ["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown"]


class ChimeraAgent:
    """Single-instance multi-game generalist agent conforming to GGA API 1.3."""

    def __init__(self, enable_ocr: bool = True, sync_ocr_on_menu: bool = False) -> None:
        self.ledger = ActionLedger()
        self.mod = NeuralVirtualMod(proc_width=320, max_entities=32)
        self.bootstrap = UIBootstrapEngine()
        self.dynamics = DynamicsIdentifier()
        self.ocr = OfflineOCRHelper(enabled=enable_ocr)
        # Pre-warm OCR in Agent.__init__() BEFORE game 1 clock starts (zero in-game init stall!)
        if enable_ocr:
            _ = self.ocr.backend_name
        self.sync_ocr_on_menu = sync_ocr_on_menu
        self._last_elapsed: float = float("inf")
        self._turn: int = 0
        self._last_state: VirtualModState | None = None
        self._bootstrap_done_frame: int | None = None
        self._bootstrap_done_elapsed_s: float | None = None
        self._bootstrap_actions: list[str] = []
        self._step_times_ms: list[float] = []
        self._mod_times_ms: list[float] = []
        self._hero_lock_turns: int = 0
        self._ttc_alert_turns: int = 0
        self._restarts: int = 0

    def _reset_episode(self) -> None:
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

    def _safe_action(self, tool: str, params: dict[str, Any], width: int, height: int, meta: dict[str, Any]) -> Any:
        from gga.protocol import Action, validate

        try:
            clean = validate(tool, params, width, height)
            return Action(tool, clean, meta)
        except Exception as exc:
            return Action("skip", {}, {**meta, "validated_fallback": str(exc)[:80]})

    def _gameplay_fallback_action(self, obs: Any, st: VirtualModState, controls: str, w: int, h: int) -> tuple[str, dict[str, Any], str]:
        """Lightweight P0 coded-probe + TTC dodge fallback policy (zero VLM)."""
        # 1. Immediate TTC perpendicular dodge if Hero & TTC alert are present
        if st.hero_id is not None and st.ttc_alerts:
            eid, ttc_s, ix, iy = st.ttc_alerts[0]
            hero = next((e for e in st.entities if e.eid == st.hero_id), None)
            if hero is not None and ttc_s <= 0.45:
                dx = ix - hero.x
                dy = iy - hero.y
                # Escape away from projected impact
                escape_key = "ArrowLeft" if dx > 0 else "ArrowRight"
                if abs(dx) < abs(dy) * 0.5:
                    escape_key = "ArrowUp" if dy > 0 else "ArrowDown"
                return (
                    "sequence",
                    {"steps": [{"keys": [escape_key], "duration_frames": 3}, {"keys": [], "duration_frames": 0}]},
                    f"p0_ttc_dodge:{escape_key}",
                )

        # 2. Balanced coded control probing (+X, empty, -X, empty, +Y, empty, -Y, empty)
        #    for clean lagged hero/camera/dynamics identification without pinning keys!
        move_keys = _infer_move_keys(controls)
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

    def step(self, obs: Any, tools: list[Any]) -> Any:
        t0 = time.perf_counter()
        info = obs.info or {}
        w = int(info.get("width", 1280) or 1280)
        h = int(info.get("height", 720) or 720)
        controls = str(info.get("controls", ""))
        last_action = dict(getattr(obs, "last_action", None) or {})

        # 1. Game boundary & reload/relaunch detection per official contract
        if obs.elapsed_s < self._last_elapsed - 1e-6 or (obs.elapsed_s == self._last_elapsed and not last_action):
            self._reset_episode()
        elif self._restarts < 3 and any(
            d.get("code") in ("reload", "relaunch") for d in last_action.get("dropped", [])
        ):
            self._restarts += 1
            self.bootstrap.trigger_reentry()
            self.ocr.reset_generation()
        self._last_elapsed = float(obs.elapsed_s)

        # 2. Authoritative ActionLedger commit + 20Hz/10Hz NeuralVirtualMod perception
        self.ledger.on_observation(obs)
        st = self.mod.update(obs, ledger=self.ledger)
        self._last_state = st
        self._mod_times_ms.append(st.process_ms)
        if st.hero_id is not None:
            self._hero_lock_turns += 1
        if st.ttc_alerts:
            self._ttc_alert_turns += 1

        # 3. UI Bootstrap (with non-blocking offline OCR only while menu active!)
        boot_cmd = None
        if self.bootstrap.active and self.mod.last_small_bgr is not None:
            ocr_gen = self.bootstrap.menu_generation * 100 + self._turn
            _, ocr_boxes = self.ocr.poll(min_generation=self.bootstrap.menu_generation * 100)
            if self.sync_ocr_on_menu:
                if (not ocr_boxes and self._turn in (0, 2, 6, 12)) or (st.scene_cut and self._turn <= 16):
                    full_bgr = decode_jpeg_bgr(obs.image, reduced=1)
                    ocr_boxes = self.ocr.detect_sync(full_bgr)
                    self.ocr._latest_boxes = ocr_boxes
                    self.ocr._latest_gen = ocr_gen
            elif not ocr_boxes or (st.scene_cut and self._turn <= 16):
                full_bgr = decode_jpeg_bgr(obs.image, reduced=2)
                self.ocr.submit_async(ocr_gen, full_bgr)

            boot_cmd = self.bootstrap.step(
                self.mod.last_small_bgr,
                controls,
                w,
                h,
                st.motion_ratio,
                st.scene_cut,
                float(obs.elapsed_s),
                ocr_boxes=ocr_boxes,
                last_action=last_action,
            )

        if not self.bootstrap.active and self._bootstrap_done_frame is None:
            self._bootstrap_done_frame = int(obs.frame or 0)
            self._bootstrap_done_elapsed_s = round(float(obs.elapsed_s), 2)

        if boot_cmd is not None:
            tool_name, params, reason = boot_cmd
            if len(self._bootstrap_actions) < 12:
                self._bootstrap_actions.append(reason)
        else:
            tool_name, params, reason = self._gameplay_fallback_action(obs, st, controls, w, h)

        self.ledger.record_intent(tool_name, params)
        step_ms = (time.perf_counter() - t0) * 1000.0
        self._step_times_ms.append(step_ms)
        self._turn += 1

        return self._safe_action(
            tool_name,
            params,
            w,
            h,
            {
                "reason": reason,
                "mode": st.perception_mode,
                "hero_id": st.hero_id,
                "step_ms": round(step_ms, 2),
                "boot_active": self.bootstrap.active,
                "boot_uncertain": self.bootstrap.bootstrap_uncertain,
            },
        )

    def telemetry_summary(self) -> dict[str, Any]:
        import numpy as np

        st = self._last_state
        return {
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
            "grid_hits": self.ledger.grid_hits,
            "grid_misses": self.ledger.grid_misses,
            "refused_count": self.ledger.refused_count,
            "dropped_count": self.ledger.dropped_count,
            "last_mode": st.perception_mode if st else None,
        }
