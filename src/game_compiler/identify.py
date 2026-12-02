"""前 60 秒在线因果辨识决策树（20 FPS，纯 CPU）。"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

try:
    from .memory import GameMemory
except ImportError:
    from memory import GameMemory

FPS = 20
PROBE_FRAMES = 4
SILENCE_FRAMES = 4

Phase = Literal["ego_probe", "reward_grid", "threat_kinematic", "affordance_classify", "done"]


def _frame_to_s(frame: int) -> float:
    return frame / FPS


def _quantize_step(magnitudes: list[float], tol: float = 0.15) -> float | None:
    if len(magnitudes) < 3:
        return None
    arr = np.asarray(magnitudes, dtype=np.float64)
    if arr.size == 0:
        return None
    rounded = np.round(arr / (np.median(arr) * tol + 1e-6)) * (np.median(arr) * tol + 1e-6)
    bins = Counter(float(x) for x in rounded if x > 1e-6)
    if not bins:
        return None
    dominant = bins.most_common(1)[0][1]
    if dominant >= max(2, len(magnitudes) // 3):
        return float(np.median(arr))
    return None


@dataclass
class ProbeObservation:
    """单帧观测： ego 位移、HUD 分数、实体消失、按键等。"""

    frame: int
    ego_dx: float = 0.0
    ego_dy: float = 0.0
    hud_score: float | None = None
    entity_vanished: bool = False
    entity_color: tuple[int, int, int] | None = None
    entity_area: float = 0.0
    grid_displacement: float | None = None
    hazard_imminent: bool = False
    threat_near: bool = False
    life_lost: bool = False
    jump_short_dy: float | None = None
    jump_long_dy: float | None = None
    static_ui_rects: list[tuple[str, int, int, int, int]] = field(default_factory=list)
    click_delta_score: float | None = None


@dataclass
class OnlineCausalIdentifier:
    """按真实游戏时间推进的 60 秒辨识器。"""

    frame: int = 0
    _probe_keys_tried: list[str] = field(default_factory=list)
    _baseline_ego: list[tuple[float, float]] = field(default_factory=list)
    _probe_ego: list[tuple[float, float, str]] = field(default_factory=list)
    _probe_phase: str = "silence"
    _probe_remaining: int = 0
    _current_probe_key: str | None = None
    _grid_steps: list[float] = field(default_factory=list)
    _kinematic_jump_delta: float | None = None
    _incremental_roi_hits: int = 0
    _turn_based_signals: int = 0
    _grid_classified: bool = False
    _kinematic_classified: bool = False

    def phase(self) -> Phase:
        t = _frame_to_s(self.frame)
        if t < 5:
            return "ego_probe"
        if t < 20:
            return "reward_grid"
        if t < 40:
            return "threat_kinematic"
        if t < 60:
            return "affordance_classify"
        return "done"

    def observe(self, game_mem: GameMemory, obs: ProbeObservation) -> None:
        self.frame = max(self.frame, obs.frame)
        phase = self.phase()

        if phase == "reward_grid":
            if obs.entity_vanished and obs.hud_score is not None:
                prev = game_mem.run.current_score
                if obs.hud_score > prev + 1e-6:
                    tpl = {
                        "color": obs.entity_color,
                        "area": obs.entity_area,
                        "registered_frame": obs.frame,
                    }
                    game_mem.reward_templates.append(tpl)
            if obs.grid_displacement is not None:
                self._grid_steps.append(obs.grid_displacement)

        if phase == "threat_kinematic":
            if obs.threat_near or obs.life_lost:
                game_mem.threat_templates.append(
                    {"frame": obs.frame, "life_lost": obs.life_lost, "near": obs.threat_near}
                )
            if obs.jump_short_dy is not None and obs.jump_long_dy is not None:
                self._kinematic_jump_delta = obs.jump_long_dy - obs.jump_short_dy

        if phase == "affordance_classify":
            for anchor_id, x, y, w, h in obs.static_ui_rects:
                cost = 1.0
                delta = obs.click_delta_score or 0.0
                samples, last_f = 1, obs.frame
                if anchor_id in game_mem.affordance_roi:
                    old = game_mem.affordance_roi[anchor_id]
                    cost = old[0]
                    delta = old[1] + delta
                    samples = old[2] + 1
                    last_f = obs.frame
                game_mem.affordance_roi[anchor_id] = (cost, delta, samples, last_f)
                if delta > 0:
                    self._incremental_roi_hits += 1
                else:
                    self._turn_based_signals += 1

        if obs.hud_score is not None:
            game_mem.run.current_score = obs.hud_score

    def integrate_probe_sample(
        self,
        game_mem: GameMemory,
        key: str,
        ego_dx: float,
        ego_dy: float,
        *,
        confidence: float,
        verified_frame: int,
    ) -> None:
        """4 帧探针结束后写入 verified_controls。"""
        mag = math.hypot(ego_dx, ego_dy)
        if mag < 1e-6:
            return
        role = self._infer_role(ego_dx, ego_dy)
        game_mem.verified_controls[role] = {
            "key": key,
            "dx": ego_dx / mag,
            "dy": ego_dy / mag,
            "confidence": confidence,
            "verified_frame": verified_frame,
            "contradicted": False,
            "needs_quick_recheck": False,
        }
        if game_mem.ego_template is None:
            game_mem.ego_template = {"role": role, "frame": verified_frame}

    @staticmethod
    def _infer_role(dx: float, dy: float) -> str:
        if abs(dx) >= abs(dy):
            return "move_right" if dx > 0 else "move_left"
        return "move_down" if dy > 0 else "move_up"

    def apply_four_frame_probe(
        self,
        game_mem: GameMemory,
        key: str,
        silence_deltas: list[tuple[float, float]],
        press_deltas: list[tuple[float, float]],
        verified_frame: int,
    ) -> bool:
        """4 帧静默基线 + 4 帧按键差分。"""
        if len(silence_deltas) < PROBE_FRAMES or len(press_deltas) < PROBE_FRAMES:
            return False
        base = np.mean(silence_deltas, axis=0)
        press = np.mean(press_deltas, axis=0)
        effect = press - base
        mag = float(np.linalg.norm(effect))
        if mag < 2.0:
            return False
        self.integrate_probe_sample(
            game_mem, key, float(effect[0]), float(effect[1]), confidence=min(1.0, mag / 10.0), verified_frame=verified_frame
        )
        return True

    def finalize_grid_evidence(self, game_mem: GameMemory) -> bool:
        step = _quantize_step(self._grid_steps)
        if step is not None:
            self._grid_classified = True
            game_mem.model_class = "grid"
            game_mem.model_class_confidence = 0.85
            return True
        return False

    def finalize_kinematic(self, game_mem: GameMemory) -> bool:
        if self._kinematic_jump_delta is not None and self._kinematic_jump_delta > 2.0:
            self._kinematic_classified = True
            if game_mem.model_class == "unknown":
                game_mem.model_class = "kinematic"
                game_mem.model_class_confidence = 0.8
            return True
        return False

    def classify_model_class(self, game_mem: GameMemory, *, modal_open: bool) -> str:
        if modal_open:
            game_mem.model_class = "ui_stack"
            game_mem.model_class_confidence = 1.0
            return "ui_stack"
        if self._grid_classified or _quantize_step(self._grid_steps) is not None:
            game_mem.model_class = "grid"
            game_mem.model_class_confidence = max(game_mem.model_class_confidence, 0.85)
            return "grid"
        if self._kinematic_classified or (
            self._kinematic_jump_delta is not None and self._kinematic_jump_delta > 2.0
        ):
            game_mem.model_class = "kinematic"
            game_mem.model_class_confidence = max(game_mem.model_class_confidence, 0.75)
            return "kinematic"
        if self._incremental_roi_hits >= 1:
            game_mem.model_class = "incremental"
            game_mem.model_class_confidence = 0.7
            return "incremental"
        if self._turn_based_signals >= 1 and self._incremental_roi_hits == 0:
            game_mem.model_class = "turn_based"
            game_mem.model_class_confidence = 0.65
            return "turn_based"
        game_mem.model_class = "constant_velocity"
        game_mem.model_class_confidence = 0.5
        return "constant_velocity"

    def next_probe_action(
        self,
        game_mem: GameMemory,
        *,
        hazard_imminent: bool,
        candidate_keys: list[str] | None = None,
    ) -> dict[str, Any]:
        if hazard_imminent:
            return {"type": "yield", "reason": "hazard_imminent"}
        phase = self.phase()
        keys = candidate_keys or ["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown", "Space", "KeyW"]

        if phase == "ego_probe":
            for k in keys:
                if k not in self._probe_keys_tried:
                    self._current_probe_key = k
                    return {
                        "type": "sequence",
                        "key": k,
                        "frames": PROBE_FRAMES,
                        "release_after": True,
                        "silence_baseline_frames": SILENCE_FRAMES,
                    }
            return {"type": "idle", "reason": "ego_probe_complete"}

        if phase == "affordance_classify" and game_mem.affordance_roi:
            anchor = next(iter(game_mem.affordance_roi.keys()))
            return {"type": "click", "anchor_id": anchor}

        if phase == "reward_grid":
            return {"type": "sequence", "key": keys[0], "frames": 1, "release_after": True}

        return {"type": "idle", "reason": f"phase_{phase}"}