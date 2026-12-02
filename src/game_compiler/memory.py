"""双层游戏记忆隔离与 10 分钟 bestScore 元策略管理（纯标准库 + NumPy）。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, MutableMapping

import numpy as np

ScoreMode = Literal["unknown", "continuous", "terminal_only", "cumulative"]

_DEFAULT_ACTIVE_POLICY: dict[str, Any] = {
    "spec": "ggc_policy_v2",
    "sticky": True,
}


def _empty_verified_controls() -> dict[str, dict[str, Any]]:
    return {}


@dataclass
class RunMemory:
    """单次生命 / 单次 run 级瞬态状态。"""

    run_index: int = 0
    start_frame: int = 0
    elapsed_s: float = 0.0
    current_score: float = 0.0
    visited_grid_hashes: frozenset[int] = field(default_factory=frozenset)
    failed_ui_targets: tuple[str, ...] = field(default_factory=tuple)
    active_modal_transaction: bool = False
    current_slope: float = 0.0
    baseline_score_on_restart: float | None = None
    score_visible_in_play: bool = False
    death_reset_observed: bool = False
    score_monotonic: bool = True
    terminal_score_only: bool = False


def _fresh_run_memory(run_index: int = 0, start_frame: int = 0) -> RunMemory:
    return RunMemory(
        run_index=run_index,
        start_frame=start_frame,
    )


@dataclass
class GameMemory:
    """单款游戏级记忆：局内重开保留，跨游戏切换整块清空。"""

    game_epoch: int = 0
    verified_controls: dict[str, dict[str, Any]] = field(default_factory=_empty_verified_controls)
    ego_template: dict[str, Any] | None = None
    threat_templates: list[dict[str, Any]] = field(default_factory=list)
    reward_templates: list[dict[str, Any]] = field(default_factory=list)
    affordance_roi: dict[str, tuple[float, float, int, int]] = field(default_factory=dict)
    model_class: str = "unknown"
    model_class_confidence: float = 0.0
    option_bandit: dict[str, float] = field(default_factory=lambda: {"alpha": 1.0, "beta": 1.0, "gamma": 0.99})
    active_policy: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(_DEFAULT_ACTIVE_POLICY))
    best_score_observed: float = 0.0
    best_slope_observed: float = 0.0
    completed_runs: int = 0
    score_mode: ScoreMode = "unknown"
    run: RunMemory = field(default_factory=_fresh_run_memory)

    def _clear_game_fields(self) -> None:
        self.verified_controls = _empty_verified_controls()
        self.ego_template = None
        self.threat_templates = []
        self.reward_templates = []
        self.affordance_roi = {}
        self.model_class = "unknown"
        self.model_class_confidence = 0.0
        self.option_bandit = {"alpha": 1.0, "beta": 1.0, "gamma": 0.99}
        self.active_policy = copy.deepcopy(_DEFAULT_ACTIVE_POLICY)
        self.best_score_observed = 0.0
        self.best_slope_observed = 0.0
        self.completed_runs = 0
        self.score_mode = "unknown"
        self.run = _fresh_run_memory()

    def on_new_game(self, new_game_epoch: int) -> None:
        """跨游戏切换：彻底清空，防止泄漏。"""
        self._clear_game_fields()
        self.game_epoch = new_game_epoch

    def on_restart(self, frame: int) -> None:
        """局内重开：仅重置 RunMemory，保留 GameMemory。"""
        next_index = self.run.run_index + 1
        self.run = _fresh_run_memory(run_index=next_index, start_frame=frame)
        for role, spec in self.verified_controls.items():
            spec = dict(spec)
            spec["needs_quick_recheck"] = True
            self.verified_controls[role] = spec

    def invalidate_control(self, action_role: str, *, scene_cut: bool = False, contradicted: bool = False) -> None:
        if action_role in self.verified_controls:
            entry = dict(self.verified_controls[action_role])
            if contradicted or scene_cut:
                del self.verified_controls[action_role]
            else:
                entry["contradicted"] = True
                self.verified_controls[action_role] = entry

    def record_best_run(self, score: float, slope: float) -> None:
        if score > self.best_score_observed:
            self.best_score_observed = score
        if slope > self.best_slope_observed:
            self.best_slope_observed = slope
        self.completed_runs += 1


class BestScoreRunManager:
    """通用 10 分钟 bestScore 重开决策（零游戏名硬编码）。"""

    def infer_score_mode(
        self,
        game_mem: GameMemory,
        *,
        restart_baseline_drop: bool,
        in_play_score_visible: bool,
        terminal_only_score: bool,
        monotonic_no_death: bool,
    ) -> ScoreMode:
        if monotonic_no_death and not game_mem.run.death_reset_observed:
            mode: ScoreMode = "cumulative"
        elif terminal_only_score or game_mem.run.terminal_score_only:
            mode = "terminal_only"
        elif restart_baseline_drop and in_play_score_visible:
            mode = "continuous"
        else:
            mode = game_mem.score_mode if game_mem.score_mode != "unknown" else "unknown"
        game_mem.score_mode = mode
        return mode

    def update_score_mode_from_hud(
        self,
        game_mem: GameMemory,
        run_mem: RunMemory,
        *,
        hud_score: float | None,
        frame: int,
        is_terminal_screen: bool,
    ) -> None:
        """从 HUD 观测推断 score_mode（可跨帧累积信号）。"""
        if hud_score is not None and not is_terminal_screen:
            run_mem.score_visible_in_play = True
        if is_terminal_screen and hud_score is not None:
            run_mem.terminal_score_only = True

        restart_drop = (
            run_mem.baseline_score_on_restart is not None
            and hud_score is not None
            and hud_score <= run_mem.baseline_score_on_restart + 1e-6
            and frame > run_mem.start_frame + 5
        )
        monotonic = run_mem.score_monotonic and not run_mem.death_reset_observed
        self.infer_score_mode(
            game_mem,
            restart_baseline_drop=restart_drop,
            in_play_score_visible=run_mem.score_visible_in_play,
            terminal_only_score=run_mem.terminal_score_only,
            monotonic_no_death=monotonic,
        )

    def should_active_restart(
        self,
        game_mem: GameMemory,
        run_mem: RunMemory,
        *,
        time_left_s: float,
    ) -> tuple[bool, str]:
        if run_mem.active_modal_transaction:
            return False, "modal_active"
        mode = game_mem.score_mode
        if mode == "cumulative":
            return False, "cumulative_no_restart"
        if mode == "terminal_only":
            return False, "terminal_only_no_restart"
        if mode != "continuous":
            return False, f"score_mode_{mode}"

        if game_mem.completed_runs < 1:
            return False, "no_completed_runs"
        if run_mem.elapsed_s <= 20.0:
            return False, "elapsed_too_short"
        if time_left_s <= 45.0:
            return False, "time_left_insufficient"
        if run_mem.current_score > game_mem.best_score_observed:
            return False, "beating_best"
        best_slope = max(game_mem.best_slope_observed, 1e-9)
        if run_mem.current_slope >= 0.5 * best_slope:
            return False, "slope_acceptable"
        return True, "low_slope_restart"

    def should_terminal_retry(self, game_mem: GameMemory, *, time_left_s: float) -> bool:
        _ = game_mem
        return time_left_s > 30.0