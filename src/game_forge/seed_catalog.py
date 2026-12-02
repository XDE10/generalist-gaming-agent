"""Deterministic 20-seed mechanism coverage catalog for CHIMERA Game Forge.

These are experiment specifications, not claims that 20 complete HTML5 games
have already been generated. Each seed defines a mechanism family and controlled
randomization axes for a future renderer/simulator.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class GameSeed:
    seed_id: str
    family: str
    control: str
    dynamics: str
    objective: str
    randomize: tuple[str, ...]
    ood_holdout_group: str


SEEDS = (
    GameSeed("S01", "shooter", "keyboard_mouse", "continuous_projectile", "score_survival", ("projectile_speed","enemy_policy","weapon_cooldown","palette"), "shooter"),
    GameSeed("S02", "shooter", "keyboard", "continuous_projectile", "target_elimination", ("aim_mapping","enemy_count","background_motion"), "shooter"),
    GameSeed("S03", "dodge_survival", "keyboard", "continuous_inertial", "survival_time", ("hazard_density","collision_radius","acceleration"), "dodge"),
    GameSeed("S04", "dodge_survival", "keyboard", "continuous_velocity", "collect_and_survive", ("safe_zone_motion","pickup_value","speed"), "dodge"),
    GameSeed("S05", "racing", "keyboard", "inertial_vehicle", "time_trial", ("friction","steering_gain","track_width","camera_pan"), "racing"),
    GameSeed("S06", "racing", "keyboard", "discrete_lane", "avoid_obstacles", ("lane_count","obstacle_schedule","input_delay"), "racing"),
    GameSeed("S07", "platformer", "keyboard", "gravity_jump", "reach_exit", ("gravity","jump_impulse","platform_gap"), "platformer"),
    GameSeed("S08", "platformer", "keyboard", "variable_jump", "collect_and_exit", ("jump_hold","moving_platforms","camera_follow"), "platformer"),
    GameSeed("S09", "grid_dungeon", "keyboard", "discrete_grid", "reach_goal_with_energy", ("grid_size","wall_density","energy_cost"), "grid"),
    GameSeed("S10", "grid_dungeon", "keyboard", "turn_based_grid", "collect_key_and_exit", ("key_location","door_rules","turn_cost"), "grid"),
    GameSeed("S11", "maze", "keyboard", "continuous_or_grid", "navigation", ("maze_topology","dynamic_walls","partial_observation"), "maze"),
    GameSeed("S12", "maze", "keyboard", "discrete_grid", "escape_before_timer", ("branching_factor","dead_ends","timer"), "maze"),
    GameSeed("S13", "tower_defense", "mouse", "pointer_placement", "protect_core", ("tower_cost","enemy_wave","range"), "tower"),
    GameSeed("S14", "tower_defense", "mouse_keyboard", "pointer_and_hotkey", "survive_waves", ("hotkey_map","placement_rules","resource_income"), "tower"),
    GameSeed("S15", "rts", "mouse_keyboard", "command_latency", "objective_control", ("unit_count","selection_box","command_delay"), "rts"),
    GameSeed("S16", "physics_puzzle", "mouse_drag", "rigid_body", "activate_target", ("gravity","friction","joint_type"), "physics"),
    GameSeed("S17", "rhythm", "keyboard", "event_timing", "hit_window_score", ("tempo","offset","lane_mapping"), "rhythm"),
    GameSeed("S18", "resource_economy", "mouse_keyboard", "discrete_state_machine", "maximize_value", ("production_rate","upgrade_cost","time_limit"), "economy"),
    GameSeed("S19", "text_ui", "keyboard", "symbolic_state_machine", "solve_rule_task", ("wording","menu_depth","misleading_decoy"), "symbolic"),
    GameSeed("S20", "camera_3d_proxy", "keyboard_mouse", "camera_relative_motion", "navigate_and_interact", ("camera_rotation","zoom","parallax","depth_order"), "camera"),
)


def validate_catalog(seeds: tuple[GameSeed, ...] = SEEDS) -> None:
    if len(seeds) != 20:
        raise ValueError(f"expected exactly 20 seeds, got {len(seeds)}")
    ids = [s.seed_id for s in seeds]
    if len(set(ids)) != len(ids):
        raise ValueError("seed_id values must be unique")
    if len({s.family for s in seeds}) < 10:
        raise ValueError("catalog must cover at least 10 mechanism families")
    for seed in seeds:
        if not seed.randomize or not seed.ood_holdout_group:
            raise ValueError(f"incomplete randomization or holdout group: {seed.seed_id}")


def write_manifest(path: str | Path) -> Path:
    validate_catalog()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([asdict(s) for s in SEEDS], indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/game_forge/seed_manifest.json")
    args = parser.parse_args()
    print(write_manifest(args.out))
