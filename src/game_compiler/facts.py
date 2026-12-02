"""Production and compatibility status for each frozen ggc_dsl_v1 wire fact."""
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal


@dataclass(frozen=True)
class FactDefinition:
    wire_key: str
    producer: str | None
    ttl_frames: int
    status: Literal["active", "abort_only", "reserved"]
    consumers: tuple[str, ...]


def _fact(key, producer, ttl, status, *consumers):
    return FactDefinition(key, producer, ttl, status, consumers)


FACT_REGISTRY = MappingProxyType({item.wire_key: item for item in (
    _fact("gameplay_confirmed", "FrameViewBuilder", 0, "active", "SkillExecutor", "MacroRuntime", "UUBRRouter"),
    _fact("hazard_imminent", "FrameViewBuilder", 0, "active", "SkillExecutor", "MacroRuntime", "UUBRRouter"),
    _fact("plan_failed", "FrameViewBuilder", 0, "active", "UUBRRouter"),
    _fact("target_resolved", None, 0, "reserved", "MacroRuntime"),
    _fact("target_visible", "FrameViewBuilder", 0, "active", "SkillExecutor", "HeuristicCompilerBackend"),
    _fact("scene_changed", "FrameViewBuilder", 0, "abort_only", "MacroRuntime"),
    _fact("running_program_safe", "FrameViewBuilder", 0, "active", "SkillExecutor", "MacroRuntime"),
    _fact("hero_locked", "FrameViewBuilder", 0, "active", "SkillExecutor"),
    _fact("bought", None, 0, "reserved", "MacroRuntime"),
    _fact("done", None, 0, "reserved", "MacroRuntime"),
    _fact("animation_active", "FrameViewBuilder", 0, "active", "SkillExecutor", "HeuristicCompilerBackend"),
    _fact("on_ground", "OnlineEvidenceExtractor", 0, "active", "SkillExecutor"),
    _fact("lane_aligned", None, 0, "reserved", "MacroRuntime"),
    _fact("landed", None, 0, "reserved", "MacroRuntime"),
    _fact("phase_window_ready", "OnlineEvidenceExtractor", 0, "active", "HeuristicCompilerBackend"),
    _fact("phase_hit", None, 0, "reserved", "MacroRuntime"),
    _fact("tooltip_visible", None, 0, "reserved", "MacroRuntime"),
    _fact("highlight_visible", None, 0, "reserved", "MacroRuntime"),
    _fact("content_changed", None, 0, "reserved", "MacroRuntime"),
    _fact("input_effect_seen", "OnlineEvidenceExtractor", 0, "active", "MacroRuntime"),
)})
