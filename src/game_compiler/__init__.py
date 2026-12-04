"""CHIMERA: GAME COMPILER (GGC) — constrained DSL, guarded macro runtime, shared skills, and UUBR."""
from .contracts import (
    ActionProposal,
    CompileRequest,
    FrameStamp,
    FrameView,
    TargetHandle,
    TriState,
    VerifiedPlan,
)
from importlib import import_module

# Evidence and program contracts are CPU-only and do not need image decoding.
# Resolve the existing public API lazily so importing a pure contract does not
# import OpenCV, a model backend or the production controller as a side effect.
_MODULE_EXPORTS = {
    "compiler": ("AsyncCompilerWorker", "CompileResult", "CompilerBackend", "FrameViewBuilder",
                 "HeuristicCompilerBackend", "ReplayCompilerBackend", "VLMCompilerBackend",
                 "select_controlled_crops"),
    "dsl": ("DSLValidationError", "parse_validate"),
    "macro": ("MacroRuntime", "MacroSpec"),
    "progress": ("ObservedEffect", "ProgressEvent", "ProgressLedger"),
    "router": ("RouteDecision", "UUBRRouter"),
    "skill_cards": ("MechanismSignature", "SkillCard", "SkillCardStore", "SkillOutcome"),
    "skills": ("SKILL_CATALOG", "SkillExecutor"),
}
_EXPORT_MODULE = {name: module for module, names in _MODULE_EXPORTS.items() for name in names}


def __getattr__(name):
    module = _EXPORT_MODULE.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value

__all__ = [
    "ActionProposal",
    "AsyncCompilerWorker",
    "CompileRequest",
    "CompileResult",
    "CompilerBackend",
    "DSLValidationError",
    "FrameStamp",
    "FrameView",
    "FrameViewBuilder",
    "HeuristicCompilerBackend",
    "MacroRuntime",
    "MacroSpec",
    "MechanismSignature",
    "ObservedEffect",
    "ProgressEvent",
    "ProgressLedger",
    "ReplayCompilerBackend",
    "RouteDecision",
    "SKILL_CATALOG",
    "SkillCard",
    "SkillCardStore",
    "SkillExecutor",
    "SkillOutcome",
    "TargetHandle",
    "TriState",
    "UUBRRouter",
    "VLMCompilerBackend",
    "VerifiedPlan",
    "parse_validate",
    "select_controlled_crops",
]
