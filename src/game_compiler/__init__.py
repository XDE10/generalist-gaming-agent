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
from .compiler import (
    AsyncCompilerWorker,
    CompileResult,
    CompilerBackend,
    FrameViewBuilder,
    HeuristicCompilerBackend,
    ReplayCompilerBackend,
    VLMCompilerBackend,
    select_controlled_crops,
)
from .dsl import DSLValidationError, parse_validate
from .macro import MacroRuntime, MacroSpec
from .progress import ObservedEffect, ProgressEvent, ProgressLedger
from .router import RouteDecision, UUBRRouter
from .skill_cards import MechanismSignature, SkillCard, SkillCardStore, SkillOutcome
from .skills import SKILL_CATALOG, SkillExecutor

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
