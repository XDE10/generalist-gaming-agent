"""CPG v3 VLM->CPG prompt engineering for single-card Blackwell 96 GB (Qwen 3.5 / Qwen 3 VL / Gemma 4).

Design notes
------------
* The output contract is unchanged (``ggc_policy_v2`` policy + ``roles``), so every response flows
  through :func:`src.game_compiler.som.validate_cpg_eval_response` without adapters.
* The system prompt and the few-shot exemplars are static per prototype hint, so vLLM automatic
  prefix caching amortises them. ``max_text_chars`` therefore budgets the dynamic per-request user
  text, which is where the mark table and the fact set grow. The budget is strict: the dynamic text
  never exceeds it, and a ``ValueError`` is raised when even the key facts cannot fit.
* Exemplars are abstract. Marks are symbolic IDs, motion is a normalised velocity, and no game
  title or pixel coordinate appears anywhere.
* :func:`repair_cpg_v3_json` is deterministic and conservative. It may strip, coerce, clamp, or
  fill engine defaults for tuning scalars, but it never invents a mark ID, a role, a rule, or a
  model class that the model did not emit.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Collection, Iterator, Mapping, Sequence

from .compiler import contains_raw_coordinates
from .policy_engine import (
    ALLOWED_ACTION_KINDS,
    ALLOWED_FACTS,
    MAX_RULES,
    MODEL_CLASSES,
    SCHEMA_VERSION,
)
from .som import ALLOWED_ROLES, MAX_SOM_MARKS

__all__ = [
    "ARCHETYPES",
    "CPGRepairReport",
    "CRITICAL_FACTS",
    "FewShotExample",
    "PROMPT_VERSION",
    "UNREPAIRABLE_JSON",
    "build_cpg_v3_messages",
    "cpg_v3_few_shot_examples",
    "cpg_v3_system_prompt",
    "infer_model_class_hint",
    "mark_priority",
    "repair_cpg_v3_json",
    "repair_cpg_v3_json_report",
    "select_few_shot",
]

PROMPT_VERSION = "cpg_v3.1"
ARCHETYPES: tuple[str, ...] = (
    "constant_velocity",
    "kinematic",
    "grid",
    "incremental",
    "turn_based",
    "ui_stack",
)
if frozenset(ARCHETYPES) != MODEL_CLASSES:  # pragma: no cover - schema drift guard
    raise ImportError("cpg_v3_prompt.ARCHETYPES drifted from policy_engine.MODEL_CLASSES")

DEFAULT_SHOTS = 3
DEFAULT_MAX_TEXT_CHARS = 4800
HIGH_PRIORITY = 0.6
TRISTATE_VALUES: tuple[str, ...] = ("TRUE", "FALSE", "UNKNOWN")
WEIGHT_KEYS: tuple[str, ...] = ("survive", "reward", "progress", "explore")
DEFAULT_WEIGHTS: dict[str, float] = {"survive": 1.0, "reward": 0.8, "progress": 0.5, "explore": 0.3}
PARAM_SPECS: dict[str, tuple[float, float, type]] = {
    "ttc_horizon_frames": (2, 16, int),
    "dodge_margin_px": (2.0, 120.0, float),
    "bfs_horizon": (2, 16, int),
    "bfs_budget_us": (100, 2500, int),
    "roi_min_samples": (1, 5, int),
    "stall_frames": (20, 400, int),
}
PARAM_KEYS: tuple[str, ...] = tuple(PARAM_SPECS)
DEFAULT_PARAMS: dict[str, float | int] = {
    "ttc_horizon_frames": 8,
    "dodge_margin_px": 16.0,
    "bfs_horizon": 8,
    "bfs_budget_us": 1500,
    "roi_min_samples": 2,
    "stall_frames": 120,
}
TTL_RANGE: tuple[int, int] = (60, 2400)
DEFAULT_TTL = 600
# Safety/gating facts that are always kept in the dynamic payload, in priority order.
CRITICAL_FACTS: tuple[str, ...] = (
    "hazard_imminent",
    "gameplay_confirmed",
    "hero_locked",
    "input_effect_seen",
    "animation_active",
    "on_ground",
    "target_visible",
    "scene_changed",
)
KEY_WORLD_FIELDS: tuple[str, ...] = ("modal_open", "awaiting_commit", "min_ttc_frames", "model_class_hint")
MAX_REPAIR_INPUT_CHARS = 65536
UNREPAIRABLE_JSON = '{"policy":null,"roles":{}}'

_POLICY_FIELDS = frozenset({"schema_version", "ttl_frames", "model_class", "weights", "rules", "params"})


def _dumps(doc: Any) -> str:
    return json.dumps(doc, separators=(",", ":"), ensure_ascii=False)


def _natural_key(value: Any) -> tuple:
    parts = []
    for tok in re.split(r"(\d+)", str(value)):
        if not tok:
            continue
        if tok.isascii() and tok.isdigit():
            parts.append((0, int(tok), ""))
        else:
            parts.append((1, 0, tok.lower()))
    return tuple(parts)


def _bar(values: Collection[str]) -> str:
    return "|".join(sorted(values))


# ---------------------------------------------------------------------------
# System prompt (static, prefix-cacheable)
# ---------------------------------------------------------------------------


def cpg_v3_system_prompt() -> str:
    """Return the static CPG v3 output contract shared by the SoM and No-SoM arms."""
    return "\n".join((
        f"CHIMERA CPG compiler {PROMPT_VERSION}. From one game frame and a JSON table of candidate marks, "
        "compile a policy for a real-time CPU controller; you never choose per-frame actions.",
        'Reply with exactly one JSON object {"policy":{...},"roles":{...}}: no prose, markdown, comments or '
        "<think>, nothing outside the braces. Never emit coordinates, boxes or pixel values "
        "(no x, y, cx, cy, bbox keys).",
        f'policy keys: schema_version="{SCHEMA_VERSION}"; ttl_frames int 60..2400; model_class; weights; '
        "params; rules.",
        "model_class from dynamics evidence: constant_velocity=free continuous motion, straight drifts; "
        "kinematic=gravity, jumps, on_ground/landed matter; grid=moves snap to equal cells or lanes; "
        "incremental=counters grow by clicks or time, upgrades, no threats; turn_based=world waits for a "
        "committed move, animation_active toggles; ui_stack=menu, modal or dialog layer blocks play.",
        "weights: survive, reward, progress, explore floats 0..2 (raise survive when hazards close in).",
        "params: ttc_horizon_frames int 2..16; dodge_margin_px float 2..120; bfs_horizon int 2..16; "
        "bfs_budget_us int 100..2500; roi_min_samples int 1..5; stall_frames int 20..400.",
        f'rules: at most {MAX_RULES} of {{"id","when":{{"fact","op","value"}},"action_kind"}}; first match '
        f"wins, safety first. fact: {_bar(ALLOWED_FACTS)}. op: eq|ne. value: TRUE|FALSE|UNKNOWN. "
        f"action_kind: {_bar(ALLOWED_ACTION_KINDS)}.",
        f"roles: ONLY mark ids present in marks -> {_bar(ALLOWED_ROLES)}. Never invent ids; omit unclear "
        "marks. hero=the single mark moving with input; hazard=damage source or mover closing on the hero "
        "(unsure hazard vs neutral -> hazard); reward=score pickup; ui_button=labelled clickable control; "
        "neutral=background, decor or static readout.",
        "Input legend: world facts are TRUE|FALSE|UNKNOWN (UNKNOWN=unobserved, not FALSE). "
        "marks: id->{k:kind hint, v:normalised velocity, t:visible text, c:confidence 0..1, "
        "box_norm:normalised box, no_som arm only}. In the som arm the ids are drawn on the image. "
        "omitted=count of low-priority marks cut for budget; never bind them.",
    ))


# ---------------------------------------------------------------------------
# Few-shot exemplars (abstract, zero-leak, all six prototypes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FewShotExample:
    model_class: str
    scene: str
    world: Mapping[str, Any]
    marks: Mapping[str, Mapping[str, Any]]
    output: Mapping[str, Any]

    @property
    def mark_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.marks, key=_natural_key))

    @property
    def input_text(self) -> str:
        payload = {
            "arm": "example",
            "scene": self.scene,
            "world": dict(self.world),
            "marks": {mid: dict(self.marks[mid]) for mid in self.mark_ids},
        }
        return "EXAMPLE " + _dumps(payload)

    @property
    def output_text(self) -> str:
        return _dumps(self.output)


def _policy(
    model_class: str,
    ttl: int,
    weights: tuple[float, float, float, float],
    rules: Sequence[tuple[str, str, str, str, str]],
    params: tuple[int, float, int, int, int, int],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "ttl_frames": ttl,
        "model_class": model_class,
        "weights": dict(zip(WEIGHT_KEYS, weights)),
        "rules": [
            {"id": rid, "when": {"fact": fact, "op": op, "value": value}, "action_kind": action}
            for rid, fact, op, value, action in rules
        ],
        "params": dict(zip(PARAM_KEYS, params)),
    }


def cpg_v3_few_shot_examples() -> tuple[FewShotExample, ...]:
    """Return one abstract exemplar per prototype, in ``ARCHETYPES`` order (built fresh per call)."""
    return (
        FewShotExample(
            "constant_velocity",
            "Free-moving avatar; a fast object closes in from one side; a static glint sits ahead.",
            {"gameplay_confirmed": "TRUE", "hazard_imminent": "TRUE", "hero_locked": "TRUE",
             "input_effect_seen": "TRUE"},
            {"M1": {"k": "hero", "c": 0.94}, "M2": {"k": "entity", "v": [-0.22, 0.05], "c": 0.88},
             "M3": {"k": "salient_object", "c": 0.71}, "M4": {"k": "ui_rect", "t": "SCORE 40", "c": 0.66}},
            {"policy": _policy("constant_velocity", 600, (1.4, 0.9, 0.4, 0.2),
                               [("evade", "hazard_imminent", "eq", "TRUE", "evade_max_ttc"),
                                ("collect", "target_visible", "eq", "TRUE", "chase_reward")],
                               (10, 18.0, 8, 1500, 2, 120)),
             "roles": {"M1": "hero", "M2": "hazard", "M3": "reward", "M4": "neutral"}},
        ),
        FewShotExample(
            "kinematic",
            "Avatar falls after a hop and lands on ledges; a walker patrols the same ledge.",
            {"gameplay_confirmed": "TRUE", "on_ground": "FALSE", "landed": "FALSE",
             "hazard_imminent": "FALSE", "input_effect_seen": "TRUE"},
            {"M1": {"k": "hero", "v": [0.04, 0.18], "c": 0.9}, "M2": {"k": "entity", "v": [-0.1, 0.0], "c": 0.82},
             "M3": {"k": "entity", "c": 0.58}, "M4": {"k": "salient_object", "c": 0.63}},
            {"policy": _policy("kinematic", 450, (1.3, 0.8, 0.7, 0.2),
                               [("evade", "hazard_imminent", "eq", "TRUE", "evade_max_ttc"),
                                ("hop", "on_ground", "eq", "TRUE", "platform_jump")],
                               (8, 14.0, 6, 1200, 2, 150)),
             "roles": {"M1": "hero", "M2": "hazard", "M3": "neutral", "M4": "reward"}},
        ),
        FewShotExample(
            "grid",
            "Avatar snaps between equal cells; a sweeper crosses its lane; a token waits two cells away.",
            {"gameplay_confirmed": "TRUE", "lane_aligned": "TRUE", "hazard_imminent": "FALSE",
             "plan_failed": "FALSE"},
            {"M1": {"k": "hero", "c": 0.92}, "M2": {"k": "entity", "v": [0.25, 0.0], "c": 0.85},
             "M3": {"k": "salient_object", "c": 0.77}, "M4": {"k": "entity", "c": 0.6}},
            {"policy": _policy("grid", 900, (1.1, 0.9, 0.8, 0.6),
                               [("evade", "hazard_imminent", "eq", "TRUE", "evade_max_ttc"),
                                ("step", "lane_aligned", "eq", "TRUE", "grid_advance")],
                               (6, 12.0, 12, 2000, 2, 160)),
             "roles": {"M1": "hero", "M2": "hazard", "M3": "reward", "M4": "neutral"}},
        ),
        FewShotExample(
            "incremental",
            "Static panel; tapping one control raises a counter; a second control buys an upgrade.",
            {"gameplay_confirmed": "TRUE", "input_effect_seen": "TRUE", "content_changed": "TRUE",
             "bought": "FALSE", "hazard_imminent": "FALSE"},
            {"M1": {"k": "ui_rect", "t": "+1", "c": 0.9}, "M2": {"k": "ui_rect", "t": "UPGRADE", "c": 0.86},
             "M3": {"k": "ui_rect", "t": "1.2K", "c": 0.7}},
            {"policy": _policy("incremental", 1200, (0.3, 1.2, 1.4, 0.6),
                               [("probe", "target_visible", "eq", "TRUE", "explore_roi")],
                               (4, 8.0, 4, 800, 3, 240)),
             "roles": {"M1": "ui_button", "M2": "ui_button", "M3": "neutral"}},
        ),
        FewShotExample(
            "turn_based",
            "Board waits for a committed move, then animates the reply; an end control commits.",
            {"gameplay_confirmed": "TRUE", "animation_active": "FALSE", "phase_window_ready": "TRUE",
             "hazard_imminent": "UNKNOWN", "awaiting_commit": True},
            {"M1": {"k": "hero", "c": 0.84}, "M2": {"k": "entity", "c": 0.8},
             "M3": {"k": "ui_rect", "t": "END TURN", "c": 0.88}},
            {"policy": _policy("turn_based", 1800, (0.9, 1.0, 1.2, 0.4),
                               [("commit", "phase_window_ready", "eq", "TRUE", "commit_turn")],
                               (4, 10.0, 10, 2000, 3, 300)),
             "roles": {"M1": "hero", "M2": "hazard", "M3": "ui_button"}},
        ),
        FewShotExample(
            "ui_stack",
            "A dialog layer covers play with two labelled choices over a dimmed backdrop.",
            {"gameplay_confirmed": "FALSE", "highlight_visible": "TRUE", "tooltip_visible": "UNKNOWN",
             "scene_changed": "TRUE", "modal_open": True},
            {"M1": {"k": "ui_rect", "t": "CONTINUE", "c": 0.93}, "M2": {"k": "ui_rect", "t": "OPTIONS", "c": 0.81},
             "M3": {"k": "neutral", "c": 0.6}},
            {"policy": _policy("ui_stack", 240, (0.6, 0.5, 1.5, 0.3),
                               [("advance", "highlight_visible", "eq", "TRUE", "ui_affordance")],
                               (4, 8.0, 4, 600, 1, 80)),
             "roles": {"M1": "ui_button", "M2": "ui_button", "M3": "neutral"}},
        ),
    )


_CONTRASTS: dict[str, tuple[str, str]] = {
    "constant_velocity": ("kinematic", "ui_stack"),
    "kinematic": ("constant_velocity", "grid"),
    "grid": ("turn_based", "constant_velocity"),
    "incremental": ("ui_stack", "turn_based"),
    "turn_based": ("grid", "incremental"),
    "ui_stack": ("incremental", "constant_velocity"),
}
_DEFAULT_SHOT_ORDER: tuple[str, ...] = ("constant_velocity", "grid", "ui_stack")


def _tri(value: Any) -> str | None:
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, str):
        up = value.strip().upper()
        if up in TRISTATE_VALUES:
            return up
    return None


def infer_model_class_hint(world_summary: Mapping[str, Any]) -> str | None:
    """Cheap prototype hint from world facts; only used to order few-shot exemplars."""
    w = world_summary or {}
    hint = w.get("model_class_hint")
    if isinstance(hint, str) and hint in MODEL_CLASSES:
        return hint
    if _tri(w.get("modal_open")) == "TRUE":
        return "ui_stack"
    if _tri(w.get("awaiting_commit")) == "TRUE" or _tri(w.get("animation_active")) == "TRUE":
        return "turn_based"
    if _tri(w.get("lane_aligned")) == "TRUE":
        return "grid"
    if _tri(w.get("on_ground")) in ("TRUE", "FALSE") or _tri(w.get("landed")) in ("TRUE", "FALSE"):
        return "kinematic"
    if _tri(w.get("bought")) in ("TRUE", "FALSE"):
        return "incremental"
    return None


def select_few_shot(world_summary: Mapping[str, Any], k: int = DEFAULT_SHOTS) -> tuple[FewShotExample, ...]:
    """Pick ``k`` exemplars: the hinted prototype first, then its most confusable neighbours."""
    by_class = {ex.model_class: ex for ex in cpg_v3_few_shot_examples()}
    hint = infer_model_class_hint(world_summary)
    order = [hint, *_CONTRASTS[hint]] if hint else list(_DEFAULT_SHOT_ORDER)
    order.extend(ARCHETYPES)
    picked: list[FewShotExample] = []
    for name in order:
        if len(picked) >= max(0, int(k)):
            break
        ex = by_class.get(name)
        if ex is not None and ex not in picked:
            picked.append(ex)
    return tuple(picked)


# ---------------------------------------------------------------------------
# Dynamic payload with strict text budget
# ---------------------------------------------------------------------------

_KIND_BONUS: dict[str, float] = {"hero": 0.2, "hazard": 0.2, "reward": 0.1, "ui_button": 0.1, "ui_rect": 0.1}


def _mark_confidence(info: Mapping[str, Any]) -> float | None:
    for key in ("confidence", "conf", "score"):
        if key in info:
            try:
                c = float(info[key])
            except (TypeError, ValueError):
                return 0.0
            return min(1.0, max(0.0, c)) if math.isfinite(c) else 0.0
    return None


def _velocity(info: Mapping[str, Any]) -> tuple[float, float]:
    vel = info.get("vel_norm", info.get("v"))
    try:
        vx, vy = float(vel[0]), float(vel[1])  # type: ignore[index]
    except (TypeError, ValueError, IndexError, KeyError):
        return 0.0, 0.0
    if not (math.isfinite(vx) and math.isfinite(vy)):
        return 0.0, 0.0
    return vx, vy


def _semantic_bonus(info: Mapping[str, Any]) -> float:
    bonus = _KIND_BONUS.get(str(info.get("kind_hint", "entity")), 0.0)
    if math.hypot(*_velocity(info)) > 0.008:
        bonus += 0.1
    if info.get("text"):
        bonus += 0.05
    return bonus


def mark_priority(info: Mapping[str, Any]) -> float:
    """Detector confidence when present, else 0.5 plus semantic evidence (kind, motion, text)."""
    conf = _mark_confidence(info)
    if conf is not None:
        return conf
    return round(0.5 + _semantic_bonus(info), 6)


def _compact_mark(info: Mapping[str, Any], *, use_som: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"k": str(info.get("kind_hint", "entity"))[:24]}
    vx, vy = _velocity(info)
    vx, vy = round(vx, 3), round(vy, 3)
    if vx or vy:
        out["v"] = [vx, vy]
    text = str(info.get("text") or "")[:24]
    if text:
        out["t"] = text
    conf = _mark_confidence(info)
    if conf is not None:
        out["c"] = round(conf, 2)
    if not use_som:
        box = info.get("bbox_norm", info.get("box_norm"))
        try:
            out["box_norm"] = [round(float(b), 3) for b in list(box)[:4]]  # type: ignore[arg-type]
        except (TypeError, ValueError):
            pass
    return out


def _normalize_fact_value(value: Any) -> str:
    if isinstance(value, Enum):
        value = value.value
    if not isinstance(value, (str, bool)) and hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError):
            return "UNKNOWN"
    tri = _tri(value)
    return tri if tri is not None else "UNKNOWN"


def _wire_field(value: Any) -> Any:
    if isinstance(value, Enum):
        value = value.value
    if not isinstance(value, (str, bool, int, float, list, tuple, dict)) and hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError):
            return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return round(value, 3) if math.isfinite(value) else None
    if isinstance(value, str):
        return value[:48]
    if isinstance(value, (list, tuple, dict)):
        try:
            blob = json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return None
        if len(blob) > 160:
            return None
        decoded = json.loads(blob)
        if isinstance(decoded, dict) and contains_raw_coordinates(decoded):
            return None
        return decoded
    return None


def _split_world(world_summary: Mapping[str, Any]) -> tuple[dict[str, Any], list[tuple[str, Any]], list[tuple[str, Any]]]:
    facts: dict[str, str] = {}
    fields: dict[str, Any] = {}
    for name, value in (world_summary or {}).items():
        key = str(name)
        if contains_raw_coordinates({key: 0}):
            continue  # never echo raw coordinates back into the prompt
        if key in ALLOWED_FACTS:
            facts[key] = _normalize_fact_value(value)
            continue
        wired = _wire_field(value)
        if wired is None:
            continue
        fields[key] = wired
    key_part: dict[str, Any] = {f: facts[f] for f in CRITICAL_FACTS if f in facts}
    for f in KEY_WORLD_FIELDS:
        if f in fields:
            key_part[f] = fields[f]
    optional_facts = [(f, facts[f]) for f in sorted(facts) if f not in key_part]
    extra_fields = [(f, fields[f]) for f in sorted(fields) if f not in key_part]
    return key_part, optional_facts, extra_fields


def build_cpg_v3_messages(
    world_summary: Mapping[str, Any],
    mark_map: Mapping[str, Mapping[str, Any]],
    *,
    use_som: bool = True,
    few_shot: bool = True,
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
) -> list[dict[str, Any]]:
    """Build CPG v3 chat messages; the dynamic user text never exceeds ``max_text_chars``.

    Fill order under the budget: key facts (mandatory), high-priority marks, remaining tri-state
    facts, lower-priority marks, then other world fields. Marks are always a priority prefix, so a
    lower-confidence mark is never kept while a higher-confidence one is dropped.
    """
    budget = int(max_text_chars)
    arm = "som" if use_som else "no_som"
    key_part, optional_facts, extra_fields = _split_world(world_summary or {})

    entries = []
    for mid, info in list((mark_map or {}).items())[:MAX_SOM_MARKS]:
        info = info if isinstance(info, Mapping) else {}
        entries.append((str(mid), _compact_mark(info, use_som=use_som), mark_priority(info), _semantic_bonus(info)))
    ranked = sorted(entries, key=lambda e: (-e[2], -e[3], _natural_key(e[0])))
    compact = {mid: c for mid, c, _, _ in entries}
    total_marks = len(entries)

    selected: list[str] = []
    extras: dict[str, Any] = {}

    def render() -> str:
        marks = {mid: compact[mid] for mid in sorted(selected, key=_natural_key)}
        payload: dict[str, Any] = {"arm": arm, "world": {**key_part, **extras}, "marks": marks}
        omitted = total_marks - len(marks)
        if omitted:
            payload["omitted"] = omitted
        return _dumps(payload)

    text = render()
    if len(text) > budget:
        raise ValueError(f"max_text_chars={budget} cannot hold the key facts ({len(text)} chars)")

    marks_blocked = False

    def add_marks(tier: list[tuple[str, dict[str, Any], float, float]]) -> None:
        nonlocal text, marks_blocked
        for mid, _c, _p, _b in tier:
            if marks_blocked:
                return
            selected.append(mid)
            candidate = render()
            if len(candidate) <= budget:
                text = candidate
            else:
                selected.pop()
                marks_blocked = True  # strict priority prefix

    def add_fields(items: list[tuple[str, Any]]) -> None:
        nonlocal text
        for name, value in items:
            extras[name] = value
            candidate = render()
            if len(candidate) <= budget:
                text = candidate
            else:
                del extras[name]

    add_marks([e for e in ranked if e[2] >= HIGH_PRIORITY])
    add_fields(optional_facts)
    add_marks([e for e in ranked if e[2] < HIGH_PRIORITY])
    add_fields(extra_fields)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": cpg_v3_system_prompt()}]}
    ]
    if few_shot:
        for ex in select_few_shot(world_summary or {}, DEFAULT_SHOTS):
            messages.append({"role": "user", "content": [{"type": "text", "text": ex.input_text}]})
            messages.append({"role": "assistant", "content": [{"type": "text", "text": ex.output_text}]})
    messages.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]})
    return messages


# ---------------------------------------------------------------------------
# Deterministic repairer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CPGRepairReport:
    text: str
    parsed: bool
    repairs: tuple[str, ...]
    dropped_mark_ids: tuple[str, ...]
    errors: tuple[str, ...]


class _ObjDict(dict):
    """JSON object that remembers keys duplicated with conflicting values."""

    __slots__ = ("conflicts",)


def _pairs_hook(pairs: list[tuple[str, Any]]) -> _ObjDict:
    obj = _ObjDict()
    conflicts: list[str] = []
    for key, value in pairs:
        if key in obj and obj[key] != value and key not in conflicts:
            conflicts.append(key)
        obj[key] = value
    obj.conflicts = tuple(conflicts)
    return obj


def _loads(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text, object_pairs_hook=_pairs_hook, parse_constant=lambda _c: None)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


_THINK_BLOCK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.IGNORECASE | re.DOTALL)
_THINK_TAG = re.compile(r"</?think\b[^>]*>", re.IGNORECASE)
_FENCE_BLOCK = re.compile(r"```[^\n`]*\n?(.*?)```", re.DOTALL)
_BAREWORDS = {
    "true": "true", "false": "false", "null": "null",
    "True": "true", "False": "false", "None": "null",
    "NaN": "null", "nan": "null", "Infinity": "null", "inf": "null",
}
_STRING_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _preclean(text: str, notes: list[str]) -> str:
    t = text.lstrip("\ufeff")
    if _THINK_BLOCK.search(t):
        t = _THINK_BLOCK.sub("", t)
        notes.append("think_block_stripped")
    low = t.lower()
    close = low.rfind("</think")
    if close >= 0:
        end = t.find(">", close)
        t = t[end + 1:] if end >= 0 else t[close + len("</think"):]
        notes.append("think_prefix_stripped")
    if _THINK_TAG.search(t):
        t = _THINK_TAG.sub("", t)
        notes.append("think_tag_stripped")
    if "```" in t:
        for match in _FENCE_BLOCK.finditer(t):
            if "{" in match.group(1):
                t = match.group(1)
                break
        else:
            t = re.sub(r"```[A-Za-z0-9_+-]*", "", t)
        notes.append("markdown_fence_stripped")
    return t


def _drop_trailing_comma(out: list[str], notes: list[str]) -> None:
    k = len(out) - 1
    while k >= 0 and out[k] in " \t\r\n":
        k -= 1
    if k >= 0 and out[k] == ",":
        del out[k]
        notes.append("trailing_comma_removed")


def _closers(stack: Sequence[str]) -> str:
    return "".join("}" if c == "{" else "]" for c in reversed(stack))


def _truncation_candidates(
    joined: str,
    stack: Sequence[str],
    checkpoints: Sequence[tuple[int, tuple[str, ...]]],
    in_str: bool,
) -> Iterator[str]:
    if not in_str and stack:
        tail = joined.rstrip()
        if tail.endswith(","):
            tail = tail[:-1].rstrip()
        # A trailing number may itself be truncated, and an open string is never trusted.
        if tail[-1:] in ('}', ']', '"') or tail.endswith(("true", "false", "null")):
            yield tail + _closers(stack)
    for pos, stk in reversed(checkpoints[-256:]):
        cand = joined[:pos].rstrip()
        if cand.endswith(","):
            cand = cand[:-1].rstrip()
        yield cand + _closers(stk)


def _extract_object(text: str, notes: list[str]) -> dict[str, Any] | None:
    start = text.find("{")
    if start < 0:
        return None
    if text[:start].strip():
        notes.append("leading_text_dropped")
    out: list[str] = []
    stack: list[str] = []
    checkpoints: list[tuple[int, tuple[str, ...]]] = []
    in_str = False
    esc = False
    complete = False
    i, n = start, len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if esc:
                esc = False
                out.append(ch)
            elif ch == "\\":
                esc = True
                out.append(ch)
            elif ch == '"':
                in_str = False
                out.append(ch)
            elif ch in _STRING_ESCAPES:
                out.extend(_STRING_ESCAPES[ch])
                notes.append("control_char_escaped")
            elif ord(ch) < 0x20:
                out.extend(f"\\u{ord(ch):04x}")
                notes.append("control_char_escaped")
            else:
                out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            notes.append("comment_stripped")
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            notes.append("comment_stripped")
            continue
        if ch in "{[":
            stack.append(ch)
            out.append(ch)
            checkpoints.append((len(out), tuple(stack)))
            i += 1
            continue
        if ch in "}]":
            want = "{" if ch == "}" else "["
            if not stack or stack[-1] != want:
                notes.append("mismatched_closer")
                break
            _drop_trailing_comma(out, notes)
            stack.pop()
            out.append(ch)
            i += 1
            if not stack:
                complete = True
                break
            checkpoints.append((len(out), tuple(stack)))
            continue
        if ch == ",":
            checkpoints.append((len(out), tuple(stack)))
            out.append(ch)
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            word = text[i:j]
            k = j
            while k < n and text[k] in " \t\r\n":
                k += 1
            if stack and stack[-1] == "{" and k < n and text[k] == ":" and word not in _BAREWORDS:
                out.extend(f'"{word}"')
                notes.append("unquoted_key_quoted")
            else:
                mapped = _BAREWORDS.get(word, word)
                if word in ("Infinity", "inf") and out and out[-1] == "-":
                    out.pop()
                if mapped != word:
                    notes.append(f"bareword_normalized:{word}")
                out.extend(mapped)
            i = j
            continue
        out.append(ch)
        i += 1

    joined = "".join(out)
    if complete:
        if text[i:].strip():
            notes.append("trailing_text_dropped")
        doc = _loads(joined)
        if doc is not None:
            return doc
        notes.append("malformed_json_salvaged")
    else:
        notes.append("truncated_json_closed")
    for candidate in _truncation_candidates(joined, stack, checkpoints, in_str):
        doc = _loads(candidate)
        if doc is not None:
            return doc
    return None


def _canon_token(value: Any) -> str:
    s = str(value).strip()
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", s)
    s = re.sub(r"[\s\-/.]+", "_", s.lower())
    return s.strip("_")


def _match_enum(value: Any, choices: Collection[str]) -> str | None:
    if not isinstance(value, str):
        return None
    token = _canon_token(value)
    if token in choices:
        return token
    squashed = token.replace("_", "")
    hits = [c for c in choices if c.replace("_", "") == squashed]
    return hits[0] if len(hits) == 1 else None


_TOP_ALIASES = {
    "policy": "policy", "cpg": "policy", "policy_spec": "policy", "compiled_policy": "policy",
    "roles": "roles", "role": "roles", "role_map": "roles", "mark_roles": "roles", "bindings": "roles",
}


def _locate_contract(doc: Mapping[str, Any], notes: list[str], *, depth: int = 0) -> dict[str, Any]:
    policy: Any = None
    roles: Any = None
    consumed: set[str] = set()
    for key, value in doc.items():
        target = _TOP_ALIASES.get(_canon_token(key))
        if target == "policy" and policy is None:
            policy = value
        elif target == "roles" and roles is None:
            roles = value
        else:
            continue
        consumed.add(key)
        if key != target:
            notes.append(f"top_key_normalized:{key}")
    if not isinstance(policy, Mapping):
        flat = {k: v for k, v in doc.items() if k not in consumed and _canon_token(k) in _POLICY_FIELDS}
        if flat:
            policy = flat
            consumed.update(flat)
            notes.append("hoisted_flat_policy")
    if policy is None and roles is None and depth == 0:
        for key, value in doc.items():
            if isinstance(value, Mapping):
                inner_notes: list[str] = []
                inner = _locate_contract(value, inner_notes, depth=1)
                if inner["policy"] is not None or inner["roles"] is not None:
                    notes.append(f"unwrapped_container:{key}")
                    notes.extend(inner_notes)
                    return inner
    for key in doc:
        if key not in consumed:
            notes.append(f"dropped_top_key:{key}")
    return {"policy": policy, "roles": roles}


_NUM_RE = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*[A-Za-z%]{0,8}\s*$")


def _coerce_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            f = float(value)
        except OverflowError:
            return None
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        m = _NUM_RE.match(value)
        if m:
            try:
                f = float(m.group(1))
            except (ValueError, OverflowError):
                return None
            return f if math.isfinite(f) else None
    return None


def _repair_scalar(value: Any, lo: float, hi: float, typ: type, default: float | int, label: str,
                   notes: list[str]) -> float | int:
    num = _coerce_number(value)
    if num is None:
        notes.append(f"default:{label}")
        return default
    if isinstance(value, str):
        notes.append(f"coerced:{label}")
    if typ is int:
        rounded = int(round(num))
        if rounded != num:
            notes.append(f"rounded:{label}")
        clamped = min(max(rounded, int(lo)), int(hi))
        if clamped != rounded:
            notes.append(f"clamped:{label}")
        return clamped
    f = min(max(float(num), float(lo)), float(hi))
    if f != float(num):
        notes.append(f"clamped:{label}")
    return f


def _repair_weights(raw: Any, notes: list[str]) -> dict[str, float]:
    src: dict[str, Any] = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            ck = _canon_token(key)
            if ck in WEIGHT_KEYS and ck not in src:
                src[ck] = value
            else:
                notes.append(f"dropped_weight:{key}")
    elif raw is not None:
        notes.append("weights_not_object")
    return {
        k: float(_repair_scalar(src.get(k), 0.0, 2.0, float, DEFAULT_WEIGHTS[k], f"weights.{k}", notes))
        for k in WEIGHT_KEYS
    }


def _repair_params(raw: Any, notes: list[str]) -> dict[str, float | int]:
    src: dict[str, Any] = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            ck = _canon_token(key)
            if ck in PARAM_SPECS and ck not in src:
                src[ck] = value
            else:
                notes.append(f"dropped_param:{key}")
    elif raw is not None:
        notes.append("params_not_object")
    out: dict[str, float | int] = {}
    for key, (lo, hi, typ) in PARAM_SPECS.items():
        out[key] = _repair_scalar(src.get(key), lo, hi, typ, DEFAULT_PARAMS[key], f"params.{key}", notes)
    return out


_OP_ALIASES = {
    "eq": "eq", "==": "eq", "=": "eq", "===": "eq", "is": "eq", "equals": "eq", "equal": "eq",
    "ne": "ne", "!=": "ne", "<>": "ne", "!==": "ne", "not": "ne", "is_not": "ne", "isnot": "ne",
    "neq": "ne", "not_equal": "ne", "not_equals": "ne",
    "lt": "lt", "<": "lt", "gt": "gt", ">": "gt",
}
_TRI_ALIASES = {
    "true": "TRUE", "t": "TRUE", "yes": "TRUE", "y": "TRUE", "on": "TRUE",
    "false": "FALSE", "f": "FALSE", "no": "FALSE", "n": "FALSE", "off": "FALSE",
    "unknown": "UNKNOWN", "unk": "UNKNOWN", "?": "UNKNOWN", "undetermined": "UNKNOWN",
    "uncertain": "UNKNOWN", "unobserved": "UNKNOWN",
}
_RULE_KEY_ALIASES = {
    "if": "when", "condition": "when", "cond": "when",
    "then": "action_kind", "action": "action_kind", "do": "action_kind", "kind": "action_kind",
    "name": "id", "rule_id": "id",
}
_WHEN_KEY_ALIASES = {"operator": "op", "cmp": "op", "val": "value", "equals": "value"}


def _tristate_value(value: Any) -> str | None:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, str):
        alias = _TRI_ALIASES.get(value.strip().lower())
        if alias is not None:
            return alias
    num = _coerce_number(value)
    if num == 1.0:
        return "TRUE"
    if num == 0.0:
        return "FALSE"
    return None


def _sanitize_rule_id(raw: Any, idx: int, notes: list[str]) -> str:
    rid = ""
    if isinstance(raw, (str, int)) and not isinstance(raw, bool):
        rid = re.sub(r"[^A-Za-z0-9_.:-]+", "_", str(raw)).strip("_")[:32]
        if rid != str(raw):
            notes.append(f"rule_id_sanitized:{idx}")
    if not rid:
        rid = f"rule_{idx + 1}"
        notes.append(f"rule_id_defaulted:{idx}")
    return rid


def _repair_rule(item: Any, idx: int, notes: list[str]) -> dict[str, Any] | None:
    if not isinstance(item, Mapping):
        notes.append(f"rule_dropped:{idx}:not_object")
        return None
    fields: dict[str, Any] = {}
    for key, value in item.items():
        ck = _canon_token(key)
        fields.setdefault(_RULE_KEY_ALIASES.get(ck, ck), value)
    when_raw = fields.get("when")
    when: dict[str, Any] = {}
    if isinstance(when_raw, Mapping):
        for key, value in when_raw.items():
            ck = _canon_token(key)
            when.setdefault(_WHEN_KEY_ALIASES.get(ck, ck), value)
    else:
        when = {k: fields[k] for k in ("fact", "op", "value") if k in fields}
        if when:
            notes.append(f"rule_when_hoisted:{idx}")
    fact = _match_enum(when.get("fact"), ALLOWED_FACTS)
    if fact is None:
        notes.append(f"rule_dropped:{idx}:unknown_fact")
        return None
    op_raw = when.get("op")
    if op_raw is None:
        op: str | None = "eq"
        notes.append(f"rule_op_defaulted:{idx}")
    else:
        op = _OP_ALIASES.get(_canon_token(op_raw)) if isinstance(op_raw, str) else None
    if op is None:
        notes.append(f"rule_dropped:{idx}:bad_op")
        return None
    if op in ("lt", "gt"):
        # Every allowed fact is tri-state; ordinal comparisons can never match at runtime.
        notes.append(f"rule_dropped:{idx}:ordinal_on_tristate")
        return None
    value = _tristate_value(when.get("value"))
    if value is None:
        notes.append(f"rule_dropped:{idx}:bad_value")
        return None
    action = _match_enum(fields.get("action_kind"), ALLOWED_ACTION_KINDS)
    if action is None:
        notes.append(f"rule_dropped:{idx}:bad_action_kind")
        return None
    rid = _sanitize_rule_id(fields.get("id"), idx, notes)
    return {"id": rid, "when": {"fact": fact, "op": op, "value": value}, "action_kind": action}


def _repair_rules(raw: Any, notes: list[str]) -> list[dict[str, Any]]:
    if raw is None:
        notes.append("rules_defaulted_empty")
        return []
    if isinstance(raw, Mapping):
        notes.append("rules_container_normalized")
        if any(_canon_token(k) in ("when", "fact", "action_kind", "if", "condition") for k in raw):
            items: list[Any] = [raw]
        else:
            items = [
                ({"id": key, **dict(value)} if "id" not in value else dict(value)) if isinstance(value, Mapping) else value
                for key, value in raw.items()
            ]
    elif isinstance(raw, list):
        items = raw
    else:
        notes.append("rules_dropped:not_a_list")
        return []
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_sigs: set[tuple[str, str, str, str]] = set()
    for idx, item in enumerate(items):
        if len(out) >= MAX_RULES:
            notes.append("rules_truncated_to_max")
            break
        rule = _repair_rule(item, idx, notes)
        if rule is None:
            continue
        sig = (rule["when"]["fact"], rule["when"]["op"], rule["when"]["value"], rule["action_kind"])
        if sig in seen_sigs:
            notes.append(f"rule_dropped:{idx}:duplicate")
            continue
        seen_sigs.add(sig)
        base = rule["id"]
        rid, suffix = base, 2
        while rid in seen_ids:
            rid = f"{base[:28]}_{suffix}"
            suffix += 1
        if rid != base:
            notes.append(f"rule_id_deduped:{idx}")
        rule["id"] = rid
        seen_ids.add(rid)
        out.append(rule)
    return out


_POLICY_KEY_ALIASES = {
    "schema": "schema_version", "version": "schema_version", "ttl": "ttl_frames",
    "class": "model_class", "model": "model_class", "weight": "weights",
    "param": "params", "parameters": "params", "rule": "rules",
}


def _repair_policy(raw: Any, notes: list[str], errors: list[str]) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        errors.append("policy_missing")
        return None
    pol: dict[str, Any] = {}
    for key, value in raw.items():
        ck = _canon_token(key)
        ck = _POLICY_KEY_ALIASES.get(ck, ck)
        if ck in _POLICY_FIELDS and ck not in pol:
            pol[ck] = value
            if ck != key:
                notes.append(f"policy_key_normalized:{key}")
        else:
            notes.append(f"dropped_policy_key:{key}")
    out: dict[str, Any] = {}
    if pol.get("schema_version") != SCHEMA_VERSION:
        notes.append("schema_version_set")
    out["schema_version"] = SCHEMA_VERSION
    out["ttl_frames"] = _repair_scalar(
        pol.get("ttl_frames"), TTL_RANGE[0], TTL_RANGE[1], int, DEFAULT_TTL, "ttl_frames", notes
    )
    model_class = _match_enum(pol.get("model_class"), MODEL_CLASSES)
    if model_class is None:
        errors.append("model_class_unrecoverable")
    else:
        if model_class != pol.get("model_class"):
            notes.append("model_class_normalized")
        out["model_class"] = model_class
    out["weights"] = _repair_weights(pol.get("weights"), notes)
    out["rules"] = _repair_rules(pol.get("rules"), notes)
    out["params"] = _repair_params(pol.get("params"), notes)
    return out


def _resolve_mark(key: Any, allowed: frozenset[str], ci: Mapping[str, list[str]]) -> str | None:
    if isinstance(key, bool) or not isinstance(key, (str, int)):
        return None
    s = str(key).strip()
    if s in allowed:
        return s
    s2 = s.strip("[](){}<>#\"'` ").strip()
    if s2 in allowed:
        return s2
    hits = ci.get(s2.lower(), [])
    return hits[0] if len(hits) == 1 else None


def _repair_roles(raw: Any, allowed: Sequence[str], notes: list[str], dropped: list[str],
                  errors: list[str]) -> dict[str, str]:
    if raw is None:
        errors.append("roles_missing")
        return {}
    allowed_set = frozenset(allowed)
    ci: dict[str, list[str]] = {}
    for mid in allowed:
        ci.setdefault(mid.lower(), []).append(mid)
    pairs: list[tuple[Any, Any]] = []
    conflicted_keys = set(getattr(raw, "conflicts", ()))
    if isinstance(raw, Mapping):
        inverse = bool(raw) and all(_match_enum(k, ALLOWED_ROLES) for k in raw) and not any(
            _resolve_mark(k, allowed_set, ci) for k in raw
        )
        if inverse:
            notes.append("inverted_role_map")
            conflicted_keys = set()
            for role_key, ids in raw.items():
                for mid in ids if isinstance(ids, list) else [ids]:
                    pairs.append((mid, role_key))
        else:
            for key, value in raw.items():
                if isinstance(value, Mapping):
                    value = next((value[k] for k in ("role", "label", "type", "class") if k in value), None)
                pairs.append((key, value))
    elif isinstance(raw, list):
        notes.append("roles_list_normalized")
        for item in raw:
            if isinstance(item, Mapping):
                mid = next((item[k] for k in ("mark_id", "id", "mark", "mid") if k in item), None)
                role = next((item[k] for k in ("role", "label", "type", "class") if k in item), None)
                pairs.append((mid, role))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                pairs.append((item[0], item[1]))
    else:
        errors.append("roles_not_object")
        return {}

    assigned: dict[str, list[str | None]] = {}
    conflicted: set[str] = set()
    for key, value in pairs:
        mid = _resolve_mark(key, allowed_set, ci)
        if mid is None:
            label = str(key)
            dropped.append(label)
            notes.append(f"unknown_mark_dropped:{label}")
            continue
        if mid != key:
            notes.append(f"mark_id_normalized:{key}->{mid}")
        role = _match_enum(value, ALLOWED_ROLES)
        if role is None:
            notes.append(f"illegal_role_dropped:{mid}")
        assigned.setdefault(mid, []).append(role)
        if key in conflicted_keys:
            conflicted.add(mid)

    result: dict[str, str] = {}
    for mid in allowed:
        roles_for = assigned.get(mid)
        if not roles_for:
            continue
        if mid not in conflicted and len(set(roles_for)) == 1 and roles_for[0] is not None:
            result[mid] = roles_for[0]
        elif any(r is not None for r in roles_for):
            notes.append(f"ambiguous_role_dropped:{mid}")
    return result


def repair_cpg_v3_json_report(raw_text: str, allowed_mark_ids: Collection[str]) -> CPGRepairReport:
    """Repair raw model output and explain every change (see :func:`repair_cpg_v3_json`)."""
    allowed = tuple(sorted({str(m) for m in allowed_mark_ids}, key=_natural_key))
    notes: list[str] = []
    errors: list[str] = []
    dropped: list[str] = []
    if not isinstance(raw_text, str) or not raw_text.strip():
        return CPGRepairReport(UNREPAIRABLE_JSON, False, (), (), ("empty_or_non_string",))
    text = raw_text
    if len(text) > MAX_REPAIR_INPUT_CHARS:
        text = text[:MAX_REPAIR_INPUT_CHARS]
        notes.append("input_clipped")
    text = _preclean(text, notes)
    doc = _extract_object(text, notes)
    if doc is None:
        return CPGRepairReport(UNREPAIRABLE_JSON, False, tuple(dict.fromkeys(notes)), (), ("no_json_object",))
    contract = _locate_contract(doc, notes)
    policy = _repair_policy(contract["policy"], notes, errors)
    roles = _repair_roles(contract["roles"], allowed, notes, dropped, errors)
    return CPGRepairReport(
        text=_dumps({"policy": policy, "roles": roles}),
        parsed=True,
        repairs=tuple(dict.fromkeys(notes)),
        dropped_mark_ids=tuple(dict.fromkeys(dropped)),
        errors=tuple(dict.fromkeys(errors)),
    )


def repair_cpg_v3_json(raw_text: str, allowed_mark_ids: Collection[str]) -> str:
    """Deterministically repair raw VLM output into ``validate_cpg_eval_response``-ready JSON.

    Fixes markdown fences, thinking blocks, leading/trailing prose, comments, trailing commas,
    Python literals, tail-truncated brackets, string numbers, tri-state spellings, enum spellings,
    out-of-range tuning scalars (clamped) and missing tuning scalars (engine defaults). Drops extra
    top-level keys, unknown or out-of-range mark IDs, illegal roles, ambiguous duplicate bindings
    and invalid rules. Never invents a mark ID, role, rule or model class; input that has no
    recoverable JSON object yields ``{"policy":null,"roles":{}}``.
    """
    return repair_cpg_v3_json_report(raw_text, allowed_mark_ids).text
