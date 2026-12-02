"""Bounded cross-episode priors for registered skills.

A card stores categorical evidence and counters. The store never admits a
target handle, plan, scene identifier, or observation as transferable data.
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from .contracts import TriState
from .dsl import ALLOWED_FACTS
from .skills import SKILL_CATALOG

MAX_CARDS = 64
CAPABILITIES = frozenset({"keyboard", "mouse", "wheel"})
MECHANISMS = frozenset({
    "discrete_step", "aim", "drag", "phase_window", "multi_step_menu", "steering", "platform_jump", "hover_scroll",
})
FAILURE_MODES = frozenset({"abstained", "no_effect", "refused", "interrupted", "receipt_missing", "dropped", "unsafe"})
FACTS = frozenset(ALLOWED_FACTS)
_SKILLS = frozenset(SKILL_CATALOG)
_MODES = frozenset({"shadow", "active"})
_VERSION = "ggc_skill_cards_v1"
_MAX_COUNT = 2**31 - 1
_MECHANIC_BRIEFS = {
    "discrete_step": re.compile(r"\b(?:grid|tile|turn[- ]based|step by step)\b", re.I),
    "aim": re.compile(r"\baim(?:s|ing)?\b", re.I),
    "drag": re.compile(r"\bdrag(?:ging)?\b", re.I),
    "phase_window": re.compile(r"\b(?:timing|rhythm|periodic|beat|window)\b", re.I),
    "steering": re.compile(r"\b(?:steer|steering|throttle)\b", re.I),
    "platform_jump": re.compile(r"\b(?:platform|ledge)s?\b", re.I),
    "hover_scroll": re.compile(r"\b(?:scroll|hover)\b", re.I),
}
_POINTER_MECHANICS = {"aim", "drag", "hover_scroll"}
_CARD_FACTS = ("gameplay_confirmed", "target_visible", "hazard_imminent", "animation_active",
               "on_ground", "phase_window_ready")
_TRI_STATES = frozenset(value.value for value in TriState)
_MECHANISM_BITS = {name: 1 << index for index, name in enumerate(sorted(MECHANISMS))}
_FACT_BITS = {name: 1 << index for index, name in enumerate(sorted(FACTS))}


def _closed_names(values: Any, allowed: frozenset[str], label: str) -> frozenset[str]:
    if type(values) not in (set, frozenset, list, tuple) or any(
        type(value) is not str or value not in allowed for value in values
    ):
        raise ValueError(f"invalid {label} vocabulary")
    return frozenset(values)


def _fact_pairs(facts: Any) -> tuple[tuple[str, TriState], ...]:
    if isinstance(facts, Mapping):
        items = facts.items()
    elif type(facts) in (list, tuple):
        items = facts
    else:
        raise ValueError("facts must be registered tri-state pairs")
    known: dict[str, TriState] = {}
    for pair in items:
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise ValueError("invalid fact pair")
        name, value = pair
        if type(name) is not str or name not in FACTS or name in known:
            raise ValueError("unknown or duplicate fact")
        if type(value) not in (str, TriState) or value not in _TRI_STATES:
            raise ValueError("facts must be registered tri-state values")
        known[name] = TriState(value)
    return tuple(sorted((name, value) for name, value in known.items() if value != TriState.UNKNOWN))


@dataclass(frozen=True, slots=True)
class MechanismSignature:
    capabilities: frozenset[str] = frozenset()
    mechanics: frozenset[str] = frozenset()
    facts: tuple[tuple[str, TriState], ...] = ()
    _mechanic_mask: int = field(init=False, compare=False, repr=False)
    _true_mask: int = field(init=False, compare=False, repr=False)
    _false_mask: int = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "capabilities", _closed_names(self.capabilities, CAPABILITIES, "capability"))
        object.__setattr__(self, "mechanics", _closed_names(self.mechanics, MECHANISMS, "mechanism"))
        object.__setattr__(self, "facts", _fact_pairs(self.facts))
        object.__setattr__(self, "_mechanic_mask", sum(_MECHANISM_BITS[name] for name in self.mechanics))
        object.__setattr__(self, "_true_mask", sum(_FACT_BITS[name] for name, state in self.facts if state == TriState.TRUE))
        object.__setattr__(self, "_false_mask", sum(_FACT_BITS[name] for name, state in self.facts if state == TriState.FALSE))

    def to_dict(self) -> dict[str, Any]:
        return {
            "capabilities": sorted(_closed_names(self.capabilities, CAPABILITIES, "capability")),
            "mechanics": sorted(_closed_names(self.mechanics, MECHANISMS, "mechanism")),
            "facts": {name: value.value for name, value in _fact_pairs(self.facts)},
        }


def mechanism_signature(capabilities, controls: str, facts, *, multi_step_menu: bool,
                        preconditions: tuple[str, ...] = ()) -> MechanismSignature:
    """Reduce transient control evidence to a closed, non-identifying signature."""
    capabilities = frozenset(capabilities) & CAPABILITIES
    brief = controls[:1024]
    mechanics = {name for name, pattern in _MECHANIC_BRIEFS.items()
                 if pattern.search(brief)
                 and ("mouse" in capabilities if name in _POINTER_MECHANICS else "keyboard" in capabilities)}
    if multi_step_menu:
        mechanics.add("multi_step_menu")
    fact_names = (*_CARD_FACTS, *preconditions)
    return MechanismSignature(capabilities, mechanics, {key: facts[key] for key in fact_names if key in facts})


@dataclass(frozen=True, slots=True)
class SkillOutcome:
    signature: MechanismSignature
    skill_id: str
    effect_observed: bool | None = None
    abstained: bool = False
    failure_mode: str | None = None

    def __post_init__(self) -> None:
        _validate_key(self.signature, self.skill_id)
        if type(self.abstained) is not bool or (
            self.effect_observed is not None and type(self.effect_observed) is not bool
        ):
            raise ValueError("outcome flags must be boolean")
        failure = self.failure_mode
        if failure is not None and (type(failure) is not str or failure not in FAILURE_MODES):
            raise ValueError("unknown failure mode")
        if self.abstained and self.effect_observed is not None:
            raise ValueError("abstention has no effect opportunity")
        if self.effect_observed is True and failure is not None:
            raise ValueError("observed success cannot also be a failure")
        if failure == "abstained" and not self.abstained:
            raise ValueError("abstained failure requires an abstention")
        if failure == "no_effect" and self.effect_observed is not False:
            raise ValueError("no_effect requires a measured effect opportunity")
        if failure is None and self.abstained:
            object.__setattr__(self, "failure_mode", "abstained")
        elif failure is None and self.effect_observed is False:
            object.__setattr__(self, "failure_mode", "no_effect")


def _validate_key(signature: MechanismSignature, skill_id: str) -> None:
    if type(signature) is not MechanismSignature:
        raise ValueError("a closed MechanismSignature is required")
    if type(skill_id) is not str or skill_id not in _SKILLS:
        raise ValueError("unknown skill ID")
    _closed_names(signature.capabilities, CAPABILITIES, "capability")
    _closed_names(signature.mechanics, MECHANISMS, "mechanism")
    _fact_pairs(signature.facts)


@dataclass(frozen=True, slots=True)
class SkillCard:
    signature: MechanismSignature
    skill_id: str
    attempts: int
    effects: int
    effect_opportunities: int
    abstentions: int
    failure_counts: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_key(self.signature, self.skill_id)
        object.__setattr__(self, "failure_counts", MappingProxyType(self._checked_counts()))

    def _checked_counts(self) -> dict[str, int]:
        counts = (self.attempts, self.effects, self.effect_opportunities, self.abstentions)
        if any(type(count) is not int or not 0 <= count <= _MAX_COUNT for count in counts):
            raise ValueError("card counters must be bounded integers")
        if not (self.attempts > 0 and 0 <= self.effects <= self.effect_opportunities <= self.attempts - self.abstentions):
            raise ValueError("inconsistent card counters")
        if not isinstance(self.failure_counts, Mapping) or any(
            type(name) is not str or name not in FAILURE_MODES
            or type(count) is not int or not 1 <= count <= self.attempts
            for name, count in self.failure_counts.items()
        ):
            raise ValueError("invalid card failure counters")
        failures = dict(self.failure_counts)
        if (
            sum(failures.values()) > self.attempts - self.effects
            or failures.get("abstained", 0) > self.abstentions
            or failures.get("no_effect", 0) > self.effect_opportunities - self.effects
        ):
            raise ValueError("inconsistent card failure counters")
        return failures

    @property
    def action_effect_rate(self) -> float | None:
        return self.effects / self.effect_opportunities if self.effect_opportunities else None

    @property
    def abstain_rate(self) -> float:
        return self.abstentions / self.attempts

    @property
    def successful_skill_ids(self) -> tuple[str, ...]:
        return (self.skill_id,) if self.effects else ()

    @property
    def effect_weight(self) -> float:
        if not self.effects:
            return 0.0
        confidence = self.effect_opportunities / self.attempts
        return (self.effects / (self.effect_opportunities + 2)) * confidence * (1.0 - self.abstain_rate)

    def to_dict(self) -> dict[str, Any]:
        _validate_key(self.signature, self.skill_id)
        return {
            "signature": self.signature.to_dict(),
            "skill_id": self.skill_id,
            "attempts": self.attempts,
            "effects": self.effects,
            "effect_opportunities": self.effect_opportunities,
            "abstentions": self.abstentions,
            "failure_counts": self._checked_counts(),
        }


@dataclass(frozen=True, slots=True)
class _Prior:
    weight: float
    backoff_frames: int


def _backoff(card: SkillCard) -> int:
    failures = card.effect_opportunities - card.effects + card.abstentions
    if failures < 3 or failures < 2 * card.effects:
        return 0
    return min(12, 4 * (1 + (failures - 3) // 2))


def _similarity(source: MechanismSignature, query: MechanismSignature) -> float:
    if (
        source.capabilities != query.capabilities
        or source._true_mask & query._false_mask or source._false_mask & query._true_mask
    ):
        return 0.0
    old, new = source._true_mask | source._false_mask, query._true_mask | query._false_mask
    common = old & new
    union = source._mechanic_mask | query._mechanic_mask
    if union:
        mechanism_match = (source._mechanic_mask & query._mechanic_mask).bit_count() / union.bit_count()
    else:
        mechanism_match = 1.0 if common else 0.0
    fact_overlap = common.bit_count() / max(1, (old | new).bit_count())
    return mechanism_match * (0.75 + 0.25 * fact_overlap)


def _exact_fields(value: Any, fields: set[str], label: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != fields:
        raise ValueError(f"invalid {label} fields")
    return value


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


class SkillCardStore:
    """Same-thread LRU. Snapshot only weights at a genuine episode boundary."""

    def __init__(self, mode: str = "shadow", capacity: int = MAX_CARDS) -> None:
        if type(mode) is not str or mode not in _MODES:
            raise ValueError("invalid card mode")
        if type(capacity) is not int or not 1 <= capacity <= MAX_CARDS:
            raise ValueError(f"card capacity must be in [1, {MAX_CARDS}]")
        self._mode = mode
        self._capacity = capacity
        self._cards: OrderedDict[tuple[MechanismSignature, str], SkillCard] = OrderedDict()
        self._prior: dict[tuple[MechanismSignature, str], _Prior] = {}
        self._records = 0
        self._evictions = 0
        self._lookups = 0
        self._prior_hits = 0
        self._backoff_hits = 0

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return len(self._cards)

    def begin_episode(self) -> None:
        self._prior = {}
        for key, card in reversed(self._cards.items()):
            hint = _Prior(card.effect_weight, _backoff(card))
            if hint.weight or hint.backoff_frames:
                self._prior[key] = hint

    def record(self, outcome: SkillOutcome) -> SkillCard:
        if type(outcome) is not SkillOutcome:
            raise ValueError("a closed SkillOutcome is required")
        _validate_key(outcome.signature, outcome.skill_id)
        key = outcome.signature, outcome.skill_id
        prior = self._cards.get(key)
        failures = dict(prior.failure_counts) if prior is not None else {}
        if outcome.failure_mode is not None:
            failures[outcome.failure_mode] = failures.get(outcome.failure_mode, 0) + 1
        card = SkillCard(
            outcome.signature, outcome.skill_id,
            (prior.attempts if prior is not None else 0) + 1,
            (prior.effects if prior is not None else 0) + int(outcome.effect_observed is True),
            (prior.effect_opportunities if prior is not None else 0) + int(outcome.effect_observed is not None),
            (prior.abstentions if prior is not None else 0) + int(outcome.abstained),
            failures,
        )
        self._cards[key] = card
        self._cards.move_to_end(key)
        self._records += 1
        if len(self._cards) > self._capacity:
            self._cards.popitem(last=False)
            self._evictions += 1
        return card

    @staticmethod
    def _checked_limit(limit: int) -> int:
        if type(limit) is not int or not 0 <= limit <= MAX_CARDS:
            raise ValueError("invalid card suggestion limit")
        return limit

    def suggest(self, signature: MechanismSignature, limit: int = 4) -> tuple[SkillCard, ...]:
        """Return diagnostic suggestions from current evidence in either mode."""
        limit = self._checked_limit(limit)
        if type(signature) is not MechanismSignature:
            raise ValueError("a closed MechanismSignature is required")
        self._lookups += 1
        scored = [
            (score, card) for card in reversed(self._cards.values())
            if (score := card.effect_weight * _similarity(card.signature, signature)) > 0
        ]
        ranked = sorted(scored, key=lambda entry: entry[0], reverse=True)
        cards = tuple(card for _, card in ranked[:limit])
        for card in reversed(cards):
            self._cards.move_to_end((card.signature, card.skill_id))
        return cards

    def ranking_prior(self, signature: MechanismSignature, limit: int = 4) -> dict[str, float]:
        """Measure prior-episode matches in both modes and expose hints in active mode."""
        limit = self._checked_limit(limit)
        if type(signature) is not MechanismSignature:
            raise ValueError("a closed MechanismSignature is required")
        if not limit or not self._prior:
            return {}
        self._lookups += 1
        candidates = [
            (score, key) for key, hint in self._prior.items()
            if hint.weight and (score := hint.weight * _similarity(key[0], signature)) > 0
        ]
        scores = {}
        touched = []
        for weight, key in sorted(candidates, key=lambda entry: entry[0], reverse=True):
            skill_id = key[1]
            if skill_id not in scores:
                scores[skill_id] = weight
                touched.append(key)
                if len(scores) == limit:
                    break
        for key in reversed(touched):
            if key in self._cards:
                self._cards.move_to_end(key)
        self._prior_hits += bool(scores)
        return scores if self._mode == "active" else {}

    def failure_backoff(self, signature: MechanismSignature, skill_id: str) -> int:
        """Suggest a bounded consultation pause after a current local abstention."""
        _validate_key(signature, skill_id)
        if self._mode == "shadow":
            return 0
        votes = [
            (similarity, hint.backoff_frames)
            for (source, known_skill), hint in self._prior.items()
            if known_skill == skill_id and source.mechanics == signature.mechanics
            and (similarity := _similarity(source, signature)) > 0
        ]
        best_match = max((similarity for similarity, _ in votes), default=0.0)
        frames = min((frames for similarity, frames in votes if similarity == best_match), default=0)
        self._backoff_hits += bool(frames)
        return frames

    def stats(self) -> dict[str, Any]:
        cards = self._cards.values()
        opportunities = sum(card.effect_opportunities for card in cards)
        attempts = sum(card.attempts for card in cards)
        return {
            "mode": self._mode, "capacity": self._capacity, "cards": len(self._cards),
            "records": self._records, "evictions": self._evictions,
            "lookups": self._lookups, "prior_hits": self._prior_hits,
            "prior_cards": len(self._prior), "backoff_hits": self._backoff_hits,
            "action_effect_rate": sum(card.effects for card in cards) / opportunities if opportunities else None,
            "abstain_rate": sum(card.abstentions for card in cards) / attempts if attempts else None,
        }

    def to_dict(self) -> dict[str, Any]:
        if (
            type(self._mode) is not str or self._mode not in _MODES
            or type(self._capacity) is not int or not max(1, len(self._cards)) <= self._capacity <= MAX_CARDS
        ):
            raise ValueError("invalid card store metadata")
        return {
            "schema_version": _VERSION,
            "mode": self._mode,
            "capacity": self._capacity,
            "cards": [card.to_dict() for card in self._cards.values()],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, raw: str | bytes, *, mode: str | None = None) -> SkillCardStore:
        if type(raw) not in (str, bytes) or len(raw) > 262144:
            raise ValueError("invalid card store JSON")
        document = _exact_fields(json.loads(raw, object_pairs_hook=_unique_fields),
                                 {"schema_version", "mode", "capacity", "cards"}, "card store")
        if document["schema_version"] != _VERSION:
            raise ValueError("invalid card store version")
        store = cls(document["mode"], document["capacity"])
        if mode is not None:
            if type(mode) is not str or mode not in _MODES:
                raise ValueError("invalid card mode")
            store._mode = mode
        rows = document["cards"]
        if type(rows) is not list or len(rows) > store.capacity:
            raise ValueError("card store exceeds capacity")
        for row in rows:
            fields = _exact_fields(row, {"signature", "skill_id", "attempts", "effects",
                                         "effect_opportunities", "abstentions", "failure_counts"}, "card")
            signature = MechanismSignature(**_exact_fields(fields["signature"], {"capabilities", "mechanics", "facts"}, "signature"))
            card = SkillCard(**{**fields, "signature": signature})
            key = card.signature, card.skill_id
            if key in store._cards:
                raise ValueError("duplicate skill card")
            store._cards[key] = card
        store.begin_episode()
        return store


SkillCardLibrary = SkillCardStore


def benchmark_skill_cards(
    store: SkillCardStore, signature: MechanismSignature, *, iterations: int = 2000,
) -> dict[str, float | int]:
    """Measure lookup latency against a representative bounded store."""
    if type(iterations) is not int or iterations < 1:
        raise ValueError("benchmark iterations must be positive")
    latencies = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        store.ranking_prior(signature)
        latencies.append((time.perf_counter_ns() - start) / 1e6)
    latencies.sort()
    return {
        "iterations": iterations, "cards": len(store),
        "p50_ms": latencies[math.ceil(0.50 * iterations) - 1],
        "p95_ms": latencies[math.ceil(0.95 * iterations) - 1],
        "p99_ms": latencies[math.ceil(0.99 * iterations) - 1],
        "max_ms": latencies[-1],
    }
