"""CPU-only policy replay and paired four-arm ablation evaluation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from math import ceil, isclose, isfinite, ulp
from numbers import Integral
from random import Random
from statistics import fmean
from types import MappingProxyType

import numpy as np

from .policy_engine import PolicySpec


_FRAME_MS = 50.0
_MIN_HIT_RATE = 0.80
_MIN_GAIN = 0.02
_HIT_RATE_REASON = "replay_hit_rate_below_80pct"
_ARMS = ("A0_rule", "A1_heuristic_cpg", "A2_vlm_cpg", "A3_role_permuted")
_COMPARISONS = (("A1_vs_A0", 1, 0), ("A2_vs_A1", 2, 1), ("A2_vs_A3", 2, 3))


@dataclass(frozen=True)
class RoleBinding:
    """An entity's semantic label and independently established affordance class."""

    role: str
    affordance_class: str


@dataclass(frozen=True)
class RoleBoundPolicySpec:
    """Keep semantic bindings outside the executable PolicySpec and safety path."""

    policy_spec: PolicySpec
    role_bindings: Mapping[str, RoleBinding]

    def __post_init__(self) -> None:
        object.__setattr__(self, "role_bindings", MappingProxyType(dict(self.role_bindings)))


def permute_roles_within_affordance(
    spec: RoleBoundPolicySpec, *, seed: int = 0,
) -> RoleBoundPolicySpec:
    """Apply a seeded bijection of distinct labels in each affordance class.

    Repeated bindings of a label share its replacement. A shuffled cycle moves
    every distinct label in classes with two or more roles. The policy object,
    entity IDs and independently measured affordance classes are preserved.
    """
    roles_by_class: dict[str, set[str]] = defaultdict(set)
    for binding in spec.role_bindings.values():
        roles_by_class[binding.affordance_class].add(binding.role)

    if not _nonnegative_int(seed):
        raise ValueError("seed must be a nonnegative integer")
    rng = Random(int(seed))
    permutations = {}
    for affordance_class, roles in sorted(roles_by_class.items()):
        cycle = sorted(roles)
        rng.shuffle(cycle)
        permutations[affordance_class] = dict(zip(cycle, cycle[1:] + cycle[:1]))

    return replace(spec, role_bindings={
        entity_id: replace(binding, role=permutations[binding.affordance_class][binding.role])
        for entity_id, binding in spec.role_bindings.items()
    })


def _nonnegative_int(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def _nonempty_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _replay_context(game_id: str, scene_bucket_hash: str | int) -> tuple[str, str | int]:
    if not _nonempty_text(game_id):
        raise ValueError("game_id must be a nonempty string")
    if not (_nonempty_text(scene_bucket_hash) or _nonnegative_int(scene_bucket_hash)):
        raise ValueError("scene_bucket_hash must be a nonempty string or nonnegative integer")
    return game_id, scene_bucket_hash


def _replay_key(
    game_id: str, scene_bucket_hash: str | int, request_fingerprint: str | int,
) -> tuple[str, str | int, str | int]:
    context = _replay_context(game_id, scene_bucket_hash)
    if not (_nonempty_text(request_fingerprint) or _nonnegative_int(request_fingerprint)):
        raise ValueError("request_fingerprint must be a nonempty string or nonnegative integer")
    return (*context, request_fingerprint)


@dataclass(frozen=True)
class ReplayRecord:
    """A policy and its measured compile latency for a single replay key."""

    game_id: str
    scene_bucket_hash: str | int
    request_fingerprint: str | int
    spec: PolicySpec | RoleBoundPolicySpec
    recorded_latency_ms: float

    def __post_init__(self) -> None:
        _replay_key(*self.key)
        if not isfinite(self.recorded_latency_ms) or self.recorded_latency_ms <= 0:
            raise ValueError("recorded_latency_ms must be finite and positive")

    @property
    def key(self) -> tuple[str, str | int, str | int]:
        return self.game_id, self.scene_bucket_hash, self.request_fingerprint


@dataclass(frozen=True)
class ReplayDelivery:
    record: ReplayRecord
    issued_frame: int
    deliver_at_frame: int
    exact: bool


class ReplaySpecStore:
    """Index recorded specs and schedule delivery for one arm of one episode.

    Supply the current scene to deliver on each frame or scene transition so
    that leaving a scene cancels its pending work, including on a later revisit.
    Use independent stores for episodes and arms. A3 can use the same records
    as A2 with role_permutation_seed set. Incoming keys are supplied by the
    caller using the same scene and fingerprint encodings as the recordings.

    Text fingerprints match exactly. Integer fingerprints may encode bitwise
    similarity when the caller opts into a maximum Hamming distance. A fallback
    requires a unique nearest record within that radius in the same scene bucket.
    """

    def __init__(
        self, records: Iterable[ReplayRecord] = (), *, max_fingerprint_distance: int = 0,
        role_permutation_seed: int | None = None,
    ) -> None:
        if not _nonnegative_int(max_fingerprint_distance):
            raise ValueError("max_fingerprint_distance must be a nonnegative integer")
        self._max_distance = int(max_fingerprint_distance)
        self._records: dict[tuple[str, str | int, str | int], ReplayRecord] = {}
        self._numeric_records: dict[tuple[str, str | int], list[ReplayRecord]] = defaultdict(list)
        for record in records:
            if record.key in self._records:
                raise ValueError(f"Duplicate replay key: {record.key!r}")
            if role_permutation_seed is not None:
                if not isinstance(record.spec, RoleBoundPolicySpec):
                    raise ValueError("A3 replay requires role-bound policy specs")
                record = replace(record, spec=permute_roles_within_affordance(
                    record.spec, seed=role_permutation_seed,
                ))
            self._records[record.key] = record
            if self._max_distance and isinstance(record.request_fingerprint, Integral):
                self._numeric_records[record.key[:2]].append(record)

        self._pending: list[tuple[int, int, ReplayDelivery]] = []
        self._context: tuple[str, str | int] | None = None
        self._frame = -1
        self._exact_hits = 0
        self._fallback_hits = 0
        self._miss_count = 0

    def _advance(self, context: tuple[str, str | int], frame: int) -> None:
        if not _nonnegative_int(frame) or frame < self._frame:
            raise ValueError("Replay frames must be nonnegative and nondecreasing")
        if context != self._context:
            self._pending.clear()
            self._context = context
        self._frame = frame

    def _nearest_record(
        self, context: tuple[str, str | int], fingerprint: str | int,
    ) -> ReplayRecord | None:
        if not self._max_distance or not isinstance(fingerprint, Integral):
            return None
        best = None
        best_distance = self._max_distance + 1
        for candidate in self._numeric_records.get(context, ()):
            distance = (int(candidate.request_fingerprint) ^ int(fingerprint)).bit_count()
            if distance < best_distance:
                best, best_distance = candidate, distance
            elif distance == best_distance:
                best = None
        return best

    def issue(
        self, game_id: str, scene_bucket_hash: str | int, request_fingerprint: str | int,
        *, issued_frame: int,
    ) -> int | None:
        """Queue a matched spec and return its arrival frame, or record a miss."""
        key = _replay_key(game_id, scene_bucket_hash, request_fingerprint)
        self._advance(key[:2], issued_frame)
        record = self._records.get(key)
        exact = record is not None
        if exact:
            self._exact_hits += 1
        else:
            record = self._nearest_record(key[:2], request_fingerprint)
            if record is None:
                self._miss_count += 1
                return None
            self._fallback_hits += 1

        arrival = int(issued_frame) + max(1, ceil(record.recorded_latency_ms / _FRAME_MS))
        delivery = ReplayDelivery(record, int(issued_frame), arrival, exact)
        heappush(self._pending, (arrival, self._exact_hits + self._fallback_hits, delivery))
        return arrival

    def deliver(
        self, game_id: str, scene_bucket_hash: str | int, *, frame: int,
    ) -> tuple[ReplayDelivery, ...]:
        """Drain the available results for the current scene in arrival order."""
        self._advance(_replay_context(game_id, scene_bucket_hash), frame)
        results = []
        while self._pending and self._pending[0][0] <= frame:
            results.append(heappop(self._pending)[2])
        return tuple(results)

    def stats(self) -> dict:
        """Count all lookup attempts, including misses and delayed scene changes."""
        hits = self._exact_hits + self._fallback_hits
        attempts = hits + self._miss_count
        rate = hits / attempts if attempts else 0.0
        valid = rate >= _MIN_HIT_RATE
        return {
            "exact_hits": self._exact_hits,
            "fallback_hits": self._fallback_hits,
            "miss_count": self._miss_count,
            "replay_hit_rate": rate,
            "valid": valid,
            "reason": None if valid else _HIT_RATE_REASON,
        }


@dataclass(frozen=True)
class AblationRun:
    """One episode in the matched game/seed grid."""

    arm: str
    game_id: str
    family: str
    seed: int
    normalized_score: float
    raw_score: float
    gameover_count: int
    replay_hit_rate: float

    def __post_init__(self) -> None:
        if self.arm not in _ARMS:
            raise ValueError(f"Unknown ablation arm: {self.arm!r}")
        if not (_nonempty_text(self.game_id) and _nonempty_text(self.family)):
            raise ValueError("game_id and family must be nonempty strings")
        if not (_nonnegative_int(self.seed) and _nonnegative_int(self.gameover_count)):
            raise ValueError("seed and gameover_count must be nonnegative integers")
        if not (isfinite(self.normalized_score) and isfinite(self.raw_score)):
            raise ValueError("Scores must be finite")
        if not 0.0 <= self.replay_hit_rate <= 1.0:
            raise ValueError("replay_hit_rate must be in [0, 1]")


def _family_bootstrap(
    deltas: np.ndarray, family_indices: np.ndarray, family_count: int, n_boot: int, seed: int,
) -> np.ndarray:
    cluster_sums = np.zeros((family_count, deltas.shape[1]))
    np.add.at(cluster_sums, family_indices, deltas)
    cluster_sizes = np.bincount(family_indices, minlength=family_count)
    rng = np.random.default_rng(seed)
    samples = np.empty((n_boot, deltas.shape[1]))
    batch_size = max(1, 65_536 // family_count)
    for start in range(0, n_boot, batch_size):
        stop = min(start + batch_size, n_boot)
        drawn = rng.integers(family_count, size=(stop - start, family_count))
        samples[start:stop] = cluster_sums[drawn].sum(axis=1) / cluster_sizes[drawn].sum(axis=1)[:, None]
    return np.quantile(samples, (0.025, 0.975), axis=0)


def evaluate_four_arm_ablation(
    records: Iterable[AblationRun | Mapping[str, object]], *, n_boot: int = 10_000, seed: int = 0,
) -> dict:
    """Evaluate complete four-arm seed blocks with equal weight per game.

    Average each game's paired seeds first. Resample whole families with
    replacement and pool their games for percentile intervals. Win/tie/loss,
    the mean of the worst decile (rounded up), and game-over deltas use the
    per-game averages. The two replay arms must meet the coverage threshold on
    every episode. Their minimum rate is reported and all scores stay paired.
    Ties allow for floating-point noise around zero.
    """
    if not _nonnegative_int(n_boot) or n_boot == 0:
        raise ValueError("n_boot must be a positive integer")
    if not _nonnegative_int(seed):
        raise ValueError("seed must be a nonnegative integer")

    pairs: dict[tuple[str, int], dict[str, AblationRun]] = defaultdict(dict)
    families: dict[str, str] = {}
    replay_rates = []
    duplicate = False
    for record in records:
        run = record if isinstance(record, AblationRun) else AblationRun(**record)
        if families.setdefault(run.game_id, run.family) != run.family:
            raise ValueError(f"Inconsistent family for game {run.game_id!r}")
        group = pairs[run.game_id, run.seed]
        duplicate |= run.arm in group
        group[run.arm] = run
        if run.arm in _ARMS[2:]:
            replay_rates.append(run.replay_hit_rate)

    replay_rate = min(replay_rates, default=0.0)
    invalid_reasons = []
    if replay_rates and replay_rate < _MIN_HIT_RATE:
        invalid_reasons.append(_HIT_RATE_REASON)
    if not pairs:
        invalid_reasons.append("no_records")
    if duplicate:
        invalid_reasons.append("duplicate_pairing")
    if any(len(group) != len(_ARMS) for group in pairs.values()):
        invalid_reasons.append("incomplete_pairing")

    comparisons = {}
    report = {
        "valid": not invalid_reasons,
        "reason": invalid_reasons[0] if invalid_reasons else None,
        "replay_hit_rate": replay_rate,
        "promote_vlm_online": False,
        "rejection_reasons": invalid_reasons,
        "floor_effect_warning": False,
        "comparisons": comparisons,
    }
    if not pairs or duplicate or "incomplete_pairing" in invalid_reasons:
        return report

    by_game = defaultdict(list)
    for (game_id, _), group in sorted(pairs.items()):
        by_game[game_id].append(group)

    game_scores = np.array([
        [fmean(group[arm].normalized_score for group in groups) for arm in _ARMS]
        for groups in by_game.values()
    ])
    gameovers = np.array([
        [fmean(group[arm].gameover_count for group in groups) for arm in _ARMS]
        for groups in by_game.values()
    ])
    _, left_arms, right_arms = zip(*_COMPARISONS)
    score_deltas = game_scores[:, left_arms] - game_scores[:, right_arms]
    gameover_deltas = gameovers[:, left_arms] - gameovers[:, right_arms]
    family_ids = {family: index for index, family in enumerate(sorted(set(families.values())))}
    family_indices = np.array([family_ids[families[game_id]] for game_id in by_game])
    cis = _family_bootstrap(score_deltas, family_indices, len(family_ids), n_boot, seed)
    tail_count = ceil(len(by_game) / 10)
    rejection_reasons = list(invalid_reasons)

    for index, (name, _, _) in enumerate(_COMPARISONS):
        deltas = score_deltas[:, index]
        ties = np.isclose(deltas, 0.0, rtol=0.0, atol=1e-12)
        tie = int(ties.sum())
        tie_rate = tie / len(deltas)
        mean = fmean(deltas)
        if isclose(mean, _MIN_GAIN, rel_tol=0.0, abs_tol=4 * ulp(1.0)):
            mean = _MIN_GAIN
        ci_low, ci_high = map(float, cis[:, index])
        comparisons[name] = {
            "mean": mean,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "win": int(((deltas > 0) & ~ties).sum()),
            "tie": tie,
            "loss": int(((deltas < 0) & ~ties).sum()),
            "tie_rate": tie_rate,
            "floor_effect_warning": tie_rate > 0.50,
            "worst_10_percent": fmean(np.partition(deltas, tail_count - 1)[:tail_count]),
            "gameover_delta": fmean(gameover_deltas[:, index]),
        }
        if index == 0:
            continue
        if not (isfinite(mean) and mean >= _MIN_GAIN):
            rejection_reasons.append(f"{name}_mean_below_0.02")
        if not (isfinite(ci_low) and ci_low > 0.0):
            rejection_reasons.append(f"{name}_ci_low_not_positive")

    report["rejection_reasons"] = rejection_reasons
    report["promote_vlm_online"] = not rejection_reasons
    report["floor_effect_warning"] = any(comp["floor_effect_warning"] for comp in comparisons.values())
    return report
