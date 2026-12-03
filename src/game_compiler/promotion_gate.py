"""Formal challenger promotion gate for Stage 1 CPG v3 and Stage 2 gameplay reports.

The comparison unit is one ``(game, run)`` pair. Screenshots inside a run are never
treated as independent samples. Each game contributes one vote: the mean of its
paired run deltas. The suite mean is the unweighted mean of those game votes.

A challenger is a different build only when its comparison-unit descriptor differs.
The descriptor is the weight revision, image processor, quantization, engine version,
KV dtype, draft model, and input/output profile. Identical or ambiguous descriptors
keep the baseline.
"""
from __future__ import annotations

import math
import hashlib
import json
import random
import statistics
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

__all__ = [
    "ARCHETYPE_REGRESSION",
    "BOOTSTRAP_REPETITIONS",
    "BOOTSTRAP_SEED",
    "ComparisonUnit",
    "HAZARD_MISS_REGRESSION_MAX",
    "KEEP_BASELINE",
    "INCONCLUSIVE_MISSING_EVIDENCE",
    "validate_comparison_identity",
    "validate_absolute_resources",
    "LATENCY_P95_RATIO_MAX",
    "MIN_GAMES",
    "NONINFERIORITY_DELTA",
    "PROMOTE_EFFICIENCY",
    "PROMOTE_SCORE",
    "SCORE_DELTA_MIN",
    "decide",
    "detect_suite",
    "parse_report",
    "state_age_stats",
]

PROMOTE_SCORE = "PROMOTE_SCORE"
PROMOTE_EFFICIENCY = "PROMOTE_EFFICIENCY"
KEEP_BASELINE = "KEEP_BASELINE"
INCONCLUSIVE_MISSING_EVIDENCE = "INCONCLUSIVE_MISSING_EVIDENCE"
VERDICTS = frozenset({PROMOTE_SCORE, PROMOTE_EFFICIENCY, KEEP_BASELINE, INCONCLUSIVE_MISSING_EVIDENCE})

SCORE_DELTA_MIN = 0.02
NONINFERIORITY_DELTA = -0.01
ARCHETYPE_REGRESSION = 0.05
LATENCY_P95_RATIO_MAX = 0.75
HAZARD_MISS_REGRESSION_MAX = 0.02
MIN_GAMES = 2
BOOTSTRAP_REPETITIONS = 2000
BOOTSTRAP_SEED = 8921
SUITES = frozenset({"wild", "forge", "cpg_v3"})
UNIT_FIELDS = (
    "model_id",
    "revision",
    "processor",
    "quantization",
    "engine_version",
    "kv_dtype",
    "draft_model",
    "io_profile",
)
_UNIT_ALIASES = {
    "model_id": ("model_id", "model_family", "model"),
    "revision": ("revision", "model_revision", "weight_revision", "weights_revision"),
    "processor": ("processor", "image_processor", "prompt_version"),
    "quantization": ("quantization",),
    "engine_version": ("observed_engine_version", "engine_version", "engine"),
    "kv_dtype": ("kv_dtype", "kv_precision"),
    "draft_model": ("draft_model",),
    "io_profile": ("io_profile",),
}
_RESOURCE_FIELDS = (
    ("peak_vram_gib", ("peak_vram_gib", "peak_gpu_gib")),
    ("peak_host_ram_gib", ("peak_host_ram_gib", "peak_ram_gib", "host_ram_gib")),
    ("cold_start_s", ("cold_start_s", "model_load_s")),
)
_SCREENSHOT_FIELDS = ("screenshot_scores", "frame_scores", "screenshots")


@dataclass(frozen=True)
class ComparisonUnit:
    """Identity of one weight, processor, quant, engine, KV, draft, and I/O profile."""

    model_id: str = ""
    revision: str = ""
    processor: str = ""
    quantization: str = ""
    engine_version: str = ""
    kv_dtype: str = ""
    draft_model: str = ""
    io_profile: str = ""

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> ComparisonUnit:
        source = payload if isinstance(payload, Mapping) else {}
        nested = source.get("comparison_unit")
        if isinstance(nested, Mapping):
            source = {**source, **nested}
        values = []
        for field in UNIT_FIELDS:
            text = ""
            for alias in _UNIT_ALIASES[field]:
                if alias not in source:
                    continue
                raw = source[alias]
                if field == "draft_model" and raw is None:
                    text = "none"  # An explicit no-draft route is an identity.
                    break
                if isinstance(raw, str) and raw.strip():
                    text = raw.strip()
                    break
                if field == "processor" and isinstance(raw, Mapping):
                    hashes = raw.get("sha256")
                    if isinstance(hashes, Mapping) and hashes and all(
                        isinstance(k, str) and isinstance(v, str) and len(v) == 64
                        and all(c in "0123456789abcdef" for c in v.lower()) for k, v in hashes.items()
                    ):
                        text = "sha256:" + hashlib.sha256(json.dumps(dict(hashes), sort_keys=True,
                            separators=(",", ":")).encode()).hexdigest()
                        break
                if field == "io_profile" and isinstance(raw, Mapping) and raw:
                    text = json.dumps(dict(raw), sort_keys=True, separators=(",", ":"), allow_nan=False)
                    break
            if field == "io_profile" and not text:
                inputs, outputs = source.get("input_config"), source.get("output_config")
                if isinstance(inputs, Mapping) and inputs and isinstance(outputs, Mapping) and outputs:
                    text = json.dumps({"input": dict(inputs), "output": dict(outputs)}, sort_keys=True,
                                      separators=(",", ":"), allow_nan=False)
            values.append(text)
        return cls(*values)

    def as_dict(self) -> dict[str, str]:
        return asdict(self)

    @property
    def complete(self) -> bool:
        return all(getattr(self, field) for field in UNIT_FIELDS)


def comparison_unit_relation(baseline: ComparisonUnit, challenger: ComparisonUnit) -> str:
    """Return identical, distinct, or ambiguous.

    A blank field does not match another blank field into a shared identity.
    Promotion requires a proven difference, so two partial copies of the same
    filled-in fields stay ambiguous.
    """
    pairs = [(getattr(baseline, field), getattr(challenger, field)) for field in UNIT_FIELDS]
    if all(left and left == right for left, right in pairs):
        return "identical"
    if any(left != right and (left or right) for left, right in pairs):
        return "distinct"
    return "ambiguous"


def state_age_stats(completions: Sequence[Mapping[str, Any] | Any]) -> dict[str, Any]:
    """Summarize plan age from CompilerController completion telemetry.

    ``state_age_frames = observed_frame - issued_frame``. The controller records
    those frames on every consumed completion, including rows whose status is
    ``stale`` or ``expired``. Percentiles use the nearest-rank method.
    """
    ages: list[float] = []
    stale = expired = 0
    for row in completions:
        issued = _lookup(row, "issued_frame")
        observed = _lookup(row, "observed_frame")
        if isinstance(issued, bool) or isinstance(observed, bool):
            raise ValueError("completion frames must be integers")
        if not isinstance(issued, int) or not isinstance(observed, int):
            raise ValueError("completion is missing integer issued_frame or observed_frame")
        ages.append(float(observed - issued))
        status = _lookup(row, "status")
        if status == "stale":
            stale += 1
        elif status == "expired":
            expired += 1
    count = len(ages)
    return {
        "count": count,
        "state_age_frames": {
            "p50": nearest_rank(ages, 0.50),
            "p95": nearest_rank(ages, 0.95),
            "max": max(ages) if ages else None,
        },
        "stale_count": stale,
        "expired_count": expired,
        "stale_rate": stale / count if count else None,
        "expired_rate": expired / count if count else None,
    }


def nearest_rank(values: Sequence[float], quantile: float) -> float | None:
    """Nearest-rank percentile. Rank is ``ceil(q * n)`` on the sorted sample."""
    if not values:
        return None
    if not 0 < quantile <= 1:
        raise ValueError("quantile must be in (0, 1]")
    ordered = sorted(float(value) for value in values)
    rank = math.ceil(quantile * len(ordered))
    return ordered[max(0, rank - 1)]


def detect_suite(payload: Mapping[str, Any], *, name: str = "") -> str:
    body = _unwrap_model(payload)
    hinted = body.get("suite") or payload.get("suite")
    if hinted in SUITES:
        return str(hinted)
    profile = str(body.get("profile") or payload.get("profile") or "")
    blob = f"{profile} {name}".casefold()
    if "arms" in body or str(body.get("prompt_version", "")).startswith("cpg_v3"):
        return "cpg_v3"
    if "wild" in blob:
        return "wild"
    if "forge" in blob or "blindspot" in blob:
        return "forge"
    if any(key in body for key in ("results", "runs", "games")):
        return "wild"
    raise ValueError("cannot detect suite; pass --suite wild|forge|cpg_v3")


def parse_report(payload: Mapping[str, Any] | list[Any], *, suite: str, source: str = "") -> EvalReport:
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}")
    if isinstance(payload, list):
        payload = {"results": payload}
    if not isinstance(payload, Mapping):
        raise ValueError("report must be a JSON object or a list of runs")
    body = _unwrap_model(payload)
    if isinstance(body.get("screenshots"), list) and not any(key in body for key in ("runs", "results", "games", "arms")):
        raise ValueError("screenshot rows are not a comparison unit; aggregate them to (game, run) first")
    runs, ignored = _extract_runs(body)
    all_records = _cpg_records(body) if "arms" in body else ()
    hazard_records = _arm_records(body, "som") or _arm_records(body, "plain")
    raw_rows, _row_screens = _gameplay_rows(body)
    derived_generation = _error_rate(all_records, "generation_error")
    if derived_generation is None:
        derived_generation = _error_rate(raw_rows, "generation_error")
    derived_illegal = _illegal_rate(all_records)
    if derived_illegal is None:
        derived_illegal = _illegal_rate(raw_rows)
    return EvalReport(
        suite=suite,
        source=source,
        unit=ComparisonUnit.from_mapping(body),
        runs=tuple(runs),
        generation_error_rate=_merge_rate(body, "generation_error_rate", derived_generation),
        illegal_binding_rate=_merge_rate(body, "illegal_binding_rate", derived_illegal),
        fatal_runtime_errors=_fatal_count(body, runs),
        hazard_miss_rate=_hazard_miss(body, hazard_records),
        peak_vram_gib=_first_number(body, _RESOURCE_FIELDS[0][1]),
        peak_host_ram_gib=_first_number(body, _RESOURCE_FIELDS[1][1]),
        cold_start_s=_first_number(body, _RESOURCE_FIELDS[2][1]),
        screenshot_rows_ignored=ignored,
        completions=_completion_rows(body),
        p0_max_ms=_first_number(body, ("p0_max_ms", "step_max_ms")),
        p0_p95_ms=_first_number(body, ("p0_p95_ms", "step_p95_ms")),
        wall_clock_s=_first_number(body, ("wall_clock_s", "total_wall_s", "total_wall_clock_s", "evaluation_wall_s")),
        quality_arm="som" if "arms" in body and _arm_records(body, "som") else ("plain" if "arms" in body else ""),
        run_identity=(body.get("run_identity") if isinstance(body.get("run_identity"), Mapping)
                      else body.get("identity") if isinstance(body.get("identity"), Mapping) else body),
    )


@dataclass(frozen=True)
class EvalRun:
    game_key: str
    run_key: str
    normalized_score: float
    archetype: str | None
    latencies_ms: tuple[float, ...]
    screenshot_rows: int


@dataclass(frozen=True)
class EvalReport:
    suite: str
    source: str
    unit: ComparisonUnit
    runs: tuple[EvalRun, ...]
    generation_error_rate: float | None
    illegal_binding_rate: float | None
    fatal_runtime_errors: int | None
    hazard_miss_rate: float | None
    peak_vram_gib: float | None
    peak_host_ram_gib: float | None
    cold_start_s: float | None
    screenshot_rows_ignored: int
    completions: tuple[Any, ...]
    quality_arm: str
    p0_max_ms: float | None = None
    p0_p95_ms: float | None = None
    wall_clock_s: float | None = None
    run_identity: Mapping[str, Any] | None = None


def decide(
    baseline: Mapping[str, Any] | list[Any],
    challenger: Mapping[str, Any] | list[Any],
    *,
    suite: str | None = None,
    baseline_name: str = "baseline",
    challenger_name: str = "challenger",
    bootstrap_repetitions: int = BOOTSTRAP_REPETITIONS,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Apply the three-way promotion policy and return a JSON-ready decision."""
    if type(bootstrap_repetitions) is not int or bootstrap_repetitions < 1:
        raise ValueError("bootstrap_repetitions must be a positive integer")
    if type(bootstrap_seed) is not int or bootstrap_seed < 0:
        raise ValueError("bootstrap_seed must be a nonnegative integer")
    chosen = suite or _agree_suite(baseline, challenger, baseline_name, challenger_name)
    base = parse_report(baseline, suite=chosen, source=baseline_name)
    chall = parse_report(challenger, suite=chosen, source=challenger_name)
    return _decision(base, chall, bootstrap_repetitions=bootstrap_repetitions, bootstrap_seed=bootstrap_seed)


def paired_improvement(lower_ci: float | None, wins_dominate: bool) -> bool:
    """Paired evidence: lower CI strictly positive, or game-level wins dominate."""
    return (lower_ci is not None and lower_ci > 0.0) or wins_dominate


def wins_dominate(wins: int, losses: int) -> bool:
    decisive = wins + losses
    return wins >= 2 and wins > losses and 3 * wins >= 2 * decisive


def validate_comparison_identity(baseline: EvalReport, challenger: EvalReport) -> dict[str, Any]:
    """Require both route identity and the artifact actually evaluated.

    A microbenchmark can describe an engine but cannot certify a shipped ZIP,
    a full-game P0 bound, or the 9-hour run. Old reports remain inconclusive until
    the missing provenance is supplied from an actual isolated evaluation.
    """
    missing = [f"{label}.{name}" for label, report in (("baseline", baseline), ("challenger", challenger))
               for name in UNIT_FIELDS if not getattr(report.unit, name)]
    required = ("harness_commit", "bundle_source_commit", "bundle_sha256", "runtime_files_sha256",
                "model_revision", "processor_sha", "engine_binary_sha", "wheel_lock_sha", "route_config_sha")
    for label, report in (("baseline", baseline), ("challenger", challenger)):
        identity = report.run_identity or {}
        for name in required:
            value = identity.get(name)
            normalized = value.strip().lower() if isinstance(value, str) else ""
            lengths = {40, 64} if name in {"harness_commit", "bundle_source_commit", "model_revision"} else {64}
            # Branch names, mutable tags, placeholders and malformed digests
            # cannot identify the bytes that ran, even if they are nonempty.
            if len(normalized) not in lengths or any(c not in "0123456789abcdef" for c in normalized):
                missing.append(f"{label}.run_identity.{name}")
        if not isinstance(identity.get("flags"), Mapping):
            missing.append(f"{label}.run_identity.flags")
        if type(identity.get("seed")) is not int:
            missing.append(f"{label}.run_identity.seed")
        if type(identity.get("cadence")) is not int or identity.get("cadence", 0) < 1:
            missing.append(f"{label}.run_identity.cadence")
    left, right = baseline.run_identity or {}, challenger.run_identity or {}
    mismatched = [key for key in ("harness_commit", "seed", "cadence")
                  if key in left and key in right and left[key] != right[key]]
    return {"pass": not missing and not mismatched, "missing": missing, "mismatched": mismatched}


def validate_absolute_resources(report: EvalReport) -> dict[str, Any]:
    """Absolute deployment limits apply to score and efficiency promotion alike.

    P95 may prove an overrun, but cannot certify a hard per-step maximum. A
    measured p0_max_ms is therefore required for promotion. None stays unknown.
    """
    values = {"peak_vram_gib": report.peak_vram_gib,
              "p0_max_ms": report.p0_max_ms, "wall_clock_s": report.wall_clock_s}
    limits = {"peak_vram_gib": 95.0, "p0_max_ms": 130.0, "wall_clock_s": 32400.0}
    missing = [key for key, value in values.items() if value is None or value < 0 or not math.isfinite(value)]
    failed = [f"absolute_{key}" for key, value in values.items()
              if value is not None and (value >= limits[key] if key == "p0_max_ms" else value > limits[key])]
    if report.p0_p95_ms is not None and report.p0_p95_ms >= 130.0 and "absolute_p0_max_ms" not in failed:
        failed.append("absolute_p0_max_ms")
    warnings = ["planned_vram_headroom_below_10_gib"] if report.peak_vram_gib is not None and report.peak_vram_gib > 85 else []
    return {"pass": not missing and not failed, "missing": missing, "failed": failed,
            "warnings": warnings, "values": values, "limits": limits}


def _decision(baseline: EvalReport, challenger: EvalReport, *, bootstrap_repetitions: int, bootstrap_seed: int) -> dict[str, Any]:
    identity = validate_comparison_identity(baseline, challenger)
    absolute = {"baseline": validate_absolute_resources(baseline),
                "challenger": validate_absolute_resources(challenger)}
    missing_evidence = identity["missing"] + [f"{label}.{key}" for label, gate in absolute.items() for key in gate["missing"]]
    for label, report in (("baseline", baseline), ("challenger", challenger)):
        for metric in ("generation_error_rate", "illegal_binding_rate", "fatal_runtime_errors"):
            if getattr(report, metric) is None:
                missing_evidence.append(f"{label}.{metric}")
    absolute_failed = sorted({key for gate in absolute.values() for key in gate["failed"]})
    pairing = _pair(baseline.runs, challenger.runs)
    relation = comparison_unit_relation(baseline.unit, challenger.unit)
    game_deltas = [row["delta"] for row in pairing["per_game"]]
    ci = _bootstrap_ci(game_deltas, bootstrap_repetitions, bootstrap_seed)
    lower = ci[0] if ci is not None else None
    wins, ties, losses = pairing["wins"], pairing["ties"], pairing["losses"]
    dominate = wins_dominate(wins, losses)
    paired_ok = paired_improvement(lower, dominate)
    archetypes = _archetype_slice(pairing["per_game"])
    hard = _hard_gates(baseline, challenger)
    latency = _latency(baseline, challenger)
    resources_ok, resource_code, resource_compared = _resources(baseline, challenger)
    mean = pairing["mean_normalized_delta"]

    shared: list[str] = list(absolute_failed)
    if identity["mismatched"]:
        shared.append("comparison_identity_mismatch")
    if missing_evidence:
        shared.append("missing_required_evidence")
    if not hard["pass"]:
        shared.extend(hard["failed"])
    if relation == "identical":
        shared.append("identical_comparison_unit")
    elif relation == "ambiguous":
        shared.append("comparison_unit_ambiguous")
    if not pairing["complete"]:
        shared.append("incomplete_pairing")
    if pairing["games"] < MIN_GAMES:
        shared.append("insufficient_games")

    score_failed = list(shared)
    if mean is None or mean < SCORE_DELTA_MIN - 1e-9:
        score_failed.append("score_delta_below_threshold")
    if not paired_ok:
        score_failed.append("paired_evidence_insufficient")
    if archetypes["regressed"]:
        score_failed.append("archetype_regression")
    elif not archetypes["measured"]:
        score_failed.append("archetype_unmeasured")

    efficiency_failed = list(shared)
    if archetypes["regressed"]:
        efficiency_failed.append("archetype_regression")
    if mean is None or mean < NONINFERIORITY_DELTA - 1e-9:
        efficiency_failed.append("noninferiority_failed")
    if not latency["reduction_met"]:
        efficiency_failed.append(latency["failure"])
    if not resources_ok:
        efficiency_failed.append(resource_code)

    score_ok = not score_failed
    efficiency_ok = not efficiency_failed
    if missing_evidence and not absolute_failed:
        verdict = INCONCLUSIVE_MISSING_EVIDENCE
    elif score_ok:
        verdict = PROMOTE_SCORE
    elif efficiency_ok:
        verdict = PROMOTE_EFFICIENCY
    else:
        verdict = KEEP_BASELINE
    blocked = [] if verdict in {PROMOTE_SCORE, PROMOTE_EFFICIENCY} else sorted(set(score_failed + efficiency_failed))
    return {
        "verdict": verdict,
        "blocked_by": blocked,
        "missing_evidence": missing_evidence,
        "identity_gate": identity,
        "absolute_resources": absolute,
        "policy": {
            "unit_of_analysis": "(game, run)",
            "aggregation": "equal_weight_per_game_mean_of_paired_run_deltas",
            "screenshot_rows_are_not_samples": True,
            "score_delta_min": SCORE_DELTA_MIN,
            "noninferiority_delta": NONINFERIORITY_DELTA,
            "archetype_regression": ARCHETYPE_REGRESSION,
            "latency_p95_ratio_max": LATENCY_P95_RATIO_MAX,
            "hazard_miss_regression_max": HAZARD_MISS_REGRESSION_MAX,
            "min_games": MIN_GAMES,
            "bootstrap_repetitions": bootstrap_repetitions,
            "bootstrap_seed": bootstrap_seed,
        },
        "comparison_units": {
            "baseline": baseline.unit.as_dict(),
            "challenger": challenger.unit.as_dict(),
            "relation": relation,
            "complete": baseline.unit.complete and challenger.unit.complete,
        },
        "pairing": {
            "games": pairing["games"],
            "paired_runs": pairing["paired_runs"],
            "unmatched_runs": pairing["unmatched_runs"],
            "complete": pairing["complete"],
            "screenshot_rows_ignored": baseline.screenshot_rows_ignored + challenger.screenshot_rows_ignored,
        },
        "scores": {
            "baseline_mean": _round(pairing["baseline_mean"]),
            "challenger_mean": _round(pairing["challenger_mean"]),
            "mean_normalized_delta": _round(mean),
            "per_game": [
                {**row, "baseline_mean": _round(row["baseline_mean"]), "challenger_mean": _round(row["challenger_mean"]),
                 "delta": _round(row["delta"])}
                for row in pairing["per_game"]
            ],
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "paired_wins_dominate": dominate,
            "paired_bootstrap_95_ci": [_round(ci[0]), _round(ci[1])] if ci is not None else None,
            "paired_lower_ci_positive": lower is not None and lower > 0.0,
            "wilcoxon": _round_wilcoxon(_wilcoxon(game_deltas)),
        },
        "archetypes": {
            "measured": archetypes["measured"],
            "deltas": {key: _round(value) for key, value in archetypes["deltas"].items()},
            "regressed": list(archetypes["regressed"]),
        },
        "hard_gates": hard,
        "latency": {
            **{key: _round(latency[key]) for key in ("baseline_p95_ms", "challenger_p95_ms", "ratio")},
            "baseline_valid_requests": latency["baseline_valid_requests"],
            "challenger_valid_requests": latency["challenger_valid_requests"],
            "reduction_met": latency["reduction_met"],
            "source": latency["source"],
        },
        "stability": {
            "reliability_non_degraded": hard["pass"] and challenger.fatal_runtime_errors <= baseline.fatal_runtime_errors,
            "resource_non_degraded": resources_ok,
            "resource_compared": resource_compared,
        },
        "score_path": {"eligible": score_ok, "failed": score_failed},
        "efficiency_path": {"eligible": efficiency_ok, "failed": efficiency_failed},
        "state_age": {
            "baseline": state_age_stats(baseline.completions) if baseline.completions else None,
            "challenger": state_age_stats(challenger.completions) if challenger.completions else None,
        },
        "quality_arm": challenger.quality_arm or baseline.quality_arm,
        "suite": baseline.suite,
        "sources": {"baseline": baseline.source, "challenger": challenger.source},
    }


def _pair(baseline: Sequence[EvalRun], challenger: Sequence[EvalRun]) -> dict[str, Any]:
    base = _index_runs(baseline)
    chall = _index_runs(challenger)
    base_games = {game for game, _ in base}
    chall_games = {game for game, _ in chall}
    games = sorted(base_games & chall_games)
    complete = base_games == chall_games and bool(games)
    per_game = []
    paired_runs = 0
    for game in games:
        base_keys = {run for owner, run in base if owner == game}
        chall_keys = {run for owner, run in chall if owner == game}
        if base_keys != chall_keys:
            complete = False
        matched = sorted(base_keys & chall_keys)
        if not matched:
            complete = False
            continue
        base_scores = [base[game, run].normalized_score for run in matched]
        chall_scores = [chall[game, run].normalized_score for run in matched]
        base_mean = statistics.fmean(base_scores)
        chall_mean = statistics.fmean(chall_scores)
        labels = {base[game, run].archetype for run in matched} | {chall[game, run].archetype for run in matched}
        labels.discard(None)
        archetype = next(iter(labels)) if len(labels) == 1 else None
        per_game.append({
            "game": game,
            "runs": len(matched),
            "archetype": archetype,
            "baseline_mean": base_mean,
            "challenger_mean": chall_mean,
            "delta": chall_mean - base_mean,
        })
        paired_runs += len(matched)
    unmatched = len(base.keys() - chall.keys()) + len(chall.keys() - base.keys())
    if not per_game:
        return {
            "games": 0, "paired_runs": 0, "unmatched_runs": unmatched, "complete": False, "per_game": [],
            "baseline_mean": None, "challenger_mean": None, "mean_normalized_delta": None,
            "wins": 0, "ties": 0, "losses": 0,
        }
    wins = ties = losses = 0
    for row in per_game:
        if row["delta"] > 1e-12:
            wins += 1
        elif row["delta"] < -1e-12:
            losses += 1
        else:
            ties += 1
    return {
        "games": len(per_game),
        "paired_runs": paired_runs,
        "unmatched_runs": unmatched,
        "complete": complete and len(per_game) == len(games),
        "per_game": per_game,
        "baseline_mean": statistics.fmean(row["baseline_mean"] for row in per_game),
        "challenger_mean": statistics.fmean(row["challenger_mean"] for row in per_game),
        "mean_normalized_delta": statistics.fmean(row["delta"] for row in per_game),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def _index_runs(runs: Sequence[EvalRun]) -> dict[tuple[str, str], EvalRun]:
    indexed = {}
    for run in runs:
        key = (run.game_key, run.run_key)
        if key in indexed:
            raise ValueError(f"duplicate comparison key {key[0]} / {key[1]}")
        indexed[key] = run
    return indexed


def _archetype_slice(per_game: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not per_game or any(row["archetype"] is None for row in per_game):
        return {"measured": False, "deltas": {}, "regressed": []}
    grouped: dict[str, list[float]] = {}
    for row in per_game:
        grouped.setdefault(str(row["archetype"]), []).append(float(row["delta"]))
    deltas = {name: statistics.fmean(values) for name, values in sorted(grouped.items())}
    regressed = [name for name, delta in deltas.items() if delta < -ARCHETYPE_REGRESSION - 1e-9]
    return {"measured": True, "deltas": deltas, "regressed": regressed}


def _hard_gates(baseline: EvalReport, challenger: EvalReport) -> dict[str, Any]:
    failed = []
    generation = _zero_gate(baseline.generation_error_rate, challenger.generation_error_rate)
    illegal = _zero_gate(baseline.illegal_binding_rate, challenger.illegal_binding_rate)
    fatal_pass = (
        baseline.fatal_runtime_errors == 0 and challenger.fatal_runtime_errors == 0
    )
    if not generation["pass"]:
        failed.append("hard_gate_generation_error_rate")
    if not illegal["pass"]:
        failed.append("hard_gate_illegal_binding_rate")
    if not fatal_pass:
        failed.append("hard_gate_fatal_runtime_errors")
    hazard = _hazard_gate(baseline, challenger)
    if not hazard["pass"]:
        failed.append(hazard["failure"])
    return {
        "pass": not failed,
        "failed": failed,
        "generation_error_rate": generation,
        "illegal_binding_rate": illegal,
        "fatal_runtime_errors": {
            "baseline": baseline.fatal_runtime_errors,
            "challenger": challenger.fatal_runtime_errors,
            "pass": fatal_pass,
        },
        "hazard_miss_rate": hazard,
    }


def _zero_gate(baseline: float | None, challenger: float | None) -> dict[str, Any]:
    passed = baseline == 0.0 and challenger == 0.0
    return {"baseline": baseline, "challenger": challenger, "pass": passed}


def _hazard_gate(baseline: EvalReport, challenger: EvalReport) -> dict[str, Any]:
    required = baseline.suite == "cpg_v3" or challenger.suite == "cpg_v3"
    base, chall = baseline.hazard_miss_rate, challenger.hazard_miss_rate
    if base is None and chall is None and not required:
        return {
            "baseline": None, "challenger": None, "delta": None,
            "tolerance": HAZARD_MISS_REGRESSION_MAX, "applicable": False, "pass": True, "failure": "",
        }
    if base is None or chall is None:
        return {
            "baseline": base, "challenger": chall, "delta": None,
            "tolerance": HAZARD_MISS_REGRESSION_MAX, "applicable": True, "pass": False,
            "failure": "hard_gate_hazard_miss_unmeasured",
        }
    delta = chall - base
    flagged = delta > HAZARD_MISS_REGRESSION_MAX
    return {
        "baseline": base,
        "challenger": chall,
        "delta": delta,
        "tolerance": HAZARD_MISS_REGRESSION_MAX,
        "applicable": True,
        "pass": not flagged,
        "failure": "hard_gate_hazard_miss_regression" if flagged else "",
    }


def _latency(baseline: EvalReport, challenger: EvalReport) -> dict[str, Any]:
    base_samples = [value for run in baseline.runs for value in run.latencies_ms]
    chall_samples = [value for run in challenger.runs for value in run.latencies_ms]
    base = nearest_rank(base_samples, 0.95)
    chall = nearest_rank(chall_samples, 0.95)
    source = "valid_requests" if base_samples or chall_samples else "missing"
    ratio = None
    if base is not None and chall is not None and base > 0:
        ratio = chall / base
    reduction = ratio is not None and chall is not None and base is not None and chall <= base * LATENCY_P95_RATIO_MAX + 1e-9
    if base_samples and chall_samples:
        failure = "" if reduction else "latency_reduction_insufficient"
    else:
        failure = "latency_unmeasured"
        reduction = False
    return {
        "baseline_p95_ms": base,
        "challenger_p95_ms": chall,
        "ratio": ratio,
        "reduction_met": reduction,
        "source": source,
        "failure": failure,
        "baseline_valid_requests": len(base_samples),
        "challenger_valid_requests": len(chall_samples),
    }


def _resources(baseline: EvalReport, challenger: EvalReport) -> tuple[bool, str, list[str]]:
    compared = []
    degraded = False
    for label, _aliases in _RESOURCE_FIELDS:
        base = getattr(baseline, label)
        chall = getattr(challenger, label)
        if base is None and chall is None:
            continue
        compared.append(label)
        if base is None or chall is None or chall > base + 1e-9:
            degraded = True
    if not compared:
        return False, "resource_unmeasured", []
    if degraded:
        return False, "resource_degraded", compared
    return True, "", compared


def _bootstrap_ci(values: Sequence[float], repetitions: int, seed: int) -> list[float] | None:
    if len(values) < MIN_GAMES:
        return None
    rng = random.Random(seed)
    size = len(values)
    means = []
    for _ in range(repetitions):
        total = 0.0
        for _draw in range(size):
            total += values[rng.randrange(size)]
        means.append(total / size)
    means.sort()
    return [_interpolated(means, 0.025), _interpolated(means, 0.975)]


def _interpolated(ordered: Sequence[float], quantile: float) -> float:
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * quantile
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return float(ordered[low])
    weight = position - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def _wilcoxon(deltas: Sequence[float]) -> dict[str, Any] | None:
    paired = [float(delta) for delta in deltas if abs(delta) > 1e-12]
    count = len(paired)
    if count == 0:
        return {"statistic": 0.0, "n": 0, "pvalue": None, "method": "signed_rank_normal_approx"}
    order = sorted(range(count), key=lambda index: abs(paired[index]))
    ranks = [0.0] * count
    cursor = 0
    while cursor < count:
        end = cursor
        while end + 1 < count and abs(paired[order[end + 1]]) == abs(paired[order[cursor]]):
            end += 1
        average = (cursor + 1 + end + 1) / 2.0
        for index in range(cursor, end + 1):
            ranks[order[index]] = average
        cursor = end + 1
    positive = sum(ranks[index] for index in range(count) if paired[index] > 0.0)
    abs_sorted = sorted(abs(delta) for delta in paired)
    tie_term = 0
    cursor = 0
    while cursor < count:
        end = cursor
        while end + 1 < count and abs_sorted[end + 1] == abs_sorted[cursor]:
            end += 1
        span = end - cursor + 1
        if span > 1:
            tie_term += span * span * span - span
        cursor = end + 1
    mean = count * (count + 1) / 4.0
    variance = count * (count + 1) * (2 * count + 1) / 24.0 - tie_term / 48.0
    if variance <= 0.0 or positive == mean:
        zed = 0.0
        pvalue = 1.0
    else:
        zed = (positive - mean - math.copysign(0.5, positive - mean)) / math.sqrt(variance)
        pvalue = math.erfc(abs(zed) / math.sqrt(2.0))
    return {
        "statistic": positive,
        "n": count,
        "z": zed,
        "pvalue": pvalue,
        "method": "signed_rank_normal_approx",
    }


def _extract_runs(body: Mapping[str, Any]) -> tuple[list[EvalRun], int]:
    if "arms" in body and not any(key in body for key in ("runs", "results", "games")):
        return _runs_from_cpg(body)
    rows, ignored = _gameplay_rows(body)
    if not rows:
        raise ValueError("report has no (game, run) rows")
    modes = {row["mode"] for row in rows if row.get("mode") is not None}
    if len(modes) > 1:
        raise ValueError("report mixes multiple modes; pass one configuration per file")
    runs = []
    for row in rows:
        score = _number(row.get("normalized_score"))
        if score is None:
            score = _number(row.get("norm"))
        if score is None:
            raise ValueError("a run is missing a finite normalized_score")
        game = _game_key(row)
        runs.append(EvalRun(
            game, _run_key(row), score, _archetype(row), _latencies(row), int(row.get("_screenshot_rows") or 0),
        ))
    return runs, ignored


def _runs_from_cpg(body: Mapping[str, Any]) -> tuple[list[EvalRun], int]:
    records = _arm_records(body, "som") or _arm_records(body, "plain")
    if not records:
        raise ValueError("cpg report is missing arm records")
    runs = []
    ignored = 0
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("cpg record must be an object")
        truth = record.get("truth_roles") or {}
        if not isinstance(truth, Mapping) or not truth:
            raise ValueError("cpg record is missing truth_roles")
        valid = record.get("post_repair_valid")
        if valid is None:
            valid = record.get("schema_valid")
        parsed = record.get("parsed_roles") if valid else {}
        if not isinstance(parsed, Mapping):
            parsed = {}
        correct = sum(1 for mark, role in truth.items() if parsed.get(mark) == role)
        score = correct / len(truth)
        row = dict(record)
        row["normalized_score"] = score
        ignored += _screenshot_count(row)
        runs.append(EvalRun(
            _game_key(row), _run_key(row), score, _archetype(row), _latencies(row), _screenshot_count(row),
        ))
    return runs, ignored


def _gameplay_rows(body: Mapping[str, Any]) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    ignored = 0
    games = body.get("games")
    if isinstance(games, list):
        for game in games:
            if not isinstance(game, Mapping):
                raise ValueError("games entries must be objects")
            nested = game.get("runs")
            if not isinstance(nested, list):
                raise ValueError("each game entry needs a runs list")
            for run in nested:
                if not isinstance(run, Mapping):
                    raise ValueError("run entries must be objects")
                row = dict(run)
                row.setdefault("game_id", game.get("game_id"))
                if "archetype" not in row and game.get("archetype"):
                    row["archetype"] = game["archetype"]
                ignored += _screenshot_count(row)
                row["_screenshot_rows"] = _screenshot_count(row)
                rows.append(row)
        return rows, ignored
    source = body.get("runs", body.get("results"))
    if not isinstance(source, list):
        return [], 0
    for run in source:
        if not isinstance(run, Mapping):
            raise ValueError("run entries must be objects")
        row = dict(run)
        count = _screenshot_count(row)
        ignored += count
        row["_screenshot_rows"] = count
        rows.append(row)
    return rows, ignored


def _game_key(row: Mapping[str, Any]) -> str:
    game_id = row.get("game_id")
    if isinstance(game_id, str) and game_id.strip():
        return game_id.strip()
    for field in ("bucket", "archetype", "expected_model_class", "family"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError("run is missing game_id and mechanism bucket")


def _run_key(row: Mapping[str, Any]) -> str:
    if row.get("sample_id") and not (isinstance(row.get("game_id"), str) and row.get("game_id").strip()):
        return str(row["sample_id"])
    parts = []
    if row.get("seed") is not None:
        parts.append(f"seed={row['seed']}")
    if row.get("run") is not None:
        parts.append(f"run={row['run']}")
    if row.get("run_id") is not None:
        parts.append(f"run_id={row['run_id']}")
    if "mutate" in row:
        parts.append(f"mutate={int(bool(row['mutate']))}")
    if row.get("viewport") is not None:
        parts.append(f"viewport={row['viewport']}")
    if row.get("episode_frames") is not None:
        parts.append(f"frames={row['episode_frames']}")
    if row.get("sample_id") is not None:
        parts.append(f"sample={row['sample_id']}")
    if not parts:
        raise ValueError("run is missing a seed, run id, or sample id")
    return "|".join(parts)


def _archetype(row: Mapping[str, Any]) -> str | None:
    for field in ("archetype", "expected_model_class", "model_class", "family"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _latencies(row: Mapping[str, Any]) -> tuple[float, ...]:
    explicit = _number(row.get("valid_dsl_latency_ms"))
    if explicit is None:
        explicit = _number(row.get("valid_policy_latency_ms"))
    values = [] if explicit is None else [explicit]
    valid = row.get("post_repair_valid")
    if valid is None:
        valid = row.get("schema_valid", row.get("policy_valid"))
    compiled = _number(row.get("compile_ms"))
    if explicit is None and valid is True and compiled is not None and compiled >= 0:
        values.append(compiled)
    extra = row.get("valid_dsl_latencies_ms")
    if isinstance(extra, list):
        values.extend(number for item in extra if (number := _number(item)) is not None and number >= 0)
    return tuple(values)


def _fatal_count(body: Mapping[str, Any], runs: Sequence[EvalRun]) -> int | None:
    rows = [row for key in ("runs", "results") if isinstance(body.get(key), list)
            for row in body[key] if isinstance(row, Mapping)]
    if isinstance(body.get("games"), list):
        rows.extend(row for game in body["games"] if isinstance(game, Mapping)
                    and isinstance(game.get("runs"), list) for row in game["runs"] if isinstance(row, Mapping))
    observed = sum(1 for row in rows if row.get("ok") is False or row.get("error")
                   or row.get("status") == "agent_error")
    if body.get("status") == "failed":
        observed = max(observed, 1)
    explicit = body.get("fatal_runtime_errors", body.get("failures"))
    if explicit is not None:
        number = _number(explicit)
        if number is None or number < 0 or not number.is_integer():
            return None
        return max(int(number), observed)
    if observed:
        return observed
    # Zero is measured only when every episode explicitly reports success.
    # A list of scores without statuses cannot prove error-free execution.
    if rows and all(type(row.get("ok")) is bool or row.get("status") in {"ok", "agent_error"} for row in rows):
        return 0
    del runs
    return None


def _hazard_miss(body: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> float | None:
    candidates = []
    explicit = _number(body.get("hazard_miss_rate"))
    if explicit is not None:
        candidates.append(explicit)
    recall = _number(body.get("hazard_recall"))
    if recall is None:
        metrics = body.get("role_metrics")
        if isinstance(metrics, Mapping):
            recall = _number(metrics.get("hazard_recall"))
    if recall is None and isinstance(body.get("arms"), Mapping):
        for arm in body["arms"].values():
            if isinstance(arm, Mapping) and isinstance(arm.get("role_metrics"), Mapping):
                recall = _number(arm["role_metrics"].get("hazard_recall"))
                if recall is not None:
                    break
    if recall is not None:
        candidates.append(1.0 - recall)
    derived = _hazard_from_records(records)
    if derived is not None:
        candidates.append(derived)
    if not candidates:
        return None
    return max(candidates)


def _hazard_from_records(records: Sequence[Mapping[str, Any]]) -> float | None:
    support = missed = 0
    for record in records:
        truth = record.get("truth_roles") or {}
        if not isinstance(truth, Mapping):
            continue
        valid = record.get("post_repair_valid")
        if valid is None:
            valid = record.get("schema_valid", True)
        parsed = record.get("parsed_roles") if valid else {}
        if not isinstance(parsed, Mapping):
            parsed = {}
        for mark, role in truth.items():
            if role != "hazard":
                continue
            support += 1
            if parsed.get(mark) != "hazard":
                missed += 1
    if support == 0:
        return None
    return missed / support


def _cpg_records(body: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    records = []
    arms = body.get("arms")
    if isinstance(arms, Mapping):
        for name in ("plain", "som"):
            records.extend(_arm_records(body, name))
    return records


def _arm_records(body: Mapping[str, Any], arm: str) -> list[Mapping[str, Any]]:
    arms = body.get("arms")
    if not isinstance(arms, Mapping):
        return []
    payload = arms.get(arm) or {}
    records = payload.get("records") if isinstance(payload, Mapping) else None
    if not isinstance(records, list):
        return []
    return [record for record in records if isinstance(record, Mapping)]


def _error_rate(rows: Sequence[Any], field: str) -> float | None:
    present = [row for row in rows if isinstance(row, Mapping) and field in row]
    if not present:
        return None
    return sum(row.get(field) is not None for row in present) / len(present)


def _illegal_rate(records: Sequence[Mapping[str, Any]]) -> float | None:
    present = [record for record in records if isinstance(record, Mapping) and "illegal_bindings" in record]
    if not present:
        return None
    return sum(bool(record.get("illegal_bindings")) for record in present) / len(present)


def _merge_rate(body: Mapping[str, Any], field: str, derived: float | None) -> float | None:
    explicit = _number(body.get(field))
    if explicit is None:
        return derived
    if derived is None:
        return explicit
    return max(explicit, derived)


def _completion_rows(body: Mapping[str, Any]) -> tuple[Any, ...]:
    for field in ("recent_completions", "completions"):
        rows = body.get(field)
        if isinstance(rows, list):
            return tuple(rows)
    return ()


def _unwrap_model(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    models = payload.get("models")
    if (
        isinstance(models, Mapping) and models
        and "arms" not in payload and "runs" not in payload and "results" not in payload and "games" not in payload
    ):
        if len(models) != 1:
            raise ValueError("report contains multiple models; pass one model entry")
        entry = next(iter(models.values()))
        if not isinstance(entry, Mapping):
            raise ValueError("model entry must be an object")
        if "comparison_unit" in payload and "comparison_unit" not in entry:
            return {**entry, "comparison_unit": payload["comparison_unit"]}
        return entry
    return payload


def _agree_suite(baseline: Mapping[str, Any] | list[Any], challenger: Mapping[str, Any] | list[Any],
                 baseline_name: str, challenger_name: str) -> str:
    left = detect_suite(baseline if isinstance(baseline, Mapping) else {"results": baseline}, name=baseline_name)
    right = detect_suite(challenger if isinstance(challenger, Mapping) else {"results": challenger}, name=challenger_name)
    if left != right:
        raise ValueError(f"suite mismatch: {left} vs {right}; pass --suite")
    return left


def _screenshot_count(row: Mapping[str, Any]) -> int:
    total = 0
    for field in _SCREENSHOT_FIELDS:
        value = row.get(field)
        if isinstance(value, list):
            total += len(value)
    return total


def _first_number(body: Mapping[str, Any], fields: Sequence[str]) -> float | None:
    for field in fields:
        number = _number(body.get(field))
        if number is not None:
            return number
    return None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _lookup(row: Mapping[str, Any] | Any, field: str) -> Any:
    if isinstance(row, Mapping):
        return row.get(field)
    return getattr(row, field)


def _round(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def _round_wilcoxon(result: dict[str, Any] | None) -> dict[str, Any] | None:
    if result is None:
        return None
    rounded = dict(result)
    for field in ("statistic", "z", "pvalue"):
        if rounded.get(field) is not None:
            rounded[field] = _round(rounded[field])
    return rounded
