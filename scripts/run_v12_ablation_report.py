#!/usr/bin/env python3
"""Compare recorded Rule and Compiler episodes and emit a Kaggle release verdict."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gzip
import json
from math import ceil, isfinite
from pathlib import Path
import re
from statistics import fmean, median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "data")]

from game_compiler.replay_ablation import _family_bootstrap
from gga.scoring import floor_of, normalize


ARMS = ("rule", "compiler")
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
P95_LIMIT_MS = 65.0
HARD_DEADLINE_MS = 130.0
MIN_GRID_HIT_RATE = 0.99
MIN_WORST_10PCT_DELTA = -0.10
TIE_TOLERANCE = 1e-12
WAVE = re.compile(r"(?<![a-z0-9])w(?:ave[_-]?)?(\d+)(?!\d)", re.IGNORECASE)
R11_COUNTS = ("ui_escape_dispatched", "launch_probe_dispatched")
R11_FRAME = "first_verified_control_emitted_frame"
FREEZE_FIELDS = ("action_hash", "raw_current", "raw_best", "gameovers", "frames_run",
                 "first_playing_frame", "first_terminal_frame", "final_phase")


@dataclass(frozen=True)
class Capture:
    path: Path
    rows: list[dict]
    issues: list[str]


def _number(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _count(value: object) -> bool:
    return type(value) is int and value >= 0


def _wave(path: Path) -> str:
    match = WAVE.search(path.name) or WAVE.search(path.parent.name)
    return f"W{int(match[1])}" if match else "unversioned"


def _wave_number(wave: str) -> int:
    return int(wave[1:]) if wave != "unversioned" else -1


def _load_capture(benchmark: str, path: Path) -> Capture | None:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    issues = []
    if benchmark == "forge":
        declared = set(payload.get("selection", {}).get("modes", ()))
        if declared and not set(ARMS) <= declared:
            return None  # Explicit single-arm diagnostics, e.g. W10 no-CPG.
        rows = [row for row in payload["results"] if row["mode"] in ARMS]
        expected = payload.get("expected_episodes")
        if expected is not None and expected != len(payload["results"]):
            issues.append(f"{path.name} expected {expected} episodes, found {len(payload['results'])}")
        expected_pairs = payload.get("compiler_vs_rule", {}).get("expected_pairs")
        if expected_pairs is not None and len(rows) != 2 * expected_pairs:
            issues.append(f"{path.name} expected {expected_pairs} pairs, found {len(rows)} arm rows")
    elif "arms" in payload:
        arms = payload["arms"]
        roster = payload.get("games")
        rows = []
        for mode in ARMS:
            entries = arms.get(mode, {})
            if roster is not None and (set(roster) != set(entries) or len(roster) != len(entries)):
                issues.append(f"{path.name} {mode} roster mismatch")
            for game, row in entries.items():
                if row.get("game_id", row.get("game", game)) != game:
                    issues.append(f"{path.name} {mode} {game} identity mismatch")
                rows.append({**row, "game_id": game, "mode": mode})
    else:
        rows = [row for row in payload["results"] if row["mode"] in ARMS]
    reported_failures = payload.get("failures", 0)
    if reported_failures:
        issues.append(f"{path.name} reports {reported_failures} failures")
    return Capture(path, rows, issues)


def _pair_key(row: dict) -> tuple:
    game = row["game_id"]
    if not isinstance(game, str) or not game.strip():
        raise ValueError("Episode game_id must be a nonempty string")
    return (game, bool(row.get("mutate")), tuple(row.get("viewport_expected", row.get("viewport", ()))),
            row.get("episode_frames"), row.get("holdout"), row.get("seed", 0))


def _normalized_pair(benchmark: str, rule: dict, compiler: dict) -> tuple:
    scores = tuple(row.get("normalized_score") for row in (rule, compiler))
    if benchmark == "wild":
        scores = tuple(row.get("score") if score is None else score
                       for row, score in zip((rule, compiler), scores))
    if all(_number(score) and 0 <= score <= 1 for score in scores):
        return (*scores, "recorded")
    if benchmark == "forge" and any(score is None for score in scores):
        scoring = rule.get("scoring") or {}
        raw = [row.get("raw_best") for row in (rule, compiler)]
        if scoring and all(_number(value) for value in raw):
            scores = [normalize(value, scoring["reference"], scoring["direction"], floor_of(scoring))
                      for value in raw]
            return (*scores, "forge_scoring_spec")
    raise ValueError("missing or invalid normalized scores")


def _statistics(conditions: dict, pair_count: int, normalization: Counter) -> dict:
    result = {"pairs": pair_count, "conditions": len(conditions), "families": 0,
              "mean_normalized_delta": None, "ci_95": None, "wins": 0, "ties": 0, "losses": 0,
              "worst_10pct_cvar_delta": None, "gameover_delta": None, "gameover_pairs": 0,
              "score_sources": dict(normalization)}
    if not conditions:
        return result
    groups = [conditions[key] for key in sorted(conditions, key=repr)]
    family_ids = {name: index for index, name in enumerate(sorted({group[0][0] for group in groups}))}
    indices = np.array([family_ids[group[0][0]] for group in groups])
    deltas = np.array([fmean(sample[1] for sample in group) for group in groups])
    ci = _family_bootstrap(deltas[:, None], indices, len(family_ids), BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
    gameovers = [[sample[2] for sample in group if sample[2] is not None] for group in groups]
    gameover_pairs = sum(map(len, gameovers))
    result.update(
        families=len(family_ids), mean_normalized_delta=fmean(deltas), ci_95=ci[:, 0].tolist(),
        wins=int((deltas > TIE_TOLERANCE).sum()), ties=int((abs(deltas) <= TIE_TOLERANCE).sum()),
        losses=int((deltas < -TIE_TOLERANCE).sum()),
        worst_10pct_cvar_delta=fmean(sorted(deltas)[:ceil(len(groups) / 10)]),
        gameover_pairs=gameover_pairs,
        gameover_delta=fmean(map(fmean, gameovers)) if gameover_pairs == pair_count else None,
    )
    return result


def _rejected_receipt(decision: dict) -> bool:
    receipt = decision.get("receipt") or {}
    return bool(receipt.get("dropped")) or (
        (receipt.get("ok") is False or bool(receipt.get("error")))
        and receipt.get("error") != "episode is stopped"
    )


def _episode_failed(row: dict) -> bool:
    return (row.get("ok") is False or row.get("status", "ok") != "ok"
            or any(row.get(key) for key in ("error", "errors", "driver_error", "crash", "crashed",
                                           "crash_count", "protocol_error", "protocol_errors",
                                           "protocol_error_count", "action_errors", "action_error_count",
                                           "refused_count", "dropped_count"))
            or any(_rejected_receipt(decision) for decision in row.get("decision_trace", ())))


def _grid(row: dict) -> tuple[int, int]:
    hits, opportunities = row.get("next_grid_hits"), row.get("next_grid_opportunities")
    if hits is None and opportunities is None and row.get("grid_trace"):
        statuses = [event["status"] for event in row["grid_trace"] if event["status"] != "terminal"]
        return statuses.count("hit"), len(statuses)
    if _count(hits) and _count(opportunities) and hits <= opportunities:
        return hits, opportunities
    return 0, 0


def _r11(rows: list[dict]) -> dict:
    stats = [row.get("compiler_stats") or {} for row in rows]
    observed = [episode[R11_FRAME] for episode in stats if R11_FRAME in episode]
    frames = sorted(frame for frame in observed if _count(frame))
    reasons = Counter()
    for episode in stats:
        reasons.update({key: count for key, count in episode.items()
                        if key.startswith(("evidence_reject:", "shield_veto:")) and _count(count) and count})
    result = {key: sum(values) if (values := [episode[key] for episode in stats
                                             if _count(episode.get(key))]) else None for key in R11_COUNTS}
    result[R11_FRAME] = {"instrumented_episodes": len(observed), "emitted_episodes": len(frames),
                         "median": median(frames) if frames else None, "frames": frames}
    for prefix, key in (("evidence_reject:", "top_evidence_reject"), ("shield_veto:", "top_shield_veto")):
        result[key] = dict(sorted(((name, n) for name, n in reasons.items() if name.startswith(prefix)),
                                  key=lambda entry: (-entry[1], entry[0]))[:5])
    return result


def _arm_metrics(rows: list[dict]) -> dict:
    steps, p95_summaries, maxima = [], [], []
    timed_episodes = deadline_episodes = deadline_violations = grid_episodes = hits = opportunities = 0
    for row in rows:
        trace = [decision.get("step_ms") for decision in row.get("decision_trace", ())]
        measured = [step for step in trace if _number(step) and step >= 0]
        steps.extend(measured)
        complete_trace = bool(measured) and len(measured) == len(trace) == row.get("turns", len(trace))
        p95 = row.get("p95_step_ms", row.get("outer_p95_ms"))
        maximum = row.get("max_step_ms")
        if complete_trace:
            timed_episodes += 1
        elif _number(p95) and p95 >= 0:
            timed_episodes += 1
            p95_summaries.append(p95)
        has_maximum = _number(maximum) and maximum >= 0
        deadline_episodes += complete_trace or has_maximum
        deadline_violations += sum(step >= HARD_DEADLINE_MS for step in measured)
        if has_maximum and maximum >= HARD_DEADLINE_MS and not any(step >= HARD_DEADLINE_MS for step in measured):
            deadline_violations += 1
        if measured or has_maximum:
            maxima.append(max(max(measured, default=0), maximum if has_maximum else 0))
        row_hits, row_opportunities = _grid(row)
        hits += row_hits
        opportunities += row_opportunities
        grid_episodes += row_opportunities > 0
    p95_step = float(np.percentile(steps, 95)) if steps else None
    if p95_summaries:
        p95_step = max(p95_summaries + ([p95_step] if p95_step is not None else []))
    return {"episodes": len(rows), "timed_episodes": timed_episodes,
            "deadline_episodes": deadline_episodes, "step_samples": len(steps), "p95_step_ms": p95_step,
            "p95_uses_episode_summaries": bool(p95_summaries), "max_step_ms": max(maxima, default=None),
            "hard_deadline_violations": deadline_violations, "next_grid_episodes": grid_episodes,
            "next_grid_hits": hits, "next_grid_opportunities": opportunities,
            "next_grid_hit_rate": hits / opportunities if opportunities else None}


def _dataset(benchmark: str, wave: str, captures: list[Capture]) -> tuple[dict, dict]:
    issues = [issue for capture in captures for issue in capture.issues]
    groups, conditions = defaultdict(dict), defaultdict(list)
    by_arm = {mode: [] for mode in ARMS}
    failed = {mode: [] for mode in ARMS}
    invalid_keys = set()
    families, freeze, score_sources = {}, {}, Counter()
    pair_count = 0
    for capture in captures:
        for row in capture.rows:
            mode, key = row["mode"], _pair_key(row)
            by_arm[mode].append(row)
            if mode in groups[key]:
                issues.append(f"Duplicate {mode} episode {key!r}")
                invalid_keys.add(key)
            if _episode_failed(row):
                failed[mode].append(repr(key))
                invalid_keys.add(key)
            groups[key][mode] = row
    for key, group in sorted(groups.items(), key=lambda item: repr(item[0])):
        if set(group) != set(ARMS):
            issues.append(f"Missing paired arm for {key!r}")
            continue
        if key in invalid_keys:
            continue
        rule, compiler = (group[mode] for mode in ARMS)
        match_fields = ("query", "browser_seed", "browser_version", "scoring")
        if any(rule.get(field) != compiler.get(field) for field in match_fields):
            issues.append(f"Paired episode contract mismatch for {key!r}")
            continue
        labels = {row["family"] for row in (rule, compiler) if row.get("family")}
        family = next(iter(labels), key[0])
        if len(labels) > 1 or families.setdefault(key[0], family) != family:
            issues.append(f"Inconsistent family for {key!r}")
            continue
        try:
            baseline, challenger, source = _normalized_pair(benchmark, rule, compiler)
        except (KeyError, TypeError, ValueError) as error:
            issues.append(f"{key!r} {error}")
            continue
        over_rule, over_compiler = (row.get("gameovers", row.get("gameover_count")) for row in (rule, compiler))
        over_delta = over_compiler - over_rule if _count(over_rule) and _count(over_compiler) else None
        conditions[key[:-1]].append((family, challenger - baseline, over_delta))
        score_sources[source] += 1
        pair_count += 1
        freeze[key] = {"normalized_score": baseline, **{field: rule[field] for field in FREEZE_FIELDS
                                                        if field in rule}}
    if not pair_count:
        issues.append("No valid scored pairs")
    arms = {mode: {**_arm_metrics(rows), "failed_episodes": failed[mode]} for mode, rows in by_arm.items()}
    return ({"benchmark": benchmark, "wave": wave, "sources": [str(capture.path) for capture in captures],
             "issues": issues, "metrics": _statistics(conditions, pair_count, score_sources),
             "arms": arms, "r11": _r11(by_arm["compiler"])}, freeze)


def _drift(index: dict, current: dict) -> list[dict]:
    comparisons = []
    for (benchmark, wave), old in index.items():
        if wave == current[benchmark]:
            continue
        new = index[benchmark, current[benchmark]]
        keys = old.keys() & new.keys()
        changes = []
        for key in sorted(keys, key=repr):
            fields = sorted(field for field in old[key].keys() | new[key].keys()
                            if old[key].get(field) != new[key].get(field))
            if fields:
                changes.append({"episode": repr(key), "fields": fields})
        comparisons.append({"benchmark": benchmark, "reference_wave": wave, "candidate_wave": current[benchmark],
                            "matched_episodes": len(keys), "reference_only": len(old.keys() - keys),
                            "candidate_only": len(new.keys() - keys), "changed_episodes": changes})
    return comparisons


def _gates(datasets: list[dict], drift: list[dict], check_drift: bool, tail_limit: float) -> dict:
    gates = {}

    def gate(name: str, problems: list[str], success: str) -> None:
        gates[name] = {"status": "FAIL" if problems else "PASS", "detail": problems or [success]}

    integrity, latency, grid, tails = [], [], [], []
    means = {}
    timing_checks = grid_checks = 0
    for dataset in datasets:
        label = f"{dataset['benchmark']} {dataset['wave']}"
        integrity.extend(f"{label} {issue}" for issue in dataset["issues"])
        arms = dataset["arms"]
        forge = dataset["benchmark"] == "forge"
        check_latency = forge or any(arm["p95_step_ms"] is not None or arm["max_step_ms"] is not None
                                     for arm in arms.values())
        check_grid = forge or any(arm["next_grid_opportunities"] for arm in arms.values())
        for mode, arm in arms.items():
            arm_label = f"{label} {mode}"
            if arm["failed_episodes"]:
                integrity.append(f"{arm_label} has {len(arm['failed_episodes'])} failed episodes")
            if check_latency:
                timing_checks += 1
                p95 = arm["p95_step_ms"]
                if p95 is None or arm["timed_episodes"] != arm["episodes"]:
                    latency.append(f"{arm_label} has incomplete P95 coverage")
                elif p95 >= P95_LIMIT_MS:
                    latency.append(f"{arm_label} P95 {p95:.3f} ms reaches {P95_LIMIT_MS:g} ms")
                if arm["deadline_episodes"] != arm["episodes"]:
                    latency.append(f"{arm_label} has incomplete hard-deadline coverage")
                if arm["hard_deadline_violations"]:
                    latency.append(f"{arm_label} max {arm['max_step_ms']:.3f} ms reaches {HARD_DEADLINE_MS:g} ms")
            if check_grid:
                grid_checks += 1
                rate = arm["next_grid_hit_rate"]
                if rate is None or arm["next_grid_episodes"] != arm["episodes"]:
                    grid.append(f"{arm_label} has incomplete next-grid coverage")
                elif rate < MIN_GRID_HIT_RATE:
                    grid.append(f"{arm_label} next-grid hit rate {rate:.3%} is below {MIN_GRID_HIT_RATE:.0%}")
        metrics = dataset["metrics"]
        if metrics["mean_normalized_delta"] is not None:
            means[label] = metrics["mean_normalized_delta"]
        tail = metrics["worst_10pct_cvar_delta"]
        if tail is None or tail < tail_limit - TIE_TOLERANCE:
            observed = "unavailable" if tail is None else f"{tail:+.4f} below {tail_limit:+.4f}"
            tails.append(f"{label} worst-10% CVaR {observed}")
    gate("zero_crashes_and_protocol_errors", integrity, "All release pairs complete with zero observed failures")
    if check_drift:
        drift_failures = [f"{item['benchmark']} {item['reference_wave']} → {item['candidate_wave']} has "
                          f"{len(item['changed_episodes'])} changed, {item['reference_only']} reference-only and "
                          f"{item['candidate_only']} candidate-only Rule episodes"
                          for item in drift if not item["matched_episodes"] or item["changed_episodes"]
                          or item["reference_only"] or item["candidate_only"]]
        gate("rule_baseline_zero_drift", drift_failures or ([] if drift else ["No historical Rule wave supplied"]),
             "Matched Rule episode coverage and recorded outcomes are identical")
    else:
        gates["rule_baseline_zero_drift"] = {"status": "SKIP", "detail": ["Enable with --check-rule-drift"]}
    gate("p95_step_under_threshold", latency or ([] if timing_checks else ["No step latency telemetry"]),
         f"Both measured arms have P95 below {P95_LIMIT_MS:g} ms and max below {HARD_DEADLINE_MS:g} ms")
    gate("next_grid_hit_rate_ge_99pct", grid or ([] if grid_checks else ["No next-grid telemetry"]),
         f"Both measured arms reach {MIN_GRID_HIT_RATE:.0%} of eligible grids")
    gate("non_negative_wild_or_forge_mean_delta", [] if any(mean >= -TIE_TOLERANCE for mean in means.values())
         else ["Every available release mean is negative or missing"],
         "At least one release dataset has a non-negative mean normalized delta")
    gate("worst_10pct_no_severe_regression", tails, f"Every release dataset meets the {tail_limit:+.4f} CVaR floor")
    return gates


def build_report(forge_dirs: list[Path], wild_jsons: list[Path], *, check_rule_drift: bool = False,
                 tail_limit: float = MIN_WORST_10PCT_DELTA) -> dict:
    """Load independent captures concurrently and gate the newest wave of each benchmark."""
    inputs = []
    for directory in forge_dirs:
        paths = sorted(directory.glob("*.json.gz"))
        if not paths:
            raise ValueError(f"No Forge .json.gz files in {directory}")
        inputs.extend(("forge", path) for path in paths)
    inputs.extend(("wild", path) for path in wild_jsons)
    inputs = list(dict.fromkeys(inputs))
    if not inputs:
        raise ValueError("Supply at least one --forge-dir or --wild-json")
    grouped = defaultdict(list)
    benchmarks, paths = zip(*inputs)
    with ThreadPoolExecutor(max_workers=min(4, len(inputs))) as executor:
        captures = executor.map(_load_capture, benchmarks, paths)
        for (benchmark, path), capture in zip(inputs, captures):
            if capture is not None:
                grouped[benchmark, _wave(path)].append(capture)
    if not grouped or (forge_dirs and not any(benchmark == "forge" for benchmark, _ in grouped)):
        raise ValueError("No paired Forge lockstep captures found")
    datasets, snapshots, current = [], {}, {}
    for (benchmark, wave), captures in sorted(grouped.items(), key=lambda item: (item[0][0], _wave_number(item[0][1]))):
        dataset, snapshots[benchmark, wave] = _dataset(benchmark, wave, captures)
        datasets.append(dataset)
        current[benchmark] = wave
    release = [dataset for dataset in datasets if dataset["wave"] == current[dataset["benchmark"]]]
    drift = _drift(snapshots, current)
    gates = _gates(release, drift, check_rule_drift, tail_limit)
    return {"verdict": "NO-GO" if any(gate["status"] == "FAIL" for gate in gates.values()) else "GO",
            "release_waves": current, "datasets": datasets, "gates": gates, "rule_drift": drift,
            "thresholds": {"p95_step_ms_exclusive": P95_LIMIT_MS, "hard_deadline_ms_exclusive": HARD_DEADLINE_MS,
                           "next_grid_hit_rate_minimum": MIN_GRID_HIT_RATE, "worst_10pct_cvar_minimum": tail_limit},
            "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "confidence_level": 0.95}}


def _display(value: float | None, spec: str) -> str:
    return "—" if value is None else format(value, spec)


def render_markdown(report: dict) -> str:
    lines = ["# Wave 12 competition ablation and release gate", "", f"**Verdict · {report['verdict']}**", "",
             "Release inputs by benchmark · " + ", ".join(f"{kind.title()} {wave}"
                                                        for kind, wave in report["release_waves"].items()), "",
             "| Benchmark | Wave | Pairs | W/T/L | Mean Δ | 95% CI | Worst 10% CVaR Δ | GameOver Δ |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for dataset in report["datasets"]:
        metrics = dataset["metrics"]
        ci = "—" if metrics["ci_95"] is None else ", ".join(f"{bound:+.4f}" for bound in metrics["ci_95"])
        wtl = "/".join(str(metrics[key]) for key in ("wins", "ties", "losses"))
        lines.append(f"| {dataset['benchmark'].title()} | {dataset['wave']} | {metrics['pairs']} | {wtl} | "
                     f"{_display(metrics['mean_normalized_delta'], '+.4f')} | {ci} | "
                     f"{_display(metrics['worst_10pct_cvar_delta'], '+.4f')} | {_display(metrics['gameover_delta'], '+.4f')} |")
    lines.extend(["", "| Benchmark | Wave | Arm | P95 step (ms) | Max step (ms) | Next-grid hits |",
                  "|---|---|---|---:|---:|---:|"])
    for dataset in report["datasets"]:
        for mode, arm in dataset["arms"].items():
            lines.append(f"| {dataset['benchmark'].title()} | {dataset['wave']} | {mode} | "
                         f"{_display(arm['p95_step_ms'], '.3f')} | {_display(arm['max_step_ms'], '.3f')} | "
                         f"{_display(arm['next_grid_hit_rate'], '.2%')} |")
    lines.extend(["", "## Release gates", ""])
    for name, gate in report["gates"].items():
        lines.append(f"- **{gate['status']}** `{name}` — " + " · ".join(gate["detail"]))
    if report["rule_drift"]:
        lines.extend(["", "## Rule freeze across waves", ""])
        for drift in report["rule_drift"]:
            lines.append(f"- {drift['benchmark'].title()} {drift['reference_wave']} → {drift['candidate_wave']} · "
                         f"{drift['matched_episodes']} matched, {len(drift['changed_episodes'])} changed, "
                         f"{drift['reference_only']} reference-only, {drift['candidate_only']} candidate-only")
    lines.extend(["", "## R11 compiler telemetry and sources", ""])
    for dataset in report["datasets"]:
        r11 = dataset["r11"]
        control = r11[R11_FRAME]
        emitted = "—"
        if control["instrumented_episodes"]:
            emitted = (f"{control['emitted_episodes']}/{control['instrumented_episodes']} emitted, "
                       f"median {_display(control['median'], 'g')}")
        lines.append(f"- **{dataset['benchmark'].title()} {dataset['wave']}** · "
                     + " · ".join(f"`{key}` {_display(r11[key], 'd')}" for key in R11_COUNTS)
                     + f" · `{R11_FRAME}` {emitted}")
        for key in ("top_evidence_reject", "top_shield_veto"):
            if r11[key]:
                lines.append("  - " + ", ".join(f"`{reason}` × {count}" for reason, count in r11[key].items()))
        lines.append("  - Inputs · " + ", ".join(f"`{source}`" for source in dataset["sources"]))
    lines.extend(["", "Δ is Compiler minus Rule. Seeds are averaged within each valid matched condition. Ties allow "
                  "floating-point differences up to 1e-12. The percentile "
                  f"CI uses {BOOTSTRAP_RESAMPLES:,} whole-family resamples with seed {BOOTSTRAP_SEED}. "
                  "Game IDs identify clusters when family labels are absent. The worst decile averages the lowest "
                  "ceil(10% × conditions) deltas. Forge captures with empty normalized scores use the recorded scoring "
                  "specification. Unavailable measurements are shown as —. Latency and grid gates require Forge coverage "
                  "when Forge is supplied and use Wild coverage where recorded. A P95 based on per-episode summaries "
                  "uses their maximum alongside any pooled trace P95.", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forge-dir", action="append", default=[], type=Path, help="repeat for historical Forge waves")
    parser.add_argument("--wild-json", action="append", default=[], type=Path, help="repeat for historical Wild waves")
    parser.add_argument("--check-rule-drift", action="store_true", help="require zero Rule drift across supplied waves")
    parser.add_argument("--min-worst-10pct-delta", type=float, default=MIN_WORST_10PCT_DELTA,
                        help="minimum acceptable CVaR delta per benchmark (default -0.10)")
    parser.add_argument("--out-md", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    args = parser.parse_args(argv)
    if not -1 <= args.min_worst_10pct_delta <= 1:
        parser.error("--min-worst-10pct-delta must be within [-1, 1]")
    if args.out_md.resolve() == args.out_json.resolve():
        parser.error("--out-md and --out-json must be different files")
    try:
        report = build_report(args.forge_dir, args.wild_json, check_rule_drift=args.check_rule_drift,
                              tail_limit=args.min_worst_10pct_delta)
        args.out_md.write_text(render_markdown(report), encoding="utf-8")
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(f"{report['verdict']} | Markdown {args.out_md} | JSON {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
