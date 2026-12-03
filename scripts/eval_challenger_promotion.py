"""Compare a baseline report with a challenger and print the promotion verdict.

Accepts Stage 1 ``cpg_v3_eval_*.json`` entries (or a one-model wrapper) and Stage 2
``stage2_wild_js13k_*.json`` / ``stage2_forge_blindspot_*.json`` episode reports.
Scores stay at the ``(game, run)`` unit. Screenshot lists inside a run are ignored.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.game_compiler.promotion_gate import SUITES, decide


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value: float | None, spec: str = "+.6f") -> str:
    if value is None:
        return "n/a"
    return format(value, spec)


def _gate(name: str, payload: dict[str, Any]) -> str:
    if not payload.get("applicable", True) and payload.get("pass"):
        return f"{name}=n/a"
    return f"{name}={'pass' if payload.get('pass') else 'fail'}"


def format_table(decision: dict[str, Any]) -> str:
    scores = decision["scores"]
    latency = decision["latency"]
    pairing = decision["pairing"]
    hard = decision["hard_gates"]
    ci = scores["paired_bootstrap_95_ci"]
    ci_text = "n/a" if not ci else f"[{ci[0]:+.6f}, {ci[1]:+.6f}]"
    base_p95 = latency["baseline_p95_ms"]
    chall_p95 = latency["challenger_p95_ms"]
    p95 = "n/a" if base_p95 is None or chall_p95 is None else f"{base_p95:.3f} -> {chall_p95:.3f} ms"
    lines = [
        f"{'suite':<18} {decision['suite']}",
        f"{'unit':<18} (game, run), equal-weight per game",
        f"{'games':<18} {pairing['games']}",
        f"{'paired runs':<18} {pairing['paired_runs']}",
        f"{'screens ignored':<18} {pairing['screenshot_rows_ignored']}",
        f"{'mean delta':<18} {_fmt(scores['mean_normalized_delta'])}",
        f"{'paired 95% CI':<18} {ci_text}",
        f"{'W/T/L':<18} {scores['wins']}/{scores['ties']}/{scores['losses']}",
        f"{'valid DSL p95':<18} {p95}",
        f"{'hard gates':<18} {_gate('gen', hard['generation_error_rate'])} "
        f"{_gate('illegal', hard['illegal_binding_rate'])} "
        f"{_gate('fatal', hard['fatal_runtime_errors'])} "
        f"{_gate('hazard', hard['hazard_miss_rate'])}",
        f"{'unit relation':<18} {decision['comparison_units']['relation']}",
        f"{'verdict':<18} {decision['verdict']}",
    ]
    if decision["blocked_by"]:
        lines.append(f"{'blocked by':<18} {', '.join(decision['blocked_by'])}")
    if scores["per_game"]:
        lines.append(f"{'game':<18} {'archetype':<22} {'delta':>10} {'runs':>5}")
        for row in scores["per_game"]:
            lines.append(
                f"{row['game']:<18} {str(row['archetype'] or '-'):<22} {row['delta']:+10.6f} {row['runs']:5d}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--challenger", required=True, type=Path)
    parser.add_argument("--suite", choices=sorted(SUITES))
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    try:
        decision = decide(
            _load(args.baseline),
            _load(args.challenger),
            suite=args.suite,
            baseline_name=args.baseline.name,
            challenger_name=args.challenger.name,
        )
    except (OSError, ValueError, json.JSONDecodeError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(decision, indent=2, allow_nan=False)
    print(format_table(decision))
    print("---")
    print(text)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
