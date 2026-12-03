"""Compare hero discovery and consultation budget independently on one live Qwen server."""

from argparse import ArgumentParser
from dataclasses import asdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlencode

from scripts.run_wave16_g4_ab_suite import _evaluate_game
from src.game_compiler.consultation_budget import ConsultationBudget


ARMS = ("baseline", "hero_only", "budget_only")


def load_baseline(path: Path):
    name = "src.game_compiler.r16_ab_baseline_hero"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load the pinned baseline hero module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.ActionHeroDiscoverer


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--baseline-hero", type=Path, required=True)
    parser.add_argument("--baseline-hero-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=3)
    parser.add_argument("--case-offset", type=int, default=0, help="Start at this index in the sorted case catalog")
    parser.add_argument("--seed", type=int, default=42, help="Use the same seed for every matched arm")
    parser.add_argument("--episode-frames", type=int, default=12000)
    args = parser.parse_args()

    from gga.lockstep import CADENCE, FPS
    from src.chimera_agent import ChimeraAgent
    from src.game_compiler import evidence_extractor, hero_discovery
    from src.game_compiler.vllm_backend import BackendRouteSpec
    from src.game_forge.lockstep_adapter import (
        EpisodeResult, ForgeCase, PROJECT_ROOT, _configure_game, load_forge_catalog, resolve_case_viewport,
    )

    if args.cases < len(ARMS) or args.episode_frames <= 0 or args.episode_frames % CADENCE:
        parser.error("Use at least three matched cases and a positive whole-grid frame count")
    if args.case_offset < 0:
        parser.error("Use a nonnegative case offset")
    baseline_hash = hashlib.sha256(args.baseline_hero.read_bytes()).hexdigest()
    if baseline_hash != args.baseline_hero_sha256:
        raise ValueError("Baseline hero source hash mismatch")
    if args.output.exists():
        raise FileExistsError(args.output)
    baseline_hero = load_baseline(args.baseline_hero)
    fixed_hero = hero_discovery.ActionHeroDiscoverer
    route = BackendRouteSpec.from_environment({"GGC_BACKEND_ROUTE_SPEC": args.route.read_text(encoding="utf-8")})
    if not route.strict_model_identity or not route.three_shot or not route.policy_v2:
        raise ValueError("Use the production Qwen route with strict identity and the three-image policy")
    backend = route.build(require_ready=True)
    server_info = json.loads(backend.get_local("/get_server_info"))
    server_identity = {key: server_info.get(key) for key in (
        "model_path", "quantization", "speculative_algorithm", "speculative_draft_model_path", "version",
    )}
    if (server_identity["quantization"] != "auto-round"
            or server_identity["speculative_algorithm"] not in {"NEXTN", "EAGLE"}
            or not server_identity["speculative_draft_model_path"]):
        raise ValueError(f"Unexpected Qwen serving configuration: {server_identity}")
    budget = ConsultationBudget(**json.loads((PROJECT_ROOT / "configs/r16_c0.json").read_text(
        encoding="utf-8"))["budget"])
    legacy = ConsultationBudget()
    os.environ.update(GGC_HERO_DISCOVERY="1", GGC_V11_PERCEPTION="1", GGC_ORCHESTRATOR="1",
                      GGC_VLM_BRIEF_CONTROLS="1", GGC_OPTION_EXECUTOR="0", GGC_LEARNED_EVIDENCE_SHADOW="0")
    catalog = load_forge_catalog("blindspot")
    selected = sorted(catalog)[args.case_offset:args.case_offset + args.cases]
    if len(selected) != args.cases:
        raise ValueError("Too few matched Forge cases")
    report = {
        "evaluation": "colab_forge_factor_diagnostic", "source_split": "forge_blindspot",
        "status": "running", "route": route.to_dict(), "baseline_hero_sha256": baseline_hash,
        "checkout": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "server_identity": server_identity,
        "candidate_hero_sha256": hashlib.sha256(Path(hero_discovery.__file__).read_bytes()).hexdigest(),
        "case_offset": args.case_offset, "selected_cases": selected, "seed": args.seed,
        "episode_seconds": args.episode_frames / FPS, "rows": [],
        "budgets": {name: asdict(budget if name == "budget_only" else legacy) for name in ARMS},
    }

    def save():
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False, default=str), encoding="utf-8")
        temp.replace(args.output)

    try:
        for index, game_id in enumerate(selected):
            seed = args.seed
            spec = catalog[game_id]
            viewport = resolve_case_viewport(spec, False, None, holdout="blindspot")
            query = urlencode({"seed": seed})
            case = ForgeCase(game_id, mutate=False, seed=seed, episode_frames=args.episode_frames,
                             mode="compiler", holdout="blindspot")
            for arm in ARMS[index % len(ARMS):] + ARMS[:index % len(ARMS)]:
                evidence_extractor.ActionHeroDiscoverer = fixed_hero if arm == "hero_only" else baseline_hero
                limits = budget if arm == "budget_only" else legacy
                agent = ChimeraAgent(mode="compiler", compiler_backend=backend, **limits.controller_kwargs())
                try:
                    episode = EpisodeResult(game_id, False, seed, case.mode, viewport, args.episode_frames,
                                            query, dict(spec["scoring"]))
                    row = {"arm": arm, "game_id": game_id, "run_id": "standard", "seed": seed,
                           "viewport": viewport, "scoring": episode.scoring, "episode_frames": args.episode_frames,
                           "source_sha256": hashlib.sha256((PROJECT_ROOT / spec["entry"]).read_bytes()).hexdigest()}
                    row = _evaluate_game(agent, row, lambda stack: _configure_game(stack, case, spec, episode),
                                         seed=seed, query=query, frames=args.episode_frames, wild=False)
                    worker = agent._compiler.worker.stats()
                    row["consultation"] = {key: worker[key] for key in (
                        "requested", "accepted", "started", "finished", "gpu_s", "accounting_mode", "cost_by_episode",
                    )}
                    report["rows"].append(row)
                    save()
                    print(json.dumps({key: row.get(key) for key in ("arm", "seed", "ok", "normalized_score",
                                     "first_verified_control_frame", "effective_policy_coverage", "error")}), flush=True)
                    if not row["ok"] or row["normalized_score"] is None:
                        raise RuntimeError("Matched case failed or produced no valid score")
                finally:
                    agent.close()
        scores = {arm: {row["game_id"]: row["normalized_score"] for row in report["rows"] if row["arm"] == arm}
                  for arm in ARMS}
        report["mean_paired_delta"] = {arm: sum(scores[arm][case] - scores["baseline"][case]
                                               for case in selected) / len(selected) for arm in ARMS[1:]}
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        evidence_extractor.ActionHeroDiscoverer = fixed_hero
        save()


if __name__ == "__main__":
    main()
