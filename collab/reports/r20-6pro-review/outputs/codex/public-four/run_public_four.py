"""Evaluate only the four published GGA samples through the canonical local SDK."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

SEED = 42
MODEL_SECONDS = 600
SMOKE_FRAMES = 24
PR18_COMMIT = "bd64619a0206bff35b330f47077058982ddb73c1"
PR18_DIGEST = "4e029e578f1362f13fc79aeca4acea4365ab228e4c7527d3a5fb3d71b5f35d41"
IDENTITY_FIELDS = frozenset({"game_id", "title", "genre"})
ROUTE = "generic_no_sample_routes"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public_entries(root):
    try:
        registry = json.loads((root / "games.json").read_bytes())["games"]
        public = {name: row for name, row in registry.items() if row.get("published") is True}
        if not (root / "gga" / "game.py").is_file() or len(public) != 4:
            return None
        assets = (root / "assets").resolve()
        for row in public.values():
            entry = (assets / row["entry"]).resolve()
            if not entry.is_relative_to(assets) or not entry.is_file() or not row.get("scoring"):
                return None
        return public
    except (OSError, KeyError, ValueError, TypeError):
        return None


def discover_root(explicit):
    roots = [explicit.resolve()] if explicit else sorted({
        p.parent.resolve() for p in Path("/kaggle/input").rglob("games.json")
    })
    valid = [(root, rows) for root in roots if (rows := public_entries(root)) is not None]
    if len(valid) != 1:
        raise RuntimeError(f"Expected one SDK root with exactly four published local assets, got {[r for r, _ in valid]}")
    return valid[0]


def load_agent(source, support):
    if digest(source) != PR18_DIGEST:
        raise RuntimeError("Frozen generic PR #18 artifact does not match the expected SHA256")
    if not support.is_dir():
        raise RuntimeError(f"Missing support imports for frozen PR #18: {support}")
    sys.path.insert(0, str(support))
    spec = importlib.util.spec_from_file_location("public_four_agent", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    module.NOTEBOOK_START_TIME = time.time()
    spec.loader.exec_module(module)
    return module.Agent(), module


def play(root, game_id, *, source=None, support=None, smoke=False, hud_dir=None):
    os.environ.update(GGA_GAMES_JSON=str(root / "games.json"), GGA_ROOT=str(root), GGA_HEADLESS="1",
                      GGA_SEED=str(SEED), TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    sys.path.insert(0, str(root))
    import numpy as np
    from PIL import Image
    from io import BytesIO
    from gga.game import Game
    from gga.lockstep import CADENCE, FPS
    from gga.protocol import API_VERSION, Action, validate
    from gga.scoring import floor_of, normalize

    if (API_VERSION, FPS, CADENCE) != ("1.3", 20, 4):
        raise RuntimeError(f"Unexpected official SDK contract: {(API_VERSION, FPS, CADENCE)}")
    random.seed(0)
    np.random.seed(0)
    agent, module = (None, None) if smoke else load_agent(source, support)
    frames = SMOKE_FRAMES if smoke else MODEL_SECONDS * FPS
    receipts = dict(accepted_skip=0, accepted_non_skip=0, refused=0, reported_drops=0,
                    first_accepted_non_skip_frame=None)
    started = time.monotonic()
    max_reply_s = None
    reply_s = 0.0
    turns = 0
    active = 0
    skipped_grid_points = 0
    hud_samples = []
    game = Game(game_id)
    try:
        if not game.spec.published or game._browser.seed != SEED:
            raise RuntimeError("Expected published sample and fixed seed")
        width, height = game.spec.viewport
        game.initialize({"minutes": frames / (FPS * 60)})
        print("PUBLIC_CASE_START", game_id, frames, "cpu_skip" if smoke else ROUTE, flush=True)
        previous = 0
        next_hud_frame = CADENCE
        tools = game.tools()
        while True:
            obs = game.get_observation()
            frame = obs.frame
            terminal = obs.info.get("remaining_s") == 0
            if type(frame) is not int or frame <= previous or frame > frames or frame % CADENCE:
                raise RuntimeError(f"Invalid official decision frame {frame!r}/{frames}")
            if terminal != (frame == frames) or (obs.info.get("width"), obs.info.get("height")) != (width, height):
                raise RuntimeError("Official terminal/viewport mismatch")
            skipped_grid_points += (frame - previous) // CADENCE - 1
            # Independent reader evidence, taken from the same screenshot exposed to the agent.
            if hud_dir is not None and (terminal or frame >= next_hud_frame):
                hud_dir.mkdir(parents=True, exist_ok=True)
                filename = f"frame-{frame:05d}.jpg"
                picture = obs.image
                if len(picture) > 512_000:
                    buffer = BytesIO()
                    with Image.open(BytesIO(picture)) as image:
                        image.thumbnail((1280, 900))
                        image.convert("RGB").save(buffer, "JPEG", quality=80)
                    picture = buffer.getvalue()
                if len(picture) > 512_000:
                    raise RuntimeError("HUD evidence exceeded its per-frame size limit")
                (hud_dir / filename).write_bytes(picture)
                hud_samples.append({"frame": frame, "time_s": frame / FPS, "file": filename,
                                    "sha256": hashlib.sha256(picture).hexdigest()})
                next_hud_frame = (frame // (20 * FPS) + 1) * (20 * FPS)
            if terminal:
                break
            generic = replace(obs, info={k: v for k, v in obs.info.items() if k not in IDENTITY_FIELDS})
            t0 = time.perf_counter()
            action = Action("skip") if smoke else agent.step(generic, tools)
            elapsed = time.perf_counter() - t0
            reply_s += elapsed
            max_reply_s = elapsed if max_reply_s is None else max(max_reply_s, elapsed)
            turns += 1
            if not isinstance(action, Action):
                raise RuntimeError("Entrant did not produce an official Action")
            params = validate(action.tool, action.params, width, height)
            controller = getattr(getattr(agent, "gemma", None), "ctl", None)
            active += int(controller is not None and controller.on)
            receipt = game.handle_tool(action.tool, params)
            if not receipt["ok"]:
                receipts["refused"] += 1
            elif action.tool == "skip":
                receipts["accepted_skip"] += 1
            else:
                receipts["accepted_non_skip"] += 1
                if receipts["first_accepted_non_skip_frame"] is None:
                    receipts["first_accepted_non_skip_frame"] = receipt["frame"]
            receipts["reported_drops"] += len(receipt.get("dropped", ()))
            previous = frame
            if frame % 1200 == 0:
                print("PUBLIC_CASE_PROGRESS", game_id, frame, receipts, flush=True)
        game._driver.result(timeout=15)
        if game.driver_error or game.wall_capped is not None or game._browser.episode_frame != frames:
            raise RuntimeError(f"Incomplete official run {game.driver_error!r} {game.wall_capped!r}")
    finally:
        game.stop()
    score = game.get_score()
    best = game.best_value
    score_status = ("sdk_reader_unavailable" if game.reader is None else
                    "official_reader" if type(score) in (int, float) and math.isfinite(score) else
                    "official_reader_no_valid_score")
    scoring = dict(game.spec.scoring)
    if score is not None and best is not None:
        expected = normalize(best, float(scoring["reference"]), scoring["direction"], floor_of(scoring))
        if not math.isclose(score, expected, rel_tol=1e-8, abs_tol=1e-8):
            raise RuntimeError(f"Score normalization mismatch: SDK {score!r}; audit {expected!r}")
    return dict(game_id=game_id, published=True, seed=SEED, episode_frames=frames,
                episode_seconds=frames / FPS, viewport=[width, height], scoring=scoring, smoke=smoke,
                mode="cpu_skip_smoke" if smoke else ROUTE, official_sdk_api=API_VERSION,
                source_sha256=digest(game.spec.entry_path), registry_sha256=digest(root / "games.json"),
                agent_commit=None if smoke else PR18_COMMIT, agent_sha256=None if smoke else PR18_DIGEST,
                withheld_identity_fields=sorted(IDENTITY_FIELDS), receipt_confirmed_action_count=receipts["accepted_non_skip"],
                official_action_receipts=receipts, controller_active_grids=active, skipped_grid_points=skipped_grid_points,
                coach_stats={} if smoke else dict(module.COACH_STATS), mean_agent_step_s=reply_s / turns if turns else None,
                max_agent_step_s=max_reply_s, raw_score=best, normalized_score=score,
                score_status=score_status, hud_samples=hud_samples,
                wall_seconds=time.monotonic() - started, render_stats=game.render_stats, ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path)
    parser.add_argument("--agent-file", type=Path)
    parser.add_argument("--agent-support", type=Path)
    parser.add_argument("--case", type=int, choices=range(4))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--hud-dir", type=Path, help="Store bounded visual score evidence outside agent inputs")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="CPU skip actions for 24 official frames")
    args = parser.parse_args()
    root, games = discover_root(args.official_root)
    names = sorted(games)
    if args.list:
        print(json.dumps([{"case": n, "game_id": game, "title": games[game]["title"]}
                          for n, game in enumerate(names)], ensure_ascii=False))
        return
    if args.output is None or args.case is None or (args.agent_file is None and not args.smoke):
        parser.error("--case and --output are required; live mode also needs --agent-file")
    if args.output.exists():
        raise FileExistsError(args.output)
    source = args.agent_file.resolve() if args.agent_file else None
    support = (args.agent_support or source.parent / "o1").resolve() if source else None
    row = play(root, names[args.case], source=source, support=support, smoke=args.smoke,
               hud_dir=args.hud_dir)
    row["case"] = args.case
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(args.output)
    print("PUBLIC_CASE_RESULT", json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
