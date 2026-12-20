#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import importlib.util
import io
import itertools
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import urllib.response
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AGENT_PATH = ROOT / "agent.py"
SDK = ("game.py", "protocol.py", "inputs.py", "lockstep.py", "scoring.py", "runner.py")
PACK_META = ("pack.json", "games.json", "manifest.json")
PACK_PRACTICE = ("gga_practice/readers.json", "gga_practice/install.py")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _runtime_env(seed: int) -> None:
    os.environ.update(GGA_SEED=str(seed), PYTHONDONTWRITEBYTECODE="1")
    os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
    if sys.platform != "win32":
        os.environ.setdefault("GGA_HEADLESS", "1")


def _agent_snapshot(path: Path):
    if (path.parent / "player").is_dir():
        from export_agent import agent_snapshot
        return agent_snapshot(path)
    source = path.read_bytes()
    return source, hashlib.sha256(source).hexdigest()


def _import_agent(path: Path, source=None):
    spec = importlib.util.spec_from_file_location("gga_eval_agent", str(path))
    if not spec or not spec.loader:
        raise RuntimeError(f"cannot load agent: {path}")
    mod = importlib.util.module_from_spec(spec)
    if source is None:
        source, _ = _agent_snapshot(path)
    exec(compile(source, str(path), "exec", dont_inherit=True), vars(mod))
    return mod


def _wait_ready(mod) -> None:
    mgr = getattr(mod, "MANAGER", None)
    if mgr is None or not hasattr(mgr, "ready"):
        return
    deadline = time.monotonic() + 25.0
    while not mgr.ready() and time.monotonic() < deadline:
        time.sleep(0.5)
    if not mgr.ready():
        raise RuntimeError("MANAGER.ready() still false after 25s")


def _shutdown_coach(mod) -> None:
    coach = getattr(mod, "BACKGROUND_COACH", None)
    pool = getattr(coach, "pool", None) if coach else None
    if pool is not None:
        pool.shutdown(wait=True)


def _published_sdk_sample(harness: Path, game_id: str) -> bool:
    registry = json.loads((harness / "games.json").read_bytes())
    return bool(registry["games"].get(game_id, {}).get("published"))


def _wire_unmatched(wire: Path) -> list[int]:
    if not wire.is_dir():
        return []
    reqs = {int(p.name.split("-", 1)[0]) for p in wire.glob("*-request.json.gz")}
    done = {int(p.name.split("-", 1)[0]) for p in wire.glob("*-response.json.gz")}
    done |= {int(p.name.split("-", 1)[0]) for p in wire.glob("*-error.json.gz")}
    return sorted(reqs - done)


def _agent_log_fields(agent) -> dict:
    solver = getattr(agent, "solver", None)
    core = solver if solver is not None else agent
    is_generic = solver is None or solver is getattr(agent, "fallback", None)
    gem = getattr(core, "gemma", None)
    ctl = getattr(gem, "ctl", None) if gem is not None else None
    return {
        "actor_plan_id": getattr(getattr(gem, "play", None), "plan_id", None),
        "on_menu": getattr(core, "on_menu", None),
        "ctl_on": bool(getattr(ctl, "on", False)) if ctl is not None else False,
        "turn_hold": getattr(gem, "turn_hold", None) if gem is not None else None,
        "active_solver": "generic" if is_generic else type(solver).__module__.rsplit(".", 1)[-1],
    }


@contextlib.contextmanager
def _chat_wire(wire: Path, chat_url: str, agent_mod):
    wire.mkdir(parents=True, exist_ok=True)
    seq, orig = itertools.count(1), urllib.request.urlopen
    actor_thread = threading.get_ident()
    stats = {"requests": 0, "responses": 0, "http_errors": 0, "unmatched": []}

    def traced(req, *a, **kw):
        if getattr(req, "full_url", str(req)) != chat_url:
            return orig(req, *a, **kw)
        n = next(seq)
        stats["requests"] += 1
        if threading.get_ident() == actor_thread:
            stats["foreground_http"] = n
        body = getattr(req, "data", None) or b""
        with gzip.open(wire / f"{n:05d}-request.json.gz", "wb", compresslevel=1) as gz:
            gz.write(body)
        try:
            with orig(req, *a, **kw) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            err = exc.read() or str(exc).encode()
            with gzip.open(wire / f"{n:05d}-error.json.gz", "wb", compresslevel=1) as gz:
                gz.write(err)
            stats["http_errors"] += 1
            raise
        with gzip.open(wire / f"{n:05d}-response.json.gz", "wb", compresslevel=1) as gz:
            gz.write(raw)
        stats["responses"] += 1
        url = getattr(req, "full_url", "")
        return urllib.response.addinfourl(io.BytesIO(raw), {}, url)

    urllib.request.urlopen = traced  # type: ignore[assignment]
    try:
        yield stats
    finally:
        try:
            _shutdown_coach(agent_mod)
        finally:
            urllib.request.urlopen = orig
        stats["unmatched"] = _wire_unmatched(wire)


def run_eval(args: argparse.Namespace) -> dict:
    out = Path(args.out).resolve()
    entry = Path(getattr(args, "agent", AGENT_PATH)).resolve()
    pack, harness = Path(args.pack_dir).resolve(), Path(args.harness_dir).resolve()
    if (ROOT / ".git").exists() and out.is_relative_to(ROOT):
        raise ValueError("Choose an output directory outside the Git checkout")
    published_sample = _published_sdk_sample(harness, args.game)
    out.mkdir(parents=True, exist_ok=False)
    _runtime_env(args.seed)
    gga = harness / "gga"
    source, agent_sha = _agent_snapshot(entry)
    digests = {
        "agent_sha256": agent_sha,
        "evaluate_sha256": _sha(Path(__file__).resolve()),
        "sdk": {n: _sha(gga / n) for n in SDK if (gga / n).is_file()},
        "pack": {
            **{n: _sha(pack / n) for n in PACK_META if (pack / n).is_file()},
            **{n: _sha(pack / n) for n in PACK_PRACTICE if (pack / n).is_file()},
        },
    }
    result = dict(
        game_id=args.game, seed=args.seed, minutes=args.minutes, hashes=digests,
        model=None, config_sha256=None,
        ok=False, error=None, score=None, raw_best=None, elapsed_s=0.0, wall_s=0.0,
        steps=0, protocol_errors=0, video=None,
    )
    trace = game = mod = None
    stats = {"requests": 0, "responses": 0, "http_errors": 0, "unmatched": []}
    frames = actions_ok = 0
    twin_dir = None
    unscored = False
    t0 = time.monotonic()
    try:
        sys.path.insert(0, str(pack))
        from gga_practice.install import install

        twin_dir = Path(tempfile.mkdtemp(prefix="gga_eval_"))
        if published_sample:
            install(harness=harness, target=twin_dir, games=[], include_samples=True, as_hidden=False)
        else:
            install(harness=harness, target=twin_dir, games=[args.game], include_samples=False, as_hidden=True)
        from gga.game import Game
        from gga.protocol import Action, EpisodeEnded

        mod = _import_agent(entry, source)
        sample_routes = bool(getattr(mod, "SAMPLE_ROUTES", False))
        result["sample_routes"] = sample_routes
        chat_url = str(getattr(mod, "FLASH_URL", "")).rstrip("/") + "/v1/chat/completions"
        result["model"] = {
            "flash_url": getattr(mod, "FLASH_URL", None),
            "served_model_name": getattr(mod, "SERVED_MODEL_NAME", None),
            "chat_url": chat_url,
        }
        cfg_blob = json.dumps(
            {
                "game": args.game, "seed": args.seed, "minutes": args.minutes,
                "hashes": digests, "model": result["model"],
                "sample_routes": sample_routes, "published_sample": published_sample,
                "as_hidden": not published_sample,
            },
            sort_keys=True, ensure_ascii=False, default=str,
        )
        result["config_sha256"] = hashlib.sha256(cfg_blob.encode("utf-8")).hexdigest()

        with _chat_wire(out / "wire", chat_url, mod) as stats:
            _wait_ready(mod)
            agent = mod.Agent()
            video_dir, frames_dir = out / "video", out / "frames"
            video_dir.mkdir()
            frames_dir.mkdir()
            trace = (out / "actions.jsonl").open("w", encoding="utf-8", buffering=65536)
            wall_cap = max(float(args.minutes) * 60.0 + 90.0, 90.0)
            game = Game(args.game, video_dir=str(video_dir))
            game.initialize({"minutes": float(args.minutes), "wall_s": wall_cap})
            unscored = published_sample and game.reader is None
            result["unscored"] = unscored
            tools = game.tools()
            next_frame_s = 0.0
            for _ in range(int(args.minutes * 60 * 10) + 500):
                if game.is_terminal():
                    break
                try:
                    obs = game.get_observation()
                except EpisodeEnded:
                    break
                rem = (obs.info or {}).get("remaining_s")
                if rem is not None and float(rem) <= 0.0:
                    result["elapsed_s"] = float(obs.elapsed_s)
                    break
                result["elapsed_s"] = float(obs.elapsed_s)
                step_t0 = time.monotonic()
                stats.pop("foreground_http", None)
                act = agent.step(obs, tools)
                step_ms = (time.monotonic() - step_t0) * 1000.0
                result["steps"] += 1
                if not isinstance(act, Action):
                    result["protocol_errors"] += 1
                    act = Action("skip", {})
                if float(obs.elapsed_s) >= next_frame_s:
                    if isinstance(obs.image, bytes) and obs.image:
                        (frames_dir / f"{obs.frame:06d}.jpg").write_bytes(obs.image)
                        frames += 1
                    next_frame_s += 5.0
                receipt = game.handle_tool(act.tool, act.params or {})
                read = dict(game.reading or {})
                if isinstance(receipt, dict) and receipt.get("ok"):
                    actions_ok += 1
                trace.write(json.dumps({
                    "t": obs.elapsed_s, "frame": obs.frame, "step_ms": round(step_ms, 2),
                    **_agent_log_fields(agent), "foreground_http": stats.get("foreground_http"),
                    "tool": act.tool, "params": act.params or {}, "receipt": receipt,
                    "last_action": getattr(obs, "last_action", None),
                    "score": read.get("value"), "state": read.get("state"), "raw_peak": game.best_value,
                }, default=str) + "\n")
                if isinstance(receipt, dict) and receipt.get("ok") is False:
                    if "episode is stopped" in str(receipt.get("error") or "").lower():
                        break
                    result["protocol_errors"] += 1
            game.stop()
        if unscored:
            result.update(video=game.video, score=None, raw_best=None)
        else:
            result.update(video=game.video, score=game.get_score(), raw_best=game.best_value)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}"
    finally:
        if game is not None:
            with contextlib.suppress(Exception):
                game.stop()
        if mod is not None:
            with contextlib.suppress(Exception):
                _shutdown_coach(mod)
        if twin_dir is not None:
            shutil.rmtree(twin_dir, ignore_errors=True)
        result["wall_s"] = round(time.monotonic() - t0, 2)
        result["frames_saved"], result["successful_actions"] = frames, actions_ok
        reasons = []
        if result.get("error"):
            reasons.append("runtime_error")
        if int(result.get("protocol_errors") or 0):
            reasons.append("protocol_errors")
        if frames < 1:
            reasons.append("no_frames")
        if actions_ok < 1:
            reasons.append("no_successful_actions")
        vid = result.get("video")
        if not vid or not Path(vid).is_file() or Path(vid).stat().st_size <= 0:
            reasons.append("missing_video")
        if int(stats.get("responses") or 0) < 1:
            reasons.append("missing_model_response")
        if stats.get("http_errors"):
            reasons.append("model_http_error")
        if stats.get("unmatched"):
            reasons.append("wire_unmatched")
        result["fail_reasons"] = reasons
        result["wire"] = stats
        if result.get("unscored"):
            result["ok"] = not reasons and int(result.get("steps") or 0) > 0
        else:
            result["ok"] = not reasons and result.get("score") is not None and int(result.get("steps") or 0) > 0
        if trace is not None:
            trace.close()
        (out / "RESULT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Run one GGA practice eval.")
    ap.add_argument("--game", required=True)
    ap.add_argument("--agent", type=Path, default=AGENT_PATH)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--harness-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not math.isfinite(args.minutes) or args.minutes <= 0:
        raise SystemExit(f"invalid --minutes: need finite value > 0, got {args.minutes!r}")
    if not args.agent.is_file():
        raise SystemExit(f"missing agent: {args.agent}")
    res = run_eval(args)
    fail = ";".join(res.get("fail_reasons") or []) or "-"
    print("EVAL_DONE", args.game, f"ok={res['ok']}", f"score={res['score']}", f"steps={res['steps']}", f"fail={fail}", flush=True)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
