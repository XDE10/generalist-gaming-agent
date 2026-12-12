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
import time
import traceback
import urllib.error
import urllib.request
import urllib.response
from pathlib import Path

from PIL import Image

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


def _import_agent(path: Path):
    spec = importlib.util.spec_from_file_location("gga_eval_agent", str(path))
    if not spec or not spec.loader:
        raise RuntimeError(f"cannot load agent: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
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
    sent = getattr(gem, "next_entry", None)
    return {
        "mode": getattr(gem, "mode", None),
        "command": sent["cmd"] if sent else None,
        "crop": getattr(gem, "box", None),
        "plan_t": getattr(gem, "plan_t", None),
        "plan_feedback": getattr(gem, "plan_feedback", "") or None,
        "on_menu": getattr(core, "on_menu", None),
        "ctl_on": bool(getattr(ctl, "on", False)) if ctl is not None else False,
        "turn_hold": getattr(gem, "turn_hold", None) if gem is not None else None,
        "active_solver": "generic" if is_generic else type(solver).__module__.rsplit(".", 1)[-1],
    }


def _has_reply(raw: bytes) -> bool:
    try:
        text = json.loads(raw)["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        return False
    return isinstance(text, str) and bool(text.strip())


@contextlib.contextmanager
def _chat_wire(wire: Path, chat_url: str, agent_mod, playing):
    wire.mkdir(parents=True, exist_ok=True)
    seq, orig = itertools.count(1), urllib.request.urlopen
    manager = getattr(agent_mod, "MANAGER", None)
    stats = dict(requests=0, responses=0, play_requests=0, play_responses=0, http_errors=0, unmatched=[])

    def traced(req, *a, **kw):
        if getattr(req, "full_url", str(req)) != chat_url:
            return orig(req, *a, **kw)
        n = next(seq)
        stats["requests"] += 1
        # ready() also warms the backend after a relaunch, while the game is running.
        play = playing() and getattr(manager, "state", "ready") == "ready"
        stats["play_requests"] += int(play)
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
        if play and playing() and _has_reply(raw):
            stats["play_responses"] += 1
            stats.setdefault("first_play_response", n)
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


def _record_receipt(result: dict, tool: str, receipt: dict) -> bool:
    """Return False only for the SDK's normal race with the last frame."""
    drops = receipt.get("dropped") or []
    result["dropped"] += len(drops)
    if receipt.get("ok") is True:
        result["successful_actions"] += 1
        if tool != "skip":
            result["non_skip_accepted"] += 1
            # Recovery can acknowledge a lost program. Drops name a tool, not
            # an action ID, so a same-tool drop makes this receipt ambiguous.
            if any(drop.get("tool") == tool for drop in drops):
                result["non_skip_unconfirmed"] += 1
        result["replaced"] += int("replaced" in receipt)
    elif receipt.get("error") == "episode is stopped":
        return False
    else:
        result["refused"] += 1
        result["protocol_errors"] += 1
    return True


def _finish_game(game, agent, result: dict) -> None:
    # An in-flight coach reply can finish, but subsequent continuations are obsolete.
    for core in (agent, getattr(agent, "solver", None), getattr(agent, "fallback", None)):
        convo = getattr(getattr(core, "gemma", None), "convo", None)
        if convo is not None:
            convo.abandoned = True
    # stop() freezes the score and reads the last state before releasing inputs.
    game.stop()
    render = getattr(game, "render_stats", None) or {}
    cadence = getattr(game, "cadence_stats", None)
    if isinstance(cadence, dict):
        # Includes losses after the final receipt.
        result["dropped"] = cadence.get("dropped", result["dropped"])
    result.update(
        video=game.video, driver_error=getattr(game, "driver_error", None),
        elapsed_s=getattr(game, "elapsed_s", render.get("game_s", result["elapsed_s"])),
        wall_capped_s=render.get("wall_capped_s", getattr(game, "wall_capped", None)),
    )
    if not result.get("unscored"):
        reading = game.reading or {}
        result.update(score=game.get_score(), raw_best=game.best_value,
                      raw_terminal=reading.get("value"), terminal_state=reading.get("state"))


def _visible_frame(frames: Path) -> bool:
    # Decode only after stop(). A loading screen may be blank, so try later samples too.
    for path in frames.glob("*.jpg"):
        with contextlib.suppress(OSError), Image.open(path) as image:
            if image.format == "JPEG" and any(lo < hi for lo, hi in image.convert("RGB").getextrema()):
                return True
    return False


def _fail_reasons(result: dict, frames: Path) -> list[str]:
    wire = result["wire"]
    video = result["video"]
    reasons = []
    if result["error"]:
        reasons.append("runtime_error")
    if result.get("driver_error"):
        reasons.append("driver_error")
    if result.get("decision_timeout"):
        reasons.append("decision_timeout")
    if result["protocol_errors"]:
        reasons.append("protocol_errors")
    if not result["frames_saved"]:
        reasons.append("no_frames")
    elif not _visible_frame(frames):
        reasons.append("no_visible_frames")
    if not video or not Path(video).is_file() or not Path(video).stat().st_size:
        reasons.append("missing_video")
    elapsed = result["elapsed_s"]
    if result.get("wall_capped_s") is not None or not math.isfinite(elapsed) or elapsed < result["target_s"]:
        reasons.append("truncated")
    if not result["non_skip_accepted"]:
        reasons.append("no_non_skip_accepted")
    elif result["non_skip_unconfirmed"] == result["non_skip_accepted"]:
        reasons.append("no_confirmed_non_skip")
    if result["solver_mode"] != "sample" and not wire.get("play_responses"):
        reasons.append("missing_model_response")
    if wire.get("http_errors"):
        reasons.append("model_http_error")
    if wire.get("unmatched"):
        reasons.append("wire_unmatched")
    if not result.get("unscored") and (result["score"] is None or not math.isfinite(result["score"])):
        reasons.append("missing_score")
    return reasons


def run_eval(args: argparse.Namespace) -> dict:
    out = Path(args.out).resolve()
    pack, harness = Path(args.pack_dir).resolve(), Path(args.harness_dir).resolve()
    if (ROOT / ".git").exists() and out.is_relative_to(ROOT):
        raise ValueError("Choose an output directory outside the Git checkout")
    published_sample = _published_sdk_sample(harness, args.game)
    out.mkdir(parents=True, exist_ok=False)
    _runtime_env(args.seed)
    gga = harness / "gga"
    digests = {
        "agent_sha256": _sha(AGENT_PATH),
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
        ok=False, error=None, score=None, raw_best=None, raw_terminal=None, elapsed_s=0.0, wall_s=0.0,
        steps=0, protocol_errors=0, video=None, target_s=args.minutes * 60,
        frames_saved=0, first_frame=None, successful_actions=0,
        non_skip_accepted=0, non_skip_unconfirmed=0, dropped=0, replaced=0, refused=0,
    )
    game = mod = None
    stats = {}
    solvers = set()
    twin_dir = None
    t0 = time.monotonic()
    try:
        sys.path.insert(0, str(pack))
        from gga_practice.install import install

        twin_dir = Path(tempfile.mkdtemp(prefix="gga_eval_"))
        if published_sample:
            install(harness=harness, target=twin_dir, games=[], include_samples=True, as_hidden=False)
        else:
            install(harness=harness, target=twin_dir, games=[args.game], include_samples=False, as_hidden=True)
        from gga import lockstep
        from gga.agent_worker import DECISION_LIMIT_S
        from gga.game import Game
        from gga.protocol import Action, EpisodeEnded

        result["target_s"] = lockstep.frames(args.minutes * 60) / lockstep.FPS
        mod = _import_agent(AGENT_PATH)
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
                "decision_limit_s": DECISION_LIMIT_S,
                "hashes": digests, "model": result["model"],
                "sample_routes": sample_routes, "published_sample": published_sample,
                "as_hidden": not published_sample,
            },
            sort_keys=True, ensure_ascii=False, default=str,
        )
        result["config_sha256"] = hashlib.sha256(cfg_blob.encode("utf-8")).hexdigest()

        def playing():
            return game is not None and not game.is_terminal()

        with _chat_wire(out / "wire", chat_url, mod, playing) as stats, contextlib.ExitStack() as episode:
            if not (sample_routes and published_sample):
                _wait_ready(mod)
            agent = mod.Agent()
            video_dir, frames_dir = out / "video", out / "frames"
            video_dir.mkdir()
            frames_dir.mkdir()
            trace = episode.enter_context((out / "actions.jsonl").open("w", encoding="utf-8", buffering=65536))
            game = Game(args.game, video_dir=str(video_dir))
            episode.callback(_finish_game, game, agent, result)
            game.initialize({"minutes": float(args.minutes)})
            result["unscored"] = published_sample and game.reader is None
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
                result["elapsed_s"] = float(obs.elapsed_s)
                if rem is not None and float(rem) <= 0.0:
                    break
                step_t0 = time.monotonic()
                act = agent.step(obs, tools)
                step_s = time.monotonic() - step_t0
                result["steps"] += 1
                if not isinstance(act, Action):
                    result["protocol_errors"] += 1
                    act = Action("skip", {})
                # Measure the local decision only. Waiting for the SDK's next grid
                # point in handle_tool() is outside the gateway's RPC deadline.
                if step_s > DECISION_LIMIT_S:
                    result["decision_timeout"] = dict(frame=obs.frame, step_s=step_s, limit_s=DECISION_LIMIT_S)
                    receipt = None
                else:
                    receipt = game.handle_tool(act.tool, act.params or {})
                # The SDK samples in the background. This aggregate is observed at
                # receipt time, not a fresh reading of the agent's earlier frame.
                peak, peak_at = game.best_value, getattr(game, "elapsed_s", None)
                fields = _agent_log_fields(agent)
                solvers.add(fields["active_solver"])
                if obs.elapsed_s >= next_frame_s and isinstance(obs.image, bytes) and obs.image:
                    (frames_dir / f"{obs.frame:06d}.jpg").write_bytes(obs.image)
                    if not result["frames_saved"]:
                        result["first_frame"] = {"frame": obs.frame, "t": obs.elapsed_s}
                    result["frames_saved"] += 1
                    next_frame_s = obs.elapsed_s + 5.0
                trace.write(json.dumps({
                    "t": obs.elapsed_s, "frame": obs.frame, "step_ms": round(step_s * 1000, 2),
                    **fields,
                    "tool": act.tool, "params": act.params or {}, "receipt": receipt,
                    "last_action": getattr(obs, "last_action", None),
                    "program_left_s": getattr(obs, "program_left_s", None),
                    "raw_peak": peak, "peak_observed_s": peak_at,
                }, default=str) + "\n")
                if "decision_timeout" in result or not _record_receipt(result, act.tool, receipt):
                    break
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}"
    finally:
        if twin_dir is not None:
            shutil.rmtree(twin_dir, ignore_errors=True)
        result["wall_s"] = round(time.monotonic() - t0, 2)
        scripted = result.get("sample_routes") and len(solvers) == 1 and "generic" not in solvers
        result["solver_mode"] = "sample" if scripted else "generic"
        result["wire"] = stats
        if hasattr(mod, "COACH_STATS"):
            result["coach_stats"] = dict(mod.COACH_STATS)
        result["fail_reasons"] = _fail_reasons(result, out / "frames")
        result["ok"] = not result["fail_reasons"]
        (out / "RESULT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Run one GGA practice eval.")
    ap.add_argument("--game", required=True)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--harness-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not math.isfinite(args.minutes) or args.minutes <= 0:
        raise SystemExit(f"invalid --minutes: need finite value > 0, got {args.minutes!r}")
    if not AGENT_PATH.is_file():
        raise SystemExit(f"missing agent.py: {AGENT_PATH}")
    res = run_eval(args)
    fail = ";".join(res.get("fail_reasons") or []) or "-"
    print("EVAL_DONE", args.game, f"ok={res['ok']}", f"score={res['score']}", f"steps={res['steps']}", f"fail={fail}", flush=True)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
