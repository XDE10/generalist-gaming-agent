#!/usr/bin/env python3
"""Lockstep smoke + __GGA_BENCH__ regression for all Game Forge titles (S01–S20).

Uses official gga.Game (20 FPS lockstep) with games.forge_merged.json.
Writes runs/forge_regress/<game_id>/summary.json and frame_*.jpg.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
SRC = PROJECT / "src"
sys.path.insert(0, str(DATA))
sys.path.insert(0, str(SRC))

from game_forge.merge_registry import MERGED, merge_forge_into_registry
from telemetry_json import dumps as report_json_dumps

os.environ.setdefault("GGA_HEADLESS", "1")
os.environ.setdefault("GGA_GAMES_JSON", str(MERGED))


def _patch_playwright_chrome() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    exe = next((p for p in candidates if os.path.isfile(p)), None)
    if not exe:
        return ""
    from playwright.async_api._generated import BrowserType as AsyncBrowserType

    orig = AsyncBrowserType.launch

    async def _launch(self, *args, **kwargs):
        kwargs.setdefault("executable_path", exe)
        if isinstance(kwargs.get("args"), list):
            kwargs["args"] = [a for a in kwargs["args"] if not a.startswith("--use-angle=gl-egl")]
        return await orig(self, *args, **kwargs)

    AsyncBrowserType.launch = _launch
    return exe


def ensure_merged_registry() -> Path:
    out = Path(os.environ["GGA_GAMES_JSON"])
    if not out.is_file():
        merge_forge_into_registry(out_path=out)
    # refresh forge readers in gga
    import importlib
    import gga.readers as readers_mod

    importlib.reload(readers_mod)
    return out


def infer_openers(controls: str, w: int, h: int) -> list[tuple[str, dict]]:
    c = controls.lower()
    actions: list[tuple[str, dict]] = []
    if "space" in c:
        actions.append(("press_key", {"key": "Space", "hold_ms": 120}))
    if "click" in c or "play" in c:
        actions.append(("click", {"x": w // 2, "y": int(h * 0.37)}))
        actions.append(("click", {"x": w // 2, "y": int(h * 0.52)}))
    if "any key" in c or "any arrow" in c:
        actions.append(("press_key", {"key": "Enter", "hold_ms": 80}))
    if not actions:
        actions.append(("press_key", {"key": "Space", "hold_ms": 100}))
    return actions


def run_game(game_id: str, seconds: float, mutate: bool, seed: int, out_root: Path) -> dict:
    from gga.game import Game
    from gga.protocol import Action
    import cv2
    from neural_virtual_mod import decode_jpeg_bgr

    out_dir = out_root / game_id
    out_dir.mkdir(parents=True, exist_ok=True)

    game = Game(game_id)
  # mutate URL via env? — append query on navigation: gateway uses entry URL only
    # Pass query via GGA_PAGE_QUERY if we add it; for mutate runs use holdout manifest URLs later.
    # Short-term: set page seed only; mutate tests use holdout runner.
    game.initialize({"minutes": max(0.25, seconds / 60.0)})

    obs = game.get_observation()
    info = obs.info or {}
    w, h = int(info.get("width", 1280)), int(info.get("height", 720))
    controls = str(info.get("controls", ""))

    probes: list[dict] = []
    scores: list[float | None] = []
    phases: list[str] = []
    frame_idx = 0

    try:
        cv2.imwrite(str(out_dir / f"frame_{frame_idx:02d}_menu.jpg"), decode_jpeg_bgr(obs.image), [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_idx += 1
        probes.append(_bench_probe(game))

        for tool, params in infer_openers(controls, w, h):
            game.handle_tool(tool, params)
            obs = game.get_observation()
            probes.append(_bench_probe(game))
            scores.append(game.get_score())
            time.sleep(0.05)

        turns = 0
        while not game.is_terminal() and obs.elapsed_s < seconds - 0.2 and turns < 40:
            game.handle_tool("press_key", {"key": "Space", "hold_ms": 80})
            obs = game.get_observation()
            if turns % 3 == 0:
                probes.append(_bench_probe(game))
                scores.append(game.get_score())
                if frame_idx < 6:
                    cv2.imwrite(
                        str(out_dir / f"frame_{frame_idx:02d}_play.jpg"),
                        decode_jpeg_bgr(obs.image),
                        [cv2.IMWRITE_JPEG_QUALITY, 85],
                    )
                    frame_idx += 1
            if probes:
                phases.append(str(probes[-1].get("phase", "")))
            turns += 1
    finally:
        try:
            game.stop()
        except Exception:
            pass

    good = [p for p in probes if p and p.get("ok")]
    ok_bench = len(good) >= 2
    degraded = any(p.get("degraded") for p in good)
    ok_reader = any(
        isinstance(p.get("reader"), dict)
        and p["reader"].get("state") in {"loading", "menu", "playing", "terminal", "setup"}
        for p in good
    )
    summary = {
        "game_id": game_id,
        "seconds_budget": seconds,
        "mutate": mutate,
        "seed": seed,
        "viewport": [w, h],
        "probe_count": len(probes),
        "bench_ok": ok_bench,
        "reader_ok": ok_reader,
        "phases_seen": sorted(set(phases)),
        "scores_polled": [s for s in scores if s is not None],
        "last_probe": probes[-1] if probes else None,
        "bench_degraded_stub": degraded,
        "final_elapsed_s": round(float(obs.elapsed_s), 3),
    }
    (out_dir / "summary.json").write_text(report_json_dumps(summary, indent=2), encoding="utf-8")
    return summary


def _bench_probe(game) -> dict:
    with game._lock:
        try:
            reading = game._run(game._browser.read())
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
    if not isinstance(reading, dict):
        return {"ok": False, "reason": "no_reading"}
    details = reading.get("details") if isinstance(reading.get("details"), dict) else {}
    phase = details.get("bench_phase") or reading.get("state")
    sid = details.get("seed_id")
    ok = reading.get("state") not in (None, "unavailable") and bool(sid)
    degraded = sid == "BOOT"
    return {
        "ok": bool(ok),
        "degraded": degraded,
        "phase": phase,
        "score": details.get("bench_hp"),
        "reader": reading,
        "meta": {"seed_id": sid},
        "hero": details.get("bench_hero"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Forge lockstep + __GGA_BENCH__ regression")
    parser.add_argument("--seconds", type=float, default=12.0, help="Game-time seconds per title")
    parser.add_argument("--games", nargs="*", help="Subset of game ids (default: all forge)")
    parser.add_argument("--mutate-subset", action="store_true", help="Also run holdout mutate list")
    parser.add_argument("--out", type=Path, default=PROJECT / "runs" / "forge_regress")
    args = parser.parse_args()

    merged = ensure_merged_registry()
    browser = _patch_playwright_chrome()
    print(f"Registry: {merged}", flush=True)
    if browser:
        print(f"Browser: {browser}", flush=True)

    from game_forge.merge_registry import forge_game_ids

    game_ids = args.games or forge_game_ids()
    from gga.spec import load_games

    games = load_games(merged)
    missing = [g for g in game_ids if g not in games]
    if missing:
        raise SystemExit(f"Unknown forge ids in registry: {missing}")

    results = []
    failures = 0
    for gid in game_ids:
        print(f"\n=== {gid} ===", flush=True)
        try:
            summary = run_game(gid, args.seconds, mutate=False, seed=0, out_root=args.out)
            print(report_json_dumps(summary, indent=2), flush=True)
            if not summary.get("bench_ok"):
                failures += 1
            results.append(summary)
        except Exception as exc:
            failures += 1
            err = {"game_id": gid, "error": str(exc)}
            results.append(err)
            print(report_json_dumps(err, indent=2), flush=True)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "games": len(game_ids),
        "failures": failures,
        "results": results,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "all_summary.json").write_text(report_json_dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out / 'all_summary.json'} failures={failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
