"""Run the 4 official GGA practice games locally through the unified ChimeraAgent.step()
submission contract, reusing system Chrome with zero edits to official `data/gga/`.

Records true P0 step_ms (outside debug HUD rendering), grid hit/miss ratio, ActionLedger
frame attribution, Hero candidate tracking, and saves a 4-game Jarvis HUD composite.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
for p in (str(PROJECT_ROOT), str(DATA_ROOT), str(PROJECT_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.telemetry_json import dumps as report_json_dumps

def _patch_playwright_chrome() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    exe = next((p for p in candidates if os.path.isfile(p)), None)

    from playwright.async_api._generated import BrowserType as AsyncBrowserType

    orig_launch = AsyncBrowserType.launch

    async def _launch_with_local_chrome(self, *args, **kwargs):
        if exe:
            kwargs.setdefault("executable_path", exe)
        if "args" in kwargs and isinstance(kwargs["args"], list):
            kwargs["args"] = [a for a in kwargs["args"] if not a.startswith("--use-angle=gl-egl")]
            if "--no-sandbox" not in kwargs["args"]:
                kwargs["args"].append("--no-sandbox")
        return await orig_launch(self, *args, **kwargs)

    AsyncBrowserType.launch = _launch_with_local_chrome
    return exe or "playwright-chromium"


def run_one_game(game_id: str, seconds: float = 14.0, perf_profile: bool = False) -> dict[str, Any]:
    from gga.game import Game
    from gga.lockstep import frames
    from src.action_ledger import receipt_status
    from src.chimera_agent import ChimeraAgent
    from src.neural_virtual_mod import decode_jpeg_bgr

    out_dir = PROJECT_ROOT / "runs" / "inspect" / game_id
    out_dir.mkdir(parents=True, exist_ok=True)

    agent = ChimeraAgent(enable_ocr=True, capture_hud=not perf_profile)
    game = Game(game_id)
    game.initialize({"minutes": seconds / 60.0})

    obs = game.get_observation()
    tools = game.tools()
    info = obs.info or {}
    w, h = int(info.get("width", 1600)), int(info.get("height", 1000))

    if not perf_profile:
        cv2.imwrite(str(out_dir / "frame_00_start.jpg"), decode_jpeg_bgr(obs.image), [cv2.IMWRITE_JPEG_QUALITY, 85])

    best_hud = None
    best_hud_score = -1.0
    decisions: list[dict[str, Any]] = []
    entity_counts: list[int] = []
    frames_per_obs: list[int] = []
    verdict_hits = 0
    verdict_misses = 0
    cur_miss_streak = 0
    max_miss_streak = 0
    cadence = int(info.get("grid_frames", 4) or 4)
    terminal_frame = frames(seconds)

    try:
        while not game.is_terminal() and obs.frame < terminal_frame:
            src_frame = int(getattr(obs, "frame", 0) or 0)
            t_outer0 = time.perf_counter()
            act = agent.step(obs, tools)
            step_ms = (time.perf_counter() - t_outer0) * 1000.0
            verdict = game.handle_tool(act.tool, act.params)
            hit, receipt_reason = receipt_status(verdict, act.tool, src_frame, cadence, terminal_frame)
            decisions.append({
                "source_frame": src_frame,
                "tool": act.tool,
                "outer_step_ms": step_ms,
                "receipt": verdict,
                "next_grid_hit": hit,
                "receipt_reason": receipt_reason,
            })
            if hit is True:
                verdict_hits += 1
                cur_miss_streak = 0
            elif hit is False:
                verdict_misses += 1
                cur_miss_streak += max(1, (verdict["frame"] - src_frame) // cadence - 1)
                max_miss_streak = max(max_miss_streak, cur_miss_streak)

            st = agent._last_state
            frames_per_obs.append(len(obs.frames or []))
            if st is not None:
                entity_counts.append(len(st.entities))

            # Render debug HUD strictly OFF in perf_profile!
            if (not perf_profile) and st is not None and not agent.bootstrap.active and not st.scene_cut and obs.elapsed_s >= 1.4:
                stable_ents = sum(1 for e in st.entities if e.age >= 2)
                richness = (
                    (10.0 if st.perception_mode == "TRACKING" else 4.0)
                    + stable_ents * 2.0
                    + (30.0 if st.hero_id else 0.0)
                    + len(st.ttc_alerts) * 8.0
                )
                if richness > best_hud_score or best_hud is None:
                    best_hud_score = richness
                    best_hud = agent.mod.render_jarvis_hud(max_width=760)

            if game.is_terminal():
                break
            obs = game.get_observation()
    finally:
        agent.ocr.close()
        try:
            game.stop()
        except Exception:
            pass

    if not perf_profile:
        if best_hud is None:
            best_hud = agent.mod.render_jarvis_hud(max_width=760)
        if best_hud is not None:
            cv2.imwrite(str(out_dir / "jarvis_hud.jpg"), best_hud, [cv2.IMWRITE_JPEG_QUALITY, 86])

    outer_step_ms = [item["outer_step_ms"] for item in decisions]
    wall_latencies = [item["receipt"]["wall_latency_s"] for item in decisions
                      if item["receipt"].get("wall_latency_s") is not None]
    tel = agent.telemetry_summary()
    summary = {
        "game_id": game_id,
        "perf_profile": perf_profile,
        "viewport": [w, h],
        "final_elapsed_s": round(float(obs.elapsed_s), 2),
        "avg_frames_per_obs": round(float(np.mean(frames_per_obs)) if frames_per_obs else 0.0, 2),
        "avg_entities": round(float(np.mean(entity_counts)) if entity_counts else 0.0, 2),
        "max_entities": int(max(entity_counts)) if entity_counts else 0,
        "outer_p50_step_ms": round(float(np.percentile(outer_step_ms, 50)) if outer_step_ms else 0.0, 2),
        "outer_p95_step_ms": round(float(np.percentile(outer_step_ms, 95)) if outer_step_ms else 0.0, 2),
        "outer_p99_step_ms": round(float(np.percentile(outer_step_ms, 99)) if outer_step_ms else 0.0, 2),
        "p50_wall_latency_ms": round(float(np.percentile(wall_latencies, 50) * 1000) if wall_latencies else 0.0, 1),
        "p95_wall_latency_ms": round(float(np.percentile(wall_latencies, 95) * 1000) if wall_latencies else 0.0, 1),
        "p99_wall_latency_ms": round(float(np.percentile(wall_latencies, 99) * 1000) if wall_latencies else 0.0, 1),
        "verdict_next_grid_hits": verdict_hits,
        "verdict_next_grid_misses": verdict_misses,
        "verdict_unmatched_decisions": len(decisions) - verdict_hits - verdict_misses,
        "max_consecutive_misses": max_miss_streak,
        "ocr_warmup_ok": agent.ocr.warmup_ok,
        "decision_trace": decisions,
        **tel,
    }
    (out_dir / "summary.json").write_text(report_json_dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_composite_preview(game_ids: list[str]) -> Path:
    assets_dir = PROJECT_ROOT / "docs" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    panels = []
    cell_w, cell_h = 640, 420
    for gid in game_ids:
        p = PROJECT_ROOT / "runs" / "inspect" / gid / "jarvis_hud.jpg"
        if not p.exists():
            continue
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        scale = min(cell_w / w, (cell_h - 28) / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((cell_h, cell_w, 3), 12, dtype=np.uint8)
        cv2.putText(canvas, f"GAME: {gid}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (100, 240, 180), 1, cv2.LINE_AA)
        y0 = 28 + (cell_h - 28 - nh) // 2
        x0 = (cell_w - nw) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
        panels.append(canvas)

    grid = np.vstack([np.hstack([panels[0], panels[1]]), np.hstack([panels[2], panels[3]])]) if len(panels) == 4 else np.hstack(panels)
    out_path = assets_dir / "practice_4games_jarvis_hud.jpg"
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 84])
    return out_path


def _worker_run(args: tuple[str, float, bool]) -> dict[str, Any]:
    gid, secs, perf = args
    cv2.setNumThreads(1)
    _patch_playwright_chrome()
    return run_one_game(gid, seconds=secs, perf_profile=perf)


def main() -> None:
    os.environ.setdefault("GGA_HEADLESS", "1")
    exe = _patch_playwright_chrome()
    secs = float(os.environ.get("OBSERVE_SECONDS", "14.0"))
    perf = os.environ.get("PERF_PROFILE", "0") == "1"
    print(f"Using browser (4-way parallel, unified ChimeraAgent, secs={secs}, perf={perf}): {exe}", flush=True)
    games = ["off_line", "asteroid_capitalist", "blarglike", "cavebots"]
    results = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_worker_run, [(gid, secs, perf) for gid in games]):
            print(f"\n=== Completed {res['game_id']} ===", flush=True)
            print(report_json_dumps(res, indent=2), flush=True)
            results.append(res)

    if not perf:
        preview = build_composite_preview(games)
        print(f"\nComposite Jarvis HUD saved to: {preview}", flush=True)
    report_path = PROJECT_ROOT / "runs" / "inspect" / ("perf_2000_summary.json" if perf else "all_summary.json")
    report_path.write_text(report_json_dumps(results, indent=2), encoding="utf-8")
    print(f"Report saved to: {report_path}", flush=True)


if __name__ == "__main__":
    main()
