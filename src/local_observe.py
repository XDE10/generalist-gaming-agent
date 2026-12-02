"""Run the 4 official GGA practice games locally through the unified ChimeraAgent.step()
submission contract, reusing system Chrome with zero edits to official `data/gga/`.

Records true P0 step_ms (outside debug HUD rendering), grid hit/miss ratio, ActionLedger
frame attribution, Hero candidate tracking, and saves a 4-game Jarvis HUD composite.
"""
from __future__ import annotations

import json
import os
import sys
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

os.environ.setdefault("GGA_HEADLESS", "1")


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


def run_one_game(game_id: str, seconds: float = 14.0) -> dict[str, Any]:
    from gga.game import Game
    from src.chimera_agent import ChimeraAgent
    from src.neural_virtual_mod import decode_jpeg_bgr

    out_dir = PROJECT_ROOT / "runs" / "inspect" / game_id
    out_dir.mkdir(parents=True, exist_ok=True)

    agent = ChimeraAgent(enable_ocr=True, sync_ocr_on_menu=False)
    game = Game(game_id)
    game.initialize({"minutes": seconds / 60.0})

    obs = game.get_observation()
    tools = game.tools()
    info = obs.info or {}
    w, h = int(info.get("width", 1600)), int(info.get("height", 1000))

    cv2.imwrite(str(out_dir / "frame_00_start.jpg"), decode_jpeg_bgr(obs.image), [cv2.IMWRITE_JPEG_QUALITY, 85])

    best_hud = None
    best_hud_score = -1.0
    wall_latencies: list[float] = []
    entity_counts: list[int] = []
    frames_per_obs: list[int] = []

    try:
        while not game.is_terminal():
            act = agent.step(obs, tools)
            st = agent._last_state
            frames_per_obs.append(len(obs.frames or []))
            if st is not None:
                entity_counts.append(len(st.entities))

            verdict = game.handle_tool(act.tool, act.params)
            wl = verdict.get("wall_latency_s")
            if wl is not None:
                wall_latencies.append(float(wl))

            # Render debug HUD strictly AFTER handle_tool so it never pollutes step latency
            if st is not None and not agent.bootstrap.active and not st.scene_cut and obs.elapsed_s >= 1.4:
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
            if obs.elapsed_s >= seconds - 0.3:
                break
    finally:
        agent.ocr.close()
        try:
            game.stop()
        except Exception:
            pass

    if best_hud is None:
        best_hud = agent.mod.render_jarvis_hud(max_width=760)
    if best_hud is not None:
        cv2.imwrite(str(out_dir / "jarvis_hud.jpg"), best_hud, [cv2.IMWRITE_JPEG_QUALITY, 86])

    tel = agent.telemetry_summary()
    summary = {
        "game_id": game_id,
        "viewport": [w, h],
        "final_elapsed_s": round(float(obs.elapsed_s), 2),
        "avg_frames_per_obs": round(float(np.mean(frames_per_obs)) if frames_per_obs else 0.0, 2),
        "avg_entities": round(float(np.mean(entity_counts)) if entity_counts else 0.0, 2),
        "max_entities": int(max(entity_counts)) if entity_counts else 0,
        "p50_wall_latency_ms": round(float(np.percentile(wall_latencies, 50) * 1000) if wall_latencies else 0.0, 1),
        "p95_wall_latency_ms": round(float(np.percentile(wall_latencies, 95) * 1000) if wall_latencies else 0.0, 1),
        **tel,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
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


def _worker_run(args: tuple[str, float]) -> dict[str, Any]:
    gid, secs = args
    _patch_playwright_chrome()
    return run_one_game(gid, seconds=secs)


def main() -> None:
    exe = _patch_playwright_chrome()
    print(f"Using local browser (4-way parallel, unified ChimeraAgent): {exe}", flush=True)
    games = ["off_line", "asteroid_capitalist", "blarglike", "cavebots"]
    results = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_worker_run, [(gid, 14.0) for gid in games]):
            print(f"\n=== Completed {res['game_id']} ===", flush=True)
            print(json.dumps(res, indent=2), flush=True)
            results.append(res)

    preview = build_composite_preview(games)
    report_path = PROJECT_ROOT / "runs" / "inspect" / "all_summary.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nComposite Jarvis HUD saved to: {preview}", flush=True)


if __name__ == "__main__":
    main()
