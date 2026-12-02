"""Run the 4 official GGA practice games locally via official lockstep engine,
reusing system Chrome (zero extra browser downloads), and capture:
- Real 20FPS latency / frame-rate / protocol telemetry
- First-screen + mid-play Neural Virtual Mod & Jarvis HUD visualizations
- A lightweight 4-game composite preview image in docs/assets/ for GitHub / 6 Pro review.

Game-agnostic probe only: infers opener from obs.info["controls"] text, no game_id branches.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
if str(DATA_ROOT) not in sys.path:
    sys.path.insert(0, str(DATA_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

os.environ.setdefault("GGA_HEADLESS", "1")

# Monkey-patch Playwright chromium.launch to reuse local Chrome/Edge without editing official gga/
def _patch_playwright_chrome() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    exe = next((p for p in candidates if os.path.isfile(p)), None)
    if not exe:
        raise FileNotFoundError("No local Chrome or Edge found for Playwright.")

    from playwright.async_api._generated import BrowserType as AsyncBrowserType

    orig_launch = AsyncBrowserType.launch

    async def _launch_with_local_chrome(self, *args, **kwargs):
        kwargs.setdefault("executable_path", exe)
        # Filter out Linux-only EGL flags just in case
        if "args" in kwargs and isinstance(kwargs["args"], list):
            kwargs["args"] = [a for a in kwargs["args"] if not a.startswith("--use-angle=gl-egl")]
        return await orig_launch(self, *args, **kwargs)

    AsyncBrowserType.launch = _launch_with_local_chrome
    return exe


def infer_generic_openers(controls: str, w: int, h: int) -> list[tuple[str, dict[str, Any]]]:
    """Generic brief parser (no game_id): decide opening actions from controls text."""
    c = controls.lower()
    actions: list[tuple[str, dict[str, Any]]] = []
    if "space" in c:
        actions.append(("press_key", {"key": "Space", "hold_ms": 100}))
    if "click" in c and ("play" in c or "start" in c):
        # Top-most primary button in vertical menus often sits around y=0.37..0.42
        actions.append(("click", {"x": w // 2, "y": int(h * 0.37)}))
        actions.append(("click", {"x": w // 2, "y": int(h * 0.50)}))
    if "press any key" in c or "enter" in c:
        actions.append(("press_key", {"key": "Enter", "hold_ms": 100}))
    if not actions:
        actions.append(("press_key", {"key": "Space", "hold_ms": 100}))
        actions.append(("click", {"x": w // 2, "y": int(h * 0.38)}))
    return actions


def infer_probe_keys(controls: str) -> list[str]:
    c = controls.lower()
    if "arrow" in c:
        return ["ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp"]
    if "wasd" in c:
        return ["d", "s", "a", "w"]
    return ["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown"]


def run_one_game(game_id: str, seconds: float = 16.0) -> dict[str, Any]:
    from gga.game import Game
    from gga.protocol import Action
    from neural_virtual_mod import NeuralVirtualMod, decode_jpeg_bgr
    from ui_bootstrap import UIBootstrapEngine

    out_dir = PROJECT_ROOT / "runs" / "inspect" / game_id
    out_dir.mkdir(parents=True, exist_ok=True)

    mod = NeuralVirtualMod(proc_width=320, max_entities=32)
    bootstrap = UIBootstrapEngine()
    game = Game(game_id)
    game.initialize({"minutes": seconds / 60.0})

    obs = game.get_observation()
    info = obs.info or {}
    w, h = int(info.get("width", 1600)), int(info.get("height", 1000))
    controls = str(info.get("controls", ""))
    probe_keys = infer_probe_keys(controls)

    first_bgr = decode_jpeg_bgr(obs.image)
    cv2.imwrite(str(out_dir / "frame_00_start.jpg"), first_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])

    step_times_ms = []
    mod_times_ms = []
    entity_counts = []
    frames_per_obs = []
    mode_counts: dict[str, int] = {}
    bootstrap_reasons: list[str] = []
    bootstrap_done_s: float | None = None
    hero_locks = 0
    ttc_hits = 0
    best_hud = None
    best_hud_score = -1.0
    turn = 0

    try:
        while not game.is_terminal():
            t0 = time.perf_counter()
            st = mod.update(obs)
            mod_times_ms.append(st.process_ms)
            entity_counts.append(len(st.entities))
            frames_per_obs.append(len(obs.frames or []))
            mode_counts[st.perception_mode] = mode_counts.get(st.perception_mode, 0) + 1
            if st.hero_id is not None:
                hero_locks += 1
            if st.ttc_alerts:
                ttc_hits += 1

            # A visual scene cut is not death evidence. Re-entry must be triggered
            # by an independent lifecycle signal (HUD zero, explicit game-over UI, etc.).

            boot_cmd = None
            if mod.last_small_bgr is not None:
                boot_cmd = bootstrap.step(
                    mod.last_small_bgr,
                    controls,
                    w,
                    h,
                    st.motion_ratio,
                    st.scene_cut,
                    float(obs.elapsed_s),
                )

            if boot_cmd is None and bootstrap_done_s is None:
                bootstrap_done_s = round(float(obs.elapsed_s), 2)

            # Capture clearest gameplay HUD frame (only after bootstrap succeeded and not on a scene cut)
            if not bootstrap.active and not st.scene_cut and obs.elapsed_s >= 1.4:
                stable_ents = sum(1 for e in st.entities if e.age >= 2)
                richness = (
                    (10.0 if st.perception_mode == "TRACKING" else 4.0)
                    + stable_ents * 2.0
                    + (25.0 if st.hero_id else 0.0)
                    + len(st.ttc_alerts) * 8.0
                )
                if richness > best_hud_score or best_hud is None:
                    best_hud_score = richness
                    best_hud = mod.render_jarvis_hud(max_width=760)

            if boot_cmd is not None:
                tool_name, params, reason = boot_cmd
                bootstrap_reasons.append(reason)
                act = Action(tool_name, params)
            else:
                k = probe_keys[(turn // 4) % len(probe_keys)]
                if turn % 4 == 0:
                    # 4-frame (200ms) pulse + explicit 0-frame release (per CHIMERA v3.0 spec)
                    act = Action(
                        "sequence",
                        {
                            "steps": [
                                {"keys": [k], "duration_frames": 4},
                                {"keys": [], "duration_frames": 0},
                            ]
                        },
                    )
                else:
                    act = Action("skip", {})

            step_ms = (time.perf_counter() - t0) * 1000.0
            step_times_ms.append(step_ms)

            game.handle_tool(act.tool, act.params)
            turn += 1
            if game.is_terminal():
                break
            obs = game.get_observation()
            if obs.elapsed_s >= seconds - 0.3:
                break
    finally:
        try:
            game.stop()
        except Exception:
            pass

    if best_hud is None:
        best_hud = mod.render_jarvis_hud(max_width=760)
    if best_hud is not None:
        cv2.imwrite(str(out_dir / "jarvis_hud.jpg"), best_hud, [cv2.IMWRITE_JPEG_QUALITY, 86])

    dominant_mode = max(mode_counts.items(), key=lambda kv: kv[1])[0] if mode_counts else "UNKNOWN"
    summary = {
        "game_id": game_id,
        "viewport": [w, h],
        "turns": turn,
        "final_elapsed_s": round(float(obs.elapsed_s), 2),
        "bootstrap_done_s": bootstrap_done_s,
        "bootstrap_actions": bootstrap_reasons[:6],
        "bootstrap_uncertain": bootstrap.bootstrap_uncertain,
        "bootstrap_attempts": bootstrap.attempt_idx,
        "dominant_mode": dominant_mode,
        "mode_counts": mode_counts,
        "avg_frames_per_obs": round(float(np.mean(frames_per_obs)) if frames_per_obs else 0.0, 2),
        "p50_step_ms": round(float(np.percentile(step_times_ms, 50)) if step_times_ms else 0.0, 2),
        "p95_step_ms": round(float(np.percentile(step_times_ms, 95)) if step_times_ms else 0.0, 2),
        "p50_mod_ms": round(float(np.percentile(mod_times_ms, 50)) if mod_times_ms else 0.0, 2),
        "avg_entities": round(float(np.mean(entity_counts)) if entity_counts else 0.0, 2),
        "max_entities": int(max(entity_counts)) if entity_counts else 0,
        "hero_lock_turns": hero_locks,
        "ttc_alert_turns": ttc_hits,
        "last_wall_latency_s": (obs.last_action or {}).get("wall_latency_s"),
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
        # Letterbox into uniform cell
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

    if len(panels) == 4:
        grid = np.vstack([np.hstack([panels[0], panels[1]]), np.hstack([panels[2], panels[3]])])
    elif panels:
        grid = np.hstack(panels)
    else:
        raise RuntimeError("No HUD panels captured.")

    out_path = assets_dir / "practice_4games_jarvis_hud.jpg"
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 84])
    return out_path


def _worker_run(args: tuple[str, float]) -> dict[str, Any]:
    gid, secs = args
    _patch_playwright_chrome()
    return run_one_game(gid, seconds=secs)


def main() -> None:
    from concurrent.futures import ProcessPoolExecutor

    exe = _patch_playwright_chrome()
    print(f"Using local browser (4-way parallel): {exe}", flush=True)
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
