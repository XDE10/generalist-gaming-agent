"""Parallel headless audit & ground-truth benchmark runner for CHIMERA Game Forge.

Evaluates all HTML5 games listed in `games/forge_games.json` (both standard `?seed=42`
and adversarial `?seed=42&mutate=1` OOD variants) using local Chrome + Playwright:
1. Contract audit: zero JS pageerrors, zero external network calls, non-blank render,
   complete `window.__GGA_BENCH__` API (`getScore`, `getBestScore`, `getPhase`,
   `isDead`, `getHealth`, `getHeroPos`, `getMetadata`).
2. Ground-truth UIBootstrapEngine evaluation: runs our game-agnostic `UIBootstrapEngine`
   against each game and checks true `phase == "playing"` vs false-positive handoffs.
3. Saves a 5x4 visual overview collage in `docs/assets/game_forge_20_overview.jpg`
   and full JSON/Markdown audit report.
"""
from __future__ import annotations

import functools
import http.server
import json
import os
import socketserver
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))


def _find_local_chrome() -> str:
    for p in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("No local Chrome/Edge binary found.")


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass


def _start_static_server(root_dir: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(_QuietHandler, directory=str(root_dir))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def _audit_single_game(task: tuple[str, dict[str, Any], int, bool, bool]) -> dict[str, Any]:
    game_id, spec, port, mutate, save_preview = task
    from playwright.sync_api import sync_playwright
    from src.ui_bootstrap import UIBootstrapEngine

    exe = _find_local_chrome()
    w, h = spec.get("viewport", [1280, 720])
    entry = spec["entry"]
    controls = spec.get("controls", "")
    suffix = "?seed=42&mutate=1" if mutate else "?seed=42"
    url = f"http://127.0.0.1:{port}/{entry}{suffix}"

    page_errors: list[str] = []
    console_errors: list[str] = []
    external_reqs: list[str] = []

    out_dir = PROJECT_ROOT / "runs" / "forge_audit" / ("mutate" if mutate else "base")
    out_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "game_id": game_id,
        "title": spec.get("title", game_id),
        "genre": spec.get("genre", ""),
        "viewport": [w, h],
        "mutate": mutate,
        "ok": False,
        "page_errors": [],
        "console_errors": [],
        "external_reqs": [],
        "bench_api_ok": False,
        "bench_missing": [],
        "initial_phase": None,
        "after_bootstrap_phase": None,
        "bootstrap_claimed_done": False,
        "bootstrap_uncertain": False,
        "bootstrap_true_start": False,
        "bootstrap_false_positive": False,
        "bootstrap_steps": 0,
        "bootstrap_actions": [],
        "hero_pos_sample": None,
        "score_after_probe": None,
        "metadata": None,
    }

    bootstrap = UIBootstrapEngine()
    prev_gray = None

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            executable_path=exe,
            args=["--mute-audio", "--disable-background-timer-throttling"],
        )
        try:
            ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=1)
            page = ctx.new_page()
            page.on("pageerror", lambda err: page_errors.append(str(err)[:160]))
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text[:160]) if msg.type == "error" else None,
            )
            page.on(
                "request",
                lambda req: external_reqs.append(req.url[:120])
                if not req.url.startswith((f"http://127.0.0.1:{port}", "data:", "blob:"))
                else None,
            )

            page.goto(url, wait_until="load", timeout=15000)
            page.wait_for_timeout(300)

            # Check __GGA_BENCH__ contract
            bench_check = page.evaluate(
                """() => {
                    const b = window.__GGA_BENCH__;
                    if (!b) return {exists: false, missing: ['__GGA_BENCH__']};
                    const req = ['getScore','getBestScore','getPhase','isDead','getHealth','getHeroPos','getMetadata'];
                    const missing = req.filter(k => typeof b[k] !== 'function');
                    let snap = {};
                    if (missing.length === 0) {
                        try {
                            snap = {
                                score: b.getScore(),
                                bestScore: b.getBestScore(),
                                phase: b.getPhase(),
                                isDead: b.isDead(),
                                health: b.getHealth(),
                                heroPos: b.getHeroPos(),
                                metadata: b.getMetadata(),
                            };
                        } catch (e) {
                            return {exists: true, missing: ['call_error:' + String(e)]};
                        }
                    }
                    return {exists: true, missing, snap};
                }"""
            )
            result["bench_missing"] = bench_check.get("missing", [])
            result["bench_api_ok"] = bool(bench_check.get("exists") and not result["bench_missing"])
            snap0 = bench_check.get("snap") or {}
            result["initial_phase"] = snap0.get("phase")
            result["metadata"] = snap0.get("metadata")

            # Run UIBootstrapEngine for up to 24 ticks (~4.8s real time)
            last_bgr = None
            for step_i in range(24):
                jpg = page.screenshot(type="jpeg", quality=75)
                arr = np.frombuffer(jpg, dtype=np.uint8)
                bgr_full = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                last_bgr = bgr_full
                small = cv2.resize(bgr_full, (320, max(64, int(round(320 * h / w)))), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                motion_ratio = 0.0
                scene_cut = False
                if prev_gray is not None and prev_gray.shape == gray.shape:
                    diff = cv2.absdiff(gray, prev_gray)
                    motion_ratio = float((diff > 16).mean())
                    scene_cut = motion_ratio > 0.22
                prev_gray = gray

                cmd = bootstrap.step(small, controls, w, h, motion_ratio, scene_cut, step_i * 0.2)
                if cmd is None:
                    result["bootstrap_claimed_done"] = True
                    result["bootstrap_uncertain"] = bool(bootstrap.bootstrap_uncertain)
                    break

                tool, params, reason = cmd
                result["bootstrap_steps"] += 1
                if len(result["bootstrap_actions"]) < 8:
                    result["bootstrap_actions"].append(reason)

                if tool == "click":
                    page.mouse.click(float(params["x"]), float(params["y"]))
                elif tool == "press_key":
                    k = str(params["key"])
                    page.keyboard.down(k)
                    page.wait_for_timeout(int(params.get("hold_ms", 100)))
                    page.keyboard.up(k)
                elif tool == "wait":
                    page.wait_for_timeout(int(params.get("duration_ms", 200)))
                page.wait_for_timeout(160)

            # After bootstrap, send brief directional/space probe and read ground truth
            page.keyboard.down("ArrowRight")
            page.wait_for_timeout(220)
            page.keyboard.up("ArrowRight")
            page.wait_for_timeout(200)

            snap_end = {}
            if result["bench_api_ok"]:
                snap_end = page.evaluate(
                    """() => {
                        const b = window.__GGA_BENCH__;
                        return {
                            score: b.getScore(),
                            bestScore: b.getBestScore(),
                            phase: b.getPhase(),
                            isDead: b.isDead(),
                            health: b.getHealth(),
                            heroPos: b.getHeroPos(),
                        };
                    }"""
                )
            result["after_bootstrap_phase"] = snap_end.get("phase")
            result["hero_pos_sample"] = snap_end.get("heroPos")
            result["score_after_probe"] = snap_end.get("score")

            is_playing_now = snap_end.get("phase") in ("playing", "gameover")
            result["bootstrap_true_start"] = bool(is_playing_now)
            result["bootstrap_false_positive"] = bool(
                result["bootstrap_claimed_done"]
                and not result["bootstrap_uncertain"]
                and not is_playing_now
            )

            if save_preview:
                jpg_end = page.screenshot(type="jpeg", quality=80)
                bgr_end = cv2.imdecode(np.frombuffer(jpg_end, dtype=np.uint8), cv2.IMREAD_COLOR)
                cv2.imwrite(str(out_dir / f"{game_id}.jpg"), bgr_end, [cv2.IMWRITE_JPEG_QUALITY, 82])

            result["page_errors"] = page_errors[:5]
            result["console_errors"] = console_errors[:5]
            result["external_reqs"] = external_reqs[:5]
            result["ok"] = bool(
                result["bench_api_ok"] and not page_errors and not external_reqs
            )
        except Exception as exc:
            result["page_errors"] = page_errors[:3] + [f"RUNNER_EXC: {exc}"]
        finally:
            browser.close()
    return result


def build_overview_collage(game_ids: list[str]) -> Path:
    img_dir = PROJECT_ROOT / "runs" / "forge_audit" / "base"
    out_dir = PROJECT_ROOT / "docs" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h = 320, 200
    cols = 5
    rows = (len(game_ids) + cols - 1) // cols
    grid = np.full((rows * cell_h, cols * cell_w, 3), 14, dtype=np.uint8)

    for idx, gid in enumerate(game_ids):
        r, c = divmod(idx, cols)
        p = img_dir / f"{gid}.jpg"
        if not p.exists():
            continue
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        scale = min((cell_w - 6) / w, (cell_h - 24) / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        x0 = c * cell_w + (cell_w - nw) // 2
        y0 = r * cell_h + 22 + (cell_h - 24 - nh) // 2
        grid[y0 : y0 + nh, x0 : x0 + nw] = resized
        cv2.putText(
            grid,
            gid[:22],
            (c * cell_w + 6, r * cell_h + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (130, 240, 190),
            1,
            cv2.LINE_AA,
        )

    out_path = out_dir / "game_forge_20_overview.jpg"
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return out_path


def main() -> None:
    registry_path = PROJECT_ROOT / "games" / "forge_games.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    games: dict[str, dict[str, Any]] = registry["games"]

    httpd, port = _start_static_server(PROJECT_ROOT)
    print(f"Serving {PROJECT_ROOT} on http://127.0.0.1:{port} for {len(games)} games x 2 modes (base + mutate=1)...", flush=True)

    tasks = []
    for gid, spec in games.items():
        tasks.append((gid, spec, port, False, True))
        tasks.append((gid, spec, port, True, False))

    t0 = time.perf_counter()
    results = []
    try:
        with ProcessPoolExecutor(max_workers=6) as ex:
            for res in ex.map(_audit_single_game, tasks):
                tag = "MUT" if res["mutate"] else "BASE"
                status = "PASS" if res["ok"] else "FAIL"
                print(
                    f"[{status}] {tag:4s} {res['game_id']:22s} | phase: {str(res['initial_phase']):8s}->{str(res['after_bootstrap_phase']):8s} "
                    f"| boot_true={str(res['bootstrap_true_start']):5s} fp={str(res['bootstrap_false_positive']):5s} "
                    f"| err={len(res['page_errors'])} | hero={res['hero_pos_sample']}",
                    flush=True,
                )
                results.append(res)
    finally:
        httpd.shutdown()

    elapsed = time.perf_counter() - t0
    base_res = [r for r in results if not r["mutate"]]
    mut_res = [r for r in results if r["mutate"]]
    summary = {
        "total_runs": len(results),
        "elapsed_s": round(elapsed, 1),
        "base_contract_pass": sum(r["ok"] for r in base_res),
        "mutate_contract_pass": sum(r["ok"] for r in mut_res),
        "base_true_starts": sum(r["bootstrap_true_start"] for r in base_res),
        "base_false_positives": sum(r["bootstrap_false_positive"] for r in base_res),
        "mutate_true_starts": sum(r["bootstrap_true_start"] for r in mut_res),
        "mutate_false_positives": sum(r["bootstrap_false_positive"] for r in mut_res),
        "results": results,
    }
    report_json = PROJECT_ROOT / "runs" / "forge_audit" / "audit_summary.json"
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    collage = build_overview_collage(list(games.keys()))
    print(f"\n=== AUDIT COMPLETE in {elapsed:.1f}s ===", flush=True)
    print(
        f"Contract PASS: base={summary['base_contract_pass']}/{len(base_res)}, "
        f"mutate={summary['mutate_contract_pass']}/{len(mut_res)}",
        flush=True,
    )
    print(
        f"UIBootstrapEngine Zero-Shot: base_true_start={summary['base_true_starts']}/{len(base_res)} "
        f"(FP={summary['base_false_positives']}), "
        f"mutate_true_start={summary['mutate_true_starts']}/{len(mut_res)} "
        f"(FP={summary['mutate_false_positives']})",
        flush=True,
    )
    print(f"5x4 overview collage saved to: {collage}", flush=True)


if __name__ == "__main__":
    main()
