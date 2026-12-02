"""Paired Forge scoring through the official 20 FPS driver.

The earlier free-running browser harness is available as a historical diagnostic.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import http.server
import json
import math
import multiprocessing
import os
import socketserver
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from itertools import product
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("GGA_ROOT", PROJECT_ROOT / "data")).resolve()
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src"), str(DATA_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.game_forge.lockstep_adapter import (
    FORGE_MODES, REPLAY_ABLATION_MODES, ForgeCase, load_forge_catalog, load_mutate_viewports, run_episode,
)
from src.telemetry_json import dumps as report_json_dumps

EIGHT_CASES = (
    ("s03_keel", False), ("s03_keel", True), ("s06_four_rail", True),
    ("s10_key_warden", True), ("s11_shutter_maze", True), ("s15_late_banner", False),
    ("s15_late_banner", True), ("s17_pend_window", True),
)
SLICE_CASES = (*EIGHT_CASES, ("s19_false_menu", False), ("s19_false_menu", True))


def _find_local_chrome() -> str | None:
    """Return local Chrome/Edge path on Windows or Linux; None lets Playwright use its own Chromium."""
    import shutil

    for p in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ):
        if os.path.isfile(p):
            return p
    return shutil.which("google-chrome") or shutil.which("chromium") or None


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


def _read_bench(page: Any) -> dict[str, Any]:
    return page.evaluate(
        """() => {
            const b = window.__GGA_BENCH__;
            if (!b) return {exists: false, missing: ['__GGA_BENCH__']};
            const req = ['getScore','getBestScore','getPhase','isDead','getHealth','getHeroPos','getMetadata'];
            const missing = req.filter(k => typeof b[k] !== 'function');
            if (missing.length) return {exists: true, missing};
            return {
                exists: true,
                missing: [],
                score: b.getScore(),
                bestScore: b.getBestScore(),
                phase: b.getPhase(),
                isDead: b.isDead(),
                health: b.getHealth(),
                heroPos: b.getHeroPos(),
                metadata: b.getMetadata(),
            };
        }"""
    )


def _execute_action_on_page(page: Any, action: Any, held_keys: set[str], held_buttons: set[str], pointer: list[int] | None) -> tuple[list[int] | None, bool]:
    """Execute a validated GGA Action on Playwright page, returning updated pointer and ok flag."""
    tool = action.tool
    params = action.params or {}
    try:
        if tool == "skip":
            return pointer, True
        if tool == "wait":
            if params.get("release_inputs"):
                for k in list(held_keys):
                    page.keyboard.up(k)
                held_keys.clear()
                for b in list(held_buttons):
                    page.mouse.up(button=b)
                held_buttons.clear()
            return pointer, True
        if tool == "click":
            x, y = int(params["x"]), int(params["y"])
            btn = str(params.get("button", "left"))
            page.mouse.move(x, y)
            page.mouse.down(button=btn)
            page.wait_for_timeout(80)
            page.mouse.up(button=btn)
            return [x, y], True
        if tool == "move":
            x, y = int(params["x"]), int(params["y"])
            page.mouse.move(x, y)
            return [x, y], True
        if tool == "press_key":
            k = str(params["key"])
            hold_ms = min(200, int(params.get("hold_ms", 100)))
            page.keyboard.down(k)
            page.wait_for_timeout(hold_ms)
            page.keyboard.up(k)
            return pointer, True
        if tool == "sequence":
            steps = params.get("steps") or []
            for st in steps[:4]:
                desired_keys = set(st.get("keys") or [])
                desired_btns = set(st.get("buttons") or [])
                for k in list(held_keys - desired_keys):
                    page.keyboard.up(k)
                    held_keys.discard(k)
                for b in list(held_buttons - desired_btns):
                    page.mouse.up(button=b)
                    held_buttons.discard(b)
                if "x" in st and "y" in st:
                    pointer = [int(st["x"]), int(st["y"])]
                    page.mouse.move(pointer[0], pointer[1])
                for k in sorted(desired_keys - held_keys):
                    page.keyboard.down(k)
                    held_keys.add(k)
                for b in sorted(desired_btns - held_buttons):
                    page.mouse.down(button=b)
                    held_buttons.add(b)
                dur_ms = int(st.get("duration_frames", 0)) * 50 if "duration_frames" in st else int(st.get("duration_ms", 0))
                if dur_ms > 0:
                    page.wait_for_timeout(min(200, dur_ms))
            return pointer, True
        return pointer, True
    except Exception:
        return pointer, False


_WORKER_AGENT: Any = None


def _get_worker_agent() -> Any:
    global _WORKER_AGENT
    if _WORKER_AGENT is None:
        from src.chimera_agent import ChimeraAgent

        _WORKER_AGENT = ChimeraAgent(enable_ocr=True, sync_ocr_on_menu=True)
    _WORKER_AGENT._reset_episode()
    return _WORKER_AGENT


def _audit_single_game(task: tuple[str, dict[str, Any], int, bool, bool]) -> dict[str, Any]:
    game_id, spec, port, mutate, save_preview = task
    from playwright.sync_api import sync_playwright
    from gga.protocol import Observation, tools as gga_tools

    exe = _find_local_chrome()
    w, h = spec.get("viewport", [1280, 720])
    entry = spec["entry"]
    controls = spec.get("controls", "")
    description = spec.get("description", "")
    suffix = "?seed=42&mutate=1" if mutate else "?seed=42"
    url = f"http://127.0.0.1:{port}/{entry}{suffix}"

    page_errors: list[str] = []
    console_errors: list[str] = []
    external_reqs: list[str] = []

    out_dir = PROJECT_ROOT / "runs" / "forge_audit_v2" / ("mutate" if mutate else "base")
    if save_preview:
        out_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "game_id": game_id,
        "mutate": mutate,
        "viewport": [w, h],
        "ok": False,
        "page_errors": [],
        "console_errors": [],
        "external_reqs": [],
        "bench_api_ok": False,
        "initial_phase": None,
        "handoff_phase": None,
        "final_phase": None,
        "bootstrap_confirmed": False,
        "bootstrap_uncertain": False,
        "confirmed_true_start": False,
        "confirmed_false_positive": False,
        "uncertain_true_start": False,
        "handoff_step": None,
        "bootstrap_actions": [],
        "ocr_backend": None,
        "final_score": None,
        "best_score": None,
        "hero_pos_sample": None,
        "hero_lock_turns": 0,
    }

    agent = _get_worker_agent()
    held_keys: set[str] = set()
    held_buttons: set[str] = set()
    pointer: list[int] | None = None

    with sync_playwright() as pw:
        launch_kwargs: dict[str, Any] = {
            "headless": True,
            "args": ["--mute-audio", "--disable-background-timer-throttling", "--no-sandbox"],
        }
        if exe:
            launch_kwargs["executable_path"] = exe
        browser = pw.chromium.launch(**launch_kwargs)
        try:
            ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=1)
            page = ctx.new_page()
            page.on("pageerror", lambda err: page_errors.append(str(err)[:160]))
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text[:160])
                if msg.type == "error" and "favicon.ico" not in msg.text
                else None,
            )
            page.on(
                "request",
                lambda req: external_reqs.append(req.url[:120])
                if not req.url.startswith((f"http://127.0.0.1:{port}", "data:", "blob:"))
                else None,
            )

            page.goto(url, wait_until="load", timeout=15000)
            page.wait_for_timeout(250)

            bench0 = _read_bench(page)
            result["bench_api_ok"] = bool(bench0.get("exists") and not bench0.get("missing"))
            result["initial_phase"] = bench0.get("phase")
            meta0 = bench0.get("metadata") or {}
            # Honor true mutated viewport if the game reports a different canvas buffer viewport!
            if isinstance(meta0.get("viewport"), list) and len(meta0["viewport"]) == 2:
                mw, mh = int(meta0["viewport"][0]), int(meta0["viewport"][1])
                if (mw, mh) != (w, h) and 320 <= mw <= 1920 and 240 <= mh <= 1200:
                    w, h = mw, mh
                    page.set_viewport_size({"width": w, "height": h})
                    page.wait_for_timeout(120)
            result["viewport"] = [w, h]

            tool_specs = gga_tools(w, h)
            last_action_dict: dict[str, Any] = {}
            handoff_recorded = False
            max_turns = 28

            for turn in range(max_turns):
                frame_num = turn * 4
                elapsed_s = turn * 0.2
                jpg_b = page.screenshot(type="jpeg", quality=70)
                if agent.bootstrap.active:
                    frames = [(elapsed_s, jpg_b)]
                else:
                    frames = [
                        (max(0.0, elapsed_s - 0.15), jpg_b),
                        (max(0.0, elapsed_s - 0.10), jpg_b),
                        (max(0.0, elapsed_s - 0.05), jpg_b),
                        (elapsed_s, jpg_b),
                    ]
                obs = Observation(
                    image=jpg_b,
                    elapsed_s=elapsed_s,
                    info={
                        "description": description,
                        "controls": controls,
                        "remaining_s": max(0.0, 600.0 - elapsed_s),
                        "width": w,
                        "height": h,
                        "fps": 20,
                        "grid_frames": 4,
                        "watchdog_frames": 200,
                        "max_keys": 8,
                        "max_steps": 200,
                    },
                    frames=frames,
                    held={"keys": sorted(held_keys), "buttons": sorted(held_buttons), "pointer": pointer},
                    program=[],
                    last_action=last_action_dict,
                    frame=frame_num,
                )

                act = agent.step(obs, tool_specs)

                # Historical free-running handoff probe.
                if not handoff_recorded and not agent.bootstrap.active:
                    handoff_recorded = True
                    snap_h = _read_bench(page) if result["bench_api_ok"] else {}
                    result["handoff_phase"] = snap_h.get("phase")
                    result["handoff_step"] = turn
                    result["bootstrap_uncertain"] = bool(agent.bootstrap.bootstrap_uncertain)
                    result["bootstrap_confirmed"] = not result["bootstrap_uncertain"]
                    in_play = snap_h.get("phase") == "playing"
                    if result["bootstrap_confirmed"]:
                        result["confirmed_true_start"] = in_play
                        result["confirmed_false_positive"] = not in_play
                    else:
                        result["uncertain_true_start"] = in_play

                pointer, ok = _execute_action_on_page(page, act, held_keys, held_buttons, pointer)
                last_action_dict = {
                    "tool": act.tool,
                    "ok": ok,
                    "error": None if ok else "exec_failed",
                    "frame": frame_num + 4,
                    "received_frame": frame_num + 1,
                }
                page.wait_for_timeout(90)

                # Stop shortly after handoff (+6 gameplay turns) to keep audit fast and clean
                if handoff_recorded and result["handoff_step"] is not None and turn >= result["handoff_step"] + 6:
                    break

            snap_end = _read_bench(page) if result["bench_api_ok"] else {}
            tel = agent.telemetry_summary()
            result["final_phase"] = snap_end.get("phase")
            result["final_score"] = snap_end.get("score")
            result["best_score"] = snap_end.get("bestScore")
            result["hero_pos_sample"] = snap_end.get("heroPos")
            result["bootstrap_actions"] = tel["bootstrap_actions"]
            result["ocr_backend"] = tel["ocr_backend"]
            result["hero_lock_turns"] = tel["hero_lock_turns"]

            if save_preview:
                jpg_end = page.screenshot(type="jpeg", quality=80)
                bgr_end = cv2.imdecode(np.frombuffer(jpg_end, dtype=np.uint8), cv2.IMREAD_COLOR)
                cv2.imwrite(str(out_dir / f"{game_id}.jpg"), bgr_end, [cv2.IMWRITE_JPEG_QUALITY, 82])

            result["page_errors"] = page_errors[:5]
            result["console_errors"] = console_errors[:5]
            result["external_reqs"] = external_reqs[:5]
            result["ok"] = bool(
                result["bench_api_ok"] and not page_errors and not console_errors and not external_reqs
            )
        except Exception as exc:
            result["page_errors"] = page_errors[:3] + [f"RUNNER_EXC: {exc}"]
        finally:
            browser.close()
    return result


def build_overview_collage(game_ids: list[str]) -> Path:
    img_dir = PROJECT_ROOT / "runs" / "forge_audit_v2" / "base"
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


def _legacy_report(games, chosen, workers: int) -> dict[str, Any]:
    httpd, port = _start_static_server(PROJECT_ROOT)
    print(f"Historical diagnostic on {len(chosen)} conditions", flush=True)
    tasks = [(gid, games[gid], port, mutate, False) for gid, mutate in chosen]

    t0 = time.perf_counter()
    results = []
    try:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_audit_single_game, t) for t in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                tag = "MUT" if res["mutate"] else "BASE"
                status = "PASS" if res["ok"] else "FAIL"
                print(
                    f"[{status}] {tag:4s} {res['game_id']:21s} | {str(res['initial_phase']):7s}->handoff:{str(res['handoff_phase']):7s}->end:{str(res['final_phase']):7s} "
                    f"| conf_true={str(res['confirmed_true_start']):5s} fp={str(res['confirmed_false_positive']):5s} unc={str(res['bootstrap_uncertain']):5s} "
                    f"| actions={res['bootstrap_actions'][:2]}",
                    flush=True,
                )
                results.append(res)
    finally:
        httpd.shutdown()
        httpd.server_close()
    results.sort(key=lambda r: (r["game_id"], int(r["mutate"])))

    elapsed = time.perf_counter() - t0
    base_res = [r for r in results if not r["mutate"]]
    mut_res = [r for r in results if r["mutate"]]

    def _stats(rows: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "total": len(rows),
            "contract_pass": sum(r["ok"] for r in rows),
            "confirmed_true_start": sum(r["confirmed_true_start"] for r in rows),
            "confirmed_false_positive": sum(r["confirmed_false_positive"] for r in rows),
            "uncertain_true_start": sum(r["uncertain_true_start"] for r in rows),
            "final_playing": sum(r["final_phase"] == "playing" for r in rows),
        }

    return {
        "profile": "legacy_diagnostic",
        "elapsed_s": round(elapsed, 1),
        "ocr_backend": results[0]["ocr_backend"] if results else None,
        "base": _stats(base_res),
        "mutate": _stats(mut_res),
        "all": _stats(results),
        "results": results,
    }


def _pair_key(row: dict[str, Any]) -> tuple:
    return row["game_id"], row["mutate"], row["seed"], tuple(row["viewport_expected"]), row["episode_frames"]


def _condition_key(row: dict[str, Any]) -> tuple:
    return row["game_id"], row["mutate"], tuple(row["viewport_expected"]), row["episode_frames"]


def _read_idle_calibration(path: Path) -> tuple[dict[tuple, dict[str, Any]], str]:
    contents = path.read_bytes()
    report = json.loads(contents)
    rows = report["results"]
    if report["profile"] != "scoring" or report["failures"] or not rows:
        raise ValueError("idle calibration requires a complete scoring report")
    floors = {}
    for row in rows:
        value = row["raw_best"]
        if row["mode"] != "idle" or not row["ok"] or type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("idle calibration requires only valid idle episodes with finite scores")
        key = _condition_key(row)
        previous = floors.get(key)
        if previous is not None and previous["scoring"] != row["scoring"]:
            raise ValueError(f"idle calibration has conflicting scoring specs for {key}")
        if previous is None or value < previous["raw_best"]:
            floors[key] = row
    return floors, hashlib.sha256(contents).hexdigest()


def paired_scores(rows: list[dict[str, Any]], expected: list[ForgeCase],
                  calibration: dict[tuple, dict[str, Any]] | None = None,
                  *, challenger: str = "rule") -> dict[str, Any]:
    from gga.scoring import floor_of, normalize

    modes = {"idle", challenger}
    groups = {}
    for case in expected:
        if case.mode not in modes:
            continue
        key = case.game_id, case.mutate, case.seed, tuple(case.viewport), case.episode_frames
        groups.setdefault(key, [])
    unexpected = []
    for row in rows:
        if row["mode"] not in modes:
            continue
        key = _pair_key(row)
        if key in groups:
            groups[key].append(row)
        else:
            unexpected.append({"key": key, "mode": row["mode"]})

    pairs = []
    invalid = []
    for key, samples in groups.items():
        game_id, mutate, seed, viewport, frames = key
        condition = {"game_id": game_id, "mutate": mutate, "seed": seed,
                     "viewport": list(viewport), "episode_frames": frames}
        if len(samples) != 2 or {row["mode"] for row in samples} != modes:
            invalid.append({**condition, "reason": f"expected exactly one idle and one {challenger}",
                            "observed_modes": [row["mode"] for row in samples]})
            continue
        idle, contender = (next(row for row in samples if row["mode"] == mode) for mode in ("idle", challenger))
        if (not idle["ok"] or not contender["ok"] or idle["scoring"] != contender["scoring"]
                or idle["query"] != contender["query"]):
            invalid.append({**condition, "reason": "episode contract or paired scoring mismatch",
                            "idle_error": idle["error"], f"{challenger}_error": contender["error"]})
            continue
        scoring = idle["scoring"]
        direction = scoring["direction"]
        floor_row = idle if calibration is None else calibration.get(_condition_key(idle))
        if floor_row is None or floor_row["scoring"] != scoring:
            invalid.append({**condition, "reason": "missing or incompatible frozen idle calibration"})
            continue
        idle_floor = floor_row["raw_best"] if direction == "maximize" else None
        floor = floor_of({"floor": scoring.get("floor"), "idle": idle_floor})
        try:
            reference = float(scoring["reference"])
            idle_score, contender_score = (
                normalize(row["raw_best"], reference, direction, floor) for row in (idle, contender)
            )
        except (TypeError, ValueError, OverflowError) as exc:
            invalid.append({**condition, "reason": str(exc)})
            continue
        idle["normalized_score"], contender["normalized_score"] = idle_score, contender_score
        raw_delta = contender["raw_best"] - idle["raw_best"]
        pairs.append({
            **condition, "query": idle["query"], "direction": direction, "reference": reference,
            "manifest_floor": scoring.get("floor"), "idle_floor": idle_floor, "effective_floor": floor,
            "idle_raw_best": idle["raw_best"], f"{challenger}_raw_best": contender["raw_best"],
            "idle_floor_seed": floor_row["seed"], "raw_delta": raw_delta,
            "raw_regression": raw_delta < 0 if direction == "maximize" else raw_delta > 0,
            "idle_score": idle_score, f"{challenger}_score": contender_score, "delta": contender_score - idle_score,
        })

    deltas_by_condition = {}
    for pair in pairs:
        key = pair["game_id"], pair["mutate"]
        deltas_by_condition.setdefault(key, []).append(pair["delta"])
    condition_deltas = sorted(
        ({"game_id": gid, "mutate": mutate, "delta": statistics.fmean(deltas)}
         for (gid, mutate), deltas in deltas_by_condition.items()),
        key=lambda row: (row["delta"], row["game_id"], row["mutate"]),
    )
    complete = len(pairs) == len(groups) and not unexpected and bool(groups)
    tail_count = math.ceil(0.10 * len(condition_deltas))
    tail = condition_deltas[:tail_count] if complete else []
    return {
        "expected_pairs": len(groups), "valid_pairs": len(pairs), "complete": complete,
        "calibration_method": "paired_idle" if calibration is None else "frozen_idle_artifact",
        "raw_regressions": sum(pair["raw_regression"] for pair in pairs),
        "invalid_pairs": invalid, "unexpected_episodes": unexpected, "pairs": pairs,
        "idle_mean": statistics.fmean(pair["idle_score"] for pair in pairs) if complete else None,
        f"{challenger}_mean": statistics.fmean(pair[f"{challenger}_score"] for pair in pairs) if complete else None,
        "paired_mean_delta": statistics.fmean(c["delta"] for c in condition_deltas) if complete else None,
        "worst_10_percent": statistics.fmean(c["delta"] for c in tail) if tail else None,
        "worst_10_percent_conditions": tail,
    }


def _sha256_files(root: Path, paths) -> str:
    digest = hashlib.sha256()
    for path in sorted(set(paths)):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _compare_compiler_to_rule(rows: list[dict[str, Any]]) -> dict[str, Any]:
    captures = {}
    for row in rows:
        if row["mode"] in ("rule", "compiler"):
            captures.setdefault(_pair_key(row), []).append(row)
    pairs = []
    for key, samples in captures.items():
        if len(samples) != 2 or {row["mode"] for row in samples} != {"rule", "compiler"}:
            continue
        compiled, rule = sorted(samples, key=lambda row: row["mode"])
        if not (compiled["ok"] and rule["ok"] and compiled["scoring"] == rule["scoring"]
                and compiled["query"] == rule["query"]):
            continue
        rule_score, compiled_score = rule.get("normalized_score"), compiled.get("normalized_score")
        pairs.append({
            "game_id": key[0], "mutate": key[1], "seed": key[2], "viewport": key[3], "episode_frames": key[4],
            "compiler_backend": compiled["compiler_backend"], "rule_raw_best": rule["raw_best"],
            "compiler_raw_best": compiled["raw_best"],
            "raw_delta": compiled["raw_best"] - rule["raw_best"],
            "delta": None if rule_score is None or compiled_score is None else compiled_score - rule_score,
        })
    complete = bool(captures) and len(pairs) == len(captures)
    normalized = complete and all(row["delta"] is not None for row in pairs)
    tail = sorted(pairs, key=lambda row: row["delta"])[:math.ceil(.1 * len(pairs))] if normalized else []
    return {
        "expected_pairs": len(captures), "valid_pairs": len(pairs), "complete": complete,
        "normalized_complete": normalized, "pairs": pairs,
        "paired_mean_delta": statistics.fmean(row["delta"] for row in pairs) if normalized else None,
        "worst_10_percent": statistics.fmean(row["delta"] for row in tail) if tail else None,
    }


def _ablation_ci(conditions: list[dict[str, Any]], *, repetitions: int, seed: int) -> list[float] | None:
    """Resample whole source games so correlated seeds and variants stay together."""
    games: dict[str, list[float]] = {}
    for condition in conditions:
        games.setdefault(condition["game_id"], []).append(condition["delta"])
    if len(games) < 2:
        return None
    groups = [games[name] for name in sorted(games)]
    sums = np.array([math.fsum(group) for group in groups])
    counts = np.array([len(group) for group in groups])
    samples = np.random.default_rng(seed).integers(0, len(groups), size=(repetitions, len(groups)))
    means = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return [float(value) for value in np.percentile(means, (2.5, 97.5))]


def paired_ablation(
    rows: list[dict[str, Any]], expected: list[ForgeCase], *, baseline: str, challenger: str,
    calibration: dict[tuple, dict[str, Any]] | None = None, repetitions: int = 2000, bootstrap_seed: int = 8921,
) -> dict[str, Any]:
    """Compare strictly matched GGA episodes against a common score floor."""
    from gga.scoring import floor_of, normalize

    if baseline == challenger or type(repetitions) is not int or repetitions < 1:
        raise ValueError("Ablation requires two distinct arms and positive bootstrap repetitions")
    modes = {baseline, challenger}
    roster: dict[tuple, list[str]] = {}
    for case in expected:
        if case.mode in modes:
            key = case.game_id, case.mutate, case.seed, tuple(case.viewport), case.episode_frames
            roster.setdefault(key, []).append(case.mode)
    groups: dict[tuple, list[dict[str, Any]]] = {key: [] for key in roster}
    unexpected = []
    for row in rows:
        if row["mode"] in modes:
            key = _pair_key(row)
            if key in groups:
                groups[key].append(row)
            else:
                unexpected.append({"key": key, "mode": row["mode"]})
    pairs = []
    invalid = []
    for key, samples in sorted(groups.items()):
        gid, mutate, seed, viewport, frames = key
        condition = {"game_id": gid, "mutate": mutate, "seed": seed,
                     "viewport": list(viewport), "episode_frames": frames}
        if len(roster[key]) != 2 or set(roster[key]) != modes or len(samples) != 2 or {
            row["mode"] for row in samples
        } != modes:
            invalid.append({**condition, "reason": "expected one valid row per registered arm",
                            "observed_modes": [row["mode"] for row in samples]})
            continue
        a, b = [next(row for row in samples if row["mode"] == mode) for mode in (baseline, challenger)]
        if (not a["ok"] or not b["ok"] or a.get("scoring") != b.get("scoring")
                or a.get("query") != b.get("query") or a.get("holdout") != b.get("holdout")
                or a.get("browser_seed") != b.get("browser_seed")
                or a.get("browser_version") != b.get("browser_version")
                or not all(type(row.get("raw_best")) in (int, float) and math.isfinite(row["raw_best"])
                           for row in samples)):
            invalid.append({**condition, "reason": "episode contract, seed, browser or scoring mismatch"})
            continue
        scoring = a["scoring"]
        direction = scoring["direction"]
        floor_row = None if calibration is None else calibration.get(_condition_key(a))
        if calibration is not None and (floor_row is None or floor_row["scoring"] != scoring):
            invalid.append({**condition, "reason": "missing or incompatible frozen idle calibration"})
            continue
        floor = floor_of({"floor": scoring.get("floor"), "idle": (
            floor_row["raw_best"] if floor_row is not None and direction == "maximize" else None
        )})
        try:
            scores = [normalize(row["raw_best"], float(scoring["reference"]), direction, floor) for row in (a, b)]
        except (TypeError, ValueError, OverflowError) as exc:
            invalid.append({**condition, "reason": str(exc)})
            continue
        raw_delta = b["raw_best"] - a["raw_best"]
        a["normalized_score"], b["normalized_score"] = scores
        pairs.append({
            **condition, "direction": direction, "effective_floor": floor, "baseline_score": scores[0],
            "challenger_score": scores[1], "delta": scores[1] - scores[0], "baseline_raw_best": a["raw_best"],
            "challenger_raw_best": b["raw_best"], "raw_delta": raw_delta,
            "raw_regression": raw_delta < 0 if direction == "maximize" else raw_delta > 0,
        })
    by_condition: dict[tuple, list[float]] = {}
    for pair in pairs:
        key = pair["game_id"], pair["mutate"], tuple(pair["viewport"]), pair["episode_frames"]
        by_condition.setdefault(key, []).append(pair["delta"])
    effects = sorted(
        ({"game_id": key[0], "mutate": key[1], "viewport": list(key[2]), "episode_frames": key[3],
          "delta": statistics.fmean(values), "seeds": len(values)} for key, values in by_condition.items()),
        key=lambda row: (row["delta"], row["game_id"], row["mutate"], row["viewport"], row["episode_frames"]),
    )
    complete = bool(roster) and len(pairs) == len(roster) and not unexpected
    worst_four = effects[:4] if complete else []
    return {
        "baseline": baseline, "challenger": challenger, "expected_pairs": len(roster), "valid_pairs": len(pairs),
        "complete": complete, "pairs": pairs, "invalid_pairs": invalid, "unexpected_episodes": unexpected,
        "raw_regressions": sum(pair["raw_regression"] for pair in pairs),
        "calibration_method": "manifest_floor" if calibration is None else "frozen_idle_artifact",
        "paired_mean_delta": statistics.fmean(row["delta"] for row in effects) if complete else None,
        "paired_bootstrap_95_ci": _ablation_ci(effects, repetitions=repetitions, seed=bootstrap_seed) if complete else None,
        "bootstrap_unit": "source_game", "bootstrap_repetitions": repetitions, "bootstrap_seed": bootstrap_seed,
        "worst_four": worst_four,
        "worst_four_mean": statistics.fmean(row["delta"] for row in worst_four) if worst_four else None,
    }


def _provenance(argv: list[str], catalog: dict[str, dict[str, Any]], holdout: str) -> dict[str, Any]:
    from gga import game, protocol

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = os.environ.get("GGA_SOURCE_COMMIT")
    command = [sys.executable, "-m", "src.game_forge.runner", *argv]
    harness = Path(game.__file__).resolve().parent
    src = PROJECT_ROOT / "src"
    source_paths = [
        *src.glob("*.py"), *(src / "game_compiler").glob("*.py"),
        src / "game_forge" / "runner.py", src / "game_forge" / "lockstep_adapter.py",
        *(PROJECT_ROOT / spec["entry"] for spec in catalog.values()),
    ]
    registrations = ("forge_games.json", "forge_holdout_mutate.json") if holdout == "main" else (
        "forge_holdout_blindspot.json",
    )
    source_paths.extend(PROJECT_ROOT / "games" / name for name in registrations)
    return {
        "git_commit": commit, "source_sha256": _sha256_files(PROJECT_ROOT, source_paths),
        "command": command, "command_sha256": hashlib.sha256(json.dumps(command).encode()).hexdigest(),
        "gga_api": protocol.API_VERSION, "gga_package_sha256": _sha256_files(harness, harness.rglob("*.py")),
        "playwright_version": version("playwright"), "python_version": sys.version,
    }


def _init_worker() -> None:
    cv2.setNumThreads(1)


def _mode_summary(rows: list[dict[str, Any]], timing: bool) -> dict[str, Any]:
    usable = [row for row in rows if row["timing_ok" if timing else "ok"]]
    opportunities = sum(row["next_grid_opportunities"] for row in usable)
    hits = sum(row["next_grid_hits"] for row in usable)
    summary = {
        "episodes": len(rows), "valid_episodes": len(usable),
        "next_grid_opportunities": opportunities, "next_grid_hits": hits,
        "next_grid_hit_rate": hits / opportunities if opportunities else None,
        "longest_missed_grid_streak": max((row["longest_missed_grid_streak"] for row in usable), default=None),
        "policy_fallbacks": sum(row["policy_fallback_count"] for row in usable),
        "gameovers": sum(row.get("gameovers", 0) for row in usable),
        "reentries": sum(row.get("reentries", 0) for row in usable),
    }
    compiler_stats = [row["compiler_stats"] for row in usable if row.get("compiler_stats")]
    if compiler_stats:
        for counter in ("cache_hits", "cache_misses", "plans_started", "macro_completions", "macro_aborts",
                        "plans_abstained", "proposals_dispatched", "policy_engine_proposals",
                        "plan_router_mismatch", "plan_observe", "evidence_probes", "gpu_s"):
            summary[counter] = sum(stats.get(counter, 0) for stats in compiler_stats)
        summary["action_effects"] = sum(
            stats.get("action_effects", 0) + stats.get("action_effect", 0) for stats in compiler_stats
        )
    step = [decision["step_ms"] for row in usable for decision in row["decision_trace"]]
    receipts = [decision["receipt"] for row in usable for decision in row["decision_trace"]]
    wall = [receipt["wall_latency_s"] * 1000 for receipt in receipts
            if type(receipt.get("wall_latency_s")) in (int, float) and math.isfinite(receipt["wall_latency_s"])]
    for name, values in (("step", step), ("wall_latency", wall)):
        for percentile in (50, 95, 99):
            summary[f"p{percentile}_{name}_ms"] = (
                round(float(np.percentile(values, percentile)), 3) if values else None
            )
    if not timing:
        summary.update({
            "entered_playing": sum(row["first_playing_frame"] is not None for row in usable),
            "initially_playing": sum(row["initial_phase"] == "playing" for row in usable),
            "confirmed_within_120_frames": sum(row["confirmed_true_start"] and row["handoff_frame"] <= 120
                                               for row in usable),
            "false_positives": sum(row["confirmed_false_positive"] for row in usable),
        })
    return summary


def _run_cases(cases: list[ForgeCase], workers: int) -> list[dict[str, Any]]:
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_worker) as pool:
        pending = {pool.submit(run_episode, case): case for case in cases}
        for future in as_completed(pending):
            case = pending[future]
            try:
                row = future.result().to_dict()
            except Exception as exc:
                row = {
                    "game_id": case.game_id, "mutate": case.mutate, "seed": case.seed,
                    "mode": case.mode, "viewport_expected": list(case.viewport),
                    "episode_frames": case.episode_frames, "ok": False, "timing_ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            status = "PASS" if row["ok" if case.collect_truth_each_step else "timing_ok"] else "FAIL"
            print(f"[{status}] {case.game_id} mutate={int(case.mutate)} {case.mode}"
                  f" frames={row.get('frames_run', 0)} pid={row.get('worker_pid')} {row.get('error') or ''}",
                  flush=True)
            rows.append(row)
    return sorted(rows, key=lambda row: (row["game_id"], row["mutate"], row["seed"], row["mode"]))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", choices=("all", "eight", "slice", "blindspot"), default="all",
                        help="main catalog, eight regressions, historical slice, or isolated blindspot holdout")
    parser.add_argument("--modes", default=None, help="comma-separated modes: " + ",".join(sorted(FORGE_MODES)))
    parser.add_argument("--replay-ablation", action="store_true", help="run Rule/Replay x Evidence off/on")
    parser.add_argument("--compiler-backend", choices=("heuristic", "replay"), default="heuristic")
    parser.add_argument("--replay-cache", type=Path, help="recorded compile replies for the Replay backend")
    parser.add_argument("--frames", type=int, default=1200)
    parser.add_argument("--seed", action="append", type=int, help="repeat to pair independent seeds (default: 42)")
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=8921)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("FORGE_WORKERS", "4")))
    parser.add_argument("--out", type=Path, help="scoring, timing and legacy use distinct report names by default")
    parser.add_argument("--idle-calibration", type=Path, help="freeze floors from a separate idle-only scoring report")
    parser.add_argument("--timing-only", action="store_true", help="collect driver receipts without page truth")
    parser.add_argument("--legacy", action="store_true", help="run the historical browser diagnostic")
    args = parser.parse_args(argv)
    seeds = tuple(dict.fromkeys(args.seed or (42,)))
    if args.replay_ablation and args.modes is not None:
        parser.error("--replay-ablation selects its four modes automatically")
    default_modes = ",".join(REPLAY_ABLATION_MODES) if args.replay_ablation else "rule" if args.legacy else "idle,rule"
    modes = tuple(mode.strip() for mode in (default_modes if args.modes is None else args.modes).split(","))
    if set(modes) - FORGE_MODES or len(set(modes)) != len(modes):
        parser.error("--modes must list distinct modes")
    compiling = bool({"shadow", "compiler"} & set(modes))
    replay = bool({"replay", "replay_evidence"} & set(modes)) or compiling and args.compiler_backend == "replay"
    if replay and not args.replay_cache:
        parser.error("Replay mode requires --replay-cache")
    if args.replay_cache and (not replay or not args.replay_cache.is_file()):
        parser.error("--replay-cache requires a readable file and at least one Replay mode")
    if args.frames < 1 or args.workers < 1 or any(not 0 <= seed < 2**32 for seed in seeds):
        parser.error("--frames and --workers must be positive and --seed must be an unsigned 32-bit integer")
    if not 1 <= args.bootstrap_repetitions <= 100_000 or args.bootstrap_seed < 0:
        parser.error("Bootstrap repetitions must be in [1, 100000] and seed must be nonnegative")
    if args.legacy and (modes != ("rule",) or args.timing_only or args.frames != 1200 or seeds != (42,)
                        or args.cases == "blindspot"):
        parser.error("--legacy uses the historical rule policy, horizon and seed")
    if args.idle_calibration and (args.legacy or args.timing_only or len(modes) < 2):
        parser.error("--idle-calibration requires a paired scoring run")
    calibration, calibration_hash = (
        _read_idle_calibration(args.idle_calibration) if args.idle_calibration else (None, None)
    )

    holdout = "blindspot" if args.cases == "blindspot" else "main"
    catalog = load_forge_catalog(holdout)
    mutate_viewports = load_mutate_viewports(catalog, holdout)
    chosen = {
        "all": tuple(product(sorted(catalog), (False, True))), "blindspot": tuple(product(sorted(catalog), (False, True))),
        "eight": EIGHT_CASES, "slice": SLICE_CASES,
    }[args.cases]
    provenance = _provenance(argv, catalog, holdout)
    if args.replay_cache:
        from src.game_compiler.compiler import ReplayCompilerBackend

        ReplayCompilerBackend.from_file(args.replay_cache, exact=True)
        provenance["replay_cache_sha256"] = hashlib.sha256(args.replay_cache.read_bytes()).hexdigest()
    if args.legacy:
        report = _legacy_report(catalog, chosen, args.workers)
        failures = len(chosen) - report["all"]["contract_pass"]
    else:
        cases = [
            ForgeCase(gid, mutate, seed,
                      tuple(mutate_viewports[gid] if mutate else catalog[gid]["viewport"]),
                      args.frames, mode, collect_truth_each_step=not args.timing_only,
                      compiler_backend=args.compiler_backend,
                      replay_cache=str(args.replay_cache.resolve()) if args.replay_cache else None, holdout=holdout)
            for (gid, mutate), seed, mode in product(chosen, seeds, modes)
        ]
        profile = "timing" if args.timing_only else "scoring"
        started = time.perf_counter()
        rows = _run_cases(cases, args.workers)
        report = {
            "profile": profile, "elapsed_s": round(time.perf_counter() - started, 3),
            "expected_episodes": len(cases), "results": rows,
            "modes": {mode: _mode_summary([row for row in rows if row["mode"] == mode], args.timing_only)
                      for mode in modes},
        }
        failures = sum(not row["timing_ok" if args.timing_only else "ok"] for row in rows)
        if not args.timing_only and "idle" in modes:
            for challenger in sorted(FORGE_MODES - {"idle"}):
                if challenger not in modes:
                    continue
                name = "paired" if challenger == "rule" else f"{challenger}_paired"
                paired = paired_scores(rows, cases, calibration, challenger=challenger)
                if calibration_hash:
                    paired["calibration_sha256"] = calibration_hash
                report[name] = paired
                if not paired["complete"]:
                    failures = max(1, failures)
        if not args.timing_only and {"rule", "compiler"} <= set(modes):
            report["compiler_vs_rule"] = _compare_compiler_to_rule(rows)
            if not report["compiler_vs_rule"]["complete"]:
                failures = max(1, failures)
        if not args.timing_only and set(modes) & {"replay", "rule_evidence", "replay_evidence"}:
            contrasts = (
                ("rule", "replay"), ("rule", "rule_evidence"), ("rule", "replay_evidence"),
                ("rule_evidence", "replay_evidence"), ("replay", "replay_evidence"),
            )
            report["ablation"] = {
                f"{challenger}_vs_{baseline}": paired_ablation(
                    rows, cases, baseline=baseline, challenger=challenger, calibration=calibration,
                    repetitions=args.bootstrap_repetitions, bootstrap_seed=args.bootstrap_seed,
                )
                for baseline, challenger in contrasts if {baseline, challenger} <= set(modes)
            }
            if any(not contrast["complete"] for contrast in report["ablation"].values()):
                failures = max(1, failures)
    report["provenance"] = provenance
    report["failures"] = failures
    report["selection"] = {"cases": args.cases, "holdout": holdout, "modes": list(modes), "frames": args.frames,
                           "workers": args.workers, "seed": seeds[0], "seeds": list(seeds)}
    if compiling:
        report["selection"]["compiler_backend"] = args.compiler_backend
    name = "summary.json" if report["profile"] == "scoring" else f"{report['profile']}.json"
    if holdout == "blindspot":
        name = f"blindspot_{name}"
    output = args.out or PROJECT_ROOT / "runs" / "forge_lockstep" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name(f"{output.name}.{os.getpid()}.tmp")
    stage.write_text(report_json_dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    stage.replace(output)
    print(f"{report['profile']}: {len(report['results'])} episodes, {failures} failures. {output}", flush=True)
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
