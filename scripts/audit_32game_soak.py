"""Certify a single ChimeraAgent across synthetic Kaggle game boundaries.

The fast audit uses 20 decisions per game. Pass --steps-per-game 3000 to
exercise the full 12,000-frame episode length at Kaggle's four-frame cadence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "data"))

from gga import protocol
from gga.inputs import Inputs, schedule
from src.chimera_agent import ChimeraAgent
from src.game_compiler.compiler import CompiledPolicyArtifact
from src.game_compiler.contracts import FrameStamp
from src.game_compiler.policy_engine import SCHEMA_VERSION, PolicySpec


FPS = 20
GRID_FRAMES = 4
EPISODE_FRAMES = 12_000
P95_LIMIT_MS = 20.0
SMALL, MEDIUM, LARGE = (320, 180), (640, 360), (1280, 720)
VIEWPORTS = (SMALL, MEDIUM, LARGE, SMALL, MEDIUM, SMALL, MEDIUM, SMALL)
BRIEFS = (
    ("Cross the causeway and avoid the red patrols.", "Press Enter to start. Arrow keys move."),
    ("Collect supplies. Do not touch the moving barriers.", "Click Start. Use WASD to move. Do not press Space."),
    ("Guide a ship through a moving debris field.", "Press Space to start. Use left and right arrow keys."),
    ("Keep the delivery drone intact. Do not collect red cargo.", "Use the mouse to steer. Do not use arrow keys."),
)
CACHE_PROBES = ("grid_edges", "vlm_policy_cache", "ui_tried", "verified_controls", "vlm_policy")


@dataclass(frozen=True)
class _Game:
    game_id: str
    info: dict[str, Any]
    title: bytes
    modal: bytes
    movement: tuple[bytes, ...]


def _jpeg(pixels: np.ndarray, scale: int) -> bytes:
    if scale > 1:
        pixels = pixels.repeat(scale, axis=0).repeat(scale, axis=1)
    ok, image = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise RuntimeError("could not encode synthetic frame")
    return image.tobytes()


def _make_game(index: int) -> _Game:
    width, height = VIEWPORTS[index % len(VIEWPORTS)]
    scale = width // 320
    description, controls = BRIEFS[(index + index // len(VIEWPORTS)) % len(BRIEFS)]
    game_id = f"soak-{index + 1:02d}"
    info = {
        "game_id": game_id,
        "description": f"Course {index + 1}. {description}",
        "controls": controls,
        "width": width,
        "height": height,
        "fps": FPS,
        "grid_frames": GRID_FRAMES,
        "max_steps": protocol.MAX_STEPS,
        "max_keys": protocol.MAX_KEYS,
        "watchdog_frames": protocol.max_hold_frames(),
    }

    arena = np.full((180, 320, 3), (22 + index % 24, 37, 49), dtype=np.uint8)
    arena[26:30, 12:308] = (105, 120, 100)
    arena[155:159, 12:308] = (105, 120, 100)
    obstacle = 60 + index * 5 % 180
    arena[108:130, obstacle:obstacle + 24] = (165, 143, 65)
    arena[42:52, 270:282] = (38, 208, 228)

    title = np.full_like(arena, (78, 48 + index % 24, 31))
    title[45:51, 85:235] = (210, 218, 229)
    title[97:122, 119:201] = (76, 199, 134)
    title[107:112, 139:181] = (220, 240, 235)
    modal = arena // 3
    modal[48:133, 86:234] = (181, 168, 147)
    modal[61:66, 114:206] = (234, 235, 219)
    modal[97:118, 115:155] = (72, 160, 217)
    modal[97:118, 165:205] = (91, 190, 112)

    movement = []
    for frame in range(24):
        pixels = arena.copy()
        hero_x = 38 + frame * (2 + index % 3)
        hero_y = 73 + index % 16
        pixels[hero_y:hero_y + 18, hero_x:hero_x + 15] = (211, 208, 38)
        hazard_x = 250 - frame * (3 + index % 4)
        hazard_y = 67 + (frame * (1 + index % 3)) % 50
        pixels[hazard_y:hazard_y + 19, hazard_x:hazard_x + 19] = (44, 52, 222)
        pixels[11:16, 12:20 + frame * 3] = (191, 207, 186)
        movement.append(_jpeg(pixels, scale))

    return _Game(game_id, info, _jpeg(title, scale), _jpeg(modal, scale), tuple(movement))


class _InputReplay:
    """Advance GGA input programs and receipts in memory at synthetic grid points."""

    def __init__(self, width: int, height: int) -> None:
        self.inputs = Inputs(SimpleNamespace(viewport=(width, height)))
        self.program: list[dict[str, Any]] = []
        self.program_end = 0

    def _advance(self, frame: int) -> None:
        while self.program and self.program[0]["start_frame"] <= frame:
            current = self.program[0]
            self.inputs.keys = set(current["keys"])
            self.inputs.buttons = set(current["buttons"])
            if current["x"] is not None:
                self.inputs.pointer = [current["x"], current["y"]]
            if frame < current["end_frame"]:
                return
            self.program.pop(0)
            if not self.program:
                self.inputs.keys.clear()
                self.inputs.buttons.clear()

    def apply(self, action: protocol.Action | None, frame: int, *, reload: bool) -> dict[str, Any]:
        receipt = {}
        if action is not None:
            receipt = {"ok": True, "tool": action.tool, "frame": frame,
                       "received_frame": frame - GRID_FRAMES, "run_frame": frame - GRID_FRAMES}
        if reload:
            self.program.clear()
            self.program_end = 0
            self.inputs.keys.clear()
            self.inputs.buttons.clear()
            self.inputs.new_document()
            receipt["dropped"] = [{"tool": action.tool if action else None, "code": "reload",
                                   "reason": protocol.DROPPED["reload"]}]
            return receipt

        self._advance(frame - 1)
        if action is not None and action.tool != "skip":
            baseline = None
            if self.program:
                last = self.program[-1]
                baseline = self.inputs.keys.intersection(last["keys"]), self.inputs.buttons.intersection(last["buttons"])
            steps = self.inputs.steps(action.tool, action.params, baseline=baseline)
            pointer = self.inputs.pointer
            starts, end, _ = schedule(steps, frame, self.inputs.keys, self.inputs.buttons,
                                      None if pointer is None else tuple(pointer))
            self.program_end = end
            release = end + protocol.max_hold_frames()
            self.program = [
                {"keys": list(dict.fromkeys(map(protocol.normalize_key, step.get("keys", [])))),
                 "buttons": step.get("buttons", []),
                 "x": step.get("x"), "y": step.get("y"), "start_frame": start, "end_frame": stop}
                for step, start, stop in zip(steps, starts, [*starts[1:], release])
            ]
        self._advance(frame)
        return receipt


def _observation(game: _Game, grid: int, grids: int, replay: _InputReplay,
                 previous: protocol.Action | None) -> protocol.Observation:
    frame = (grid + 1) * GRID_FRAMES
    restart = grids // 2
    last_action = replay.apply(previous, frame, reload=grid == restart)
    if grid in (0, 1, restart):
        pictures = [game.title] * GRID_FRAMES
    elif grid == restart - 1:
        pictures = [game.modal] * GRID_FRAMES
    else:
        # Model a renderer that updates once per grid. Retain all four lockstep
        # samples so perception sees the held picture and the fresh motion.
        current = grid % len(game.movement)
        pictures = [game.movement[current - 1]] * (GRID_FRAMES - 1) + [game.movement[current]]
    frames = [(i / FPS, picture) for i, picture in zip(range(frame - GRID_FRAMES + 1, frame + 1), pictures)]
    remaining = (EPISODE_FRAMES - frame) / FPS if grid < grids - 1 else 0.0
    score = grid if grid < restart else grid - restart
    return protocol.Observation(
        pictures[-1], frame / FPS, {**game.info, "remaining_s": remaining, "score": score},
        frames=frames, held=replay.inputs.held(), last_action=last_action, frame=frame,
        program=list(replay.program),
        program_left_s=max(0, replay.program_end - frame) / FPS,
    )


@dataclass
class _Run:
    mode: str
    actions_validated: int = 0
    restarts_seen: int = 0
    protocol_errors: int = 0
    exception_count: int = 0
    thread_delta: int = 0
    leaked_threads: list[str] = field(default_factory=list)
    cache_leaks: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)
    action_hash: str | None = None

    def error(self, location: str, problem: Exception | str, *, protocol_error: bool = False) -> None:
        if protocol_error:
            self.protocol_errors += 1
        else:
            self.exception_count += 1
        if len(self.errors) < 12:
            self.errors.append(f"{location}: {problem}")

    def report(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "actions_validated": self.actions_validated,
            "restarts_seen": self.restarts_seen,
            "protocol_errors": self.protocol_errors,
            "exception_count": self.exception_count,
            "cache_leaks": self.cache_leaks,
            "thread_delta": self.thread_delta,
            "leaked_threads": self.leaked_threads,
            "errors": self.errors,
            "action_hash": self.action_hash,
        }


def _prime_boundary(agent: ChimeraAgent, game: _Game, compiler: Any) -> None:
    # Terminal handling can already retire the active policy. Refill after the
    # terminal so the switch must clear every cache even with a heuristic backend.
    agent.game_memory.verified_controls["soak_control"] = {"key": "ArrowRight"}
    if compiler is not None:
        compiler._grid_edges[-1] = {"right": -2}
        spec = PolicySpec(SCHEMA_VERSION, 8, "unknown", {}, (), {})
        compiler._vlm_policy = CompiledPolicyArtifact(spec, FrameStamp(agent.ledger.episode_epoch, 0, 0))
        viewport = game.info["width"], game.info["height"]
        compiler._vlm_policy_cache[viewport, game.game_id] = spec
        compiler._ui_tracker._tried[(game.game_id, "enter")] = 1


def _check_orchestrator(agent: ChimeraAgent, run: _Run, games: list[_Game], grids: int) -> None:
    summary = agent.orchestrator_summary()
    guard = summary["runtime_guard"]
    if (guard["completed_games"], guard["current_game_id"], guard["total_steps"]) != (
        len(games) - 1, games[-1].game_id, len(games) * grids,
    ):
        run.error("orchestrator", "did not account for every game and step")
    if summary["meta_scheduler"]["active_restarts"] != 1:
        run.error("orchestrator", "did not observe the last game's restart")
    leaks = set(guard["detected_memory_leaks"]) | set(agent._orchestrator.detect_memory_leaks())
    run.cache_leaks.extend(sorted(leaks))
    boundaries = guard["boundary_reports"]
    if len(boundaries) != len(games) - 1:
        run.cache_leaks.append("missing orchestrator boundary checks")
    for boundary in boundaries:
        sizes = boundary["registered_cache_sizes"]
        for cache in CACHE_PROBES:
            if sizes.get(cache) != 0:
                run.cache_leaks.append(f"game {boundary['game_index'] + 1}: {cache}={sizes.get(cache)!r}")


def _run_mode(games: list[_Game], grids: int, mode: str) -> _Run:
    run = _Run(mode)
    hasher = hashlib.sha256()
    baseline_count = threading.active_count()
    baseline_threads = set(threading.enumerate())
    agent = None
    location = "agent initialization"
    try:
        options = {"enable_orchestrator": True, "v11_perception": "1", "vlm_subprocess": False}
        agent = ChimeraAgent(enable_ocr=False, mode=mode, **(options if mode == "compiler" else {}))
        compiler = agent._compiler
        if agent.game_memory.verified_controls != {}:
            run.cache_leaks.append("game 1: verified_controls")
        if mode == "compiler":
            if compiler._perception_mode != "active" or compiler._perception is None:
                run.error(location, "V11 perception is inactive")
            if any((compiler._grid_edges, compiler._vlm_policy, compiler._vlm_policy_cache, compiler._ui_tracker._tried)):
                run.cache_leaks.append("game 1: compiler caches")
            agent._orchestrator.register_cache_probe("verified_controls", lambda: len(agent.game_memory.verified_controls))
            agent._orchestrator.register_cache_probe("vlm_policy", lambda: int(compiler._vlm_policy is not None))

        for game_index, game in enumerate(games):
            width, height = game.info["width"], game.info["height"]
            tools = protocol.tools(width, height)
            replay = _InputReplay(width, height)
            previous = None
            for grid in range(grids):
                location = f"{game.game_id} grid {grid + 1}"
                obs = _observation(game, grid, grids, replay, previous)
                start = time.perf_counter_ns()
                try:
                    action = agent.step(obs, tools)
                except Exception as exc:
                    run.error(location, exc)
                    previous = None
                    continue
                finally:
                    run.latencies_ms.append((time.perf_counter_ns() - start) / 1_000_000)

                if mode == "rule" and grid == 0 and agent.game_memory.verified_controls != {}:
                    run.cache_leaks.append(f"{game.game_id}: verified_controls")
                if grid == grids // 2:
                    if agent.run_memory.run_index == 1:
                        run.restarts_seen += 1
                    else:
                        run.error(location, "agent did not enter the restarted run")
                previous = None
                try:
                    clean = protocol.validate(action.tool, action.params, width, height)
                    run.actions_validated += 1
                    previous = protocol.Action(action.tool, clean)
                    if "validated_fallback" in action.meta:
                        run.error(location, action.meta["validated_fallback"], protocol_error=True)
                    if mode == "rule":
                        entry = [game.game_id, obs.frame, action.tool, action.params]
                        hasher.update(json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
                except (AttributeError, TypeError, ValueError) as exc:
                    run.error(location, exc, protocol_error=True)

            if compiler is not None and not compiler._perception.counts["flow_offers"]:
                run.error(game.game_id, "no fresh pixels reached the live V11 flow worker")
            if game_index + 1 < len(games):
                _prime_boundary(agent, game, compiler)

        if mode == "compiler":
            location = "orchestrator summary"
            _check_orchestrator(agent, run, games, grids)
        elif run.actions_validated == len(games) * grids:
            run.action_hash = hasher.hexdigest()
    except Exception as exc:
        run.error(location, exc)
    finally:
        try:
            if agent is not None:
                agent.close()
        except Exception as exc:
            run.error("agent.close", exc)
        run.thread_delta = threading.active_count() - baseline_count
        run.leaked_threads = sorted(thread.name for thread in set(threading.enumerate()) - baseline_threads)
    return run


def run_32game_soak(games: int = 32, steps_per_game: int = 20) -> dict[str, Any]:
    """Run two rule sweeps and one live compiler sweep, each with one agent."""
    if type(games) is not int or not 1 <= games <= 32:
        raise ValueError("games must be an integer between 1 and 32")
    if type(steps_per_game) is not int or not 8 <= steps_per_game <= EPISODE_FRAMES // GRID_FRAMES:
        raise ValueError("steps_per_game must be an integer between 8 and 3000")

    # Finish parallel fixture construction before taking the thread baseline or
    # timing step(). The compiler and its flow worker remain live during sampling.
    workers = min(games, 8, os.cpu_count() or 1)
    opencv_threads = cv2.getNumThreads()
    # These small kernels run on the step thread and the async flow worker.
    # Give each one a single OpenCV lane to avoid nested pool contention.
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="soak-fixture") as pool:
            fixtures = list(pool.map(_make_game, range(games)))
        runs = [_run_mode(fixtures, steps_per_game, mode) for mode in ("rule", "rule", "compiler")]
    finally:
        cv2.setNumThreads(opencv_threads)
    expected = games * steps_per_game
    p95_ms = [float(np.percentile(run.latencies_ms, 95)) if run.latencies_ms else None for run in runs]
    gates = {
        "zero_exceptions": all(run.exception_count == 0 and len(run.latencies_ms) == expected
                               and run.restarts_seen == games for run in runs),
        "zero_protocol_errors": all(run.protocol_errors == 0 and run.actions_validated == expected for run in runs),
        "zero_cache_leaks": all(not run.cache_leaks for run in runs),
        "zero_thread_leaks": all(run.thread_delta == 0 and not run.leaked_threads for run in runs),
        "p95_under_20_ms": all(value is not None and value < P95_LIMIT_MS for value in p95_ms),
        "deterministic_rule_actions": runs[0].action_hash is not None and runs[0].action_hash == runs[1].action_hash,
    }
    available_p95 = [value for value in p95_ms if value is not None]
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "games": games,
        "steps_per_game": steps_per_game,
        "p95_limit_ms": P95_LIMIT_MS,
        "runs": [run.report() for run in runs],
        "p95_step_ms": max(available_p95, default=None),
        "run_p95_step_ms": p95_ms,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--steps-per-game", type=int, default=20)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    try:
        report = run_32game_soak(args.games, args.steps_per_game)
    except ValueError as exc:
        parser.error(str(exc))

    if args.json_out is not None:
        # Keep the certificate stable across runs on a passing host. Raw clock
        # readings are available in the Python result and printed below.
        certificate = {key: value for key, value in report.items()
                       if key not in {"p95_step_ms", "run_p95_step_ms"}}
        args.json_out.write_text(json.dumps(certificate, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                 encoding="utf-8", newline="\n")
    for gate, passed in report["gates"].items():
        print(f"{'PASS' if passed else 'FAIL'} {gate}")
    for run, p95_ms in zip(report["runs"], report["run_p95_step_ms"]):
        latency = f"{p95_ms:.3f} ms" if p95_ms is not None else "unavailable"
        print(f"{run['mode']} P95 {latency}, thread delta {run['thread_delta']:+d}, "
              f"validated actions {run['actions_validated']}, restarts {run['restarts_seen']}")
        for error in [*run["errors"], *run["cache_leaks"], *run["leaked_threads"]]:
            print(f"  {error}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
