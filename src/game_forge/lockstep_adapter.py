"""Drive Forge through the official GGA input, frame, and observation machinery."""
from __future__ import annotations

import asyncio
import io
import json
import math
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit, urlunsplit

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("GGA_ROOT", PROJECT_ROOT / "data")).resolve()
for _path in (PROJECT_ROOT, PROJECT_ROOT / "src", DATA_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

_EPISODE_LOCK = threading.Lock()
_PHASES = {"loading", "menu", "playing", "gameover"}
_UNSET = object()
REPLAY_ABLATION_MODES = ("rule", "replay", "rule_evidence", "replay_evidence")
FORGE_MODES = frozenset({"idle", "shadow", "compiler", *REPLAY_ABLATION_MODES})


@dataclass(frozen=True)
class ForgeCase:
    game_id: str
    mutate: bool = False
    seed: int = 42
    viewport: tuple[int, int] | None = None
    episode_frames: int = 240
    mode: str = "rule"
    collect_truth_each_step: bool = True
    compiler_backend: str = "heuristic"
    replay_cache: str | None = None
    holdout: str = "main"


@dataclass
class EpisodeResult:
    game_id: str
    mutate: bool
    seed: int
    mode: str
    viewport_expected: list[int]
    episode_frames: int
    query: str
    scoring: dict[str, Any]
    viewport_actual: list[int] | None = None
    canvas_wh: list[int] | None = None
    observed_query: str | None = None
    browser_seed: int | None = None
    browser_version: str | None = None
    worker_pid: int = field(default_factory=os.getpid)
    holdout: str = "main"
    compiler_backend: str | None = None
    compiler_stats: dict[str, Any] | None = None
    action_hash: str | None = None
    reentries: int = 0
    gameovers: int = 0
    frames_run: int = 0
    turns: int = 0
    initial_phase: str | None = None
    first_playing_frame: int | None = None
    first_terminal_frame: int | None = None
    handoff_step: int | None = None
    handoff_frame: int | None = None
    handoff_phase: str | None = None
    handoff_post_phases: dict[str, str | None] = field(default_factory=dict)
    final_phase: str | None = None
    bootstrap_confirmed: bool = False
    bootstrap_uncertain: bool = False
    confirmed_true_start: bool = False
    confirmed_false_positive: bool = False
    raw_current: float | None = None
    raw_best: float | None = None
    normalized_score: float | None = None
    p50_step_ms: float | None = None
    p95_step_ms: float | None = None
    p99_step_ms: float | None = None
    p50_wall_latency_ms: float | None = None
    p95_wall_latency_ms: float | None = None
    p99_wall_latency_ms: float | None = None
    next_grid_opportunities: int = 0
    next_grid_hits: int = 0
    terminal_grid_opportunities: int = 0
    next_grid_hit_rate: float | None = None
    longest_missed_grid_streak: int = 0
    receipt_hits: int = 0
    receipt_misses: int = 0
    refused_count: int = 0
    dropped_count: int = 0
    policy_fallback_count: int = 0
    has_real_program: bool = False
    has_real_last_action: bool = False
    decision_trace: list[dict[str, Any]] = field(default_factory=list)
    handoff_trace: list[dict[str, Any]] = field(default_factory=list)
    grid_trace: list[dict[str, Any]] = field(default_factory=list)
    truth_sampling_s: float = 0.0
    driver_error: str | None = None
    errors: list[str] = field(default_factory=list)
    timing_ok: bool = False
    ok: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_forge_catalog(holdout: str = "main") -> dict[str, dict[str, Any]]:
    names = {"main": "forge_games.json", "blindspot": "forge_holdout_blindspot.json"}
    if holdout not in names:
        raise ValueError(f"unknown Forge catalog {holdout!r}")
    path = PROJECT_ROOT / "games" / names[holdout]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {game_id: {**spec, "id": game_id} for game_id, spec in manifest["games"].items()}


def _viewport(value: Any, label: str) -> list[int]:
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(n) is not int or n <= 0 for n in value)):
        raise ValueError(f"{label}: expected two positive integer viewport dimensions")
    return list(value)


def load_mutate_viewports(catalog: dict[str, dict[str, Any]], holdout: str = "main") -> dict[str, list[int]]:
    if holdout == "blindspot":
        return {
            game_id: _viewport(spec.get("mutate_viewport"), f"{game_id} mutate")
            for game_id, spec in catalog.items()
        }
    manifest = PROJECT_ROOT / "games" / "forge_holdout_mutate.json"
    viewports = {}
    for row in json.loads(manifest.read_text(encoding="utf-8"))["games"]:
        game_id = row.get("game_id")
        if game_id not in catalog or game_id in viewports:
            raise ValueError(f"unexpected or duplicate mutate entry {game_id!r}")
        viewports[game_id] = _viewport(row.get("viewport"), f"{game_id} mutate")
    missing = catalog.keys() - viewports.keys()
    if missing:
        raise ValueError(f"missing mutate viewport for {', '.join(sorted(missing))}")
    return viewports


def resolve_case_viewport(spec: dict[str, Any], mutate: bool, override: tuple[int, int] | None,
                          *, holdout: str = "main") -> list[int]:
    if mutate:
        catalog = load_forge_catalog(holdout)
        game_id = spec.get("id") or next((key for key, row in catalog.items() if row["entry"] == spec.get("entry")), None)
        viewports = load_mutate_viewports(catalog, holdout)
        if game_id not in viewports:
            raise ValueError(f"missing mutate viewport for {game_id or spec.get('entry')!r}")
        expected = viewports[game_id]
    else:
        expected = _viewport(spec.get("viewport"), "base")
    return _viewport(override, "override") if override is not None else expected


@contextmanager
def _scoped_attribute(owner: Any, name: str, value: Any):
    previous = vars(owner).get(name, _UNSET)
    setattr(owner, name, value)
    try:
        yield
    finally:
        if previous is _UNSET:
            delattr(owner, name)
        else:
            setattr(owner, name, previous)


@contextmanager
def _episode_environment(seed: int, query: str):
    values = {"GGA_HEADLESS": "1", "GGA_SEED": str(seed), "GGA_PAGE_QUERY": query}
    previous = {key: os.environ.get(key) for key in (*values, "PLAYWRIGHT_BROWSERS_PATH")}
    try:
        os.environ.update(values)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _install_browser_launch(stack: ExitStack) -> None:
    from playwright.async_api import BrowserType

    candidates = (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
    )
    executable = next((path for path in candidates if path and Path(path).is_file()), None)
    if executable is None:
        return
    launch = BrowserType.launch

    async def launch_system_chromium(browser_type, *args, **kwargs):
        kwargs.setdefault("executable_path", executable)
        if sys.platform == "win32":
            kwargs["args"] = [arg for arg in kwargs.get("args", ()) if arg != "--use-angle=gl-egl"]
        return await launch(browser_type, *args, **kwargs)

    stack.enter_context(_scoped_attribute(BrowserType, "launch", launch_system_chromium))


_TRUTH_JS = """() => {
    const b = window.__GGA_BENCH__;
    const canvas = document.querySelector('canvas');
    const rect = canvas?.getBoundingClientRect();
    return {
        document_time_origin: performance.timeOrigin,
        document_frame: globalThis.__ggaLockstep?.frames(),
        url: location.href,
        viewport: [innerWidth, innerHeight],
        canvas_wh: canvas ? [canvas.width, canvas.height] : null,
        canvas_css_wh: rect ? [rect.width, rect.height] : null,
        phase: b?.getPhase?.(),
        score: b?.getScore?.(),
        best_score: b?.getBestScore?.(),
    };
}"""


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _phase(sample: dict | None) -> str | None:
    return sample.get("phase") if sample else None


class _TruthRecorder:
    """Record on the driver loop, where frame advancement and input are serialized."""

    def __init__(self, browser: Any, viewport: list[int], terminal: int):
        self.browser = browser
        self.viewport = viewport
        self.terminal = terminal
        self.samples: dict[tuple[int, int, str], dict[str, Any]] = {}
        self.by_frame: dict[tuple[int, str], dict[str, Any]] = {}
        self.errors: list[str] = []
        self.elapsed_s = 0.0
        self._document = None
        self._origin_frame = None
        self._epoch = -1
        self.expected_url: str | None = None

    def _store(self, frame: int, phase: str, raw: dict) -> None:
        key = (self._epoch, frame, phase)
        frame_key = (frame, phase)
        if frame_key in self.by_frame:
            self.errors.append(f"duplicate truth {key}")
            return
        sample = {
            "document_epoch": self._epoch, "episode_frame": frame, "sample_phase": phase, **raw,
        }
        self.samples[key] = self.by_frame[frame_key] = sample

    async def sample(self, phase: str) -> None:
        browser = self.browser
        frame = browser.episode_frame
        page = browser.page
        start = time.perf_counter()
        try:
            raw = await asyncio.wait_for(page.evaluate(_TRUTH_JS), timeout=2)
            if not isinstance(raw, dict):
                self.errors.append(f"missing {phase} truth at frame {frame}")
                return
            document = (page, raw.pop("document_time_origin", None))
            document_frame = raw.get("document_frame")
            url = raw.get("url")
            if (browser.page is not page or browser.episode_frame != frame
                    or not _finite(document[1]) or type(document_frame) is not int):
                self.errors.append(f"unstamped {phase} truth at frame {frame}")
                return
            if document != self._document:
                self._epoch += 1
                self._document = document
                self._origin_frame = document_frame - frame
            if document_frame != self._origin_frame + frame:
                self.errors.append(f"stale {phase} document clock at frame {frame}")
                return
            if url != self.expected_url:
                self.errors.append(f"wrong document URL for {phase} truth at frame {frame}")
            if (raw.get("viewport") != self.viewport or raw.get("canvas_wh") != self.viewport
                    or raw.get("canvas_css_wh") != self.viewport):
                self.errors.append(f"wrong viewport or canvas at frame {frame} ({phase})")
            if (raw.get("phase") not in _PHASES or not _finite(raw.get("score"))
                    or not _finite(raw.get("best_score"))):
                self.errors.append(f"invalid phase or score at frame {frame} ({phase})")
                for key in ("score", "best_score"):
                    if not _finite(raw.get(key)):
                        raw[key] = None
            self._store(frame, phase, raw)
        except Exception as exc:
            self.errors.append(f"{phase} truth frame {frame}: {type(exc).__name__}: {exc}")
        finally:
            self.elapsed_s += time.perf_counter() - start

    def without_input(self, frame: int) -> None:
        pre = self.by_frame.get((frame, "pre"))
        if pre is not None and (frame, "post") not in self.by_frame:
            values = {key: value for key, value in pre.items()
                      if key not in ("document_epoch", "episode_frame", "sample_phase")}
            self._store(frame, "post", values)

    def install(self, stack: ExitStack, game: Any, cadence: int) -> None:
        browser = self.browser
        begin = browser.begin_pictures
        pictured = browser._run_pictured_frame
        at_point = game._at_point
        apply_due = browser.inputs._lock_apply_due

        async def begin_pictures():
            await begin()
            self.expected_url = browser._url
            await self.sample("pre")
            self.without_input(browser.episode_frame)

        async def pictured_frame():
            before = browser.episode_frame
            # Frames internal to Browser.run_frames() have no input boundary.
            if before % cadence:
                self.without_input(before)
            await pictured()
            await self.sample("pre")
            if browser.episode_frame == self.terminal:
                # Inputs._lock_apply_due forbids all input at the exact cap.
                self.without_input(self.terminal)

        async def apply_if_due():
            inputs = browser.inputs
            frame = browser.episode_frame
            program = inputs._lprog
            if program is None:
                due = False
            elif inputs._lnext < len(program):
                due = program[inputs._lnext][0] <= browser.frame
            else:
                due = browser.frame >= inputs._lrelease
            await apply_due()
            if due and frame < self.terminal and frame % cadence:
                await self.sample("post")

        async def sample_point(point: int):
            frame = browser.episode_frame
            state = await at_point(point)
            if (frame, "post") not in self.by_frame:
                await self.sample("post")
            return state

        stack.enter_context(_scoped_attribute(browser, "begin_pictures", begin_pictures))
        stack.enter_context(_scoped_attribute(browser, "_run_pictured_frame", pictured_frame))
        stack.enter_context(_scoped_attribute(browser.inputs, "_lock_apply_due", apply_if_due))
        stack.enter_context(_scoped_attribute(game, "_at_point", sample_point))

    def finish(self, result: EpisodeResult, cadence: int) -> None:
        frames = range(result.episode_frames + 1)
        result.handoff_trace = [
            {"episode_frame": frame, "truth_pre": self.by_frame.get((frame, "pre")),
             "truth_post": self.by_frame.get((frame, "post"))}
            for frame in frames
        ]
        previous_phase = None
        for row in result.handoff_trace:
            frame = row["episode_frame"]
            pre, post = row["truth_pre"], row["truth_post"]
            if pre is None or post is None or pre["document_epoch"] != post["document_epoch"]:
                self.errors.append(f"missing same-document pre/post truth at frame {frame}")
            phases = (_phase(pre), _phase(post))
            if result.first_playing_frame is None and "playing" in phases:
                result.first_playing_frame = frame
            if result.first_terminal_frame is None and "gameover" in phases:
                result.first_terminal_frame = frame
            for phase in phases:
                if phase is None:
                    continue
                if phase == "gameover" and previous_phase != phase:
                    result.gameovers += 1
                previous_phase = phase
        start = self.by_frame.get((0, "pre")) or {}
        end = self.by_frame.get((result.episode_frames, "pre")) or {}
        result.initial_phase = start.get("phase")
        result.final_phase = end.get("phase")
        result.viewport_actual = start.get("viewport")
        result.canvas_wh = start.get("canvas_wh")
        result.observed_query = urlsplit(start.get("url", "")).query or None
        result.raw_current = end.get("score") if _finite(end.get("score")) else None
        result.raw_best = end.get("best_score") if _finite(end.get("best_score")) else None
        if result.handoff_frame is not None:
            handoff = self.by_frame.get((result.handoff_frame, "pre"))
            result.handoff_phase = _phase(handoff)
            result.handoff_post_phases = {
                f"+{offset}": _phase(self.by_frame.get((result.handoff_frame + offset * cadence, "pre")))
                for offset in (1, 3, 6)
            }
            if result.bootstrap_confirmed and handoff is not None:
                result.confirmed_true_start = result.handoff_phase == "playing"
                result.confirmed_false_positive = result.handoff_phase != "playing"
        result.truth_sampling_s = round(self.elapsed_s, 5)
        result.errors.extend(self.errors)


def _receipt_status(decision: dict[str, Any], target: int) -> str:
    receipt = decision["receipt"]
    source = decision["source_frame"]
    if receipt.get("ok") is False:
        return "refused"
    if (decision.get("agent_meta") or {}).get("validated_fallback"):
        return "policy_fallback"
    if receipt.get("notice") or receipt.get("dropped"):
        return "notice_or_drop"
    effect = receipt.get("frame")
    received = receipt.get("received_frame")
    if (receipt.get("ok") is not True or receipt.get("tool") != decision["tool"]
            or type(effect) is not int or type(received) is not int
            or not source <= received < effect):
        return "missing_or_mismatched_receipt"
    return "hit" if effect == target else "late_or_wrong_grid"


def summarize_grid(decisions: list[dict[str, Any]], end_frame: int, cadence: int) -> list[dict[str, Any]]:
    """One record per scheduled opportunity, including unobserved and cap-censored grids."""
    by_frame = {decision["source_frame"]: decision for decision in decisions}
    grids = []
    for source in range(cadence, end_frame, cadence):
        target = source + cadence
        decision = by_frame.get(source)
        status = "terminal" if target >= end_frame else (
            "unobserved" if decision is None else _receipt_status(decision, target)
        )
        grids.append({"source_frame": source, "target_frame": target, "status": status})
    return grids


def _latencies(result: EpisodeResult, cadence: int) -> None:
    result.grid_trace = summarize_grid(result.decision_trace, result.episode_frames, cadence)
    streak = 0
    for grid in result.grid_trace:
        if grid["status"] == "terminal":
            result.terminal_grid_opportunities += 1
            continue
        result.next_grid_opportunities += 1
        hit = grid["status"] == "hit"
        result.next_grid_hits += hit
        streak = 0 if hit else streak + 1
        result.longest_missed_grid_streak = max(result.longest_missed_grid_streak, streak)
    if result.next_grid_opportunities:
        result.next_grid_hit_rate = result.next_grid_hits / result.next_grid_opportunities
    result.receipt_hits = result.next_grid_hits
    result.receipt_misses = result.next_grid_opportunities - result.next_grid_hits

    receipts = [item["receipt"] for item in result.decision_trace]
    result.refused_count = sum(receipt.get("ok") is False and receipt.get("error") != "episode is stopped"
                               for receipt in receipts)
    result.dropped_count = sum(len(receipt.get("dropped") or ()) for receipt in receipts)
    result.policy_fallback_count = sum(bool((item.get("agent_meta") or {}).get("validated_fallback"))
                                       for item in result.decision_trace)
    step = [item["step_ms"] for item in result.decision_trace]
    wall = [receipt["wall_latency_s"] * 1000 for receipt in receipts
            if _finite(receipt.get("wall_latency_s"))]
    for name, values in (("step", step), ("wall_latency", wall)):
        if values:
            for q, value in zip((50, 95, 99), np.percentile(values, (50, 95, 99))):
                setattr(result, f"p{q}_{name}_ms", round(float(value), 3))


def _configure_game(stack: ExitStack, case: ForgeCase, spec: dict[str, Any], result: EpisodeResult):
    from gga import browser as browser_mod, game as game_mod
    from gga.lockstep import FPS
    from gga.spec import GameSpec

    class ForgeSpec(GameSpec):
        @property
        def entry_path(self) -> Path:
            return PROJECT_ROOT / self.entry

    entry = spec["entry"]
    bundle = (PROJECT_ROOT / entry).read_bytes()
    game_spec = ForgeSpec(
        id=case.game_id, title=spec["title"], genre=spec["genre"], description=spec["description"],
        controls=spec["controls"], entry=entry, viewport=tuple(result.viewport_expected),
        minutes=case.episode_frames / (FPS * 60), split="unassigned", scoring=result.scoring,
    )

    serve_assets = browser_mod._serve_assets

    def serve_forge_assets(patched, token):
        return serve_assets({**patched, entry: bundle}, token)

    stack.enter_context(_scoped_attribute(browser_mod, "_serve_assets", serve_forge_assets))
    _install_browser_launch(stack)
    with ExitStack() as registry:
        registry.enter_context(_scoped_attribute(game_mod, "load_games", lambda: {case.game_id: game_spec}))
        readers = {key: value for key, value in game_mod.READERS.items() if key != case.game_id}
        registry.enter_context(_scoped_attribute(game_mod, "READERS", readers))
        game = game_mod.Game(case.game_id)
    try:
        browser = game._browser
        load = browser._load

        async def load_forge_page():
            parts = urlsplit(browser._url)
            browser._url = urlunsplit(parts._replace(query=result.query))
            await load()

        stack.enter_context(_scoped_attribute(browser, "_load", load_forge_page))
    except BaseException:
        game.stop()
        raise
    return game


def _play(game: Any, agent: Any, case: ForgeCase, result: EpisodeResult, recorder: _TruthRecorder | None,
          cadence: int, capture: Callable | None = None) -> None:
    from PIL import Image

    checked_dimensions = set()
    tools = game.tools()
    while True:
        obs = game.get_observation()
        frame = obs.frame
        if obs.info.get("remaining_s") == 0:
            break
        if type(frame) is not int or frame % cadence or frame <= 0:
            result.errors.append(f"invalid observation frame: {frame!r}")
            break
        if frame >= case.episode_frames:
            break
        if result.decision_trace and frame <= result.decision_trace[-1]["source_frame"]:
            result.errors.append(f"non-increasing observation frame: {frame}")
            break

        result.has_real_program |= bool(obs.program)
        result.has_real_last_action |= bool(obs.last_action)
        if any(key in obs.info for key in ("game_id", "title", "genre")):
            obs = replace(obs, info={key: value for key, value in obs.info.items()
                                     if key not in ("game_id", "title", "genre")})
        start = time.perf_counter()
        if agent is None:
            tool, params = "skip", {}
        else:
            action = agent.step(obs, tools)
            tool, params = action.tool, action.params
        step_ms = (time.perf_counter() - start) * 1000
        receipt = game.handle_tool(tool, params)
        row = {"source_frame": frame, "step_ms": round(step_ms, 4), "tool": tool,
               "params": params, "receipt": receipt, "last_action": obs.last_action}
        if agent is not None:
            row["agent_meta"] = getattr(action, "meta", None)
            bootstrap_trace = getattr(agent.bootstrap, "handoff_trace", ())
            if bootstrap_trace and bootstrap_trace[-1].get("frame") == frame:
                row["bootstrap"] = bootstrap_trace[-1]
            if result.handoff_frame is None and not agent.bootstrap.active:
                result.handoff_step = len(result.decision_trace)
                result.handoff_frame = frame
                result.bootstrap_uncertain = bool(agent.bootstrap.bootstrap_uncertain)
                result.bootstrap_confirmed = not result.bootstrap_uncertain
        result.decision_trace.append(row)
        if recorder is not None:
            truth = recorder.by_frame.get((frame, "pre"))
            if truth is None:
                result.errors.append(f"observation frame {frame} has no pre-input truth")
            elif truth["document_epoch"] not in checked_dimensions:
                with Image.open(io.BytesIO(obs.image)) as image:
                    if list(image.size) != result.viewport_expected:
                        result.errors.append(f"observation dimensions {image.size} at frame {frame}")
                checked_dimensions.add(truth["document_epoch"])
            if capture is not None and truth is not None:
                capture(obs, agent, truth["phase"])
    game._driver.result(timeout=15)
    result.turns = len(result.decision_trace)


def run_episode(case: ForgeCase, mode: str | None = None, *, capture: Callable | None = None) -> EpisodeResult:
    """Run one case. Each ProcessPool worker owns one active episode at a time."""
    if mode is not None:
        case = replace(case, mode=mode)
    if case.mode not in FORGE_MODES:
        raise ValueError(f"unknown Forge mode {case.mode!r}")
    if capture is not None and (case.mode == "idle" or not case.collect_truth_each_step):
        raise ValueError("Forge captures require an active agent and stamped observations")
    explicit_replay = case.mode in {"replay", "replay_evidence"}
    compiling = case.mode in {"shadow", "compiler"} or explicit_replay
    backend_name = "replay" if explicit_replay else case.compiler_backend
    if compiling and backend_name not in {"heuristic", "replay"}:
        raise ValueError(f"unsupported Forge compiler backend {case.compiler_backend!r}")
    if compiling and backend_name == "replay" and not case.replay_cache:
        raise ValueError("Forge Replay backend requires a replay cache")
    if type(case.episode_frames) is not int or case.episode_frames < 1:
        raise ValueError("episode_frames must be a positive integer")
    if type(case.seed) is not int or not 0 <= case.seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")

    from gga.lockstep import CADENCE, FPS
    from gga.protocol import API_VERSION

    if (API_VERSION, FPS, CADENCE) != ("1.3", 20, 4):
        raise RuntimeError("Forge requires GGA API 1.3 at 20 FPS with 4-frame grids")

    spec = load_forge_catalog(case.holdout)[case.game_id]
    viewport = resolve_case_viewport(spec, case.mutate, case.viewport, holdout=case.holdout)
    query = urlencode({"seed": case.seed, **({"mutate": 1} if case.mutate else {})})
    result = EpisodeResult(case.game_id, case.mutate, case.seed, case.mode, viewport,
                           case.episode_frames, query, dict(spec["scoring"]), holdout=case.holdout,
                           compiler_backend=backend_name if compiling else None)
    game = agent = recorder = None
    with _EPISODE_LOCK, _episode_environment(case.seed, query), ExitStack() as stack:
        try:
            if case.mode != "idle":
                from src.chimera_agent import ChimeraAgent

                if compiling:
                    from src.game_compiler.compiler import HeuristicCompilerBackend, ReplayCompilerBackend

                    backend = (HeuristicCompilerBackend() if backend_name == "heuristic"
                               else ReplayCompilerBackend.from_file(case.replay_cache, exact=True))
                    if explicit_replay:
                        agent = ChimeraAgent(enable_ocr=True, mode="compiler", compiler_backend=backend,
                                              evidence_enabled=case.mode == "replay_evidence")
                    else:
                        agent = ChimeraAgent(enable_ocr=True, mode=case.mode, compiler_backend=backend)
                elif case.mode == "rule_evidence":
                    agent = ChimeraAgent(enable_ocr=True, mode="rule", evidence_enabled=True)
                else:
                    agent = ChimeraAgent(enable_ocr=True, sync_ocr_on_menu=False, mode="rule")
                stack.callback(getattr(agent, "close", agent.ocr.close))
            game = _configure_game(stack, case, spec, result)
            browser = game._browser
            result.browser_seed = browser.seed
            if case.collect_truth_each_step:
                recorder = _TruthRecorder(browser, viewport, case.episode_frames)
                recorder.install(stack, game, CADENCE)
            game.initialize({"minutes": case.episode_frames / (FPS * 60)})
            if capture is None:
                _play(game, agent, case, result, recorder, CADENCE)
            else:
                _play(game, agent, case, result, recorder, CADENCE, capture)
        except Exception as exc:
            result.errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            if game is not None:
                try:
                    game.stop()
                except Exception as exc:
                    result.errors.append(f"game cleanup: {type(exc).__name__}: {exc}")
                result.frames_run = game._browser.episode_frame
                result.driver_error = game.driver_error
                result.browser_version = getattr(game._browser, "environment", {}).get("browser")
                if game.driver_error is not None:
                    result.errors.append(f"driver error: {game.driver_error}")
    if agent is not None:
        telemetry = agent.telemetry_summary()
        result.compiler_stats = telemetry.get("compiler_stats")
        result.action_hash = telemetry.get("action_hash")
        result.reentries = telemetry.get("restarts", 0)
    if result.frames_run != case.episode_frames:
        result.errors.append(f"ran {result.frames_run}/{case.episode_frames} frames")
    if result.browser_seed != case.seed:
        result.errors.append("browser seed mismatch")
    result.turns = len(result.decision_trace)
    _latencies(result, CADENCE)
    result.timing_ok = not result.errors
    if recorder is not None:
        recorder.finish(result, CADENCE)
        if result.observed_query != result.query:
            result.errors.append("episode query mismatch")
        if result.viewport_expected != result.viewport_actual or result.viewport_expected != result.canvas_wh:
            result.errors.append("episode viewport mismatch")
        if result.raw_best is None or result.raw_current is None:
            result.errors.append("missing finite terminal score")
        result.ok = not result.errors
    if result.errors:
        result.error = result.errors[0]
    return result
