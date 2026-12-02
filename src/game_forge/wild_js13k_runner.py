"""Run offline HTML5 holdouts through the official GGA 20 FPS lockstep driver.

This runner measures public observations and action receipts. Its visual motion
and action-effect metrics are screenshot proxies, with no game-specific truth.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import io
import json
import math
import multiprocessing
import os
import re
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import dataclass
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlencode, urlsplit, urlunsplit

import numpy as np
from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "src.game_forge"

from .lockstep_adapter import (
    _EPISODE_LOCK,
    _episode_environment,
    _install_browser_launch,
    _scoped_attribute,
    summarize_grid,
)
from .wild_corpus import CorpusCapture, CorpusCollector, export_corpus
from ..telemetry_json import dumps as report_json_dumps

FPS = 20
CADENCE = 4
DEFAULT_VIEWPORT = (960, 540)
_ENTRY_PREFIX = "wild-local"
_MODES = ("rule", "shadow", "compiler")
_MOTOR_TOOLS = frozenset({
    "click", "move", "drag", "scroll", "press_key", "hold_keys", "key_down", "key_up", "sequence",
})
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")

# Expose the same exporter for CLI and notebook consumers.
export_multimodal_compile_corpus = export_corpus


@dataclass(frozen=True)
class WildGame:
    game_id: str
    entry: Path
    asset_root: Path
    title: str = ""
    description: str = ""
    controls: str = ""
    viewport: tuple[int, int] = DEFAULT_VIEWPORT
    family: str = "js13k"


def _bounded_path(root: Path, base: Path, raw: Any, kind: str) -> Path:
    if not isinstance(raw, str) or not raw.strip() or "\0" in raw:
        raise ValueError(f"invalid {kind} path {raw!r}")
    path = Path(raw.replace("\\", "/"))
    candidates = (base / path, root / path, root / "assets" / path)
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_relative_to(root) and (resolved.is_dir() if kind == "asset root" else resolved.is_file()):
            return resolved
    raise ValueError(f"{kind} path is missing or outside {root}: {raw!r}")


def _viewport(row: dict[str, Any]) -> tuple[int, int]:
    value = row.get("viewport", DEFAULT_VIEWPORT)
    if isinstance(value, dict):
        value = (value.get("width"), value.get("height"))
    if (
        not isinstance(value, (tuple, list)) or len(value) != 2
        or any(type(dimension) is not int or dimension <= 0 for dimension in value)
    ):
        raise ValueError(f"invalid viewport {value!r}")
    return tuple(value)


def _game_id(entry: Path, root: Path) -> str:
    stem = entry.relative_to(root).with_suffix("").as_posix()
    if entry.name.casefold() == "index.html":
        stem = entry.parent.relative_to(root).as_posix()
    if stem == ".":
        stem = root.name
    sanitized = re.sub(r"[^a-z0-9]+", "_", stem.casefold()).strip("_")
    return sanitized[:80] or "game_" + hashlib.sha256(stem.encode()).hexdigest()[:12]


def _manifest_rows(path: Path) -> list[tuple[str | None, dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = data.get("games", data) if isinstance(data, dict) else data
    if isinstance(rows, dict):
        entries = list(rows.items())
    elif isinstance(rows, list):
        entries = [(None, row) for row in rows]
    else:
        raise ValueError("games_extra.json must contain a game list or keyed game map")
    result = []
    for key, row in entries:
        if isinstance(row, str):
            row = {"entry": row}
        if not isinstance(row, dict):
            raise ValueError(f"invalid games_extra.json entry {key!r}")
        result.append((key, row))
    return result


def discover_games(root: str | Path, registry: str | Path | None = None) -> list[WildGame]:
    """Discover a registry or recursive index.html files without launching a browser."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"wild game root does not exist: {root}")
    manifest = Path(registry).resolve() if registry is not None else root / "games_extra.json"
    if registry is None and not manifest.is_file():
        candidates = sorted(path for path in root.rglob("games_extra.json") if path.resolve().is_relative_to(root))
        if len(candidates) > 1:
            raise ValueError("multiple games_extra.json manifests found; select one with --registry")
        if candidates:
            manifest = candidates[0]
    found: dict[str, WildGame] = {}

    def add(key: str | None, row: dict[str, Any], entry: Path, asset_root: Path) -> None:
        if entry.suffix.casefold() not in (".html", ".htm") or not entry.is_relative_to(asset_root):
            raise ValueError(f"wild HTML entry is outside its asset root: {entry}")
        game_id = row.get("id", row.get("game_id", key or _game_id(entry, root)))
        if not isinstance(game_id, str) or _ID.fullmatch(game_id) is None:
            raise ValueError(f"invalid wild game ID {game_id!r}")
        if game_id in found:
            raise ValueError(f"duplicate wild game ID {game_id!r}")
        found[game_id] = WildGame(
            game_id, entry, asset_root, str(row.get("title") or game_id),
            str(row.get("description") or ""), str(row.get("controls") or ""),
            _viewport(row), str(row.get("family") or row.get("genre") or "js13k"),
        )

    if registry is not None or manifest.is_file():
        for key, row in _manifest_rows(manifest):
            raw = next((row[field] for field in ("entry", "entry_path", "path", "html") if field in row), None)
            entry = _bounded_path(root, manifest.parent, raw, "HTML entry")
            asset_root = (
                _bounded_path(root, manifest.parent, row["asset_root"], "asset root")
                if "asset_root" in row else entry.parent
            )
            add(key, row, entry, asset_root)
    else:
        for path in sorted(root.rglob("index.html")):
            entry = path.resolve()
            if entry.is_file() and entry.is_relative_to(root):
                add(None, {}, entry, entry.parent)
    if not found:
        raise ValueError(f"no wild HTML5 games found under {root}")
    return sorted(found.values(), key=lambda game: game.game_id.casefold())


def _asset_path(root: Path, token: str, url_path: str) -> Path | None:
    path = unquote(urlsplit(url_path).path)
    prefix = f"/{token}/{_ENTRY_PREFIX}/"
    if not path.startswith(prefix) or "\\" in path or "\0" in path:
        return None
    relative = path.removeprefix(prefix)
    components = relative.rstrip("/").split("/") if relative else []
    if any(component in ("", ".", "..") or ":" in component for component in components):
        return None
    asset = root.joinpath(*components).resolve()
    if asset.is_dir():
        asset = (asset / "index.html").resolve()
    return asset if asset.is_relative_to(root) and asset.is_file() else None


class _WildAssetHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, root: Path, token: str, **kwargs):
        self.root, self.token = root, token
        super().__init__(*args, **kwargs)

    def log_message(self, *args) -> None:
        pass

    def send_head(self):
        try:
            asset = _asset_path(self.root, self.token, self.path)
            if asset is None:
                self.send_error(404)
                return None
            stream = asset.open("rb")
        except (OSError, ValueError):
            self.send_error(404)
            return None
        try:
            self.send_response(200)
            self.send_header("Content-Type", self.guess_type(str(asset)))
            self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
            self.end_headers()
        except BaseException:
            stream.close()
            raise
        return stream


def _serve_wild_assets(root: Path, token: str) -> tuple[ThreadingHTTPServer, int]:
    handler = functools.partial(_WildAssetHandler, root=root, token=token)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, name="wild-game-assets", daemon=True).start()
    return server, server.server_address[1]


def _request_url(entry_url: str, requested_url: str) -> str | None:
    source, requested = urlsplit(entry_url), urlsplit(requested_url)
    if requested.scheme in ("data", "blob"):
        return requested_url
    if requested.scheme != source.scheme or requested.netloc != source.netloc:
        return None
    token_prefix = source.path.split("/", 3)[:3]
    prefix = "/".join(token_prefix) + "/"
    if requested.path.startswith(prefix):
        return requested_url
    return urlunsplit(requested._replace(path=prefix + requested.path.lstrip("/")))


def _isolate_browser(stack: ExitStack, browser) -> None:
    from playwright.async_api import Browser, BrowserType

    launch = BrowserType.launch
    new_context = Browser.new_context
    load = browser._load
    installed = None

    async def local_launch(browser_type, *args, **kwargs):
        origin = urlsplit(browser._url).netloc
        kwargs["args"] = [
            *kwargs.get("args", ()), f"--proxy-server=http://{origin}",
            "--disable-quic", "--dns-prefetch-disable",
            "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
        ]
        return await launch(browser_type, *args, **kwargs)

    async def local_context(playwright_browser, *args, **kwargs):
        kwargs["service_workers"] = "block"
        return await new_context(playwright_browser, *args, **kwargs)

    async def local_load():
        nonlocal installed
        context = browser._ctx
        if context is not installed:
            async def route_local(route):
                url = _request_url(browser._url, route.request.url)
                if url is None:
                    await route.abort("blockedbyclient")
                elif url == route.request.url:
                    await route.continue_()
                else:
                    await route.continue_(url=url)

            await context.route("**/*", route_local)
            if hasattr(context, "route_web_socket"):
                async def close_socket(socket):
                    await socket.close()

                await context.route_web_socket("**/*", close_socket)
            installed = context
        await load()

    stack.enter_context(_scoped_attribute(BrowserType, "launch", local_launch))
    stack.enter_context(_scoped_attribute(Browser, "new_context", local_context))
    stack.enter_context(_scoped_attribute(browser, "_load", local_load))


def _official_game(stack: ExitStack, case: WildGame, frames: int):
    from gga import browser as browser_module, game as game_module
    from gga.lockstep import CADENCE as official_cadence, FPS as official_fps
    from gga.protocol import API_VERSION
    from gga.spec import GameSpec

    if (API_VERSION, official_fps, official_cadence) != ("1.3", FPS, CADENCE):
        raise RuntimeError("Wild JS13K requires GGA API 1.3 at 20 FPS with 4-frame grids")

    class LocalGameSpec(GameSpec):
        @property
        def entry_path(self) -> Path:
            return case.entry

    path = case.entry.relative_to(case.asset_root).as_posix()
    spec = LocalGameSpec(
        id=case.game_id, title=case.title or case.game_id, genre=case.family,
        description=case.description, controls=case.controls, entry=f"{_ENTRY_PREFIX}/{path}",
        viewport=case.viewport, minutes=frames / (FPS * 60), split="unassigned",
    )
    with ExitStack() as registry:
        registry.enter_context(_scoped_attribute(game_module, "load_games", lambda: {case.game_id: spec}))
        registry.enter_context(_scoped_attribute(game_module, "READERS", {}))
        game = game_module.Game(case.game_id)
    try:
        stack.enter_context(_scoped_attribute(
            browser_module, "_serve_assets", lambda _patched, token: _serve_wild_assets(case.asset_root, token),
        ))
        _install_browser_launch(stack)
        _isolate_browser(stack, game._browser)
    except BaseException:
        game.stop()
        raise
    return game


class _VisualMetrics:
    def __init__(self, viewport: tuple[int, int]) -> None:
        self.viewport = viewport
        self.seen: set[bytes] = set()
        self.previous: np.ndarray | None = None
        self.previous_frame: int | None = None
        self.observations = 0
        self.deltas: list[float] = []
        self.effects = 0
        self.eligible = 0
        self._pending: dict[int, tuple[np.ndarray, float] | None] = {}

    @staticmethod
    def _delta(before: np.ndarray, after: np.ndarray) -> float:
        return float(np.abs(before - after).mean()) / 255.0

    def observe(self, obs: Any) -> None:
        with Image.open(io.BytesIO(obs.image)) as image:
            if image.size != self.viewport:
                raise ValueError(f"observed viewport {image.size} does not match {self.viewport}")
            if image.format == "JPEG":
                image.draft("L", (64, 48))
            tiny = np.asarray(image.convert("L").resize((32, 24), Image.Resampling.BOX), dtype=np.int16)
        self.seen.add(hashlib.blake2s(tiny.tobytes(), digest_size=12).digest())
        self.observations += 1
        receipt = getattr(obs, "last_action", None) or {}
        if receipt.get("dropped"):
            self._pending.clear()
            self.previous = None
        ambient = None if self.previous is None else self._delta(self.previous, tiny)
        if ambient is not None:
            self.deltas.append(ambient)
        for frame, baseline in list(self._pending.items()):
            if frame == obs.frame and ambient is not None and self.previous_frame == frame - CADENCE:
                self._pending[frame] = (tiny, ambient)
            elif frame < obs.frame:
                if baseline is not None and obs.frame == frame + CADENCE:
                    self.eligible += 1
                    before, prior_delta = baseline
                    # Require a visible change above the immediate pre-input motion.
                    self.effects += self._delta(before, tiny) >= max(0.02, prior_delta + 0.01)
                del self._pending[frame]
        self.previous, self.previous_frame = tiny, obs.frame

    def record(self, tool: str, source: int, receipt: dict[str, Any], limit: int) -> None:
        frame, received = receipt.get("frame"), receipt.get("received_frame")
        if (
            tool in _MOTOR_TOOLS and receipt.get("ok") is True and receipt.get("tool") == tool
            and not receipt.get("dropped") and not receipt.get("notice")
            and type(frame) is int and type(received) is int
            and source <= received < frame < limit and frame % CADENCE == 0
        ):
            self._pending[frame] = None

    def report(self) -> dict[str, Any]:
        return {
            "unique_frame_ratio": len(self.seen) / self.observations if self.observations else None,
            "visual_delta_mean": float(np.mean(self.deltas)) if self.deltas else None,
            "action_effect_rate": self.effects / self.eligible if self.eligible else None,
            "action_effects": self.effects,
            "action_effect_opportunities": self.eligible,
            "visual_observations": self.observations,
        }


def _snapshot_request(builder, obs, agent):
    state = getattr(agent, "_last_state", None)
    if state is None or state.picture_frame != obs.frame or not obs.image:
        return None
    ledger, bootstrap = agent.ledger, agent.bootstrap
    ocr = agent.ocr.poll_stamped(ledger.episode_epoch, bootstrap.menu_generation, max(0, obs.frame - 2 * CADENCE))
    small = agent.mod.last_small_bgr
    view = builder.build(obs, ledger, state, ocr, bootstrap, small)
    controller = getattr(agent, "_compiler", None)
    progress = controller.progress.recent() if controller is not None else ()
    return builder.request(obs, view, small, progress)


def _capture_request(builder, obs, agent, capture: Callable) -> None:
    request = _snapshot_request(builder, obs, agent)
    if request is not None:
        capture(request)


def _bootstrap_summary(agent: Any) -> tuple[str, int | None]:
    bootstrap = getattr(agent, "bootstrap", None)
    if bootstrap is None:
        return "UNKNOWN", None
    if getattr(bootstrap, "bootstrap_uncertain", False):
        state = "UNCERTAIN"
    elif not getattr(bootstrap, "active", True):
        state = "CONFIRMED"
    else:
        trace = getattr(bootstrap, "handoff_trace", ())
        state = trace[-1]["state"] if trace else "UNKNOWN"
    return state, getattr(agent, "_bootstrap_done_frame", None)


_VALID_BENCH_PHASES = frozenset({"loading", "menu", "playing", "gameover"})


def _read_bench_truth(game: Any) -> dict[str, Any] | None:
    """Evaluator-only readout of window.__GGA_BENCH__.getState() (never exposed to Agent)."""
    raw: Any = None
    if hasattr(game, "bench_truth") and callable(game.bench_truth):
        raw = game.bench_truth()
    else:
        browser = getattr(game, "_browser", None)
        page = getattr(browser, "_page", None) or getattr(browser, "page", None)
        if page is not None and hasattr(page, "evaluate"):
            raw = page.evaluate(
                "() => (window.__GGA_BENCH__ && typeof window.__GGA_BENCH__.getState === 'function')"
                " ? window.__GGA_BENCH__.getState() : null"
            )
    if not isinstance(raw, dict):
        return None
    phase = str(raw.get("phase", "")).strip().lower()
    if phase not in _VALID_BENCH_PHASES:
        raise ValueError(f"invalid __GGA_BENCH__ phase: {phase!r}")
    score = raw.get("score")
    best = raw.get("best_score", score)
    ref = raw.get("human_reference")
    if not isinstance(best, (int, float)) or isinstance(best, bool) or not math.isfinite(float(best)):
        raise ValueError(f"invalid __GGA_BENCH__ best_score: {best!r}")
    if score is not None and (not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(float(score))):
        raise ValueError(f"invalid __GGA_BENCH__ score: {score!r}")
    norm = None
    if isinstance(ref, (int, float)) and not isinstance(ref, bool) and math.isfinite(float(ref)) and float(ref) > 0:
        norm = round(max(0.0, float(best)) / float(ref), 6)
    return {
        "phase": phase,
        "score": float(score) if score is not None else float(best),
        "best_score": float(best),
        "human_reference": float(ref) if isinstance(ref, (int, float)) and not isinstance(ref, bool) else None,
        "normalized_score": norm,
        "seed_id": raw.get("seed_id"),
    }


def _result(
    spec: WildGame, frames: int, seed: int, mode: str, decisions: list[dict[str, Any]],
    end_frame: int | None, errors: list[str], agent: Any, visual: _VisualMetrics,
    capture_error: str | None = None, bench_truth: dict[str, Any] | None = None,
) -> dict[str, Any]:
    grids = summarize_grid(decisions, frames, CADENCE)
    opportunities = sum(grid["status"] != "terminal" for grid in grids)
    hits = sum(grid["status"] == "hit" for grid in grids)
    latencies = [decision["step_ms"] for decision in decisions]
    bootstrap_state, bootstrap_done_frame = _bootstrap_summary(agent)
    out = {
        "game_id": spec.game_id, "family": spec.family, "mode": mode, "seed": seed,
        "ok": not errors, "error": "; ".join(errors) if errors else None, "viewport": list(spec.viewport),
        "turns": len(decisions), "frames_run": end_frame,
        "next_grid_hit_rate": hits / opportunities if opportunities else None,
        "next_grid_hits": hits, "next_grid_opportunities": opportunities,
        "outer_p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
        "outer_p99_ms": float(np.percentile(latencies, 99)) if latencies else None,
        "bootstrap_state": bootstrap_state, "bootstrap_done_frame": bootstrap_done_frame,
        "capture_error": capture_error, "worker_pid": os.getpid(), **visual.report(),
    }
    if bench_truth is not None:
        out["bench_truth"] = bench_truth
        out["best_score"] = bench_truth["best_score"]
        out["normalized_score"] = bench_truth["normalized_score"]
    return out


def run_episode(
    spec: WildGame, *, frames: int = 240, seed: int = 42, mode: str = "rule",
    game_factory: Callable[[WildGame], Any] | None = None, agent_factory: Callable[[str], Any] | None = None,
    capture: Callable | None = None, bench_truth: bool = False,
) -> dict[str, Any]:
    """Run one case; factory injection allows exercising the full episode loop without Chromium."""
    if type(frames) is not int or frames <= 0 or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("frames must be positive and seed must be an unsigned 32-bit integer")
    if mode not in _MODES:
        raise ValueError(f"unsupported Wild policy {mode!r}")
    if agent_factory is None:
        from src.chimera_agent import ChimeraAgent

        agent_factory = lambda chosen: ChimeraAgent(mode=chosen, enable_ocr=True, sync_ocr_on_menu=False)
    if capture is not None:
        from src.game_compiler.frame_view import FrameViewBuilder

        builder = FrameViewBuilder()
    visual = _VisualMetrics(spec.viewport)
    decisions = []
    capture_errors = []
    errors = []
    game = agent = None
    end_frame = None
    with _EPISODE_LOCK, _episode_environment(seed, urlencode({"seed": seed})), ExitStack() as stack:
        try:
            agent = agent_factory(mode)
            game = _official_game(stack, spec, frames) if game_factory is None else game_factory(spec)
            game.initialize({"minutes": frames / (FPS * 60)})
            tools = game.tools()
            while True:
                obs = game.get_observation()
                frame = obs.frame
                if type(frame) is not int or frame < 0 or frame > frames:
                    raise ValueError(f"invalid observation frame {frame!r}, cap {frames}")
                viewport = (obs.info.get("width"), obs.info.get("height"))
                if all(value is not None for value in viewport) and viewport != spec.viewport:
                    raise ValueError(f"observation info viewport {viewport} does not match {spec.viewport}")
                if obs.info.get("remaining_s") == 0 or frame == frames:
                    end_frame = frame
                    if obs.image and frame != visual.previous_frame:
                        visual.observe(obs)
                    break
                if frame <= 0 or frame % CADENCE or (decisions and frame <= decisions[-1]["source_frame"]):
                    raise ValueError(f"non-increasing or off-grid observation frame {frame}")
                start = time.perf_counter()
                action = agent.step(obs, tools)
                elapsed = (time.perf_counter() - start) * 1000
                receipt = game.handle_tool(action.tool, action.params)
                metadata = getattr(action, "meta", None)
                decisions.append({
                    "source_frame": frame, "step_ms": elapsed, "tool": action.tool, "receipt": receipt,
                    "agent_meta": metadata,
                })
                visual.observe(obs)
                if not (metadata or {}).get("validated_fallback"):
                    visual.record(action.tool, frame, receipt, frames)
                if capture is not None:
                    try:
                        _capture_request(builder, obs, agent, capture)
                    except Exception as exc:
                        if not capture_errors:
                            capture_errors.append(f"{type(exc).__name__}: {exc}")
            driver = getattr(game, "_driver", None)
            if driver is not None:
                driver.result(timeout=15)
            if end_frame != frames:
                raise RuntimeError(f"official driver ended at frame {end_frame}, expected {frames}")
            browser = getattr(game, "_browser", None)
            if browser is not None and browser.episode_frame != frames:
                raise RuntimeError(f"official browser clock ended at frame {browser.episode_frame}, expected {frames}")
            truth_data = _read_bench_truth(game) if bench_truth else None
            if bench_truth and truth_data is None:
                raise RuntimeError("missing window.__GGA_BENCH__ truth readout")
        except Exception as exc:
            truth_data = None
            errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            if game is not None:
                try:
                    game.stop()
                except Exception as exc:
                    errors.append(f"game cleanup: {type(exc).__name__}: {exc}")
                if driver_error := getattr(game, "driver_error", None):
                    errors.append(f"driver error: {driver_error}")
            if agent is not None:
                try:
                    if close := getattr(agent, "close", None):
                        close()
                except Exception as exc:
                    errors.append(f"agent cleanup: {type(exc).__name__}: {exc}")

    return _result(spec, frames, seed, mode, decisions, end_frame, errors, agent, visual,
                   capture_errors[0] if capture_errors else None, bench_truth=truth_data)


def _run_case(
    game: WildGame, frames: int, seed: int, mode: str, capture_candidates: int, bench_truth: bool = False,
) -> tuple[dict[str, Any], tuple[CorpusCapture, ...]]:
    collector = None if not capture_candidates else CorpusCollector(
        game.game_id, game.family, seed, mode, max_candidates=capture_candidates,
        source_digest=hashlib.sha256(game.entry.read_bytes()).hexdigest(),
    )
    report = run_episode(game, frames=frames, seed=seed, mode=mode,
                         capture=collector.add if collector is not None else None,
                         bench_truth=bench_truth)
    return report, tuple(collector.captures) if collector is not None else ()


def _init_worker() -> None:
    import cv2

    cv2.setNumThreads(1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", "--games-root", required=True, type=Path,
                        help="directory containing offline HTML game bundles")
    parser.add_argument("--registry", type=Path, help="override discovery with a local games_extra.json")
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=_MODES, default="rule")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="run at most this many discovered games")
    parser.add_argument("--list", action="store_true", help="show game IDs without starting Chromium")
    parser.add_argument("--out", type=Path, default=Path("runs/wild_js13k/summary.json"))
    parser.add_argument("--export-vlm-corpus", type=Path, metavar="OUT")
    parser.add_argument("--corpus-limit", type=int, default=300)
    parser.add_argument("--bench-truth", action="store_true",
                        help="read evaluator-only window.__GGA_BENCH__.getState() score truth")
    args = parser.parse_args(argv)
    if (args.frames <= 0 or args.workers <= 0 or not 0 <= args.seed < 2**32
            or (args.limit is not None and args.limit <= 0) or args.corpus_limit <= 0):
        parser.error("numeric limits must be positive and the seed must be an unsigned 32-bit integer")
    try:
        games = discover_games(args.root, args.registry)[:args.limit]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.list:
        for game in games:
            print(f"{game.game_id}\t{game.entry}")
        return 0
    capture_candidates = min(120, max(20, math.ceil(2 * args.corpus_limit / len(games)))) if args.export_vlm_corpus else 0
    results = []
    captures = []
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(games)), mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
    ) as pool:
        futures = {pool.submit(_run_case, game, args.frames, args.seed, args.mode, capture_candidates, args.bench_truth): game for game in games}
        for future in as_completed(futures):
            game = futures[future]
            try:
                report, records = future.result()
            except Exception as exc:
                report = _result(
                    game, args.frames, args.seed, args.mode, [], None, [f"{type(exc).__name__}: {exc}"],
                    None, _VisualMetrics(game.viewport),
                )
                report["worker_pid"] = None
                records = ()
            results.append(report)
            captures.extend(records)
            print(f"[{'OK' if report['ok'] else 'FAIL'}] {game.game_id} turns={report['turns']} "
                  f"pid={report['worker_pid']} {report['error'] or ''}".rstrip(), flush=True)
    results.sort(key=lambda row: row["game_id"].casefold())
    report = {
        "profile": "wild_js13k", "fps": FPS, "cadence": CADENCE, "episode_frames": args.frames,
        "results": results, "failures": sum(not row["ok"] for row in results),
    }
    if args.export_vlm_corpus:
        try:
            report["corpus"] = export_multimodal_compile_corpus(
                captures, args.export_vlm_corpus, limit=args.corpus_limit, workers=args.workers,
            )
        except Exception as exc:
            report["corpus_error"] = f"{type(exc).__name__}: {exc}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = args.out.with_name(f"{args.out.name}.{os.getpid()}.tmp")
    stage.write_text(report_json_dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    stage.replace(args.out)
    corpus_incomplete = "corpus" in report and not report["corpus"]["target_met"]
    return int(bool(report["failures"] or report.get("corpus_error") or corpus_incomplete))


if __name__ == "__main__":
    raise SystemExit(main())
