"""Drive one compiler Agent through sequential offline HTML5 canvas games."""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import time
from array import array
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FPS = 20
CADENCE = 4
LATENCY_LIMIT_MS = 130.0
RSS_LIMIT_MB = 96.0
PROBE_KEY = "z"
PROBE_LABEL = "soak_previous_episode"

GAME_HTML = """<!doctype html><meta charset="utf-8">
<body style="margin:0"><canvas></canvas></body>"""

INSTALL_GAME = """({ width, height, ordinal, start, left, right }) => {
    const canvas = document.querySelector('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    let frame = 0, score = 0, x = width * .38, playing = false;
    const held = new Set();
    let pointer = null;

    function input(tool, params) {
        const transient = new Set();
        if (tool === 'key_down') held.add(params.key);
        if (tool === 'key_up') held.delete(params.key);
        if (tool === 'wait' && params.release_inputs) held.clear();
        if (tool === 'press_key') transient.add(params.key);
        if (tool === 'hold_keys') params.keys.forEach(key => transient.add(key));
        if (tool === 'sequence') {
            const segment = params.steps[0];
            held.clear();
            (segment.keys || []).forEach(key => transient.add(key));
            if (segment.x !== undefined) pointer = [segment.x, segment.y];
        }
        if (params.x !== undefined) pointer = [params.x, params.y];
        if (held.has(start) || transient.has(start) || tool === 'click') playing = true;
        for (let subframe = 0; subframe < 4; subframe++) {
            frame++;
            if (frame >= 20) playing = true;
            if (playing) {
                if (held.has(left) || transient.has(left)) x -= 3;
                if (held.has(right) || transient.has(right)) x += 3;
                x = Math.max(8, Math.min(width - 8, x));
                if (Math.abs(x - (20 + (frame * 3) % (width - 40))) < 12) score++;
            }
        }
    }

    window.soakFrame = action => {
        if (action) input(action.tool, action.params);
        ctx.fillStyle = `hsl(${(ordinal * 29) % 360} 35% 15%)`;
        ctx.fillRect(0, 0, width, height);
        ctx.font = 'bold 15px sans-serif';
        if (!playing) {
            ctx.fillStyle = '#bbcafa';
            ctx.fillRect(width * .32, height * .4, width * .36, height * .2);
            ctx.fillStyle = '#151c29';
            ctx.textAlign = 'center';
            ctx.fillText('PLAY', width / 2, height * .53);
        } else {
            ctx.fillStyle = '#72e6d3';
            ctx.fillRect(x - 7, height * .75, 14, 14);
            ctx.fillStyle = '#fa8569';
            for (let i = 1; i <= 4; i++) {
                const pace = (i + ordinal) % 4 + 1;
                const px = (i * 53 + frame * pace) % (width - 14);
                const py = (i * 29 + frame * pace) % (height - 14);
                ctx.fillRect(px, py, 10 + i, 10 + i);
            }
            ctx.textAlign = 'left';
            ctx.fillStyle = '#ffdc81';
            ctx.fillText(String(score), 8, 18);
        }
        return { jpeg: canvas.toDataURL('image/jpeg', .76).split(',')[1],
                 frame, score, held: { keys: [...held], buttons: [], pointer } };
    };
}"""


def _seed_previous_game(agent, frame):
    """Make reset checks exercise populated state even in the shortest soak."""
    from src.game_compiler.contracts import TargetHandle
    from src.game_compiler.policy_engine import PolicySpec
    from src.neural_virtual_mod import TrackedEntity

    compiler = agent._compiler
    agent.bootstrap.tried_keys.add(PROBE_KEY)
    agent.game_memory.verified_controls["move_left"] = {
        "key": PROBE_KEY, "verified_frame": frame, "confidence": .9, "provenance": PROBE_LABEL,
    }
    policy = PolicySpec("ggc_policy_v2", 80, "unknown", {}, (), {})
    compiler._active_policy = policy
    compiler._policy_generation = (agent.ledger.episode_epoch, 1)
    compiler._vlm_policy_cache[PROBE_LABEL] = policy
    compiler._vlm_role_cache[PROBE_LABEL] = {}
    if compiler._coach is not None and compiler._last_stamp is not None:
        compiler._coach.record_hypothesis("Unverified lifecycle sentinel", compiler._last_stamp,
                                         document_epoch=agent.ledger.epoch, request_id=PROBE_LABEL)
    if compiler._program is not None and compiler._last_stamp is not None:
        from src.game_compiler.program_ir import validate_program_spec

        spec, errors = validate_program_spec({
            "schema_version": "ggc_program_v1", "ttl_frames": 120, "max_wall_s": 10.,
            "initial_state": "observe", "registers": {},
            "states": {"observe": [{"when": True, "intent": {"kind": "release"}}]},
        })
        if errors or not compiler._program.install(spec, compiler._last_stamp, compiler._last_stamp,
                                                   agent.ledger.epoch, PROBE_LABEL):
            raise RuntimeError("Could not seed program lifecycle sentinel")
    compiler.builder._entity_targets = (TargetHandle(
        PROBE_LABEL, "entity", PROBE_LABEL, .4, .4, .1, .1, .9, frame + 80,
        episode_epoch=agent.ledger.episode_epoch, source_frame=frame,
    ),)
    agent.mod._tracks[-1] = TrackedEntity(-1, .4, .4, 0, 0, .1, .1, .01, (20, 40, 80))
    agent._orchestrator.note_policy_install(30.0)


def _boundary_checks(agent, parts, action, game_index, game_id):
    ledger, bootstrap, orchestrator, compiler, mod = parts
    current = (agent.ledger, agent.bootstrap, agent._orchestrator, agent._compiler, agent.mod)
    stamp = compiler._last_stamp
    view = compiler.progress._prev_view
    policy = orchestrator.coverage_snapshot()
    keys = [action.params.get("key"), *action.params.get("keys", ())]
    for segment in action.params.get("steps", ()):
        keys.extend(segment.get("keys", ()))
    return {
        "same_components": all(old is new for old, new in zip(parts, current)),
        "episode_epoch": ledger.episode_epoch == game_index,
        "action_ledger": (
            ledger.epoch == 0 and ledger.pending_source_frame == 0 and ledger.receipt_hits == 0
            and set(ledger._pre_by_frame) == set(ledger._post_by_frame) == {(0, 0)}
            and not ledger.pre_input(0).keys and not ledger.pre_input(0).buttons
        ),
        "ui_bootstrap": (
            bootstrap.active and bootstrap.reentry_count == 0 and PROBE_KEY not in bootstrap.tried_keys
            and all(event["frame"] == 0 for event in bootstrap.handoff_trace)
        ),
        "competition_orchestrator": (
            orchestrator._guard._game_id == game_id and orchestrator._guard._completed_games == game_index - 1
            and policy["policy_installs"] == policy["covered_s"] == policy["exploit_refresh_count"] == 0
            and policy["policy_valid_until_s"] is None
        ),
        "compiler_controller": (
            compiler._game_memory.game_epoch == game_index - 1
            and not compiler.macro.active and compiler._active_policy is None and compiler._vlm_policy is None
            and not compiler._vlm_policy_cache and not compiler._vlm_role_cache and not compiler._grid_edges
            and not compiler._game_memory.verified_controls and not compiler.progress.recent()
            and (stamp is None or (stamp.episode_epoch, stamp.frame) == (game_index, 0))
            and (view is None or (view.stamp.episode_epoch == game_index and not view.targets))
            and not compiler.builder._entity_targets and PROBE_KEY not in keys
        ),
        "neural_virtual_mod": (
            not mod._tracks and not mod._suspected_hazard_prototypes
            and len(mod._thumb_history) == 1 and [entry.frame_idx for entry in mod._forensic_ring] == [0]
        ),
        "r18_state": (
            (compiler._program is None or not compiler._program.active)
            and compiler._program_release is None
            and (compiler._coach is None or compiler._coach.stats()["retained_entries"] == 0)
            and (compiler._events is None or (
                compiler._events.stats()["retained_frames"] <= 1
                and compiler._events.stats()["retained_events"] == 0
                and compiler._events.stats()["pending_receipts"] == 0))
            and compiler._control_metrics.stats()["receipt_confirmed_model_frames"] == 0
        ),
    }


def _has_stale_authority(agent):
    compiler = agent._compiler
    epoch = agent.ledger.episode_epoch
    view = compiler.progress._prev_view
    availability = agent._orchestrator._availability
    controls = agent.game_memory.verified_controls.values()
    return (
        compiler._vlm_policy is not None and compiler._vlm_policy.stamp.episode_epoch != epoch
        or compiler._policy_generation is not None and compiler._policy_generation[0] != epoch
        or availability is not None and availability.source.episode_epoch != epoch
        or view is not None and view.stamp.episode_epoch != epoch
        or any(target.episode_epoch != epoch for target in compiler.builder._entity_targets)
        or PROBE_LABEL in compiler._vlm_policy_cache or PROBE_LABEL in compiler._vlm_role_cache
        or any(control.get("provenance") == PROBE_LABEL for control in controls)
    )


def _cache_probes(agent):
    from src.game_compiler.controller import _LAYOUT_CACHE_SIZE, _MAX_GRID_EDGES, _MAX_VERIFIED_CONTROLS

    ledger, mod, compiler = agent.ledger, agent.mod, agent._compiler
    bootstrap, orchestrator = agent.bootstrap, agent._orchestrator
    guard, ui = orchestrator._guard, compiler._ui_tracker
    bounded_deques = {
        "ledger_frames": ledger._frame_order, "virtual_thumbnails": mod._thumb_history,
        "virtual_forensics": mod._forensic_ring, "virtual_motion": mod._motion_history,
        "bootstrap_verify": bootstrap._verify_pictures, "bootstrap_motion": bootstrap._menu_motion,
        "compiler_completions": compiler._completions, "compiler_progress": compiler.progress._events,
        "agent_step_history": agent._step_times_ms, "agent_perception_history": agent._mod_times_ms,
        "orchestrator_boundaries": guard._boundary_reports, "orchestrator_latency": guard._game_latencies,
    }
    r18 = {}
    if compiler._events is not None:
        event = compiler._events.stats()
        r18.update({"event_frames": (event["retained_frames"], compiler._events.max_frames),
                    "event_bytes": (event["retained_bytes"], compiler._events.max_bytes),
                    "event_receipts": (event["pending_receipts"], compiler._events.max_events),
                    "event_pairs": (event["retained_events"], compiler._events.max_events)})
    if compiler._coach is not None:
        memory = compiler._coach.stats()
        r18.update({"coach_entries": (memory["retained_entries"], compiler._coach.max_entries),
                    "coach_bytes": (memory["retained_bytes"], compiler._coach.max_bytes)})
    if compiler._program is not None:
        r18["program_registers"] = (compiler._program.stats()["register_count"], 8)
    return {
        **r18,
        # Read replaced per-game containers through their owners.
        **{name: (len(values), values.maxlen) for name, values in bounded_deques.items()},
        "ledger_pre": (len(ledger._pre_by_frame), ledger.max_frames),
        "ledger_post": (len(ledger._post_by_frame), ledger.max_frames),
        "virtual_tracks": (len(mod._tracks), mod.max_entities),
        "compiler_policy_cache": (len(compiler._vlm_policy_cache), _LAYOUT_CACHE_SIZE),
        "compiler_role_cache": (len(compiler._vlm_role_cache), _LAYOUT_CACHE_SIZE),
        "compiler_grid_edges": (sum(map(len, compiler._grid_edges.values())), _MAX_GRID_EDGES),
        "compiler_ui_cache": (len(ui._tried), ui._max_tried),
        "compiler_verified_controls": (len(agent.game_memory.verified_controls), _MAX_VERIFIED_CONTROLS),
        "compiler_cost_history": (len(compiler.worker._cost_by_episode), 64),
        "orchestrator_compile_records": (len(orchestrator._compile_records), 65),
    }


def run_soak(games: int, steps_per_game: int, *, browser_executable: str | None = None,
             rss_limit_mb: float = RSS_LIMIT_MB) -> dict:
    report = {
        "schema_version": "wave18_single_agent_soak_v1", "games": games, "steps_per_game": steps_per_game,
        "virtual_seconds_per_game": steps_per_game * CADENCE / FPS, "api_version": None,
        "agent_instances": 0, "steps_completed": 0, "terminal_actions": 0, "valid_actions": 0,
        "clean_game_boundaries": 0, "cross_game_state_leaks": 0, "agent_errors": 0,
        "cache_high_water": {}, "cache_limits": {}, "episodes": [], "violations": [],
        "latency_limit_ms": LATENCY_LIMIT_MS, "rss_limit_mb": rss_limit_mb,
        "latency_unit": "ChimeraAgent.step wall time", "rss_scope": "agent process, sampled at episode end",
    }
    latencies = array("d")
    violations, episodes = report["violations"], report["episodes"]
    cache_violations = set()
    location = "startup"
    try:
        from gga.protocol import API_VERSION, Action, Observation, tools, validate
        from playwright.sync_api import sync_playwright
        from src.chimera_agent import ChimeraAgent
        from src.game_compiler.promotion_gate import nearest_rank
        from src.game_compiler.runtime_guard import _process_rss_mb
        from src.game_forge.runner import _find_local_chrome

        report["api_version"] = API_VERSION
        if API_VERSION != "1.3":
            raise RuntimeError(f"Expected GGA API 1.3, found {API_VERSION}")
        with ExitStack() as stack:
            playwright = stack.enter_context(sync_playwright())
            browser = playwright.chromium.launch(
                executable_path=browser_executable or _find_local_chrome(), timeout=15000,
                args=["--disable-background-networking"],
            )
            stack.callback(browser.close)
            context = browser.new_context(offline=True, service_workers="block")
            stack.callback(context.close)
            page = context.new_page()
            page.set_default_timeout(10000)
            agent = ChimeraAgent(mode="compiler", enable_orchestrator=True, enable_ocr=False,
                                 capture_hud=True, vlm_subprocess=False)
            stack.callback(agent.close)
            report["agent_instances"] = 1
            report["browser_version"] = browser.version
            parts = agent.ledger, agent.bootstrap, agent._orchestrator, agent._compiler, agent.mod
            for index in range(1, games + 1):
                location = f"game {index} setup"
                game_id = f"synthetic-{index:02d}"
                width, height = 288 + index % 3 * 16, 176 + index % 2 * 16
                start, left, right = (("Enter", "a", "d") if index % 2 else ("Space", "ArrowLeft", "ArrowRight"))
                controls = f"Press {start} or click PLAY to start. {left} and {right} move left and right."
                page.goto("about:blank")
                page.set_content(GAME_HTML)
                page.evaluate(INSTALL_GAME, {"width": width, "height": height, "ordinal": index,
                                             "start": start, "left": left, "right": right})
                game_tools = tools(width, height)
                action = None
                episode = {
                    "game_index": index, "game_id": game_id, "valid_actions": 0, "clean_boundary": False,
                    "boundary_checks": {}, "rss_mb": None, "stale_state_frame": None,
                }
                episodes.append(episode)
                for step in range(steps_per_game + 1):
                    terminal = step == steps_per_game
                    frame = step * CADENCE
                    location = f"game {index} frame {frame}"
                    picture = page.evaluate("action => window.soakFrame(action)", action)
                    if picture["frame"] != frame:
                        raise RuntimeError(f"Browser clock {picture['frame']} disagrees with frame {frame}")
                    jpeg = base64.b64decode(picture["jpeg"], validate=True)
                    elapsed = frame / FPS
                    receipt = {} if action is None else {
                        "tool": action["tool"], "ok": True, "frame": frame,
                        "received_frame": frame - CADENCE, "run_frame": frame,
                    }
                    obs = Observation(
                        image=jpeg, frame=frame, elapsed_s=elapsed, held=picture["held"], last_action=receipt,
                        frames=[(elapsed, jpeg)] if not terminal else [],
                        info={"width": width, "height": height, "grid_frames": CADENCE, "fps": FPS,
                              "remaining_s": (steps_per_game - step) * CADENCE / FPS,
                              "controls": controls, "game_id": game_id, "score": picture["score"]},
                    )
                    try:
                        began = time.perf_counter()
                        chosen = agent.step(obs, game_tools)
                        latencies.append((time.perf_counter() - began) * 1000)
                        if not isinstance(chosen, Action):
                            raise ValueError("did not return an official Action")
                        if validate(chosen.tool, chosen.params, width, height) != chosen.params:
                            raise ValueError("returned an invalid official Action")
                        if "validated_fallback" in chosen.meta:
                            raise ValueError(f"used schema fallback: {chosen.meta['validated_fallback']}")
                    except Exception:
                        report["agent_errors"] += 1
                        raise
                    action = {"tool": chosen.tool, "params": chosen.params}
                    report["terminal_actions" if terminal else "steps_completed"] += 1
                    report["valid_actions"] += 1
                    episode["valid_actions"] += 1
                    if step == 0:
                        checks = _boundary_checks(agent, parts, chosen, index, game_id)
                        clean = all(checks.values())
                        episode.update(episode_epoch=agent.ledger.episode_epoch, clean_boundary=clean,
                                       boundary_checks=checks)
                        report["clean_game_boundaries" if clean else "cross_game_state_leaks"] += 1
                        if not clean:
                            failed = sorted(name for name, passed in checks.items() if not passed)
                            violations.append(f"game {index}: failed boundary checks {failed}")
                    elif episode["stale_state_frame"] is None and (
                        agent.ledger.episode_epoch != index or _has_stale_authority(agent)
                    ):
                        episode["stale_state_frame"] = frame
                        report["cross_game_state_leaks"] += int(episode["clean_boundary"])
                        violations.append(f"{location}: unexpected episode epoch or stale control/policy/target state")
                    for name, (size, limit) in _cache_probes(agent).items():
                        report["cache_high_water"][name] = max(size, report["cache_high_water"].get(name, 0))
                        report["cache_limits"][name] = limit
                        if (limit is None or size > limit) and name not in cache_violations:
                            cache_violations.add(name)
                            violations.append(f"game {index} frame {frame}: {name} {size} exceeds {limit}")
                rss_mb = _process_rss_mb()
                if rss_mb is not None and math.isfinite(rss_mb):
                    episode["rss_mb"] = rss_mb
                if index < games:
                    _seed_previous_game(agent, frame)
    except Exception as exc:
        violations.append(f"{location}: {type(exc).__name__}: {exc}")

    p95_ms = nearest_rank(latencies, .95) if latencies else None
    report["p95_ms"] = p95_ms
    if p95_ms is None or p95_ms >= LATENCY_LIMIT_MS:
        violations.append(f"p95_ms {p95_ms} must be below {LATENCY_LIMIT_MS}")
    rss = [episode["rss_mb"] for episode in episodes]
    report["rss_delta_mb"] = None
    if rss and all(value is not None and math.isfinite(value) for value in rss):
        report.update(rss_baseline_mb=rss[0], rss_peak_mb=max(rss), rss_delta_mb=max(rss) - rss[0])
        if report["rss_delta_mb"] > rss_limit_mb:
            violations.append(f"peak RSS growth {report['rss_delta_mb']:.2f} MiB exceeds {rss_limit_mb} MiB")
    else:
        violations.append("episode RSS samples are missing")
    if report["steps_completed"] != games * steps_per_game or report["terminal_actions"] != games:
        violations.append("incomplete game or step coverage")
    report["passed"] = not violations
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=32)
    parser.add_argument("--steps-per-game", type=int, default=120, help="3000 steps give 600 seconds per game")
    parser.add_argument("--browser-executable", help="Path to an installed Chromium-based browser")
    parser.add_argument("--rss-limit-mb", type=float, default=RSS_LIMIT_MB)
    parser.add_argument("--json-out", "--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.games, args.steps_per_game) < 1 or not 0 < args.rss_limit_mb < math.inf:
        parser.error("game count, steps per game, and finite RSS limit must be positive")
    report = run_soak(args.games, args.steps_per_game, browser_executable=args.browser_executable,
                      rss_limit_mb=args.rss_limit_mb)
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json_out is None:
        print(output, end="")
    else:
        args.json_out.write_text(output, encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
