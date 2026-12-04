"""One preregistered paired G1-G4 synthetic CPU timing run.

Each of 2 modes x 2 original synthetic images contains 270 paired observations:
10 explicitly cache-cold and 260 warm. All 1080 rows / 2160 branch measurements
are retained. These boundaries exclude SDK delivery and all model execution.
"""
from __future__ import annotations

import argparse
import ast
import copy
import io
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import PIL
from PIL import Image

from benchmark_full_perception import frozen_boxes, sample_obs, LEGACY_SHA
from performance_gate import SCHEMA, MODES, BOXES, BRANCHES, STAGES, BUDGETS, evaluate, require, sha

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/"tests"))
from runtime_loader import cleanup, load_notebook, new_agent


def perception(ns, wrapper, obs, *, cycles):
    """Time actual candidate helper bodies; do not dispatch generated proposals."""
    clock = time.perf_counter_ns
    points = [clock()]
    constructed = wrapper._needs_menu_scene(obs)
    distance = None
    if constructed:
        scene = ns["Scene"](obs.image)
        distance = scene.distance(wrapper.last_scene) if wrapper.last_scene is not None else None
        wrapper.static_steps = wrapper.static_steps+1 if distance is not None and distance < ns["STATIC_DISTANCE"] else 0
        wrapper.last_scene = scene
        wrapper._menu_state(obs, scene)
    else:
        wrapper.on_menu = False
    points.append(clock())
    agent = wrapper.gemma
    frame = Image.open(io.BytesIO(obs.image)).convert("RGB")
    small, delta, motion, active = ns["_small_motion"](agent, obs, frame)
    # Production writes this after attribution of the previous interval. This
    # fixture has no dispatched action/run_entry, so there is nothing to attribute.
    agent.prev_small = small
    screen_key = ns["_screen_key"](small)
    points.append(clock())
    agent._update_crop(frame, obs.info["width"], obs.info["height"])
    agent.ctl_vnow = ns["ctl_view"](frame, agent.fbox)
    agent.ctl_track.update(agent.ctl_vnow, obs.elapsed_s, None, scene_change=delta > ns["BIG_CHANGE"])
    points.append(clock())
    agent._be_observe(obs, frame)
    points.append(clock())
    state = ns["CtlState"](agent.ctl_vnow, agent.ctl_track.prev, {}, obs.elapsed_s, obs.frame//4, "", agent.ctl_track)
    commands = []
    if cycles:
        commands.append(state.pair_interact_cycle(sources=((150,250),), targets=((650,450),), end_btn=(900,900), use_drag=False))
        commands.append(state.work_and_shop_cycle("tap ArrowRight", shop_buttons=((800,100),), work_burst=3))
    points.append(clock())
    stages = {s: points[i+1]-points[i] for i, s in enumerate(STAGES)}
    return dict(total_ns=points[-1]-points[0], stage_ns=stages, stage_boundaries_ns=points,
                eyes_r4_ns=stages["evidence_ui"]+stages["state_and_cycles"], scene_constructed=bool(constructed),
                crop=agent.fbox, ui_cache_hit=bool(ns.get("_be_ui_cache_last_hit")),
                ui_candidate_count=len(agent._be_host.buttons), tracker_objects=len(agent.ctl_track.tracks),
                frame_hash_cache_slots=len(ns["_be_frame_hash_cache"]), commands=commands,
                screen_key=screen_key, scene_distance=distance, motion=motion, active=active)


def make_registration(notebook, legacy):
    body = notebook.read_bytes()
    nb = json.loads(body)
    tree = ast.parse("".join(nb["cells"][13]["source"]))
    crop = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "CROP" for t in n.targets)]
    require(len(crop) == 1 and type(crop[0]) is bool, "actual production CROP binding")
    boxes, make_boxes_sha = frozen_boxes(legacy)
    require(tuple(boxes) == BOXES, "original box order")
    images = {}
    for name, data in boxes.items():
        buf = io.BytesIO()
        data["image"].save(buf, format="JPEG", quality=85)
        images[name] = dict(image=data["image"], raw=buf.getvalue())
    reg = dict(schema=SCHEMA, scope="G1-G4 supplemental synthetic CPU boundaries; no production/B release verdict",
               candidate_sha256=sha(body), benchmark_sha256=sha(Path(__file__).read_bytes()),
               gate_sha256=sha((HERE/"performance_gate.py").read_bytes()),
               fixture_helper_sha256=sha((HERE/"benchmark_full_perception.py").read_bytes()),
               loader_sha256=sha((HERE/"tests/runtime_loader.py").read_bytes()),
               legacy_verifier_sha256=LEGACY_SHA, make_boxes_function_sha256=make_boxes_sha,
               seed=7, modes=list(MODES), boxes=list(BOXES), branch_order=list(BRANCHES),
               iterations_per_case=270, cold_per_case=10, warm_per_case=260,
               sample_ids=list(range(270)), temperature_order=["cold"]*10+["warm"]*260,
               p95_definition="sorted[int(0.95*n)-1]", budgets=BUDGETS,
               state_lifecycle="8 preparation frames 0..28 then 270 consecutive observations frames32..1108; independent state for every mode/box/branch",
               cold_definition="clear only UI and immutable-frame-hash caches before each of the first10 measured calls; process, model and initial imports excluded",
               opening_scene="opening established in preparation; ctl disabled and explicit generic menu hint keeps actual _needs_menu_scene true throughout",
               gameplay_scene_skipped="opening established in preparation; actual mounted controller enabled; actual guard skips Scene and clears on_menu",
               scene_timing_note="gameplay Scene construction count is zero; recorded scene stage still includes guard/branch clock overhead",
               crop_enabled=crop[0], audit_flag_enabled=True, audit_sink="os.devnull from hermetic runtime loader",
               measured_stages=["actual Agent._needs_menu_scene; conditional Scene/distance/_menu_state",
                                "RGB JPEG decode; actual _small_motion and _screen_key; prev_small update",
                                "actual _update_crop, ctl_view, CtlTracker.update",
                                "actual _be_observe with UI extraction/cache, hashes and EvidenceLedger",
                                "actual CtlState construction; optional pair/shop proposal helpers"],
               limitations=["same static synthetic JPEG object reused, so object cache and motion reuse are exercised in their favorable identity-hit case",
                            "low-contrast UI fallback, dynamic frames, hash conflicts and approximation behavior have separate functional tests, not timing claims here",
                            "component pipeline calls real production methods but does not run complete Agent.step scheduling",
                            "sampling/reduce/draft change some pixels; historical comparison is not bitwise equivalent"],
               excluded=["Actor/Coach/models/GPU/network", "Compiler/_send/SDK delivery", "Controller.call sandbox",
                         "production startup/Cell20", "official59-grid fixture", "frozen68 admitted snapshots"],
               protocol_stub=True, release_evidence_eligible=False,
               historical_full_boundary_budget_ms=2.0,
               images={name:dict(size=list(x["image"].size), rgb_sha256=sha(np.asarray(x["image"]).tobytes()),
                                 jpeg_sha256=sha(x["raw"])) for name, x in images.items()})
    return body, reg, images


def fail_999_negative(reg, rows):
    poisoned = copy.deepcopy(rows)
    for row in poisoned:
        if row["temperature"] != "warm":
            continue
        for value in row["branches"].values():
            value["stage_ns"]["evidence_ui"] = 999_000_000
            start = value["stage_boundaries_ns"][0]
            boundaries = [start]
            for stage in STAGES:
                boundaries.append(boundaries[-1]+value["stage_ns"][stage])
            value["stage_boundaries_ns"] = boundaries
            value["total_ns"] = boundaries[-1]-boundaries[0]
            value["eyes_r4_ns"] = value["stage_ns"]["evidence_ui"]+value["stage_ns"]["state_and_cycles"]
    result = evaluate(reg, poisoned)
    failed = [c for c in result["checks"] if not c["passed"]]
    require(result["decision"] == "FAIL_SCOPED" and any(c["metric"] == "eyes_r4" for c in failed)
            and any(c["metric"] == "full" for c in failed), "999ms poisoned performance evidence must fail")
    return dict(passed=True, decision=result["decision"], injected_stage="evidence_ui", injected_ms=999,
                placement="every warm sample, both modes/boxes/branches", failed_checks=failed,
                scope="same performance_gate.evaluate as the actual report; all arithmetic kept internally consistent")


def run(notebook, legacy, out):
    out.mkdir(parents=True, exist_ok=False)
    body, registered, images = make_registration(notebook, legacy)
    pinned = out/"entry-under-test.ipynb"
    pinned.write_bytes(body)
    registration_bytes = (json.dumps(registered, indent=2)+"\n").encode()
    (out/"registration.json").write_bytes(registration_bytes)
    # All images, source identities, modes, budgets and IDs are fixed on disk
    # before candidate import, preparation or timing starts.
    print(json.dumps(dict(stage="registered", candidate_sha256=registered["candidate_sha256"],
                          registration_sha256=sha(registration_bytes))), flush=True)
    started = time.time()
    results, contexts = [], []
    try:
        for mode in MODES:
            for box, data in images.items():
                branches = []
                for label in BRANCHES:
                    ns = load_notebook(pinned)
                    ns["CROP"] = registered["crop_enabled"]
                    wrapper, info = new_agent(ns, start=0)
                    info.update(width=data["image"].width, height=data["image"].height)
                    contexts.append(ns)
                    if mode == "opening_scene":
                        wrapper.gemma.ctl.on = False
                        wrapper.gemma.notes = "SCREEN: main menu; click the start button"
                        require(ns["coach_reads_menu"](wrapper.gemma.notes), "opening hint must activate real menu detector")
                    for frame in range(0, 29, 4):
                        perception(ns, wrapper, sample_obs(data["raw"], frame, info), cycles=False)
                    require(wrapper.opening is not None, "preparation must establish real opening")
                    branches.append((label, ns, wrapper, info))
                for i in range(270):
                    row = dict(mode=mode, box=box, sample_id=i, temperature="cold" if i < 10 else "warm",
                               frame=32+4*i, branches={})
                    for label, ns, wrapper, info in branches:
                        if i < 10:
                            ns["be_production_ui_cache_clear"]()
                            ns["be_frame_hash_cache_clear"]()
                        value = perception(ns, wrapper, sample_obs(data["raw"], row["frame"], info),
                                           cycles=label == "with_cycle_calls")
                        require(value["scene_constructed"] is (mode == "opening_scene"), "real Scene guard mode drift")
                        row["branches"][label] = value
                    results.append(row)
                    if i in (89, 179, 269):
                        print(json.dumps(dict(stage="progress", mode=mode, box=box, completed=i+1, total=270)), flush=True)
                for _, ns, _, _ in branches:
                    cleanup(ns)
                    contexts.remove(ns)
        raw_bytes = (json.dumps(results, indent=2)+"\n").encode()
        (out/"raw_samples.json").write_bytes(raw_bytes)
        report = evaluate(registered, results)
        report.update(registration_sha256=sha(registration_bytes), raw_samples_sha256=sha(raw_bytes),
                      environment=dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                                       numpy=np.__version__, pillow=PIL.__version__),
                      started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
                      wall_seconds=time.time()-started)
        (out/"report.json").write_text(json.dumps(report, indent=2)+"\n")
        negative = fail_999_negative(registered, results)
        (out/"negative-999ms.json").write_text(json.dumps(negative, indent=2)+"\n")
        print(json.dumps(dict(stage="complete", decision=report["decision"], sample_count=len(results),
                              paired_branch_timings=2*len(results), failed_checks=[c for c in report["checks"] if not c["passed"]],
                              negative_999ms_passed=negative["passed"])), flush=True)
        return report
    finally:
        if not (out/"raw_samples.json").exists():
            (out/"raw_samples.json").write_text(json.dumps(results, indent=2)+"\n")
        for ns in contexts:
            cleanup(ns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--legacy-verifier", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.notebook, args.legacy_verifier, args.out)
    raise SystemExit(report["decision"] != "PASS_SCOPED")
