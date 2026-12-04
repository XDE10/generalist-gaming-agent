"""Supplemental timing with corrected perception boundaries, NOT the frozen gate.

Reuses verify_r4.py's exact two synthetic images/seed and 270=10+260 schedule.
Both branches execute real candidate Scene, image decoding, crop, ctl_view,
CtlTracker, UI cache/hashes, EvidenceLedger and CtlState. The second branch also
calls the real pair/shop proposal helpers. No proposals are dispatched, no
receipts are invented, and no Actor, Coach, browser, model or GPU runs.

This deliberately expands the legacy timed region and uses consecutive state
updates after eight preparation observations. Results cannot substitute for the
original fixture, the official 59-grid runner, or the 68 admitted snapshots.
"""
from __future__ import annotations
import argparse
import ast
import contextlib
import hashlib
import io
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tests"))
from runtime_loader import Observation, cleanup, load_notebook, new_agent

LEGACY_SHA = "d252c6374beeab7ebd5e0dfce42f45a807f248e5f37873e572871893587c8198"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def frozen_boxes(path):
    body = path.read_bytes()
    if digest(body) != LEGACY_SHA:
        raise ValueError("legacy verifier identity mismatch")
    source = body.decode()
    tree = ast.parse(source)
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_boxes"]
    if len(defs) != 1:
        raise ValueError("expected one original make_boxes function")
    ns = dict(Image=Image, ImageDraw=ImageDraw, RNG=np.random.default_rng(7), np=np)
    exec(compile(ast.Module(body=defs, type_ignores=[]), "frozen_make_boxes", "exec"), ns)
    return ns["make_boxes"](), digest(ast.get_source_segment(source, defs[0]).encode())


def sample_obs(raw, frame, info):
    return Observation(frame=frame, image=raw, info=info, elapsed_s=frame/20,
                       last_action=dict(tool="skip",ok=True,frame=frame,received_frame=frame-1,dropped=[]),
                       frames=tuple((f/20,raw) for f in range(max(0,frame-3),frame+1)),
                       history=(), program_left_s=0., program=(), held=dict(keys=[],buttons=[]))


def perception(ns, wrapper, obs, previous, *, cycles):
    """Actual candidate methods, explicit measured boundary, no Action execution."""
    clock = time.perf_counter_ns
    points = [clock()]
    scene = ns["Scene"](obs.image)
    distance = scene.distance(previous["scene"]) if previous["scene"] is not None else None
    previous["scene"] = scene
    points.append(clock())
    frame = Image.open(io.BytesIO(obs.image)).convert("RGB")
    small = ns["_small"](frame)
    old = previous["small"]
    delta = 1. if old is None else float(np.abs(small-old).mean())
    previous["small"] = small
    recent = obs.frames
    motion = float(np.abs(ns["_small"](Image.open(io.BytesIO(recent[-1][1]))) -
                          ns["_small"](Image.open(io.BytesIO(recent[0][1])))).mean())
    screen_key = ns["_screen_key"](small)
    points.append(clock())
    agent = wrapper.gemma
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
    names = ("scene", "decode_motion_small", "crop_view_tracker", "evidence_ui", "state_and_cycles")
    return dict(total_ns=points[-1]-points[0], stage_ns={k:points[i+1]-points[i] for i,k in enumerate(names)},
                stage_boundaries_ns=points, crop=agent.fbox, ui_cache_hit=bool(ns.get("_be_ui_cache_last_hit")),
                ui_candidate_count=len(agent._be_host.buttons), tracker_objects=len(agent.ctl_track.tracks),
                commands=commands, screen_key=screen_key, scene_distance=distance, motion=motion)


def stats(values):
    ordered=sorted(values)
    mid=len(ordered)//2
    p50=ordered[mid] if len(ordered)%2 else (ordered[mid-1]+ordered[mid])/2
    return dict(samples=len(ordered),p50_ms=p50/1e6,p95_ms=ordered[max(0,int(.95*len(ordered))-1)]/1e6,max_ms=ordered[-1]/1e6)


def run(notebook, legacy, out):
    out.mkdir(parents=True,exist_ok=False)
    body=notebook.read_bytes()
    pinned=out/"entry-under-test.ipynb"
    pinned.write_bytes(body)
    candidate_sha=digest(body)
    nb=json.loads(body)
    tree=ast.parse("".join(nb["cells"][13]["source"]))
    crop_values=[ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                 and any(isinstance(t,ast.Name) and t.id=="CROP" for t in n.targets)]
    if len(crop_values)!=1 or type(crop_values[0]) is not bool:
        raise ValueError("cannot identify candidate's actual CROP default")
    boxes,make_boxes_sha=frozen_boxes(legacy)
    images={}
    for name,data in boxes.items():
        buf=io.BytesIO();data["image"].save(buf,format="JPEG",quality=85)
        images[name]=dict(image=data["image"],raw=buf.getvalue())
    registered=dict(scope="supplemental corrected-boundary benchmark; never original frozen release gate evidence",
        candidate_sha256=candidate_sha,legacy_verifier_sha256=LEGACY_SHA,make_boxes_function_sha256=make_boxes_sha,
        benchmark_sha256=digest(Path(__file__).read_bytes()),loader_sha256=digest((HERE/"tests/runtime_loader.py").read_bytes()),
        seed=7,iterations_per_box=270,cold_per_box=10,warm_per_box=260,
        sample_ids=list(range(270)),temperature_order=["cold"]*10+["warm"]*260,
        branch_order=["without_cycle_calls","with_cycle_calls"],
        state_lifecycle="eight real perception warmups at frames 0..28, then 270 consecutive frames 32..1108 per box and independent branch",
        cold_definition="explicit UI-cache clear before each branch's first ten measured calls; process/model load is excluded",
        crop_enabled=crop_values[0],audit_flag_enabled=True,audit_sink="os.devnull supplied by hermetic loader",
        measured_stages=["outer Scene and distance","JPEG decode and three _small calls/motion/screen key",
                         "actual _update_crop+ctl_view+CtlTracker.update","actual _be_observe including UI hash/cache and EvidenceLedger",
                         "actual CtlState construction; optional actual pair/shop proposal helpers"],
        excluded=["model/Coach/Actor","menu state machine","Compiler/_send/SDK action delivery","Controller.call sandbox",
                  "Cell6/8 setup and Cell20 serving/offline gate","official 59-grid game fixture","68 development frames"],
        no_real_assets=True,protocol_stub=True,release_evidence_eligible=False,
        images={name:dict(size=list(x["image"].size),rgb_sha256=digest(np.asarray(x["image"]).tobytes()),jpeg_sha256=digest(x["raw"])) for name,x in images.items()})
    registration_text=json.dumps(registered,indent=2)+"\n"
    (out/"registration.json").write_text(registration_text)
    # Registration is persisted before loading/timing the candidate.
    print(json.dumps(dict(stage="registered",candidate_sha256=candidate_sha,registration_sha256=digest(registration_text.encode()))),flush=True)
    start=time.time();results=[];contexts=[]
    try:
        for name,data in images.items():
            branches=[]
            for cycles in (False,True):
                ns=load_notebook(pinned)
                ns["CROP"]=crop_values[0]  # restore production default overridden by the behavior fixture
                wrapper,info=new_agent(ns,start=0)
                info.update(width=data["image"].width,height=data["image"].height)
                previous=dict(scene=None,small=None)
                contexts.append(ns)
                for f in range(0,29,4):
                    perception(ns,wrapper,sample_obs(data["raw"],f,info),previous,cycles=False)
                branches.append((ns,wrapper,info,previous,cycles))
            for i in range(270):
                row=dict(box=name,sample_id=i,temperature="cold" if i<10 else "warm",frame=32+4*i,branches={})
                for ns,wrapper,info,previous,cycles in branches:
                    if i<10:ns["be_production_ui_cache_clear"]()
                    label="with_cycle_calls" if cycles else "without_cycle_calls"
                    row["branches"][label]=perception(ns,wrapper,sample_obs(data["raw"],row["frame"],info),previous,cycles=cycles)
                results.append(row)
                if i in (89,179,269):
                    print(json.dumps(dict(stage="progress",box=name,completed=i+1,total=270)),flush=True)
            for ns,*_ in branches:
                cleanup(ns);contexts.remove(ns)
        report=dict(registration_sha256=digest(registration_text.encode()),candidate_sha256=candidate_sha,
                    scope=registered["scope"],release_evidence_eligible=False,protocol_stub=True,
                    sample_count=len(results),environment=dict(python=sys.version,executable=sys.executable,
                    platform=platform.platform(),numpy=np.__version__,pillow=PIL.__version__),
                    started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime(start)),wall_seconds=time.time()-start,profiles={})
        for name in images:
            rows=[x for x in results if x["box"]==name]
            report["profiles"][name]={}
            for temp in ("cold","warm"):
                group=[x for x in rows if x["temperature"]==temp]
                for label in ("without_cycle_calls","with_cycle_calls"):
                    report["profiles"][name][label+"_"+temp]=stats([x["branches"][label]["total_ns"] for x in group])
                if temp=="warm":
                    report["profiles"][name]["warm_stage_p95_ms"]={label:{stage:stats([x["branches"][label]["stage_ns"][stage] for x in group])["p95_ms"]
                        for stage in ("scene","decode_motion_small","crop_view_tracker","evidence_ui","state_and_cycles")}
                        for label in ("without_cycle_calls","with_cycle_calls")}
            report["profiles"][name]["supplemental_under_2ms"] = report["profiles"][name]["with_cycle_calls_warm"]["p95_ms"]<2.0
        report["formal_gate_decision"]="UNVERIFIED: corrected timing boundary and synthetic protocol fixture cannot substitute for frozen acceptance evidence"
        (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report,indent=2),flush=True)
    finally:
        (out/"raw_samples.json").write_text(json.dumps(results,indent=2)+"\n")
        for ns in contexts:cleanup(ns)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("notebook",type=Path)
    p.add_argument("--legacy-verifier",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.notebook,a.legacy_verifier,a.out)
