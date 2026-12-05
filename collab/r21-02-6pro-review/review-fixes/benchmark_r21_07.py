"""Preregistered three-arm R21-07 CPU/M2 audit, with no model or GPU calls.

The original 0aca786d notebook, the byte-exact WIP notebook and the frozen new
notebook run the same actual production helper pipeline.  Main timings contain
no function monkeypatches.  Detector timings use a second namespace after each
main measurement, with the exact ctl_view input and an actual cache miss.
"""
from __future__ import annotations

import argparse
import platform
import ast
import inspect
import io
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import PIL
from PIL import Image, ImageDraw

from benchmark_full_perception import LEGACY_SHA, frozen_boxes, sample_obs
from benchmark_r21 import generated_raw, perception
from r21_07_performance_gate import (ARMS, BASELINE_COMMIT, BASELINE_NOTEBOOK_SHA256, BOXES, BRANCHES,
    BUDGETS, COLD, DYNAMIC_SEED, MODES, P95, SAMPLES, SCHEMA, TARGETS, WIP_DETECTOR_SHA256,
    WIP_NOTEBOOK_SHA256, evaluate, negative_controls, require, sha, validate_files, validate_registration)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tests"))
from runtime_loader import Observation, cleanup, load_notebook, new_agent

MANIFEST_SHA = "923f0c19f06cabbee94008ca159bd55a1e92442e55e5479210c14ed01924c989"
NOTEBOOK_REPO_PATH = "collab/r21-02-6pro-review/review-fixes/eyes-r4-fix/entry.ipynb"


def notebook_details(body):
    nb = json.loads(body)
    source = "".join(nb["cells"][13]["source"])
    tree = ast.parse(source)
    crops = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "CROP" for t in n.targets)]
    require(len(crops) == 1 and type(crops[0]) is bool, "unique production CROP default required")
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "be_ui_candidates"]
    require(len(functions) == 1, "unique actual detector definition required")
    fn = functions[0]
    return {"notebook_sha256": sha(body), "detector_sha256": sha(ast.get_source_segment(source, fn).encode()),
            "detector_physical_lines": fn.end_lineno - fn.lineno + 1, "crop_enabled": crops[0],
            "detector_helpers": {n.name: {"physical_lines": n.end_lineno-n.lineno+1,
                "sha256": sha(ast.get_source_segment(source, n).encode())} for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name in ("_be_grid_candidates", "_be_foreground_components")}}


def git_bytes(repo, commit, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", commit + ":" + path])


def register(args, out):
    require(re.fullmatch("[0-9a-f]{40}", args.candidate_sha) is not None, "pass exact frozen candidate SHA")
    require(subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", args.candidate_sha], text=True).strip()
            == args.candidate_sha, "candidate commit resolution")
    bodies = {"baseline": git_bytes(args.repo, BASELINE_COMMIT, NOTEBOOK_REPO_PATH),
              "wip137": args.wip.read_bytes(), "candidate": args.notebook.read_bytes()}
    require(sha(bodies["baseline"]) == BASELINE_NOTEBOOK_SHA256, "baseline bytes are not 0aca786d")
    require(sha(bodies["wip137"]) == WIP_NOTEBOOK_SHA256, "WIP notebook identity")
    candidate_path = getattr(args, "candidate_repo_path", NOTEBOOK_REPO_PATH)
    require(candidate_path in (NOTEBOOK_REPO_PATH, "collab/r21-08-g4-readiness/builds/c2/entry.ipynb"), "unregistered candidate notebook path")
    require(bodies["candidate"] == git_bytes(args.repo, args.candidate_sha, candidate_path), "candidate differs from frozen commit")
    attachment = args.wip_detector.read_bytes()
    require(sha(attachment) == WIP_DETECTOR_SHA256, "WIP detector attachment identity")
    annotations = (args.handoff.parent / "evidence/m2_visual_annotations.json").read_bytes()
    viewports = (args.handoff.parent / "evidence/admitted_pack_viewports.json").read_bytes()
    annotation_builder = args.handoff.parent / "build_visual_annotations.py"
    require(sha(annotation_builder.read_bytes()) == json.loads(annotations)["builder_sha256"], "annotation builder byte identity")
    supplemental_path = args.handoff.parent / "evidence/m2_low_contrast_grid_annotations.json"
    supplemental = supplemental_path.read_bytes()
    supplemental_builder = args.handoff.parent / "build_low_contrast_grid_annotations.py"
    require(sha(supplemental_builder.read_bytes()) == json.loads(supplemental)["builder_sha256"], "low-contrast annotation builder identity")
    source_commit_bindings = {}
    for path in (Path(__file__), HERE / "r21_07_performance_gate.py", HERE / "benchmark_r21.py",
                 HERE / "benchmark_full_perception.py", HERE / "tests/runtime_loader.py",
                 args.handoff.parent / "evidence/m2_visual_annotations.json",
                 args.handoff.parent / "evidence/admitted_pack_viewports.json", annotation_builder,
                 supplemental_path, supplemental_builder):
        relative = path.resolve().relative_to(args.repo.resolve()).as_posix()
        body = path.read_bytes()
        require(body == git_bytes(args.repo, args.candidate_sha, relative), "benchmark/evaluation source differs from frozen commit: " + relative)
        source_commit_bindings[relative] = sha(body)
    source = {arm: notebook_details(body) for arm, body in bodies.items()}
    require(ast.dump(ast.parse(attachment.decode()).body[0], include_attributes=False)
            == ast.dump(next(n for n in ast.parse("".join(json.loads(bodies["wip137"])["cells"][13]["source"])).body
                             if isinstance(n, ast.FunctionDef) and n.name == "be_ui_candidates"), include_attributes=False),
            "WIP notebook detector and attachment differ")
    boxes, box_sha = frozen_boxes(args.legacy_verifier)
    require(list(boxes) == list(BOXES) and boxes["small"]["image"].size == (320, 240), "legacy small fixture dimensions")
    boxes["worst"]["image"] = Image.fromarray(np.random.default_rng(7).integers(0, 256, (1080, 1920, 3), dtype=np.uint8))
    images = {}
    for box, spec in boxes.items():
        stream = io.BytesIO(); spec["image"].save(stream, format="JPEG", quality=85)
        images[box] = {"image": spec["image"], "raw": stream.getvalue()}
    reg = {"schema": SCHEMA, "baseline_commit": BASELINE_COMMIT, "candidate_commit": args.candidate_sha,
           "candidate_notebook_repo_path": candidate_path, "baseline_notebook_repo_path": NOTEBOOK_REPO_PATH,
           "sources": source, "wip_attachment_detector_sha256": WIP_DETECTOR_SHA256,
           "source_commit_bindings": source_commit_bindings,
           "m2_annotations_sha256": sha(annotations), "admitted_pack_viewports_sha256": sha(viewports),
           "m2_low_contrast_annotations_sha256": sha(supplemental),
           "benchmark_sha256": sha(Path(__file__).read_bytes()), "gate_sha256": sha((HERE / "r21_07_performance_gate.py").read_bytes()),
           "runtime_loader_sha256": sha((HERE / "tests/runtime_loader.py").read_bytes()),
           "perception_helper_sha256": sha((HERE / "benchmark_r21.py").read_bytes()),
           "fixture_helper_sha256": sha((HERE / "benchmark_full_perception.py").read_bytes()),
           "legacy_verifier_sha256": LEGACY_SHA, "make_boxes_function_sha256": box_sha,
           "dynamic_generator_sha256": sha(inspect.getsource(generated_raw).encode()),
           "modes": list(MODES), "boxes": list(BOXES), "branches": list(BRANCHES), "arms": list(ARMS),
           "samples_per_case": SAMPLES, "cold_per_case": COLD, "warm_per_case": SAMPLES-COLD,
           "sample_ids": list(range(SAMPLES)), "temperature_order": ["cold"]*COLD+["warm"]*(SAMPLES-COLD),
           "budgets": dict(BUDGETS), "targets": dict(TARGETS), "p95_definition": P95,
           "dynamic_seed": DYNAMIC_SEED, "dynamic_inputs": True, "input_generation_timed": False, "jpeg_quality": 85,
           "arm_order_schedule": "rotate_by_sample_id", "detector_measurement": "separate_runtime_production_cache_miss_on_actual_ctl_view",
           "uncropped_detector_measurement": True,
            "timing_contract": "neon-r21-07-wsl2-v1", "kernel": platform.release(),
           "primary_timing_instrumented": True, "protocol_stub": True, "release_evidence_eligible": False,
           "synthetic_fixture": False, "image_sizes": {"small": [320, 240], "worst": [1920, 1080]},
           "small_detector_view_note": "Original 320x240 small JPEG has a nominal uncropped 120x160 ctl_view; production crop can reduce it; both detector measurements are mandatory",
           "input_schedule": "Identical generated_raw(box,i,base_image) bytes across all arms/modes/branches; PCG64 seed 21061205+i",
           "preparation": "8 unmeasured consecutive observations frames 0..28; different opening in gameplay frames 0,4",
           "history_schedule": "Each dense 20 FPS interval carries current JPEG in all 4 records; no synthetic action receipt",
           "cold_definition": "First 10 main calls clear UI/hash/frame/tracker geometry caches without resetting temporal ledger",
           "warm_definition": "Remaining 260 consecutive main calls retain every cache/state; no retry, trim or selected run",
           "scope": "Actual CPU component helpers through CtlState; SDK models and complete Agent.step are excluded",
           "pending_after_cpu": ["New-SHA local M1 59-grid rerun", "New-SHA G4 four-game rerun"],
           "images": {box: {"rgb_sha256": sha(np.asarray(v["image"]).tobytes()), "jpeg_sha256": sha(v["raw"])}
                      for box, v in images.items()}}
    validate_registration(reg)
    frozen = out / "frozen"; frozen.mkdir()
    for arm, body in bodies.items():
        (frozen / (arm + ".ipynb")).write_bytes(body)
    (frozen / "be_ui_candidates-137.py").write_bytes(attachment)
    (frozen / "m2_visual_annotations.json").write_bytes(annotations)
    (frozen / "m2_low_contrast_grid_annotations.json").write_bytes(supplemental)
    (frozen / "admitted_pack_viewports.json").write_bytes(viewports)
    (out / "registration.json").write_text(json.dumps(reg, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "registered", "candidate_commit": args.candidate_sha,
                      "candidate_notebook_sha256": source["candidate"]["notebook_sha256"]}), flush=True)
    return reg, images


def prepare(ns, notebook, image, raw, mode):
    ns["CROP"] = notebook_details(notebook.read_bytes())["crop_enabled"]
    wrapper, info = new_agent(ns, start=0)
    info.update(width=image.width, height=image.height)
    if mode == "opening_scene":
        wrapper.gemma.ctl.on = False
        wrapper.gemma.notes = "SCREEN: main menu; click the start button"
        require(ns["coach_reads_menu"](wrapper.gemma.notes), "opening fixture must activate real menu detection")
    opening = Image.new("RGB", image.size, (4, 10, 18)); draw = ImageDraw.Draw(opening)
    w, h = image.size
    draw.rectangle((w//10, h//10, w//3, h//5), fill=(230, 35, 40))
    draw.rectangle((w//2, h//3, w*3//4, h//2), fill=(20, 210, 230))
    buffer = io.BytesIO(); opening.save(buffer, format="JPEG", quality=85)
    for frame in range(0, 29, 4):
        input_raw = buffer.getvalue() if mode == "gameplay_scene_skipped" and frame < 8 else raw
        perception(ns, wrapper, sample_obs(input_raw, frame, info), cycles=False)
    require(wrapper.opening is not None, "opening preparation failed")
    return wrapper, info


def detector_sidecar(ns, pixels, crop, row, branch, production, full_pixels):
    """Independent production namespace; no mutation of main runtime caches."""
    input_digest = sha(pixels.tobytes())
    episode = ("r21-07-cpu", row["mode"], row["box"], branch)
    start = time.perf_counter_ns()
    buttons = ns["be_production_ui_candidates"](pixels, episode=episode, crop=crop, visual_id=row["jpeg_sha256"])
    duration = time.perf_counter_ns() - start
    output_digest = sha(json.dumps(buttons, separators=(",", ":")).encode())
    production_digest = sha(json.dumps(production, separators=(",", ":")).encode())
    require(ns.get("_be_ui_cache_last_hit") is False, "sidecar UI cache hit")
    require(output_digest == production_digest, "same-source sidecar proposals differ from production")
    full_digest = sha(full_pixels.tobytes())
    start = time.perf_counter_ns()
    ns["be_production_ui_candidates"](full_pixels, episode=episode, crop=None, visual_id=(row["jpeg_sha256"], "uncropped"))
    full_duration = time.perf_counter_ns() - start
    require(ns.get("_be_ui_cache_last_hit") is False, "uncropped sidecar UI cache hit")
    return {"detector_cache_miss_ns": duration, "detector_cache_hit": False,
            "uncropped_detector_cache_miss_ns": full_duration, "uncropped_detector_cache_hit": False,
            "uncropped_detector_input_shape": list(full_pixels.shape), "uncropped_detector_input_sha256": full_digest,
            "detector_input_sha256": input_digest, "detector_input_shape": list(pixels.shape),
            "detector_output_sha256": output_digest, "production_detector_output_sha256": production_digest}


def install_evidence_meter(ns, agent):
    # Each notebook arm has its own runtime namespace and class objects.
    current = None
    last = None

    def measure(fn, name):
        def wrapped(*args, **kwargs):
            if current is None:
                return fn(*args, **kwargs)
            require(name not in current, "duplicate evidence phase: " + name)
            start = time.perf_counter_ns()
            value = fn(*args, **kwargs)
            current[name] = time.perf_counter_ns() - start
            return value
        return wrapped

    for key, name in (("pil", "_evidence_pixels"), ("sha256", "be_frame_hashes"),
                      ("ui_detector", "be_production_ui_candidates")):
        ns[name] = measure(ns[name], key)
    for key, cls, name in (("me_track", type(agent.ctl_track), "me_track"),
                           ("host_observe", type(agent._be_host), "observe")):
        setattr(cls, name, measure(getattr(cls, name), key))
    original = agent._be_observe

    def measured(obs, frame):
        nonlocal current, last
        require(current is None, "evidence meter is reentrant")
        current = {}
        try:
            original(obs, frame)
            last = current
        finally:
            current = None

    def read():
        require(last is not None, "missing production evidence meter")
        return {"evidence_stage_ns": last, "controllable_ns":
                sum(last[name] for name in ("me_track", "ui_detector", "host_observe"))}

    agent._be_observe = measured
    return read


def run_performance(reg, images, out):
    started, rows, contexts = time.time(), [], []
    try:
        for mode in MODES:
            for box, data in images.items():
                runtimes = {}
                for branch in BRANCHES:
                    runtimes[branch] = {}
                    for arm in ARMS:
                        notebook = out / "frozen" / (arm + ".ipynb")
                        ns = load_notebook(notebook); contexts.append(ns)
                        sidecar = load_notebook(notebook); contexts.append(sidecar)
                        wrapper, info = prepare(ns, notebook, data["image"], data["raw"], mode)
                        meter = install_evidence_meter(ns, wrapper.gemma)
                        runtimes[branch][arm] = (ns, sidecar, wrapper, info, meter)
                for i in range(SAMPLES):
                    raw = generated_raw(box, i, data["image"])
                    row = {"mode": mode, "box": box, "sample_id": i, "frame": 32+4*i,
                           "temperature": "cold" if i < COLD else "warm", "jpeg_sha256": sha(raw),
                           "jpeg_size_bytes": len(raw), "arm_order": list(ARMS[i%3:]+ARMS[:i%3]), "branches": {}}
                    for branch in BRANCHES:
                        measured = {}
                        # All main arms complete before any sidecar microtiming.
                        for arm in row["arm_order"]:
                            ns, sidecar, wrapper, info, meter = runtimes[branch][arm]
                            if i < COLD:
                                ns["be_production_ui_cache_clear"](); ns["be_frame_hash_cache_clear"]()
                                wrapper.gemma._r21_frame_cache = None
                                wrapper.gemma.ctl_track._r21_object_geometry = None
                            value = perception(ns, wrapper, sample_obs(raw, row["frame"], info), cycles=branch == "with_cycle_calls")
                            require(value["scene_constructed"] is (mode == "opening_scene"), "actual Scene mode drift")
                            require(value["ui_cache_hit"] is False, "main production UI cache hit")
                            value.update(meter())
                            measured[arm] = value
                        for arm in row["arm_order"]:
                            ns, sidecar, wrapper, info, meter = runtimes[branch][arm]
                            crop = tuple(wrapper.gemma.fbox or (0, 0, info["width"], info["height"]))
                            full_pixels = sidecar["ctl_view"](Image.open(io.BytesIO(raw)).convert("RGB"), None)
                            measured[arm].update(detector_sidecar(sidecar, wrapper.gemma.ctl_vnow, crop, row, branch,
                                                                  ns["_be_ui_cache"]["buttons"], full_pixels))
                        row["branches"][branch] = {"arms": {arm: measured[arm] for arm in ARMS}}
                    rows.append(row)
                    if (i + 1) % 30 == 0:
                        print(json.dumps({"stage": "timing", "mode": mode, "box": box, "completed": i+1, "total": SAMPLES}), flush=True)
                for branch in BRANCHES:
                    for ns, sidecar, _, _, _ in runtimes[branch].values():
                        cleanup(ns); cleanup(sidecar)
                        contexts = [v for v in contexts if v is not ns and v is not sidecar]
        raw_bytes = (json.dumps(rows, indent=2, allow_nan=False) + "\n").encode()
        (out / "raw_samples.json").write_bytes(raw_bytes)
        result = validate_files(out)
        result.update(environment={"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                                   "numpy": np.__version__, "pillow": PIL.__version__},
                      started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)), wall_seconds=time.time()-started)
        (out / "performance_report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        negatives = negative_controls(reg, rows)
        negatives["python_optimize"] = sys.flags.optimize
        (out / "negative_controls.json").write_text(json.dumps(negatives, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"stage": "performance_complete", "decision": result["decision"],
                          "failed_checks": [c for c in result["checks"] if not c["passed"]]}), flush=True)
        return result
    finally:
        if not (out / "raw_samples.json").exists():
            (out / "raw_samples.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for ns in contexts:
            cleanup(ns)


def admitted_frames(handoff):
    """Verify all admission metadata before opening any image byte."""
    manifest_bytes = (handoff / "m2/admission-gate-manifest.json").read_bytes()
    require(sha(manifest_bytes) == MANIFEST_SHA, "admission manifest byte drift")
    manifest = json.loads(manifest_bytes)
    pins = json.loads((handoff / "sha256-manifest.json").read_bytes())
    for name in ("source-mapping.json", "m2/snapshots68.json", "m2/admission-gate-manifest.json"):
        require(sha((handoff / name).read_bytes()) == pins[name], "admission source hash drift: " + name)
    summary = json.loads((handoff / "m2/snapshots68.json").read_bytes())
    mapping = json.loads((handoff / "source-mapping.json").read_bytes())
    candidates = {r["candidate_id"]: r for r in manifest["snapshots"]["candidates"]}
    rows = {r["asset_id"]: r for r in summary["rows"]}
    sources = {r["asset_id"]: r for r in mapping["frames"]}
    approved = set(summary["approved_asset_ids"])
    require(manifest["ok"] is True and manifest["snapshots"]["admission_ok"] is True, "admission closed")
    require(len(candidates) == len(rows) == len(sources) == len(approved) == 68, "68 unique admitted IDs required")
    require(set(candidates) == set(rows) == set(sources) == approved, "admission ID binding")
    denied = re.compile(r"wild_holdout_primary|replicated_holdout|(?:^|[/_:@\\])s(?:2[4-9]|30)(?:$|[/_:@\\])|pulse", re.I)
    result = []
    for asset_id in summary["approved_asset_ids"]:
        item, row, source = candidates[asset_id], rows[asset_id], sources[asset_id]
        require(item["admit"] is True and not item["flags"] and row["admission_verified"] is True, "unadmitted frame: " + asset_id)
        require(item["canonical_split"] in ("replicated_dev", "wild_stress") and row["canonical_split"] == item["canonical_split"], "admission split")
        require(item["frame_rel"] == row["relative_path"], "frame path binding")
        relative = source["archive_path"]
        require(relative == "snapshots/" + asset_id + "/F_curr.jpg" and ".." not in Path(relative).parts, "archive frame path")
        require(not denied.search(json.dumps([asset_id, item["game_id"], item["frame_rel"], relative])), "sealed frame identity")
        require(source["sha256"] == row["sha256"] == pins[relative], "frame hash binding")
        result.append({"asset_id": asset_id, "path": handoff / relative, "sha256": source["sha256"],
                       "canonical_split": item["canonical_split"], "pack_sha256": item["pack_sha256"],
                       "historical_candidate_count": row["candidate_count"]})
    for row in result:
        require(sha(row["path"].read_bytes()) == row["sha256"], "admitted frame bytes drift: " + row["asset_id"])
    return result


def ui68_frame(ns, source, row):
    """Original count_candidates chain, with actual Compiler.pix SDK coordinates."""
    raw = row["path"].read_bytes(); img = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = img.size
    require((w, h) == (960, 540), "admitted viewport differs from verified pack viewport")
    ns["be_production_ui_cache_clear"](); ns["CROP"] = source["crop_enabled"]
    wrapper, _ = new_agent(ns, start=0.0); agent = wrapper.gemma
    agent._update_crop(img, w, h)
    agent.ctl_vnow = ns["ctl_view"](img, agent.fbox)
    info = {"width": w, "height": h, "fps": 20, "grid_frames": 4, "scene_epoch": 0, "reset_epoch": 0}
    obs = Observation(frame=0, image=raw, info=info, elapsed_s=0.,
                      last_action={"tool": "skip", "ok": True, "frame": 0, "received_frame": -1, "dropped": []},
                      frames=((0., raw),), history=(), program_left_s=0., program=(), held={"keys": [], "buttons": []})
    agent._be_observe(obs, img)
    require(ns.get("_be_ui_cache_last_hit") is False, "M2 must actually evaluate each admitted frame")
    buttons = tuple(agent._be_host.buttons or ())
    crop = tuple(agent.fbox or (0, 0, w, h))
    for b in buttons:
        require(len(b) == 6 and all(type(v) is int and 0 <= v <= 999 for v in b), "M2 proposal coordinate contract")
        require(b[2] <= b[0] <= b[4] and b[3] <= b[1] <= b[5], "M2 center outside proposal")
    compiler_box = SimpleNamespace(box=crop)
    centers = [ns["Compiler"].pix(compiler_box, b[:2]) for b in buttons]
    return {"candidate_count": len(buttons), "buttons": buttons, "crop_box": crop,
            "full_image_centers": centers,
            "coordinate_mapping": "actual Compiler.pix: int(round(origin + normalized * (crop_size - 1) / 999)) on each axis",
            "full_image_centers_units": "integer SDK pixels",
            "ctl_view_shape": list(agent.ctl_vnow.shape), "ui_cache_hit": False}


def match_oracle(centers, oracle):
    """Evaluation only: unique strictly interior cells, away from every line."""
    matches, unique = [], set()
    for i, (x, y) in enumerate(centers):
        for cell in oracle["interior_cells"]:
            cx, cy = cell["center_px"]; tx, ty = cell["tolerance_px"]
            if abs(x-cx) <= tx and abs(y-cy) <= ty:
                identity = tuple(cell["cell"])
                unique.add(identity)
                matches.append({"proposal_index": i, "cell": list(identity), "full_image_center": [x, y],
                                "oracle_center": [cx, cy], "absolute_error_px": [abs(x-cx), abs(y-cy)],
                                "tolerance_px": [tx, ty]})
                break
    return {"unique_interior_cells": len(unique), "matches": matches}


def run_m2(reg, handoff, out):
    frames, arms, checks = admitted_frames(handoff), {}, []
    annotation_bytes = (out / "frozen/m2_visual_annotations.json").read_bytes()
    require(sha(annotation_bytes) == reg["m2_annotations_sha256"], "M2 annotation bytes drift")
    annotation = json.loads(annotation_bytes)
    supplemental_bytes = (out / "frozen/m2_low_contrast_grid_annotations.json").read_bytes()
    require(sha(supplemental_bytes) == reg["m2_low_contrast_annotations_sha256"], "supplemental annotation bytes drift")
    supplemental = json.loads(supplemental_bytes)
    extra_oracles = {v["asset_id"]: v for v in supplemental["rows"]}
    require(len(extra_oracles) == 2 and supplemental["original_four_frame_oracle_sha256"] == sha(annotation_bytes), "supplemental oracle coverage and original identity")
    oracles = {v["asset_id"]: v for v in annotation["rows"]}
    zero_assets = {v["asset_id"]: v for v in annotation["zero_candidate_assets"]}
    require(len(oracles) == 4 and len(zero_assets) == 2, "M2 annotation coverage")
    frame_pins = {v["asset_id"]: v["sha256"] for v in frames}
    for identity, oracle in {**oracles, **zero_assets, **extra_oracles}.items():
        require(oracle["frame_sha256"] == frame_pins.get(identity), "oracle/frame hash binding")
    viewport_bytes = (out / "frozen/admitted_pack_viewports.json").read_bytes()
    require(sha(viewport_bytes) == reg["admitted_pack_viewports_sha256"], "viewport metadata bytes drift")
    viewports = {v["asset_id"]: v for v in json.loads(viewport_bytes)["rows"]}
    require(set(viewports) == set(frame_pins), "viewport ID coverage")
    for row in frames:
        require(viewports[row["asset_id"]]["pack_sha256"] == row["pack_sha256"] and
                viewports[row["asset_id"]]["viewport"] == {"width": 960, "height": 540}, "admitted viewport/pack binding")
    for arm in ARMS:
        ns = load_notebook(out / "frozen" / (arm + ".ipynb"))
        try:
            rows = []
            for row in frames:
                result = ui68_frame(ns, reg["sources"][arm], row)
                if row["asset_id"] in oracles:
                    result["cell_oracle"] = match_oracle(result["full_image_centers"], oracles[row["asset_id"]])
                if row["asset_id"] in extra_oracles:
                    result["supplemental_cell_oracle"] = match_oracle(result["full_image_centers"], extra_oracles[row["asset_id"]])
                rows.append({k: v for k, v in row.items() if k != "path"} | result)
            arms[arm] = {"notebook_sha256": reg["sources"][arm]["notebook_sha256"], "rows": rows,
                         "zero_candidates": sum(r["candidate_count"] == 0 for r in rows)}
        finally:
            cleanup(ns)
    candidate = arms["candidate"]
    checks.append({"name": "68_positive_admission_bindings", "passed": len(candidate["rows"]) == 68})
    checks.append({"name": "zero_candidates_le_5", "value": candidate["zero_candidates"], "passed": candidate["zero_candidates"] <= 5})
    # The hash-bound evaluation oracle was built independently from image
    # inspection and pixels, before running any candidate. Nothing is injected
    # into a production namespace or selected by the detector's outputs.
    for row in candidate["rows"]:
        identity = row["asset_id"]
        if identity in oracles:
            minimum = oracles[identity]["minimum_unique_interior_matches"]
            require(minimum == 3, "M2 oracle minimum may not be relaxed")
            count = row["cell_oracle"]["unique_interior_cells"]
            checks.append({"name": "real_internal_cell_centers:" + identity, "unique_matches": count,
                           "minimum": minimum, "passed": count >= minimum})
        if identity in zero_assets:
            checks.append({"name": "zero_candidates_on_blank_board_with_title:" + identity,
                           "candidate_count": row["candidate_count"], "passed": row["candidate_count"] == 0})
        if identity in extra_oracles:
            count = row["supplemental_cell_oracle"]["unique_interior_cells"]
            checks.append({"name": "supplemental_low_contrast_internal_cells:" + identity,
                           "unique_matches": count, "minimum": 3, "passed": count >= 3})
    result = {"schema": "gga.r21-07.ui68-production.v1", "candidate_commit": reg["candidate_commit"],
              "candidate_notebook_repo_path": reg["candidate_notebook_repo_path"],
              "decision": "PASS" if all(c["passed"] for c in checks) else "BLOCK", "checks": checks, "arms": arms,
              "target_zero_le_2": candidate["zero_candidates"] <= 2, "manifest_sha256": MANIFEST_SHA,
              "annotations_sha256": reg["m2_annotations_sha256"],
              "supplemental_annotations_sha256": reg["m2_low_contrast_annotations_sha256"],
              "supplemental_unique_visual_samples": supplemental["unique_frame_sha256_count"],
              "annotation_method": annotation["method"] + "; actual production Compiler.pix maps proposals to integer SDK pixels before oracle matching",
              "sealed_frame_reads": 0, "scope": "Original new_agent/_update_crop/ctl_view/_be_observe M2 path; no proposals dispatched",
              "viewport_source": "960x540 for every admitted pack, independently verified against each pinned pack on authorized device",
              "historical_wip_zero": 2, "wip_rerun_matches_historical_zero": arms["wip137"]["zero_candidates"] == 2,
              "historical_wip_count_differences": [{"asset_id": r["asset_id"], "historical": r["historical_candidate_count"], "rerun": r["candidate_count"]}
                                                    for r in arms["wip137"]["rows"] if r["candidate_count"] != r["historical_candidate_count"]]}
    (out / "m2_report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "m2_complete", "decision": result["decision"],
                      "zero_candidates": {a: v["zero_candidates"] for a, v in arms.items()}}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("--candidate-repo-path", choices=(NOTEBOOK_REPO_PATH, "collab/r21-08-g4-readiness/builds/c2/entry.ipynb"), default=NOTEBOOK_REPO_PATH)
    parser.add_argument("--wip", type=Path, required=True)
    parser.add_argument("--wip-detector", type=Path, required=True)
    parser.add_argument("--legacy-verifier", type=Path, required=True)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("all", "performance", "m2"), default="all")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    registration, images = register(args, args.out)
    results = []
    if args.mode in ("all", "m2"):
        results.append(run_m2(registration, args.handoff, args.out))
    if args.mode in ("all", "performance"):
        results.append(run_performance(registration, images, args.out))
    raise SystemExit(any(result["decision"] != "PASS" for result in results))
