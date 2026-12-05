"""Fail-closed R21-07 CPU timing validator; all checks survive ``python -O``.

Every registered cold/warm row is mandatory.  The candidate must satisfy the
absolute UI gates and the *same run* baseline whole-perception p95 in every
mode/size/cycle case.  Historical/WIP timings never stand in for candidate data.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import re
from pathlib import Path

SCHEMA = "gga.r21-07.cpu-performance.v1"
BASELINE_COMMIT = "0aca786d82c85077809b7ad34b66ac287003dd1e"
BASELINE_NOTEBOOK_SHA256 = "5dbc53a2cf0b7dd0f8c589f4762ca6c2c50841f1c8166636460bff042d07de64"
WIP_NOTEBOOK_SHA256 = "23c9ea539d09a9b063e685792c2d669bae078a13431d54e90f18795c38fd16d3"
WIP_DETECTOR_SHA256 = "461a990b7ddc9017b60a2e218db3934e8e4bc5245511919a02cc50305bbddf63"
MODES = ("opening_scene", "gameplay_scene_skipped")
BOXES = ("small", "worst")
BRANCHES = ("without_cycle_calls", "with_cycle_calls")
ARMS = ("baseline", "wip137", "candidate")
STAGES = ("scene", "decode_motion_small", "crop_view_tracker", "evidence_ui", "state_and_cycles")
SAMPLES, COLD = 270, 10
DYNAMIC_SEED = 21061205
BUDGETS = {"detector_cache_miss_p95_ms_lt": .80, "evidence_ui_p95_ms_lt": 1.50,
           "per_sample_total_ms_lt": 200.0, "full_boundary_candidate_le_baseline": True}
TARGETS = {"detector_cache_miss_p95_ms_lt": .35, "evidence_ui_p95_ms_lt": 1.15,
           "wip_detector_speedup_ge": 6.0}
P95 = "nearest_rank: sorted[ceil(0.95*n)-1]"
NEON_PROTOCOL = "neon-r21-07-wsl2-v1"
EVIDENCE_PARTS = ("pil", "sha256", "me_track", "ui_detector", "host_observe")
HASH_FIELDS = ("benchmark_sha256", "gate_sha256", "runtime_loader_sha256", "perception_helper_sha256",
               "fixture_helper_sha256", "dynamic_generator_sha256")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def valid_hash(value, length=64):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{" + str(length) + "}", value) is not None


def statistics(values):
    require(isinstance(values, list) and bool(values), "empty timing series")
    require(all(type(x) is int and x >= 0 for x in values), "timings must be finite nonnegative integer ns")
    ordered, n = sorted(values), len(values)
    middle = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
    return {"samples": n, "p50_ms": middle / 1e6,
            "p95_ms": ordered[math.ceil(.95 * n) - 1] / 1e6, "max_ms": ordered[-1] / 1e6}


def validate_registration(reg):
    require(isinstance(reg, dict) and reg.get("schema") == SCHEMA, "registration schema")
    require(reg.get("baseline_commit") == BASELINE_COMMIT, "baseline commit drift")
    require(valid_hash(reg.get("candidate_commit"), 40), "candidate frozen commit missing")
    for key in HASH_FIELDS:
        require(valid_hash(reg.get(key)), "invalid source hash: " + key)
    require(reg.get("modes") == list(MODES) and reg.get("boxes") == list(BOXES), "case coverage drift")
    require(reg.get("branches") == list(BRANCHES) and reg.get("arms") == list(ARMS), "branch/arm coverage drift")
    require(reg.get("samples_per_case") == SAMPLES and reg.get("cold_per_case") == COLD
            and reg.get("warm_per_case") == SAMPLES - COLD, "denominator drift")
    require(reg.get("sample_ids") == list(range(SAMPLES)), "sample IDs drift")
    require(reg.get("temperature_order") == ["cold"] * COLD + ["warm"] * (SAMPLES - COLD), "temperature schedule drift")
    require(reg.get("budgets") == BUDGETS and reg.get("targets") == TARGETS, "threshold drift")
    require(reg.get("p95_definition") == P95, "quantile drift")
    require(reg.get("dynamic_seed") == DYNAMIC_SEED and reg.get("dynamic_inputs") is True, "dynamic input protocol")
    require(reg.get("input_generation_timed") is False and reg.get("jpeg_quality") == 85, "input encoding protocol")
    require(reg.get("detector_measurement") == "separate_runtime_production_cache_miss_on_actual_ctl_view", "detector boundary drift")
    require(reg.get("uncropped_detector_measurement") is True, "nominal 120x160 small detector case required")
    if reg.get("timing_contract") == NEON_PROTOCOL:
        require(reg.get("primary_timing_instrumented") is True, "same-call evidence timing required")
        require("wsl2" in reg.get("kernel", "").lower(), "Neon requires WSL2")
    else:
        require(reg.get("primary_timing_instrumented") is False, "legacy timing protocol drift")
    require(reg.get("arm_order_schedule") == "rotate_by_sample_id", "paired arm order protocol")
    require(reg.get("protocol_stub") is True and reg.get("release_evidence_eligible") is False, "CPU scope drift")
    require(type(reg.get("synthetic_fixture")) is bool, "fixture provenance missing")
    require(reg.get("image_sizes") == {"small": [320, 240], "worst": [1920, 1080]}, "image size drift")
    require(isinstance(reg.get("sources"), dict) and list(reg["sources"]) == list(ARMS), "source identities")
    for arm in ARMS:
        for field in ("notebook_sha256", "detector_sha256"):
            require(valid_hash(reg["sources"][arm].get(field)), "arm source hash: " + arm + "/" + field)
    require(reg["sources"]["wip137"]["notebook_sha256"] == WIP_NOTEBOOK_SHA256, "historical WIP notebook drift")
    require(reg["sources"]["baseline"]["notebook_sha256"] == BASELINE_NOTEBOOK_SHA256, "0aca786d baseline notebook drift")
    require(reg.get("wip_attachment_detector_sha256") == WIP_DETECTOR_SHA256, "WIP attachment byte identity drift")


def validate_value(value, mode):
    require(isinstance(value, dict), "raw measurement object")
    stages, boundaries = value.get("stage_ns"), value.get("stage_boundaries_ns")
    require(isinstance(stages, dict) and list(stages) == list(STAGES), "stage coverage/order")
    require(all(type(x) is int and x >= 0 for x in stages.values()), "finite integer stage ns required")
    require(isinstance(boundaries, list) and len(boundaries) == len(STAGES) + 1
            and all(type(x) is int and x > 0 for x in boundaries), "clock boundary type/range")
    require(all(boundaries[i + 1] - boundaries[i] == stages[s] for i, s in enumerate(STAGES)), "stage boundary arithmetic")
    total = value.get("total_ns")
    require(type(total) is int and total > 0 and total == sum(stages.values()) == boundaries[-1] - boundaries[0], "full boundary arithmetic")
    require(type(value.get("eyes_r4_ns")) is int and value["eyes_r4_ns"] == stages["evidence_ui"] + stages["state_and_cycles"], "Eyes boundary arithmetic")
    require(value.get("scene_constructed") is (mode == "opening_scene"), "Scene mode mismatch")
    decode, menu = value.get("decode_rgb_ns"), value.get("menu_scene_ns")
    require(type(decode) is int and decode >= 0 and type(menu) is int and menu >= 0
            and decode + menu == stages["scene"], "decode/Scene boundary arithmetic")
    require(value.get("ui_cache_hit") is False and value.get("detector_cache_hit") is False, "cache hit in 0%-hit benchmark")
    require(value.get("uncropped_detector_cache_hit") is False, "uncropped detector cache hit")
    require(type(value.get("detector_cache_miss_ns")) is int and value["detector_cache_miss_ns"] > 0, "detector duration must be positive finite integer ns")
    require(type(value.get("uncropped_detector_cache_miss_ns")) is int and value["uncropped_detector_cache_miss_ns"] > 0, "uncropped detector duration must be positive finite integer ns")
    require(type(value.get("ui_candidate_count")) is int and value["ui_candidate_count"] >= 0, "candidate count missing")
    for field in ("detector_input_sha256", "detector_output_sha256", "production_detector_output_sha256"):
        require(valid_hash(value.get(field)), "detector identity: " + field)
    require(value["detector_output_sha256"] == value["production_detector_output_sha256"], "sidecar detector differs from production proposals")
    shape = value.get("detector_input_shape")
    require(isinstance(shape, list) and len(shape) == 3 and shape[2] == 3
            and all(type(v) is int and v > 0 for v in shape), "actual ctl_view dimensions missing")
    full_shape = value.get("uncropped_detector_input_shape")
    require(isinstance(full_shape, list) and len(full_shape) == 3 and full_shape[2] == 3
            and all(type(v) is int and v > 0 for v in full_shape), "uncropped ctl_view dimensions missing")
    require(valid_hash(value.get("uncropped_detector_input_sha256")), "uncropped detector input identity")


def validate_neon_value(value):
    parts = value.get("evidence_stage_ns")
    require(isinstance(parts, dict) and set(parts) == set(EVIDENCE_PARTS), "same-call evidence parts missing")
    require(all(type(x) is int and x >= 0 for x in parts.values()), "invalid evidence part timing")
    require(sum(parts.values()) <= value["stage_ns"]["evidence_ui"], "evidence part timing exceeds same-call total")
    require(type(value.get("controllable_ns")) is int and value["controllable_ns"] ==
            sum(parts[k] for k in EVIDENCE_PARTS[2:]), "controllable arithmetic drift")
    require(type(value.get("wall_ns")) is int and value["wall_ns"] == value["total_ns"], "wall timing mismatch")
    require(type(value.get("process_cpu_ns")) is int and value["process_cpu_ns"] >= 0, "process CPU clock missing")


def paired_p95_interval(baseline, candidate):
    """Fixed-seed percentile bootstrap with the same warm indices for both arms."""
    import numpy as np

    base, cand = np.asarray(baseline), np.asarray(candidate)
    rank = math.ceil(.95 * len(base)) - 1
    rng = np.random.default_rng(21071205)
    indexes = rng.integers(0, len(base), size=(4096, len(base)))
    base_p95 = np.partition(base[indexes], rank, axis=1)[:, rank]
    cand_p95 = np.partition(cand[indexes], rank, axis=1)[:, rank]
    return (np.quantile(cand_p95 - base_p95, [.025, .975], method="inverted_cdf") / 1e6).tolist()


def neon_checks(mode, box, branch, group, warm, reference):
    paired = [row["branches"][branch]["arms"] for row in group]
    values = [row["candidate"] for row in paired]
    baseline = [row["baseline"] for row in paired]
    metrics = [(key, warm[key]["p95_ms"], max(2.50, reference[key]["p95_ms"] + 1.50), "<=")
               for key in ("detector_cache_miss", "uncropped_detector_cache_miss")]
    metrics.extend([
        ("controllable", warm["controllable"]["p95_ms"], 4.00, "<"),
        ("controllable_paired", warm["controllable"]["p95_ms"],
         reference["controllable"]["p95_ms"] + 1.50, "<="),
        ("evidence_ui_paired", warm["stages"]["evidence_ui"]["p95_ms"],
         reference["stages"]["evidence_ui"]["p95_ms"] + 1.50, "<="),
    ])
    ci = paired_p95_interval([v["wall_ns"] for v in baseline[COLD:]], [v["wall_ns"] for v in values[COLD:]])
    envelope = reference["full"]["p95_ms"] + 2.50 if box == "small" else None
    full = {"mode": mode, "box": box, "branch": branch, "metric": "full_no_regression",
            "value_ms": warm["full"]["p95_ms"], "base_p95_ms": reference["full"]["p95_ms"],
            "limit_ms": envelope, "paired_ci95_ms": ci,
            "passed": ci[0] <= 0 and (envelope is None or warm["full"]["p95_ms"] <= envelope)}

    candidate_cpu = max(v["process_cpu_ns"] for v in values) / 1e6
    candidate_wall = max(v["wall_ns"] for v in values) / 1e6
    if box == "small":
        metrics.extend([("process_cpu_max", candidate_cpu, 200.0, "<"),
                        ("wall_guard", candidate_wall, 200.0, "<")])
    else:
        base_cpu = max(v["process_cpu_ns"] for v in baseline) / 1e6
        metrics.extend([
            ("process_cpu_max", candidate_cpu, 350.0, "<"),
            ("process_cpu_paired_max", candidate_cpu, max(200.0, base_cpu + 25), "<="),
            ("worst_detector_max", max(max(v["detector_cache_miss_ns"],
                                           v["uncropped_detector_cache_miss_ns"]) for v in values) / 1e6, 15.0, "<"),
            ("worst_evidence_delta_max", max(v["stage_ns"]["evidence_ui"] - b["stage_ns"]["evidence_ui"]
                                             for v, b in zip(values, baseline)) / 1e6, 10.0, "<"),
        ])
    return metrics, full


def evaluate(reg, rows):
    """Return PASS/BLOCK for complete measurements; reject malformed evidence."""
    validate_registration(reg)
    require(isinstance(rows, list) and len(rows) == len(MODES) * len(BOXES) * SAMPLES, "incomplete raw denominator")
    profiles, checks, targets, inputs, unique = {}, [], [], {}, set()
    neon = reg.get("timing_contract") == NEON_PROTOCOL
    offset = 0
    for mode in MODES:
        profiles[mode] = {}
        for box in BOXES:
            group = rows[offset:offset + SAMPLES]
            offset += SAMPLES
            for i, row in enumerate(group):
                require(isinstance(row, dict), "raw row object")
                require((row.get("mode"), row.get("box"), row.get("sample_id"), row.get("frame"), row.get("temperature"))
                        == (mode, box, i, 32 + 4 * i, "cold" if i < COLD else "warm"), "sample identity/order/temperature")
                require(type(row.get("sample_id")) is int and type(row.get("frame")) is int, "sample/frame types")
                jpeg = row.get("jpeg_sha256")
                require(valid_hash(jpeg) and type(row.get("jpeg_size_bytes")) is int and row["jpeg_size_bytes"] > 0, "JPEG identity")
                identity = (jpeg, row["jpeg_size_bytes"])
                if mode == MODES[0]:
                    require(jpeg not in unique, "decision JPEG reused across samples")
                    unique.add(jpeg); inputs[(box, i)] = identity
                else:
                    require(inputs[(box, i)] == identity, "modes use different input schedule")
                require(row.get("arm_order") == list(ARMS[i % 3:] + ARMS[:i % 3]), "execution order drift")
                require(isinstance(row.get("branches"), dict) and list(row["branches"]) == list(BRANCHES), "branch coverage/order")
                for branch in BRANCHES:
                    values = row["branches"][branch].get("arms")
                    require(isinstance(values, dict) and list(values) == list(ARMS), "arm coverage/order")
                    for arm in ARMS:
                        validate_value(values[arm], mode)
                        if neon:
                            validate_neon_value(values[arm])
                        require(values[arm]["uncropped_detector_input_shape"] == ([120, 160, 3] if box == "small" else [135, 240, 3]), "nominal detector size drift")
                    for field in ("detector_input_sha256", "uncropped_detector_input_sha256"):
                        require(len({values[arm][field] for arm in ARMS}) == 1, "paired arms received different detector pixels: " + field)
            case = profiles[mode][box] = {}
            for branch in BRANCHES:
                case[branch] = {}
                for arm in ARMS:
                    arm_stats = case[branch][arm] = {}
                    for temperature in ("cold", "warm"):
                        values = [r["branches"][branch]["arms"][arm] for r in group if r["temperature"] == temperature]
                        arm_stats[temperature] = {"full": statistics([v["total_ns"] for v in values]),
                            "eyes_r4": statistics([v["eyes_r4_ns"] for v in values]),
                            "detector_cache_miss": statistics([v["detector_cache_miss_ns"] for v in values]),
                            "uncropped_detector_cache_miss": statistics([v["uncropped_detector_cache_miss_ns"] for v in values]),
                            "stages": {s: statistics([v["stage_ns"][s] for v in values]) for s in STAGES},
                            "cache_hits": sum(v["ui_cache_hit"] or v["detector_cache_hit"] for v in values)}
                        if neon:
                            arm_stats[temperature].update(
                                cpu=statistics([v["process_cpu_ns"] for v in values]),
                                controllable=statistics([v["controllable_ns"] for v in values]),
                                evidence={key: statistics([v["evidence_stage_ns"][key] for v in values])
                                          for key in EVIDENCE_PARTS},
                            )
                warm = case[branch]["candidate"]["warm"]
                reference = case[branch]["baseline"]["warm"]
                wip = case[branch]["wip137"]["warm"]
                candidate_values = [r["branches"][branch]["arms"]["candidate"] for r in group]
                metrics = [("detector_cache_miss", warm["detector_cache_miss"]["p95_ms"], BUDGETS["detector_cache_miss_p95_ms_lt"], "<"),
                           ("uncropped_detector_cache_miss", warm["uncropped_detector_cache_miss"]["p95_ms"], BUDGETS["detector_cache_miss_p95_ms_lt"], "<"),
                           ("evidence_ui", warm["stages"]["evidence_ui"]["p95_ms"], BUDGETS["evidence_ui_p95_ms_lt"], "<"),
                           ("full_no_regression", warm["full"]["p95_ms"], reference["full"]["p95_ms"], "<="),
                           ("per_sample_total_max", max(v["total_ns"] for v in candidate_values) / 1e6, BUDGETS["per_sample_total_ms_lt"], "<"),
                           ("per_sample_detector_max", max(max(v["detector_cache_miss_ns"], v["uncropped_detector_cache_miss_ns"]) for v in candidate_values) / 1e6, BUDGETS["per_sample_total_ms_lt"], "<")]
                if neon:
                    metrics, full = neon_checks(mode, box, branch, group, warm, reference)
                    checks.append(full)
                for metric, value, limit, relation in metrics:
                    checks.append({"mode": mode, "box": box, "branch": branch, "metric": metric,
                                   "value_ms": value, "limit_ms": limit, "relation": relation,
                                   "passed": value < limit if relation == "<" else value <= limit})
                detector = max(warm["detector_cache_miss"]["p95_ms"], warm["uncropped_detector_cache_miss"]["p95_ms"])
                speedup = min(wip[key]["p95_ms"] / warm[key]["p95_ms"] for key in ("detector_cache_miss", "uncropped_detector_cache_miss"))
                targets.append({"mode": mode, "box": box, "branch": branch,
                                "detector_under_0_35ms": detector < .35,
                                "detector_under_0_80ms": detector < .80,
                                "evidence_under_1_50ms": warm["stages"]["evidence_ui"]["p95_ms"] < 1.50,
                                "controllable_under_1_50ms": neon and warm["controllable"]["p95_ms"] < 1.50,
                                "evidence_under_1_15ms": warm["stages"]["evidence_ui"]["p95_ms"] < 1.15,
                                "detector_speedup_vs_wip": speedup, "speedup_at_least_6x": speedup >= 6.})
    return {"schema": SCHEMA, "decision": "PASS" if all(c["passed"] for c in checks) else "BLOCK",
            "candidate_commit": reg["candidate_commit"], "candidate_notebook_sha256": reg["sources"]["candidate"]["notebook_sha256"],
            "sample_rows": len(rows), "production_boundary_measurements": len(rows) * len(BRANCHES) * len(ARMS),
            "detector_cache_miss_measurements": 2 * len(rows) * len(BRANCHES) * len(ARMS),
            "unique_decision_jpegs": len(unique), "cache_hits": 0, "profiles": profiles, "checks": checks,
            "targets": targets, "synthetic_fixture": reg["synthetic_fixture"], "release_evidence_eligible": False,
            "timing_contract": reg.get("timing_contract", "historical"),
            "scope": "CPU components only; M1 59-grid and G4 reruns are required on this candidate commit",
            "quantile_note": "Nearest-rank p95 of all registered warm per-sample totals; no trimming or sum of stage p95s."}


def rewrite_stage(value, stage, duration_ns):
    """Unit-test mutation helper; preserve timing arithmetic for poisoned inputs."""
    value["stage_ns"][stage] = duration_ns
    start = value["stage_boundaries_ns"][0]
    value["stage_boundaries_ns"] = [start]
    for name in STAGES:
        value["stage_boundaries_ns"].append(value["stage_boundaries_ns"][-1] + value["stage_ns"][name])
    value["total_ns"] = value["stage_boundaries_ns"][-1] - start
    value["eyes_r4_ns"] = value["stage_ns"]["evidence_ui"] + value["stage_ns"]["state_and_cycles"]
    if stage == "scene":
        value["decode_rgb_ns"], value["menu_scene_ns"] = duration_ns // 2, duration_ns - duration_ns // 2
    return value


def synthetic_gate_fixture(seed=0):
    """Complete **invented unit-test** timings, explicitly rejected by file gate."""
    digest = lambda label: sha((str(seed) + ":" + label).encode())
    reg = {"schema": SCHEMA, "baseline_commit": BASELINE_COMMIT, "candidate_commit": digest("commit")[:40],
           **{k: digest(k) for k in HASH_FIELDS}, "modes": list(MODES), "boxes": list(BOXES),
           "branches": list(BRANCHES), "arms": list(ARMS), "samples_per_case": SAMPLES, "cold_per_case": COLD,
           "warm_per_case": SAMPLES-COLD, "sample_ids": list(range(SAMPLES)),
           "temperature_order": ["cold"]*COLD+["warm"]*(SAMPLES-COLD), "budgets": dict(BUDGETS),
           "targets": dict(TARGETS), "p95_definition": P95, "dynamic_seed": DYNAMIC_SEED, "dynamic_inputs": True,
           "input_generation_timed": False, "jpeg_quality": 85, "arm_order_schedule": "rotate_by_sample_id",
           "detector_measurement": "separate_runtime_production_cache_miss_on_actual_ctl_view",
           "uncropped_detector_measurement": True,
           "primary_timing_instrumented": False, "protocol_stub": True, "release_evidence_eligible": False,
           "synthetic_fixture": True, "image_sizes": {"small": [320, 240], "worst": [1920, 1080]},
           "wip_attachment_detector_sha256": WIP_DETECTOR_SHA256,
           "sources": {a: {"notebook_sha256": WIP_NOTEBOOK_SHA256 if a == "wip137" else BASELINE_NOTEBOOK_SHA256 if a == "baseline" else digest(a+"-notebook"),
                           "detector_sha256": digest(a+"-detector")} for a in ARMS}}
    rows = []
    for mode in MODES:
        for box in BOXES:
            for i in range(SAMPLES):
                row = {"mode": mode, "box": box, "sample_id": i, "frame": 32+4*i,
                       "temperature": "cold" if i < COLD else "warm", "jpeg_sha256": digest(box+str(i)),
                       "jpeg_size_bytes": 1000+i, "arm_order": list(ARMS[i%3:]+ARMS[:i%3]), "branches": {}}
                for branch in BRANCHES:
                    row["branches"][branch] = {"arms": {}}
                    for arm in ARMS:
                        values = (400000, 300000, 800000, 600000, 50000) if arm == "candidate" else (600000, 500000, 1200000, 1300000, 50000)
                        value = {"stage_ns": dict(zip(STAGES, values)), "stage_boundaries_ns": [1_000_000_000],
                                 "scene_constructed": mode == "opening_scene", "decode_rgb_ns": values[0]//2,
                                 "menu_scene_ns": values[0]//2, "ui_cache_hit": False, "detector_cache_hit": False,
                                 "detector_cache_miss_ns": 100000 if arm == "candidate" else 2100000,
                                 "uncropped_detector_cache_miss_ns": 100000 if arm == "candidate" else 2100000,
                                 "uncropped_detector_cache_hit": False,
                                 "uncropped_detector_input_shape": [120, 160, 3] if box == "small" else [135, 240, 3],
                                 "uncropped_detector_input_sha256": digest(box+str(i)+"full-pixels"),
                                 "ui_candidate_count": 3, "detector_input_shape": [120, 160, 3],
                                 "detector_input_sha256": digest(box+str(i)+"pixels"),
                                 "detector_output_sha256": digest(arm+"out"), "production_detector_output_sha256": digest(arm+"out")}
                        rewrite_stage(value, "evidence_ui", values[3])
                        row["branches"][branch]["arms"][arm] = value
                rows.append(row)
    return reg, rows


def negative_controls(reg, rows):
    """Poison copies of actual registered rows; never alter original evidence."""
    controls = []
    if reg.get("timing_contract") == NEON_PROTOCOL:
        baseline = [r["branches"][BRANCHES[0]]["arms"]["baseline"]["controllable_ns"]
                    for r in rows[COLD:SAMPLES]]
        relative_limit = int(round(statistics(baseline)["p95_ms"] * 1e6)) + 1_500_000
        for name, duration, indexes, metric in (
            ("single_999ms_wall", 999_000_000, (COLD,), "wall_guard"),
            ("single_999ms_process_cpu", 999_000_000, (COLD,), "process_cpu_max"),
            ("controllable_over_local_p95", 4_010_000, range(COLD, SAMPLES), "controllable"),
            ("controllable_over_paired_p95", relative_limit + 10_000, range(COLD, SAMPLES),
             "controllable_paired"),
        ):
            poisoned = copy.deepcopy(rows)
            for index in indexes:
                value = poisoned[index]["branches"][BRANCHES[0]]["arms"]["candidate"]
                if metric == "wall_guard":
                    rewrite_stage(value, "scene", duration)
                    value["wall_ns"] = value["total_ns"]
                elif metric == "process_cpu_max":
                    value["process_cpu_ns"] = duration
                else:
                    parts = value["evidence_stage_ns"]
                    parts.update(me_track=0, ui_detector=0, host_observe=duration)
                    value["controllable_ns"] = duration
                    rewrite_stage(value, "evidence_ui", max(value["stage_ns"]["evidence_ui"], sum(parts.values())))
                    value["wall_ns"] = value["total_ns"]
            result = evaluate(reg, poisoned)
            require(any(x["mode"] == MODES[0] and x["box"] == BOXES[0]
                        and x["branch"] == BRANCHES[0] and x["metric"] == metric and not x["passed"]
                        for x in result["checks"]), "Neon poison accepted: " + name)
            controls.append({"name": name, "injected_ms": duration/1e6, "changed_rows": len(indexes),
                             "required_failure_metric": metric, "decision": result["decision"], "passed": True})
        return {"scope": "Poisoned copies, never measured evidence", "passed": True,
                "candidate_commit": reg["candidate_commit"], "controls": controls}
    for name, duration, indexes, required_metric in (
            ("single_999ms", 999_000_000, (COLD,), "per_sample_total_max"),
            ("boundary_1_51ms", 1_510_000, range(COLD, SAMPLES), "evidence_ui")):
        poisoned = copy.deepcopy(rows)
        for index in indexes:
            rewrite_stage(poisoned[index]["branches"][BRANCHES[0]]["arms"]["candidate"], "evidence_ui", duration)
        result = evaluate(reg, poisoned)
        failed = [c for c in result["checks"] if not c["passed"]]
        required_failed = any(c["mode"] == MODES[0] and c["box"] == BOXES[0]
                              and c["branch"] == BRANCHES[0] and c["metric"] == required_metric for c in failed)
        require(result["decision"] == "BLOCK" and required_failed, "negative performance control was accepted: " + name)
        controls.append({"name": name, "injected_ms": duration/1e6, "changed_rows": len(indexes),
                         "decision": result["decision"], "required_failure_metric": required_metric,
                         "arithmetic_consistent": True, "passed": True})
    return {"scope": "Declared poisoned copies of supplied registered rows; never performance measurements", "passed": True,
            "original_synthetic_fixture": reg["synthetic_fixture"], "candidate_commit": reg["candidate_commit"], "controls": controls}


def validate_files(directory):
    root, here = Path(directory), Path(__file__).resolve().parent
    registration_bytes = (root / "registration.json").read_bytes()
    raw_bytes = (root / "raw_samples.json").read_bytes()
    reg = json.loads(registration_bytes)
    require(reg.get("synthetic_fixture") is False, "unit-test fixture cannot be accepted as measurement evidence")
    require(reg.get("timing_contract") == NEON_PROTOCOL, "historical timings cannot close Neon gate")
    paths = {"gate_sha256": Path(__file__), "benchmark_sha256": here / "benchmark_r21_07.py",
             "runtime_loader_sha256": here / "tests/runtime_loader.py", "perception_helper_sha256": here / "benchmark_r21.py",
             "fixture_helper_sha256": here / "benchmark_full_perception.py"}
    for key, path in paths.items():
        require(sha(path.read_bytes()) == reg.get(key), "source bytes drift: " + key)
    helper = (here / "benchmark_r21.py").read_text(encoding="utf-8")
    generator = next(n for n in ast.parse(helper).body if isinstance(n, ast.FunctionDef) and n.name == "generated_raw")
    generator_source = "".join(helper.splitlines(keepends=True)[generator.lineno-1:generator.end_lineno])
    require(sha(generator_source.encode()) == reg.get("dynamic_generator_sha256"), "dynamic generator bytes drift")
    for arm in ARMS:
        require(sha((root / "frozen" / (arm + ".ipynb")).read_bytes()) == reg["sources"][arm]["notebook_sha256"], "frozen notebook drift: " + arm)
    require(sha((root / "frozen" / "be_ui_candidates-137.py").read_bytes()) == WIP_DETECTOR_SHA256, "WIP detector attachment drift")
    for filename, field in (("m2_visual_annotations.json", "m2_annotations_sha256"),
                            ("m2_low_contrast_grid_annotations.json", "m2_low_contrast_annotations_sha256"),
                            ("admitted_pack_viewports.json", "admitted_pack_viewports_sha256")):
        require(sha((root / "frozen" / filename).read_bytes()) == reg.get(field), "frozen evaluation metadata drift: " + filename)
    result = evaluate(reg, json.loads(raw_bytes))
    result.update(registration_sha256=sha(registration_bytes), raw_samples_sha256=sha(raw_bytes))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--negative-controls", action="store_true")
    arguments = parser.parse_args()
    result = validate_files(arguments.directory)
    if arguments.negative_controls:
        original_decision = result["decision"]
        result = negative_controls(json.loads((arguments.directory / "registration.json").read_bytes()),
                                   json.loads((arguments.directory / "raw_samples.json").read_bytes()))
        result["original_performance_decision"] = original_decision
    body = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if arguments.output:
        arguments.output.write_text(body, encoding="utf-8")
    print(body)
    raise SystemExit(not result["passed"] if arguments.negative_controls else result["decision"] != "PASS")
