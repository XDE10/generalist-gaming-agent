"""Wave 18 paired Gemma BF16 smoke and promotion gate.

Run --dry-run-synthetic for the CPU contract. On G4, --live takes local model
and assistant snapshots, --asset-lock, and --cases. The lock has model and
assistant entries, each with model_id, revision, and files (relative path to
SHA-256). Lock the complete contents of each snapshot before packing it.

The cases JSON is an array of {id, prompt, images, truth_roles} objects.
Each case carries three local image paths relative to the cases JSON. The
prompt is the public compiler input and truth_roles maps visible marks to
their expected roles. Both workers read the same hashed cases and images.

An optional --gameplay-evidence JSON contains off/on objects. Each includes
the arm's reported identity, paired unseen-family runs (game_id, run_id,
seed, family_component, normalized_score), and the per-arm evidence fields
validated in gameplay_gate(). Save a smoke report to obtain the identities.
Use zero for measured zero overhead. Fixed overhead includes required mount,
hash, and teardown work outside the measured cold start and game clock.
Live exits 1 on no-go, including a smoke run without gameplay evidence.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import importlib.metadata
import io
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Thread
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.game_compiler import promotion_gate
from src.game_compiler.compiler import (
    DEFAULT_MAX_VISUAL_TOKENS,
    MAX_OUTPUT_TOKENS,
    POLICY_V2_THREE_SHOT_EXAMPLES,
    SYSTEM_PROMPT_POLICY_V2,
    _check_device_residency,
    _encode_visual_prompt,
    _load_offline_vlm,
    _TokenClock,
    _validate_compiled_policy,
    apply_native_template,
    decode_generated_output,
    decode_json_output,
    require_kaggle_blackwell,
)
from src.game_compiler.contracts import FrameStamp
from src.game_compiler.dsl import DSLValidationError, _no_duplicate_keys_hook, _reject_constant
from src.game_compiler.som import ALLOWED_ROLES, validate_cpg_eval_response

MODEL_ID = "google/gemma-4-26B-A4B-it"
MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
ASSISTANT_ID = f"{MODEL_ID}-assistant"
ASSISTANT_REVISION = "6e5aaaf4c42b98394530b8fda2e95cadd65c151c"
SNAPSHOTS = {
    "model": (MODEL_ID, MODEL_REVISION, 51_612_009_916),
    "assistant": (ASSISTANT_ID, ASSISTANT_REVISION, 839_427_840),
}
ARMS = ("off", "on")
GIB = 2**30
VRAM_HARD_GIB = 95
VRAM_PLANNING_GIB = 85
FPS, GRID_FRAMES = 20, 4
GAMES, GAME_SECONDS = 32, 600
HARD_WALL_S, PLANNING_WALL_S = 32_400, 30_600
REQUIRED_RESOURCES = (
    "cold_start_s", "resident_vram_gib", "peak_vram_gib", "peak_host_ram_gib",
)
SHARED_IDENTITY = (
    "model_id", "revision", "weights_sha256", "processor", "chat_template_sha256",
    "quantization", "engine_version", "engine_sha256", "runtime_sha256",
    "driver", "cuda", "gpu", "sm", "kv_dtype", "io_profile", "workload_sha256",
)
DRAFT_IDENTITY = ("draft_model", "draft_revision", "draft_sha256", "draft_tokens")
IO_PROFILE = f"3-rgb-images/visual<={DEFAULT_MAX_VISUAL_TOKENS}/output<={MAX_OUTPUT_TOKENS}/greedy/sdpa"
DRAFT_TOKENS = 3


class TokenClock(_TokenClock):
    """Record accepted chunks without counting the initial prompt tensor."""

    def __init__(self) -> None:
        super().__init__()
        self.chunks: list[int] = []

    def put(self, values: Any) -> None:
        before = self.count
        super().put(values)
        if self.count > before:
            self.chunks.append(self.count - before)


def token_clock_self_test() -> dict:
    clock = TokenClock()
    clock.put([[99, 98, 97, 96, 95]])
    clock.put([[1, 2, 3]])
    clock.put([[4]])
    return {"chunks": clock.chunks, "output_tokens": clock.count,
            "pass": clock.chunks == [3, 1] and clock.count == 4 and clock.first is not None}


def validate_raw_output(raw: str, truth_roles: dict[str, str]) -> dict:
    """Validate raw policy JSON and visible roles with the repository validators."""
    try:
        doc = decode_json_output(raw)
    except DSLValidationError:
        return {"raw_json_ok": False, "schema_valid": False, "correct_roles": 0, "ttl_frames": None}

    roles = doc.get("roles", {})
    policy = doc.get("policy") if "policy" in doc else {k: v for k, v in doc.items() if k != "roles"}
    normalized = json.dumps({"policy": policy, "roles": roles})
    try:
        artifact = _validate_compiled_policy(raw, FrameStamp(0, 0, 0))
        valid = validate_cpg_eval_response(normalized, truth_roles)["schema_valid"]
        ttl = artifact.spec.ttl_frames
    except (DSLValidationError, ValueError, TypeError, OverflowError):
        valid, ttl = False, None
    return {
        "raw_json_ok": True,
        "schema_valid": valid,
        "correct_roles": sum(roles.get(mark) == role for mark, role in truth_roles.items()) if valid else 0,
        "ttl_frames": ttl if valid else None,
    }


def _positive(value: Any, *, zero: bool = False) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value) and (value >= 0 if zero else value > 0)
    except OverflowError:
        return False


def _hash_ok(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_keys_hook,
                      parse_constant=_reject_constant)


def _stats(values: list[float]) -> dict:
    return {"p50": promotion_gate.nearest_rank(values, .5),
            "p95": promotion_gate.nearest_rank(values, .95), "max": max(values, default=None)}


def _state_age(seconds: float) -> int:
    return GRID_FRAMES * math.ceil(FPS * seconds / GRID_FRAMES)


def _request_metrics(arm: dict, name: str, blocked: list[str]) -> tuple[dict, list[str]]:
    requests = arm.get("requests", [])
    if not isinstance(requests, list):
        requests = []
        blocked.append(f"invalid_request:{name}")
    ids, times, first_tokens, ages, recovery = [], [], [], [], []
    valid_rows = raw_json_rows = role_hits = role_count = covered_frames = total_frames = 0
    expired_before_use = 0
    multi_chunks = False
    for row in requests:
        if not isinstance(row, dict):
            blocked.append(f"invalid_request:{name}")
            continue
        case_id, elapsed, ttft = row.get("case_id"), row.get("compile_s"), row.get("ttft_s")
        chunks, output_tokens = row.get("chunks", []), row.get("output_tokens")
        truth, raw = row.get("truth_roles"), row.get("raw")
        if (not isinstance(case_id, str) or not case_id or case_id in ids or row.get("image_count") != 3
                or not _positive(elapsed) or not _positive(ttft) or ttft > elapsed
                or not isinstance(truth, dict) or not truth or not isinstance(raw, str)):
            blocked.append(f"invalid_request:{name}")
            continue
        ids.append(case_id)
        if (not isinstance(chunks, list) or not chunks or any(type(n) is not int or n < 1 for n in chunks)
                or type(output_tokens) is not int or sum(chunks) != output_tokens
                or output_tokens > MAX_OUTPUT_TOKENS or (name == "off" and max(chunks) > 1)):
            blocked.append(f"invalid_token_trace:{name}:{case_id}")
            continue
        multi_chunks |= max(chunks) > 1
        result = validate_raw_output(raw, truth)
        age = _state_age(elapsed)
        raw_json_rows += result["raw_json_ok"]
        role_count += len(truth)
        times.append(elapsed)
        first_tokens.append(ttft)
        if result["schema_valid"]:
            valid_rows += 1
            role_hits += result["correct_roles"]
            ages.append(age)
            if result["ttl_frames"] > age:
                recovery.append(age)
            else:
                expired_before_use += 1
        # Fixed 600-frame policy window. Shorter model TTLs only reduce coverage,
        # invalid outputs cover zero frames, and no result can extend the window.
        ttl = min(result["ttl_frames"] or 0, 600)
        covered_frames += max(0, ttl - age)
        total_frames += 600
    if not ids or valid_rows != len(requests):
        blocked.append(f"raw_schema_or_requests:{name}")
    if name == "on" and (not multi_chunks or not _positive(arm.get("assistant_forward_calls"))):
        blocked.append("mtp_execution_unproven")
    return {
        "compile_s": _stats(times), "ttft_s": _stats(first_tokens),
        "raw_json_valid": raw_json_rows, "raw_schema_valid": valid_rows, "requests": len(requests),
        "role_accuracy": role_hits / role_count if role_count else None,
        "state_age_frames": _stats(ages),
        "expired_before_use": expired_before_use,
        "effective_policy_coverage": covered_frames / total_frames if total_frames else None,
        "scene_shift_recovery_frames": _stats(recovery),
    }, ids


def project_wall_budget(cold_start_s: float, serial_overhead_s_per_game: float, fixed_overhead_s: float) -> dict:
    """Project one frozen route's wall time using only nonoverlapping costs."""
    game_clock = GAMES * GAME_SECONDS
    projection = game_clock + cold_start_s + serial_overhead_s_per_game * GAMES + fixed_overhead_s
    return {"projected_wall_s": projection, "serial_overhead_s_per_game": serial_overhead_s_per_game,
            "fixed_overhead_s": fixed_overhead_s, "hard_limit_pass": projection <= HARD_WALL_S,
            "planning_limit_pass": projection <= PLANNING_WALL_S}


def gameplay_gate(evidence: dict, arms: dict, blocked: list[str]) -> dict | None:
    """Use the repository paired score gate plus Wave 18 evidence requirements."""
    metrics = (
        "p0_p95_ms", "p0_p99_ms", "p0_max_ms", "p0_over_130ms_count", "run_frame_miss_rate",
        "last_action_wall_latency_p99_s", "effective_policy_coverage", "state_age_p95_frames",
        "scene_shift_recovery_p95_frames", "serial_overhead_s_per_game", "fixed_overhead_s",
        "peak_vram_gib", "peak_host_ram_gib", "generation_error_rate", "illegal_binding_rate",
        "hazard_miss_rate", "fatal_runtime_errors",
    )
    fractions = {"run_frame_miss_rate", "effective_policy_coverage", "generation_error_rate",
                 "illegal_binding_rate", "hazard_miss_rate"}
    counts = {"p0_over_130ms_count", "fatal_runtime_errors"}
    positive_metrics = {"p0_p95_ms", "p0_p99_ms", "p0_max_ms", "peak_vram_gib", "peak_host_ram_gib"}
    run_pairs, reports = {}, {}
    for name in ARMS:
        row = evidence.get(name, {})
        if not isinstance(row, dict):
            row = {}
        identity = arms[name].get("identity") or {}
        if not identity or row.get("identity") != identity:
            blocked.append(f"gameplay_identity_mismatch:{name}")
        for key in metrics:
            value = row.get(key)
            if not _positive(value, zero=key not in positive_metrics):
                blocked.append(f"missing_gameplay_metric:{name}:{key}")
            elif (key in fractions and value > 1) or (key in counts and type(value) is not int):
                blocked.append(f"invalid_gameplay_metric:{name}:{key}")
        p0 = [row.get(key) for key in ("p0_p95_ms", "p0_p99_ms", "p0_max_ms")]
        if all(_positive(value) for value in p0) and p0 != sorted(p0):
            blocked.append(f"invalid_gameplay_metric:{name}:p0_order")
        runs = row.get("runs", [])
        if not isinstance(runs, list) or not all(isinstance(run, dict) for run in runs):
            blocked.append(f"invalid_gameplay_run:{name}")
            runs = []
        run_pairs[name] = set()
        for run in runs:
            keys = ("game_id", "run_id", "family_component", "seed")
            if (not all(isinstance(run.get(key), str) and run[key].strip() for key in keys[:-1])
                    or type(run.get("seed")) is not int or not _positive(run.get("normalized_score"), zero=True)
                    or run["normalized_score"] > 1):
                blocked.append(f"invalid_gameplay_run:{name}")
                continue
            run_pairs[name].add(tuple(run[key] for key in keys))
        families = {key[2] for key in run_pairs[name]}
        if (len(run_pairs[name]) != len(runs) or len(families) < 8
                or any(len({key[3] for key in run_pairs[name] if key[2] == family}) < 2 for family in families)):
            blocked.append(f"insufficient_heldout_pairing:{name}")
        reports[name] = {**row, "runs": runs, "comparison_unit": identity}
    if run_pairs["off"] != run_pairs["on"]:
        blocked.append("gameplay_pair_mismatch")
    if any(reason.startswith(("missing_gameplay_metric", "invalid_gameplay_metric", "invalid_gameplay_run",
                              "insufficient_heldout_pairing", "gameplay_identity_mismatch", "gameplay_pair_mismatch"))
           for reason in blocked):
        return None
    base, candidate = reports["off"], reports["on"]
    if (candidate["p0_p95_ms"] >= 130 or any(candidate[key] > base[key] for key in (
            "p0_p95_ms", "p0_p99_ms", "p0_max_ms", "p0_over_130ms_count",
            "run_frame_miss_rate", "last_action_wall_latency_p99_s"))):
        blocked.append("p0_or_grid_regression")
    if (candidate["effective_policy_coverage"] < base["effective_policy_coverage"]
            or candidate["state_age_p95_frames"] > base["state_age_p95_frames"]
            or candidate["scene_shift_recovery_p95_frames"] > base["scene_shift_recovery_p95_frames"]):
        blocked.append("observed_async_regression")
    # Repository promotion uses per-game votes. Family component is the
    # vote here; individual game, run and seed are retained as paired keys.
    for row in reports.values():
        row["runs"] = [{**run, "game_id": run["family_component"],
                        "run_id": json.dumps([run["game_id"], run["run_id"]])} for run in row["runs"]]
    try:
        result = promotion_gate.decide(base, candidate, suite="wild")
    except (ValueError, TypeError, KeyError) as exc:
        blocked.append(f"invalid_gameplay_report:{exc}")
        return None
    score = result["scores"]
    ci = score["paired_bootstrap_95_ci"]
    if (not result["pairing"]["complete"] or not result["hard_gates"]["pass"]
            or score["mean_normalized_delta"] is None or score["mean_normalized_delta"] < 0
            or ci is None or ci[0] < promotion_gate.NONINFERIORITY_DELTA or result["archetypes"]["regressed"]):
        blocked.append("gameplay_quality_regression")
    observed_fields = ("effective_policy_coverage", "state_age_p95_frames", "scene_shift_recovery_p95_frames",
                       "p0_p95_ms", "p0_p99_ms", "p0_max_ms", "p0_over_130ms_count",
                       "run_frame_miss_rate", "last_action_wall_latency_p99_s", "peak_vram_gib", "peak_host_ram_gib")
    result["observed_metrics"] = {name: {key: row[key] for key in observed_fields} for name, row in reports.items()}
    result["observed_metrics"]["delta"] = {
        "effective_policy_coverage_pp": 100 * (candidate["effective_policy_coverage"] - base["effective_policy_coverage"]),
        "scene_shift_recovery_p95_frames_saved": base["scene_shift_recovery_p95_frames"] - candidate["scene_shift_recovery_p95_frames"],
    }
    return result


def build_paired_report(arms: dict, *, synthetic: bool = False, gameplay_evidence: dict | None = None) -> dict:
    blocked, advisory = [], []
    if gameplay_evidence is not None and not isinstance(gameplay_evidence, dict):
        blocked.append("invalid_paired_gameplay_evidence")
        gameplay_evidence = None
    identities, async_by_arm, case_ids = {}, {}, {}
    budget = {"games": GAMES, "seconds_per_game": GAME_SECONDS, "game_clock_s": GAMES * GAME_SECONDS,
              "decision_opportunities": GAMES * GAME_SECONDS * FPS // GRID_FRAMES,
              "hard_limit_s": HARD_WALL_S, "planning_limit_s": PLANNING_WALL_S,
              "serial_headroom_s": HARD_WALL_S - GAMES * GAME_SECONDS}
    for name in ARMS:
        arm = arms.get(name)
        arm = arm if isinstance(arm, dict) else {}
        identity, resources = arm.get("identity"), arm.get("resources")
        identities[name] = identity = identity if isinstance(identity, dict) else {}
        resources = resources if isinstance(resources, dict) else {}
        evidence = (gameplay_evidence or {}).get(name)
        evidence = evidence if isinstance(evidence, dict) else {}
        if arm.get("error") or arm.get("offline_empty_cache") is not True:
            blocked.append(f"offline_cold_start_unproven:{name}")
        for field in SHARED_IDENTITY + DRAFT_IDENTITY:
            value = identity.get(field)
            if not (type(value) is int if field == "draft_tokens" else isinstance(value, str) and value.strip()):
                blocked.append(f"missing_identity:{name}:{field}")
            elif field.endswith("_sha256") and field != "draft_sha256" and not _hash_ok(value):
                blocked.append(f"invalid_identity:{name}:{field}")
        if any(identity.get(key) != value for key, value in (
                ("model_id", MODEL_ID), ("revision", MODEL_REVISION), ("quantization", "bf16"),
                ("kv_dtype", "bf16"), ("io_profile", IO_PROFILE))):
            blocked.append(f"unexpected_backbone:{name}")
        expected_draft = (ASSISTANT_ID, ASSISTANT_REVISION, DRAFT_TOKENS) if name == "on" else ("none", "none", 0)
        if ((identity.get("draft_model"), identity.get("draft_revision"), identity.get("draft_tokens")) != expected_draft
                or identity.get("mtp_enabled") is not (name == "on")
                or (name == "on" and not _hash_ok(identity.get("draft_sha256")))
                or (name == "off" and identity.get("draft_sha256") != "none")):
            blocked.append(f"invalid_mtp_identity:{name}")
        for key in REQUIRED_RESOURCES:
            if not _positive(resources.get(key)):
                blocked.append(f"missing_resource:{name}:{key}")
        resident, peak = resources.get("resident_vram_gib"), resources.get("peak_vram_gib")
        if _positive(resident) and _positive(peak) and resident > peak:
            blocked.append(f"inconsistent_vram:{name}")
        observed = evidence.get("peak_vram_gib")
        known_vram = [v for v in (resident, peak, observed) if _positive(v)]
        if known_vram and max(known_vram) > VRAM_HARD_GIB:
            blocked.append(f"vram_cap:{name}")
        if known_vram and max(known_vram) > VRAM_PLANNING_GIB:
            advisory.append(f"vram_planning_advisory:{name}")

        async_by_arm[name], case_ids[name] = _request_metrics(arm, name, blocked)
        overhead = evidence if gameplay_evidence else (arm.get("serial_costs", {}) if synthetic else {})
        serial, fixed = overhead.get("serial_overhead_s_per_game"), overhead.get("fixed_overhead_s")
        if not all(_positive(value, zero=True) for value in (resources.get("cold_start_s"), serial, fixed)):
            blocked.append(f"missing_wall_budget_evidence:{name}")
            budget[name] = None
        else:
            budget[name] = project_wall_budget(resources["cold_start_s"], serial, fixed)
            if not budget[name]["hard_limit_pass"]:
                blocked.append(f"wall_hard_limit:{name}")
            if not budget[name]["planning_limit_pass"]:
                blocked.append(f"wall_planning_limit:{name}")

    if any(identities["off"].get(field) != identities["on"].get(field) for field in SHARED_IDENTITY):
        blocked.append("same_backbone_identity_mismatch")
    if case_ids["off"] != case_ids["on"]:
        blocked.append("request_pair_mismatch")
    base, candidate = (async_by_arm[name] for name in ARMS)
    p50, p95 = candidate["compile_s"]["p50"], candidate["compile_s"]["p95"]
    if p50 is None or p95 is None or p50 > 2.5 or p95 > 3 or base["compile_s"]["p95"] is None or p95 >= base["compile_s"]["p95"]:
        blocked.append("compile_latency_target")
    if (candidate["role_accuracy"] is None or base["role_accuracy"] is None
            or candidate["role_accuracy"] < base["role_accuracy"]):
        blocked.append("role_accuracy_regression")
    base_cov, on_cov = base["effective_policy_coverage"], candidate["effective_policy_coverage"]
    base_recovery, on_recovery = (row["scene_shift_recovery_frames"]["p95"] for row in (base, candidate))
    async_by_arm["delta"] = {
        "effective_policy_coverage_pp": (on_cov - base_cov) * 100 if None not in (base_cov, on_cov) else None,
        "scene_shift_recovery_frames_saved": base_recovery - on_recovery if None not in (base_recovery, on_recovery) else None,
    }
    async_by_arm["basis"] = "zero_queue_projection_on_20fps_grid_with_600_frame_policy_windows"
    self_test = token_clock_self_test()
    if not self_test["pass"]:
        blocked.append("token_clock_self_test_failed")
    gameplay = None
    if synthetic:
        blocked.append("synthetic_evidence")
    if not gameplay_evidence:
        blocked.append("missing_paired_gameplay_evidence")
    elif all(isinstance(arms.get(name), dict) for name in ARMS):
        gameplay = gameplay_gate(gameplay_evidence, arms, blocked)
    return {
        "schema_version": "wave18_gemma_mtp_paired_v1", "synthetic": synthetic, "arms": arms,
        "token_clock_self_test": self_test, "async_benefit": async_by_arm, "wall_budget": budget,
        "vram_limits_gib": {"hard": VRAM_HARD_GIB, "planning_advisory": VRAM_PLANNING_GIB},
        "gameplay_gate": gameplay,
        "promotion": {"promote": not blocked, "blocked_by": sorted(set(blocked)), "advisories": advisory},
    }


def synthetic_arms() -> dict:
    policy = json.loads(POLICY_V2_THREE_SHOT_EXAMPLES[0][1])
    truth = {"m1": "hero"}
    raw = json.dumps({**policy, "roles": truth})
    shared = dict.fromkeys(SHARED_IDENTITY, _digest("synthetic"))
    shared.update(model_id=MODEL_ID, revision=MODEL_REVISION, quantization="bf16", kv_dtype="bf16", io_profile=IO_PROFILE)
    return {
        name: {
            "identity": {**shared, "mtp_enabled": enabled, "draft_model": ASSISTANT_ID if enabled else "none",
                         "draft_revision": ASSISTANT_REVISION if enabled else "none",
                         "draft_sha256": _digest("assistant") if enabled else "none",
                         "draft_tokens": DRAFT_TOKENS if enabled else 0},
            "resources": {"cold_start_s": 12.0 if enabled else 10.3, "resident_vram_gib": 50 if enabled else 49.23,
                          "peak_vram_gib": 54 if enabled else 52, "peak_host_ram_gib": 8},
            "offline_empty_cache": True, "assistant_forward_calls": 2 if enabled else 0,
            "serial_costs": {"serial_overhead_s_per_game": 10, "fixed_overhead_s": 30},
            "requests": [{"case_id": "three-frame-fixture", "image_count": 3, "compile_s": 2.5 if enabled else 6.18,
                          "ttft_s": .2566, "chunks": [3, 1] if enabled else [1, 1, 1, 1],
                          "output_tokens": 4, "raw": raw, "truth_roles": truth}],
        } for name, enabled in (("off", False), ("on", True))
    }


def _asset_identity(path: Path, lock: dict, kind: str) -> str:
    model_id, revision, weight_bytes = SNAPSHOTS[kind]
    files = lock.get("files")
    if lock.get("model_id") != model_id or lock.get("revision") != revision or not isinstance(files, dict):
        raise ValueError(f"{kind} lock must identify the pinned snapshot")
    actual = {item.relative_to(path).as_posix(): item for item in path.rglob("*") if item.is_file()}
    if (set(actual) != set(files) or "config.json" not in files
            or sum(item.stat().st_size for name, item in actual.items() if name.endswith(".safetensors")) != weight_bytes):
        raise ValueError(f"{kind} mount differs from the complete pinned safetensors snapshot")
    for name, item in actual.items():
        if not _hash_ok(files[name]) or _file_sha(item) != files[name]:
            raise ValueError(f"{kind} asset hash mismatch: {name}")
    return _digest(files)


def _load_cases(path: Path) -> list[dict]:
    rows = _read_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError("cases must be a nonempty JSON array")
    cases, ids = [], set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("case must be an object")
        case_id, prompt, images, truth = (row.get(key) for key in ("id", "prompt", "images", "truth_roles"))
        if (not isinstance(case_id, str) or not case_id.strip() or case_id in ids
                or not isinstance(prompt, str) or not prompt.strip()
                or not isinstance(images, list) or len(images) != 3
                or not all(isinstance(image, str) and image.strip() for image in images)
                or not isinstance(truth, dict) or not truth
                or not all(re.fullmatch(r"\S{1,512}", mark) and isinstance(role, str) and role in ALLOWED_ROLES
                           for mark, role in truth.items())):
            raise ValueError(f"invalid three-image case: {case_id!r}")
        ids.add(case_id)
        image_paths = [(path.parent / image).resolve(strict=True) for image in images]
        cases.append({"id": case_id, "prompt": prompt, "truth_roles": truth,
                      "images": [{"path": str(p), "sha256": _file_sha(p)} for p in image_paths]})
    return cases


def _disable_network() -> None:
    """Block IPv4/IPv6 socket creation in the Linux worker and its descendants."""
    if sys.platform != "linux":
        raise RuntimeError("live offline workers require Linux")
    lib = ctypes.CDLL("libseccomp.so.2")

    class ArgCompare(ctypes.Structure):
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int),
                    ("datum_a", ctypes.c_uint64), ("datum_b", ctypes.c_uint64)]

    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_attr_set.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint, ctypes.POINTER(ArgCompare),
    ]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("could not initialize the offline worker filter")
    try:
        if lib.seccomp_attr_set(ctx, 4, 1) != 0:  # SCMP_FLTATR_CTL_TSYNC
            raise RuntimeError("could not enable offline filtering across worker threads")
        syscall = lib.seccomp_syscall_resolve_name(b"socket")
        for family in (socket.AF_INET, socket.AF_INET6):
            compare = ArgCompare(0, 4, family, 0)  # SCMP_CMP_EQ on the socket domain
            if syscall < 0 or lib.seccomp_rule_add_array(ctx, 0x00050000 | errno.EPERM, syscall, 1,
                                                         ctypes.byref(compare)) != 0:
                raise RuntimeError("could not configure the offline worker filter")
        if lib.seccomp_load(ctx) != 0:
            raise RuntimeError("could not activate the offline worker filter")
    finally:
        lib.seccomp_release(ctx)
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            with socket.socket(family, socket.SOCK_STREAM):
                raise RuntimeError("offline socket check allowed network access")
        except OSError as exc:
            if exc.errno != errno.EPERM:
                raise


def _worker_identity(inputs: dict, model: Any, assistant: Any, processor: Any, torch: Any, gpu: dict) -> dict:
    import transformers

    # Package RECORD fingerprints the installed wheel inventory. Hash the actual
    # exercised generation/model sources and CUDA-bearing runtime binaries too.
    tf_root = Path(transformers.__file__).parent
    sources = [tf_root / name for name in (
        "generation/utils.py", "generation/candidate_generator.py",
        "models/gemma4/modeling_gemma4.py", "models/gemma4/processing_gemma4.py",
        "models/gemma4_assistant/modeling_gemma4_assistant.py",
    )]
    versions = {}
    for package in ("transformers", "torch", "accelerate", "safetensors", "tokenizers", "Pillow"):
        dist = importlib.metadata.distribution(package)
        record = dist.read_text("RECORD")
        if not record:
            raise RuntimeError(f"missing wheel RECORD for {package}")
        versions[package] = [dist.version, hashlib.sha256(record.encode()).hexdigest()]
    cuda_lib = Path(torch.__file__).parent / "lib/libtorch_cuda.so"
    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        timeout=8, check=True, capture_output=True, text=True,
    ).stdout.split()
    if len(set(driver)) != 1 or not torch.version.cuda:
        raise RuntimeError("missing or ambiguous GPU driver/CUDA version")
    enabled = assistant is not None
    return {
        "model_id": MODEL_ID, "revision": MODEL_REVISION, "weights_sha256": inputs["model_sha"],
        "processor": _digest([inputs["model_sha"], type(processor).__name__]),
        "chat_template_sha256": _digest(processor.chat_template),
        "quantization": "bf16", "engine_version": f"transformers/{transformers.__version__}",
        "engine_sha256": _digest({str(p.relative_to(tf_root)): _file_sha(p) for p in sources}),
        "runtime_sha256": _digest([versions, _file_sha(cuda_lib), _file_sha(Path(torch._C.__file__)),
                                   _file_sha(Path(__file__)), torch.__config__.show(),
                                   model.config.get_text_config()._attn_implementation,
                                   model.generation_config.to_diff_dict()]),
        "driver": driver[0], "cuda": torch.version.cuda, "gpu": gpu["name"],
        "sm": ".".join(map(str, gpu["capability"])), "kv_dtype": "bf16",
        "io_profile": IO_PROFILE, "workload_sha256": inputs["workload_sha"],
        "mtp_enabled": enabled, "draft_model": ASSISTANT_ID if enabled else "none",
        "draft_revision": ASSISTANT_REVISION if enabled else "none",
        "draft_sha256": inputs["assistant_sha"] if enabled else "none", "draft_tokens": DRAFT_TOKENS if enabled else 0,
    }


def _compile_case(case: dict, model: Any, assistant: Any, processor: Any, torch: Any) -> dict:
    from PIL import Image

    started = time.perf_counter()
    images = []
    for asset in case["images"]:
        encoded = Path(asset["path"]).read_bytes()
        if hashlib.sha256(encoded).hexdigest() != asset["sha256"]:
            raise RuntimeError(f"paired case image changed: {case['id']}")
        with Image.open(io.BytesIO(encoded)) as image:
            images.append(image.convert("RGB"))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_POLICY_V2},
        {"role": "user", "content": [*({"type": "image"} for _ in images),
                                     {"type": "text", "text": case["prompt"]}]},
    ]
    prompt = apply_native_template(processor, messages, "gemma4")
    encoded, visual = _encode_visual_prompt(processor, model, prompt, images, DEFAULT_MAX_VISUAL_TOKENS)
    encoded = encoded.to("cuda:0")
    clock = TokenClock()
    options = {"assistant_model": assistant} if assistant is not None else {}
    with torch.inference_mode():
        generated = model.generate(**encoded, max_new_tokens=MAX_OUTPUT_TOKENS, do_sample=False,
                                   use_cache=True, num_beams=1, streamer=clock, **options)
    tokens = generated[:, encoded["input_ids"].shape[-1]:]
    raw = decode_generated_output(processor, model, tokens)
    torch.cuda.synchronize()
    raw_valid = validate_raw_output(raw, case["truth_roles"])["schema_valid"]
    return {
        "case_id": case["id"], "image_count": len(images), "compile_s": time.perf_counter() - started,
        "ttft_s": clock.first - started if clock.first is not None else None,
        "chunks": clock.chunks, "output_tokens": tokens.shape[-1],
        "input_tokens": visual.input_tokens, "visual_tokens": visual.visual_tokens,
        "image_sizes": visual.image_sizes, "raw": raw, "raw_schema_valid": raw_valid,
        "truth_roles": case["truth_roles"],
    }


def _worker(inputs: dict) -> dict:
    import resource

    _disable_network()
    import torch
    from transformers import AutoModelForCausalLM

    gpu = require_kaggle_blackwell(torch)
    baseline_free, total = torch.cuda.mem_get_info()
    baseline_used = total - baseline_free
    if baseline_used > 2 * GIB:
        raise RuntimeError("visible Blackwell GPU must be dedicated to this run")
    torch.cuda.set_per_process_memory_fraction(min(1.0, (VRAM_HARD_GIB * GIB - baseline_used) / total))
    torch.cuda.reset_peak_memory_stats()
    stop = Event()
    samples, probe_errors = [baseline_used], []

    def sample() -> int:
        free, capacity = torch.cuda.mem_get_info()
        used = capacity - free
        samples.append(used)
        peak = max(used, baseline_used + torch.cuda.max_memory_reserved())
        if peak > VRAM_HARD_GIB * GIB:
            raise RuntimeError("95 GiB VRAM hard cap exceeded")
        return used

    def monitor() -> None:
        while not stop.wait(.05):
            try:
                sample()
            except (RuntimeError, OSError) as exc:
                probe_errors.append(str(exc))
                return

    thread = Thread(target=monitor, name="paired-vram-sampler", daemon=True)
    thread.start()
    assistant = None
    assistant_forward_calls = 0

    def count_forward(*_args: Any) -> None:
        nonlocal assistant_forward_calls
        assistant_forward_calls += 1

    try:
        processor, model, _ = _load_offline_vlm(Path(inputs["model_dir"]), torch, quantization="bf16")
        if model.config.model_type != "gemma4":
            raise RuntimeError("pinned target did not load as Gemma 4")
        if inputs["mtp_enabled"]:
            assistant = AutoModelForCausalLM.from_pretrained(
                inputs["assistant_dir"], dtype=torch.bfloat16, device_map={"": 0},
                local_files_only=True, trust_remote_code=False, use_safetensors=True,
            ).eval()
            if assistant.config.model_type != "gemma4_assistant" or assistant.get_input_embeddings().weight.dtype != torch.bfloat16:
                raise RuntimeError("pinned assistant did not load as Gemma 4 Assistant BF16")
            _check_device_residency(assistant)
            assistant.generation_config.num_assistant_tokens = DRAFT_TOKENS
            assistant.generation_config.num_assistant_tokens_schedule = "constant"
            assistant.register_forward_pre_hook(count_forward)
        # The native loader selects SDPA for this frozen profile.
        if any(item.config.get_text_config()._attn_implementation != "sdpa"
               for item in (model, assistant) if item is not None):
            raise RuntimeError("live profile requires SDPA")
        torch.cuda.synchronize()
        resident = sample() / GIB
        cold = _compile_case(inputs["cases"][0], model, assistant, processor, torch)
        cold_start_s = time.monotonic() - inputs["launch_monotonic"]
        if (not cold["raw_schema_valid"] or not cold["chunks"] or sum(cold["chunks"]) != cold["output_tokens"]
                or not _positive(cold["ttft_s"]) or cold["ttft_s"] > cold["compile_s"]):
            raise RuntimeError("first cold three-image compile failed raw schema or streaming checks")
        requests = []
        for case in inputs["cases"]:
            if probe_errors:
                raise RuntimeError(probe_errors[0])
            requests.append(_compile_case(case, model, assistant, processor, torch))
            sample()
    finally:
        stop.set()
        thread.join()
    if probe_errors:
        raise RuntimeError(probe_errors[0])

    identity = _worker_identity(inputs, model, assistant, processor, torch, gpu)
    return {
        "identity": identity, "gpu": gpu, "offline_empty_cache": True,
        "cold_request": cold, "requests": requests, "assistant_forward_calls": assistant_forward_calls,
        "resources": {
            "cold_start_s": cold_start_s, "resident_vram_gib": resident,
            "peak_vram_gib": max(max(samples), baseline_used + torch.cuda.max_memory_reserved()) / GIB,
            "peak_host_ram_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB,
        },
    }


def _run_live(args: argparse.Namespace) -> dict:
    if sys.platform != "linux":
        raise ValueError("--live requires a Linux Blackwell G4 environment")
    snapshots = {"model": args.model_dir.resolve(strict=True), "assistant": args.assistant_dir.resolve(strict=True)}
    lock = _read_json(args.asset_lock)
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="paired-asset-verify") as pool:
        hashes = {kind: pool.submit(_asset_identity, snapshot, lock[kind], kind)
                  for kind, snapshot in snapshots.items()}
        case_future = pool.submit(_load_cases, args.cases.resolve(strict=True))
        asset_sha = {kind: future.result() for kind, future in hashes.items()}
        cases = case_future.result()
    # File paths are host-specific. Hash the bytes read by both arms and the
    # request profile, preserving the order of cases and their three frames.
    workload = [{**case, "images": [asset["sha256"] for asset in case["images"]]} for case in cases]
    common = {"model_dir": str(snapshots["model"]), "assistant_dir": str(snapshots["assistant"]),
              "model_sha": asset_sha["model"], "assistant_sha": asset_sha["assistant"], "cases": cases,
              "workload_sha": _digest([IO_PROFILE, SYSTEM_PROMPT_POLICY_V2, workload])}
    arms = {}
    # Own the only GPU sequentially. Every arm starts in a new process with
    # empty application caches. The host filesystem page cache is shared.
    with tempfile.TemporaryDirectory(prefix="wave18-paired-", dir=args.scratch_dir) as folder:
        for name in ARMS:
            root = Path(folder) / name
            root.mkdir()
            cache = root / "cache"
            cache.mkdir()
            env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false"}
            for var in ("HF_HOME", "HF_HUB_CACHE", "HF_ASSETS_CACHE", "XDG_CACHE_HOME", "CUDA_CACHE_PATH",
                        "TRITON_CACHE_DIR", "TORCH_HOME", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR"):
                env[var] = str(cache / var.lower())
            request, result = root / "request.json", root / "result.json"
            request.write_text(json.dumps({**common, "mtp_enabled": name == "on",
                                           "launch_monotonic": time.monotonic()}), encoding="utf-8")
            try:
                with (root / "worker.log").open("w", encoding="utf-8") as log:
                    proc = subprocess.run(
                        [sys.executable, str(Path(__file__).resolve()), "--_worker", str(request), str(result)],
                        env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        timeout=args.timeout_s, check=False,
                    )
                if proc.returncode == 0 and result.is_file():
                    arms[name] = _read_json(result)
                else:
                    with (root / "worker.log").open("rb") as log:
                        log.seek(max(0, log.seek(0, os.SEEK_END) - 3000))
                        arms[name] = {"error": log.read().decode("utf-8", errors="replace").strip()
                                      or f"worker exited {proc.returncode}"}
            except subprocess.TimeoutExpired:
                arms[name] = {"error": f"offline worker exceeded {args.timeout_s:g}s"}
    return arms


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 3 and argv[0] == "--_worker":
        result = _worker(_read_json(Path(argv[1])))
        Path(argv[2]).write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run-synthetic", action="store_true")
    modes.add_argument("--live", action="store_true", help="run two fresh offline Transformers workers on one G4")
    for option in ("model-dir", "assistant-dir", "asset-lock", "cases", "gameplay-evidence", "report", "scratch-dir"):
        parser.add_argument(f"--{option}", type=Path)
    parser.add_argument("--timeout-s", type=float, default=900, help="per-arm timeout")
    args = parser.parse_args(argv)
    if args.live and not all((args.model_dir, args.assistant_dir, args.asset_lock, args.cases)):
        parser.error("--live requires --model-dir, --assistant-dir, --asset-lock and --cases")
    if not _positive(args.timeout_s):
        parser.error("--timeout-s must be a finite positive number")
    if any(path and path.resolve().is_relative_to((ROOT / "data").resolve())
           for path in (args.report, args.scratch_dir)):
        parser.error("report and scratch paths must be outside data/")
    if args.report and args.report.exists():
        parser.error("--report must be a new file")
    try:
        gameplay = _read_json(args.gameplay_evidence) if args.gameplay_evidence else None
        arms = _run_live(args) if args.live else synthetic_arms()
        report = build_paired_report(arms, synthetic=args.dry_run_synthetic, gameplay_evidence=gameplay)
        report["cold_start_scope"] = "fresh_process_and_application_caches_through_first_three_image_request"
        rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        if args.report:
            with args.report.open("x", encoding="utf-8") as output:
                output.write(rendered + "\n")
        print(rendered)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, DSLValidationError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0 if args.dry_run_synthetic or report["promotion"]["promote"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
