"""Train and evaluate the shadow role/risk head on offline source-teacher shards."""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.game_compiler.learned_evidence import (
    ACTION_DIM, ACTION_KEYS, EFFECTS, RISK_EVENTS, ROLES, RoleControllabilityRiskNet,
    _atomic_write, export_verified_checkpoint, reject_private_fields, resolve_device,
)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _keys(obj, allowed):
    if not isinstance(obj, dict) or obj.keys() - set(allowed.split()):
        raise ValueError("unexpected field in public observation shard")


def _read_frame(blob, hw):
    from PIL import Image

    height, width = hw
    with Image.open(io.BytesIO(base64.b64decode(blob, validate=True))) as source:
        if source.format not in {"PNG", "JPEG", "WEBP"} or source.width * source.height > 16_777_216:
            raise ValueError("invalid public image format or dimensions")
        scale = min(width / source.width, height / source.height)
        size = (max(1, round(source.width * scale)), max(1, round(source.height * scale)))
        offset = ((width - size[0]) // 2, (height - size[1]) // 2)
        canvas = Image.new("RGB", (width, height))
        canvas.paste(source.convert("RGB").resize(size, Image.Resampling.BILINEAR), offset)
    return np.asarray(canvas).transpose(2, 0, 1).copy(), size, offset


def _screen_box(values):
    box = np.asarray(values, dtype=np.float32)
    if (box.shape != (4,) or not np.isfinite(box).all() or (box < 0).any()
            or (box[2:] <= 0).any() or (box[:2] + box[2:] > 1.000001).any()):
        raise ValueError("invalid normalized screen box")
    return box


def _student_inputs(row, hw, max_candidates):
    _keys(row, "window_id sample_id student_input frame_blobs")
    view = row["student_input"]
    _keys(view, "rgb_frames frame_offsets viewport_wh fps actual_exposure official_control_text candidate_geometry")
    offsets, refs, blobs = view["frame_offsets"], view["rgb_frames"], row["frame_blobs"]
    if (len(offsets) != len(refs) or len(refs) < 2 or offsets[-1] != 0
            or any(type(step) is not int for step in offsets)
            or any(a >= b for a, b in zip(offsets, offsets[1:]))
            or any(type(ref) is not int or not 0 <= ref < len(blobs) for ref in refs)):
        raise ValueError("invalid RGB references or future frame offsets")
    prev, prev_size, _ = _read_frame(blobs[refs[-2]], hw)
    curr, size, offset = _read_frame(blobs[refs[-1]], hw)
    if prev_size != size:
        raise ValueError("frame pair has inconsistent letterbox geometry")
    scale = np.array(size, dtype=np.float32) / np.array(hw[::-1], dtype=np.float32)
    shift = np.array(offset, dtype=np.float32) / np.array(hw[::-1], dtype=np.float32)

    action = np.zeros(ACTION_DIM, dtype=np.float32)
    action[len(ACTION_KEYS):len(ACTION_KEYS) + 2] = -1  # Pointer absent.
    last_end, latest = -math.inf, None
    for exposure in view.get("actual_exposure", []):
        _keys(exposure, "start_frame_offset end_frame_offset keys buttons pointer_norm receipt_ok dropped")
        start, end = exposure["start_frame_offset"], exposure["end_frame_offset"]
        if type(start) is not int or type(end) is not int or not last_end <= start <= end <= 0:
            raise ValueError("invalid or future action exposure")
        last_end, latest = end, exposure
    if latest is not None and latest["receipt_ok"] is True and latest["dropped"] is False:
        action[:len(ACTION_KEYS)] = [key in latest["keys"] for key in ACTION_KEYS]
        if latest["pointer_norm"] is not None:
            xy = np.asarray(latest["pointer_norm"], dtype=np.float32)
            if xy.shape != (2,) or not ((0 <= xy) & (xy <= 1)).all():
                raise ValueError("invalid public pointer geometry")
            action[len(ACTION_KEYS):len(ACTION_KEYS) + 2] = xy * scale + shift
        action[-2:] = bool(latest["buttons"]), 1

    geometry = view.get("candidate_geometry", [])
    boxes = np.zeros((min(len(geometry), max_candidates), 6), dtype=np.float32)
    for index, candidate in enumerate(geometry[:max_candidates]):
        _keys(candidate, "bbox_norm vx vy")
        boxes[index, :4] = _screen_box(candidate["bbox_norm"])
        boxes[index, 4:] = candidate.get("vx", 0), candidate.get("vy", 0)
    if not np.isfinite(boxes).all():
        raise ValueError("nonfinite public candidate velocity")
    aligned = boxes.copy()
    aligned[:, :2] = aligned[:, :2] * scale + shift
    aligned[:, 2:4] *= scale
    aligned[:, 4:] *= scale
    return prev, curr, aligned, action, boxes[:, :4]


def _iou(box, boxes):
    overlap = (np.minimum(box[:2] + box[2:], boxes[:, :2] + boxes[:, 2:])
               - np.maximum(box[:2], boxes[:, :2])).clip(0).prod(axis=1)
    return overlap / (box[2:].prod() + boxes[:, 2:].prod(axis=1) - overlap)


def _private_labels(row, boxes, horizons):
    target = row["private_target"]
    roles = np.full(len(boxes), -1, dtype=np.int64)
    control = np.full((len(boxes), 1 + len(EFFECTS)), -1, dtype=np.float32)
    risks = np.full((len(horizons), len(RISK_EVENTS)), -1, dtype=np.float32)
    score = np.full(len(horizons), -1, dtype=np.int64)

    entity_rows = target.get("entities", [])
    if any(entity.get("frame_offset", 0) > 0 for entity in entity_rows):
        raise ValueError("future entity in teacher role labels")
    visible = [(entity["role"], _screen_box(entity["bbox_norm"])) for entity in entity_rows
               if entity.get("frame_offset", 0) == 0 and entity.get("visible") is True
               and entity.get("label_observable") is True and entity.get("role") in ROLES]
    if len(boxes) and visible:
        # Match only public proposals. The oracle boxes never become model inputs.
        overlaps = np.stack([_iou(box, boxes) for _, box in visible], axis=1)
        matches = sorted(zip(*np.nonzero(overlaps >= 0.5)), key=lambda pair: -overlaps[pair])
        seen_candidates, seen_entities = set(), set()
        effect = target.get("effect", {})
        valid_effect = effect.get("eligible") is True and effect.get("causal_confidence", 0) > 0
        effect_types = {name.casefold() for name in effect.get("kind_multihot", [])}
        unique_hero = sum(role == "hero" for role, _ in visible) == 1
        for candidate, entity in matches:
            if candidate in seen_candidates or entity in seen_entities:
                continue
            seen_candidates.add(candidate)
            seen_entities.add(entity)
            role = visible[entity][0]
            roles[candidate] = ROLES.index(role)
            # This collector labels a verified intervention on the single hero.
            if role == "hero" and unique_hero and valid_effect:
                control[candidate, 0] = effect.get("controllable", bool(effect_types))
                control[candidate, 1:] = [name in effect_types for name in EFFECTS]

    baseline = {}
    sibling = row["meta"].get("rollout_branch_group")
    records = target.get("counterfactuals", [])
    for record in records:
        if record.get("sibling_group_id", sibling) != sibling:
            raise ValueError("counterfactual crossed its sibling group")
        if (record.get("legal") is True and record.get("state_match") is True
                and record.get("action_program", {}).get("steps") == []):
            baseline[record["horizon_frames"]] = record
    risk_by_horizon = target.get("risk_by_horizon", {})
    for i, horizon in enumerate(horizons):
        record = baseline.get(horizon, {})
        risk = risk_by_horizon.get(str(horizon), record.get("death"))
        if not records or record:
            event_labels = risk if isinstance(risk, dict) else {"failure": risk}
            for j, event in enumerate(RISK_EVENTS):
                value = event_labels.get(event)
                if type(value) in (bool, int, float) and 0 <= value <= 1:
                    risks[i, j] = value
        delta = record.get("delta_raw_score")
        if type(delta) in (int, float) and math.isfinite(delta):
            score[i] = int(delta > 0) - int(delta < 0) + 1
    return roles, control, risks, score


@dataclass(frozen=True)
class _Window:
    student_offset: int
    truth_offset: int
    family: str


def _join_id(row):
    identity = row["window_id"], row["sample_id"]
    if not all(isinstance(key, str) and re.fullmatch(r"[a-f0-9-]{32,36}", key) for key in identity):
        raise ValueError("invalid opaque window or sample ID")
    return identity


def _index_shards(student_path, truth_path):
    truth_index, split_groups, sources, locks, lock_counts = {}, {}, set(), defaultdict(set), defaultdict(int)
    shard_hashes = {}
    with truth_path.open("rb") as stream:
        digest = hashlib.sha256()
        while line := stream.readline():
            offset = stream.tell() - len(line)
            digest.update(line)
            row = json.loads(line)
            identity = _join_id(row)
            if identity in truth_index:
                raise ValueError("duplicate truth window")
            meta = row["meta"]
            family, split = meta["family_component_id"], meta["split"]
            source = meta["source_tree_sha256"]
            if not re.fullmatch(r"[0-9a-f]{64}", source):
                raise ValueError("missing verified source digest")
            split = {"val_unseen_family": "val", "wild_holdout": "wild"}.get(split, split)
            if meta.get("schema") != "causal_roles_v1" or split not in {"train", "val", "test", "wild"}:
                raise ValueError("unrecognized teacher schema or split")
            for key in ("family_component_id", "source_tree_sha256", "episode_uuid",
                        "checkpoint_digest", "rollout_branch_group"):
                value = meta[key]
                if not isinstance(value, str) or not value or split_groups.setdefault((key, value), split) != split:
                    raise ValueError("missing group identity or cross-split leakage")
            for key in ("source_graph_sha", "split_sha"):
                if key in meta:
                    value = meta[key]
                    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                        raise ValueError("invalid provenance lock")
                    locks[key].add(value)
                    lock_counts[key] += 1
            adapter, normalization = meta["adapter_sha256"], meta["normalization_sha256"]
            if not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                       for value in (adapter, normalization)):
                raise ValueError("missing adapter or normalization digest")
            sources.add((source, adapter, normalization))
            truth_index[identity] = (offset, family, split)
        shard_hashes["truth_sha256"] = digest.hexdigest()

    window_count = len(truth_index)
    partitions = defaultdict(list)
    with student_path.open("rb") as stream:
        digest = hashlib.sha256()
        while line := stream.readline():
            offset = stream.tell() - len(line)
            digest.update(line)
            row = json.loads(line)
            _keys(row, "window_id sample_id student_input frame_blobs")
            match = truth_index.pop(_join_id(row), None)
            if match is None:
                raise ValueError("student and truth rows must form a one-to-one join")
            truth_offset, family, split = match
            partitions[split].append(_Window(offset, truth_offset, family))
        shard_hashes["student_sha256"] = digest.hexdigest()
    if truth_index or not partitions["train"]:
        raise ValueError("unpaired truth rows or empty training split")
    if any(len(values) > 1 or lock_counts[key] != window_count for key, values in locks.items()):
        raise ValueError("inconsistent or incomplete provenance locks")
    source_sha = next(iter(locks["source_graph_sha"]), _digest(sorted(sources)))
    split_sha = next(iter(locks["split_sha"]), _digest(sorted((*key, value) for key, value in split_groups.items())))
    return partitions, source_sha, split_sha, shard_hashes, bool(locks["source_graph_sha"] and locks["split_sha"])


class _TeacherDataset(Dataset):
    def __init__(self, paths, windows, hw, max_candidates, horizons):
        self.paths, self.windows, self.hw = paths, windows, hw
        self.max_candidates, self.horizons = max_candidates, horizons

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        window = self.windows[index]
        rows = []
        for path, offset in zip(self.paths, (window.student_offset, window.truth_offset)):
            with path.open("rb") as stream:
                stream.seek(offset)
                rows.append(json.loads(stream.readline()))
        if _join_id(rows[0]) != _join_id(rows[1]):
            raise ValueError("shard changed after indexing")
        prev, curr, boxes, action, geometry = _student_inputs(rows[0], self.hw, self.max_candidates)
        labels = _private_labels(rows[1], geometry, self.horizons)
        return prev, curr, boxes, action, *labels, window.family


def _synthetic(count, seed, horizons):
    rng = np.random.default_rng(seed)
    rows = []
    for row in range(count):
        role = (row + np.arange(3)) % len(ROLES)
        prev = rng.integers(0, 40, (3, 32, 48), dtype=np.uint8)
        curr = prev.copy()
        boxes = np.zeros((3, 6), dtype=np.float32)
        for i, kind in enumerate(role):
            x, y = 3 + 15 * i, 4 + 2 * kind
            curr[kind % 3, y:y + 12, x:x + 12] = 120 + 25 * kind
            boxes[i, :4] = x / 48, y / 32, 12 / 48, 12 / 32
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        action[row % len(ACTION_KEYS)] = 1
        control = np.zeros((3, 1 + len(EFFECTS)), dtype=np.float32)
        control[role == 0, :2] = 1
        risk = np.empty((len(horizons), len(RISK_EVENTS)), dtype=np.float32)
        for i in range(len(horizons)):
            risk[i] = [(row + event) % (len(horizons) + 1) <= i for event in range(len(RISK_EVENTS))]
        score = np.full(len(horizons), row % 3, dtype=np.int64)
        rows.append((prev, curr, boxes, action, role, control, risk, score, "synthetic"))
    return rows


def _collate(rows):
    prev, curr, boxes, action, role, control, risk, score, families = zip(*rows)
    count = max(map(len, boxes))
    mask = np.arange(count)[None, :] < np.asarray(list(map(len, boxes)))[:, None]

    def pad(arrays, fill):
        return np.stack([np.pad(a, [(0, count - len(a)), *((0, 0),) * (a.ndim - 1)], constant_values=fill)
                         for a in arrays])

    arrays = (np.stack(prev), np.stack(curr), pad(boxes, 0), np.stack(action), mask,
              pad(role, -1), pad(control, -1), np.stack(risk), np.stack(score))
    return tuple(torch.from_numpy(array) for array in arrays), families


def _masked_mean(values, mask, per_window):
    dims = tuple(range(1, values.ndim)) if per_window else None
    return (values * mask).sum(dim=dims) / mask.sum(dim=dims).clamp_min(1)


def _loss(out, role, control, risk, score, weights, *, per_window=False):
    role_ce = F.cross_entropy(out.role_logits.transpose(1, 2), role, ignore_index=-1, reduction="none")
    focal = role_ce * (1 - (-role_ce).exp()).pow(weights["role_focal_gamma"])
    control_bce = F.binary_cross_entropy_with_logits(out.controllability_logits, control.clamp_min(0), reduction="none")
    risk_bce = F.binary_cross_entropy_with_logits(out.risk_logits, risk.clamp_min(0), reduction="none")
    score_ce = F.cross_entropy(out.score_sign_logits.transpose(1, 2), score, ignore_index=-1, reduction="none")
    return (
        weights["role"] * _masked_mean(focal, role >= 0, per_window)
        + weights["controllability"] * _masked_mean(control_bce[..., 0], control[..., 0] >= 0, per_window)
        + weights["effects"] * _masked_mean(control_bce[..., 1:], control[..., 1:] >= 0, per_window)
        + weights["risk"] * _masked_mean(risk_bce, risk >= 0, per_window)
        + weights["risk_brier"] * _masked_mean((out.risk_logits.sigmoid() - risk.clamp_min(0)).square(),
                                              risk >= 0, per_window)
        + weights["score_sign"] * _masked_mean(score_ce, score >= 0, per_window)
    )


def _step(model, batch, device, bf16, weights, *, per_window=False):
    prev, curr, boxes, action, mask, *labels = (tensor.to(device, non_blocking=True) for tensor in batch)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        out = model(prev.float().div_(255), curr.float().div_(255), boxes, action, mask)
        loss = _loss(out, *labels, weights, per_window=per_window)
    return loss, out, labels


def _divide(numerator, denominator):
    return float(numerator / denominator) if denominator else None


@torch.inference_mode()
def _evaluate(model, loader, device, bf16, weights, reporting_horizon):
    model.eval()
    sums = defaultdict(lambda: np.zeros(4, dtype=float))
    roles = defaultdict(lambda: np.zeros((len(ROLES), len(ROLES)), dtype=np.int64))
    bins = defaultdict(lambda: np.zeros((10, 3), dtype=float))
    control_counts = defaultdict(lambda: np.zeros((3, 1 + len(EFFECTS)), dtype=np.int64))
    risks = defaultdict(lambda: np.zeros((3, len(model.risk_horizons), len(RISK_EVENTS)), dtype=np.int64))
    risk_support = np.zeros((len(model.risk_horizons), len(RISK_EVENTS)), dtype=np.int64)
    horizon_idx = model.risk_horizons.index(reporting_horizon)
    for batch, families in loader:
        loss, out, labels = _step(model, batch, device, bf16, weights, per_window=True)
        role, control, risk, score = (label.cpu().numpy() for label in labels)
        role_probs = out.role_logits.float().softmax(-1).cpu().numpy()
        risk_preds = (out.risk_logits >= 0).cpu().numpy()
        control_preds = (out.controllability_logits >= 0).cpu().numpy()
        scores = out.score_sign_logits.argmax(-1).cpu().numpy()
        loss_values = loss.float().cpu().numpy()
        risk_support += (risk >= 0).sum(axis=0)
        for i, family in enumerate(families):
            role_known = role[i] >= 0
            target = role[i, role_known]
            probs = role_probs[i, role_known]
            guesses = probs.argmax(axis=1)
            conf = probs.max(axis=1)
            np.add.at(roles[family], (target, guesses), 1)
            bucket = np.minimum((10 * conf).astype(int), 9)
            np.add.at(bins[family], bucket, np.column_stack((conf, guesses == target, np.ones(len(target)))))
            known = risk[i] >= 0
            positives = risk[i] >= 0.5
            risks[family] += np.stack((risk_preds[i] & positives, positives, risk_preds[i] & known))
            control_positive = control[i] >= 0.5
            control_counts[family] += np.stack(((control_preds[i] & control_positive).sum(axis=0),
                                               control_positive.sum(axis=0),
                                               (control_preds[i] & (control[i] >= 0)).sum(axis=0)))
            sums[family] += [loss_values[i], 1, ((scores[i] == score[i]) & (score[i] >= 0)).sum(), (score[i] >= 0).sum()]
    metrics = defaultdict(list)
    for family, (loss, count, signs, sign_count) in sums.items():
        matrix = roles[family]
        support = matrix.sum(axis=1)
        observed = support > 0
        calibration = bins[family]
        denom = support + matrix.sum(axis=0)
        tp, positive, predicted = risks[family][:, horizon_idx, :].sum(axis=1)
        control_tp, control_positive, control_predicted = control_counts[family].T[0]
        effect_tp, effect_positive, effect_predicted = control_counts[family][:, 1:]
        effect_denom = effect_positive + effect_predicted
        observed_effects = effect_positive > 0
        values = {
            "loss": loss / count,
            "role_macro_f1": _divide((2 * matrix.diagonal()[observed] / denom[observed]).sum(), observed.sum()),
            "hazard_recall": _divide(matrix[1, 1], support[1]),
            "role_ece": _divide(np.abs(calibration[:, 0] - calibration[:, 1]).sum(), calibration[:, 2].sum()),
            "risk_recall": _divide(tp, positive),
            "risk_precision": _divide(tp, predicted),
            "controllability_precision": _divide(control_tp, control_predicted),
            "controllability_recall": _divide(control_tp, control_positive),
            "effect_macro_f1": _divide((2 * effect_tp[observed_effects] / effect_denom[observed_effects]).sum(),
                                       observed_effects.sum()),
            "score_sign_accuracy": _divide(signs, sign_count),
        }
        for key, value in values.items():
            if value is not None:
                metrics[key].append(value)
    return {"families": len(sums), "role_labels": int(sum(matrix.sum() for matrix in roles.values())),
            "risk_support": risk_support.tolist(), "risk_horizons": list(model.risk_horizons),
            "risk_events": list(RISK_EVENTS), "reporting_horizon": reporting_horizon,
            **{key: float(np.mean(values)) for key, values in metrics.items()}}


def _fit(model, train, val, config, device, bf16):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    steps = max(1, len(train) * config["epochs"])
    warmup = max(1, round(steps * config["warmup_fraction"]))

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    budget = config["pilot"]["max_optimization_hours"] * 3600
    elapsed, stale, best_loss, best = 0., 0, float("inf"), None
    updates = 0
    for epoch in range(config["epochs"]):
        model.train()
        start = time.perf_counter()
        for batch, _ in train:
            if any((label >= 0).any().item() for label in batch[5:]):
                optimizer.zero_grad(set_to_none=True)
                loss, _, _ = _step(model, batch, device, bf16, config["loss"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                updates += 1
            if elapsed + time.perf_counter() - start >= budget:
                break
        elapsed += time.perf_counter() - start
        if val is not None:
            metric = _evaluate(model, val, device, bf16, config["loss"], config["reporting_horizon"])["loss"]
            if metric < best_loss:
                best_loss, stale = metric, 0
                best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                stale += 1
        if elapsed >= budget or stale >= config["patience"]:
            break
    if not updates:
        raise ValueError("training shard has no supported teacher labels")
    if best is not None:
        model.load_state_dict(best)
    return {"epochs_run": epoch + 1, "optimizer_updates": updates,
            "optimization_seconds": elapsed, "budget_reached": elapsed >= budget}


def _code_commit():
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                                capture_output=True, text=True, timeout=5)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/role_head_v1.yaml")
    parser.add_argument("--student-jsonl", type=Path)
    parser.add_argument("--truth-jsonl", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke-synthetic", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke_synthetic and (args.student_jsonl or args.truth_jsonl):
        parser.error("--smoke-synthetic cannot be combined with input shards")
    if not args.smoke_synthetic and (not args.student_jsonl or not args.truth_jsonl):
        parser.error("provide both JSONL shards or --smoke-synthetic")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    reject_private_fields(config)
    if (config["allow_privileged_input"] is not False or config["optimizer"] != "adamw"
            or config["val_unit"] != "family_component" or config["precision"] not in {"bf16", "fp32"}):
        parser.error("unsupported optimizer, validation unit, or precision, or privileged input enabled")
    config["seed"] = config["seed"] if args.seed is None else args.seed
    if args.smoke_synthetic:
        config.update(epochs=2, batch_size=8, cpu_threads=1, loader_workers=0)
        config["architecture"]["input_hw"] = [32, 48]
    if args.epochs is not None:
        config["epochs"] = args.epochs
    seed = config["seed"]
    if not 0 <= seed < 2**32 or config["epochs"] < 1 or config["pilot"]["max_windows"] < 1:
        parser.error("require a 32-bit unsigned seed and positive epoch/window budgets")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = resolve_device("cpu" if args.smoke_synthetic else args.device)
    bf16 = device.type == "cuda" and config["precision"] == "bf16" and torch.cuda.is_bf16_supported()
    model = RoleControllabilityRiskNet(**config["architecture"]).to(device)
    if config["reporting_horizon"] not in model.risk_horizons:
        parser.error("reporting_horizon must be one of the model's risk horizons")
    if args.smoke_synthetic:
        train_data = _synthetic(24, seed, model.risk_horizons)
        val_data = _synthetic(12, seed + 1, model.risk_horizons)
        source_sha, split_sha = _digest("synthetic-v1"), _digest([seed, 24, 12])
        shards, external_locks = {}, False
    else:
        paths = args.student_jsonl, args.truth_jsonl
        rows, source_sha, split_sha, shards, external_locks = _index_shards(*paths)
        train_rows, val_rows = rows["train"], rows["val"]
        limit = config["pilot"]["max_windows"]
        if len(train_rows) + len(val_rows) > limit:
            val_count = min(len(val_rows), max(0, min(limit - 1, round(limit * len(val_rows) /
                                                                     (len(train_rows) + len(val_rows))))))
            sampler = random.Random(seed)
            val_rows = sampler.sample(val_rows, val_count)
            train_rows = sampler.sample(train_rows, min(len(train_rows), limit - val_count))
        dataset_args = model.input_hw, config["max_candidates"], model.risk_horizons
        train_data = _TeacherDataset(paths, train_rows, *dataset_args)
        val_data = _TeacherDataset(paths, val_rows, *dataset_args)
    workers = config["loader_workers"]

    def loader(dataset, shuffle=False):
        return DataLoader(dataset, batch_size=config["batch_size"], shuffle=shuffle,
                          generator=torch.Generator().manual_seed(seed), num_workers=workers,
                          pin_memory=device.type == "cuda", persistent_workers=bool(workers), collate_fn=_collate)

    train_loader = loader(train_data, shuffle=True)
    val_loader = loader(val_data) if len(val_data) else None
    fit = _fit(model, train_loader, val_loader, config, device, bf16)
    metrics = _evaluate(model, val_loader or train_loader, device, bf16, config["loss"], config["reporting_horizon"])
    metrics.update(fit, train_windows=len(train_data), val_windows=len(val_data), device=str(device),
                   precision="bf16" if bf16 else "fp32", provenance=shards, external_provenance_locks=external_locks,
                   evaluation_scope="synthetic" if args.smoke_synthetic else ("validation" if val_loader else "train"),
                   parameters=sum(param.numel() for param in model.parameters()))
    gates = {}
    for key, threshold in config["go_no_go"].items():
        name, _, comparison = key.rpartition("_")
        value = metrics.get(name) if metrics["evaluation_scope"] == "validation" else None
        gates[key] = None if value is None else bool(value >= threshold if comparison == "min" else value <= threshold)
    metrics["go_no_go"] = gates
    metrics["deployment_go"] = bool(gates) and all(value is True for value in gates.values())
    config_lock = {**config, "device": str(device), "effective_precision": metrics["precision"],
                   "synthetic": args.smoke_synthetic}
    manifest = export_verified_checkpoint(args.out_dir, model, source_graph_sha=source_sha, split_sha=split_sha,
                                          config_sha=_digest(config_lock), seed=seed, code_commit=_code_commit())
    metrics["model_manifest_sha"] = manifest.sha256
    reject_private_fields(metrics)
    report = json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write(args.out_dir / "eval_metrics.json", report.encode())
    print(f"{metrics['parameters']} parameters | {metrics['evaluation_scope']} | manifest {manifest.sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
