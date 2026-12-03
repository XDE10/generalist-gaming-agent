"""Trainable public-observation priors for shadow inference."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import re
import tempfile
from threading import Condition, Thread
from types import MappingProxyType
from typing import Mapping, NamedTuple
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .contracts import FrameStamp, TriState


_LOG = logging.getLogger(__name__)

ROLES = ("hero", "hazard", "reward", "interactable", "neutral", "ui_button")
EFFECTS = (
    "translation", "orientation", "vertical_impulse", "charge", "release",
    "selection", "placement_commit", "ui_transition",
)
RISK_EVENTS = ("failure", "damage", "stall")
SCORE_SIGNS = (-1, 0, 1)
PARAMETER_CAP = 30_000_000
# The action vector is multi-hot keys, pointer x/y, then button and receipt flags.
ACTION_KEYS = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter", "KeyZ", "KeyX")
ACTION_DIM = len(ACTION_KEYS) + 4


class RoleRiskOutput(NamedTuple):
    role_logits: Tensor
    controllability_logits: Tensor  # [..., 0] is control, [..., 1:] follows EFFECTS.
    risk_logits: Tensor  # [batch, horizon, event] follows RISK_EVENTS.
    score_sign_logits: Tensor  # [batch, horizon, sign] follows SCORE_SIGNS.


def _conv(in_channels: int, out_channels: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels),
        nn.Conv2d(in_channels, out_channels, 1),
        nn.SiLU(),
    )


class RoleControllabilityRiskNet(nn.Module):
    """Early fusion of current RGB and its signed temporal delta, with shared ROI features.

    Frames are [B, 3, H, W] floats in [0, 1]. For delta-only input, pass None
    as frame_prev and the signed delta as frame_curr. Boxes use top-left x/y,
    width/height and signed velocity in normalized screen coordinates. The mask
    marks real candidates when a batch contains padding.
    """

    def __init__(
        self,
        *,
        channels: tuple[int, int, int] = (16, 24, 32),
        hidden_dim: int = 64,
        roi_size: int = 2,
        risk_horizons: tuple[int, ...] = (4, 12, 40, 80, 160),
        input_hw: tuple[int, int] = (160, 224),
    ) -> None:
        super().__init__()
        self.channels = tuple(channels)
        self.hidden_dim = hidden_dim
        self.roi_size = roi_size
        self.risk_horizons = tuple(risk_horizons)
        self.input_hw = tuple(input_hw)
        if len(channels) != 3 or any(type(width) is not int or width < 1 for width in channels):
            raise ValueError("channels must contain three positive integer widths")
        if type(hidden_dim) is not int or hidden_dim < 1 or type(roi_size) is not int or not 1 <= roi_size <= 4:
            raise ValueError("hidden_dim must be positive and roi_size must be in [1, 4]")
        if len(input_hw) != 2 or any(type(size) is not int or size < 16 for size in input_hw):
            raise ValueError("input_hw must contain two integer dimensions of at least 16")
        if (not risk_horizons or any(type(step) is not int or step < 1 for step in risk_horizons)
                or tuple(sorted(set(risk_horizons))) != self.risk_horizons):
            raise ValueError("risk_horizons must be strictly increasing positive integers")

        fine, middle, coarse = channels
        roi_width = fine * roi_size ** 2 + 6 + ACTION_DIM
        risk_width = coarse + hidden_dim + ACTION_DIM
        event_outputs = len(risk_horizons) * len(RISK_EVENTS)
        sign_outputs = len(risk_horizons) * len(SCORE_SIGNS)
        # Check before allocating potentially oversized layers.
        count = (6 * 25 + 1) * fine
        count += 10 * fine + (fine + 1) * middle + 10 * middle + (middle + 1) * coarse
        count += (roi_width + 1) * hidden_dim + (hidden_dim + 1) * (len(ROLES) + 1 + len(EFFECTS))
        count += (risk_width + 1) * hidden_dim + (hidden_dim + 1) * (event_outputs + sign_outputs)
        if count >= PARAMETER_CAP:
            raise ValueError(f"parameter count {count} must be below {PARAMETER_CAP}")

        self.stem = nn.Sequential(nn.Conv2d(6, fine, 5, stride=4, padding=2), nn.SiLU())
        self.context = nn.Sequential(_conv(fine, middle, 2), _conv(middle, coarse, 2))
        self.entities = nn.Sequential(nn.Linear(roi_width, hidden_dim), nn.SiLU())
        self.roles = nn.Linear(hidden_dim, len(ROLES))
        self.control = nn.Linear(hidden_dim, 1 + len(EFFECTS))
        self.risk_context = nn.Sequential(nn.Linear(risk_width, hidden_dim), nn.SiLU())
        self.risk = nn.Linear(hidden_dim, event_outputs)
        self.score_sign = nn.Linear(hidden_dim, sign_outputs)
        sample = (torch.arange(roi_size, dtype=torch.float32) + 0.5) / roi_size
        yy, xx = torch.meshgrid(sample, sample, indexing="ij")
        self.register_buffer("_roi_samples", torch.stack((xx, yy), dim=-1), persistent=False)

    def forward(
        self, frame_prev: Tensor | None, frame_curr: Tensor, candidates: Tensor,
        prev_action: Tensor, candidate_mask: Tensor | None = None,
    ) -> RoleRiskOutput:
        if frame_prev is None:
            visual = torch.cat((torch.zeros_like(frame_curr), frame_curr), dim=1)
        else:
            visual = torch.cat((frame_curr, frame_curr - frame_prev), dim=1)
        features = self.stem(visual)
        batch, num_candidates, _ = candidates.shape
        if num_candidates:
            xy = candidates[..., None, None, :2]
            wh = candidates[..., None, None, 2:4]
            grid = (2 * (xy + wh * self._roi_samples) - 1).reshape(batch, -1, self.roi_size, 2)
            # grid_sample may execute in float32 under autocast.
            pooled = F.grid_sample(features, grid.to(features.dtype), padding_mode="border", align_corners=False)
            pooled = pooled.reshape(batch, features.shape[1], num_candidates, -1).transpose(1, 2).flatten(2)
            action = prev_action[:, None, :].expand(-1, num_candidates, -1)
            entities = self.entities(torch.cat((pooled, candidates, action), dim=-1))
            if candidate_mask is None:
                entity_context = entities.mean(dim=1)
            else:
                masked = entities.masked_fill(~candidate_mask.unsqueeze(-1), 0)
                entity_context = masked.sum(dim=1) / candidate_mask.sum(dim=1, keepdim=True).clamp_min(1)
        else:
            entities = features.new_zeros((batch, 0, self.hidden_dim))
            entity_context = features.new_zeros((batch, self.hidden_dim))

        context = self.context(features).mean(dim=(-2, -1))
        shared = self.risk_context(torch.cat((context, entity_context, prev_action), dim=-1))
        risk = self.risk(shared).reshape(batch, -1, len(RISK_EVENTS))
        # Cumulative event probabilities must be nondecreasing with the horizon.
        increments = F.softplus(risk[:, 1:] - 4).cumsum(dim=1)
        risk = torch.cat((risk[:, :1], risk[:, :1] + increments), dim=1)
        return RoleRiskOutput(
            self.roles(entities), self.control(entities), risk,
            self.score_sign(shared).reshape(batch, -1, len(SCORE_SIGNS)),
        )


@dataclass(frozen=True)
class CandidatePrior:
    role_probs: Mapping[str, float]
    controllable_prob: float
    effect_probs: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "role_probs", MappingProxyType(dict(self.role_probs)))
        object.__setattr__(self, "effect_probs", MappingProxyType(dict(self.effect_probs)))


@dataclass(frozen=True)
class HorizonRiskPrior:
    horizon_frames: int
    event_probs: Mapping[str, float]
    score_sign_probs: Mapping[int, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_probs", MappingProxyType(dict(self.event_probs)))
        object.__setattr__(self, "score_sign_probs", MappingProxyType(dict(self.score_sign_probs)))


@dataclass(frozen=True)
class LearnedEvidencePrediction:
    stamp: FrameStamp
    candidates: tuple[CandidatePrior, ...]
    risk_score: float  # Largest marginal event probability at the reporting horizon.
    model_manifest_sha: str
    risk_by_horizon: tuple[HorizonRiskPrior, ...] = ()
    shadow_only: bool = True

    def __post_init__(self) -> None:
        if self.shadow_only is not True:
            raise ValueError("learned evidence is shadow-only")
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(self, "risk_by_horizon", tuple(self.risk_by_horizon))


@dataclass(frozen=True)
class UnverifiedPrior:
    prediction: LearnedEvidencePrediction
    shadow_only: bool = field(default=True, init=False)
    verified_controls: tuple[()] = field(default=(), init=False)
    hero_locked: TriState = field(default=TriState.UNKNOWN, init=False)
    input_effect_seen: TriState = field(default=TriState.UNKNOWN, init=False)


def as_unverified_prior(pred: LearnedEvidencePrediction) -> UnverifiedPrior:
    """Expose learned probabilities without manufacturing a control witness."""
    if not isinstance(pred, LearnedEvidencePrediction) or pred.shadow_only is not True:
        raise ValueError("expected a shadow-only prediction")
    return UnverifiedPrior(pred)


def resolve_device(device: str | torch.device) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chosen = torch.device(device)
    if chosen.type == "cuda" and (
        not torch.cuda.is_available() or (chosen.index is not None and chosen.index >= torch.cuda.device_count())
    ):
        return torch.device("cpu")
    return chosen


class _Observation(NamedTuple):
    stamp: FrameStamp
    frame_prev: np.ndarray | None
    frame_curr: np.ndarray
    candidates: np.ndarray
    prev_action: np.ndarray


def _stamp_key(stamp: FrameStamp) -> tuple[int, int, int]:
    return stamp.episode_epoch, stamp.scene_epoch, stamp.frame


class LearnedEvidenceWorker:
    """One running inference and one replaceable pending observation per worker.

    Offer accepts already downsampled CHW or HWC RGB arrays (uint8 or float32).
    It snapshots inputs and returns False on lock contention or invalid/stale
    input. The caller keeps candidate ordering to attach priors to its handles.
    """

    def __init__(
        self, model: RoleControllabilityRiskNet, *, model_manifest_sha: str,
        device: str | torch.device = "auto", max_candidates: int = 32, reporting_horizon: int = 40,
    ) -> None:
        if max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        self._device = resolve_device(device)
        self._model = model.to(self._device).eval()
        self._manifest_sha = model_manifest_sha
        self._max_candidates = max_candidates
        self._reporting_index = min(
            range(len(model.risk_horizons)), key=lambda i: abs(model.risk_horizons[i] - reporting_horizon),
        )
        self._ready = Condition()
        self._pending: _Observation | None = None
        self._latest: LearnedEvidencePrediction | None = None
        self._last_offer: FrameStamp | None = None
        self._generation = 0
        self._closed = False
        self._thread = Thread(target=self._run, daemon=True, name="learned-evidence")
        self._thread.start()

    def _frame_snapshot(self, frame: np.ndarray) -> np.ndarray:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.dtype not in (np.uint8, np.float32):
            raise ValueError("expected three-dimensional uint8 or float32 RGB array")
        rgb = frame.transpose(2, 0, 1) if frame.shape[-1] == 3 else frame
        height, width = rgb.shape[1:]
        max_height, max_width = self._model.input_hw
        if rgb.shape[0] != 3 or not (1 <= height <= max_height and 1 <= width <= max_width):
            raise ValueError("frame must fit the model's downsampled input dimensions")
        snapshot = rgb.copy(order="C")
        if snapshot.dtype == np.float32 and not np.isfinite(snapshot).all():
            raise ValueError("expected finite RGB values")
        return snapshot

    def offer_observation(
        self, stamp: FrameStamp, frame_prev: np.ndarray | None, frame_curr: np.ndarray,
        candidates: np.ndarray, prev_action: np.ndarray,
    ) -> bool:
        if not self._ready.acquire(blocking=False):
            return False
        try:
            last = self._last_offer
            if (self._closed or not isinstance(stamp, FrameStamp)
                    or (last is not None and _stamp_key(stamp) < _stamp_key(last))):
                return False
            if len(candidates) > self._max_candidates or len(prev_action) != ACTION_DIM:
                return False
            boxes = np.asarray(candidates)
            action = np.asarray(prev_action)
            if boxes.size == 0 and len(candidates) == 0:
                boxes = boxes.reshape(0, 6)
            if boxes.shape != (len(candidates), 6) or action.shape != (ACTION_DIM,):
                return False
            boxes = boxes.astype(np.float32)
            action = action.astype(np.float32)
            if not np.isfinite(boxes).all() or not np.isfinite(action).all():
                return False
            curr = self._frame_snapshot(frame_curr)
            prev = None if frame_prev is None else self._frame_snapshot(frame_prev)
            if prev is not None and prev.shape != curr.shape:
                return False
            if last is not None and not stamp.same_generation(last):
                self._invalidate()
            self._last_offer = stamp
            self._pending = _Observation(stamp, prev, curr, boxes, action)
            self._ready.notify()
            return True
        except (TypeError, ValueError, OverflowError):
            return False
        finally:
            self._ready.release()

    def poll_latest(self, current_stamp: FrameStamp, *, max_age_frames: int = 12) -> LearnedEvidencePrediction | None:
        if max_age_frames < 0:
            raise ValueError("max_age_frames must be nonnegative")
        if not self._ready.acquire(blocking=False):
            return None
        try:
            if self._closed:
                return None
            last = self._last_offer
            if last is None:
                self._last_offer = current_stamp
                return None
            if not current_stamp.same_generation(last):
                if _stamp_key(current_stamp) > _stamp_key(last):
                    self._invalidate()
                    self._last_offer = current_stamp
                return None
            pred = self._latest
            if pred is None or pred.stamp.frame > current_stamp.frame:
                return None
            if current_stamp.frame - pred.stamp.frame > max_age_frames:
                self._latest = None
                return None
            return pred
        finally:
            self._ready.release()

    def _invalidate(self) -> None:
        self._generation += 1
        self._latest = self._pending = self._last_offer = None

    def reset(self) -> None:
        with self._ready:
            self._invalidate()

    def close(self, timeout: float | None = None) -> None:
        with self._ready:
            self._closed = True
            self._invalidate()
            self._ready.notify()
        self._thread.join(timeout)
        if self._thread.is_alive():
            _LOG.warning("learned evidence worker is still finishing in-flight inference")

    def _run(self) -> None:
        failures = 0
        failure_generation = None
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                observation, self._pending = self._pending, None
                generation = self._generation
            try:
                pred = self._predict(observation)
            except (RuntimeError, ValueError, TypeError):
                if generation != failure_generation:
                    failures = 0
                    failure_generation = generation
                failures += 1
                # Report recurring failures without logging on every frame.
                if (failures & (failures - 1)) == 0:
                    _LOG.warning("learned evidence inference failed (%d consecutive failures)", failures, exc_info=True)
                continue
            finally:
                del observation
            failures = 0
            with self._ready:
                if generation == self._generation:
                    self._latest = pred
                del pred

    @torch.inference_mode()
    def _predict(self, obs: _Observation) -> LearnedEvidencePrediction:
        def tensor(array: np.ndarray) -> Tensor:
            return torch.from_numpy(array).unsqueeze(0).to(self._device, dtype=torch.float32, non_blocking=True)

        def frame(array: np.ndarray) -> Tensor:
            result = tensor(array)
            return result.div_(255) if array.dtype == np.uint8 else result

        curr = frame(obs.frame_curr)
        # The first RGB observation has zero measured motion.
        prev = curr if obs.frame_prev is None else frame(obs.frame_prev)
        out = self._model(prev, curr, tensor(obs.candidates), tensor(obs.prev_action))
        probs = (out.role_logits.softmax(-1), out.controllability_logits.sigmoid(),
                 out.risk_logits.sigmoid(), out.score_sign_logits.softmax(-1))
        # Sigmoid can hide infinite logits. Check both in the same device transfer.
        flat = torch.cat([part.flatten() for part in (*out, *probs)]).float().cpu().numpy()
        if not np.isfinite(flat).all():
            raise ValueError("nonfinite learned evidence")
        parts = np.split(flat[flat.size // 2:], np.cumsum([part.numel() for part in probs[:-1]]))
        roles, control, risks, scores = (values.reshape(part.shape[1:]).tolist() for values, part in zip(parts, probs))
        candidates = tuple(
            CandidatePrior(dict(zip(ROLES, role)), effects[0], dict(zip(EFFECTS, effects[1:])))
            for role, effects in zip(roles, control)
        )
        horizons = tuple(
            HorizonRiskPrior(horizon, dict(zip(RISK_EVENTS, risk)), dict(zip(SCORE_SIGNS, score)))
            for horizon, risk, score in zip(self._model.risk_horizons, risks, scores)
        )
        return LearnedEvidencePrediction(
            obs.stamp, candidates, max(risks[self._reporting_index]), self._manifest_sha, horizons,
        )


_SHA256 = re.compile(r"[0-9a-f]{64}")
_PRIVATE_FIELD = re.compile(
    r"(?<![a-z0-9])(?:game[_ -]?id|title|source[_ -]?path|private[_ -]?target|"
    r"teacher[_ -]?instance[_ -]?id|future[_ -]?state|counterfactuals?|canary)(?![a-z0-9])", re.IGNORECASE,
)
_EXPORT_FILES = frozenset({"checkpoint.pt", "checkpoint_manifest.json", "eval_metrics.json"})
_ZIP_MEMBER = re.compile(
    r"archive/(?:data\.pkl|data/[0-9]+|version|byteorder|\.format_version|"
    r"\.storage_alignment|\.data/serialization_id)"
)


def reject_private_fields(value: object) -> None:
    """Reject private field names and explicitly marked canaries in JSON metadata."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            reject_private_fields(key)
            reject_private_fields(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            reject_private_fields(item)
    elif isinstance(value, str) and _PRIVATE_FIELD.search(value):
        raise ValueError("private field or canary in public artifact")


@dataclass(frozen=True)
class CheckpointManifest:
    source_graph_sha: str
    split_sha: str
    config_sha: str
    weights_sha256: str
    architecture: Mapping[str, object] = field(default_factory=dict)
    seed: int = 17
    code_commit: str = ""
    torch_version: str = str(torch.__version__)
    schema_version: int = field(default=1, init=False)
    shadow_only: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        hashes = (self.source_graph_sha, self.split_sha, self.config_sha, self.weights_sha256)
        if any(not isinstance(digest, str) or not _SHA256.fullmatch(digest) for digest in hashes):
            raise ValueError("checkpoint manifest requires four lowercase SHA-256 digests")
        reject_private_fields(self.architecture)
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("invalid checkpoint seed")
        if self.code_commit and not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", self.code_commit):
            raise ValueError("invalid code commit")
        reject_private_fields(self.torch_version)
        architecture = {key: tuple(value) if isinstance(value, list) else value
                        for key, value in self.architecture.items()}
        for key, value in architecture.items():
            if key not in {"channels", "hidden_dim", "roi_size", "risk_horizons", "input_hw"}:
                raise ValueError("unexpected architecture field")
            parts = value if isinstance(value, tuple) else (value,)
            if not parts or any(type(part) is not int for part in parts):
                raise ValueError("architecture values must be integers")
        object.__setattr__(self, "architecture", MappingProxyType(architecture))

    def to_json(self) -> bytes:
        fields = {**vars(self), "architecture": dict(self.architecture),
                  "schema_version": self.schema_version, "shadow_only": self.shadow_only}
        return (json.dumps(fields, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.to_json()).hexdigest()


def _atomic_write(path: Path, content: bytes) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def export_verified_checkpoint(
    out_dir: str | Path, model: RoleControllabilityRiskNet, *, source_graph_sha: str,
    split_sha: str, config_sha: str, seed: int = 17, code_commit: str = "",
    public_metadata: Mapping[str, object] | None = None,
) -> CheckpointManifest:
    """Export tensor-only weights for offline loading and write the hash lock last.

    Optional public metadata is screened as a canary probe and is never packed.
    An evaluation report may sit beside the checkpoint and is screened separately.
    """
    reject_private_fields(public_metadata)
    if type(model) is not RoleControllabilityRiskNet or sum(p.numel() for p in model.parameters()) >= PARAMETER_CAP:
        raise ValueError("unsupported checkpoint model or parameter count")
    out_dir = Path(out_dir)
    if out_dir.is_symlink():
        raise ValueError("checkpoint directory must be a regular directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    for entry in out_dir.iterdir():
        if entry.name not in _EXPORT_FILES or entry.is_symlink() or not entry.is_file():
            raise ValueError("disallowed file in checkpoint directory")
        if entry.suffix == ".json":
            reject_private_fields(json.loads(entry.read_text(encoding="utf-8")))

    architecture = {key: getattr(model, key) for key in (
        "channels", "hidden_dim", "roi_size", "risk_horizons", "input_hw",
    )}
    with torch.device("meta"):
        expected = RoleControllabilityRiskNet(**architecture).state_dict()
    state = model.state_dict()
    if state.keys() != expected.keys():
        raise ValueError("checkpoint parameter names must match the public architecture")
    tensors = {}
    for key, value in state.items():
        if (type(value) is not Tensor or value.layout != torch.strided or value.shape != expected[key].shape
                or value.dtype not in (torch.float32, torch.float64, torch.float16, torch.bfloat16)):
            raise ValueError("checkpoint weights must be plain tensors matching the public architecture")
        cpu_value = value.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
        if not torch.isfinite(cpu_value).all():
            raise ValueError("checkpoint weights must be finite")
        tensors[key] = cpu_value
    serialized = io.BytesIO()
    torch.save(tensors, serialized)
    payload = serialized.getvalue()
    with ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        if (len(set(names)) != len(names) or not {"archive/data.pkl", "archive/version"}.issubset(names)
                or any(not _ZIP_MEMBER.fullmatch(name) for name in names) or archive.testzip() is not None):
            raise ValueError("disallowed member in checkpoint ZIP")
    manifest = CheckpointManifest(
        source_graph_sha, split_sha, config_sha, hashlib.sha256(payload).hexdigest(), architecture, seed, code_commit,
    )
    _atomic_write(out_dir / "checkpoint.pt", payload)
    _atomic_write(out_dir / "checkpoint_manifest.json", manifest.to_json())
    return manifest
