"""Shared evidence lifetime and provenance checks for the compiler and executor."""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from .contracts import FrameStamp


EVIDENCE_TTL = MappingProxyType({
    "verified_controls": 40, "grid_evidence": 8, "drive_evidence": 4,
    "jump_evidence": 4, "phase_evidence": 4, "hover_evidence": 4,
    "aim_evidence": 2, "drag_evidence": 4,
})


def evidence_record(
    field: str, stamp: FrameStamp, payload: Mapping[str, Any], *,
    confidence: float, provenance: tuple[str, ...], source_frame: int | None = None,
) -> dict[str, Any]:
    source = stamp.frame if source_frame is None else source_frame
    return {
        **payload, "source_frame": source, "episode_epoch": stamp.episode_epoch,
        "scene_epoch": stamp.scene_epoch, "valid_until_frame": source + EVIDENCE_TTL[field],
        "confidence": confidence, "provenance": provenance,
    }


def current_record(
    record: Any, field: str, stamp: FrameStamp, *, through_frame: int | None = None,
) -> Mapping[str, Any]:
    """Return ``record`` when it is valid at ``stamp`` and, if given, at ``through_frame``.

    ``through_frame`` is the press or execution-grid frame. A witness that is current
    at the observation (``stamp.frame <= valid_until_frame``) is rejected when it
    expires before that press. Frames after the press are covered only when the caller
    passes the last frame that must still be witnessed. ``through_frame=None`` keeps
    the observation-time check unchanged.
    """
    if not isinstance(record, Mapping):
        return {}
    source = record.get("source_frame")
    expiry = record.get("valid_until_frame")
    episode, scene = record.get("episode_epoch"), record.get("scene_epoch")
    confidence, provenance = record.get("confidence"), record.get("provenance")
    if not (
        type(episode) is int and episode == stamp.episode_epoch
        and type(scene) is int and scene == stamp.scene_epoch
        and type(source) is int and type(expiry) is int
        and 0 <= source <= stamp.frame <= expiry <= source + EVIDENCE_TTL[field]
        and type(confidence) in (float, int) and .60 <= confidence <= 1.
        and isinstance(provenance, (list, tuple)) and 1 <= len(provenance) <= 8
        and all(isinstance(part, str) and part for part in provenance)
    ):
        return {}
    if through_frame is not None and not (
        type(through_frame) is int and source <= through_frame <= expiry
    ):
        return {}
    return record


def current_record_at_frame(
    record: Any, field: str, stamp: FrameStamp, *, through_frame: int | None = None,
) -> Mapping[str, Any]:
    """Observation-time record check plus an optional execution-frame check."""
    return current_record(record, field, stamp, through_frame=through_frame)


def expired_control_keys(
    controls: Mapping[str, Any], stamp: FrameStamp, *, through_frame: int | None,
) -> frozenset[str]:
    """Keys whose control witness is current at ``stamp`` but lapses before ``through_frame``.

    Entries without a TTL envelope (static or brief controls) are not execution witnesses
    and never count as expired; a key still backed by any live entry is not expired.
    ``through_frame=None`` (unknown execution frame) treats every witnessed key as expired.
    """
    live: set[str] = set()
    stale: set[str] = set()
    for entry in controls.values():
        if not isinstance(entry, Mapping) or not isinstance(entry.get("key"), str) or not entry["key"]:
            continue
        if "valid_until_frame" not in entry:
            live.add(entry["key"])
        elif through_frame is not None and current_record(
            entry, "verified_controls", stamp, through_frame=through_frame,
        ):
            live.add(entry["key"])
        else:
            stale.add(entry["key"])
    return frozenset(stale - live)


def verified_control(
    records: Mapping[str, Any], stamp: FrameStamp, control_id: str, *,
    through_frame: int | None = None,
) -> str | None:
    envelope = current_record(
        records.get("verified_controls"), "verified_controls", stamp, through_frame=through_frame,
    )
    witnesses = envelope.get("controls", {})
    if not isinstance(witnesses, Mapping):
        return None
    witness = current_record(
        witnesses.get(control_id), "verified_controls", stamp, through_frame=through_frame,
    )
    key = witness.get("key")
    return key if isinstance(key, str) and key else None
