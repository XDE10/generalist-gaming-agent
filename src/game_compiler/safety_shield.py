"""Predict first contact over the input schedule before authorizing gameplay actions."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .contracts import ActionProposal, FrameView, TargetHandle, TriState
from .evidence import current_record, expired_control_keys
from .skills import MOVE_KEYS, next_grid_frame, release_inputs


_HORIZON_S = 0.65
_SHORT_PULSE_FRAMES = 3
_DIRECTIONS = {
    "move_left": (-1, 0), "move_right": (1, 0),
    "move_up": (0, -1), "move_down": (0, 1),
}


def contact_radius(hero_wh, threat_wh, padding=0.0):
    """Radius of the two enclosing circles, including the collision padding."""
    return (0.5 * (np.linalg.norm(hero_wh, axis=-1) + np.linalg.norm(threat_wh, axis=-1))
            + padding)


def first_contact_time(relative_xy, relative_velocity, radius):
    """Earliest nonnegative circle contact in the supplied velocity's time unit."""
    r = np.asarray(relative_xy, dtype=float)
    v = np.asarray(relative_velocity, dtype=float)
    rx, ry = r[..., 0], r[..., 1]
    vx, vy = v[..., 0], v[..., 1]
    radius_sq = np.square(radius)
    a = vx * vx + vy * vy
    b = rx * vx + ry * vy
    c = rx * rx + ry * ry - radius_sq
    # In 2D, b² - a*c = a*radius² - cross(r, v)². This avoids cancellation
    # from a large component of r parallel to v.
    cross = rx * vy - ry * vx
    discriminant = a * radius_sq - cross * cross
    approaching = (c > 0) & (a > 0) & (b < 0) & (discriminant >= 0)
    denominator = -b + np.sqrt(np.maximum(discriminant, 0))
    result = np.where(c <= 0, 0.0, np.inf)
    result = np.broadcast_to(result, np.shape(denominator)).copy()
    np.divide(c, denominator, out=result, where=approaching)
    return float(result) if result.ndim == 0 else result


@dataclass(frozen=True)
class ContactTracks:
    hero_xy: np.ndarray | None
    hero_velocity: np.ndarray
    threats: np.ndarray  # x, y, vx, vy, combined radius in pixels and seconds
    threat_ids: frozenset[int]
    untracked_ttc: float
    unknown_tracks: bool = False


def collect_contact_tracks(state: Any, viewport: tuple[int, int]) -> ContactTracks:
    alerts = {
        row[0]: float(row[1])
        for row in (getattr(state, "ttc_alerts", ()) or ())
        if isinstance(row[1], (int, float, np.number)) and not isinstance(row[1], bool) and np.isfinite(row[1])
    }
    hero_id = getattr(state, "hero_id", None)
    hero = None
    hazards = []
    for track in getattr(state, "entities", ()) or ():
        if track.eid == hero_id:
            if getattr(track, "missed", 0) <= 1:
                hero = track
        elif track.eid in alerts or getattr(track, "is_hazard_candidate", False):
            hazards.append(track)
    threat_ids = frozenset({track.eid for track in hazards} | alerts.keys())
    if hero is None:
        return ContactTracks(None, np.zeros(2), np.empty((0, 5)), threat_ids,
                             min(alerts.values(), default=np.inf))

    scale = np.array(viewport, dtype=float)
    hero_xy = scale * (hero.x, hero.y)
    hero_velocity = scale * (hero.vx, hero.vy)
    hero_wh = scale * (hero.w, hero.h)
    rows = np.array([(t.x, t.y, t.vx, t.vy, t.w, t.h) for t in hazards], dtype=float).reshape(-1, 6)
    rows *= np.tile(scale, 3)
    valid = np.all(np.isfinite(rows), axis=1)
    tracked = {track.eid for track, valid_row in zip(hazards, valid) if valid_row}
    untracked_ttc = min((ttc for eid, ttc in alerts.items() if eid not in tracked), default=np.inf)
    if not np.all(np.isfinite([hero_xy, hero_velocity, hero_wh])):
        return ContactTracks(None, np.zeros(2), np.empty((0, 5)), threat_ids,
                             min(alerts.values(), default=np.inf))
    rows = rows[valid]
    raw_radius = contact_radius(hero_wh, rows[:, 4:], padding=.018 * min(viewport))
    initial_dist = np.linalg.norm(rows[:, :2] - hero_xy, axis=1)
    radius = np.where(initial_dist <= raw_radius, np.maximum(1.0, initial_dist - 1.0), raw_radius)
    threats = np.column_stack((rows[:, :4], radius))
    return ContactTracks(hero_xy, hero_velocity, threats, threat_ids, untracked_ttc, not np.all(valid))


VLM_POLICY_EVIDENCE = "cpg:vlm_policy_v2:"


def clickable_targets(
    view: FrameView, *, effect_frame: int | None = None, allow_playfield: bool = False,
) -> tuple[TargetHandle, ...]:
    """Return grounded click targets for the requested action frame."""
    stamp = view.stamp
    if effect_frame is not None:
        stamp = replace(stamp, frame=effect_frame)
    verified = view.input_state.get("verified_click_handles", ())
    aim = current_record(view.input_state.get("aim_evidence"), "aim_evidence", stamp).get("handles", ())
    playfield = (allow_playfield and "brief_controls" in view.input_state and "mouse" in view.capabilities
                 and view.facts.get("gameplay_confirmed") == TriState.TRUE
                 and view.facts.get("scene_changed") == TriState.FALSE
                 and view.facts.get("hazard_imminent") != TriState.TRUE
                 and not (view.input_state.get("modal_open") or view.input_state.get("awaiting_commit")))
    return tuple(target for target in view.targets if target.is_current(stamp) and target.conf >= .65 and (
        (playfield and target.source_frame == view.stamp.frame and .08 <= target.cx <= .92 and .08 <= target.cy <= .92)
        if target.kind == "playfield_region" else (
            target.kind in {"ocr_button", "ui_region"} or target.handle_id in verified or target.handle_id in aim
        )
    ))


def click_target(view: FrameView, proposal: ActionProposal) -> TargetHandle | None:
    if proposal.tool != "click":
        return None
    x, y = proposal.params.get("x"), proposal.params.get("y")
    if type(x) not in (int, float) or type(y) not in (int, float):
        return None
    w, h = view.viewport
    allow_playfield = (proposal.evidence.startswith(VLM_POLICY_EVIDENCE) and 0 < proposal.lease_frames <= 3
                       and proposal.params.get("button", "left") == "left")
    targets = clickable_targets(view, effect_frame=next_grid_frame(view), allow_playfield=allow_playfield)
    if proposal.skill_id == "ui_escape":
        handle = f"ui_state:{proposal.evidence.rsplit(':', 1)[-1]}"
        targets = tuple(target for target in targets if target.handle_id == handle)
    elif proposal.skill_id == "launch_probe":
        targets = tuple(target for target in targets if target.handle_id == view.input_state.get("launch_probe_target"))
    matched = min(
        (t for t in targets if (
            (x, y) == (round(t.cx * w), round(t.cy * h)) if t.kind == "playfield_region"
            else abs(x - t.cx * w) <= t.w * w / 2 + 1 and abs(y - t.cy * h) <= t.h * h / 2 + 1
        )),
        key=lambda t: (x - t.cx * w) ** 2 + (y - t.cy * h) ** 2,
        default=None,
    )
    if matched is None:
        return None
    if "mouse" in view.capabilities or not view.capabilities or matched.kind in {"ocr_button", "ui_region"}:
        return matched
    return None


def _has_inputs(view: FrameView) -> bool:
    inputs = view.input_state
    return bool(inputs.get("keys") or inputs.get("buttons") or any(
        step.get("keys") or step.get("buttons") for step in inputs.get("program") or ()
    ))


def _duration_frames(step: Mapping, fps: float) -> float:
    return step.get("duration_frames", step.get("duration_ms", 0) * fps / 1000)


def _schedule(view: FrameView, proposal: ActionProposal | None, effect: int, horizon: float, fps: float):
    """Build frame offsets for the live program, selected action, and release."""
    frame = view.stamp.frame
    held = tuple(view.input_state.get("keys") or ())
    replaces = proposal is not None and proposal.tool != "skip"
    cutoff = min(effect - frame, horizon) if replaces else horizon
    points = {0.0: held}
    for step in view.input_state.get("program") or ():
        start, end = step["start_frame"] - frame, step["end_frame"] - frame
        if 0 < end < cutoff:
            points[float(end)] = ()
        if end > 0 and 0 <= start < cutoff:
            points[float(start)] = tuple(step.get("keys") or ())
    if cutoff < horizon and proposal is not None:
        if proposal.tool == "sequence":
            nominal = cutoff
            for step in proposal.params.get("steps", ()):
                position = round(nominal)
                if position >= horizon:
                    break
                points[position] = tuple(step.get("keys", ()))
                nominal += _duration_frames(step, fps)
        elif proposal.tool == "wait" and proposal.params.get("release_inputs") is True:
            points[round(cutoff)] = ()
    timeline = sorted(points.items())
    return tuple((keys, end - start) for (start, keys), (end, _) in zip(timeline, (*timeline[1:], (horizon, ()))))


def _short_pulse(proposal: ActionProposal, view: FrameView, controls: Mapping, fps: float, *,
                 only_keys: tuple[str, ...] | None = None) -> bool:
    if proposal.tool != "sequence" or proposal.lease_frames > _SHORT_PULSE_FRAMES:
        return False
    steps = proposal.params.get("steps", ())
    if (not steps or "keys" not in steps[-1] or steps[-1]["keys"] or steps[-1].get("buttons")
            or sum(_duration_frames(step, fps) for step in steps) > _SHORT_PULSE_FRAMES):
        return False
    if any(step.get("buttons") or "x" in step or "y" in step or "wheel" in step for step in steps):
        if (only_keys is not None or proposal.skill_id not in {"aim_and_fire", "drag_throw"}
                or "mouse" not in view.capabilities):
            return False
        effect = next_grid_frame(view)
        stamp = replace(view.stamp, frame=effect)
        kinds = {"entity", "hazard"} if proposal.skill_id == "aim_and_fire" else {"entity", "pickup", "ui_region"}
        return any(
            proposal.evidence == f"skill:{proposal.skill_id}:{target.handle_id}"
            and target.kind in kinds and target.conf >= .65 and target.is_current(stamp)
            for target in view.targets
        )
    if only_keys is None:
        allowed = set(view.input_state.get("allowed_move_keys", ()))
        allowed.update(entry["key"] for entry in controls.values() if entry.get("key"))
    else:
        allowed = set(only_keys)
        if len(steps) != 2 or len(steps[0].get("keys", ())) != 1 or _duration_frames(steps[0], fps) <= 0:
            return False
    return (
        all(set(step) <= {"keys", "buttons", "duration_frames", "duration_ms"} and len(step.get("keys", ())) <= 1
                and all(key in allowed for key in step.get("keys", ())) for step in steps)
    )


def _predict_contacts(tracks: ContactTracks, timelines, directions, held, fps: float, nominal_speed: float) -> np.ndarray:
    if tracks.hero_xy is None or not tracks.threats.size:
        return np.full(len(timelines), tracks.untracked_ttc)
    relative = tracks.threats[:, :2] - tracks.hero_xy
    threat_velocity = tracks.threats[:, 2:4]
    radius = tracks.threats[:, 4]
    observed = tracks.hero_velocity
    observed_speed = float(np.hypot(*observed))
    speed = max(nominal_speed, observed_speed)
    # Evaluate both coasting and stopping after release. A held, verified
    # direction replaces measured velocity for its pulse. Solve all segments
    # and candidate trajectories in one batch.
    count = len(timelines)
    segments = max(map(len, timelines))
    duration = np.zeros((count, segments))
    hero_velocity = np.zeros((count, segments, 2, 2))
    for sample, timeline in enumerate(timelines):
        previous = held if observed_speed >= 0.25 * nominal_speed else ()
        coast, stop = observed, observed
        for index, (keys, frames) in enumerate(timeline):
            if keys != previous:
                dx, dy = 0, 0
                for key in keys:
                    x, y = directions.get(key, (0, 0))
                    dx, dy = dx + x, dy + y
                norm = float(np.hypot(dx, dy))
                if norm:
                    coast = stop = (dx * speed / norm, dy * speed / norm)
                else:
                    stop = (0.0, 0.0)
            duration[sample, index] = frames / fps
            hero_velocity[sample, index] = (coast, stop)
            previous = keys
    elapsed = np.cumsum(duration, axis=1) - duration
    moves = hero_velocity * duration[..., None, None]
    displacement = np.cumsum(moves, axis=1) - moves
    offset = relative + elapsed[..., None, None] * threat_velocity
    ttc = first_contact_time(offset[:, :, None] - displacement[..., None, :],
                             threat_velocity - hero_velocity[..., None, :], radius)
    absolute_ttc = np.where((duration > 0)[..., None, None] & (ttc <= duration[..., None, None]),
                            elapsed[..., None, None] + ttc, np.inf)
    return np.minimum(tracks.untracked_ttc, np.min(absolute_ttc, axis=(1, 2, 3)))


class SafetyShield:
    """Hard veto shared by gameplay strategies and macro proposals."""

    @staticmethod
    def safe_fallback(view: FrameView, reason: str) -> ActionProposal:
        inputs = view.input_state
        if _has_inputs(view) or any(inputs.get(f"{field}_known") is False for field in ("keys", "buttons", "program")):
            return release_inputs(f"{reason}:release")
        return ActionProposal("skip", {}, 1, f"{reason}:observe")

    @staticmethod
    def filter(
        view: FrameView, state: Any, proposal: ActionProposal | None,
        verified_controls: Mapping[str, Mapping], *, fps: float = 20.0,
        tracks: ContactTracks | None = None,
    ) -> ActionProposal | None:
        if proposal is not None and proposal.tool == "wait" and proposal.params.get("release_inputs") is True:
            return proposal
        effect = next_grid_frame(view)
        if effect is None:
            return SafetyShield.safe_fallback(view, "safety_shield:unknown_cadence")
        # R14 #5: a control witness current at observation must still be current at the press frame.
        expired = expired_control_keys(verified_controls, view.stamp, through_frame=effect)
        if expired:
            verified_controls = {role: entry for role, entry in verified_controls.items()
                                 if not (isinstance(entry, Mapping) and entry.get("key") in expired)}
            if proposal is not None and any(
                key in expired for step in proposal.params.get("steps", ()) for key in step.get("keys", ())
            ):
                return SafetyShield.safe_fallback(view, "safety_shield:expired_witness")
        tracks = tracks if tracks is not None else collect_contact_tracks(state, view.viewport)
        picture_frame = getattr(state, "picture_frame", view.stamp.frame)
        stable = (
            view.facts.get("scene_changed") == TriState.FALSE and not getattr(state, "scene_cut", False)
            and not getattr(state, "death_suspected", False)
            and (picture_frame is None or picture_frame == view.stamp.frame)
        )
        known_inputs = all(view.input_state.get(f"{field}_known", True) is True
                           and view.input_state.get(field) is not None for field in ("keys", "buttons", "program"))
        click = proposal is not None and proposal.tool == "click"
        recovery = proposal.skill_id if proposal is not None else ""
        is_recovery = recovery in {"ui_escape", "launch_probe"}
        target = click_target(view, proposal) if click else None
        verified_directions = {entry["key"]: delta for role, delta in _DIRECTIONS.items()
                               if (entry := verified_controls.get(role)) and entry.get("key")}
        allowed = view.input_state.get("allowed_move_keys", ())
        directions = {key: (dx, dy) for primary, alternate, dx, dy in MOVE_KEYS
                      for key in (primary, alternate) if key in allowed}
        for role, keys in view.input_state.get("move_key_directions", {}).items():
            if (delta := _DIRECTIONS.get(f"move_{role}")) is not None:
                directions.update((key, delta) for key in keys if key in allowed)
        directions.update(verified_directions)
        held = tuple(view.input_state.get("keys") or ())
        horizon = _HORIZON_S * fps
        nominal_speed = .1 * float(np.hypot(*view.viewport))
        fallback = SafetyShield.safe_fallback(view, "safety_shield:collision")
        proposed_timeline = _schedule(view, proposal, effect, horizon, fps)
        passive_timeline = _schedule(view, fallback, effect, horizon, fps)
        ttc, passive_ttc = _predict_contacts(
            tracks, (proposed_timeline, passive_timeline), directions, held, fps, nominal_speed,
        )
        if ttc <= _HORIZON_S:
            grid_lead_s = (effect - view.stamp.frame) / fps
            if stable and known_inputs and max(ttc, passive_ttc) > grid_lead_s:
                from .skills import can_preserve_inputs

                best_candidate = None
                best_ttc = -1.0
                if verified_directions and can_preserve_inputs(view):
                    candidates = [
                        ActionProposal(
                            "sequence", {"steps": [{"keys": [key], "duration_frames": 2},
                                                   {"keys": [], "duration_frames": 0}]},
                            2, "safety_shield:evade", "reactive_move",
                        )
                        for key in verified_directions
                    ]
                    timelines = [_schedule(view, candidate, effect, horizon, fps) for candidate in candidates]
                    contacts = _predict_contacts(tracks, timelines, directions, held, fps, nominal_speed)
                    best = int(np.argmax(contacts))
                    best_candidate = candidates[best]
                    best_ttc = float(contacts[best])
                if best_candidate is not None and best_ttc >= max(ttc, passive_ttc) + 1 / fps:
                    return best_candidate
                if (
                    proposal is not None and not click and not is_recovery and can_preserve_inputs(view)
                    and _short_pulse(proposal, view, verified_controls, fps)
                    and ttc >= passive_ttc + 1 / fps
                ):
                    return proposal
            return fallback
        if click and (target is None or not stable):
            return SafetyShield.safe_fallback(view, "safety_shield:unverified_click")
        if target is not None and target.kind == "playfield_region" and (
            not known_inputs or tracks.unknown_tracks or getattr(state, "reused_picture", False)
            or getattr(state, "respawn_suspected", False)
        ):
            return SafetyShield.safe_fallback(view, "safety_shield:unverified_click")
        if is_recovery:
            if view.facts.get("hazard_imminent") == TriState.TRUE or tracks.unknown_tracks:
                return SafetyShield.safe_fallback(view, "safety_shield:collision")
            if not stable or not known_inputs or _has_inputs(view):
                return SafetyShield.safe_fallback(view, "safety_shield:unknown")
            inputs = view.input_state
            if recovery == "ui_escape":
                grounded = inputs.get("modal_open") is True
                keys = inputs.get("ui_escape_keys", ())
                if click:
                    grounded &= target.kind == "ui_region" and target.source_frame == view.stamp.frame
            else:
                grounded = inputs.get("awaiting_commit") is True and not inputs.get("modal_open")
                keys = inputs.get("launch_probe_keys", ())
            if not click:
                grounded &= _short_pulse(proposal, view, verified_controls, fps, only_keys=keys)
            if grounded and proposal.lease_frames <= _SHORT_PULSE_FRAMES:
                return proposal
            return SafetyShield.safe_fallback(view, "safety_shield:unverified_recovery")
        unknown = not stable or not known_inputs or tracks.hero_xy is None or tracks.unknown_tracks
        unknown |= view.facts.get("hazard_imminent") == TriState.TRUE and not tracks.threats.size
        if unknown:
            if proposal is None or proposal.tool == "skip":
                return SafetyShield.safe_fallback(view, "safety_shield:unknown") if _has_inputs(view) else proposal
            if known_inputs and ((target is not None and proposal.lease_frames <= _SHORT_PULSE_FRAMES)
                                 or _short_pulse(proposal, view, verified_controls, fps)):
                return proposal
            return SafetyShield.safe_fallback(view, "safety_shield:unknown")
        return proposal
