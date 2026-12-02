"""Conservative visual event evidence for a stream of game screenshots."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import hypot, log2
from time import perf_counter
from typing import Any, Literal

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


VisualEventKind = Literal[
    "hud_tick", "pickup_vanish", "screen_flash_harm",
    "level_transition", "novelty_progress", "no_effect",
]


@dataclass(frozen=True)
class VisualEvent:
    frame: int
    kind: VisualEventKind
    confidence: float
    polarity: int
    details: dict[str, Any]


@dataclass(frozen=True)
class VisualRewardSummary:
    frame: int
    reward_signal: float
    harm_signal: float
    novelty_signal: float
    confidence: float
    events: tuple[VisualEvent, ...]
    compute_ms: float


_GRID_SIZE = 16
_HUD_ROWS = 24
_HUD_COLS = 320
_HUD_GRID = (2, 2, 16)
_HASH_HISTORY = 96
_HASH_HALF_LIFE = 120
_FORBIDDEN_ROLES = frozenset({
    "avatar", "danger", "enemy", "hazard", "hero", "obstacle", "player",
    "projectile", "threat", "ui", "ui_button", "ui_region",
})


@dataclass(frozen=True)
class _Scene:
    pixels: np.ndarray
    means: np.ndarray
    structure: np.ndarray
    contrast: float
    signature: int


@dataclass
class _Excursion:
    origin: _Scene
    target: _Scene
    onset: int
    flash: bool
    shake: bool
    progress: bool
    age: int = 1
    stable: int = 1


@dataclass(frozen=True)
class _Entity:
    identity: str | int | None
    xy: tuple[float, float]
    eligible: bool


def _thumbnail(image: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(image, (32, 24), interpolation=cv2.INTER_AREA)

    # Average nine samples spread over each bin without scanning the full frame.
    rows = (2 * np.arange(24 * 3) + 1) * image.shape[0] // (2 * 24 * 3)
    cols = (2 * np.arange(32 * 3) + 1) * image.shape[1] // (2 * 32 * 3)
    sampled = image[rows[:, None], cols]
    return sampled.reshape(24, 3, 32, 3, *image.shape[2:]).mean(axis=(1, 3), dtype=np.float32)


def _describe(image: np.ndarray) -> _Scene:
    pixels = _thumbnail(image).astype(np.float32, copy=False)
    if pixels.ndim == 2:
        gray = pixels
        pixels = pixels[..., None]
    else:
        gray = (pixels[..., 0] + 2 * pixels[..., 1] + pixels[..., 2]) * 0.25
    mean = gray.mean()
    centered = gray - mean
    contrast = float(np.sqrt(np.mean(centered * centered)))
    pooled = gray.reshape(8, 3, 8, 4).mean(axis=(1, 3))
    signature = int.from_bytes(np.packbits(pooled.ravel() > mean + 1).tobytes(), "big")
    return _Scene(pixels, pixels.mean(axis=(0, 1)), centered / max(contrast, 6), contrast, signature)


def _structure_distance(left: _Scene, right: _Scene) -> float:
    return float(np.abs(left.structure - right.structure).mean())


def _scene_change(before: _Scene, after: _Scene) -> tuple[bool, bool]:
    delta = np.abs(after.pixels - before.pixels)
    coverage = float(np.mean(np.any(delta >= 18, axis=2)))
    shift = after.means - before.means
    amplitude = np.abs(shift).max()
    # A global overlay moves channel means coherently. A moving camera or a cut
    # can change many pixels while leaving the channel means almost unchanged.
    overlay = coverage >= 0.58 and amplitude >= 23 and amplitude >= 0.60 * delta.mean(axis=(0, 1)).max()
    structural = _structure_distance(before, after)
    hash_distance = (before.signature ^ after.signature).bit_count()
    cut = coverage >= 0.34 and structural >= 0.62 and (
        hash_distance >= 12 or coverage >= 0.55 or structural >= 0.95
    )
    # Brightening and increases in channel separation are flash evidence.
    # A dark fade alone is only evidence of an interruption.
    flash = overlay and (
        shift.max() >= 23 or (np.ptp(shift) >= 28 and np.ptp(after.means) > np.ptp(before.means) + 12)
    )
    return bool(overlay or cut), bool(flash)


def _same_scene(left: _Scene, right: _Scene) -> bool:
    return _structure_distance(left, right) <= 0.28 and float(np.abs(left.means - right.means).max()) <= 14


def _camera_shift(before: _Scene, after: _Scene) -> bool:
    if min(before.contrast, after.contrast) < 6 or _structure_distance(before, after) < 0.44:
        return False
    margin = 4
    reference = before.structure[margin:-margin, margin:-margin]
    if cv2 is not None:
        match = cv2.matchTemplate(after.structure, reference.copy(), cv2.TM_CCOEFF_NORMED)
    else:
        windows = np.lib.stride_tricks.sliding_window_view(after.structure, reference.shape)
        reference = reference - reference.mean()
        covariance = np.einsum("ijxy,xy->ij", windows, reference)
        sums = windows.sum(axis=(-2, -1))
        variance = np.einsum("ijxy,ijxy->ij", windows, windows) - sums**2 / reference.size
        match = covariance / np.sqrt(np.maximum(variance, 1e-6) * max(float((reference**2).sum()), 1e-6))
    match[margin, margin] = 0
    return bool(match.max() >= 0.88)


def _hud_bands(image: np.ndarray, depth: int) -> np.ndarray:
    rows = np.arange(_HUD_ROWS) * depth // _HUD_ROWS
    bands = image.take(np.concatenate((rows, image.shape[0] - depth + rows)), axis=0)
    if bands.shape[1] != _HUD_COLS:
        cols = np.arange(_HUD_COLS) * bands.shape[1] // _HUD_COLS
        bands = bands.take(cols, axis=1)
    return bands.astype(np.int16)


def _unit_point(value: Any) -> tuple[float, float] | None:
    try:
        x, y = map(float, value)
    except (TypeError, ValueError, OverflowError):
        return None
    return (x, y) if 0 <= x <= 1 and 0 <= y <= 1 else None


def _entity(raw: Any) -> _Entity | None:
    if isinstance(raw, Mapping):
        field = raw.get
    elif isinstance(raw, (tuple, list, np.ndarray)):
        point = _unit_point(raw)
        return _Entity(None, point, True) if point is not None else None
    else:
        def field(name: str, default: Any = None) -> Any:
            return getattr(raw, name, default)

    if not field("visible", True) or field("missed", 0):
        return None
    point = _unit_point(field("xy"))
    if point is None:
        point = _unit_point((field("x", field("cx")), field("y", field("cy"))))
    if point is None:
        return None
    identity = next((value for name in ("track_id", "id", "eid", "handle_id", "mark_id")
                     if isinstance(value := field(name), (str, int, np.integer))), None)
    roles = (str(field(name, "")).casefold() for name in ("role", "kind", "kind_hint"))
    eligible = not any(role in _FORBIDDEN_ROLES for role in roles) and not any(
        field(name, False) for name in (
            "dangerous", "is_dangerous", "hazard", "is_hazard", "is_hazard_candidate", "is_hero",
        )
    )
    return _Entity(int(identity) if isinstance(identity, np.integer) else identity, point, eligible)


def _present(target: _Entity, tracks: tuple[_Entity, ...], radius: float) -> bool:
    x, y = target.xy
    return any(
        (target.identity is not None and target.identity == item.identity)
        or (target.eligible == item.eligible and hypot(x - item.xy[0], y - item.xy[1]) <= radius)
        for item in tracks
    )


class VisualRewardDetector:
    """Consume screenshots in frame order with optional normalized entity tracks.

    Images are uint8, grayscale, BGR or BGRA. Entity tracks may be coordinates,
    mappings or objects with normalized x/y (or cx/cy), an optional stable ID,
    and a role or hazard flag. Passing an empty current list asserts visibility
    was measured. Omitting it leaves disappearance unverified.

    HUD ticks are neutral. A cut is neutral unless progress_confirmed carries
    independent progression evidence during that cut. Pickups are confirmed on
    the observation after disappearance. Global recovery uses observations, so
    sampling the stream at a regular stride does not change the frame window.
    """

    def __init__(self, *, min_confidence: float = 0.55, contact_radius: float = 0.065) -> None:
        if not 0 <= min_confidence <= 1 or not 0 < contact_radius <= 1:
            raise ValueError("invalid confidence threshold or contact radius")
        self.min_confidence = min_confidence
        self.contact_radius = contact_radius
        self.reset_game()

    def reset_game(self) -> None:
        """Begin a new game with no learned noise or exploration history."""
        self._hud_noise = np.zeros(_HUD_GRID, dtype=bool)
        self._visited = np.zeros((_GRID_SIZE, _GRID_SIZE), dtype=bool)
        self._visited_count = 0
        self._hashes: dict[int, int] = {}
        self._observation = 0
        self.on_restart()

    def on_restart(self) -> None:
        """Clear frame-to-frame state while retaining what this game has taught us."""
        self._last_frame: int | None = None
        self._image_shape: tuple[int, ...] | None = None
        self._scene: _Scene | None = None
        self._excursion: _Excursion | None = None
        self._hud: np.ndarray | None = None
        self._hud_activity = np.zeros(_HUD_GRID, dtype=np.float32)
        self._hud_quiet = np.zeros(_HUD_GRID, dtype=np.uint8)
        self._hud_pending: tuple[int, np.ndarray, int] | None = None
        self._hero: tuple[float, float] | None = None
        self._exploration_anchor: tuple[float, float] | None = None
        self._pickup_pending: tuple[int, tuple[_Entity, ...]] | None = None

    def _global_events(
        self, frame: int, previous: _Scene, scene: _Scene, progress_confirmed: bool,
    ) -> tuple[bool, VisualEvent | None]:
        pending = self._excursion
        if pending is None:
            disruptive, flash = _scene_change(previous, scene)
            if disruptive:
                self._excursion = _Excursion(
                    previous, scene, frame, flash, _camera_shift(previous, scene), progress_confirmed,
                )
            return disruptive, None

        if _same_scene(pending.origin, scene):
            self._excursion = None
            if 2 <= pending.age <= 4 and (pending.flash or pending.shake):
                return True, VisualEvent(frame, "screen_flash_harm", 0.86, -1, {
                    "onset_frame": pending.onset, "disturbed_observations": pending.age,
                    "flash": pending.flash, "camera_shift": pending.shake,
                })
            return True, None

        pending.progress |= progress_confirmed
        pending.age += 1
        if _same_scene(pending.target, scene):
            pending.stable += 1
        else:
            pending.target = scene
            pending.stable = 1
            _, flash = _scene_change(pending.origin, scene)
            pending.flash |= flash
            if not pending.shake and not pending.flash:
                pending.shake = _camera_shift(pending.origin, scene)

        # Allow a brief flash/shake to settle and wait through featureless fades.
        transition_age = 5 if pending.flash or pending.shake else 4
        if pending.age >= transition_age and pending.stable >= 3 and scene.contrast >= 6:
            distance = _structure_distance(pending.origin, scene)
            if distance >= 0.62:
                self._excursion = None
                return True, VisualEvent(frame, "level_transition", 0.83, int(pending.progress), {
                    "onset_frame": pending.onset,
                    "hash_distance": (pending.origin.signature ^ scene.signature).bit_count(),
                })
        if pending.age >= 12:
            self._excursion = None
        return True, None

    def _hud_event(self, frame: int, band: np.ndarray) -> VisualEvent | None:
        previous, self._hud = self._hud, band
        if previous is None:
            return None
        changed = np.abs(band - previous) >= 18
        if changed.ndim == 3:
            changed = changed[..., 0] | changed[..., 1] | changed[..., 2]
        counts = changed.reshape(2, 2, _HUD_ROWS // 2, 16, _HUD_COLS // 16).sum(axis=(2, 4))
        active = counts >= 3
        self._hud_activity *= 0.8
        self._hud_activity += 0.30 * active
        self._hud_noise |= self._hud_activity >= 0.60
        quiet = self._hud_quiet >= 2
        self._hud_quiet = np.where(active, 0, np.minimum(self._hud_quiet + 1, 3))

        event = None
        pending = self._hud_pending
        self._hud_pending = None
        if pending is not None:
            onset, cells, remaining = pending
            if not np.any((active | self._hud_noise) & cells):
                if remaining == 1:
                    event = VisualEvent(frame, "hud_tick", 0.60, 0, {
                        "onset_frame": onset, "cells": int(cells.sum()),
                    })
                else:
                    self._hud_pending = onset, cells, remaining - 1

        cells = active & ~self._hud_noise
        cell_count = int(cells.sum())
        if self._hud_pending is None and 1 <= cell_count <= 8 and np.all(quiet[cells]):
            bands, _, cols = np.nonzero(cells)
            if bands[0] == bands[-1] and np.ptp(cols) <= 5 and counts[cells].sum() <= 0.13 * _HUD_ROWS * _HUD_COLS:
                self._hud_pending = frame, cells, 3
        return event

    def _pickup_event(
        self, frame: int, hero: tuple[float, float] | None,
        prev_entities: Iterable[Any] | None, curr_entities: Iterable[Any] | None,
    ) -> VisualEvent | None:
        pending, self._pickup_pending = self._pickup_pending, None
        if curr_entities is None or hero is None:
            return None
        if pending is None and (prev_entities is None or self._hero is None):
            return None
        current = tuple(entry for raw in curr_entities if (entry := _entity(raw)) is not None)
        match_radius = self.contact_radius * 0.5
        event = None
        if pending is not None:
            origin, targets = pending
            confirmed = tuple(target for target in targets if not _present(target, current, match_radius))
            if confirmed:
                confidence = 0.88 if any(target.identity is not None for target in confirmed) else 0.68
                event = VisualEvent(frame, "pickup_vanish", confidence, 1, {
                    "disappearance_frame": origin, "entities": tuple(target.identity for target in confirmed),
                })
        if prev_entities is not None and self._hero is not None:
            previous = tuple(entry for raw in prev_entities if (entry := _entity(raw)) is not None)
            missing = tuple(target for target in previous if not _present(target, current, match_radius))
            # Widespread simultaneous track loss is compatible with a tracker reset.
            if len(missing) == 1 or (missing and len(missing) <= len(previous) // 2):
                touched = tuple(target for target in missing if target.eligible and min(
                    hypot(self._hero[0] - target.xy[0], self._hero[1] - target.xy[1]),
                    hypot(hero[0] - target.xy[0], hero[1] - target.xy[1]),
                ) <= self.contact_radius)
                if touched:
                    self._pickup_pending = frame, touched
        return event

    def _novelty_event(
        self, frame: int, scene: _Scene, hero: tuple[float, float] | None,
    ) -> VisualEvent | None:
        # Learn stable backdrop hashes across the whole game, including idle
        # observations. Stationary animation never earns spatial coverage.
        stable = self._scene is None or (scene.signature ^ self._scene.signature).bit_count() <= 3
        event = None
        anchor = self._exploration_anchor
        if hero is None:
            self._exploration_anchor = None
        elif anchor is None or hypot(hero[0] - anchor[0], hero[1] - anchor[1]) >= 0.5 / _GRID_SIZE:
            x = min(_GRID_SIZE - 1, int(hero[0] * _GRID_SIZE))
            y = min(_GRID_SIZE - 1, int(hero[1] * _GRID_SIZE))
            if anchor is None or (x, y) != tuple(min(_GRID_SIZE - 1, int(p * _GRID_SIZE)) for p in anchor):
                self._exploration_anchor = hero
            if not self._visited[y, x]:
                self._visited[y, x] = True
                self._visited_count += 1
                if anchor is not None:
                    familiarity = max((
                        (1 - max(0, (known ^ scene.signature).bit_count() - 3) / 61) *
                        2.0 ** (-(self._observation - seen - 1) / _HASH_HALF_LIFE)
                        for known, seen in self._hashes.items()
                    ), default=1.0) if stable else 1.0
                    event = VisualEvent(frame, "novelty_progress", 0.74, 1, {
                        "cell": (x, y),
                        "visited_cells": self._visited_count,
                        "coverage": self._visited_count / _GRID_SIZE**2,
                        "coverage_entropy": log2(self._visited_count) / log2(_GRID_SIZE**2),
                        "hash_novelty": 1 - familiarity,
                        "novelty": 0.15 + 0.15 * (1 - familiarity),
                    })
        if stable:
            self._hashes.pop(scene.signature, None)
            self._hashes[scene.signature] = self._observation
            if len(self._hashes) > _HASH_HISTORY:
                del self._hashes[next(iter(self._hashes))]
        return event

    def update(
        self, frame: int, image: np.ndarray, hero_xy: tuple[float, float] | None = None,
        prev_entities: Iterable[Any] | None = None, curr_entities: Iterable[Any] | None = None,
        *, progress_confirmed: bool = False,
    ) -> VisualRewardSummary:
        """Return events confirmed while processing this observation."""
        started = perf_counter()
        if (image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (3, 4))
                or min(image.shape[:2]) < 3 or image.dtype != np.uint8):
            raise ValueError("expected a uint8 grayscale, BGR or BGRA screenshot")
        if image.ndim == 3:
            image = image[..., :3]

        events: tuple[VisualEvent, ...] = ()
        if frame != self._last_frame:
            if self._last_frame is not None and (frame < self._last_frame or image.shape != self._image_shape):
                self.on_restart()
            self._last_frame, self._image_shape = frame, image.shape
            self._observation += 1
            depth = max(1, int(image.shape[0] * 0.12))
            scene = _describe(image[depth:-depth])
            hero = _unit_point(hero_xy)
            disruptive, global_event = (False, None) if self._scene is None else self._global_events(
                frame, self._scene, scene, progress_confirmed,
            )
            if disruptive:
                self._hud = self._hud_pending = self._pickup_pending = self._hero = None
                self._exploration_anchor = None
                self._hud_quiet.fill(0)
                if global_event is not None and global_event.confidence >= self.min_confidence:
                    events = (global_event,)
            else:
                detected = (
                    self._hud_event(frame, _hud_bands(image, depth)),
                    self._pickup_event(frame, hero, prev_entities, curr_entities),
                    self._novelty_event(frame, scene, hero),
                )
                self._hero = hero
                events = tuple(event for event in detected
                               if event is not None and event.confidence >= self.min_confidence)
            self._scene = scene

        reward = max((event.confidence for event in events
                      if event.polarity == 1 and event.kind != "novelty_progress"), default=0.0)
        harm = max((event.confidence for event in events if event.polarity == -1), default=0.0)
        novelty = max((event.details["novelty"] for event in events
                       if event.kind == "novelty_progress"), default=0.0)
        confidence = max((event.confidence for event in events), default=0.0)
        return VisualRewardSummary(
            frame, reward, harm, novelty, confidence,
            events or (VisualEvent(frame, "no_effect", 0.0, 0, {}),),
            (perf_counter() - started) * 1000,
        )
