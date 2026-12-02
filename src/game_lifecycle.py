"""Conservative game lifecycle classifier: scene transitions are not deaths."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class LifecycleState(str, Enum):
    UNKNOWN = "unknown"
    GAMEPLAY = "gameplay"
    DEATH_SUSPECTED = "death_suspected"
    REENTRY = "reentry"
    RESPAWN_SUSPECTED = "respawn_suspected"


@dataclass(frozen=True)
class LifecycleEvent:
    state: LifecycleState
    scene_cut: bool
    death_suspected: bool
    respawn_suspected: bool


class GameLifecycle:
    """Requires independent death evidence; a scene cut alone only reports a cut."""

    def __init__(self, confirmation_frames: int = 2) -> None:
        self.confirmation_frames = max(1, int(confirmation_frames))
        self.state = LifecycleState.UNKNOWN
        self._death_evidence = 0
        self._gameplay_after_death = 0

    def reset(self) -> None:
        self.state = LifecycleState.UNKNOWN
        self._death_evidence = 0
        self._gameplay_after_death = 0

    def update(
        self,
        *,
        scene_cut: bool = False,
        health_zero: bool = False,
        death_ui: bool = False,
        hero_visible: bool = False,
        gameplay_evidence: bool = False,
    ) -> LifecycleEvent:
        # Scene transition is orthogonal to death. Require explicit HUD/UI evidence.
        if health_zero or death_ui:
            self._death_evidence += 1
        else:
            self._death_evidence = max(0, self._death_evidence - 1)

        if self._death_evidence >= self.confirmation_frames:
            self.state = LifecycleState.DEATH_SUSPECTED

        if (self.state == LifecycleState.DEATH_SUSPECTED and gameplay_evidence
                and not health_zero and not death_ui):
            self._gameplay_after_death += 1
            if self._gameplay_after_death >= self.confirmation_frames:
                self.state = LifecycleState.RESPAWN_SUSPECTED
        elif self.state == LifecycleState.RESPAWN_SUSPECTED and gameplay_evidence:
            self.state = LifecycleState.GAMEPLAY
            self._death_evidence = 0
            self._gameplay_after_death = 0
        elif self.state == LifecycleState.UNKNOWN and gameplay_evidence:
            self.state = LifecycleState.GAMEPLAY

        return LifecycleEvent(
            state=self.state,
            scene_cut=bool(scene_cut),
            death_suspected=self.state == LifecycleState.DEATH_SUSPECTED,
            respawn_suspected=self.state == LifecycleState.RESPAWN_SUSPECTED,
        )
