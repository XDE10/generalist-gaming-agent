"""Frame-accurate ActionLedger aligned with GGA's lockstep observation/input semantics.

Key protocol truths (data/gga/protocol.py & data/gga/inputs.py):
- Grid point `f` draws its JPEG frame BEFORE inputs scheduled at `f` take effect.
- `obs.held` and `obs.program` reflect the state AFTER inputs at `f` take effect.
- `obs.program` entries have half-open episode frame intervals `[start_frame, end_frame)`.
- Therefore, when a 4-frame pulse runs on `[4, 8)` and releases at frame `8`:
  - At `f=8`, `obs.program` only lists `[8, 208)` (empty), and `obs.held` is empty.
  - Yet frames `5, 6, 7` AND the pre-input drawn pixel image of frame `8` were produced
    under the `[4, 8)` key state!

ActionLedger retains the previously confirmed program schedule and commits exact
`pre_input(f)` / `post_input(f)` records on every observation receipt, explicitly
marking unrecoverable intervals (e.g., `input_failed`, `release_failed`, missing history)
as UNKNOWN rather than silently backfilling `(0, 0)` or future keys.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FrameInputState:
    epoch: int
    frame: int
    keys: tuple[str, ...]
    buttons: tuple[str, ...]
    pointer: tuple[int, int] | None
    keys_known: bool
    buttons_known: bool
    pointer_known: bool
    provenance: str  # "program" | "held" | "reconstructed" | "unknown"


def direction_from_keys(keys: tuple[str, ...] | list[str]) -> tuple[float, float]:
    ks = {k.lower() for k in keys}
    ax = 0.0
    ay = 0.0
    if ks & {"arrowleft", "a", "left", "j"}:
        ax -= 1.0
    if ks & {"arrowright", "d", "right", "l"}:
        ax += 1.0
    if ks & {"arrowup", "w", "up", "i"}:
        ay -= 1.0
    if ks & {"arrowdown", "s", "down", "k"}:
        ay += 1.0
    norm = math.hypot(ax, ay)
    if norm > 0:
        ax /= norm
        ay /= norm
    return ax, ay


def _step_to_state(
    epoch: int,
    frame: int,
    step: dict[str, Any],
    fallback_pointer: tuple[int, int] | None,
    pointer_known: bool,
    provenance: str,
) -> FrameInputState:
    keys = tuple(sorted(str(k) for k in (step.get("keys") or ())))
    buttons = tuple(sorted(str(b) for b in (step.get("buttons") or ())))
    x, y = step.get("x"), step.get("y")
    if x is not None and y is not None:
        ptr = (int(x), int(y))
        ptr_known = True
    else:
        ptr = fallback_pointer
        ptr_known = pointer_known
    return FrameInputState(
        epoch=epoch,
        frame=frame,
        keys=keys,
        buttons=buttons,
        pointer=ptr,
        keys_known=True,
        buttons_known=True,
        pointer_known=ptr_known,
        provenance=provenance,
    )


def _unknown_state(epoch: int, frame: int, provenance: str = "unknown") -> FrameInputState:
    return FrameInputState(
        epoch=epoch,
        frame=frame,
        keys=(),
        buttons=(),
        pointer=None,
        keys_known=False,
        buttons_known=False,
        pointer_known=False,
        provenance=provenance,
    )


class ActionLedger:
    """Authoritative frame-addressed input state ledger for a single Agent instance."""

    def __init__(self, max_frames: int = 600) -> None:
        self.max_frames = max_frames
        self.reset_game()

    def reset_game(self) -> None:
        self.epoch: int = 0
        self._last_elapsed_s: float = -1.0
        self._prev_obs_frame: int | None = None
        self._prev_program: list[dict[str, Any]] = []
        self._prev_post_state: FrameInputState | None = None
        self._pending_intent: tuple[str, dict[str, Any]] | None = None
        self._pre_by_frame: dict[tuple[int, int], FrameInputState] = {}
        self._post_by_frame: dict[tuple[int, int], FrameInputState] = {}
        self._frame_order: deque[tuple[int, int]] = deque(maxlen=self.max_frames)
        self.grid_hits: int = 0
        self.grid_misses: int = 0
        self.refused_count: int = 0
        self.dropped_count: int = 0

    def record_intent(self, tool: str, params: dict[str, Any]) -> None:
        self._pending_intent = (str(tool), dict(params or {}))

    def _store_pre(self, state: FrameInputState) -> None:
        key = (state.epoch, state.frame)
        if key not in self._pre_by_frame:
            if len(self._frame_order) == self._frame_order.maxlen:
                old = self._frame_order.popleft()
                self._pre_by_frame.pop(old, None)
                self._post_by_frame.pop(old, None)
            self._frame_order.append(key)
        self._pre_by_frame[key] = state

    def _store_post(self, state: FrameInputState) -> None:
        self._post_by_frame[(state.epoch, state.frame)] = state

    @staticmethod
    def _lookup_program_interval(
        program: list[dict[str, Any]],
        frame: int,
        inclusive_end_for_pre_draw: bool,
    ) -> dict[str, Any] | None:
        """Find the program entry governing frame `f`.

        For `pre_input(f)` (what produced the pixel frame drawn at `f` BEFORE any step
        starting at `f` applies), a step spanning `[start, end)` governs `f` when
        `start < f <= end` (i.e. it was active during the frame interval `(f-1 -> f]`).
        For `post_input(f)`, it governs when `start <= f < end`.
        """
        for step in program:
            s = int(step.get("start_frame", -1))
            e = int(step.get("end_frame", -1))
            if inclusive_end_for_pre_draw:
                if s < frame <= e:
                    return step
            else:
                if s <= frame < e:
                    return step
        return None

    def on_observation(self, obs: Any) -> dict[str, Any]:
        """Ingest a new Observation and commit exact pre/post input history."""
        elapsed_s = float(getattr(obs, "elapsed_s", 0.0) or 0.0)
        last_action = dict(getattr(obs, "last_action", None) or {})
        curr_frame = int(getattr(obs, "frame", 0) or 0)
        cadence = int((getattr(obs, "info", None) or {}).get("grid_frames", 4) or 4)
        held = dict(getattr(obs, "held", None) or {})
        curr_program = list(getattr(obs, "program", None) or [])

        # 1. Detect new game or reload/relaunch epoch boundary
        is_new_game = (
            self._prev_obs_frame is not None
            and (elapsed_s < self._last_elapsed_s - 1e-6 or (elapsed_s == self._last_elapsed_s and not last_action))
        )
        if is_new_game:
            self.reset_game()

        dropped = list(last_action.get("dropped") or [])
        reloaded = any(d.get("code") in ("reload", "relaunch") for d in dropped)
        input_error = any(d.get("code") in ("input_failed", "release_failed") for d in dropped)
        if dropped:
            self.dropped_count += len(dropped)
        if last_action and last_action.get("ok") is False:
            self.refused_count += 1

        if reloaded:
            self.epoch += 1
            self._prev_program = []
            self._prev_post_state = None
            self._prev_obs_frame = None

        # Telemetry: grid hit vs miss
        if self._prev_obs_frame is not None and not reloaded:
            delta_f = curr_frame - self._prev_obs_frame
            if delta_f <= cadence:
                self.grid_hits += 1
            else:
                self.grid_misses += 1

        # 2. Anchor current post-input state directly from obs.held / obs.program
        ptr_raw = held.get("pointer")
        curr_ptr = (int(ptr_raw[0]), int(ptr_raw[1])) if ptr_raw and len(ptr_raw) == 2 else None
        curr_post = FrameInputState(
            epoch=self.epoch,
            frame=curr_frame,
            keys=tuple(sorted(str(k) for k in (held.get("keys") or ()))),
            buttons=tuple(sorted(str(b) for b in (held.get("buttons") or ()))),
            pointer=curr_ptr,
            keys_known=True,
            buttons_known=True,
            pointer_known=True,
            provenance="held",
        )

        # 3. Commit exact pre_input(f) for every frame in (prev_frame .. curr_frame]
        if self._prev_obs_frame is None:
            # First observation of this game/epoch: nothing held before frame 0 unless program says so
            self._store_pre(
                FrameInputState(
                    epoch=self.epoch,
                    frame=curr_frame,
                    keys=(),
                    buttons=(),
                    pointer=None,
                    keys_known=True,
                    buttons_known=True,
                    pointer_known=True,
                    provenance="reconstructed",
                )
            )
        elif input_error:
            # Loss event has no exact sub-grid timestamp -> mark entire gap explicitly UNKNOWN
            for f in range(self._prev_obs_frame + 1, curr_frame + 1):
                self._store_pre(_unknown_state(self.epoch, f, "unknown_dropped"))
        else:
            prev_f = self._prev_obs_frame
            running_ptr = self._prev_post_state.pointer if self._prev_post_state else None
            running_ptr_known = self._prev_post_state.pointer_known if self._prev_post_state else False

            for f in range(prev_f + 1, curr_frame + 1):
                # Look up what was active on the interval (f-1 -> f] BEFORE inputs at `f` apply
                step = self._lookup_program_interval(self._prev_program, f, inclusive_end_for_pre_draw=True)
                if step is not None:
                    st = _step_to_state(
                        self.epoch, f, step, running_ptr, running_ptr_known, "program"
                    )
                    running_ptr = st.pointer
                    running_ptr_known = st.pointer_known
                    self._store_pre(st)
                elif self._prev_program:
                    # Program existed and ended strictly before f (after watchdog release -> empty)
                    last_end = max(int(s.get("end_frame", -1)) for s in self._prev_program)
                    if f > last_end:
                        st = FrameInputState(
                            epoch=self.epoch,
                            frame=f,
                            keys=(),
                            buttons=(),
                            pointer=running_ptr,
                            keys_known=True,
                            buttons_known=True,
                            pointer_known=running_ptr_known,
                            provenance="reconstructed",
                        )
                        self._store_pre(st)
                    else:
                        self._store_pre(_unknown_state(self.epoch, f, "unknown_gap"))
                elif self._prev_post_state is not None and self._prev_post_state.keys_known:
                    # No program was running at prev_f -> held state persisted unchanged until f
                    self._store_pre(
                        FrameInputState(
                            epoch=self.epoch,
                            frame=f,
                            keys=self._prev_post_state.keys,
                            buttons=self._prev_post_state.buttons,
                            pointer=running_ptr,
                            keys_known=True,
                            buttons_known=True,
                            pointer_known=running_ptr_known,
                            provenance="reconstructed",
                        )
                    )
                else:
                    self._store_pre(_unknown_state(self.epoch, f, "unknown_no_anchor"))

        self._store_post(curr_post)
        self._last_elapsed_s = elapsed_s
        self._prev_obs_frame = curr_frame
        self._prev_program = curr_program
        self._prev_post_state = curr_post
        self._pending_intent = None

        return {
            "epoch": self.epoch,
            "frame": curr_frame,
            "new_game": is_new_game,
            "reloaded": reloaded,
            "input_error": input_error,
        }

    def pre_input(self, frame: int, epoch: int | None = None) -> FrameInputState:
        ep = self.epoch if epoch is None else epoch
        st = self._pre_by_frame.get((ep, frame))
        if st is not None:
            return st
        return _unknown_state(ep, frame, "unknown_missing")

    def post_input(self, frame: int, epoch: int | None = None) -> FrameInputState:
        ep = self.epoch if epoch is None else epoch
        st = self._post_by_frame.get((ep, frame))
        if st is not None:
            return st
        return _unknown_state(ep, frame, "unknown_missing")

    def interval_direction_exposure(
        self, start_frame_exclusive: int, end_frame_inclusive: int, epoch: int | None = None
    ) -> tuple[float, float, float]:
        """Compute mean directional exposure over `(start_frame_exclusive .. end_frame_inclusive]`.

        Returns `(ax, ay, known_ratio)` where `known_ratio in [0, 1]`.
        """
        ep = self.epoch if epoch is None else epoch
        if end_frame_inclusive <= start_frame_exclusive:
            st = self.pre_input(end_frame_inclusive, ep)
            if not st.keys_known:
                return 0.0, 0.0, 0.0
            ax, ay = direction_from_keys(st.keys)
            return ax, ay, 1.0

        total = 0
        known = 0
        sum_x = 0.0
        sum_y = 0.0
        for f in range(start_frame_exclusive + 1, end_frame_inclusive + 1):
            total += 1
            st = self.pre_input(f, ep)
            if st.keys_known:
                known += 1
                dx, dy = direction_from_keys(st.keys)
                sum_x += dx
                sum_y += dy
        if known == 0 or total == 0:
            return 0.0, 0.0, 0.0
        return sum_x / known, sum_y / known, known / float(total)
