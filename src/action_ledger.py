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
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

if __package__:
    from .game_compiler.contracts import finite_number, positive_int
else:
    from game_compiler.contracts import finite_number, positive_int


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


def receipt_status(
    receipt: dict[str, Any], tool: str, source: int, cadence: int, through_frame: int,
) -> tuple[bool | None, str | None]:
    """Classify an actual action verdict against the submitted grid decision."""
    if not any(k in receipt for k in ("tool", "ok", "frame", "received_frame")):
        return None, "no_receipt"
    if any(drop.get("code") in ("reload", "relaunch", "input_failed", "release_failed")
           for drop in receipt.get("dropped") or ()):
        return None, "dropped"
    if receipt.get("notice"):
        return None, "harness_notice"
    if receipt.get("ok") is not True:
        return None, "refused_or_unknown_ok"
    if receipt.get("tool") != tool:
        return None, "tool_mismatch"
    target = receipt.get("frame")
    received = receipt.get("received_frame")
    if type(target) is not int or type(received) is not int:
        return None, "missing_frame"
    if target <= source or received < source:
        return None, "stale_or_source_frame"
    if target > through_frame:
        return None, "unobserved_target_frame"
    if received >= target or target % cadence != 0:
        return None, "invalid_frame_order"
    return target == (source // cadence + 1) * cadence, None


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
        keys_known="keys" in step and step["keys"] is not None,
        buttons_known="buttons" in step and step["buttons"] is not None,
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
        if max_frames < 1:
            raise ValueError("max_frames must be positive")
        self.max_frames = max_frames
        self.reset_game()

    def reset_game(self) -> None:
        self.epoch: int = 0
        self.episode_epoch: int = getattr(self, "episode_epoch", 0) + 1
        self._last_elapsed_s: float = -1.0
        self._prev_obs_frame: int | None = None
        self._first_obs_clock: tuple[int, float] | None = None
        self._prev_program: list[dict[str, Any]] = []
        self._prev_post_state: FrameInputState | None = None
        self._pending_intent: dict[str, Any] | None = None
        self._pre_by_frame: dict[tuple[int, int], FrameInputState] = {}
        self._post_by_frame: dict[tuple[int, int], FrameInputState] = {}
        self._frame_order: deque[tuple[int, int]] = deque(maxlen=self.max_frames)
        self.grid_hits: int = 0
        self.grid_misses: int = 0
        self.receipt_hits: int = 0
        self.receipt_misses: int = 0
        self.receipt_mismatch_count: int = 0
        self.no_receipt_turns: int = 0
        self.duplicate_frame_turns: int = 0
        self.obs_skipped_grids: int = 0
        self.refused_count: int = 0
        self.dropped_count: int = 0
        self.replaced_count: int = 0
        self.last_receipt: dict[str, Any] = {}

    @property
    def pending_source_frame(self) -> int | None:
        return self._pending_intent["source_frame"] if self._pending_intent is not None else None

    def finish_episode(self) -> None:
        """Discard an outstanding decision once no later input boundary can occur."""
        self._pending_intent = None

    def record_intent(
        self,
        tool: str,
        params: dict[str, Any],
        *,
        source_frame: int | None = None,
        decision_id: int | None = None,
    ) -> None:
        self._pending_intent = {
            "tool": str(tool),
            "params": deepcopy(params or {}),
            "source_frame": self._prev_obs_frame if source_frame is None else int(source_frame),
            "decision_id": decision_id,
            "epoch": self.epoch,
        }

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
        elapsed_s = finite_number(getattr(obs, "elapsed_s", 0.0))
        last_action = dict(getattr(obs, "last_action", None) or {})
        raw_frame = finite_number(getattr(obs, "frame", 0))
        curr_frame = int(raw_frame) if raw_frame is not None else (self._prev_obs_frame or 0)
        cadence = positive_int((getattr(obs, "info", None) or {}).get("grid_frames"), 4)
        held = dict(getattr(obs, "held", None) or {})
        curr_program = list(getattr(obs, "program", None) or [])
        clock = curr_frame, elapsed_s

        # 1. Detect new game or reload/relaunch epoch boundary
        # A game may end before returning a receipt for its first observation.
        repeated_first_packet = (
            elapsed_s is not None and raw_frame is not None
            and clock == self._first_obs_clock == (self._prev_obs_frame, self._last_elapsed_s)
            and not last_action and not curr_program
            and not held.get("keys") and not held.get("buttons")
            and not getattr(obs, "program_left_s", 0.0)
        )
        is_new_game = (
            self._prev_obs_frame is not None
            and (repeated_first_packet or curr_frame < self._prev_obs_frame
                 or elapsed_s is not None and elapsed_s < self._last_elapsed_s - 1e-6)
        )
        if is_new_game:
            self.reset_game()
        if self._first_obs_clock is None and elapsed_s is not None and raw_frame is not None:
            self._first_obs_clock = clock

        dropped = list(last_action.get("dropped") or [])
        reloaded = any(d.get("code") in ("reload", "relaunch") for d in dropped)
        input_error = any(d.get("code") in ("input_failed", "release_failed") for d in dropped)
        if dropped:
            self.dropped_count += len(dropped)
        if last_action and last_action.get("ok") is False:
            self.refused_count += 1
        if last_action and last_action.get("replaced"):
            self.replaced_count += 1

        reset_reason: str | None = "new_game" if is_new_game else None
        if reloaded:
            self.epoch += 1
            reset_reason = "reload"
            self._prev_program = []
            self._prev_post_state = None
            self._prev_obs_frame = None

        # Telemetry: strictly separate real matched receipts from stale/wrong-tool/refused/drop-only dicts!
        skipped_grids = 0
        pending = self._pending_intent
        has_action_receipt = bool(
            last_action and any(k in last_action for k in ("tool", "ok", "frame", "received_frame"))
        )
        raw_target = last_action.get("frame") if has_action_receipt else None
        target_f = int(raw_target) if isinstance(raw_target, int) and not isinstance(raw_target, bool) else None
        raw_recv = last_action.get("received_frame") if has_action_receipt else None
        recv_f = int(raw_recv) if isinstance(raw_recv, int) and not isinstance(raw_recv, bool) else None
        receipt_ok = last_action.get("ok") if has_action_receipt else None
        receipt_tool = last_action.get("tool") if has_action_receipt else None

        invalid_reason: str | None = None
        matched_decision_id: int | None = None
        matched_tool: str | None = None
        source_frame: int | None = None
        next_grid_hit: bool | None = None

        is_dup_frame = (self._prev_obs_frame is not None and not reloaded and curr_frame == self._prev_obs_frame)
        if self._prev_obs_frame is not None and not reloaded:
            delta_f = curr_frame - self._prev_obs_frame
            if delta_f == 0:
                self.duplicate_frame_turns += 1
            elif delta_f > 0:
                skipped_grids = max(0, (delta_f - 1) // cadence)
                self.obs_skipped_grids += skipped_grids

        if pending is not None:
            src_f = pending.get("source_frame")
            p_tool = pending.get("tool")
            p_dec = pending.get("decision_id")
            if reloaded or input_error or pending["epoch"] != self.epoch:
                invalid_reason = "dropped"
            elif is_dup_frame:
                invalid_reason = "duplicate_frame"
            elif src_f is None:
                invalid_reason = "missing_source_frame"
            else:
                next_grid_hit, invalid_reason = receipt_status(last_action, p_tool, src_f, cadence, curr_frame)
            if invalid_reason is None:
                matched_decision_id = p_dec
                matched_tool = p_tool
                source_frame = src_f
                if next_grid_hit:
                    self.receipt_hits += 1
                    self.grid_hits += 1
                else:
                    self.receipt_misses += 1
                    self.grid_misses += 1
            elif invalid_reason in ("no_receipt", "missing_frame", "missing_source_frame"):
                self.no_receipt_turns += 1
            elif invalid_reason != "duplicate_frame":
                self.receipt_mismatch_count += 1

        receipt: dict[str, Any] = {
            "has_receipt": has_action_receipt,
            "matched": matched_decision_id is not None or (matched_tool is not None),
            "invalid_reason": invalid_reason,
            "ok": receipt_ok,
            "tool": receipt_tool,
            "target_frame": target_f,
            "received_frame": recv_f,
            "run_frame": last_action.get("run_frame"),
            "wall_latency_s": last_action.get("wall_latency_s"),
            "replaced": last_action.get("replaced", False),
            "notice": last_action.get("notice") if has_action_receipt else None,
            "dropped": dropped,
            "matched_decision_id": matched_decision_id,
            "matched_tool": matched_tool,
            "matched_params": pending["params"] if matched_tool is not None and pending is not None else None,
            "source_frame": source_frame,
            "next_grid_hit": next_grid_hit,
        }
        self.last_receipt = receipt

        # 2. Anchor current post-input state directly from obs.held (mark missing fields explicitly unknown)
        keys_present = isinstance(held.get("keys"), (list, tuple))
        btns_present = isinstance(held.get("buttons"), (list, tuple))
        ptr_raw = held.get("pointer")
        has_coords = isinstance(ptr_raw, (list, tuple)) and len(ptr_raw) == 2
        curr_ptr = (int(ptr_raw[0]), int(ptr_raw[1])) if has_coords else None
        ptr_present = "pointer" in held and (ptr_raw is None or has_coords)
        curr_post = FrameInputState(
            epoch=self.epoch,
            frame=curr_frame,
            keys=tuple(sorted(str(k) for k in (held.get("keys") or ()))) if keys_present else (),
            buttons=tuple(sorted(str(b) for b in (held.get("buttons") or ()))) if btns_present else (),
            pointer=curr_ptr,
            keys_known=keys_present,
            buttons_known=btns_present,
            pointer_known=ptr_present,
            provenance="held" if keys_present else "unknown_held",
        )

        # 3. Commit exact pre_input(f) for every frame in (prev_frame .. curr_frame]
        if self._prev_obs_frame is None:
            # First observation of game/reload: no trusted prior anchor unless frame == 0
            if curr_frame == 0 and not reloaded:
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
            else:
                self._store_pre(_unknown_state(self.epoch, curr_frame, "unknown_no_anchor"))
        elif input_error:
            # Loss event has no exact sub-grid timestamp -> mark entire gap explicitly UNKNOWN
            for f in range(max(self._prev_obs_frame + 1, curr_frame - self.max_frames + 1), curr_frame + 1):
                self._store_pre(_unknown_state(self.epoch, f, "unknown_dropped"))
        else:
            prev_f = self._prev_obs_frame
            # If a brand-new action took effect strictly inside (prev_f, curr_frame) without an anchor,
            # frames after that mid-gap target_f cannot be safely extrapolated from prev_program.
            may_change_input = receipt_ok is not False and receipt_tool != "skip"
            mid_gap_action_frame = target_f if may_change_input and target_f is not None and prev_f < target_f < curr_frame else None
            # A missing receipt for a submitted replacement leaves its earliest
            # possible applied boundary unknown, even if a newer program is visible.
            if pending is not None and pending["tool"] != "skip" and (target_f is None or target_f <= prev_f):
                mid_gap_action_frame = (prev_f // cadence + 1) * cadence
            running_ptr = self._prev_post_state.pointer if self._prev_post_state else None
            running_ptr_known = self._prev_post_state.pointer_known if self._prev_post_state else False

            for f in range(prev_f + 1, curr_frame + 1):
                if mid_gap_action_frame is not None and f > mid_gap_action_frame:
                    self._store_pre(_unknown_state(self.epoch, f, "unknown_mid_gap_action"))
                    continue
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
                elif self._prev_post_state is not None:
                    self._store_pre(
                        FrameInputState(
                            epoch=self.epoch,
                            frame=f,
                            keys=self._prev_post_state.keys,
                            buttons=self._prev_post_state.buttons,
                            pointer=running_ptr,
                            keys_known=self._prev_post_state.keys_known,
                            buttons_known=self._prev_post_state.buttons_known,
                            pointer_known=running_ptr_known,
                            provenance="reconstructed",
                        )
                    )
                else:
                    self._store_pre(_unknown_state(self.epoch, f, "unknown_no_anchor"))

        if not is_dup_frame:
            self._store_post(curr_post)
            if elapsed_s is not None:
                self._last_elapsed_s = elapsed_s
            self._prev_obs_frame = curr_frame
            self._prev_program = curr_program
            self._prev_post_state = curr_post
            self._pending_intent = None

        return {
            "epoch": self.epoch,
            "episode_epoch": self.episode_epoch,
            "frame": curr_frame,
            "new_game": is_new_game,
            "reloaded": reloaded,
            "reset_reason": reset_reason,
            "input_error": input_error,
            "duplicate_frame": is_dup_frame,
            "receipt": receipt,
            "skipped_grids": skipped_grids,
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
