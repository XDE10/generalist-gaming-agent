"""Unified competition submission entry: ChimeraAgent implementing `Agent.step(obs, tools) -> Action`.

Used identically by:
- Official 4-game local lockstep runner (`src/local_observe.py`)
- 40-environment Game Forge OOD lockstep benchmark (`src/game_forge/runner.py`)
- Kaggle offline submission (`submission/agent.py` thin wrapper)

Maintains strict P0 <130ms responsiveness:
- Frame-accurate `ActionLedger` for zero-erasure input attribution
- 20Hz light / 10Hz heavy `NeuralVirtualMod` (with uniform 1/8 gray light frames)
- Clause-parsed + async offline OCR for bootstrap, HUD and terminal screens
- Shadow `DynamicsIdentifier` & protocol-validated safe fallback policy
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import deque
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .game_compiler.competition_orchestrator import CompetitionOrchestrator, OrchestratorStepPlan

try:
    from .action_ledger import ActionLedger
    from .dynamics_identifier import DynamicsIdentifier
    from .game_compiler.contracts import ActionProposal, FrameStamp
    from .game_compiler.competition_orchestrator import PolicyAvailability
    from .game_compiler.identify import OnlineCausalIdentifier
    from .game_compiler.memory import BestScoreRunManager, GameMemory
    from .game_compiler.progress import NumericHUDTracker
    from .game_compiler.program_runtime import is_release_proposal
    from .game_compiler.skills import release_inputs
    from .neural_virtual_mod import NeuralVirtualMod, VirtualModState, decode_jpeg_bgr
    from .ocr_helper import OCRStamp, OfflineOCRHelper
    from .ui_bootstrap import TERMINAL_UI, UIBootstrapEngine
except ImportError:
    from action_ledger import ActionLedger
    from dynamics_identifier import DynamicsIdentifier
    from game_compiler.contracts import ActionProposal, FrameStamp
    from game_compiler.competition_orchestrator import PolicyAvailability
    from game_compiler.identify import OnlineCausalIdentifier
    from game_compiler.memory import BestScoreRunManager, GameMemory
    from game_compiler.progress import NumericHUDTracker
    from game_compiler.program_runtime import is_release_proposal
    from game_compiler.skills import release_inputs
    from neural_virtual_mod import NeuralVirtualMod, VirtualModState, decode_jpeg_bgr
    from ocr_helper import OCRStamp, OfflineOCRHelper
    from ui_bootstrap import TERMINAL_UI, UIBootstrapEngine

_END_HEADING = re.compile(r"(?:game\s*over|defeat|victory|you (?:died|lose|win)|(?:final )?results|final score(?:\s*[:=]?\s*\d+)?)")
_RETRY_LABEL = re.compile(r"(?:play again|try again|retry|restart|press \w+ to (?:retry|restart|play again))")
_GAME_OVER = re.compile(r"game\s*over")


def _finite_number(value: Any) -> float | None:
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def _compiler_move_slots(controls: str) -> tuple[str | None, ...]:
    if __package__:
        from .game_compiler.evidence_extractor import movement_keys
    else:
        from game_compiler.evidence_extractor import movement_keys

    directions = dict(movement_keys((controls or "")[:1024], gameplay=True))
    return tuple(directions.get(direction, (None,))[0] for direction in ("right", "down", "left", "up"))


def _infer_move_keys(controls: str, *, legacy: bool = False) -> tuple[str, ...]:
    if not legacy:
        return tuple(key for key in _compiler_move_slots(controls) if key is not None)
    c = (controls or "").lower()
    if "wasd" in c:
        return ("d", "s", "a", "w")
    if "arrow" in c or "left and right" in c:
        return ("ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp")
    return ()


class _BudgetedVirtualMod(NeuralVirtualMod):
    allow_optical_flow = True

    def _estimate_ego_motion_ransac(self, prev_g: Any, curr_g: Any) -> tuple[float, float, float]:
        if self.allow_optical_flow:
            return super()._estimate_ego_motion_ransac(prev_g, curr_g)
        return 0.0, 0.0, 0.0


def _episode_budget_s(obs: Any) -> float | None:
    """Observed per-game budget in seconds: elapsed plus remaining, when known."""
    info = getattr(obs, "info", None) or {}
    try:
        remaining = float(info.get("remaining_s"))
        elapsed = float(getattr(obs, "elapsed_s", 0.0) or 0.0)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(remaining) and math.isfinite(elapsed)) or remaining <= 0.0:
        return None
    return remaining + max(0.0, elapsed)


class ChimeraAgent:
    """Single-instance multi-game generalist agent conforming to GGA API 1.3."""

    def __init__(
        self,
        enable_ocr: bool = True,
        sync_ocr_on_menu: bool = False,
        mode: str = "rule",
        capture_hud: bool = False,
        compiler_backend: Any = None,
        compiler_route: str = "uubr",
        enable_skill_cards: bool = False,
        skill_card_mode: str = "shadow",
        skill_card_capacity: int = 64,
        gameplay_ocr_grids: int = 7,
        evidence_enabled: bool | None = None,
        bandit_mode: str | None = None,
        max_consults_per_episode: int = 16,
        max_gpu_seconds_per_episode: float = 6.0,
        vlm_subprocess: bool | None = None,
        v11_perception: str | bool | None = None,
        *,
        consult_emergency_reserve: float = .25,
        inference_accounting_mode: str = "backend_reported",
        enable_orchestrator: bool | None = None,
        orchestrator: CompetitionOrchestrator | None = None,
    ) -> None:
        if mode not in {"rule", "shadow", "compiler"}:
            raise ValueError(f"unknown ChimeraAgent mode {mode!r}")
        if mode == "rule" and compiler_backend is not None:
            raise ValueError("a compiler backend requires shadow or compiler mode")
        if type(gameplay_ocr_grids) is not int or gameplay_ocr_grids < 1:
            raise ValueError("gameplay_ocr_grids must be a positive integer")
        if evidence_enabled is not None and type(evidence_enabled) is not bool:
            raise ValueError("evidence_enabled must be a boolean or None")
        use_orchestrator = mode == "compiler" and (
            enable_orchestrator if enable_orchestrator is not None else os.environ.get("GGC_ORCHESTRATOR") == "1"
        )
        self.mode = mode
        self.ledger = ActionLedger()
        mod_class = _BudgetedVirtualMod if use_orchestrator else NeuralVirtualMod
        self.mod = mod_class(
            proc_width=240, max_entities=32, capture_hud=capture_hud,
            first_contact_ttc=(mode == "compiler"),
        )
        self.bootstrap = UIBootstrapEngine()
        self.dynamics = DynamicsIdentifier()
        self.ocr = OfflineOCRHelper(enabled=enable_ocr)
        # Real offline inference warmup in Agent.__init__() BEFORE game 1 clock starts!
        if enable_ocr:
            self.ocr.warmup()
        self.sync_ocr_on_menu = sync_ocr_on_menu
        self._turn: int = 0
        self._last_state: VirtualModState | None = None
        self._bootstrap_done_frame: int | None = None
        self._bootstrap_done_elapsed_s: float | None = None
        self._bootstrap_actions: list[str] = []
        # One ten-minute API 1.3 episode at five decisions per second.
        self._step_times_ms: deque[float] = deque(maxlen=3000)
        self._mod_times_ms: deque[float] = deque(maxlen=3000)
        self._episode_ended = False
        self._hero_lock_turns: int = 0
        self._ttc_alert_turns: int = 0
        self._restarts: int = 0
        self._terminal_reentries = 0
        self._gameplay_ocr_count = 0
        self._gameplay_ocr_grids = gameplay_ocr_grids
        self._hud = NumericHUDTracker()
        self._historical_best: int | None = None
        self._gameplay_scene_epoch = 0
        self._game_counter = 0
        self.game_memory = GameMemory()
        self.game_memory.on_new_game(self._game_counter)
        self.run_memory = self.game_memory.run
        self.run_manager = BestScoreRunManager()
        self.identifier = OnlineCausalIdentifier()
        self._action_hasher = hashlib.blake2b(digest_size=12)
        self._reset_gameplay_tracking()
        self.skill_cards = None
        if enable_skill_cards:
            if __package__:
                from .game_compiler.skill_cards import SkillCardStore
            else:
                from game_compiler.skill_cards import SkillCardStore
            self.skill_cards = SkillCardStore(mode=skill_card_mode, capacity=skill_card_capacity)
            self.skill_cards.begin_episode()
        self._compiler = None
        if mode != "rule":
            if __package__:
                from .game_compiler.compiler import SubprocessVLMCompilerBackend, VLMCompilerBackend
                from .game_compiler.controller import CompilerController
            else:
                from game_compiler.compiler import SubprocessVLMCompilerBackend, VLMCompilerBackend
                from game_compiler.controller import CompilerController
            use_subprocess = os.environ.get("GGC_VLM_SUBPROCESS") == "1" if vlm_subprocess is None else vlm_subprocess
            if mode == "compiler" and use_subprocess:
                if compiler_backend is None:
                    compiler_backend = SubprocessVLMCompilerBackend()
                elif isinstance(VLMCompilerBackend, type) and isinstance(compiler_backend, VLMCompilerBackend):
                    compiler_backend = compiler_backend.as_subprocess() or compiler_backend
            self._compiler = CompilerController(
                compiler_backend, compiler_route, skill_cards=self.skill_cards, shadow=mode == "shadow",
                evidence_enabled=evidence_enabled is not False,
                bandit_mode=("shadow" if mode == "shadow" else "active") if bandit_mode is None else bandit_mode,
                max_consults_per_episode=max_consults_per_episode,
                max_gpu_seconds_per_episode=max_gpu_seconds_per_episode,
                consult_emergency_reserve=consult_emergency_reserve,
                inference_accounting_mode=inference_accounting_mode,
                game_memory=self.game_memory,
                v11_perception=v11_perception,
            )
        elif evidence_enabled:
            if __package__:
                from .game_compiler.controller import RuleEvidenceController
            else:
                from game_compiler.controller import RuleEvidenceController
            self._compiler = RuleEvidenceController()

        self._episode_budget_hint: float | None = None
        self._orchestrator = None
        if use_orchestrator:
            if orchestrator is None:
                if __package__:
                    from .game_compiler.competition_orchestrator import CompetitionOrchestrator
                else:
                    from game_compiler.competition_orchestrator import CompetitionOrchestrator
                orchestrator = CompetitionOrchestrator()
            self._orchestrator = orchestrator
            self._orchestrator_game_started = False
            self._orchestrator_run: tuple[int, float, float | None] | None = None
            self._orchestrator_score_frame = -1
            self._orchestrator_vlm_mounts = 0
            for name, attributes in (
                ("grid_edges", ("_grid_edges",)),
                ("vlm_policy_cache", ("_vlm_policy_cache",)),
                ("ui_tried", ("_ui_tracker", "_tried")),
            ):
                orchestrator.register_cache_probe(name, lambda path=attributes: self._compiler_cache_size(path))

    def _compiler_cache_size(self, attributes: tuple[str, ...]) -> int:
        cache = self._compiler
        try:
            for attribute in attributes:
                cache = getattr(cache, attribute, ())
            return len(cache)
        except Exception:
            return 0

    def _start_orchestrator_game(self, game_id: str | None) -> None:
        self._orchestrator.on_new_game(
            game_id=game_id if game_id is not None else str(self._game_counter),
            episode_budget_s=self._episode_budget_hint,
        )
        self._orchestrator_game_started = True
        self._orchestrator_score_frame = -1
        self._orchestrator_vlm_mounts = 0
        self._emergency_release_sent = False

    def _report_orchestrator_run(
        self, *, terminal: bool, frame: int | None = None, elapsed_s: float | None = None,
    ) -> None:
        outcome, self._orchestrator_run = self._orchestrator_run, None
        if outcome is not None:
            last_frame, last_elapsed, score = outcome
            end_frame = last_frame if frame is None else frame
            reading = self._read_orchestrator_hud_score(end_frame)
            if reading is not None:
                score = reading
            if score is not None:
                self._orchestrator.on_run_end(
                    end_frame, final_score=score, terminal=terminal,
                    elapsed_s=last_elapsed if elapsed_s is None else elapsed_s,
                )

    def orchestrator_summary(self) -> dict[str, Any] | None:
        return self._orchestrator.summary() if self._orchestrator is not None else None

    def _reset_gameplay_tracking(self, frame: int = -1) -> None:
        self._gameplay_ocr_frame = frame - 100
        self._gameplay_observed_frame: int | None = None
        self._gameplay_scene_start = frame
        self._gameplay_scene_epoch += 1
        self._gameplay_death_suspected = False
        self._terminal_witness: tuple[int, float, float] | None = None
        self._gameplay_score_changed_frame: int | None = None
        self._plateau_sampled = False
        self._hud.reset_scene(frame)

    def _reset_episode(self, *, reset_ledger: bool = True, game_id: str | None = None) -> None:
        if self._orchestrator is not None:
            self._report_orchestrator_run(terminal=False)
        if reset_ledger:
            self.ledger.reset_game()
        self.mod.reset()
        self.bootstrap.reset(preserve_reentry_count=False)
        self.dynamics = DynamicsIdentifier()
        self.ocr.reset_generation()
        self._turn = 0
        self._last_state = None
        self._bootstrap_done_frame = None
        self._bootstrap_done_elapsed_s = None
        self._bootstrap_actions.clear()
        self._step_times_ms.clear()
        self._mod_times_ms.clear()
        self._hero_lock_turns = 0
        self._ttc_alert_turns = 0
        self._restarts = 0
        self._terminal_reentries = 0
        self._gameplay_ocr_count = 0
        self._gameplay_scene_epoch = 0
        self._hud.reset()
        self._historical_best = None
        self._game_counter += 1
        if self.mode == "rule":
            self.game_memory.on_new_game(self._game_counter)
            if self._compiler is not None:
                self._compiler.reset_episode()
        else:
            self._compiler.reset_for_new_game(self._game_counter)
        self.run_memory = self.game_memory.run
        self.identifier = OnlineCausalIdentifier()
        self._action_hasher = hashlib.blake2b(digest_size=12)
        self._reset_gameplay_tracking()
        self._episode_ended = False
        if self.skill_cards is not None:
            self.skill_cards.begin_episode()
        if self._orchestrator is not None:
            self._start_orchestrator_game(game_id)

    def _restart_run(self, frame: int) -> None:
        self.dynamics = DynamicsIdentifier()
        if self.mode == "rule":
            self.game_memory.on_restart(frame)
        else:
            self._compiler.on_restart(frame)
        self.run_memory = self.game_memory.run

    def close(self) -> None:
        try:
            if self._compiler is not None:
                self._compiler.close()
        finally:
            self.ocr.close()
        if self._orchestrator is not None:
            self._report_orchestrator_run(terminal=False)

    def _record_bootstrap_skill(self, candidate: Any, controls: str, frame: int) -> None:
        if candidate is None or candidate.tool != "click" or not self.bootstrap.handoff_trace:
            return
        result = self.bootstrap.handoff_trace[-1]
        applied = result.get("applied_frame")
        if result["state"] != "CONFIRMED" or type(applied) is not int or applied >= frame:
            return
        if __package__:
            from .game_compiler.frame_view import _controls
            from .game_compiler.skill_cards import SkillOutcome, mechanism_signature
        else:
            from game_compiler.frame_view import _controls
            from game_compiler.skill_cards import SkillOutcome, mechanism_signature

        capabilities, _ = _controls(controls, legacy=self.mode != "compiler")
        facts = {"target_visible": "TRUE"} if candidate.source.startswith("ocr_") else {}
        signature = mechanism_signature(capabilities | {"mouse"}, controls, facts,
                                        multi_step_menu=bool(self.bootstrap._dialogue_steps))
        self.skill_cards.record(SkillOutcome(signature, "activate_target", effect_observed=True))

    def _safe_action(self, tool: str, params: dict[str, Any], width: int, height: int, meta: dict[str, Any]) -> Any:
        from gga.protocol import Action, validate

        try:
            clean = validate(tool, params, width, height)
            return Action(tool, clean, meta)
        except Exception as exc:
            return Action("skip", {}, {**meta, "validated_fallback": str(exc)[:80]})

    def _gameplay_fallback_action(self, obs: Any, st: VirtualModState, controls: str, w: int, h: int) -> tuple[str, dict[str, Any], str]:
        """Lightweight P0 coded-probe + TTC dodge fallback policy (zero VLM)."""
        move_keys = _compiler_move_slots(controls) if self.mode == "compiler" else _infer_move_keys(controls, legacy=True)
        if not any(move_keys):
            return ("skip", {}, "movement_controls_unknown")
        # 1. Immediate TTC perpendicular dodge if Hero & TTC alert are present
        if st.hero_id is not None and st.ttc_alerts:
            eid, ttc_s, ix, iy = st.ttc_alerts[0]
            hero = next((e for e in st.entities if e.eid == st.hero_id), None)
            if hero is not None and ttc_s <= 0.45:
                threat = next((e for e in st.entities if e.eid == eid), None) if self.mode == "compiler" else None
                dx = (threat.x - hero.x) if threat is not None else (ix - hero.x)
                dy = (threat.y - hero.y) if threat is not None else (iy - hero.y)
                # Escape away from approaching threat / projected impact
                escape_key = move_keys[2] if dx > 0 else move_keys[0]
                if abs(dx) < abs(dy) * 0.5:
                    escape_key = (move_keys[3] if dy > 0 else move_keys[1]) or escape_key
                if escape_key is not None:
                    return (
                        "sequence",
                        {"steps": [{"keys": [escape_key], "duration_frames": 3}, {"keys": [], "duration_frames": 0}]},
                        f"p0_ttc_dodge:{escape_key}",
                    )

        # 2. Balanced coded control probing (+X, empty, -X, empty, +Y, empty, -Y, empty)
        #    for clean lagged hero/camera/dynamics identification without pinning keys!
        phase = self._turn % 8
        hold = 3 if self.mode == "compiler" else 4
        if phase % 2 == 0 and (k := move_keys[(0, 2, 1, 3)[phase // 2]]) is not None:
            return ("sequence", {"steps": [{"keys": [k], "duration_frames": hold}, {"keys": [], "duration_frames": 0}]}, f"coded_probe:{k}")
        return ("skip", {}, "coded_probe_quiet")

    def _terminal_screen(self, result: Any, cadence: int) -> bool:
        """Confirm the run ended using OCR evidence independent of a scene cut."""
        if result is None:
            return False
        source = result.stamp.source_frame
        labels = [(re.sub(r"\s+", " ", box.text.casefold().strip(" \t!.:")), box)
                  for box in result.boxes[:48] if box.conf >= .79 and .12 <= box.cx <= .88
                  and .12 <= box.cy <= .88]
        retry = [(text, box) for text, box in labels if _RETRY_LABEL.fullmatch(text)]
        headings = [(text, box) for text, box in labels if _END_HEADING.fullmatch(text)
                    and (TERMINAL_UI.search(text) or text.startswith(("you ", "final ", "results")))]
        readings = self._hud.readings
        lives = readings.get("lives")
        active_lives = lives is not None and 0 <= source - lives.frame <= 2 * cadence and lives.value > 0
        no_lives = lives is not None and lives.frame == source and lives.value == 0
        health = readings.get("health")
        depleted = health is not None and health.frame == source and health.value == 0
        current, displayed_best = readings.get("score"), readings.get("best_score")
        reference = displayed_best.value if displayed_best is not None else self._historical_best
        record_in_play = (
            current is not None and 0 <= source - current.frame <= 2 * cadence
            and reference is not None and current.value > reference
        )
        game_over = max((box for text, box in headings if _GAME_OVER.fullmatch(text)),
                        key=lambda box: box.conf, default=None)
        if game_over is not None:
            same_panel = any(button.cy >= game_over.cy and abs(game_over.cx - button.cx) <= .30
                             for _, button in retry)
            previous = self._terminal_witness
            repeated = (
                previous is not None and 0 < source - previous[0] <= 2 * cadence
                and game_over.conf >= .90 and abs(game_over.cx - previous[1]) <= .04
                and abs(game_over.cy - previous[2]) <= .04
            )
            if (same_panel and game_over.conf >= .85) or repeated:
                return True
            if previous is None or source > previous[0]:
                self._terminal_witness = source, game_over.cx, game_over.cy
        elif self._terminal_witness is not None and source > self._terminal_witness[0]:
            self._terminal_witness = None
        if active_lives or record_in_play:
            return False
        if no_lives and retry and (depleted or self._gameplay_death_suspected):
            return True
        return any(text.startswith("final ") and any(
            button.cy >= head.cy and abs(head.cx - button.cx) <= .30 for _, button in retry
        ) for text, head in headings)

    def _observe_gameplay_hud(self, result: Any, frame: int, epoch: int) -> None:
        if result is not None and result.stamp.menu_epoch != self.bootstrap.menu_generation:
            result = None
        deltas = self._hud.observe(FrameStamp(epoch, self._gameplay_scene_epoch, frame), result)
        current = self._hud.readings.get("score")
        if current is not None and (
                self._gameplay_score_changed_frame is None
                or any(delta.channel == "score_delta" and delta.before != delta.after for delta in deltas)):
            self._gameplay_score_changed_frame = current.frame
            self._plateau_sampled = False

    def _poll_gameplay_ocr(self, obs: Any, state: VirtualModState, frame: int, epoch: int, cadence: int) -> Any:
        previous = self._gameplay_observed_frame
        if state.scene_cut:
            self._reset_gameplay_tracking(frame)
        elif previous is None:
            self._gameplay_scene_start = frame
        menu_epoch = self.bootstrap.menu_generation
        result = self.ocr.poll_stamped(epoch, menu_epoch, min_frame=max(self._gameplay_scene_start, frame - 2 * cadence))
        if result is not None and (
            result.stamp.episode_epoch != epoch or result.stamp.menu_epoch != menu_epoch
            or not max(self._gameplay_scene_start, frame - 2 * cadence) <= result.stamp.source_frame <= frame
        ):
            result = None
        stride = self._gameplay_ocr_grids * cadence
        continuous = previous is not None and 0 < frame - previous <= 2 * cadence
        new_death_signal = continuous and state.death_suspected and not self._gameplay_death_suspected
        self._gameplay_death_suspected = state.death_suspected
        witness = self._terminal_witness
        verifying_end = witness is not None and 0 < frame - witness[0] <= 2 * cadence
        changed = self._gameplay_score_changed_frame
        plateau = (changed is not None and not self._plateau_sampled and frame - changed >= 3 * stride
                   and self._hud.readings.get("score") is not None)
        self._gameplay_observed_frame = frame
        due = state.scene_cut or new_death_signal or verifying_end or plateau
        if (due or ((continuous or previous is None) and frame - self._gameplay_ocr_frame >= stride)):
            if self.ocr.offer(OCRStamp(epoch, menu_epoch, frame), obs.image, reduced=2):
                self._gameplay_ocr_frame = frame
                self._plateau_sampled |= plateau
                self._gameplay_ocr_count += 1
        return result

    def _read_orchestrator_hud_score(self, frame: int) -> float | None:
        reading = self._hud.readings.get("score")
        if reading is not None and self._orchestrator_score_frame < reading.frame <= frame:
            self._orchestrator_score_frame = reading.frame
            return float(reading.value)
        return None

    def _step_orchestrated(
        self, obs: Any, ledger_meta: dict[str, Any], t0: float, w: int, h: int, controls: str,
        cadence: int, terminal: bool,
    ) -> Any:
        frame = ledger_meta["frame"]
        elapsed_s = _finite_number(obs.elapsed_s)
        score = None
        if ledger_meta["reloaded"] and not ledger_meta["new_game"] and not terminal:
            self._report_orchestrator_run(terminal=False, frame=frame, elapsed_s=elapsed_s)
        elif not self._episode_ended:
            reading = self._read_orchestrator_hud_score(frame)
            score = _finite_number((obs.info or {}).get("score"))
            if score is None:
                score = reading
            if elapsed_s is not None:
                previous = self._orchestrator_run
                previous_score = previous[2] if previous is not None else None
                self._orchestrator_run = frame, elapsed_s, score if score is not None else previous_score
        orchestrator = self._orchestrator
        worker = getattr(self._compiler, "worker", None)
        if worker is not None:
            orchestrator.bind_compile_worker(
                worker, audit_sink=getattr(self._compiler, "note_compile_lifecycle", None),
            )
        estimate, cost_kind = worker.estimate_cost() if worker is not None and hasattr(worker, "estimate_cost") else (0.25, "request_wall")
        last_stamp = getattr(self._compiler, "_last_stamp", None)
        scene = last_stamp.scene_epoch if last_stamp is not None and last_stamp.episode_epoch == ledger_meta["episode_epoch"] else 0
        stamp = FrameStamp(ledger_meta["episode_epoch"], scene, frame)
        policy_expired = False
        scene_shift = False
        stalled = False
        harmed = bool(
            (ledger_meta["reloaded"] and not ledger_meta["new_game"])
            or (self._last_state is not None
                and (self._last_state.death_suspected or self._last_state.respawn_suspected))
        )
        if (not terminal and not self.bootstrap.active and not self.bootstrap.bootstrap_uncertain
                and self._compiler is not None and hasattr(self._compiler, "orchestrator_refresh_signals")):
            signals = self._compiler.orchestrator_refresh_signals(
                frame, ledger_meta["episode_epoch"],
            )
            policy_expired = signals["policy_expired"]
            scene_shift = signals["scene_shift"]
            stalled = signals["stalled"]
            harmed = harmed or bool(signals.get("harmed", False))
            vlm_policy = getattr(self._compiler, "_vlm_policy", None)
            if (self._last_state is not None and self._last_state.scene_cut
                    and (vlm_policy is None or self._last_state.frame_idx > vlm_policy.stamp.frame)):
                scene_shift = True
        recovery_ready, verified = False, False
        if (not terminal and not ledger_meta["reloaded"] and not ledger_meta["new_game"]
                and self._compiler is not None and hasattr(self._compiler, "control_recovery_signals")):
            recovery_ready, verified = self._compiler.control_recovery_signals(stamp, cadence)
        plan = orchestrator.begin_step(
            frame,
            elapsed_s=elapsed_s,
            score=None if terminal else score,
            best_score=self._hud.best_score,
            policy_expired=policy_expired,
            scene_shift=scene_shift,
            harmed=harmed,
            stalled=stalled,
            stamp=stamp, estimated_cost_s=estimate, cost_kind=cost_kind,
            control_recovery_ready=recovery_ready, controls_verified=verified,
        )
        try:
            self.mod.allow_optical_flow = plan.step_directive.allow_optical_flow
            self._compiler.set_optical_flow_allowed(plan.step_directive.allow_optical_flow)
            action = self._step_after_observation(obs, ledger_meta, t0, w, h, controls, cadence, terminal, plan)
            if not terminal and self._compiler is not None and hasattr(self._compiler, "active_vlm_policy_mount"):
                fps = float((obs.info or {}).get("fps", 20) or 20)
                mounted = self._compiler.active_vlm_policy_mount(fps)
                at_s = elapsed_s if elapsed_s is not None else frame / max(1.0, fps)
                if mounted is None or isinstance(mounted, PolicyAvailability):
                    orchestrator.note_policy_availability(mounted, at_s=at_s)
                elif mounted[0] > self._orchestrator_vlm_mounts:
                    # Compatibility for old injected controllers. Production
                    # controllers always supply source-stamped availability.
                    self._orchestrator_vlm_mounts = mounted[0]
                    orchestrator.note_policy_install(mounted[1], at_s=at_s)
            elif terminal:
                orchestrator.note_policy_availability(None, at_s=elapsed_s if elapsed_s is not None else frame / 20.0)
            return action
        finally:
            if plan.compile_grant is not None:
                # Bootstrap/UI/emergency exits may never tick the compiler.
                # An accepted request cannot be released by a no-request event.
                orchestrator.note_compile_event(plan.compile_grant.grant_id, None, "rejected", reason="no_worker_acceptance")
            orchestrator._drain_compile_events()
            self.mod.allow_optical_flow = True
            orchestrator.end_step()

    def _tick_compiler_with_budget(self, plan: OrchestratorStepPlan, *args: Any, **kwargs: Any) -> Any:
        compiler = self._compiler
        directive = plan.step_directive
        allow_vlm = plan.allow_vlm_compile and directive.allow_vlm_dispatch
        if allow_vlm:
            if plan.compile_grant is not None:
                kwargs.update(compile_grant=plan.compile_grant,
                              compile_event_sink=self._orchestrator.note_compile_event,
                              exploit_refresh_remaining=plan.exploit_refresh_remaining)
            try:
                return compiler.tick(*args, **kwargs)
            finally:
                if plan.compile_grant is not None:
                    self._orchestrator.note_compile_event(plan.compile_grant.grant_id, None, "rejected",
                                                         reason="no_worker_acceptance")
                self._orchestrator._drain_compile_events()

        # The controller checks both router limits before preparing any async request.
        router = compiler.router
        if hasattr(compiler, "_turn_counts"):
            compiler._turn_counts["orchestrator_phase_suppressed_turns"] += 1
        consult_limits = router.normal_consult_limit, router.max_consults_per_episode
        router.normal_consult_limit = router.max_consults_per_episode = 0
        try:
            return compiler.tick(*args, **kwargs)
        finally:
            router.normal_consult_limit, router.max_consults_per_episode = consult_limits

    def step(self, obs: Any, tools: list[Any]) -> Any:
        t0 = time.perf_counter()
        info = obs.info or {}
        w = int(info.get("width", 1280) or 1280)
        h = int(info.get("height", 720) or 720)
        controls = str(info.get("controls", ""))
        cadence = max(1, int(info.get("grid_frames", 4) or 4))
        terminal = info.get("remaining_s") == 0.0
        game_id = info.get("game_id") if self._orchestrator is not None else None
        self._episode_budget_hint = _episode_budget_s(obs)
        if self._episode_ended and not terminal:
            self._reset_episode(game_id=game_id)
        ledger_meta = self.ledger.on_observation(obs)
        if ledger_meta["new_game"]:
            self._reset_episode(reset_ledger=False, game_id=game_id)
        self._program_packet_release = None
        if self._compiler is not None and hasattr(self._compiler, "program_housekeeping"):
            self._program_packet_release = self._compiler.program_housekeeping(
                self.ledger, ledger_meta["frame"], terminal=terminal,
            )
        if self._orchestrator is not None:
            if not self._orchestrator_game_started:
                self._start_orchestrator_game(game_id)
            return self._step_orchestrated(obs, ledger_meta, t0, w, h, controls, cadence, terminal)
        return self._step_after_observation(obs, ledger_meta, t0, w, h, controls, cadence, terminal)

    def _step_after_observation(
        self, obs: Any, ledger_meta: dict[str, Any], t0: float, w: int, h: int, controls: str,
        cadence: int, terminal: bool, plan: OrchestratorStepPlan | None = None,
    ) -> Any:
        emergency_skip = plan is not None and plan.step_directive.tier.name == "EMERGENCY_SKIP"
        packet_release = getattr(self, "_program_packet_release", None)
        self._program_packet_release = None
        if terminal:
            self.ledger.finish_episode()
            if not self._episode_ended:
                self._episode_ended = True
                if plan is not None:
                    self._report_orchestrator_run(terminal=True)
                self.ocr.reset_generation()
                if self._compiler is not None:
                    self._compiler.finish_episode()
            reason = "orchestrator_emergency_skip" if emergency_skip else "episode_terminal"
            if packet_release is not None:
                return self._safe_action(packet_release.tool, packet_release.action_params(), w, h,
                                         {"reason": packet_release.evidence})
            return self._safe_action("skip", {}, w, h, {"reason": reason})
        if ledger_meta["reloaded"] and (self.mode == "rule" or not ledger_meta["new_game"]):
            self._restarts += 1
            self.bootstrap.trigger_reentry()
            self.ocr.reset_generation()
            self._restart_run(ledger_meta["frame"])
            self._bootstrap_done_frame = None
            self._bootstrap_done_elapsed_s = None
            self._historical_best = self._hud.best_score
            self._reset_gameplay_tracking(ledger_meta["frame"])

        if emergency_skip:
            self._compiler.interrupt_macro("orchestrator_emergency_skip")
        if packet_release is None and self._compiler is not None and hasattr(self._compiler, "take_program_release"):
            packet_release = self._compiler.take_program_release()
        if packet_release is not None:
            # Release deadlines and old-document cancellation remain live even
            # on a duplicate picture or an emergency scheduler tier.
            action = self._safe_action(packet_release.tool, packet_release.action_params(), w, h,
                                       {"reason": packet_release.evidence})
            frame = ledger_meta["frame"]
            self.ledger.record_intent(action.tool, action.params, source_frame=frame, decision_id=self._turn)
            self._compiler.note_selected_action(action, self._turn, frame, cadence, packet_release)
            self._action_hasher.update(json.dumps(
                [frame, action.tool, action.params], sort_keys=True, separators=(",", ":"),
            ).encode())
            step_ms = (time.perf_counter() - t0) * 1000.0
            action.meta["step_ms"] = round(step_ms, 2)
            self._step_times_ms.append(step_ms)
            self._turn += 1
            return action

        if emergency_skip:
            held = obs.held or {}
            if (not self._emergency_release_sent and not ledger_meta["duplicate_frame"]
                    and (held.get("keys") or held.get("buttons"))):
                release = release_inputs("orchestrator_emergency_release")
                action = self._safe_action(release.tool, release.action_params(), w, h,
                                           {"reason": release.evidence})
                if action.tool == release.tool:
                    self._emergency_release_sent = True
                    frame = ledger_meta["frame"]
                    self.ledger.record_intent(action.tool, action.params, source_frame=frame, decision_id=self._turn)
                    if hasattr(self._compiler, "note_selected_action"):
                        self._compiler.note_selected_action(action, self._turn, frame, cadence, release)
                    self._action_hasher.update(
                        json.dumps([frame, action.tool, action.params], sort_keys=True, separators=(",", ":")).encode()
                    )
                    self._turn += 1
                    return action
            return self._safe_action("skip", {}, w, h, {"reason": "orchestrator_emergency_skip"})
        if plan is not None:
            self._emergency_release_sent = False

        # 2. Authoritative ActionLedger commit + 20Hz/10Hz NeuralVirtualMod perception
        st = self.mod.update(obs, ledger=self.ledger)
        self._last_state = st
        self._mod_times_ms.append(st.process_ms)
        if st.hero_id is not None:
            self._hero_lock_turns += 1
        if st.ttc_alerts:
            self._ttc_alert_turns += 1

        # 3. UI Bootstrap (non-blocking stamped offline OCR — zero JPEG decode on P0 thread!)
        curr_frame = ledger_meta["frame"]
        episode_epoch = ledger_meta["episode_epoch"]
        self.bootstrap.note_receipt(curr_frame, cadence, receipt=ledger_meta["receipt"])
        boot_cmd = None
        ocr_res = None
        terminal_ocr = None
        duplicate = ledger_meta["duplicate_frame"]
        freshness = getattr(st, "freshness", None)
        recovery_picture_current = (
            freshness.is_current(curr_frame, episode_epoch, self.ledger.epoch) if freshness is not None
            else st.picture_frame == curr_frame and not st.reused_picture
        )
        if (self.mode == "compiler" and not duplicate and not self.bootstrap.active
                and self.bootstrap.bootstrap_uncertain and recovery_picture_current):
            menu_ep = self.bootstrap.menu_generation
            handoff_min = self._compiler.recovery_ocr_min_frame(self.ledger, menu_ep, curr_frame, cadence)
            # A choice prompt can ground the first recovery action, before any handoff receipt.
            opening = self.bootstrap.handoff_trace[-1] if self.bootstrap.handoff_trace else {}
            delayed_hud = (opening.get("reason") == "unverified_scene_change"
                           and opening.get("control_exit") is True
                           and type(opening.get("frame")) is int
                           and 0 <= curr_frame - opening["frame"] <= 20 * cadence)
            max_age = 8 * cadence if delayed_hud else cadence
            recovery_min = max(self.bootstrap.ocr_min_frame, curr_frame - max_age)
            if handoff_min is not None:
                recovery_min = max(recovery_min, handoff_min)
            ocr_res = self.ocr.poll_stamped(episode_epoch, menu_ep, min_frame=recovery_min)
            if ocr_res is not None and (ocr_res.stamp.episode_epoch != episode_epoch
                    or ocr_res.stamp.menu_epoch != menu_ep
                    or not recovery_min <= ocr_res.stamp.source_frame <= curr_frame):
                ocr_res = None
            self.ocr.offer(OCRStamp(episode_epoch, menu_ep, curr_frame), obs.image, reduced=1)
        if (not duplicate and not self.bootstrap.active and not self.bootstrap.bootstrap_uncertain
                and st.picture_frame == curr_frame):
            if ledger_meta["skipped_grids"] > 1:
                self._reset_gameplay_tracking(curr_frame)
                self._gameplay_observed_frame = curr_frame
            ocr_res = self._poll_gameplay_ocr(obs, st, curr_frame, episode_epoch, cadence)
            self._observe_gameplay_hud(ocr_res, curr_frame, episode_epoch)
            if self._terminal_screen(ocr_res, cadence):
                if plan is not None:
                    self._report_orchestrator_run(terminal=True)
                terminal_ocr = ocr_res
                self.bootstrap.trigger_reentry()
                self._restarts += 1
                self._terminal_reentries += 1
                # The new menu generation excludes stale gameplay completions.
                self._historical_best = self._hud.best_score
                self._reset_gameplay_tracking(curr_frame)
                self._restart_run(curr_frame)
        if not duplicate and self.bootstrap.active and self.mod.last_small_bgr is not None and st.picture_frame == curr_frame:
            menu_ep = self.bootstrap.menu_generation
            ocr_age_grids = 3 if self.bootstrap._awaiting_verification else 2
            min_f = max(self.bootstrap.ocr_min_frame, curr_frame - ocr_age_grids * cadence)
            ocr_res = terminal_ocr or self.ocr.poll_stamped(episode_epoch, menu_ep, min_frame=min_f)
            ocr_boxes = list(ocr_res.boxes) if ocr_res is not None else []
            ocr_fresh = ocr_res is not None
            ocr_src_frame = ocr_res.stamp.source_frame if ocr_res is not None else None
            ocr_stale = (ocr_res is None) or (curr_frame - ocr_res.stamp.source_frame >= cadence)

            if self.sync_ocr_on_menu and terminal_ocr is None:
                if ocr_stale or st.scene_cut or self.bootstrap._awaiting_verification:
                    full_bgr = decode_jpeg_bgr(obs.image, reduced=1)
                    ocr_boxes = self.ocr.detect_sync(full_bgr)
                    ocr_fresh = True
                    ocr_src_frame = curr_frame

            card_candidate = self.bootstrap._pending_candidate if self.skill_cards is not None else None
            boot_cmd = self.bootstrap.step(
                self.mod.last_small_bgr,
                controls,
                w,
                h,
                st.motion_ratio,
                st.scene_cut,
                float(obs.elapsed_s),
                ocr_boxes=ocr_boxes,
                frame=curr_frame,
                ocr_fresh=ocr_fresh,
                ocr_source_frame=ocr_src_frame,
                cadence=cadence,
            )
            if card_candidate is not None and not self.bootstrap.active and not self.bootstrap.bootstrap_uncertain:
                self._record_bootstrap_skill(card_candidate, controls, curr_frame)
            if (
                self.bootstrap.active and not self.sync_ocr_on_menu
                and (ocr_stale or st.scene_cut or menu_ep != self.bootstrap.menu_generation)
                and curr_frame >= self.bootstrap.ocr_min_frame
            ):
                new_stamp = OCRStamp(
                    episode_epoch=episode_epoch,
                    menu_epoch=self.bootstrap.menu_generation,
                    source_frame=curr_frame,
                )
                self.ocr.offer(new_stamp, obs.image, reduced=1, roi=self.bootstrap.menu_ocr_roi(controls))

        if not self.bootstrap.active and self._bootstrap_done_frame is None:
            self._bootstrap_done_frame = curr_frame
            self._bootstrap_done_elapsed_s = round(float(obs.elapsed_s), 2)

        if duplicate:
            tool_name, params, reason = ("skip", {}, "duplicate_observation")
        elif boot_cmd is not None:
            tool_name, params, reason = boot_cmd
            if len(self._bootstrap_actions) < 12:
                self._bootstrap_actions.append(reason)
        elif self.bootstrap.active:
            tool_name, params, reason = ("skip", {}, "bootstrap_wait_fresh_picture")
        elif self.bootstrap.bootstrap_uncertain:
            # The compiler may still authorize a bounded, visually grounded UI escape.
            tool_name, params, reason = ("skip", {}, "uncertain_observe_only")
        elif st.picture_frame != curr_frame:
            tool_name, params, reason = ("skip", {}, "gameplay_wait_fresh_picture")
        else:
            tool_name, params, reason = self._gameplay_fallback_action(obs, st, controls, w, h)

        compiler_proposal = None
        shield_only = plan is not None and not (
            plan.step_directive.allow_cpg_execution and plan.step_directive.allow_topo_planner
        )
        if self._compiler is not None and not duplicate and shield_only:
            lease = max(3, sum(step.get("duration_frames", 0) for step in params.get("steps", ())))
            guarded = self._compiler.guard_fallback(
                obs, self.ledger, st, ocr_res, self.bootstrap, self.mod.last_small_bgr,
                ActionProposal(tool_name, params, lease, reason),
            )
            if guarded is None:
                tool_name, params, reason = "skip", {}, "orchestrator_shield_abstain"
            else:
                tool_name, params, reason = guarded.tool, guarded.action_params(), guarded.evidence
        elif self._compiler is not None and not duplicate:
            can_control = (
                boot_cmd is None and not self.bootstrap.active and not self.bootstrap.bootstrap_uncertain
                and st.picture_frame == curr_frame
            )
            controller_options = {}
            if self.mode == "compiler":
                controller_options["allow_recovery"] = boot_cmd is None
            if self.mode == "compiler" and can_control and tool_name != "skip":
                lease = sum(step.get("duration_frames", 0) for step in params.get("steps", ()))
                controller_options["fallback"] = ActionProposal(tool_name, params, max(1, lease), reason)
                tool_name, params, reason = ("skip", {}, "compiler_hold")
            compiler_args = (obs, self.ledger, st, ocr_res, self.bootstrap, self.mod.last_small_bgr)
            controller_options.update(
                can_control=can_control,
                track_frames=self.mod.recent_track_frames(curr_frame - 8 * cadence),
            )
            if plan is None:
                compiler_proposal = self._compiler.tick(*compiler_args, **controller_options)
            else:
                compiler_proposal = self._tick_compiler_with_budget(plan, *compiler_args, **controller_options)
            if self.mode == "compiler" and self.bootstrap.bootstrap_uncertain:
                handoff = self._compiler.take_recovery_handoff()
                if handoff is not None:
                    self.bootstrap.bootstrap_uncertain = False
                    self.bootstrap.reentry_mode = False
                    self.bootstrap._action_applied_frame = handoff["applied_frame"]
                    self.bootstrap.handoff_trace.append(handoff)
                    self._bootstrap_done_frame = curr_frame
                    self._bootstrap_done_elapsed_s = round(float(obs.elapsed_s), 2)
                    self._reset_gameplay_tracking(curr_frame)
            if (self.mode != "shadow" and compiler_proposal is not None
                    and (boot_cmd is None or is_release_proposal(compiler_proposal))):
                tool_name, params, reason = (compiler_proposal.tool, compiler_proposal.action_params(),
                                             compiler_proposal.evidence)

        if (self.mode != "shadow" and self._compiler is not None
                and hasattr(self._compiler, "prepare_selected_action")):
            handoff = self._compiler.prepare_selected_action(tool_name, reason)
            if handoff is not None:
                compiler_proposal = handoff
                tool_name, params, reason = handoff.tool, handoff.action_params(), handoff.evidence

        # Protocol-validate BEFORE recording ledger intent so refused/fallback actions are recorded truthfully!
        action = self._safe_action(
            tool_name,
            params,
            w,
            h,
            {
                "reason": reason,
                "mode": st.perception_mode,
                "hero_id": st.hero_id,
                "boot_active": self.bootstrap.active,
                "boot_uncertain": self.bootstrap.bootstrap_uncertain,
                "picture_frame": st.picture_frame,
                "applied_bootstrap_frame": self.bootstrap._action_applied_frame,
            },
        )
        if not duplicate or (compiler_proposal is not None and is_release_proposal(compiler_proposal)):
            self.ledger.record_intent(action.tool, action.params, source_frame=curr_frame, decision_id=self._turn)
            self._action_hasher.update(
                json.dumps([curr_frame, action.tool, action.params], sort_keys=True, separators=(",", ":")).encode("utf-8")
            )
            if compiler_proposal is not None:
                self._compiler.record_action(compiler_proposal, action, self._turn, shadow=self.mode == "shadow")
            if self._compiler is not None and hasattr(self._compiler, "note_selected_action"):
                self._compiler.note_selected_action(action, self._turn, curr_frame, cadence,
                                                    compiler_proposal, shadow=self.mode == "shadow")
        step_ms = (time.perf_counter() - t0) * 1000.0
        action.meta["step_ms"] = round(step_ms, 2)
        self._step_times_ms.append(step_ms)
        self._turn += 1
        return action

    def telemetry_summary(self) -> dict[str, Any]:
        import numpy as np

        st = self._last_state
        summary = {
            "turns": self._turn,
            "bootstrap_active": self.bootstrap.active,
            "bootstrap_uncertain": self.bootstrap.bootstrap_uncertain,
            "bootstrap_done_frame": self._bootstrap_done_frame,
            "bootstrap_done_elapsed_s": self._bootstrap_done_elapsed_s,
            "bootstrap_attempts": self.bootstrap.attempt_idx,
            "bootstrap_actions": list(self._bootstrap_actions),
            "ocr_backend": self.ocr.backend_name,
            "p50_step_ms": round(float(np.percentile(self._step_times_ms, 50)) if self._step_times_ms else 0.0, 2),
            "p95_step_ms": round(float(np.percentile(self._step_times_ms, 95)) if self._step_times_ms else 0.0, 2),
            "p99_step_ms": round(float(np.percentile(self._step_times_ms, 99)) if self._step_times_ms else 0.0, 2),
            "p50_mod_ms": round(float(np.percentile(self._mod_times_ms, 50)) if self._mod_times_ms else 0.0, 2),
            "hero_lock_turns": self._hero_lock_turns,
            "ttc_alert_turns": self._ttc_alert_turns,
            "restarts": self._restarts,
            "terminal_reentries": self._terminal_reentries,
            "gameplay_ocr_requests": self._gameplay_ocr_count,
            "hud_best_score": self._hud.best_score,
            "grid_hits": self.ledger.grid_hits,
            "grid_misses": self.ledger.grid_misses,
            "receipt_hits": self.ledger.receipt_hits,
            "receipt_misses": self.ledger.receipt_misses,
            "receipt_mismatch_count": self.ledger.receipt_mismatch_count,
            "no_receipt_turns": self.ledger.no_receipt_turns,
            "duplicate_frame_turns": self.ledger.duplicate_frame_turns,
            "obs_skipped_grids": self.ledger.obs_skipped_grids,
            "refused_count": self.ledger.refused_count,
            "dropped_count": self.ledger.dropped_count,
            "replaced_count": self.ledger.replaced_count,
            "handoff_trace": list(self.bootstrap.handoff_trace),
            "last_mode": st.perception_mode if st else None,
            "action_hash": self._action_hasher.hexdigest(),
            "game_memory_class": self.game_memory.model_class,
        }
        if self._compiler is not None:
            summary["compiler_stats"] = self._compiler.stats()
        if self.skill_cards is not None:
            summary["skill_cards"] = self.skill_cards.stats()
        return summary
