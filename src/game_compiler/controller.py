"""Coordinate live compiler proposals without moving inference onto Agent.step()."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
from typing import Any

from .compiler import AsyncCompilerWorker, CompilerBackend, HeuristicCompilerBackend
from .contracts import ActionProposal, FrameStamp, FrameView, TriState
from .evidence import current_record
from .frame_view import FrameViewBuilder
from .macro import MacroRuntime
from .policy_engine import PolicyExecutor, PolicyWorldState, compile_heuristic_policy
from .progress import ProgressLedger, SkillPortfolioBandit
from .router import UUBRRouter
from .skill_cards import MechanismSignature, SkillCardStore, SkillOutcome, mechanism_signature
from .skills import SKILL_CATALOG, SkillExecutor, can_preserve_inputs, next_grid_frame, program_lease, release_inputs


@dataclass(slots=True)
class _PlanInbox:
    """Persist completed plans across transient early returns (HIGH urgency, modal, macro)."""

    plan: Any = None
    expires_at_frame: int | None = None
    episode_epoch: int = -1
    scene_epoch: int = -1
    received_frame: int = -1

    def clear(self) -> None:
        self.plan = None
        self.expires_at_frame = None
        self.episode_epoch = -1
        self.scene_epoch = -1
        self.received_frame = -1

    def take(self, stamp: FrameStamp) -> tuple[Any, str]:
        p = self.plan
        exp = self.expires_at_frame
        ep = self.episode_epoch
        sc = self.scene_epoch
        self.clear()
        if p is None:
            return None, "empty"
        if stamp.episode_epoch != ep or stamp.scene_epoch != sc:
            return None, "epoch_mismatch"
        if exp is not None and stamp.frame > exp:
            return None, "expired"
        return p, "ok"


class CompilerController:
    """Use the same verification and guarded executor for live and shadow modes."""

    def __init__(self, backend: CompilerBackend | None, route_policy: str = "uubr",
                 skill_cards: SkillCardStore | None = None, *, shadow: bool = False,
                 evidence_enabled: bool = True, bandit_mode: str = "active",
                 max_consults_per_episode: int = 16, max_gpu_seconds_per_episode: float = 6.0) -> None:
        backend = backend if backend is not None else HeuristicCompilerBackend()
        self._heuristic = isinstance(backend, HeuristicCompilerBackend)
        self._online_heuristic = self._heuristic and not backend.fixed_grid_direction and evidence_enabled
        self._local_backend = backend if type(backend) is HeuristicCompilerBackend and self._online_heuristic and not shadow else None
        self._shadow = shadow
        self.builder = FrameViewBuilder(evidence_enabled=evidence_enabled)
        self.progress = ProgressLedger()
        self.bandit = SkillPortfolioBandit(mode=bandit_mode)
        self.router = UUBRRouter(
            policy=route_policy, max_gpu_seconds_per_episode=max_gpu_seconds_per_episode,
            cooldown_frames=8 if self._online_heuristic else 24,
            max_consults_per_episode=max_consults_per_episode,
        )
        self.skills = SkillExecutor(require_online_evidence=self._online_heuristic)
        self.macro = MacroRuntime(self.skills)
        self.skill_cards = skill_cards
        self._offered_card_signature: MechanismSignature | None = None
        self._pending_card: tuple[int, str, MechanismSignature] | None = None
        self._card_backoff_until = 0
        self.worker = AsyncCompilerWorker(backend)
        self._turn_counts: Counter[str] = Counter()
        self._completions: deque[dict[str, Any]] = deque(maxlen=64)
        self._last_stamp: FrameStamp | None = None
        self._high_urgency = False
        self._plan_failed = False
        self._skill_backoff: dict[str, int] = {}
        self._bandit_context: str | None = None
        self._inbox = _PlanInbox()
        self._policy_executor = PolicyExecutor()
        self._active_policy: Any = None
        self._policy_installed_frame: int = -1
        self._policy_game_epoch: int = -1

    def reset_episode(self) -> None:
        self._finish_pending_card(failure_mode="interrupted")
        self.worker.invalidate_epoch()
        self.builder.reset()
        self.progress.reset()
        self.bandit.reset()
        self.router.reset()
        self.macro = MacroRuntime(self.skills)
        self._last_stamp = None
        self._high_urgency = False
        self._plan_failed = False
        self._completions.clear()
        self._turn_counts.clear()
        self._offered_card_signature = None
        self._card_backoff_until = 0
        self._skill_backoff.clear()
        self._bandit_context = None
        self._inbox.clear()
        self._active_policy = None
        self._policy_installed_frame = -1
        self._policy_game_epoch = -1
        if self._policy_executor is not None and hasattr(self._policy_executor, "reset"):
            self._policy_executor.reset()

    def finish_episode(self) -> None:
        """Cancel action authority and pending inference at a terminal observation."""
        self.worker.invalidate_epoch()
        self.router.discard_pending()
        self.macro.invalidate("episode_terminal")
        self.bandit.discard_pending()
        self._finish_pending_card(failure_mode="interrupted")

    def close(self) -> None:
        self.worker.close(timeout=5.0)

    def _signature(self, view: FrameView, obs: Any, bootstrap: Any) -> MechanismSignature:
        return mechanism_signature(view.capabilities, str((obs.info or {}).get("controls", "")), view.facts,
                                   multi_step_menu=bool(bootstrap._dialogue_steps),
                                   preconditions=self.macro.precondition_names)

    def _finish_pending_card(self, *, effect: bool | None = None, failure_mode: str | None = None) -> None:
        if self._pending_card is not None:
            _, skill_id, signature = self._pending_card
            self.skill_cards.record(SkillOutcome(signature, skill_id, effect_observed=effect,
                                                 failure_mode=failure_mode))
            self._pending_card = None

    def _reflex(self, view: FrameView) -> ActionProposal:
        candidate = self.skills.propose("reactive_move", view, max_frames=2)
        cadence = view.input_state["grid_frames"]
        effect_frame = (view.stamp.frame // cadence + 1) * cadence
        if candidate is not None and not candidate.abstained:
            compiled = program_lease(view, candidate.tool, candidate.action_params(), effect_frame)
            if compiled is not None and compiled <= candidate.lease_frames:
                return candidate
        if can_preserve_inputs(view):
            return ActionProposal("skip", {}, 1, "high_urgency:observe", "reactive_move")
        return release_inputs("high_urgency:release", "reactive_move")

    def tick(
        self, obs: Any, ledger: Any, state: Any, ocr_result: Any, bootstrap: Any,
        small_bgr: Any, *, can_control: bool, track_frames: tuple = (),
    ) -> ActionProposal | None:
        view = self.builder.build(obs, ledger, state, ocr_result, bootstrap, small_bgr,
                                  plan_failed=self._plan_failed, track_frames=track_frames)
        stamp = view.stamp
        self._offered_card_signature = None
        cancelled = None
        if self._last_stamp is not None and not self._last_stamp.same_generation(stamp):
            self.worker.invalidate_epoch()
            self.router.discard_pending(new_scene=True)
            cancelled = self.macro.invalidate("scene_changed")
            self._finish_pending_card(failure_mode="interrupted")
            self.bandit.discard_pending()
            self._card_backoff_until = 0
            self._plan_failed = False
            self._high_urgency = False
            self._skill_backoff.clear()
            if self._inbox.plan is not None:
                self._turn_counts["plan_drop:scene_changed"] += 1
                self._inbox.clear()
        self._last_stamp = stamp
        self._bandit_context = "+".join(sorted(view.capabilities)) or "unmapped"
        receipt = ledger.last_receipt
        progress = self.progress.observe(view, receipt, effect=self.builder.observed_effect, ocr_result=ocr_result)
        self.bandit.observe(progress, stamp.frame)
        effects = frozenset(event.decision_id for event in progress if event.decision_id is not None and (
            event.channel == "effect_observed" or event.channel == "score_delta" and event.after > event.before
        ))
        if effects:
            self._turn_counts["action_effect"] += len(effects)
            view = replace(view, facts={**view.facts, "input_effect_seen": TriState.TRUE})
        may_act = can_control and view.facts["gameplay_confirmed"] == TriState.TRUE
        completed = self.worker.poll_result(stamp)
        plan = None
        acquisition_deadline = None
        if completed is not None:
            self._completions.append({
                "request_id": completed.request_id, "issued_frame": completed.stamp.frame,
                "observed_frame": stamp.frame, "status": completed.status, "schema_valid": completed.schema_valid,
                "ttft_ms": completed.ttft_ms, "total_ms": completed.total_ms,
                "output_tokens": completed.output_tokens, "gpu_s": completed.gpu_s,
                "input_tokens": completed.input_tokens, "visual_tokens": completed.visual_tokens,
                "crop_sizes": getattr(completed, "crop_sizes", ()),
                "visual_resolution_retried": getattr(completed, "visual_resolution_retried", False),
                "error_code": getattr(completed, "error_code", None),
            })
            accepted = self.router.mark_finished(completed.stamp, stamp, completed.gpu_s)
            if not accepted:
                self._turn_counts["plan_router_mismatch"] += 1
            if completed.plan is not None and (accepted or completed.stamp.same_generation(stamp)):
                if self._inbox.plan is not None:
                    self._turn_counts["plan_drop:superseded"] += 1
                self._inbox = _PlanInbox(
                    plan=completed.plan,
                    expires_at_frame=completed.expires_at_frame,
                    episode_epoch=stamp.episode_epoch,
                    scene_epoch=stamp.scene_epoch,
                    received_frame=stamp.frame,
                )
        has_queued_plan = self._inbox.plan is not None and may_act
        route = self.router.route(view, progress, has_valid_macro=self.macro.active or has_queued_plan,
                                  inflight=self.worker.inflight,
                                  measured_gpu_seconds=self.worker.gpu_seconds_for(stamp.episode_epoch),
                                  hold_consult=stamp.frame < self._card_backoff_until, stalled=self.bandit.stalled)
        self._turn_counts[route.mode.lower()] += 1
        if route.urgency == "HIGH":
            # Do NOT wipe worker epoch or pending inbox on transient hazard reflex!
            self._high_urgency = True
            high_cancel = self.macro.invalidate("high_urgency")
            self._finish_pending_card(failure_mode="interrupted")
            if can_control:
                self._turn_counts["local_reflex"] += 1
                return self._reflex(view)
            if not can_preserve_inputs(view):
                return cancelled or high_cancel
            return None
        self._high_urgency = False

        if cancelled is not None and not can_preserve_inputs(view):
            return cancelled
        if self._local_backend is None and route.mode == "REQUEST_COMPILE" and state.picture_frame == stamp.frame:
            progress_context = self.progress.recent()
            preferences = self.bandit.preferences(stamp.frame, context=self._bandit_context)
            priors = {}
            if self.skill_cards is not None:
                signature = self._signature(view, obs, bootstrap)
                priors = self.skill_cards.ranking_prior(signature)
            if priors:
                self._turn_counts["skill_card_reranks"] += 1
            ordered = tuple(sorted(SKILL_CATALOG, key=lambda skill: -(
                priors.get(skill, 0.) + preferences.get(skill, 0.)
            )))
            request = self.builder.request(obs, view, small_bgr, progress_context, allowed_skills=ordered,
                                           option_preferences=preferences, include_crops=not self._heuristic)
            if request is not None and self.worker.offer(request):
                self.router.mark_dispatched(stamp.frame)
                if route.reason == "skill_stall":
                    self.bandit.clear_stall()
                    self._turn_counts["stall_recompiles"] += 1
                    cancelled = self.macro.invalidate("skill_stall")
                    if cancelled is not None and not can_preserve_inputs(view):
                        return cancelled
        if not may_act:
            cancelled = self.macro.invalidate("control_unavailable") if self.macro.active else None
            self._finish_pending_card(failure_mode="interrupted")
            return cancelled if not can_preserve_inputs(view) else None

        if not self.macro.active and self._inbox.plan is not None:
            inbox_exp = self._inbox.expires_at_frame
            plan, why = self._inbox.take(stamp)
            if plan is None:
                self._turn_counts[f"plan_drop:{why}"] += 1
            else:
                acquisition_deadline = inbox_exp
        if (plan is None and self._local_backend is not None and not self.macro.active and route.urgency == "LOW"
                and view.facts["scene_changed"] == TriState.FALSE):
            allowed = tuple(skill for skill in SKILL_CATALOG if stamp.frame >= self._skill_backoff.get(skill, 0))
            request = self.builder.request(
                obs, view, small_bgr, self.progress.recent(), allowed_skills=allowed,
                option_preferences=self.bandit.preferences(stamp.frame, context=self._bandit_context),
                include_crops=False,
            )
            if request is not None:
                plan = self._local_backend.compile_action(request)
                self._turn_counts["local_action_plans" if plan is not None else "no_actionable_evidence"] += 1
                if self.bandit.stalled and plan is not None:
                    self.bandit.clear_stall()
                    self._turn_counts["stall_recompiles"] += 1
        if plan is not None and not self.macro.active:
            if getattr(plan.primary, "option_id", None) == "observe_scene":
                self._turn_counts["plan_observe"] += 1
            if self.macro.start(plan, view, expires_at_frame=acquisition_deadline):
                self._turn_counts["plans_started"] += 1
                self._plan_failed = False
            else:
                self._turn_counts["plans_abstained"] += 1
                self._plan_failed = True
        proposal = self.macro.tick(view, receipt, effect_decisions=effects)
        if self.macro.effect_outcome is not None and self.macro.effect_outcome[1]:
            self._turn_counts["effect_macro_completions"] += 1
        if self.macro.abstained_skill is not None:
            self._turn_counts["skill_abstentions"] += 1
            self._skill_backoff[self.macro.abstained_skill] = stamp.frame + 8
        if (proposal is None and not self.macro.active and self._online_heuristic
                and view.facts.get("hazard_imminent") != TriState.TRUE):
            key = view.input_state.get("probe_key")
            if key:
                cadence = max(1, int(view.input_state["grid_frames"]))
                hold = max(1, min(3, cadence - 1))
                steps = [{"keys": [key], "duration_frames": hold}, {"keys": [], "duration_frames": 0}]
                upcoming = (stamp.frame // cadence + 1) * cadence
                lease = program_lease(view, "sequence", {"steps": steps}, upcoming)
                if lease is not None and lease <= hold:
                    proposal = ActionProposal("sequence", {"steps": steps}, hold, f"evidence_probe:{key}")
        if proposal is None and not self.macro.active and self._online_heuristic and not self._shadow:
            proposal = self._step_cpg_policy(view, state, stamp)
        if self.skill_cards is not None:
            outcome = self.macro.effect_outcome
            if outcome is not None and self._pending_card is not None and outcome[0] == self._pending_card[0]:
                self._finish_pending_card(effect=outcome[1])
            elif self._pending_card is not None and not self.macro.active:
                self._finish_pending_card(failure_mode="interrupted")
            if self.macro.abstained_skill is not None:
                signature = self._signature(view, obs, bootstrap)
                self.skill_cards.record(SkillOutcome(signature, self.macro.abstained_skill, abstained=True))
                frames = self.skill_cards.failure_backoff(signature, self.macro.abstained_skill)
                if frames:
                    self._card_backoff_until = max(self._card_backoff_until, stamp.frame + frames + self.router.cooldown_frames)
                    self._turn_counts["skill_card_backoffs"] += 1
            if proposal is not None and proposal.skill_id and proposal.tool in {"click", "sequence", "scroll"}:
                self._offered_card_signature = self._signature(view, obs, bootstrap)
        if proposal is not None:
            self._turn_counts["proposals"] += 1
        if self.macro.last_reason.startswith("invalidated:") and proposal is not None:
            self._plan_failed = True
        return proposal

    def _step_cpg_policy(self, view: FrameView, state: Any, stamp: FrameStamp) -> ActionProposal | None:
        """Run sticky ggc_policy_v2 closed-loop 20 FPS executor (<2 ms CPU) with lease verification."""
        import numpy as np

        w = int(getattr(state, "width", 1280) or 1280)
        h = int(getattr(state, "height", 720) or 720)
        cadence = max(1, int(view.input_state.get("grid_frames", 4) or 4))
        hero_xy = np.array([w * 0.5, h * 0.5], dtype=np.float64)
        hero_vel = np.array([0.0, 0.0], dtype=np.float64)
        threats_list: list[list[float]] = []
        rewards_list: list[list[float]] = []
        entities = getattr(state, "entities", ()) or ()
        hero_id = getattr(state, "hero_id", None)
        for ent in entities:
            ex = float(ent.x) * w
            ey = float(ent.y) * h
            evx = float(ent.vx) * w / 20.0
            evy = float(ent.vy) * h / 20.0
            rad = max(6.0, 0.5 * max(float(ent.w) * w, float(ent.h) * h))
            if hero_id is not None and ent.eid == hero_id:
                hero_xy = np.array([ex, ey], dtype=np.float64)
                hero_vel = np.array([evx, evy], dtype=np.float64)
            elif getattr(ent, "is_hazard_candidate", False):
                threats_list.append([ex, ey, evx, evy, rad])
            else:
                rewards_list.append([ex, ey, 0.6])
        mouse_allowed = "mouse" in view.capabilities
        static_targets: list[dict[str, Any]] = []
        if mouse_allowed:
            for idx, prop in enumerate(getattr(state, "static_proposals", ()) or ()):
                px = float(prop.x) * w
                py = float(prop.y) * h
                static_targets.append({
                    "id": f"sp_{prop.pid}_{idx}",
                    "x": px,
                    "y": py,
                    "w": float(prop.w) * w,
                    "h": float(prop.h) * h,
                    "clickable": prop.kind_hint == "ui_rect",
                    "contrast": float(prop.contrast),
                    "cost": 1.0,
                    "delta_score": 0.0,
                    "samples": 0,
                })
            for tgt in view.targets[:8]:
                tx = float(tgt.cx) * w
                ty = float(tgt.cy) * h
                static_targets.append({
                    "id": tgt.handle_id,
                    "x": tx,
                    "y": ty,
                    "w": max(8.0, float(tgt.w) * w),
                    "h": max(8.0, float(tgt.h) * h),
                    "clickable": True,
                    "contrast": 40.0,
                    "cost": 1.0,
                    "delta_score": 0.0,
                    "samples": 0,
                })
        raw_controls = view.input_state.get("verified_controls") or {}
        verified_controls: dict[str, dict[str, Any]] = {}
        if isinstance(raw_controls, dict):
            cmap = raw_controls.get("value") if isinstance(raw_controls.get("value"), dict) else raw_controls
            for role, info in cmap.items():
                if isinstance(info, str):
                    verified_controls[str(role)] = {"key": info}
                elif isinstance(info, dict) and isinstance(info.get("key"), str):
                    verified_controls[str(role)] = info
        if not verified_controls and not static_targets:
            # Wait for causal control verification or real clickable targets before CPG takes over.
            return None
        alerts = getattr(state, "ttc_alerts", ()) or ()
        min_ttc_frames = min((float(a[1]) * 20.0 for a in alerts), default=99.0)
        scene_hash_hex = getattr(state, "scene_hash", "") or "0"
        try:
            scene_hash_int = int(scene_hash_hex, 16)
        except ValueError:
            scene_hash_int = 0
        ws = PolicyWorldState(
            frame=stamp.frame,
            cadence=float(cadence),
            viewport_wh=(w, h),
            hero_xy=hero_xy,
            hero_vel=hero_vel,
            verified_controls=verified_controls,
            threats=np.array(threats_list, dtype=np.float64) if threats_list else np.zeros((0, 5), dtype=np.float64),
            rewards=np.array(rewards_list, dtype=np.float64) if rewards_list else np.zeros((0, 3), dtype=np.float64),
            static_targets=tuple(static_targets[:16]),
            hud_slope=0.0,
            min_ttc_frames=min_ttc_frames,
            modal_open=False,
            awaiting_commit=False,
            grid_hash=scene_hash_int,
            grid_valid_dirs={},
            scene_hash=scene_hash_int,
            facts={k: (v.value if hasattr(v, "value") else v) for k, v in view.facts.items()},
        )
        need_compile = (
            self._active_policy is None
            or self._policy_game_epoch != stamp.episode_epoch
            or stamp.frame - self._policy_installed_frame >= int(self._active_policy.ttl_frames)
            or (bool(verified_controls) and self._active_policy.model_class in {"turn_based", "ui_stack"} and not mouse_allowed)
        )
        if need_compile:
            self._active_policy = compile_heuristic_policy(ws)
            self._policy_installed_frame = stamp.frame
            self._policy_game_epoch = stamp.episode_epoch
            self._turn_counts["cpg_compiles"] += 1
        decision = self._policy_executor.step(ws, self._active_policy)
        if decision is None or decision.tool == "skip":
            return None
        if decision.tool in {"click", "drag"} and not mouse_allowed:
            return None
        upcoming = (stamp.frame // cadence + 1) * cadence
        lease = program_lease(view, decision.tool, decision.params, upcoming)
        if lease is None or lease > max(4, cadence):
            self._turn_counts["cpg_lease_rejected"] += 1
            return None
        self._turn_counts["policy_engine_proposals"] += 1
        return ActionProposal(
            decision.tool,
            decision.params,
            lease,
            f"cpg:{decision.executor_kind}:{decision.reason}",
            skill_id=decision.executor_kind,
        )

    def record_action(self, proposal: ActionProposal, action: Any, decision_id: int, *, shadow: bool) -> None:
        exact = (proposal.tool == action.tool and proposal.action_params() == action.params
                 and not action.meta.get("validated_fallback"))
        if shadow:
            self._turn_counts["shadow_only_proposals"] += 1
            self._turn_counts["shadow_agreements"] += int(exact)
        elif exact and proposal.evidence.startswith("evidence_probe:") and self._last_stamp is not None:
            key = proposal.evidence.removeprefix("evidence_probe:")
            self.builder.evidence.note_probe(key, self._last_stamp.frame)
            self._turn_counts["evidence_probes"] += 1
        elif exact and self.macro.mark_dispatched(proposal, decision_id):
            self._turn_counts["proposals_dispatched"] += 1
            if proposal.tool in {"click", "sequence", "scroll"} and self._last_stamp is not None:
                self.bandit.record_action(decision_id, proposal.skill_id, self._last_stamp.frame,
                                          option_id=self.macro.option_id, context=self._bandit_context)
            if self._offered_card_signature is not None:
                self._finish_pending_card(failure_mode="interrupted")
                self._pending_card = decision_id, proposal.skill_id, self._offered_card_signature

    def stats(self) -> dict[str, Any]:
        return {**self.worker.stats(), **self._turn_counts,
                "consults": self.router.consult_count, "macro_aborts": self.macro.abort_count,
                "macro_completions": self.macro.complete_count, "bandit_shadow_stalled": self.bandit.shadow_stalled,
                "recent_completions": list(self._completions)}


class RuleEvidenceController:
    """Direct evidence-guided rule arm with the same input safety checks and no compiler."""

    def __init__(self) -> None:
        self.builder = FrameViewBuilder()
        self.skills = SkillExecutor(require_online_evidence=True)
        self.progress = ProgressLedger()
        self._counts: Counter[str] = Counter()

    def reset_episode(self) -> None:
        self.builder.reset()
        self.progress.reset()
        self._counts.clear()

    def finish_episode(self) -> None:
        self.builder.reset()
        self.progress.reset()

    def close(self) -> None:
        pass

    def record_action(self, proposal, action, decision_id, *, shadow) -> None:
        if not shadow and proposal.tool == action.tool and proposal.action_params() == action.params:
            self._counts["proposals_dispatched"] += 1

    def tick(self, obs, ledger, state, ocr_result, bootstrap, small_bgr, *, can_control, track_frames=()):
        view = self.builder.build(obs, ledger, state, ocr_result, bootstrap, small_bgr, track_frames=track_frames)
        events = self.progress.observe(view, ledger.last_receipt, effect=self.builder.observed_effect, ocr_result=ocr_result)
        self._counts["action_effect"] += sum(event.channel == "effect_observed" for event in events)
        if not can_control or view.facts["gameplay_confirmed"] != TriState.TRUE or view.facts["hazard_imminent"] != TriState.FALSE:
            return None
        frame = next_grid_frame(view)
        if frame is None:
            return None
        state = view.input_state
        grid = current_record(state.get("grid_evidence"), "grid_evidence", view.stamp).get("directions", ())
        offers = [("grid_step", {"direction": grid[0], "lockout_safe": True}, 1)] if grid else []
        if state.get("observed_move_key"):
            offers.append(("reactive_move", {}, 2))
        for skill, args, limit in offers:
            proposal = self.skills.propose(skill, view, args, max_frames=limit)
            if proposal is not None and not proposal.abstained:
                lease = program_lease(view, proposal.tool, proposal.action_params(), frame)
                if lease is not None and lease <= proposal.lease_frames:
                    return proposal
            self._counts["skill_abstentions"] += 1
        return None

    def stats(self) -> dict[str, Any]:
        return {"consults": 0, "gpu_s": 0., **self._counts}
