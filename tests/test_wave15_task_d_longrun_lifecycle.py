"""Wave 15 Task D: 600 s phase window, budgeted exploit refresh, execution-time witnesses."""

from __future__ import annotations

import unittest

from src.game_compiler.competition_orchestrator import CompetitionOrchestrator, OrchestratorConfig
from src.game_compiler.contracts import FrameStamp, FrameView, TriState
from src.game_compiler.evidence import current_record, current_record_at_frame, verified_control
from src.game_compiler.meta_scheduler import BestScoreMetaScheduler, Phase
from src.game_compiler.router import UUBRRouter


_DECISIONS = 3_000
_DT_FRAMES = 4
_POLICY_TTL_S = 30.0
_REJECTION_KEYS = (
    "budget_exhausted",
    "consult_cap",
    "cooldown",
    "inflight",
    "exploit_refresh_cap",
)
_DEADLINE_HISTORY = [
    ["BOOTSTRAP", 0.0, "game_start"],
    ["DISCOVERY", 35.0, "deadline"],
    ["POLICY_SEARCH", 100.0, "deadline"],
    ["EXPLOIT", 240.0, "deadline"],
]


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _accept_and_finish(orchestrator, plan):
    if plan.compile_grant is not None:
        key = plan.compile_grant.grant_id
        orchestrator.note_compile_event(key, key, "accepted")
        orchestrator.note_compile_event(key, key, "started")
        orchestrator.note_compile_event(key, key, "completed", charged_inference_s=.05,
                                       measurement_kind="cuda_event_span")


def _counts(**overrides: int) -> dict[str, int]:
    counts = {name: 0 for name in _REJECTION_KEYS}
    counts.update(overrides)
    return counts


def _proof(source: int, until: int, **payload: object) -> dict[str, object]:
    return {
        "source_frame": source,
        "episode_epoch": 1,
        "scene_epoch": 1,
        "valid_until_frame": until,
        "confidence": 0.95,
        "provenance": ("visible_and_receipted",),
        **payload,
    }


def _router_view(frame: int, *, episode: int = 1, hazard: TriState = TriState.FALSE) -> FrameView:
    return FrameView(
        FrameStamp(episode, 1, frame),
        (64, 64),
        frozenset({"keyboard"}),
        (),
        {"gameplay_confirmed": TriState.TRUE, "hazard_imminent": hazard},
        {},
        {},
    )


class PhaseWindowTests(unittest.TestCase):
    def test_empty_catalog_keeps_the_search_window_on_one_tick(self) -> None:
        fresh = BestScoreMetaScheduler()
        self.assertIs(fresh.tick(100.0), Phase.POLICY_SEARCH)
        self.assertEqual(
            [row[0] for row in fresh.phase_history],
            ["BOOTSTRAP", "DISCOVERY", "POLICY_SEARCH"],
        )
        self.assertEqual(fresh.phase_history[-1][1:], (100.0, "deadline"))
        self.assertEqual(fresh.snapshot()["arm_count"], 0)
        self.assertFalse(fresh.allows_broad_arm_search())

        stepped = BestScoreMetaScheduler()
        self.assertIs(stepped.tick(99.0), Phase.DISCOVERY)
        self.assertIs(stepped.tick(100.0), Phase.POLICY_SEARCH)
        self.assertIs(stepped.tick(239.0), Phase.POLICY_SEARCH)
        self.assertIs(stepped.tick(240.0), Phase.EXPLOIT)
        self.assertEqual(stepped.phase_history[-1][1:], (240.0, "deadline"))
        self.assertFalse(any(row[2] == "early_exit:single_arm" for row in stepped.phase_history))

        pair = BestScoreMetaScheduler(arms=("left", "right"))
        self.assertIs(pair.tick(100.0), Phase.POLICY_SEARCH)
        self.assertTrue(pair.allows_broad_arm_search())
        self.assertIs(pair.tick(240.0), Phase.EXPLOIT)
        self.assertFalse(pair.allows_broad_arm_search())
        self.assertEqual(pair.current_arm(), "left")

    def test_named_singleton_still_exits_search_on_the_entry_tick(self) -> None:
        named = BestScoreMetaScheduler(arms=("only",))
        self.assertIs(named.tick(99.0), Phase.DISCOVERY)
        self.assertIs(named.tick(100.0), Phase.EXPLOIT)
        self.assertEqual(named.phase_history[-1][1:], (100.0, "early_exit:single_arm"))
        self.assertEqual(named.current_arm(), "only")
        self.assertFalse(named.allows_broad_arm_search())


class OrchestratorLifecycleTests(unittest.TestCase):
    def make(self, arms: tuple[str, ...] = (), *, budget: int = 16, cooldown: float = 20.0):
        clock = FakeClock()
        orchestrator = CompetitionOrchestrator(
            OrchestratorConfig(exploit_refresh_budget=budget, exploit_refresh_cooldown_s=cooldown),
            clock=clock,
            rss_provider=lambda: 100.0,
            vram_provider=lambda: 20.0,
        )
        orchestrator.on_new_game(candidate_arms=arms)
        return orchestrator, clock

    def at(self, orchestrator: CompetitionOrchestrator, elapsed: float, **flags: bool):
        frame = int(round(elapsed * 20))
        plan = orchestrator.begin_step(frame, score=elapsed, elapsed_s=elapsed, **flags)
        _accept_and_finish(orchestrator, plan)
        orchestrator.end_step(1.0)
        return plan

    def test_config_rejects_a_negative_refresh_budget(self) -> None:
        with self.assertRaisesRegex(ValueError, "exploit_refresh_budget"):
            OrchestratorConfig(exploit_refresh_budget=-1)
        with self.assertRaisesRegex(ValueError, "exploit_refresh_cooldown_s"):
            OrchestratorConfig(exploit_refresh_cooldown_s=float("nan"))

    def test_empty_catalog_enters_search_at_100s_and_singleton_still_exploits(self) -> None:
        empty, _ = self.make()
        plan = self.at(empty, 100.0)
        self.assertEqual(plan.phase, Phase.POLICY_SEARCH)
        self.assertTrue(plan.allow_vlm_compile)
        self.assertEqual(plan.vlm_compile_kind, "broad")
        self.assertIsNone(plan.exploit_refresh_remaining)
        self.assertEqual(empty.exploit_refresh_count, 0)
        self.assertEqual(
            [row[0] for row in empty.summary()["meta_scheduler"]["phase_history"]],
            ["BOOTSTRAP", "DISCOVERY", "POLICY_SEARCH"],
        )

        named, _ = self.make(arms=("only",))
        exploit = self.at(named, 100.0, stalled=True)
        self.assertEqual(exploit.phase, Phase.EXPLOIT)
        self.assertEqual(named.summary()["meta_scheduler"]["phase_history"][-1][2], "early_exit:single_arm")
        self.assertEqual(exploit.vlm_compile_kind, "exploit_refresh")
        self.assertEqual(exploit.exploit_refresh_reason, "stalled")
        self.assertEqual(exploit.selected_arm, "only")
        self.assertFalse(named.summary()["meta_scheduler"]["broad_arm_search"])
        self.assertEqual(named.exploit_refresh_count, 1)

    def test_each_refresh_trigger_is_budgeted_and_cooled_down(self) -> None:
        for flag, reason in (
            ("policy_expired", "policy_expired"),
            ("scene_shift", "scene_shift"),
            ("mechanism_shift", "mechanism_shift"),
            ("harmed", "harmed"),
            ("stalled", "stalled"),
        ):
            with self.subTest(reason=reason):
                orchestrator, _ = self.make(budget=3, cooldown=10.0)
                granted = self.at(orchestrator, 240.0, **{flag: True})
                self.assertEqual(granted.phase, Phase.EXPLOIT)
                self.assertEqual(granted.vlm_compile_kind, "exploit_refresh")
                self.assertEqual(granted.exploit_refresh_reason, reason)
                self.assertEqual(granted.exploit_refresh_remaining, 3)  # pre-acceptance snapshot
                self.assertEqual(orchestrator.coverage_snapshot()["exploit_refresh_remaining"], 2)
                self.assertFalse(orchestrator.summary()["meta_scheduler"]["broad_arm_search"])
                blocked = self.at(orchestrator, 249.0, **{flag: True})
                self.assertFalse(blocked.allow_vlm_compile)
                self.assertEqual(blocked.vlm_compile_kind, "none")
                self.assertEqual(orchestrator.exploit_refresh_count, 1)
                self.assertEqual(orchestrator.summary()["policy_coverage"]["exploit_refresh_by_reason"][reason], 1)

        pair, _ = self.make(arms=("left", "right"), budget=4, cooldown=10.0)
        search = self.at(pair, 100.0, stalled=True)
        self.assertEqual((search.phase, search.vlm_compile_kind), (Phase.POLICY_SEARCH, "broad"))
        self.assertTrue(pair.summary()["meta_scheduler"]["broad_arm_search"])
        self.assertEqual(pair.exploit_refresh_count, 0)
        first = self.at(pair, 240.0, stalled=True)
        second = self.at(pair, 260.0, harmed=True)
        self.assertEqual(first.selected_arm, second.selected_arm)
        self.assertEqual(first.selected_arm, "left")
        self.assertEqual(pair.exploit_refresh_count, 2)
        self.assertFalse(pair.summary()["meta_scheduler"]["broad_arm_search"])

        capped, _ = self.make(budget=1, cooldown=0.0)
        self.assertTrue(self.at(capped, 240.0, policy_expired=True).allow_vlm_compile)
        denied = self.at(capped, 241.0, policy_expired=True)
        self.assertFalse(denied.allow_vlm_compile)
        self.assertEqual(denied.exploit_refresh_remaining, 0)
        self.assertEqual(capped.exploit_refresh_count, 1)
        router = UUBRRouter(cooldown_frames=0, emergency_reserve=0.0)
        decision = router.route(
            _router_view(0), (), has_valid_macro=False,
            exploit_refresh_remaining=denied.exploit_refresh_remaining,
        )
        self.assertEqual(decision.rejection_reason, "exploit_refresh_cap")
        self.assertEqual(decision.reason, "consult_budget_or_cooldown")

    def test_six_hundred_seconds_keep_search_and_budgeted_coverage(self) -> None:
        cases = (
            ((), False, 16),
            ((), True, 16),
            (("left", "right"), False, 16),
            (("left", "right"), True, 16),
            ((), False, 0),
        )
        for arms, restart, budget in cases:
            with self.subTest(arms=len(arms), restart=restart, budget=budget):
                orchestrator, _ = self.make(arms, budget=budget, cooldown=20.0)
                valid_until = None
                samples: dict[int, str] = {}
                exploit_arms: list[str | None] = []
                for index in range(_DECISIONS):
                    frame = index * _DT_FRAMES
                    elapsed = frame / 20.0
                    expired = valid_until is None or elapsed >= valid_until
                    plan = orchestrator.begin_step(
                        frame, score=float(index), elapsed_s=elapsed, policy_expired=expired,
                    )
                    if plan.allow_vlm_compile and expired:
                        _accept_and_finish(orchestrator, plan)
                        valid_until = orchestrator.note_policy_install(_POLICY_TTL_S, at_s=elapsed)
                    if plan.phase == Phase.EXPLOIT:
                        exploit_arms.append(plan.selected_arm)
                    if frame in (700, 1996, 2000, 3000, 4800, 11996):
                        samples[frame] = plan.phase
                    if restart and index and index % 500 == 0:
                        orchestrator.on_run_end(
                            frame, final_score=float(index), terminal=False, elapsed_s=elapsed,
                        )
                    orchestrator.end_step(1.0)

                meta = orchestrator.summary()["meta_scheduler"]
                coverage = orchestrator.summary()["policy_coverage"]
                self.assertEqual(meta["phase_history"], _DEADLINE_HISTORY)
                self.assertEqual(samples[700], Phase.DISCOVERY)
                self.assertEqual(samples[1996], Phase.DISCOVERY)
                self.assertEqual(samples[2000], Phase.POLICY_SEARCH)
                self.assertEqual(samples[3000], Phase.POLICY_SEARCH)
                self.assertEqual(samples[4800], Phase.EXPLOIT)
                self.assertEqual(samples[11996], Phase.EXPLOIT)
                self.assertEqual(meta["broad_arm_search"], False)
                self.assertEqual(len(set(exploit_arms)), 1)
                if arms:
                    self.assertEqual(exploit_arms[0], arms[0])
                else:
                    self.assertIsNone(exploit_arms[0])
                self.assertEqual(meta["active_restarts"], 5 if restart else 0)
                self.assertGreater(coverage["observed_s"], 599.0)
                self.assertAlmostEqual(coverage["effective_policy_coverage"], orchestrator.effective_policy_coverage())
                if budget == 0:
                    self.assertEqual(coverage["exploit_refresh_count"], 0)
                    self.assertLess(coverage["effective_policy_coverage"], 0.5)
                    self.assertAlmostEqual(coverage["policy_valid_until_s"], 245.0)
                    self.assertLess(coverage["covered_s"], 250.0)
                else:
                    self.assertEqual(coverage["exploit_refresh_count"], 12)
                    self.assertEqual(coverage["exploit_refresh_by_reason"]["policy_expired"], 12)
                    self.assertGreaterEqual(coverage["effective_policy_coverage"], 0.93)
                    self.assertGreater(coverage["policy_valid_until_s"], 600.0)
                    self.assertGreater(coverage["covered_s"], 540.0)
                    self.assertLessEqual(coverage["exploit_refresh_count"], budget)


class WitnessValidityTests(unittest.TestCase):
    def test_observation_at_12_rejects_press_at_16(self) -> None:
        stamp = FrameStamp(1, 1, 12)
        witness = _proof(12, 13, key="ArrowRight")
        self.assertTrue(current_record(witness, "verified_controls", stamp))
        self.assertTrue(current_record(witness, "verified_controls", stamp, through_frame=12))
        self.assertTrue(current_record(witness, "verified_controls", stamp, through_frame=13))
        self.assertFalse(current_record(witness, "verified_controls", stamp, through_frame=16))
        for frame in (12, 13):
            self.assertTrue(current_record_at_frame(witness, "verified_controls", stamp, through_frame=frame))
        self.assertFalse(current_record_at_frame(witness, "verified_controls", stamp, through_frame=16))
        self.assertFalse(current_record(witness, "verified_controls", stamp, through_frame=16.0))  # type: ignore[arg-type]
        self.assertFalse(current_record(witness, "verified_controls", stamp, through_frame=True))  # type: ignore[arg-type]

        already_stale = _proof(10, 11, key="ArrowRight")
        self.assertFalse(current_record(already_stale, "verified_controls", stamp))
        self.assertFalse(current_record(already_stale, "verified_controls", stamp, through_frame=11))

        envelope = _proof(12, 40, controls={"move_right": witness})
        records = {"verified_controls": envelope}
        self.assertEqual(verified_control(records, stamp, "move_right"), "ArrowRight")
        self.assertEqual(verified_control(records, stamp, "move_right", through_frame=13), "ArrowRight")
        self.assertIsNone(verified_control(records, stamp, "move_right", through_frame=16))

        short_envelope = _proof(12, 13, controls={"move_right": _proof(12, 40, key="ArrowRight")})
        short_records = {"verified_controls": short_envelope}
        self.assertEqual(verified_control(short_records, stamp, "move_right", through_frame=13), "ArrowRight")
        self.assertIsNone(verified_control(short_records, stamp, "move_right", through_frame=16))


class RouterTelemetryTests(unittest.TestCase):
    def _router(self, **kwargs: object) -> UUBRRouter:
        defaults = {
            "cooldown_frames": 0,
            "max_consults_per_episode": 8,
            "max_gpu_seconds_per_episode": 6.0,
            "emergency_reserve": 0.0,
        }
        defaults.update(kwargs)
        return UUBRRouter(**defaults)  # type: ignore[arg-type]

    def test_rejection_reasons_are_counted_separately(self) -> None:
        inflight = self._router()
        self.assertEqual(inflight.route(_router_view(0), (), has_valid_macro=False).mode, "REQUEST_COMPILE")
        self.assertTrue(inflight.mark_dispatched(0))
        held = inflight.route(_router_view(1), (), has_valid_macro=False)
        self.assertEqual(held.rejection_reason, "inflight")
        self.assertEqual(inflight.rejection_counts(), _counts(inflight=1))
        self.assertEqual(inflight.last_rejection_reason, "inflight")

        waiting = self._router()
        held_consult = waiting.route(_router_view(0), (), has_valid_macro=False, hold_consult=True)
        self.assertEqual(held_consult.rejection_reason, "inflight")

        both = self._router()
        mixed = both.route(
            _router_view(0), (), has_valid_macro=False, inflight=True, exploit_refresh_remaining=0,
        )
        self.assertEqual(mixed.rejection_reason, "inflight")
        self.assertEqual(both.rejection_counts()["exploit_refresh_cap"], 0)

        capped = self._router(max_consults_per_episode=1)
        self.assertEqual(capped.route(_router_view(0), (), has_valid_macro=False).mode, "REQUEST_COMPILE")
        self.assertTrue(capped.mark_dispatched(0))
        self.assertTrue(capped.mark_finished(FrameStamp(1, 1, 0), FrameStamp(1, 1, 0), 0.1))
        cap = capped.route(_router_view(1), (), has_valid_macro=False)
        self.assertEqual(cap.rejection_reason, "consult_cap")
        self.assertEqual(cap.reason, "consult_budget_or_cooldown")
        fresh = capped.route(_router_view(0, episode=2), (), has_valid_macro=False)
        self.assertEqual(fresh.mode, "REQUEST_COMPILE")
        self.assertEqual(capped.rejection_counts(), _counts())

        cooling = self._router(cooldown_frames=10)
        self.assertEqual(cooling.route(_router_view(0), (), has_valid_macro=False).mode, "REQUEST_COMPILE")
        self.assertTrue(cooling.mark_dispatched(0))
        self.assertTrue(cooling.mark_finished(FrameStamp(1, 1, 0), FrameStamp(1, 1, 0), 0.1))
        early = cooling.route(_router_view(5), (), has_valid_macro=False)
        self.assertEqual(early.rejection_reason, "cooldown")
        ready = cooling.route(_router_view(10), (), has_valid_macro=False)
        self.assertEqual(ready.mode, "REQUEST_COMPILE")
        self.assertIsNone(ready.rejection_reason)
        self.assertEqual(cooling.rejection_counts(), _counts(cooldown=1))

        spent = self._router(max_gpu_seconds_per_episode=1.0)
        self.assertEqual(spent.route(_router_view(0), (), has_valid_macro=False).mode, "REQUEST_COMPILE")
        self.assertTrue(spent.mark_dispatched(0))
        self.assertTrue(spent.mark_finished(FrameStamp(1, 1, 0), FrameStamp(1, 1, 0), 0.9))
        legacy = spent.route(_router_view(1), (), has_valid_macro=False)
        self.assertEqual(legacy.mode, "REQUEST_COMPILE")
        self.assertTrue(spent.mark_dispatched(1))
        self.assertTrue(spent.mark_finished(FrameStamp(1, 1, 1), FrameStamp(1, 1, 1), 0.0))
        reserved = spent.route(_router_view(2), (), has_valid_macro=False, estimated_next_gpu_s=0.2)
        self.assertEqual(reserved.mode, "REACTIVE")
        self.assertEqual(reserved.rejection_reason, "budget_exhausted")
        self.assertIsNone(spent.reserved_next_gpu_s)
        fitting = spent.route(_router_view(3), (), has_valid_macro=False, estimated_next_gpu_s=0.05)
        self.assertEqual(fitting.mode, "REQUEST_COMPILE")
        self.assertEqual(spent.reserved_next_gpu_s, 0.05)
        self.assertEqual(spent.rejection_counts()["budget_exhausted"], 1)

        blocked_gpu = self._router(max_gpu_seconds_per_episode=1.0)
        at_limit = blocked_gpu.route(_router_view(0), (), has_valid_macro=False, measured_gpu_seconds=1.0)
        self.assertEqual(at_limit.rejection_reason, "budget_exhausted")

        danger = self._router()
        urgent = danger.route(
            _router_view(0, hazard=TriState.TRUE), (), has_valid_macro=False, measured_gpu_seconds=100.0,
        )
        self.assertEqual(urgent.reason, "high_urgency_local_skill")
        self.assertIsNone(urgent.rejection_reason)
        self.assertEqual(danger.rejection_counts(), _counts())

        with self.assertRaisesRegex(ValueError, "estimated_next_gpu_s"):
            danger.route(_router_view(1), (), has_valid_macro=False, estimated_next_gpu_s=-0.1)
        with self.assertRaisesRegex(ValueError, "exploit_refresh_remaining"):
            danger.route(_router_view(1), (), has_valid_macro=False, exploit_refresh_remaining=-1)
        self.assertEqual(danger.rejection_counts(), _counts())


if __name__ == "__main__":
    unittest.main()
