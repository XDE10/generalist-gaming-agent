"""CPU acceptance tests for receipt-gated options and local planning."""

from dataclasses import replace
import json
from time import perf_counter_ns
import unittest

from gga.inputs import schedule
from gga.protocol import validate

from src.game_compiler.contracts import FrameStamp, FrameView, TargetHandle, TriState
from src.game_compiler.evidence import evidence_record
from src.game_compiler.option_executor import (
    EffectObservation,
    ExecutionReceipt,
    LocalDynamicsAdapter,
    LocalGridState,
    OptionExecutor,
    OptionPlanV1,
    PointerTransaction,
    TargetSelector,
    plan_local_grid_action,
    resolve_selector,
    validate_option_plan_v1,
)


VIEWPORT = (160, 120)
RELEASE = {"keys": [], "buttons": [], "duration_frames": 0}
CONTROLS = {
    "primary_action": {"key": "Space"},
    "charge_button": {"button": "right"},
    "move_right": {"key": "d"},
    "move_left": {"key": "a"},
    "jump": {"key": "w"},
    "fire": {"button": "left"},
    "pointer_select": {"button": "left"},
}
CHARGE = {
    "kind": "hold_release_charge", "control_roles": ["primary_action"],
    "duration_frames": 3, "max_duration_frames": 12, "required_effect": "charge_released",
}
JUMP = {
    "kind": "run_and_jump", "control_roles": ["move_right", "jump"],
    "duration_frames": 5, "max_duration_frames": 12, "required_effect": "jumped",
}
AIM = {
    "kind": "move_aim_fire", "control_roles": ["move_right", "fire"],
    "duration_frames": 2, "max_duration_frames": 12, "required_effect": "fired",
    "target_selector": {"role": "hazard", "relation": "nearest_to_hero"},
}


def _raw(option=CHARGE, **changes):
    return {"schema_version": "option_plan_v1", "options": [option], **changes}


def _executor(spec=CHARGE, **changes):
    plan, errors = validate_option_plan_v1(_raw(spec | changes))
    assert not errors
    assert isinstance(plan, OptionPlanV1)
    return OptionExecutor(plan.options[0])


def _target(handle, kind, x, y, **changes):
    attrs = {"w": .05, "h": .05, "conf": 1., "expires_at_frame": 500} | changes
    return TargetHandle(handle, kind, "", x, y, **attrs)


def _view(frame=100, *, targets=(), facts=None, metrics=None, inputs=None, controls=CONTROLS,
          verified_through=None, episode=1, scene=1):
    stamp = FrameStamp(episode, scene, frame)
    evidence = {"confidence": 1., "provenance": ("causal_probe",)}
    expiry = {} if verified_through is None else {"valid_until_frame": verified_through}
    bindings = {
        role: evidence_record("verified_controls", stamp, value, **evidence) | expiry
        for role, value in controls.items()
    }
    envelope = evidence_record("verified_controls", stamp, {"controls": bindings}, **evidence)
    return FrameView(
        stamp, VIEWPORT, frozenset({"keyboard", "mouse"}), targets,
        {"animation_active": TriState.FALSE, "hazard_imminent": TriState.FALSE,
         "scene_changed": TriState.FALSE} | (facts or {}),
        {"visible_resource": 4} if metrics is None else metrics,
        {"grid_frames": 1, "keys": (), "buttons": (), "program": (),
         "allowed_move_keys": ("a", "d"), "allowed_click_buttons": ("left", "right"),
         "verified_controls": envelope, "visible_costs": {"source": 3},
         "legal_target_handles": ("target",)} | (inputs or {}),
    )


def _steps(output):
    assert output.proposal is not None
    assert output.proposal.tool == "sequence"
    params = output.proposal.action_params()
    assert validate("sequence", params, *VIEWPORT) == params
    assert params["steps"][-1] == RELEASE
    return params["steps"]


def _assert_release(output, reason=None):
    assert _steps(output) == [RELEASE]
    if reason is not None:
        assert output.termination_reason == reason


def _receipt(output, **changes):
    fields = {"action_id": output.action_id, "actual_start_frame": output.planned_start_frame,
              "actual_end_frame": output.planned_end_frame} | changes
    return ExecutionReceipt(**fields)


def _effect(output, kind, frame=None, *, scene=1):
    return EffectObservation(
        output.action_id, kind, FrameStamp(1, scene, output.planned_end_frame if frame is None else frame),
    )


SOURCE = _target("source", "pickup", .25, .3)
DESTINATION = _target("target", "ui_region", .65, .55)
TARGETS = (SOURCE, DESTINATION)


def _transaction(**kwargs):
    return PointerTransaction(TargetSelector("pickup"), TargetSelector("ui_region"), **kwargs)


def _selected(transaction, issued, **changes):
    frame = issued.planned_end_frame
    view = _view(frame, **({"targets": TARGETS} | changes))
    return transaction.advance(view, _receipt(issued), _effect(issued, "selected"))


class Wave17OptionAndPointerTests(unittest.TestCase):
    def test_strict_option_plan_accepts_all_typed_options(self):
        raw = _raw(options=[CHARGE, JUMP, AIM])
        for encoded in (raw, json.dumps(raw), json.dumps(raw).encode()):
            with self.subTest(input_type=type(encoded).__name__):
                plan, errors = validate_option_plan_v1(encoded)
                assert errors == []
                assert isinstance(plan, OptionPlanV1)
                assert [option.kind for option in plan.options] == [CHARGE["kind"], JUMP["kind"], AIM["kind"]]

    def test_strict_option_plan_rejects_invalid_input(self):
        cases = {
            "unknown root field": _raw(script="press(); sleep(); release()"),
            "unknown schema": _raw(schema_version="option_plan_v2"),
            "empty plan": _raw(options=[]),
            "too many options": _raw(options=[CHARGE] * 99),
            "unknown option field": _raw(CHARGE | {"primitive": "key_down"}),
            "script primitive": _raw(CHARGE | {"kind": "execute_script"}),
            "raw key": _raw(CHARGE | {"control_roles": ["Space"]}),
            "extra control": _raw(CHARGE | {"control_roles": ["primary_action", "jump"]}),
            "boolean duration": _raw(CHARGE | {"duration_frames": True}),
            "zero duration": _raw(CHARGE | {"duration_frames": 0}),
            "unbounded hold": _raw(CHARGE | {"duration_frames": 1000}),
            "unbounded horizon": _raw(CHARGE | {"max_duration_frames": 1000}),
            "hold beyond horizon": _raw(CHARGE | {"max_duration_frames": 2}),
            "script effect": _raw(CHARGE | {"required_effect": "script_callback"}),
            "unbounded stages": _raw(CHARGE | {"stages": ["hold"] * 1000}),
            "jump missing": _raw(JUMP | {"control_roles": ["move_right", "move_left"]}),
            "raw coordinates": _raw(AIM | {"target_selector": {"role": "hazard", "x": 100, "y": 30}}),
            "unknown relation": _raw(AIM | {"target_selector": {"role": "hazard", "relation": "screen_center"}}),
            "invalid offset": _raw(AIM | {"target_selector": {
                "role": "hazard", "relation": "relative_offset", "anchor_role": "hero", "offset": [60, 30],
            }}),
            "duplicate JSON field": (
                '{"schema_version":"option_plan_v1","schema_version":"option_plan_v1","options":'
                + json.dumps([CHARGE]) + "}"
            ),
        }
        for case, raw in cases.items():
            with self.subTest(case=case):
                plan, errors = validate_option_plan_v1(raw)
                assert plan is None
                assert errors

    def test_live_primitive_must_be_verified_through_release(self):
        _assert_release(_executor().advance(_view(controls={})), "control_unverified")
        # A valid f100 observation does not authorize the f104 execution grid.
        expiring = _view(verified_through=100, inputs={"grid_frames": 4})
        _assert_release(_executor().advance(expiring), "control_unverified")
        # The press is witnessed here, but the release edge is outside the proof window.
        expiring_mid_action = _view(verified_through=102)
        _assert_release(_executor().advance(expiring_mid_action), "control_unverified")

    def test_charge_accepts_effect_only_after_observed_release(self):
        for role, field, value in [("primary_action", "keys", "Space"), ("charge_button", "buttons", "right")]:
            with self.subTest(role=role):
                executor = _executor(control_roles=[role])
                issued = executor.advance(_view())
                steps = _steps(issued)
                starts, end, _ = schedule(steps, issued.planned_start_frame, set(), set())
                assert all(step[field] == [value] for step in steps[:-1])
                assert starts[-1] == end == issued.planned_end_frame == 104
                assert sum(step["duration_frames"] for step in steps) == CHARGE["duration_frames"]

                premature = _effect(issued, "charge_released", end - 1)
                still_holding = executor.advance(_view(end - 1), effect=premature)
                assert still_holding.proposal is None
                assert still_holding.termination_reason is None
                assert still_holding.elapsed_frames == end - 1 - 100
                release_seen = executor.advance(_view(end), _receipt(issued), premature)
                assert release_seen.termination_reason is None
                result = executor.advance(_view(end + 1), effect=_effect(issued, "charge_released", end + 1))
                assert result.termination_reason == "completed"
                assert result.active_option is None

    def test_run_and_jump_combines_distinct_verified_keys_with_a_bounded_air_window(self):
        issued = _executor(JUMP).advance(_view())
        steps = _steps(issued)
        assert set(steps[0]["keys"]) == {"d", "w"}
        assert sum(step["duration_frames"] for step in steps) == JUMP["duration_frames"]
        assert all("d" in step["keys"] for step in steps[:-1])
        aliased = {**CONTROLS, "jump": {"key": "D"}}
        _assert_release(_executor(JUMP).advance(_view(controls=aliased)), "control_unverified")
        shifted = CONTROLS | {"move_right": {"key": "1"}, "jump": {"key": "!"}}
        view = _view(controls=shifted, inputs={"allowed_move_keys": ("1",)})
        _assert_release(_executor(JUMP).advance(view), "control_unverified")

    def test_move_aim_fire_uses_live_targets_in_all_four_quadrants(self):
        for x, y in [(.25, .25), (.25, .75), (.75, .25), (.75, .75)]:
            with self.subTest(x=x, y=y):
                hero = _target("actor", "hero", .5, .5)
                threat = _target("threat", "hazard", x, y)
                steps = _steps(_executor(AIM).advance(_view(targets=(hero, threat))))
                active = steps[0]
                assert active["keys"] == ["d"] and active["buttons"] == ["left"]
                assert (active["x"], active["y"]) == (round(x * VIEWPORT[0]), round(y * VIEWPORT[1]))

    def test_move_aim_fire_releases_if_movement_is_unsafe(self):
        targets = (_target("actor", "hero", .5, .5), _target("threat", "hazard", .7, .2))
        unsafe = _view(targets=targets, facts={"hazard_imminent": TriState.TRUE})
        _assert_release(_executor(AIM).advance(unsafe))

    def test_move_aim_fire_releases_when_aim_target_disappears_during_hold(self):
        hero = _target("actor", "hero", .5, .5)
        threat = _target("threat", "hazard", .7, .2)
        executor = _executor(AIM)
        issued = executor.advance(_view(targets=(hero, threat)))
        _steps(issued)
        stopped = executor.advance(_view(issued.planned_start_frame + 1, targets=(hero,)))
        _assert_release(stopped, "target_lost")

    def test_option_interrupts_emit_clean_release(self):
        for frame, kwargs, reason in [
            (102, {"paused": True}, "interrupted_pause"),
            (102, {"harmed": True}, "interrupted_harm"),
            (112, {}, "timeout"),
        ]:
            with self.subTest(reason=reason):
                executor = _executor()
                _steps(executor.advance(_view()))
                stopped = executor.advance(_view(frame), **kwargs)
                _assert_release(stopped, reason)
                assert stopped.active_option is None
                assert executor.advance(_view(frame + 1)).proposal is None

    def test_delayed_receipt_disproving_clock_aborts_even_with_a_claimed_effect(self):
        for changed in ["actual_start_frame", "actual_end_frame"]:
            with self.subTest(field=changed):
                executor = _executor()
                issued = executor.advance(_view())
                frame = issued.planned_end_frame + 3
                receipt = _receipt(issued)
                shifted = replace(receipt, **{changed: getattr(receipt, changed) + 1})
                stopped = executor.advance(_view(frame), shifted, _effect(issued, "charge_released", frame))
                _assert_release(stopped, "receipt_clock_mismatch")
                assert executor.advance(_view(frame + 1), _receipt(issued)).proposal is None

    def test_delayed_but_matching_receipt_allows_valid_later_effect(self):
        executor = _executor()
        issued = executor.advance(_view())
        frame = issued.planned_end_frame + 3
        result = executor.advance(_view(frame), _receipt(issued), _effect(issued, "charge_released", frame))
        assert result.termination_reason == "completed"

    def test_effect_seen_before_receipt_cannot_complete_until_matching_receipt(self):
        executor = _executor()
        issued = executor.advance(_view())
        release_frame = issued.planned_end_frame
        effect = _effect(issued, "charge_released", release_frame)
        unconfirmed = executor.advance(_view(release_frame), effect=effect)
        assert unconfirmed.termination_reason is None and unconfirmed.proposal is None
        unrelated = _receipt(issued, action_id=issued.action_id + 1)
        assert executor.advance(_view(release_frame + 1), unrelated).termination_reason is None
        completed = executor.advance(_view(release_frame + 2), _receipt(issued))
        assert completed.termination_reason == "completed"

    def test_selectors_use_live_semantic_roles_scores_kinds_and_relative_offsets(self):
        hero = _target("actor", "hero", .3, .4)
        near = _target("near", "entity", .35, .45)
        far = _target("far", "entity", .6, .4)
        stale = _target("stale", "entity", .3, .4, expires_at_frame=99)
        view = _view(targets=(far, stale, near, hero), inputs={
            "target_roles": {"near": "anchor", "far": "reward"},
            "score_gains": {"far": 16, "near": 3, "stale": 999},
        })
        assert resolve_selector(TargetSelector("reward"), view) == far
        assert resolve_selector(TargetSelector("entity", "nearest_to_hero"), view) == near
        assert resolve_selector(TargetSelector("entity", "highest_score_gain"), view) == far
        assert resolve_selector(TargetSelector("entity", "matching_kind", "anchor"), view) == far
        offset = TargetSelector("entity", "relative_offset", "hero", (.3, 0), .03)
        assert resolve_selector(offset, view) == far
        assert resolve_selector(replace(offset, offset=(.0, .3)), view) is TriState.UNKNOWN
        assert resolve_selector(TargetSelector("entity"), view) is TriState.UNKNOWN

    def test_pointer_rebinds_moved_destination_and_spends_at_most_once(self):
        for mode in ["apply", "drag"]:
            with self.subTest(mode=mode):
                transaction = _transaction(mode=mode)
                select = transaction.advance(_view(targets=TARGETS))
                choose = _steps(select)[0]
                assert (choose["x"], choose["y"]) == (40, 36)
                moved_source = replace(SOURCE, cx=.28, cy=.35)
                moved = replace(DESTINATION, cx=.70, cy=.58)
                live = (moved_source, moved)
                apply = _selected(transaction, select, targets=live)
                steps = _steps(apply)
                active = steps[:-1]
                aimed = [(step["x"], step["y"]) for step in active if "x" in step]
                assert aimed[-1] == (112, 70)
                if mode == "drag":
                    assert aimed == [(45, 42), (112, 70)]
                    assert [step["buttons"] for step in active] == [["left"], ["left"]]
                    starts, end, _ = schedule(steps, apply.planned_start_frame, set(), set())
                    assert starts == [apply.planned_start_frame + offset for offset in range(3)]
                    assert end == apply.planned_end_frame
                commit_view = _view(apply.planned_end_frame, targets=live)
                waiting = transaction.advance(commit_view, _receipt(select), _effect(select, "selected"))
                assert waiting.proposal is None
                committed = _receipt(apply, committed=True)
                result = transaction.advance(commit_view, committed, _effect(apply, "committed"))
                assert transaction.spent
                assert result.termination_reason == "completed"
                repeated = transaction.advance(commit_view, committed, _effect(apply, "committed"))
                assert repeated.proposal is None

    def test_pointer_lost_moved_or_cross_epoch_target_cannot_commit(self):
        for targets, changes, reason in [
            ((SOURCE,), {}, "target_lost"),
            ((SOURCE, replace(DESTINATION, visible=False)), {}, "target_lost"),
            ((SOURCE, replace(DESTINATION, handle_id="replacement")), {}, "target_lost"),
            ((SOURCE, replace(DESTINATION, cx=.98)), {}, "target_lost"),
            ((replace(SOURCE, cx=.60), DESTINATION), {}, "target_lost"),
            (TARGETS, {"scene": 2}, "scene_changed"),
            (TARGETS, {"episode": 2}, "scene_changed"),
        ]:
            with self.subTest(targets=targets, epochs=changes):
                transaction = _transaction()
                select = transaction.advance(_view(targets=TARGETS))
                _steps(select)
                _assert_release(_selected(transaction, select, targets=targets, **changes), reason)
                assert not transaction.spent

    def test_pointer_rejects_missing_unknown_or_insufficient_affordability(self):
        for metrics, inputs in [
            ({"visible_resource": 2}, {}),
            ({"visible_resource": TriState.UNKNOWN}, {}),
            ({}, {}),
            ({"visible_resource": 4}, {"visible_costs": {}}),
            ({"visible_resource": 4}, {"visible_costs": {"source": TriState.UNKNOWN}}),
        ]:
            with self.subTest(metrics=metrics, inputs=inputs):
                transaction = _transaction()
                _assert_release(transaction.advance(_view(targets=TARGETS, metrics=metrics, inputs=inputs)),
                                "resource_insufficient")
                assert not transaction.spent

    def test_pointer_rechecks_affordability_and_legality_at_commit(self):
        transaction = _transaction()
        select = transaction.advance(_view(targets=TARGETS))
        _steps(select)
        no_resources = _selected(transaction, select, metrics={"visible_resource": 1})
        _assert_release(no_resources, "resource_insufficient")

        transaction = _transaction()
        select = transaction.advance(_view(targets=TARGETS))
        _steps(select)
        _assert_release(_selected(transaction, select, inputs={"legal_target_handles": ()}))
        assert not transaction.spent

    def test_pointer_explicitly_unknown_resource_fact_overrides_numeric_metric(self):
        view = _view(targets=TARGETS, metrics={"visible_resource": 10},
                     facts={"visible_resource": TriState.UNKNOWN})
        transaction = _transaction()
        _assert_release(transaction.advance(view), "resource_insufficient")
        assert not transaction.spent

    def test_pointer_waits_for_selected_effect_and_expires_without_issuing_apply(self):
        transaction = _transaction(max_duration_frames=8)
        select = transaction.advance(_view(targets=TARGETS))
        _steps(select)
        frame = select.planned_end_frame
        waiting = transaction.advance(_view(frame, targets=TARGETS), _receipt(select))
        assert waiting.proposal is None and waiting.termination_reason is None
        _assert_release(transaction.advance(_view(108, targets=TARGETS)), "timeout")

    def test_pointer_selection_clock_mismatch_blocks_commit(self):
        transaction = _transaction()
        select = transaction.advance(_view(targets=TARGETS))
        frame = select.planned_end_frame + 2
        receipt = _receipt(select, actual_start_frame=select.planned_start_frame + 1)
        stopped = transaction.advance(_view(frame, targets=TARGETS), receipt, _effect(select, "selected", frame))
        _assert_release(stopped, "receipt_clock_mismatch")
        assert not transaction.spent

    def test_pointer_records_late_spend_after_timeout_without_reissuing_apply(self):
        transaction = _transaction(max_duration_frames=8)
        select = transaction.advance(_view(targets=TARGETS))
        apply = _selected(transaction, select)
        assert len(_steps(apply)) > 1
        _assert_release(transaction.advance(_view(108, targets=TARGETS)), "timeout")
        committed = _receipt(apply, committed=True)
        result = transaction.advance(_view(109, targets=TARGETS), committed, _effect(apply, "committed"))
        assert result.proposal is None and result.termination_reason == "timeout"
        assert transaction.spent

    def test_box_push_rejects_non_goal_corner_under_two_milliseconds(self):
        # The initial right push is legal geometrically and lands in a dead corner.
        # Changing only the goal makes exactly the same push a valid winning move.
        state = LocalGridState((0, 0), frozenset({(0, 0), (1, 0), (2, 0), (0, 1)}),
                               frozenset({(1, 0)}), frozenset({(0, 1)}))
        durations = []
        for _ in range(7):
            before = perf_counter_ns()
            assert plan_local_grid_action(state) is None
            durations.append(perf_counter_ns() - before)
        assert sorted(durations)[3] < 2_000_000
        assert plan_local_grid_action(replace(state, goals=frozenset({(2, 0)}))) == "right"

    def test_uniform_scroll_preserves_positions_posteriors_and_local_grid_choice(self):
        anchor = TargetSelector("region")
        results = []
        for shift_x, shift_y in [(0., 0.), (.125, -.125)]:
            def observation(frame, hero_x):
                targets = (
                    _target("actor", "hero", hero_x + shift_x, .5 + shift_y),
                    _target("anchor", "region", .25 + shift_x, .5 + shift_y),
                    _target("threat", "hazard", .5 + shift_x, .625 + shift_y),
                )
                return _view(frame, targets=targets)

            adapter = LocalDynamicsAdapter(ttl_frames=4)
            first = adapter.observe(observation(100, .375), anchor=anchor)
            assert first.posterior == {}
            receipt = ExecutionReceipt(1, 100, 101)
            observed = adapter.observe(observation(101, .5), anchor=anchor, receipt=receipt, motion="step")
            self.assertAlmostEqual(observed.posterior["step_size"].estimate, .125)
            assert observed.posterior["step_size"].age_frames == 0
            assert adapter.observe(observation(103, .5), anchor=anchor).posterior["step_size"].age_frames == 2
            assert adapter.observe(observation(106, .5), anchor=anchor).posterior == {}
            results.append(observed)
        assert results[0].offsets == results[1].offsets
        assert results[0].posterior == results[1].posterior

        actions = []
        for x, y in [(0, 0), (17, -26)]:
            floor = frozenset((x + dx, y + dy) for dx in range(4) for dy in range(3))
            state = LocalGridState((x, y + 1), floor, frozenset({(x + 1, y + 1)}),
                                   frozenset({(x + 3, y + 1)}))
            actions.append(plan_local_grid_action(state))
        assert actions == ["right", "right"]

    def test_only_receipt_aligned_relative_motion_updates_posterior(self):
        anchor = TargetSelector("region")
        adapter = LocalDynamicsAdapter()

        def observation(frame, hero_x, shift):
            return _view(frame, targets=(
                _target("actor", "hero", hero_x + shift, .5 + shift),
                _target("anchor", "region", .25 + shift, .5 + shift),
            ))

        adapter.observe(observation(100, .375, 0), anchor=anchor)
        same_relative = adapter.observe(observation(101, .375, .125), anchor=anchor,
                                        receipt=ExecutionReceipt(1, 100, 101), motion="step")
        assert same_relative.posterior == {}
        shifted_receipt = adapter.observe(observation(102, .5, 0), anchor=anchor,
                                          receipt=ExecutionReceipt(2, 100, 102), motion="step")
        assert shifted_receipt.posterior == {}

    def test_gravity_and_drag_need_two_matching_receipt_aligned_intervals(self):
        anchor = TargetSelector("region")
        for motion, parameter, points, expected in [
            ("airborne", "gravity", ((.5, .6), (.5, .5), (.5, .45)), .05),
            ("coast", "drag", ((.5, .5), (.6, .5), (.65, .5)), .5),
        ]:
            with self.subTest(parameter=parameter):
                adapter = LocalDynamicsAdapter(ttl_frames=4)
                for index, ((x, y), scroll) in enumerate(zip(points, (0, -.1, .1))):
                    frame = 100 + index
                    view = _view(frame, targets=(
                        _target("actor", "hero", x + scroll, y + scroll),
                        _target("anchor", "region", .25 + scroll, .5 + scroll),
                    ))
                    receipt = ExecutionReceipt(index, frame - 1, frame) if index else None
                    observed = adapter.observe(view, anchor=anchor, receipt=receipt, motion=motion)
                    if index < 2:
                        assert parameter not in observed.posterior
                summary = observed.posterior[parameter]
                self.assertAlmostEqual(summary.estimate, expected)
                assert summary.sample_count == 1 and summary.age_frames == 0
                aged = adapter.observe(replace(view, stamp=FrameStamp(1, 1, 106)), anchor=anchor)
                assert parameter not in aged.posterior
