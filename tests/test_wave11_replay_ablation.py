"""CPU regressions for delayed, scene-bound Wave 11 ablation replay."""

from __future__ import annotations

import unittest
from dataclasses import asdict, replace

from src.game_compiler.policy_engine import SCHEMA_VERSION, PolicyRule, PolicySpec
from src.game_compiler.replay_ablation import (
    AblationRun,
    ReplayRecord,
    ReplaySpecStore,
    RoleBinding,
    RoleBoundPolicySpec,
    evaluate_four_arm_ablation,
    permute_roles_within_affordance,
)


ARMS = ("A0_rule", "A1_heuristic_cpg", "A2_vlm_cpg", "A3_role_permuted")


def policy_spec() -> PolicySpec:
    return PolicySpec(
        schema_version=SCHEMA_VERSION,
        ttl_frames=120,
        model_class="kinematic",
        weights={"survive": 1.0, "reward": 0.8, "progress": 0.5, "explore": 0.3},
        rules=(PolicyRule("evade", "hazard_imminent", "eq", True, "evade_max_ttc"),),
        params={
            "ttc_horizon_frames": 8,
            "dodge_margin_px": 16.0,
            "bfs_horizon": 8,
            "bfs_budget_us": 2000,
            "roi_min_samples": 2,
            "stall_frames": 120,
        },
    )


def paired_runs(
    game_id: str,
    family: str,
    scores: tuple[float, float, float, float],
    *,
    seeds: tuple[int, ...] = (1, 8),
    gameovers: tuple[int, int, int, int] = (2, 1, 0, 1),
) -> list[AblationRun]:
    return [
        AblationRun(
            arm=arm,
            game_id=game_id,
            family=family,
            seed=seed,
            normalized_score=score,
            raw_score=float(100 - 10 * index + seed),
            gameover_count=gameovers[index],
            replay_hit_rate=1.0,
        )
        for seed in seeds
        for index, (arm, score) in enumerate(zip(ARMS, scores, strict=True))
    ]


def strong_signal() -> list[AblationRun]:
    return [
        *paired_runs("game-1", "family-a", (0.10, 0.15, 0.25, 0.16)),
        *paired_runs("game-2", "family-a", (0.10, 0.17, 0.26, 0.19)),
        *paired_runs("game-3", "family-b", (0.12, 0.18, 0.26, 0.20)),
        *paired_runs("game-4", "family-c", (0.11, 0.20, 0.27, 0.22)),
    ]


class ReplaySpecStoreTests(unittest.TestCase):
    def test_keys_bind_game_and_scene_and_deliver_only_at_recorded_delay(self):
        policy = policy_spec()
        record = ReplayRecord("game-1", "scene-a", "fingerprint-a", policy, 50.01)
        store = ReplaySpecStore([record])

        self.assertIsNone(store.issue("game-1", "scene-b", "fingerprint-a", issued_frame=7))
        self.assertIsNone(store.issue("game-2", "scene-a", "fingerprint-a", issued_frame=7))
        self.assertEqual(store.issue("game-1", "scene-a", "fingerprint-a", issued_frame=8), 10)
        self.assertEqual(store.deliver("game-1", "scene-a", frame=8), ())
        self.assertEqual(store.deliver("game-1", "scene-a", frame=9), ())
        (delivery,) = store.deliver("game-1", "scene-a", frame=10)
        self.assertIs(delivery.record, record)
        self.assertEqual(delivery.issued_frame, 8)
        self.assertEqual(delivery.deliver_at_frame, 10)
        self.assertTrue(delivery.exact)
        self.assertEqual(store.deliver("game-1", "scene-a", frame=11), ())

        stats = store.stats()
        self.assertEqual(stats["exact_hits"], 1)
        self.assertEqual(stats["fallback_hits"], 0)
        self.assertEqual(stats["miss_count"], 2)
        self.assertAlmostEqual(stats["replay_hit_rate"], 1 / 3)
        self.assertFalse(stats["valid"])
        self.assertEqual(stats["reason"], "replay_hit_rate_below_80pct")

    def test_scene_change_discards_pending_delivery_even_after_return(self):
        record = ReplayRecord("game-1", "scene-a", 7, policy_spec(), 100.0)
        store = ReplaySpecStore([record])

        self.assertEqual(store.issue("game-1", "scene-a", 7, issued_frame=40), 42)
        self.assertEqual(store.deliver("game-1", "scene-b", frame=41), ())
        self.assertEqual(store.deliver("game-1", "scene-a", frame=42), ())

    def test_fallback_requires_unique_nearest_fingerprint_in_same_scene(self):
        policy = policy_spec()
        nearest = ReplayRecord("game-1", "scene-a", 0b0000, policy, 50.0)
        other = ReplayRecord("game-1", "scene-a", 0b0110, policy, 100.0)
        elsewhere = ReplayRecord("game-1", "scene-b", 0b0001, policy, 150.0)
        store = ReplaySpecStore([nearest, other, elsewhere], max_fingerprint_distance=1)

        self.assertEqual(store.issue("game-1", "scene-a", 0b0001, issued_frame=30), 31)
        (delivery,) = store.deliver("game-1", "scene-a", frame=31)
        self.assertIs(delivery.record, nearest)
        self.assertFalse(delivery.exact)

        self.assertEqual(store.issue("game-1", "scene-a", 0b0110, issued_frame=31), 33)
        (delivery,) = store.deliver("game-1", "scene-a", frame=33)
        self.assertIs(delivery.record, other)
        self.assertTrue(delivery.exact)

        self.assertIsNone(store.issue("game-1", "scene-a", 0b0010, issued_frame=33))
        self.assertIsNone(store.issue("game-1", "scene-a", 0b1111, issued_frame=33))
        self.assertIsNone(store.issue("game-2", "scene-a", 0b0001, issued_frame=33))
        stats = store.stats()
        self.assertEqual(stats["exact_hits"], 1)
        self.assertEqual(stats["fallback_hits"], 1)
        self.assertEqual(stats["miss_count"], 3)
        self.assertAlmostEqual(stats["replay_hit_rate"], 0.4)

    def test_replay_coverage_accepts_exactly_eighty_percent(self):
        record = ReplayRecord("game-1", "scene-a", "fingerprint-a", policy_spec(), 1.0)
        store = ReplaySpecStore([record])
        for frame in range(4):
            self.assertEqual(store.issue("game-1", "scene-a", "fingerprint-a", issued_frame=frame), frame + 1)
        self.assertIsNone(store.issue("game-1", "scene-a", "missing", issued_frame=4))
        self.assertEqual(store.stats()["replay_hit_rate"], 0.8)
        self.assertTrue(store.stats()["valid"])

    def test_vlm_and_permuted_arms_share_recordings_and_delivery_frames(self):
        policy = policy_spec()
        original = RoleBoundPolicySpec(policy, {
            "entity-a": RoleBinding("hero", "moving_entity"),
            "entity-b": RoleBinding("hazard", "moving_entity"),
            "control": RoleBinding("confirm", "static_button"),
        })
        record = ReplayRecord("game-1", "scene-a", "fingerprint-a", original, 110.0)
        vlm = ReplaySpecStore([record])
        permuted = ReplaySpecStore([record], role_permutation_seed=17)

        for store in (vlm, permuted):
            self.assertEqual(store.issue(*record.key, issued_frame=9), 12)
            self.assertEqual(store.deliver("game-1", "scene-a", frame=11), ())
        (vlm_delivery,) = vlm.deliver("game-1", "scene-a", frame=12)
        (permuted_delivery,) = permuted.deliver("game-1", "scene-a", frame=12)

        self.assertIs(vlm_delivery.record, record)
        self.assertIs(record.spec, original)
        self.assertEqual(original.role_bindings["entity-a"].role, "hero")
        expected = permute_roles_within_affordance(original, seed=17)
        self.assertEqual(permuted_delivery.record, replace(record, spec=expected))
        self.assertIs(permuted_delivery.record.spec.policy_spec, policy)
        self.assertEqual(permuted_delivery.record.spec.role_bindings["entity-a"].role, "hazard")
        self.assertEqual(vlm.stats(), permuted.stats())


class RolePermutationTests(unittest.TestCase):
    def test_deterministic_derangement_preserves_policy_and_affordance(self):
        policy = policy_spec()
        bindings = {
            "player": RoleBinding("hero", "moving_entity"),
            "pickup-a": RoleBinding("reward", "moving_entity"),
            "pickup-b": RoleBinding("reward", "moving_entity"),
            "projectile": RoleBinding("hazard", "moving_entity"),
            "scenery": RoleBinding("neutral", "moving_entity"),
            "confirm-button": RoleBinding("confirm", "static_button"),
            "cancel-button": RoleBinding("cancel", "static_button"),
            "decoration": RoleBinding("label", "static_text"),
        }
        original = RoleBoundPolicySpec(policy, bindings)
        snapshot = original.role_bindings.copy()
        permuted = permute_roles_within_affordance(original, seed=17)

        reversed_input = RoleBoundPolicySpec(policy, dict(reversed(tuple(bindings.items()))))
        self.assertEqual(permuted, permute_roles_within_affordance(original, seed=17))
        self.assertEqual(permuted, permute_roles_within_affordance(reversed_input, seed=17))
        self.assertIs(permuted.policy_spec, policy)
        self.assertIs(permuted.policy_spec.rules[0], policy.rules[0])
        self.assertEqual(original.role_bindings, snapshot)
        self.assertEqual(set(permuted.role_bindings), set(snapshot))

        roles_by_class = {
            "moving_entity": {"hero", "reward", "hazard", "neutral"},
            "static_button": {"confirm", "cancel"},
            "static_text": {"label"},
        }
        for entity, before in snapshot.items():
            with self.subTest(entity=entity):
                after = permuted.role_bindings[entity]
                self.assertEqual(after.affordance_class, before.affordance_class)
                self.assertIn(after.role, roles_by_class[before.affordance_class])
                if len(roles_by_class[before.affordance_class]) > 1:
                    self.assertNotEqual(after.role, before.role)
                else:
                    self.assertEqual(after, before)
        self.assertEqual(permuted.role_bindings["pickup-a"], permuted.role_bindings["pickup-b"])
        for affordance, expected in roles_by_class.items():
            self.assertEqual({
                binding.role for binding in permuted.role_bindings.values()
                if binding.affordance_class == affordance
            }, expected)


class FourArmEvaluationTests(unittest.TestCase):
    def test_strong_signal_passes_both_semantic_gates(self):
        result = evaluate_four_arm_ablation(map(asdict, strong_signal()), seed=11)

        self.assertTrue(result["valid"])
        self.assertTrue(result["promote_vlm_online"])
        self.assertEqual(result["rejection_reasons"], [])
        self.assertFalse(result["floor_effect_warning"])
        comparisons = result["comparisons"]
        self.assertEqual(set(comparisons), {"A1_vs_A0", "A2_vs_A1", "A2_vs_A3"})
        self.assertAlmostEqual(comparisons["A1_vs_A0"]["mean"], 0.0675)
        self.assertAlmostEqual(comparisons["A2_vs_A1"]["mean"], 0.085)
        self.assertAlmostEqual(comparisons["A2_vs_A3"]["mean"], 0.0675)
        for name in ("A2_vs_A1", "A2_vs_A3"):
            comparison = comparisons[name]
            self.assertGreater(comparison["ci_low"], 0)
            self.assertGreaterEqual(comparison["ci_high"], comparison["ci_low"])
            self.assertEqual((comparison["win"], comparison["tie"], comparison["loss"]), (4, 0, 0))
            self.assertEqual(comparison["gameover_delta"], -1.0)
        self.assertAlmostEqual(comparisons["A2_vs_A3"]["worst_10_percent"], 0.05)

    def test_sham_signal_rejects_semantic_gain(self):
        rows = [
            *paired_runs("game-1", "family-a", (0.10, 0.15, 0.26, 0.26)),
            *paired_runs("game-2", "family-b", (0.12, 0.17, 0.25, 0.25)),
        ]
        result = evaluate_four_arm_ablation(rows, n_boot=500, seed=1)

        self.assertTrue(result["valid"])
        self.assertFalse(result["promote_vlm_online"])
        self.assertGreater(result["comparisons"]["A2_vs_A1"]["ci_low"], 0.0)
        self.assertEqual(result["comparisons"]["A2_vs_A3"]["mean"], 0.0)
        self.assertIn("A2_vs_A3_mean_below_0.02", result["rejection_reasons"])
        self.assertIn("A2_vs_A3_ci_low_not_positive", result["rejection_reasons"])

    def test_mean_gate_includes_exact_threshold(self):
        rows = paired_runs("game-1", "family-a", (0.10, 0.28, 0.30, 0.28))
        result = evaluate_four_arm_ablation(rows, n_boot=50)

        self.assertTrue(result["promote_vlm_online"])
        for name in ("A2_vs_A1", "A2_vs_A3"):
            self.assertEqual(result["comparisons"][name]["mean"], 0.02)

        below_threshold = paired_runs("game-1", "family-a", (0.10, 0.28, 0.2999, 0.28))
        result = evaluate_four_arm_ablation(below_threshold, n_boot=50)
        self.assertFalse(result["promote_vlm_online"])
        self.assertCountEqual(result["rejection_reasons"], (
            "A2_vs_A1_mean_below_0.02",
            "A2_vs_A3_mean_below_0.02",
        ))

    def test_low_replay_coverage_invalidates_without_filtering_paired_runs(self):
        rows = strong_signal()
        rows[3] = replace(rows[3], replay_hit_rate=0.79)
        result = evaluate_four_arm_ablation(rows, n_boot=500)

        self.assertFalse(result["valid"])
        self.assertEqual(result["reason"], "replay_hit_rate_below_80pct")
        self.assertAlmostEqual(result["replay_hit_rate"], 0.79)
        self.assertFalse(result["promote_vlm_online"])
        self.assertIn("replay_hit_rate_below_80pct", result["rejection_reasons"])
        self.assertEqual(result["comparisons"]["A2_vs_A3"]["win"], 4)
        self.assertAlmostEqual(result["comparisons"]["A2_vs_A3"]["mean"], 0.0675)

        rows[3] = replace(rows[3], replay_hit_rate=0.8)
        self.assertTrue(evaluate_four_arm_ablation(rows, n_boot=500)["promote_vlm_online"])

    def test_missing_seed_in_one_arm_invalidates_pairing(self):
        rows = strong_signal()
        result = evaluate_four_arm_ablation(rows[:-1], n_boot=500)

        self.assertFalse(result["valid"])
        self.assertEqual(result["reason"], "incomplete_pairing")
        self.assertFalse(result["promote_vlm_online"])

    def test_floor_effect_requires_more_than_half_of_games_tied(self):
        tied = (0.10, 0.20, 0.20, 0.20)
        win = (0.10, 0.20, 0.30, 0.20)
        for tied_games, expected in ((2, False), (3, True)):
            with self.subTest(tied_games=tied_games):
                rows = [
                    row
                    for index in range(4)
                    for row in paired_runs(str(index), str(index // 2), tied if index < tied_games else win)
                ]
                result = evaluate_four_arm_ablation(rows, n_boot=500)
                comparison = result["comparisons"]["A2_vs_A3"]
                self.assertEqual(
                    (comparison["win"], comparison["tie"], comparison["loss"]),
                    (4 - tied_games, tied_games, 0),
                )
                self.assertEqual(comparison["tie_rate"], tied_games / 4)
                self.assertIs(comparison["floor_effect_warning"], expected)
                self.assertIs(result["floor_effect_warning"], expected)

    def test_family_bootstrap_is_reproducible_and_keeps_family_members_together(self):
        rows = [
            *paired_runs("game-1", "family-a", (0.10, 0.20, 0.32, 0.20), seeds=(1, 2, 3, 4, 5)),
            *paired_runs("game-2", "family-a", (0.10, 0.20, 0.32, 0.20), seeds=(1,)),
            *paired_runs("game-3", "family-a", (0.10, 0.20, 0.32, 0.20), seeds=(1, 2)),
            *paired_runs("game-4", "family-b", (0.10, 0.20, 0.16, 0.20), seeds=(1,)),
        ]
        result = evaluate_four_arm_ablation(rows, seed=29)
        self.assertEqual(result, evaluate_four_arm_ablation(rows, seed=29))
        self.assertEqual(result, evaluate_four_arm_ablation(reversed(rows), seed=29))

        comparison = result["comparisons"]["A2_vs_A1"]
        self.assertAlmostEqual(comparison["mean"], 0.08)
        self.assertAlmostEqual(comparison["ci_low"], -0.04)
        self.assertAlmostEqual(comparison["ci_high"], 0.12)
        self.assertAlmostEqual(comparison["worst_10_percent"], -0.04)
        self.assertEqual((comparison["win"], comparison["tie"], comparison["loss"]), (3, 0, 1))
        self.assertFalse(result["promote_vlm_online"])
        self.assertCountEqual(result["rejection_reasons"], (
            "A2_vs_A1_ci_low_not_positive",
            "A2_vs_A3_ci_low_not_positive",
        ))

        single_family = [replace(row, family="family-a") for row in rows]
        comparison = evaluate_four_arm_ablation(single_family, seed=29)["comparisons"]["A2_vs_A1"]
        self.assertAlmostEqual(comparison["ci_low"], 0.08)
        self.assertAlmostEqual(comparison["ci_high"], 0.08)


if __name__ == "__main__":
    unittest.main()
