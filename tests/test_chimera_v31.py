"""Fast deterministic tests for CHIMERA v3.1's pure-Python components."""
import unittest

from src.dynamics_identifier import DynamicsIdentifier, DynamicsRegime, ProbeSample
from src.game_lifecycle import GameLifecycle, LifecycleState
from src.game_forge.seed_catalog import SEEDS, validate_catalog


class DynamicsIdentifierTests(unittest.TestCase):
    def test_requires_aligned_samples(self):
        model = DynamicsIdentifier(min_samples=3)
        for _ in range(4):
            estimate = model.add(ProbeSample(0.2, displacement=(0.1, 0), valid_alignment=False))
        self.assertEqual(estimate.regime, DynamicsRegime.UNKNOWN)

    def test_instantaneous_velocity(self):
        model = DynamicsIdentifier()
        for _ in range(4):
            estimate = model.add(ProbeSample(0.2, action=(1, 0), displacement=(0.1, 0),
                                             release_displacement=(0.0, 0.0)))
        self.assertEqual(estimate.regime, DynamicsRegime.INSTANTANEOUS)

    def test_inertial_motion(self):
        model = DynamicsIdentifier()
        for _ in range(4):
            estimate = model.add(ProbeSample(0.2, action=(1, 0), displacement=(0.1, 0),
                                             release_displacement=(0.05, 0)))
        self.assertEqual(estimate.regime, DynamicsRegime.INERTIAL)

    def test_discrete_grid(self):
        model = DynamicsIdentifier()
        for _ in range(4):
            estimate = model.add(ProbeSample(0.2, action=(1, 0), displacement=(0.1, 0),
                                             inferred_grid_step=(0.1, 0)))
        self.assertEqual(estimate.regime, DynamicsRegime.DISCRETE)

    def test_pointer_response(self):
        model = DynamicsIdentifier()
        for _ in range(4):
            estimate = model.add(ProbeSample(0.2, displacement=(0.1, 0),
                                             pointer_delta=(0.1, 0)))
        self.assertEqual(estimate.regime, DynamicsRegime.POINTER)


class LifecycleTests(unittest.TestCase):
    def test_scene_cut_alone_is_not_death(self):
        lifecycle = GameLifecycle()
        event = lifecycle.update(scene_cut=True, hero_visible=False)
        self.assertFalse(event.death_suspected)
        self.assertEqual(event.state, LifecycleState.UNKNOWN)

    def test_death_screen_hero_visibility_is_not_respawn(self):
        lifecycle = GameLifecycle(confirmation_frames=2)
        lifecycle.update(death_ui=True)
        event = lifecycle.update(death_ui=True, hero_visible=True, gameplay_evidence=False)
        self.assertTrue(event.death_suspected)
        self.assertFalse(event.respawn_suspected)

    def test_requires_repeated_death_evidence_and_respawn(self):
        lifecycle = GameLifecycle(confirmation_frames=2)
        lifecycle.update(health_zero=True)
        event = lifecycle.update(health_zero=True)
        self.assertTrue(event.death_suspected)
        lifecycle.update(hero_visible=True, gameplay_evidence=True)
        event = lifecycle.update(hero_visible=True, gameplay_evidence=True)
        self.assertTrue(event.respawn_suspected)


class GameForgeCatalogTests(unittest.TestCase):
    def test_twenty_unique_seed_profiles_and_family_coverage(self):
        validate_catalog()
        self.assertEqual(len(SEEDS), 20)
        self.assertGreaterEqual(len({s.family for s in SEEDS}), 10)

    def test_holdout_groups_are_present(self):
        self.assertTrue(all(s.ood_holdout_group for s in SEEDS))


if __name__ == "__main__":
    unittest.main()
