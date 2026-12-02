"""Fast deterministic tests for CHIMERA v3.1's pure-Python components."""
import unittest

from src.dynamics_identifier import DynamicsIdentifier, DynamicsRegime, ProbeSample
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


class GameForgeCatalogTests(unittest.TestCase):
    def test_twenty_unique_seed_profiles_and_family_coverage(self):
        validate_catalog()
        self.assertEqual(len(SEEDS), 20)
        self.assertGreaterEqual(len({s.family for s in SEEDS}), 10)

    def test_holdout_groups_are_present(self):
        self.assertTrue(all(s.ood_holdout_group for s in SEEDS))


if __name__ == "__main__":
    unittest.main()
