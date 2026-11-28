"""Normalization, Hastings correction, and budget invariants for balanced proposals."""

import unittest

import numpy as np

from mode_balance_sampler import BalancedAtlas, sample


class CircularTarget:
    def log_density(self, angles, indices):
        return 2 * np.cos(angles).sum(axis=1)


class BalancedProposalTests(unittest.TestCase):
    def test_normalized_independence_density_and_hastings_ratio(self):
        initial = np.array([[-2.8], [-2.7], [-2.6], [-2.5], [0.2], [2.6]])
        atlas = BalancedAtlas(initial, 60, "inverse_count")
        grid = np.linspace(-np.pi, np.pi, 8192, endpoint=False)[:, None]
        integral = np.exp(atlas.log_proposal(grid)).mean() * 2 * np.pi
        self.assertAlmostEqual(integral, 1, places=5)
        self.assertAlmostEqual(atlas.weights.sum(), 1)
        source = initial[:3]
        proposed, ratio = atlas.propose(source, np.random.default_rng(8))
        np.testing.assert_allclose(ratio, atlas.log_proposal(source) - atlas.log_proposal(proposed))
        density = CircularTarget()
        log_pi_x = density.log_density(source, np.arange(3))
        log_pi_y = density.log_density(proposed, np.arange(3))
        forward = atlas.log_proposal(proposed)
        reverse = atlas.log_proposal(source)
        np.testing.assert_allclose(log_pi_x + forward + np.minimum(0, log_pi_y - log_pi_x + ratio),
                                   log_pi_y + reverse + np.minimum(0, log_pi_x - log_pi_y - ratio))

    def test_duplicate_centers_and_equal_evaluation_budget(self):
        duplicated = np.array([[0.0], [0.0], [1.0], [1.0]])
        self.assertEqual(len(BalancedAtlas(duplicated, 30, "inverse_count").centers), 2)
        initial = np.random.default_rng(4).uniform(-np.pi, np.pi, (32, 3))
        for method in ("fixed", "difference", "atlas_p50_s30_b2",
                       "balanced_p25_s30_equal", "balanced_p50_s60_inverse_count"):
            first = sample(CircularTarget(), initial, 20, 7, method)
            again = sample(CircularTarget(), initial, 20, 7, method)
            self.assertEqual(first[1], 32 * 21)
            self.assertEqual(sum(first[2]["attempted"].values()), 32 * 20)
            np.testing.assert_array_equal(first[0], again[0])


if __name__ == "__main__":
    unittest.main()
