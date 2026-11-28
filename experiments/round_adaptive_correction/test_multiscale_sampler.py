"""Density and reversibility checks for the two-width atlas proposal."""

import unittest

import numpy as np

import atlas_sampler
from multiscale_sampler import MultiScaleAtlas


class CircularTarget:
    def log_density(self, angles, indices):
        return 2 * np.cos(angles).sum(axis=1)


class MultiScaleTests(unittest.TestCase):
    def test_density_normalization_and_hastings_ratio(self):
        initial = np.array([[-2.8], [-2.7], [-2.6], [-2.5], [0.2], [2.6]])
        proposal = MultiScaleAtlas(initial, .75)
        source = np.repeat(initial[:1], 16384, axis=0)
        grid = np.linspace(-np.pi, np.pi, len(source), endpoint=False)[:, None]
        integral = np.exp(proposal.log_proposal(source, grid)).mean() * 2 * np.pi
        self.assertAlmostEqual(integral, 1, places=5)
        current = initial[:3]
        proposed, ratio = proposal.propose(current, np.random.default_rng(8))
        np.testing.assert_allclose(
            ratio, proposal.log_proposal(proposed, current)
            - proposal.log_proposal(current, proposed))
        log_pi_x = CircularTarget().log_density(current, np.arange(3))
        log_pi_y = CircularTarget().log_density(proposed, np.arange(3))
        forward = proposal.log_proposal(current, proposed)
        reverse = proposal.log_proposal(proposed, current)
        np.testing.assert_allclose(
            log_pi_x + forward + np.minimum(0, log_pi_y - log_pi_x + ratio),
            log_pi_y + reverse + np.minimum(0, log_pi_x - log_pi_y - ratio))

    def test_equal_budget_and_reproducibility(self):
        initial = np.random.default_rng(4).uniform(-np.pi, np.pi, (32, 4))
        first = atlas_sampler.sample(CircularTarget(), initial, 20, 7,
                                     proposal_atlas=MultiScaleAtlas(initial, .5))
        again = atlas_sampler.sample(CircularTarget(), initial, 20, 7,
                                     proposal_atlas=MultiScaleAtlas(initial, .5))
        self.assertEqual(first[1], 672)
        self.assertEqual(sum(first[2]["attempted"].values()), 640)
        np.testing.assert_array_equal(first[0], again[0])


if __name__ == "__main__":
    unittest.main()
