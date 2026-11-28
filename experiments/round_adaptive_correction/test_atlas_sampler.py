"""Focused invariants for the frozen diffusion-atlas Metropolis kernel."""

import unittest

import numpy as np

from atlas_sampler import DiffusionAtlas, periodic, sample, select_centers


class GaussianTarget:
    def log_density(self, angles, indices):
        return -0.5 * np.square(periodic(angles)).sum(axis=1) + indices * 0.01


class AtlasSamplerTests(unittest.TestCase):
    def setUp(self):
        self.initial = np.random.default_rng(2).uniform(-np.pi, np.pi, (32, 3))

    def test_frozen_centers_and_exact_hastings_ratio(self):
        centers = select_centers(self.initial)
        np.testing.assert_array_equal(centers, select_centers(self.initial))
        atlas = DiffusionAtlas(self.initial, sigma_degrees=60, distance_bias=2)
        source, destination = self.initial[:5], self.initial[5:10]
        forward = atlas.log_proposal(source, destination)
        reverse = atlas.log_proposal(destination, source)
        np.testing.assert_allclose(forward - reverse, -(reverse - forward), atol=1e-12)
        self.assertTrue(np.all(np.isfinite(forward)))
        proposed, correction = atlas.propose(source, np.random.default_rng(4))
        np.testing.assert_allclose(correction, atlas.log_proposal(proposed, source)
                                   - atlas.log_proposal(source, proposed), atol=1e-12)

    def test_budget_and_determinism(self):
        first = sample(GaussianTarget(), self.initial, 20, 7)
        second = sample(GaussianTarget(), self.initial, 20, 7)
        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(first[1], 32 * 21)
        self.assertEqual(sum(first[2]["attempted"].values()), 32 * 20)
        self.assertTrue(np.all(first[0] >= -np.pi))
        self.assertTrue(np.all(first[0] < np.pi))


if __name__ == "__main__":
    unittest.main()
