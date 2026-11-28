"""Frozen two-width atlas proposal with an exact mixture Hastings ratio."""

import numpy as np
from scipy.special import i0e, logsumexp

import atlas_sampler


class MultiScaleAtlas(atlas_sampler.DiffusionAtlas):
    def __init__(self, initial, narrow_probability):
        if not 0 < narrow_probability < 1:
            raise ValueError("Expected a nondegenerate mixture")
        super().__init__(initial, sigma_degrees=30, distance_bias=2)
        widths = np.deg2rad(np.array((15, 30), dtype=float))
        self.kappas = 1 / widths ** 2
        self.scale_weights = np.array((narrow_probability, 1 - narrow_probability))
        self.log_scale_weights = np.log(self.scale_weights)
        self.log_normalizers = self.dimension * (
            np.log(2 * np.pi) + np.log(i0e(self.kappas)) + self.kappas)

    def log_proposal(self, source, destination):
        source = np.atleast_2d(source)
        destination = np.atleast_2d(destination)
        cosine = np.cos(destination[:, None] - self.centers[None]).sum(axis=-1)
        components = (self.log_weights(source)[:, :, None]
                      + self.log_scale_weights[None, None, :]
                      + cosine[:, :, None] * self.kappas[None, None, :]
                      - self.log_normalizers[None, None, :])
        return logsumexp(components, axis=(1, 2))

    def propose(self, source, rng):
        weights = np.exp(self.log_weights(source))
        anchors = (rng.random(len(source))[:, None] > np.cumsum(weights, axis=1)).sum(axis=1)
        anchors = np.minimum(anchors, len(self.centers) - 1)
        scales = rng.choice(2, size=len(source), p=self.scale_weights)
        proposed = atlas_sampler.periodic(
            rng.vonmises(self.centers[anchors], self.kappas[scales, None]))
        correction = self.log_proposal(proposed, source) - self.log_proposal(source, proposed)
        return proposed, correction
