"""Frozen mode-balanced independence proposals for torsional Metropolis sampling."""

from itertools import product

import numpy as np
from scipy.special import i0e, logsumexp

import atlas_sampler


CONFIGS = {
    f"balanced_p{int(probability * 100)}_s{width}_{weighting}": {
        "global_probability": probability, "sigma_degrees": width,
        "weighting": weighting}
    for probability, width, weighting in product((0.25, 0.5), (30, 60), ("equal", "inverse_count"))
}
CONTROLS = ("fixed", "difference", "atlas_p50_s30_b2")


class BalancedAtlas:
    def __init__(self, initial, sigma_degrees, weighting):
        states = atlas_sampler.periodic(np.asarray(initial, dtype=float))
        if states.ndim != 2 or len(states) < 2 or sigma_degrees <= 0:
            raise ValueError("Invalid initial torsions or proposal width")
        selected = atlas_sampler.select_centers(states)
        centers = []
        for center in selected:
            if not centers or np.min(np.sum(atlas_sampler.periodic(np.asarray(centers) - center) ** 2,
                                         axis=1)) > 1e-12:
                centers.append(center)
        self.centers = np.asarray(centers)
        self.dimension = states.shape[1]
        distances = np.sum(atlas_sampler.periodic(states[:, None] - self.centers[None]) ** 2, axis=-1)
        counts = np.bincount(np.argmin(distances, axis=1), minlength=len(self.centers))
        if np.any(counts == 0):
            raise ValueError("Each selected center must contain an initial state")
        if weighting == "equal":
            weights = np.ones(len(self.centers), dtype=float)
        elif weighting == "inverse_count":
            weights = 1 / counts
        else:
            raise ValueError(f"Unknown center weighting: {weighting}")
        self.weights = weights / weights.sum()
        self.log_weights = np.log(self.weights)
        self.kappa = 1 / np.deg2rad(sigma_degrees) ** 2
        self.log_normalizer = self.dimension * (
            np.log(2 * np.pi) + np.log(i0e(self.kappa)) + self.kappa)

    def log_proposal(self, destination):
        destination = np.atleast_2d(destination)
        kernels = self.kappa * np.cos(destination[:, None] - self.centers[None]).sum(axis=-1)
        return logsumexp(self.log_weights + kernels, axis=1) - self.log_normalizer

    def propose(self, source, rng):
        anchors = rng.choice(len(self.centers), size=len(source), p=self.weights)
        proposed = atlas_sampler.periodic(rng.vonmises(self.centers[anchors], self.kappa))
        return proposed, self.log_proposal(source) - self.log_proposal(proposed)


def sample(target, initial, budget, seed, method):
    if method == "fixed":
        return atlas_sampler.sample(target, initial, budget, seed,
                                    global_probability=0, difference_probability=0)
    if method == "difference":
        return atlas_sampler.sample(target, initial, budget, seed,
                                    global_probability=0, difference_probability=0.5)
    if method == "atlas_p50_s30_b2":
        return atlas_sampler.sample(target, initial, budget, seed,
                                    global_probability=0.5, sigma_degrees=30, distance_bias=2)
    if method not in CONFIGS:
        raise ValueError(f"Unknown method: {method}")
    options = CONFIGS[method]
    proposal = BalancedAtlas(initial, options["sigma_degrees"], options["weighting"])
    return atlas_sampler.sample(target, initial, budget, seed,
                                global_probability=options["global_probability"],
                                proposal_atlas=proposal)
