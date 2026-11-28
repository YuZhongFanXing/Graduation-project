"""Diffusion-seeded, mode-spanning Metropolis proposals on a torsion torus."""

from time import perf_counter

import numpy as np
from scipy.special import i0e, logsumexp


def periodic(value):
    return (value + np.pi) % (2 * np.pi) - np.pi


def select_centers(initial, count=16, strategy="farthest", seed=0):
    initial = periodic(np.asarray(initial, dtype=float))
    n = len(initial)
    count = min(count, n)
    if strategy == "random":
        indices = np.random.default_rng(seed).choice(n, count, replace=False)
        return initial[indices]
    if strategy != "farthest":
        raise ValueError(f"Unknown atlas strategy: {strategy}")
    distances = np.sum(periodic(initial[:, None] - initial[None, :]) ** 2, axis=-1)
    selected = [int(np.argmin(distances.sum(axis=1)))]
    nearest = distances[selected[0]].copy()
    for _ in range(1, count):
        nearest[selected] = -1
        next_index = int(np.argmax(nearest))
        selected.append(next_index)
        nearest = np.minimum(nearest, distances[next_index])
    return initial[selected]


class DiffusionAtlas:
    def __init__(self, initial, sigma_degrees=60, distance_bias=2, strategy="farthest", seed=0):
        self.centers = select_centers(initial, strategy=strategy, seed=seed)
        self.dimension = self.centers.shape[1]
        sigma = np.deg2rad(sigma_degrees)
        if sigma <= 0 or distance_bias < 0:
            raise ValueError("Expected positive width and nonnegative distance bias")
        self.kappa = 1 / sigma ** 2
        self.bias = distance_bias
        self.log_normalizer = self.dimension * (np.log(2 * np.pi)
                                                + np.log(i0e(self.kappa)) + self.kappa)

    def log_weights(self, state):
        distances = np.sum(periodic(state[:, None] - self.centers[None]) ** 2, axis=-1)
        logits = self.bias * distances / (self.dimension * np.pi ** 2)
        return logits - logsumexp(logits, axis=1, keepdims=True)

    def log_proposal(self, source, destination):
        source = np.atleast_2d(source)
        destination = np.atleast_2d(destination)
        kernel = self.kappa * np.cos(destination[:, None] - self.centers[None]).sum(axis=-1)
        return logsumexp(self.log_weights(source) + kernel, axis=1) - self.log_normalizer

    def propose(self, source, rng):
        weights = np.exp(self.log_weights(source))
        anchors = (rng.random(len(source))[:, None] > np.cumsum(weights, axis=1)).sum(axis=1)
        anchors = np.minimum(anchors, len(self.centers) - 1)
        proposed = periodic(rng.vonmises(self.centers[anchors], self.kappa))
        forward = self.log_proposal(source, proposed)
        reverse = self.log_proposal(proposed, source)
        return proposed, reverse - forward


def sample(target, initial, budget, seed, *, global_probability=0.5,
           sigma_degrees=60, distance_bias=2, atlas_strategy="farthest",
           difference_probability=0.5, proposal_atlas=None):
    """Return endpoints, target evaluations, acceptance by move, and elapsed time.

    target.log_density(torsions, indices) evaluates each proposal under its own
    fixed local geometry. The atlas is frozen before the first transition.
    """
    start = perf_counter()
    states = periodic(np.asarray(initial, dtype=float)).copy()
    if states.ndim != 2 or len(states) < 2 or len(states) % 2 or not np.all(np.isfinite(states)):
        raise ValueError("Expected an even number of finite torsion vectors")
    if (not isinstance(budget, int) or budget < 1 or not 0 <= global_probability <= 1
            or not 0 <= difference_probability <= 1):
        raise ValueError("Invalid proposal budget or global probability")
    count, dimension = states.shape
    indices = np.arange(count)
    log_density = target.log_density(states, indices)
    if log_density.shape != (count,) or not np.all(np.isfinite(log_density)):
        raise ValueError("Invalid initial target density")
    atlas = (proposal_atlas if proposal_atlas is not None else
             DiffusionAtlas(states, sigma_degrees, distance_bias, atlas_strategy, seed)) \
        if global_probability else None
    if atlas is not None and atlas.dimension != dimension:
        raise ValueError("Proposal atlas has the wrong torsion dimension")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 9182]))
    halves = indices.reshape(2, -1)
    accepted = {"global": 0, "gaussian": 0, "difference": 0}
    attempted = {name: 0 for name in accepted}

    for _ in range(budget):
        for active, complementary in zip(halves, halves[::-1]):
            current = states[active]
            proposed = current + rng.normal(0, np.deg2rad(30), (len(active), dimension))
            move = np.full(len(active), "gaussian", dtype="U10")
            if len(complementary) >= 2:
                use_difference = rng.random(len(active)) < difference_probability
                size = int(use_difference.sum())
                left = rng.integers(len(complementary), size=size)
                right = rng.integers(len(complementary) - 1, size=size)
                right += right >= left
                delta = periodic(states[complementary[left]] - states[complementary[right]])
                proposed[use_difference] = current[use_difference] + delta + rng.normal(
                    0, np.deg2rad(5), (size, dimension))
                move[use_difference] = "difference"
            use_global = rng.random(len(active)) < global_probability
            correction = np.zeros(len(active))
            if use_global.any():
                proposed[use_global], correction[use_global] = atlas.propose(current[use_global], rng)
                move[use_global] = "global"
            proposed = periodic(proposed)
            proposed_density = target.log_density(proposed, active)
            keep = np.isfinite(proposed_density) & (np.log(rng.random(len(active)))
                                                    < proposed_density - log_density[active] + correction)
            states[active[keep]] = proposed[keep]
            log_density[active[keep]] = proposed_density[keep]
            for name in accepted:
                attempted[name] += int(np.count_nonzero(move == name))
                accepted[name] += int(np.count_nonzero(keep & (move == name)))

    return states, count * (budget + 1), {"accepted": accepted, "attempted": attempted}, perf_counter() - start
