"""Choose per-bond proposal widths using the first four energy evaluations."""

from time import perf_counter

import numpy as np

from experiment import KT, PROBE, PROPOSAL_SIGMA, periodic


WIDTHS = np.deg2rad((15, 30, 60, 120))


def sample(geometry, initial, budget, seed):
    start = perf_counter()
    if budget <= PROBE:
        raise ValueError("The budget must include four probes and at least one update")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 41]))
    current = periodic(initial)
    chain_count, dimension = current.shape
    if chain_count < 2 * dimension or chain_count % 2:
        raise ValueError("Each half of the chain population must cover all torsions")
    energy = geometry.energy(current)
    chains = np.arange(chain_count)
    halves = (chains[::2], chains[1::2])
    scores = np.zeros((2, dimension, len(WIDTHS)))
    # Probe endpoints estimate movement only. Each half uses widths learned from the other half.
    for column, width in enumerate(WIDTHS):
        rotor = np.empty(chain_count, dtype=int)
        for half in halves:
            rotor[half] = rng.permutation(np.arange(len(half)) % dimension)
        delta = periodic(rng.normal(0, width, chain_count))
        trial = current.copy()
        trial[chains, rotor] = periodic(trial[chains, rotor] + delta)
        probability = np.exp(np.minimum(0, (energy - geometry.energy(trial)) / KT))
        for group, half in enumerate(halves):
            scores[group, :, column] = (
                np.bincount(rotor[half], weights=probability[half] * delta[half] ** 2, minlength=dimension)
                / np.bincount(rotor[half], minlength=dimension)
            )
    widths = WIDTHS[scores.argmax(axis=-1)]
    chosen_widths = widths[1 - chains % 2]
    accepted = 0
    for _ in range(budget - len(WIDTHS)):
        rotor = rng.integers(dimension, size=chain_count)
        single = rng.random(chain_count) < 0.5
        delta = rng.normal(0, PROPOSAL_SIGMA, current.shape)
        delta[single] = 0
        delta[chains[single], rotor[single]] = rng.normal(
            0, chosen_widths[chains[single], rotor[single]])
        trial = periodic(current + delta)
        trial_energy = geometry.energy(trial)
        keep = np.log(rng.random(chain_count)) < (energy - trial_energy) / KT
        current[keep] = trial[keep]
        energy[keep] = trial_energy[keep]
        accepted += int(keep.sum())
    return (current, chain_count * (budget + 1),
            accepted / (chain_count * (budget - len(WIDTHS))), perf_counter() - start)
