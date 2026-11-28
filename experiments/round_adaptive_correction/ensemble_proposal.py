"""Fixed-budget Metropolis correction with complementary-ensemble proposals."""

from time import perf_counter

import numpy as np

from experiment import KT, PROBE, PROPOSAL_SIGMA, periodic


def sample(geometry, initial, budget, seed):
    """Update each chain once per sweep and return endpoints and cost metrics.

    Each half-sweep holds the complementary half fixed. Reversing the order of
    the two uniformly chosen distinct donors negates their wrapped difference,
    so the proposal is symmetric conditional on the complementary half. The
    half-sweep uses independent Metropolis updates and preserves the product
    target. Alternating the two half-sweeps also preserves that target.
    """
    start = perf_counter()
    initial = np.asarray(initial)
    if initial.ndim != 2 or not initial.shape[1] or not np.all(np.isfinite(initial)):
        raise ValueError("Expected a finite two-dimensional array of torsions")
    chain_count, dimension = initial.shape
    if chain_count < 4 or chain_count % 2:
        raise ValueError("Expected an even number of chains, with at least two per half")
    if not isinstance(budget, (int, np.integer)) or budget < 1:
        raise ValueError("Expected a positive integer proposal budget")

    torsions = periodic(initial)
    energies = geometry.energy(torsions)
    proposal_rng = np.random.default_rng(np.random.SeedSequence([seed, 10]))
    # Use the same stream layout as the fixed Gaussian baseline.
    stream_length = budget + max(0, (budget - PROBE) // 2)
    gaussian = proposal_rng.normal(0, PROPOSAL_SIGMA, (stream_length, chain_count, dimension))
    log_uniform = np.log(proposal_rng.random((stream_length, chain_count)))
    mixture_rng = np.random.default_rng(np.random.SeedSequence([seed, 4711]))
    halves = np.arange(chain_count).reshape(2, -1)
    donor_count = chain_count // 2
    acceptances = 0
    evaluations = chain_count

    for step in range(budget):
        for active, complementary in zip(halves, halves[::-1]):
            increments = gaussian[step, active].copy()
            choose_difference = mixture_rng.random(donor_count) < 0.5
            count = np.count_nonzero(choose_difference)
            left = mixture_rng.integers(donor_count, size=count)
            right = mixture_rng.integers(donor_count - 1, size=count)
            right += right >= left
            difference = periodic(torsions[complementary[left]] - torsions[complementary[right]])
            jitter = mixture_rng.normal(0, np.deg2rad(5), difference.shape)
            increments[choose_difference] = difference + jitter

            proposed = periodic(torsions[active] + increments)
            proposed_energy = geometry.energy(proposed)
            evaluations += len(active)
            keep = log_uniform[step, active] < (energies[active] - proposed_energy) / KT
            accepted = active[keep]
            torsions[accepted] = proposed[keep]
            energies[accepted] = proposed_energy[keep]
            acceptances += len(accepted)

    return torsions, evaluations, acceptances / (chain_count * budget), perf_counter() - start
