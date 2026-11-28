"""Energy-prioritized Metropolis updates of randomly paired chains."""

from time import perf_counter

import numpy as np
from scipy.special import expit

from run import experiment

KT = experiment.KT
PROBE = experiment.PROBE
PROPOSAL_SIGMA = experiment.PROPOSAL_SIGMA
periodic = experiment.periodic


def selection_probability(active_energy, partner_energy):
    return 0.05 + 0.90 * expit((active_energy - partner_energy) / KT)


def sample(geometry, initial, budget, seed, *, prioritize=True, proposal_sigma=PROPOSAL_SIGMA):
    """Return endpoints, energy evaluations, acceptance fraction and elapsed seconds.

    Supply a fixed scalar or per-torsion sigma for the paired phase. The common
    probe moves always use the original proposal scale for paired comparisons.
    """
    start = perf_counter()
    torsions = periodic(initial)
    chain_count, dimension = torsions.shape
    if chain_count == 0 or chain_count % 2 or budget < PROBE:
        raise ValueError("Pair updates require a nonempty even chain count and the common probe budget")

    energy = geometry.energy(torsions)
    evaluations = chain_count
    accepted = 0
    step_counts = np.zeros(chain_count, dtype=int)

    # Give each chain the same local proposal and acceptance streams as the comparators.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 10]))
    pair_sweeps = 2 * (budget - PROBE)
    shape = (budget + (budget - PROBE) // 2, chain_count)
    proposals = rng.normal(0, PROPOSAL_SIGMA, (*shape, dimension))
    log_uniforms = np.log(rng.random(shape))
    extra = PROBE + pair_sweeps - shape[0]
    if extra:
        proposals = np.concatenate((proposals, rng.normal(0, PROPOSAL_SIGMA, (extra, chain_count, dimension))))
        log_uniforms = np.concatenate((log_uniforms, np.log(rng.random((extra, chain_count)))))
    proposals[PROBE:] *= np.asarray(proposal_sigma) / PROPOSAL_SIGMA

    def step(active, partner=None):
        nonlocal accepted, evaluations
        local_steps = step_counts[active]
        proposed = periodic(torsions[active] + proposals[local_steps, active])
        trial_energy = geometry.energy(proposed)
        log_ratio = (energy[active] - trial_energy) / KT
        if partner is not None:
            # A reverse move must select the same chain in the proposed state.
            forward = selection_probability(energy[active], energy[partner])
            reverse = selection_probability(trial_energy, energy[partner])
            log_ratio += np.log(reverse) - np.log(forward)
        keep = log_uniforms[local_steps, active] < log_ratio
        updated = active[keep]
        torsions[updated] = proposed[keep]
        energy[updated] = trial_energy[keep]
        step_counts[active] += 1
        evaluations += len(active)
        accepted += int(keep.sum())

    all_indices = np.arange(chain_count)
    for _ in range(PROBE):
        step(all_indices)

    pair_rng = np.random.default_rng(np.random.SeedSequence([seed, 20]))
    pair_count = chain_count // 2
    for _ in range(pair_sweeps):
        left, right = pair_rng.permutation(chain_count).reshape(2, pair_count)
        probability = selection_probability(energy[left], energy[right]) if prioritize else 0.5
        choose_left = pair_rng.random(pair_count) < probability
        active = np.where(choose_left, left, right)
        partner = np.where(choose_left, right, left) if prioritize else None
        step(active, partner)

    assert evaluations == chain_count * (budget + 1)
    return torsions, evaluations, accepted / (evaluations - chain_count), perf_counter() - start
