"""Checkpointed Sobol integration of the paper's torsion-space target."""

from time import perf_counter

import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc

from run import experiment as e


def distributions(log_bins):
    hist = np.exp(log_bins - logsumexp(log_bins, axis=-1, keepdims=True))
    states = np.stack((hist[..., :6].sum(-1) + hist[..., 30:].sum(-1),
                       hist[..., 6:18].sum(-1), hist[..., 18:30].sum(-1)), axis=-1)
    return hist, states


def integrate(target, max_power, checkpoint):
    start = perf_counter()
    accumulators = np.full((4, len(target.dihedrals), len(e.BINS) - 1), -np.inf)
    prior = None
    power, scramble, offset = 16, 0, 0
    elapsed = 0.0
    if checkpoint.is_file():
        with np.load(checkpoint) as data:
            accumulators = data["accumulators"]
            previous = data["prior"]
            prior = distributions(previous) if previous.size else None
            power, scramble, offset = map(int, data["progress"])
            elapsed = float(data["seconds"])

    for level in range(power, max_power + 1):
        first = 0 if level == 16 else 2 ** (level - 1)
        last = 2 ** level
        for index in range(scramble, 4):
            engine = qmc.Sobol(target.dimension, scramble=True, seed=7000 + index)
            skip = first + offset
            if skip:
                engine.fast_forward(skip)
            while skip < last:
                next_checkpoint = min(skip + 32768, last)
                while skip < next_checkpoint:
                    points = engine.random(min(2048, next_checkpoint - skip))
                    angles = points * (2 * np.pi) - np.pi
                    weights = -target.energy(angles) / e.KT
                    bins = np.searchsorted(e.BINS, target.angles(angles), side="right") - 1
                    for rotor, column in enumerate(bins.T):
                        np.logaddexp.at(accumulators[index, rotor], column, weights)
                    skip += len(points)
                e.save_arrays(checkpoint, accumulators=accumulators,
                              prior=np.empty(0) if prior is None else previous,
                              progress=(level, index, skip - first),
                              seconds=elapsed + perf_counter() - start)
            offset = 0
        scramble = 0
        current_logs = logsumexp(accumulators, axis=0)
        current = distributions(current_logs)
        between = np.max([e.gaps(distributions(a), current) for a in accumulators], axis=0)
        across = e.gaps(prior, current) if prior is not None else (np.inf, np.inf)
        print(f"2^{level}: between={between.round(5)}, refinement={np.round(across, 5)}", flush=True)
        if np.all(between < (0.03, 0.01)) and np.all(np.array(across) < (0.03, 0.01)):
            return {"histogram": current[0].tolist(), "states": current[1].tolist(), "power": level,
                    "between_scrambles": between.tolist(), "refinement": list(across),
                    "seconds": elapsed + perf_counter() - start}
        prior, previous = current, current_logs
        e.save_arrays(checkpoint, accumulators=accumulators, prior=previous,
                      progress=(level + 1, 0, 0), seconds=elapsed + perf_counter() - start)
    return None
