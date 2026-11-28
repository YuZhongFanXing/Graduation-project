"""Reproduce the Table 4 annealed importance sampling baseline at 300 K."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from sampler import PaperGeometry, annealed_importance_sample, read_cohort
from experiment import write_json


# Appendix G.3 includes duplicate 0.5 and a punctuation typo near 1.5 and 2.
# In the released script mcmc_sigma is the Gaussian standard deviation.
PAPER_GRID = (0.25, 0.30, 0.50, 0.75, 1.0, 1.5, 2.0)
PAPER_ESS = 1.30
STEPS = 20
SAMPLE_COUNT = 32
SEED = 20261122


def assess(entry, sigmas):
    index, (smiles, mol) = entry
    geometry = PaperGeometry(mol)
    ess = []
    for sigma in sigmas:
        rng = np.random.default_rng(np.random.SeedSequence([SEED, index]))
        _, weights, evaluations = annealed_importance_sample(
            geometry, steps=STEPS, sigma=sigma, sample_count=SAMPLE_COUNT, rng=rng)
        assert evaluations == SAMPLE_COUNT * (STEPS + 1)
        ess.append(float(1 / np.dot(weights, weights)))
    return {"smiles": smiles, "rotors": geometry.dimension, "ess": ess}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--as-variance", action="store_true",
                        help="interpret the Appendix G.3 numbers as variances")
    args = parser.parse_args()
    sigmas = tuple(np.sqrt(PAPER_GRID)) if args.as_variance else PAPER_GRID
    cohort = list(read_cohort())
    if len(cohort) != 453:
        raise ValueError(f"Expected 453 GEOM-DRUGS molecules, found {len(cohort)}")
    name = "variance_grid" if args.as_variance else "standard_deviation_grid"
    destination = Path(__file__).resolve().parent
    checkpoints = destination / name
    checkpoints.mkdir(exist_ok=True)
    rows = {}
    pending = []
    for index, (smiles, mol) in enumerate(cohort):
        path = checkpoints / f"molecule-{index:03}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["smiles"] != smiles or len(saved["ess"]) != len(sigmas):
                raise ValueError(f"Checkpoint does not match the cohort or parameter grid: {path}")
            rows[index] = saved
        else:
            pending.append((index, (smiles, mol)))
    if rows:
        print(f"Resuming with {len(rows)}/{len(cohort)} saved molecules", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(partial(assess, sigmas=sigmas), pending)
        for (index, _), row in zip(pending, results):
            write_json(checkpoints / f"molecule-{index:03}.json", row)
            rows[index] = row
            if len(rows) % 25 == 0:
                print(f"{len(rows)}/{len(cohort)} molecules", flush=True)
    rows = [rows[index] for index in range(len(cohort))]
    values = np.array([row["ess"] for row in rows])
    medians = np.median(values, axis=0)
    best = medians.argmax()
    summary = {
        "temperature_K": 300,
        "ais_steps": STEPS,
        "samples_per_molecule": SAMPLE_COUNT,
        "molecule_count": len(rows),
        "cached_energy_calls_per_molecule": SAMPLE_COUNT * (STEPS + 1),
        "seed": SEED,
        "gaussian_standard_deviation": sigmas,
        "median_importance_ess": medians.tolist(),
        "best_standard_deviation": sigmas[best],
        "best_median_importance_ess": float(medians[best]),
        "paper_median_importance_ess": PAPER_ESS,
        "per_molecule": rows,
    }
    write_json(destination / f"{name}.json", summary)
    print({key: value for key, value in summary.items() if key != "per_molecule"}, flush=True)


if __name__ == "__main__":
    main()
