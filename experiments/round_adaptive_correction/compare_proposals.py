"""Evaluate new correction proposals on saved, paired diffusion initializations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json

import numpy as np
from scipy.spatial.distance import jensenshannon

from run import BASELINE, ROOT, experiment
import tuned_proposal


PANELS = {"pilot": ROOT / "validation", "test": ROOT / "confirmatory"}
BASELINES = ("fixed", "adaptive", "round_adaptive")
CANDIDATES = ("pair_uniform", "pair_energy", "tuned_proposal", "ensemble_difference")
OUTPUT = ROOT / "proposal_comparison"


def score(geometry, torsions, reference):
    histograms, states = experiment.distributions(geometry.angles(torsions))
    js = jensenshannon(histograms, reference["histogram"], axis=1, base=2).mean()
    mae = np.abs(states - reference["states"]).mean()
    return {"js_distance": float(js), "state_mae": float(mae)}


def evaluate(reference_path, *, budget, candidates):
    import ensemble_proposal
    import pair_metropolis

    folder = reference_path.parent
    reference = json.loads(reference_path.read_text())
    geometry_path = folder
    if folder.parent.parent == PANELS["pilot"]:
        geometry_path = BASELINE / "molecules" / folder.name
    geometry = experiment.load_geometry(geometry_path, reference)
    runs = []
    expected_evaluations = experiment.SAMPLES * (1 + budget)
    for seed in experiment.SEEDS:
        metrics = json.loads((folder / f"seed-{seed}.json").read_text())
        with np.load(folder / f"seed-{seed}.npz") as arrays:
            initial = arrays["initial"]
        if initial.shape != (experiment.SAMPLES, reference["dimension"]):
            raise ValueError(f"Unexpected initial samples for {folder.name}, seed {seed}")
        records = {}
        for record in metrics["records"]:
            if record["method"] in BASELINES and record["budget"] == budget:
                records[record["method"]] = {
                    key: record[key] for key in ("js_distance", "state_mae", "energy_evaluations",
                                                 "accepted_fraction", "correction_seconds")
                }
        if set(records) != set(BASELINES):
            raise ValueError(f"Missing baselines for {folder.name}, seed {seed}")
        for method in candidates:
            if method == "ensemble_difference":
                torsions, evaluations, acceptance, elapsed = ensemble_proposal.sample(
                    geometry, initial, budget, seed)
            elif method == "tuned_proposal":
                torsions, evaluations, acceptance, elapsed = tuned_proposal.sample(
                    geometry, initial, budget, seed)
            else:
                torsions, evaluations, acceptance, elapsed = pair_metropolis.sample(
                    geometry, initial, budget, seed, prioritize=method == "pair_energy")
            records[method] = {**score(geometry, torsions, reference),
                               "energy_evaluations": evaluations,
                               "accepted_fraction": acceptance, "correction_seconds": elapsed}
        if any(r["energy_evaluations"] != expected_evaluations for r in records.values()):
            raise ValueError(f"Unequal energy evaluations for {folder.name}, seed {seed}")
        runs.append({"seed": seed, "methods": records})
    return {"molecule": folder.name, "dimension": reference["dimension"], "runs": runs}


def summarize(panel, budget, candidates):
    dimensions = np.array([molecule["dimension"] for molecule in panel])
    strata = [np.flatnonzero(dimensions == dim) for dim in (2, 3, 4)]
    if any(not len(stratum) for stratum in strata):
        raise ValueError("The comparison requires all three torsion dimensions")
    rng = np.random.default_rng(2041)
    resamples = [rng.choice(stratum, size=(10000, len(stratum))) for stratum in strata]

    def mean(values):
        return float(np.mean([values[stratum].mean() for stratum in strata]))

    metrics = ("js_distance", "state_mae")
    methods = BASELINES + candidates
    means = {}
    comparisons = {}
    for metric in metrics:
        molecule_scores = {
            method: np.array([np.mean([run["methods"][method][metric] for run in molecule["runs"]])
                              for molecule in panel])
            for method in methods
        }
        means[metric] = {method: mean(values) for method, values in molecule_scores.items()}
        contrasts = [(method, baseline) for method in candidates for baseline in BASELINES]
        if "pair_energy" in candidates:
            contrasts.append(("pair_energy", "pair_uniform"))
        comparisons[metric] = {}
        for method, baseline in contrasts:
            delta = molecule_scores[method] - molecule_scores[baseline]
            replicates = np.mean([delta[sample].mean(axis=1) for sample in resamples], axis=0)
            comparisons[metric][f"{method}_minus_{baseline}"] = {
                "mean_difference": mean(delta),
                "ci95": np.quantile(replicates, (0.025, 0.975)).tolist(),
                "molecules_improved": int(np.count_nonzero(delta < 0)),
            }
    return {"budget": budget, "molecules": len(panel), "runs_per_molecule": len(experiment.SEEDS),
            "dimension_counts": {dim: len(stratum) for dim, stratum in zip((2, 3, 4), strata)},
            "means": means, "paired_differences": comparisons, "per_seed": panel}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("--budget", type=int, choices=experiment.BUDGETS, default=20)
    args = parser.parse_args()
    panel_root = PANELS[args.panel]
    paths = sorted(panel_root.glob("molecules/*/reference.json"))
    expected_count = 6 if args.panel == "pilot" else 30
    if len(paths) != expected_count:
        raise RuntimeError(f"Expected {expected_count} completed references, found {len(paths)}")
    candidates = CANDIDATES if args.budget == 20 else ("ensemble_difference",)
    run_molecule = partial(evaluate, budget=args.budget, candidates=candidates)
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = []
        for result in pool.map(run_molecule, paths):
            results.append(result)
            print(f"Completed {result['molecule']} ({len(results)}/{len(paths)})", flush=True)
    name = args.panel if args.budget == 20 else f"{args.panel}_{args.budget}"
    output = OUTPUT / f"{name}.json"
    OUTPUT.mkdir(exist_ok=True)
    experiment.write_json(output, summarize(results, args.budget, candidates))
    print(output, flush=True)


if __name__ == "__main__":
    main()
