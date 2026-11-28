"""Run the independent, balanced test panel for round-wise correction."""
import argparse
import json
import numpy as np

from run import BASELINE, METHODS, ROOT, experiment, report

OUTPUT = ROOT / "expanded"
DIMENSIONS = (2, 3, 4)
PER_DIMENSION = 6


def prior_molecules():
    references = [path for panel in (BASELINE, ROOT)
                  for path in panel.glob("molecules/*/reference.json")]
    smiles = {json.loads(path.read_text())["smiles"] for path in references}
    if len(references) != 12 or len(smiles) != 12:
        raise RuntimeError("Expected 12 distinct prior molecules")
    return smiles


def smoke(excluded):
    experiment.prepare(2, 22, output_root=OUTPUT, excluded_smiles=excluded, per_dimension=1)
    reference, = OUTPUT.glob("molecules/d2-*/reference.json")
    info = json.loads(reference.read_text())
    for field in ("between_scrambles", "refinement"):
        js_gap, state_gap = info[field]
        assert js_gap < 0.03 and state_gap < 0.01
    seed = experiment.SEEDS[0]
    experiment.run(dimensions=(2,), output_root=OUTPUT, round_policies=True,
                   per_dimension=1, seeds=(seed,))
    metrics = reference.with_name(f"seed-{seed}.json")
    samples = metrics.with_suffix(".npz")
    timestamps = (metrics.stat().st_mtime_ns, samples.stat().st_mtime_ns)
    data = json.loads(metrics.read_text())
    records = {(entry["method"], entry["budget"]): entry["energy_evaluations"]
               for entry in data["records"]}
    assert records == {
        ("uncorrected", 0): 0,
        **{(method, budget): experiment.SAMPLES * (1 + budget)
           for method in METHODS for budget in experiment.BUDGETS},
    }
    with np.load(samples) as arrays:
        assert arrays["initial"].shape == (experiment.SAMPLES, 2)
        for method in METHODS:
            for budget in experiment.BUDGETS:
                assert arrays[f"{method}_{budget}_steps"].sum() == experiment.SAMPLES * budget
    experiment.run(dimensions=(2,), output_root=OUTPUT, round_policies=True,
                   per_dimension=1, seeds=(seed,))
    assert timestamps == (metrics.stat().st_mtime_ns, samples.stat().st_mtime_ns)
    experiment.write_json(OUTPUT / "smoke.json", {"molecule": reference.parent.name, "seed": seed})
    print(f"Smoke check passed for {reference.parent.name}, seed {seed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "prepare", "test", "report"))
    args = parser.parse_args()
    experiment.RDLogger.DisableLog("rdApp.warning")
    if args.stage == "smoke":
        if not (OUTPUT / "smoke.json").is_file():
            smoke(prior_molecules())
    elif args.stage == "prepare":
        excluded = prior_molecules()
        for dimension in DIMENSIONS:
            experiment.prepare(dimension, 22, output_root=OUTPUT,
                               excluded_smiles=excluded, per_dimension=PER_DIMENSION)
    elif args.stage == "test":
        experiment.run(output_root=OUTPUT, round_policies=True, per_dimension=PER_DIMENSION)
    else:
        report.main(OUTPUT, METHODS, "round_adaptive", ("adaptive", "round_random", "fixed"),
                    expected_molecules=len(DIMENSIONS) * PER_DIMENSION, resample_molecules=True)


if __name__ == "__main__":
    main()
