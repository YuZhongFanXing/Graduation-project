"""Select and run the independent, dimension-stratified confirmation panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
import random

import numpy as np

from run import BASELINE, METHODS, ROOT, experiment, report

OUTPUT = ROOT / "confirmatory"
MANIFEST = OUTPUT / "panel.json"
TARGET_COUNTS = {2: 6, 3: 12, 4: 12}
SELECTION_SEED = 2040
MAX_POWER = 22


def prior_smiles():
    panels = (BASELINE, ROOT, ROOT / "expanded")
    references = [p for panel in panels for p in panel.glob("molecules/*/reference.json")]
    smiles = {json.loads(path.read_text())["smiles"] for path in references}
    if len(references) != 30 or len(smiles) != 30:
        raise RuntimeError("Expected 30 distinct prior molecules")
    return smiles


def prepare_stratum(pool, dimension, excluded):
    candidates = list(experiment.candidates(dimension, excluded))
    random.Random(SELECTION_SEED + dimension).shuffle(candidates)
    accepted = 0
    selection = []
    pending = iter(candidates)
    while accepted < TARGET_COUNTS[dimension]:
        batch = list(islice(pending, min(4, TARGET_COUNTS[dimension] - accepted)))
        if not batch:
            break
        futures = [pool.submit(experiment.prepare_reference, OUTPUT, dimension, row, smiles, mol, MAX_POWER)
                   for row, smiles, mol in batch]
        for (row, smiles, _), future in zip(batch, futures):
            path, reason = future.result()
            entry = {"row": row, "smiles": smiles}
            if path is None:
                entry.update(status="excluded", reason=reason)
            else:
                entry.update(status="selected", molecule=path.parent.name)
                accepted += 1
                print(f"Dimension {dimension}: {accepted}/{TARGET_COUNTS[dimension]} references ready", flush=True)
            selection.append(entry)
    selection.extend({"row": row, "smiles": smiles, "status": "quota_filled"}
                     for row, smiles, _ in pending)
    return {"dimension": dimension, "target": TARGET_COUNTS[dimension],
            "accepted": accepted, "candidates": selection}


def prepare():
    if MANIFEST.is_file():
        return
    excluded = prior_smiles()
    with ProcessPoolExecutor(max_workers=4) as pool:
        strata = [prepare_stratum(pool, dimension, excluded) for dimension in TARGET_COUNTS]
    experiment.write_json(MANIFEST, {"selection_seed": SELECTION_SEED,
                                     "max_power_per_scramble": MAX_POWER,
                                     "prior_smiles": sorted(excluded), "strata": strata})
    print("Selection locked: " + ", ".join(f"{s['dimension']}D {s['accepted']}/{s['target']}"
                                           for s in strata), flush=True)


def locked_references():
    manifest = json.loads(MANIFEST.read_text())
    prior = {experiment.Chem.CanonSmiles(s) for s in manifest["prior_smiles"]}
    seen = set(prior)
    paths = []
    for stratum in manifest["strata"]:
        selected = [entry for entry in stratum["candidates"] if entry["status"] == "selected"]
        if len(selected) != stratum["accepted"] or not selected:
            raise RuntimeError(f"Invalid or empty dimension-{stratum['dimension']} stratum")
        for entry in selected:
            path = OUTPUT / "molecules" / entry["molecule"] / "reference.json"
            info = json.loads(path.read_text())
            canonical = experiment.Chem.CanonSmiles(info["smiles"])
            if (canonical in seen or info["row"] != entry["row"] or info["smiles"] != entry["smiles"]
                    or info["dimension"] != stratum["dimension"]):
                raise RuntimeError(f"Reference does not match the locked panel: {path}")
            for check in ("between_scrambles", "refinement"):
                js_gap, state_gap = info[check]
                if not (js_gap < 0.03 and state_gap < 0.01):
                    raise RuntimeError(f"Reference did not converge: {path}")
            seen.add(canonical)
            paths.append(path)
    return paths


def check_run(reference, seed):
    metrics = reference.with_name(f"seed-{seed}.json")
    samples = metrics.with_suffix(".npz")
    data = json.loads(metrics.read_text())
    expected = {("uncorrected", 0): 0}
    expected.update({(method, budget): experiment.SAMPLES * (1 + budget)
                     for method in METHODS for budget in experiment.BUDGETS})
    observed = {(entry["method"], entry["budget"]): entry["energy_evaluations"]
                for entry in data["records"]}
    if (data["seed"] != seed or data["samples"] != experiment.SAMPLES
            or len(data["records"]) != len(expected) or observed != expected):
        raise RuntimeError(f"Incomplete or unequal budgets: {metrics}")
    return metrics, samples


def smoke(reference):
    marker = OUTPUT / "smoke.json"
    seed = experiment.SEEDS[0]
    if marker.is_file():
        check_run(reference, seed)
        return
    options = {"reference_paths": [reference], "output_root": OUTPUT,
               "round_policies": True, "seeds": (seed,)}
    experiment.run(**options)
    metrics, samples = check_run(reference, seed)
    timestamps = (metrics.stat().st_mtime_ns, samples.stat().st_mtime_ns)
    with np.load(samples) as arrays:
        assert arrays["initial"].shape == (experiment.SAMPLES, 2)
        for method in METHODS:
            for budget in experiment.BUDGETS:
                assert arrays[f"{method}_{budget}_steps"].sum() == experiment.SAMPLES * budget
    experiment.run(**options)
    assert timestamps == (metrics.stat().st_mtime_ns, samples.stat().st_mtime_ns)
    experiment.write_json(marker, {"molecule": reference.parent.name, "seed": seed})
    print(f"Smoke check passed for {reference.parent.name}, seed {seed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "smoke", "test", "report"))
    args = parser.parse_args()
    experiment.RDLogger.DisableLog("rdApp.warning")
    if args.stage == "prepare":
        prepare()
        return
    paths = locked_references()
    if args.stage == "smoke":
        smoke(paths[0])
    elif args.stage == "test":
        experiment.run(reference_paths=paths, output_root=OUTPUT, round_policies=True)
    else:
        for path in paths:
            for seed in experiment.SEEDS:
                _, samples = check_run(path, seed)
                if not samples.is_file():
                    raise RuntimeError(f"Missing sampled conformers: {samples}")
        report.main(OUTPUT, METHODS, "round_adaptive", ("adaptive", "round_random", "fixed"),
                    expected_molecules=len(paths), resample_molecules=True,
                    reference_paths=paths, equal_stratum_weights=True)


if __name__ == "__main__":
    main()
