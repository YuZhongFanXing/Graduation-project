"""Exploratory shared local-geometry preprocessing before equal-budget sampling."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

import atlas_sampler
from atlas_configs import settings
from atlas_table1 import ConditionalTarget, PANEL
from experiment import save_arrays
from geometry_relaxation import relax, with_coordinates
from paper_table1 import run as legacy


ROOT = Path(__file__).resolve().parent / "atlas" / "geometry_preprocess_v2"
PREVIOUS = ROOT.parent / "geometry_preprocess"
METHODS = ("fixed", "difference", "atlas_p50_s30_b2")
CHECKPOINT_EVERY = 8


def refine(source, positions, dihedrals):
    molecule = with_coordinates(source, positions)
    properties = AllChem.MMFFGetMoleculeProperties(molecule, mmffVariant="MMFF94s")
    field = AllChem.MMFFGetMoleculeForceField(molecule, properties, nonBondedThresh=100.0)
    original = source.GetConformer()
    before = np.array([rdMolTransforms.GetDihedralRad(original, *quad) for quad in dihedrals])
    for quad, angle in zip(dihedrals, np.rad2deg(before)):
        field.MMFFAddTorsionConstraint(*quad, False, float(angle - 1), float(angle + 1), 1000.0)
    status = field.Minimize(maxIts=10000, forceTol=1e-3)
    result = with_coordinates(molecule, np.asarray(field.Positions()).reshape(-1, 3))
    after = np.array([rdMolTransforms.GetDihedralRad(result.GetConformer(), *quad)
                      for quad in dihedrals])
    deviation = float(np.rad2deg(np.max(np.abs(atlas_sampler.periodic(after - before)))))
    if deviation > 1.1:
        raise ValueError(f"Refined torsion constraint changed by {deviation:.3f} degrees")
    return result, status, deviation


def preprocessed(index, molecules):
    path = ROOT / f"row-{index:04d}-coordinates.npz"
    previous_path = PREVIOUS / path.name
    original = np.stack([mol.GetConformer().GetPositions() for mol in molecules])
    count = len(molecules)
    source_path = path if path.is_file() else previous_path
    if source_path.is_file():
        with np.load(source_path) as arrays:
            positions = arrays["positions"]
            status = arrays["status"]
            deviation = arrays["deviation"]
            seconds = arrays["seconds"]
            refined = arrays["refined"] if "refined" in arrays else np.zeros(count, dtype=bool)
        if positions.shape != original.shape or status.shape != (count,):
            raise ValueError(f"Mismatched preprocessing checkpoint: {source_path}")
    else:
        positions = original.copy()
        status = np.full(count, -2, dtype=np.int16)
        deviation = np.full(count, np.nan)
        seconds = np.zeros(count)
        refined = np.zeros(count, dtype=bool)
    _, _, dihedrals = legacy.ensemble_rotors(molecules[0])
    for chain, source in enumerate(molecules):
        if status[chain] == 0 or refined[chain]:
            continue
        start = perf_counter()
        if status[chain] == -2:
            relaxed, information = relax(source, dihedrals, True)
            positions[chain] = relaxed.GetConformer().GetPositions()
            status[chain] = information["status"]
            deviation[chain] = information["maximum_torsion_change_degrees"]
        if status[chain] == 1:
            relaxed, outcome, maximum = refine(source, positions[chain], dihedrals)
            positions[chain] = relaxed.GetConformer().GetPositions()
            status[chain] = outcome
            deviation[chain] = maximum
            refined[chain] = True
        seconds[chain] += perf_counter() - start
        if (chain + 1) % CHECKPOINT_EVERY == 0 or chain + 1 == count:
            save_arrays(path, positions=positions, status=status,
                        deviation=deviation, seconds=seconds, refined=refined)
    if not path.is_file():
        save_arrays(path, positions=positions, status=status,
                    deviation=deviation, seconds=seconds, refined=refined)
    if np.any(status == -2):
        raise AssertionError("Incomplete local geometry preprocessing")
    return [with_coordinates(mol, xyz) for mol, xyz in zip(molecules, positions)], {
        "converged": int(np.sum(status == 0)), "total": count,
        "maximum_torsion_shift_degrees": float(np.max(deviation)),
        "seconds": float(seconds.sum()),
        "nonconverged": int(np.sum(status != 0)),
    }


def evaluate(index, raw, corrected, predictions):
    path = ROOT / f"row-{index:04d}.json"
    prior = json.loads((PANEL.parent / "pilot" / f"row-{index:04d}.json").read_text())
    record = json.loads(path.read_text()) if path.is_file() else {
        "csv_row": index, "smiles": corrected, "generated": prior["generated"],
        "references": prior["references"], "raw_baseline": prior["baseline"], "methods": {}}
    if tuple(record["methods"]) != METHODS[:len(record["methods"])]:
        raise ValueError(f"Method checkpoint mismatch: {path}")
    if len(record["methods"]) == len(METHODS):
        return
    original = predictions[corrected]
    relaxed, information = preprocessed(index, original)
    references = legacy.clean_reference(raw, corrected)
    if "preprocessed_baseline" not in record:
        record["preprocessed_baseline"] = legacy.evaluate(relaxed, references)
        record["preprocessing"] = information
        legacy.write_json(path, record)
    target = ConditionalTarget(relaxed)
    seed = int.from_bytes(hashlib.sha256(f"{legacy.SEED}:{index}".encode()).digest()[:4], "little")
    for method in METHODS:
        if method in record["methods"]:
            continue
        endpoints, calls, moves, seconds = atlas_sampler.sample(
            target, target.initial, legacy.BUDGET, seed, **settings(method))
        if calls != len(relaxed) * (legacy.BUDGET + 1):
            raise AssertionError("Unequal post-preprocessing target-evaluation budget")
        record["methods"][method] = {
            "metrics": legacy.evaluate(target.to_molecules(endpoints), references),
            "target_evaluations": calls, "moves": moves, "correction_seconds": seconds}
        legacy.write_json(path, record)


def run(limit=None, sample_size=None):
    panel = json.loads(PANEL.read_text())["pilot"]
    if sample_size is not None:
        if not 1 <= sample_size <= len(panel):
            raise ValueError("Invalid exploratory sample size")
        panel = sorted(random.Random(4054).sample(panel, sample_size))
        ROOT.mkdir(parents=True, exist_ok=True)
        locked = ROOT / f"panel_{sample_size}.json"
        if locked.is_file() and json.loads(locked.read_text()) != panel:
            raise ValueError("Exploratory panel differs from saved selection")
        if not locked.is_file():
            legacy.write_json(locked, panel)
    else:
        panel = panel[:limit]
    selected = set(panel)
    jobs = {index: (raw, corrected) for shard in legacy.load_jobs(1000).values()
            for index, raw, corrected in shard if index in selected}
    legacy.REFERENCE = legacy.read_pickle(legacy.TRUTH)
    ROOT.mkdir(parents=True, exist_ok=True)
    shards = defaultdict(list)
    for index in panel:
        shards[f"{((index - 1) // 20) * 20 + 1:04d}-{((index - 1) // 20) * 20 + 20:04d}"].append(index)
    completed = 0
    for shard, indices in sorted(shards.items()):
        predictions = legacy.read_pickle(legacy.OFFICIAL / "shards" / shard / "conformers.pkl")
        for index in indices:
            raw, corrected = jobs[index]
            evaluate(index, raw, corrected, predictions)
            completed += 1
        print(f"geometry preprocessing: {completed}/{len(panel)} rows", flush=True)
    name = f"sample_{sample_size}.json" if sample_size is not None else (
        f"smoke_{limit}.json" if limit is not None else "results.json")
    summarize(panel, name)


def summarize(panel=None, name="results.json"):
    if panel is None:
        panel = json.loads(PANEL.read_text())["pilot"]
    records = [json.loads((ROOT / f"row-{index:04d}.json").read_text())
               for index in panel if (ROOT / f"row-{index:04d}.json").is_file()]
    complete = [record for record in records if len(record["methods"]) == len(METHODS)]
    result = {"pilot_selected": len(panel), "evaluated": len(complete), "metrics": {},
              "note": "Exploratory preprocessing; MMFF minimization cost is additional and shared by all three methods"}
    if complete:
        result["preprocessing"] = {
            "converged_chains": sum(record["preprocessing"]["converged"] for record in complete),
            "total_chains": sum(record["preprocessing"]["total"] for record in complete),
            "seconds": sum(record["preprocessing"]["seconds"] for record in complete),
            "maximum_torsion_shift_degrees": max(record["preprocessing"]["maximum_torsion_shift_degrees"]
                                                  for record in complete),
        }
        result["correction_seconds"] = {
            method: float(sum(record["methods"][method]["correction_seconds"] for record in complete))
            for method in METHODS}
        for method in ("preprocessed_baseline", *METHODS):
            result["metrics"][method] = {}
            for metric in legacy.METRICS:
                scale = 100 if "coverage" in metric else 1
                pairs = [(record["raw_baseline"][metric],
                          record["preprocessed_baseline"][metric] if method == "preprocessed_baseline"
                          else record["methods"][method]["metrics"][metric])
                         for record in complete]
                valid = [(a, b) for a, b in pairs if a is not None and b is not None]
                before, after = np.asarray(valid).T
                result["metrics"][method][metric] = {
                    "raw_mean": float(before.mean() * scale), "final_mean": float(after.mean() * scale),
                    "change_from_raw": float((after - before).mean() * scale), "paired": len(valid)}
        result["paired_comparisons"] = {}
        rng = np.random.default_rng(4053)
        for target, control in (("preprocessed_baseline", "raw_baseline"),
                                (METHODS[-1], "preprocessed_baseline"),
                                (METHODS[-1], METHODS[0]), (METHODS[-1], METHODS[1])):
            name = f"{target}_minus_{control}"
            result["paired_comparisons"][name] = {}
            for metric in legacy.METRICS:
                scale = 100 if "coverage" in metric else 1

                def value(record, method):
                    return record[method][metric] if method in ("raw_baseline", "preprocessed_baseline") \
                        else record["methods"][method]["metrics"][metric]

                differences = np.array([(value(record, target) - value(record, control)) * scale
                                        for record in complete])
                draws = differences[rng.integers(len(differences),
                                                size=(10000, len(differences)))].mean(axis=1)
                result["paired_comparisons"][name][metric] = {
                    "mean_change": float(differences.mean()),
                    "exploratory_bootstrap_ci95": np.quantile(draws, [.025, .975]).tolist(),
                    "paired": len(differences)}
    legacy.write_json(ROOT / name, result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "summarize"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sample-size", type=int)
    args = parser.parse_args()
    if args.stage == "run":
        if args.limit is not None and args.sample_size is not None:
            parser.error("--limit and --sample-size cannot be combined")
        run(args.limit, args.sample_size)
    else:
        summarize()


if __name__ == "__main__":
    main()
