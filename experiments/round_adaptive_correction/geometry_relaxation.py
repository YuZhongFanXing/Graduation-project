"""Separate torsion search from local-geometry strain on the locked pilot."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms
from scipy.optimize import minimize

import atlas_sampler
from atlas_configs import settings
from atlas_table1 import ConditionalTarget, PANEL
from paper_table1 import run as legacy


ROOT = Path(__file__).resolve().parent / "atlas" / "geometry_relaxation_v2"
METHOD = "atlas_p50_s30_b2"
STAGES = ("initial", "sampled", "torsion_optimized", "torsion_fixed_relaxed", "fully_relaxed")


def with_coordinates(source, positions):
    molecule = Chem.Mol(source)
    conformer = molecule.GetConformer()
    for atom, point in enumerate(positions):
        conformer.SetAtomPosition(atom, point)
    return molecule


def energy(molecule):
    properties = AllChem.MMFFGetMoleculeProperties(molecule, mmffVariant="MMFF94s")
    field = AllChem.MMFFGetMoleculeForceField(molecule, properties, nonBondedThresh=100.0)
    return float(field.CalcEnergy())


def nearest_reference_rmsd(molecule, references):
    candidate = Chem.RemoveHs(molecule)
    values = []
    for reference in references:
        try:
            values.append(AllChem.GetBestAlignmentTransform(reference, candidate, maxIters=50)[0])
        except RuntimeError:
            continue
    return float(min(values)) if values else None


def optimize_torsions(target, index, starts):
    selected = np.array([index])

    def objective(angles):
        coordinates = target.coordinates(np.asarray(angles)[None], selected)[0]
        return target.field.CalcEnergy(coordinates.reshape(-1).tolist())

    attempts = [minimize(objective, angles, method="L-BFGS-B",
                         options={"maxiter": 200, "eps": 1e-4, "ftol": 1e-9}) for angles in starts]
    finite = [attempt for attempt in attempts if np.isfinite(attempt.fun)]
    if not finite:
        raise ValueError("No finite torsion optimization result")
    best = min(finite, key=lambda attempt: attempt.fun)
    return atlas_sampler.periodic(best.x), {"start_count": len(starts),
                                             "successful_starts": sum(attempt.success for attempt in attempts),
                                             "best_converged": bool(best.success),
                                             "best_energy": float(best.fun),
                                             "function_evaluations": sum(attempt.nfev for attempt in attempts)}


def relax(molecule, dihedrals, constrained):
    result = Chem.Mol(molecule)
    before = np.array([rdMolTransforms.GetDihedralRad(result.GetConformer(), *quad)
                       for quad in dihedrals])
    properties = AllChem.MMFFGetMoleculeProperties(result, mmffVariant="MMFF94s")
    field = AllChem.MMFFGetMoleculeForceField(result, properties, nonBondedThresh=100.0)
    if constrained:
        for quad in dihedrals:
            field.MMFFAddTorsionConstraint(*quad, True, -1.0, 1.0, 1000.0)
    status = field.Minimize(maxIts=3000, forceTol=1e-3)
    positions = np.asarray(field.Positions()).reshape(-1, 3)
    result = with_coordinates(result, positions)
    after = np.array([rdMolTransforms.GetDihedralRad(result.GetConformer(), *quad)
                      for quad in dihedrals])
    deviation = float(np.rad2deg(np.max(np.abs(atlas_sampler.periodic(after - before)))))
    if constrained and deviation > 1.1:
        raise ValueError(f"Torsion constraint changed by {deviation:.3f} degrees")
    return result, {"converged": status == 0, "status": status,
                    "maximum_torsion_change_degrees": deviation}


def evaluate(index, raw, corrected, predictions):
    target = ConditionalTarget(predictions[corrected])
    source = json.loads((PANEL.parent / "pilot" / f"row-{index:04d}.json").read_text())
    seed = int.from_bytes(hashlib.sha256(f"{legacy.SEED}:{index}".encode()).digest()[:4], "little")
    sampled, calls, moves, _ = atlas_sampler.sample(
        target, target.initial, legacy.BUDGET, seed, **settings(METHOD))
    if calls != source["methods"][METHOD]["target_evaluations"] or moves != source["methods"][METHOD]["moves"]:
        raise AssertionError("Sample replay differs from locked pilot")
    initial_energy = np.fromiter((target.field.CalcEnergy(xyz.reshape(-1).tolist())
                                  for xyz in target.original), dtype=float, count=len(target.original))
    chain = int(np.argsort(initial_energy, kind="stable")[len(initial_energy) // 2])
    best_other = int(np.argmin(np.fromiter((target.field.CalcEnergy(xyz.reshape(-1).tolist())
                                           for xyz in target.coordinates(sampled, np.arange(len(sampled)))),
                                          dtype=float, count=len(sampled))))
    optimized_angles, optimization = optimize_torsions(
        target, chain, (sampled[chain], target.initial[chain], sampled[best_other]))
    coordinates = {"initial": target.original[chain],
                   "sampled": target.coordinates(sampled[chain:chain + 1], np.array([chain]))[0],
                   "torsion_optimized": target.coordinates(optimized_angles[None], np.array([chain]))[0]}
    molecules = {stage: with_coordinates(target.molecules[chain], xyz) for stage, xyz in coordinates.items()}
    _, _, dihedrals = legacy.ensemble_rotors(target.molecules[chain])
    constrained, constrained_info = relax(molecules["torsion_optimized"], dihedrals, True)
    molecules["torsion_fixed_relaxed"] = constrained
    fully, full_info = relax(constrained, dihedrals, False)
    molecules["fully_relaxed"] = fully
    references = [Chem.RemoveHs(mol) for mol in legacy.clean_reference(raw, corrected)]
    scores = {stage: {"energy_kcal_mol": energy(molecules[stage]),
                      "nearest_reference_rmsd_angstrom": nearest_reference_rmsd(molecules[stage], references)}
              for stage in STAGES}
    if not np.isclose(scores["initial"]["energy_kcal_mol"], initial_energy[chain], atol=1e-5):
        raise AssertionError("MMFF force fields disagree on initial energy")
    return {"csv_row": index, "smiles": corrected, "chain": chain,
            "generated": len(target.molecules), "references": len(references),
            "selection": "median initial MMFF energy chain; three torsion-optimization starts",
            "scores": scores, "torsion_optimization": optimization,
            "torsion_fixed_relaxation": constrained_info, "full_relaxation": full_info}


def run(limit=None):
    panel = json.loads(PANEL.read_text())["pilot"][:limit]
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
            path = ROOT / f"row-{index:04d}.json"
            if not path.is_file():
                raw, corrected = jobs[index]
                legacy.write_json(path, evaluate(index, raw, corrected, predictions))
            completed += 1
        print(f"geometry relaxation: {completed}/{len(panel)} rows", flush=True)
    summarize()


def summarize():
    panel = json.loads(PANEL.read_text())["pilot"]
    records = [json.loads((ROOT / f"row-{index:04d}.json").read_text())
               for index in panel if (ROOT / f"row-{index:04d}.json").is_file()]
    result = {"pilot_selected": len(panel), "evaluated": len(records), "stages": {}}
    for stage in STAGES:
        energies = np.array([row["scores"][stage]["energy_kcal_mol"] for row in records])
        rmsd = np.array([row["scores"][stage]["nearest_reference_rmsd_angstrom"] for row in records], float)
        result["stages"][stage] = {"median_energy_kcal_mol": float(np.median(energies)),
                                    "median_nearest_reference_rmsd_angstrom": float(np.nanmedian(rmsd))}
    if records:
        result["paired_changes"] = {}
        for before, after in zip(STAGES, STAGES[1:]):
            name = f"{before}_to_{after}"
            energy_change = np.array([row["scores"][after]["energy_kcal_mol"]
                                      - row["scores"][before]["energy_kcal_mol"] for row in records])
            rmsd_change = np.array([row["scores"][after]["nearest_reference_rmsd_angstrom"]
                                    - row["scores"][before]["nearest_reference_rmsd_angstrom"]
                                    for row in records], float)
            result["paired_changes"][name] = {
                "median_energy_change_kcal_mol": float(np.median(energy_change)),
                "median_nearest_reference_rmsd_change_angstrom": float(np.nanmedian(rmsd_change)),
                "fraction_energy_decreased": float(np.mean(energy_change < 0)),
                "fraction_rmsd_improved": float(np.nanmean(rmsd_change < 0)),
            }
        result["torsion_optimization_converged"] = sum(row["torsion_optimization"]["best_converged"]
                                                     for row in records)
        result["torsion_fixed_relaxation_converged"] = sum(row["torsion_fixed_relaxation"]["converged"]
                                                       for row in records)
        result["full_relaxation_converged"] = sum(row["full_relaxation"]["converged"]
                                             for row in records)
        converged = [row for row in records if row["torsion_optimization"]["best_converged"]
                     and row["torsion_fixed_relaxation"]["converged"]
                     and row["full_relaxation"]["converged"]]
        rng = np.random.default_rng(4053)
        subset = {"molecules": len(converged), "paired_changes": {},
                  "maximum_torsion_constraint_deviation_degrees": max(
                      row["torsion_fixed_relaxation"]["maximum_torsion_change_degrees"]
                      for row in converged)}
        for before, after in zip(STAGES, STAGES[1:]):
            change = {}
            for metric in ("energy_kcal_mol", "nearest_reference_rmsd_angstrom"):
                values = np.array([row["scores"][after][metric] - row["scores"][before][metric]
                                   for row in converged])
                draws = np.median(values[rng.integers(len(values), size=(10000, len(values)))], axis=1)
                change[metric] = {"median_change": float(np.median(values)),
                                  "exploratory_bootstrap_ci95": np.quantile(draws, [.025, .975]).tolist(),
                                  "fraction_improved": float(np.mean(values < 0))}
            subset["paired_changes"][f"{before}_to_{after}"] = change
        references = Path(__file__).resolve().parent / "atlas" / "diagnostics"
        if all((references / f"reference-{row['csv_row']:04d}.json").is_file() for row in converged):
            gaps = {}
            for stage in STAGES:
                differences = [row["scores"][stage]["energy_kcal_mol"] - json.loads(
                    (references / f"reference-{row['csv_row']:04d}.json").read_text())["mean_energy"]
                    for row in converged]
                gaps[stage] = {"median_gap_kcal_mol": float(np.median(differences)),
                               "fraction_above_reference_mean": float(np.mean(np.array(differences) > 0))}
            subset["reference_mean_energy_gap"] = gaps
        result["fully_converged_subset"] = subset
    legacy.write_json(ROOT / "results.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "summarize"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.stage == "run":
        run(args.limit)
    else:
        summarize()


if __name__ == "__main__":
    main()
