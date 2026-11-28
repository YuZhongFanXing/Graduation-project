"""Replay the locked pilot to measure energy shifts and torsion-mode loss."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit.Chem import AllChem
from scipy.stats import spearmanr

import atlas_sampler
from atlas_configs import settings
from atlas_table1 import ConditionalTarget, PANEL
from paper_ais.sampler import PAPER_KT_300
from paper_table1 import run as legacy
from volume import log_volume


ROOT = Path(__file__).resolve().parent / "atlas" / "diagnostics"
METHODS = ("fixed", "difference", "atlas_p50_s30_b2")


def components(target, angles):
    indices = np.arange(len(angles))
    coordinates = target.coordinates(angles, indices)
    flattened = coordinates.reshape(len(coordinates), -1)
    energy = np.fromiter((target.field.CalcEnergy(position) for position in flattened.tolist()),
                         dtype=float, count=len(flattened))
    volume = log_volume(coordinates, target.edges, target.masks, strict=False)
    if not np.all(np.isfinite(energy)) or not np.all(np.isfinite(volume)):
        raise ValueError("Nonfinite diagnostic energy or volume")
    return energy, volume


def modes(angles):
    return np.floor((atlas_sampler.periodic(angles) + np.pi) * 3 / (2 * np.pi)).astype(np.uint8)


def occupancy(angles):
    labels, counts = np.unique(modes(angles), axis=0, return_counts=True)
    weights = counts / counts.sum()
    return {tuple(row): float(weight) for row, weight in zip(labels, weights)}


def diversity(distribution):
    weights = np.array(list(distribution.values()))
    return {"occupied_joint_modes": len(weights),
            "effective_joint_modes": float(1 / np.square(weights).sum()),
            "joint_entropy": float(-np.sum(weights * np.log(weights)))}


def describe(initial, final, starting_modes, ending_modes):
    difference = final - initial
    retained = sum(mode in ending_modes for mode in starting_modes) / len(starting_modes)
    return {"initial_mean": float(initial.mean()), "final_mean": float(final.mean()),
            "mean_change": float(difference.mean()), "median_change": float(np.median(difference)),
            "fraction_decreased": float(np.mean(difference < 0)),
            "baseline_modes_retained": retained,
            "initial_diversity": diversity(starting_modes),
            "final_diversity": diversity(ending_modes)}


def replay_one(index, corrected, predictions):
    output = ROOT / f"row-{index:04d}.json"
    record = json.loads(output.read_text()) if output.is_file() else {
        "csv_row": index, "smiles": corrected, "methods": {}}
    if tuple(record["methods"]) != METHODS[:len(record["methods"])]:
        raise ValueError(f"Diagnostic method checkpoint mismatch: {output}")
    if len(record["methods"]) == len(METHODS):
        return
    source = json.loads((PANEL.parent / "pilot" / f"row-{index:04d}.json").read_text())
    target = ConditionalTarget(predictions[corrected])
    initial = atlas_sampler.periodic(target.initial)
    baseline_energy, baseline_volume = components(target, initial)
    initial_modes = occupancy(initial)
    seed = int.from_bytes(hashlib.sha256(f"{legacy.SEED}:{index}".encode()).digest()[:4], "little")
    ROOT.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        if method in record["methods"]:
            continue
        endpoints, calls, moves, _ = atlas_sampler.sample(
            target, target.initial, legacy.BUDGET, seed, **settings(method))
        if calls != source["methods"][method]["target_evaluations"]:
            raise AssertionError("Target-evaluation count differs from pilot")
        if moves != source["methods"][method]["moves"]:
            raise AssertionError("Replay acceptance counts differ from pilot")
        final_energy, final_volume = components(target, endpoints)
        final_modes = occupancy(endpoints)
        energy = describe(baseline_energy, final_energy, initial_modes, final_modes)
        volume = describe(baseline_volume, final_volume, initial_modes, final_modes)
        displacement = np.linalg.norm(atlas_sampler.periodic(endpoints - initial), axis=1)
        record["methods"][method] = {
            "energy": energy, "log_volume": volume,
            "log_target_mean_change": float((-(final_energy - baseline_energy)
                                             / PAPER_KT_300 + final_volume - baseline_volume).mean()),
            "mean_torsion_displacement_radians": float(displacement.mean()),
            "unchanged_joint_mode_fraction": float(np.mean(np.all(modes(initial) == modes(endpoints), axis=1))),
            "recall_coverage_change_pp": 100 * (source["methods"][method]["metrics"]["recall_coverage"]
                                                - source["baseline"]["recall_coverage"]),
            "precision_coverage_change_pp": 100 * (source["methods"][method]["metrics"]["precision_coverage"]
                                                   - source["baseline"]["precision_coverage"]),
            "recall_amr_change_angstrom": source["methods"][method]["metrics"]["recall_amr"]
                                           - source["baseline"]["recall_amr"],
            "precision_amr_change_angstrom": source["methods"][method]["metrics"]["precision_amr"]
                                              - source["baseline"]["precision_amr"],
            "target_evaluations": calls,
        }
        legacy.write_json(output, record)


def run(limit=None):
    panel = json.loads(PANEL.read_text())["pilot"][:limit]
    selected = set(panel)
    jobs = {index: corrected for shard in legacy.load_jobs(1000).values()
            for index, _, corrected in shard if index in selected}
    shards = defaultdict(list)
    for index in panel:
        shards[f"{((index - 1) // 20) * 20 + 1:04d}-{((index - 1) // 20) * 20 + 20:04d}"].append(index)
    completed = 0
    for shard, indices in sorted(shards.items()):
        predictions = legacy.read_pickle(legacy.OFFICIAL / "shards" / shard / "conformers.pkl")
        for index in indices:
            replay_one(index, jobs[index], predictions)
            completed += 1
        print(f"diagnostic: {completed}/{len(panel)} rows", flush=True)
    summarize()


def reference_energies():
    panel = json.loads(PANEL.read_text())["pilot"]
    selected = set(panel)
    jobs = {index: (raw, corrected) for shard in legacy.load_jobs(1000).values()
            for index, raw, corrected in shard if index in selected}
    legacy.REFERENCE = legacy.read_pickle(legacy.TRUTH)
    ROOT.mkdir(parents=True, exist_ok=True)
    for position, index in enumerate(panel, 1):
        path = ROOT / f"reference-{index:04d}.json"
        if path.is_file():
            continue
        raw, corrected = jobs[index]
        references = legacy.clean_reference(raw, corrected)
        energies = []
        for molecule in references:
            properties = AllChem.MMFFGetMoleculeProperties(molecule, mmffVariant="MMFF94s")
            if properties is None:
                continue
            field = AllChem.MMFFGetMoleculeForceField(molecule, properties, nonBondedThresh=100.0)
            value = field.CalcEnergy()
            if np.isfinite(value):
                energies.append(value)
        if not energies:
            raise ValueError(f"No finite MMFF94s reference energies for row {index}")
        legacy.write_json(path, {"csv_row": index, "references": len(references),
                                 "finite_energies": len(energies), "median_energy": float(np.median(energies)),
                                 "mean_energy": float(np.mean(energies)),
                                 "q10_q90_energy": np.quantile(energies, [.1, .9]).tolist()})
        if position % 10 == 0:
            print(f"reference energy: {position}/{len(panel)} rows", flush=True)
    summarize()


def summarize():
    panel = json.loads(PANEL.read_text())["pilot"]
    records = [json.loads((ROOT / f"row-{index:04d}.json").read_text())
               for index in panel if (ROOT / f"row-{index:04d}.json").is_file()]
    complete = [row for row in records if len(row["methods"]) == len(METHODS)]
    summary = {"pilot_selected": len(panel), "evaluated": len(complete), "methods": {}}
    reference_paths = [ROOT / f"reference-{index:04d}.json" for index in panel]
    if all(path.is_file() for path in reference_paths) and complete:
        references = {row["csv_row"]: row for row in (json.loads(path.read_text())
                                                      for path in reference_paths)}
        offsets = np.array([row["methods"]["atlas_p50_s30_b2"]["energy"]["final_mean"]
                            - references[row["csv_row"]]["mean_energy"] for row in complete])
        summary["reference_energy"] = {
            "molecules": len(references),
            "median_of_per_molecule_final_mean_minus_reference_mean_kcal_mol": float(np.median(offsets)),
            "fraction_final_mean_above_reference_mean": float(np.mean(offsets > 0)),
            "q10_q90_final_mean_minus_reference_mean": np.quantile(offsets, [.1, .9]).tolist(),
        }

    def correlation(first, second):
        if len(first) < 3 or np.all(first == first[0]) or np.all(second == second[0]):
            return None
        return float(spearmanr(first, second).statistic)

    for method in METHODS:
        if not complete:
            continue
        entries = [row["methods"][method] for row in complete]
        energy = np.array([entry["energy"]["mean_change"] for entry in entries])
        modes_lost = np.array([1 - entry["energy"]["baseline_modes_retained"] for entry in entries])
        recall = np.array([entry["recall_coverage_change_pp"] for entry in entries])
        precision = np.array([entry["precision_coverage_change_pp"] for entry in entries])
        summary["methods"][method] = {
            "mean_energy_change_kcal_mol": float(energy.mean()),
            "median_of_per_molecule_median_energy_change_kcal_mol": float(np.median([
                entry["energy"]["median_change"] for entry in entries])),
            "mean_log_volume_change": float(np.mean([entry["log_volume"]["mean_change"] for entry in entries])),
            "median_log_volume_change": float(np.median([
                entry["log_volume"]["mean_change"] for entry in entries])),
            "mean_target_log_density_change": float(np.mean([entry["log_target_mean_change"] for entry in entries])),
            "mean_baseline_joint_modes_lost_fraction": float(modes_lost.mean()),
            "median_baseline_joint_modes_retained_fraction": float(np.median(1 - modes_lost)),
            "mean_effective_joint_modes_change": float(np.mean([
                entry["energy"]["final_diversity"]["effective_joint_modes"]
                - entry["energy"]["initial_diversity"]["effective_joint_modes"] for entry in entries])),
            "mean_unchanged_joint_mode_fraction": float(np.mean([
                entry["unchanged_joint_mode_fraction"] for entry in entries])),
            "energy_change_vs_recall_change_spearman": correlation(energy, recall),
            "mode_loss_vs_recall_loss_spearman": correlation(modes_lost, -recall),
            "mode_loss_vs_precision_loss_spearman": correlation(modes_lost, -precision),
        }
    ROOT.mkdir(parents=True, exist_ok=True)
    legacy.write_json(ROOT / "results.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "reference", "summarize"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.stage == "run":
        run(args.limit)
    elif args.stage == "reference":
        reference_energies()
    else:
        summarize()


if __name__ == "__main__":
    main()
