"""Paired correction benchmark using the original GEOM-DRUGS conformer ensembles."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolTransforms

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[2]
OFFICIAL = WORKSPACE / "experiments/adaptive_correction/official"
TRUTH = WORKSPACE / "torsional-diffusion/data/DRUGS/test_mols.pkl"
sys.path.insert(0, str(WORKSPACE / "experiments/adaptive_correction"))
from experiment import KT, PROPOSAL_SIGMA, periodic, write_json
from torch_geometric.data import Data
import torch
from utils.torsion import get_transformation_mask

METRICS = ("recall_coverage", "recall_amr", "precision_coverage", "precision_amr")
THRESHOLD = 0.75
BUDGET = 20
SEED = 2026
REFERENCE = None


def read_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def ensemble_rotors(mol):
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    if not bonds or len(Chem.GetMolFrags(mol)) != 1:
        return [], [], []
    directed = torch.tensor([pair for edge in bonds for pair in (edge, edge[::-1])]).T
    edge_mask, masks = get_transformation_mask(Data(edge_index=directed, num_nodes=mol.GetNumAtoms()))
    edges = directed.T[edge_mask].tolist()
    singles = [i for i, (u, v) in enumerate(edges)
               if mol.GetBondBetweenAtoms(u, v).GetBondType() == Chem.BondType.SINGLE]
    edges = [edges[i] for i in singles]
    masks = [masks[i] for i in singles]
    dihedrals = []
    for u, v in edges:
        endpoints = []
        for atom, partner in ((u, v), (v, u)):
            neighbors = [neighbor for neighbor in mol.GetAtomWithIdx(atom).GetNeighbors()
                         if neighbor.GetIdx() != partner]
            endpoint = min(neighbors, key=lambda n: (n.GetAtomicNum() == 1, n.GetIdx()))
            endpoints.append(endpoint.GetIdx())
        dihedrals.append((endpoints[0], u, v, endpoints[1]))
    return edges, masks, dihedrals


def rotate(initial, increments, edges, masks):
    coordinates = initial.copy()
    for index, ((u, v), mask) in enumerate(zip(edges, masks)):
        origin = coordinates[:, v:v + 1]
        axis = coordinates[:, u:u + 1] - origin
        axis /= np.linalg.norm(axis, axis=2, keepdims=True)
        relative = coordinates[:, mask] - origin
        increment = increments[:, index, None, None]
        sine, cosine = np.sin(increment), np.cos(increment)
        projection = (relative * axis).sum(axis=2, keepdims=True) * axis
        coordinates[:, mask] = (origin + relative * cosine + np.cross(axis, relative) * sine
                                + projection * (1 - cosine))
    return coordinates


def correct(molecules, seed):
    mol = Chem.Mol(molecules[0])
    edges, masks, dihedrals = ensemble_rotors(mol)
    if not edges:
        return molecules, "no_rotatable_single_bond", 0, None
    properties = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    if properties is None:
        return molecules, "no_mmff94s_parameters", 0, None
    field = AllChem.MMFFGetMoleculeForceField(mol, properties, nonBondedThresh=100.0)
    count = len(molecules)
    if count % 2:
        raise ValueError(f"Expected the original even 2K samples, got {count}")
    original = np.stack([m.GetConformer().GetPositions() for m in molecules])
    angles = np.array([[rdMolTransforms.GetDihedralRad(m.GetConformer(), *quad)
                        for quad in dihedrals] for m in molecules])

    conformer = mol.GetConformer()
    probe = rotate(original[:1], np.full((1, len(edges)), 0.1), edges, masks)[0]
    for i, xyz in enumerate(probe):
        conformer.SetAtomPosition(i, xyz)
    difference = periodic(np.array([rdMolTransforms.GetDihedralRad(conformer, *quad)
                                    for quad in dihedrals]) - angles[0])
    if not np.allclose(np.abs(difference), 0.1, atol=1e-7):
        return molecules, "undefined_torsion_coordinates", 0, None
    signs = np.sign(difference)

    def energy(coordinates):
        return np.array([field.CalcEnergy(xyz) for xyz in coordinates.reshape(len(coordinates), -1).tolist()])

    initial_energy = energy(original)
    if not np.all(np.isfinite(initial_energy)):
        return molecules, "nonfinite_initial_energy", count, None
    totals = np.zeros_like(angles)
    energies = initial_energy.copy()
    gaussian_rng = np.random.default_rng(np.random.SeedSequence([seed, 10]))
    stream_length = BUDGET + (BUDGET - 4) // 2
    gaussian = gaussian_rng.normal(0, PROPOSAL_SIGMA, size=(stream_length, count, len(edges)))
    log_uniform = np.log(gaussian_rng.random((stream_length, count)))
    mixture_rng = np.random.default_rng(np.random.SeedSequence([seed, 4711]))
    halves = np.arange(count).reshape(2, -1)
    evaluations = count
    accepts = 0
    for step in range(BUDGET):
        for active, complementary in zip(halves, halves[::-1]):
            increments = gaussian[step, active].copy()
            if len(complementary) >= 2:
                difference_move = mixture_rng.random(len(active)) < 0.5
                n = np.count_nonzero(difference_move)
                a = mixture_rng.integers(len(complementary), size=n)
                b = mixture_rng.integers(len(complementary) - 1, size=n)
                b += b >= a
                donor_a = complementary[a]
                donor_b = complementary[b]
                delta = periodic(angles[donor_a] + totals[donor_a] * signs
                                 - angles[donor_b] - totals[donor_b] * signs)
                jitter = mixture_rng.normal(0, np.deg2rad(5), size=delta.shape)
                increments[difference_move] = (delta + jitter) * signs
            trial = periodic(totals[active] + increments)
            trial_energies = energy(rotate(original[active], trial, edges, masks))
            evaluations += len(active)
            keep = np.isfinite(trial_energies) & (log_uniform[step, active]
                                                 < (energies[active] - trial_energies) / KT)
            indices = active[keep]
            totals[indices], energies[indices] = trial[keep], trial_energies[keep]
            accepts += len(indices)
    assert evaluations == count * (BUDGET + 1)
    endpoints = rotate(original, totals, edges, masks)
    corrected = []
    for initial, coordinates in zip(molecules, endpoints):
        updated = Chem.Mol(initial)
        conformer = updated.GetConformer()
        for i, xyz in enumerate(coordinates):
            conformer.SetAtomPosition(i, xyz)
        corrected.append(updated)
    status = "ensemble_difference" if count >= 4 else "gaussian_two_conformers"
    return corrected, status, evaluations, accepts / (count * BUDGET)


def evaluate(generated, references):
    models = [Chem.RemoveHs(mol) for mol in generated]
    references = [Chem.RemoveHs(mol) for mol in references]
    matrix = np.empty((len(references), len(models)), dtype=float)
    for i, reference in enumerate(references):
        try:
            matrix[i] = [AllChem.GetBestAlignmentTransform(reference, candidate, maxIters=50)[0]
                         for candidate in models]
        except RuntimeError:
            matrix[i] = np.nan
    recall = matrix.min(axis=1)
    precision = matrix.min(axis=0)
    return dict(zip(METRICS, [float((recall < THRESHOLD).mean()),
                              None if np.isnan(recall).any() else float(recall.mean()),
                              float((precision < THRESHOLD).mean()),
                              None if np.isnan(precision).any() else float(precision.mean())]))


def clean_reference(raw, corrected):
    smiles = Chem.MolToSmiles(Chem.MolFromSmiles(corrected, sanitize=False), isomericSmiles=False)
    return [mol for mol in REFERENCE[raw] if Chem.MolToSmiles(
        Chem.RemoveHs(mol, sanitize=False), isomericSmiles=False) == smiles]


def run_shard(shard_name, selected, out_directory, verify_baseline):
    output = out_directory / f"{shard_name}.json"
    if output.is_file():
        return shard_name, json.loads(output.read_text())
    source = OFFICIAL / "shards" / shard_name
    predictions = read_pickle(source / "conformers.pkl")
    baseline_rows = {(row["smiles"], row["corrected_smiles"]): row
                     for row in json.loads((source / "metrics.json").read_text())["rows"]}
    rows = []
    for index, raw, corrected in selected:
        baseline = baseline_rows.get((raw, corrected))
        if baseline is None:
            status = "model_failure" if corrected not in predictions else "no_eligible_reference"
            row = {"csv_row": index, "smiles": corrected, "status": status}
            if status == "model_failure":
                coverage = {metric: 0.0 if "coverage" in metric else None for metric in METRICS}
                row.update(baseline=coverage, corrected=coverage)
            rows.append(row)
            continue
        before = {metric: baseline[metric] for metric in METRICS}
        references = clean_reference(raw, corrected)
        generated = predictions[corrected]
        assert references and generated
        if verify_baseline:
            checked = evaluate(generated, references)
            for metric in METRICS:
                a, b = before[metric], checked[metric]
                if a is None or b is None:
                    assert a is b, (index, metric, a, b)
                else:
                    assert np.isclose(a, b, atol=1e-9, rtol=0), (index, metric, a, b)
        seed = int.from_bytes(hashlib.sha256(f"{SEED}:{index}".encode()).digest()[:4], "little")
        updated, status, evaluations, acceptance = correct(generated, seed)
        after = before.copy() if updated is generated else evaluate(updated, references)
        rows.append({"csv_row": index, "smiles": corrected, "status": status,
                     "generated": len(generated), "references": len(references),
                     "energy_evaluations": evaluations, "acceptance": acceptance,
                     "baseline": before, "corrected": after})
    write_json(output, rows)
    return shard_name, rows


def load_jobs(requested):
    jobs = {}
    with (WORKSPACE / "torsional-diffusion/data/DRUGS/test_smiles_corrected.csv").open() as source:
        for index, row in enumerate(csv.DictReader(source), start=1):
            start = ((index - 1) // 20) * 20
            shard_name = f"{start+1:04d}-{start+20:04d}"
            jobs.setdefault(shard_name, []).append((index, row["smiles"], row["corrected_smiles"]))
    if requested < 1000:
        # Lock a simple random sample of rows before reading any geometry or outcomes.
        chosen = set(random.Random(SEED).sample(range(1, 1001), requested))
        jobs = {key: [row for row in rows if row[0] in chosen] for key, rows in jobs.items()}
        jobs = {key: rows for key, rows in jobs.items() if rows}
    assert sum(map(len, jobs.values())) == requested
    return jobs


def summarize(rows):
    from collections import Counter
    rng = np.random.default_rng(SEED)
    summary = {}
    for metric in METRICS:
        pairs = [(r["baseline"][metric], r["corrected"][metric])
                 for r in rows if "baseline" in r and r["baseline"][metric] is not None
                 and r["corrected"][metric] is not None]
        if not pairs:
            continue
        x, y = np.array(pairs).T
        scale = 100 if "coverage" in metric else 1
        difference = (y - x) * scale
        draws = rng.integers(len(x), size=(10000, len(x)))
        intervals = np.quantile(difference[draws].mean(axis=1), (0.025, 0.975))
        summary[metric] = {"paired_molecules": len(x), "baseline_mean": float(x.mean() * scale),
                           "corrected_mean": float(y.mean() * scale),
                           "baseline_median": float(np.median(x) * scale),
                           "corrected_median": float(np.median(y) * scale),
                           "mean_difference": float(difference.mean()), "ci95": intervals.tolist()}
    return {"rows_processed": len(rows), "status_counts": dict(Counter(r["status"] for r in rows)),
            "energy_evaluations": sum(r.get("energy_evaluations", 0) for r in rows),
            "proposals_per_chain": BUDGET, "coverage_threshold_angstrom": THRESHOLD,
            "metrics": summary, "rows": sorted(rows, key=lambda r: r["csv_row"])}


def main():
    global REFERENCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1000, choices=range(1, 1001), metavar="N")
    parser.add_argument("--workers", default=3, type=int)
    parser.add_argument("--verify-baseline", action="store_true")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.warning")
    torch.set_num_threads(1)
    jobs = load_jobs(args.rows)
    REFERENCE = read_pickle(TRUTH)
    output = ROOT / f"rows_{args.rows}_matched"
    shards = output / "shards"
    shards.mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_shard, key, values, shards, args.verify_baseline) for key, values in jobs.items()]
        for future in as_completed(futures):
            key, batch = future.result()
            rows.extend(batch)
            print(f"{key}: {len(rows)}/{args.rows}", flush=True)
    summary = summarize(rows)
    write_json(output / "results.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
