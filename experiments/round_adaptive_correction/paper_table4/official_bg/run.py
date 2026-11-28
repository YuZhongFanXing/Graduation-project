"""Reproduce the authors' 300 K Boltzmann generator evaluation."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
TABLE4 = HERE.parent
STUDY = TABLE4.parent
sys.path.insert(0, str(STUDY / "paper_ais"))
from sampler import PAPER_KT_300, read_cohort
from experiment import SOURCE, save_arrays, write_json

STEPS = 20
SAMPLES = 32
SEEDS = tuple(range(2026, 2036))
PAPER_ESS = 4.68


def evaluate(smiles, source_mol, seed, model, config):
    from diffusion.sampling import perturb_seeds, populate_likelihood, pyg_to_mol, sample
    import torch
    from utils.featurization import featurize_mol
    from utils.torsion import get_transformation_mask

    start = perf_counter()
    mol = copy.deepcopy(source_mol)
    data = featurize_mol(mol, "drugs")
    mask, data.mask_rotate = get_transformation_mask(data)
    data.edge_mask = torch.tensor(mask)
    data.pos = mol.GetConformers()[0].GetPositions()
    data.mol = mol
    np.random.seed(seed)
    torch.manual_seed(seed)
    batch = [copy.deepcopy(data) for _ in range(SAMPLES)]
    generated = sample(perturb_seeds(batch), model, steps=STEPS, ode=True,
                       sigma_max=config["sigma_max"], sigma_min=config["sigma_min"],
                       likelihood=config["likelihood"])

    mol.RemoveAllConformers()
    log_weights = []
    for conformer in generated:
        out = pyg_to_mol(mol, conformer, mmff=False, rmsd=False)
        populate_likelihood(out, conformer, water=False, xtb=None)
        log_weights.append(-out.mmff_energy / PAPER_KT_300 - out.euclidean_dlogp)
    log_weights = np.array(log_weights)
    weights = np.exp(log_weights - log_weights.max())
    weights /= weights.sum()
    dimensions = len(data.mask_rotate)
    result = {
        "smiles": smiles, "seed": seed, "rotors": dimensions,
        "importance_ess": float(1 / np.square(weights).sum()),
        "energy_calls": SAMPLES,
        "network_forwards_per_batch": STEPS * (1 + dimensions),
        "elapsed_seconds": perf_counter() - start,
    }
    arrays = {
        "positions": np.stack([np.asarray(x.pos) for x in generated]),
        "torsions": np.stack([x.total_perturb for x in generated]),
        "weights": weights, "log_weights": log_weights,
    }
    if not all(np.all(np.isfinite(value)) for value in arrays.values()):
        raise ValueError(f"Nonfinite sample for {smiles!r}, seed {seed}")
    return result, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-only", action="store_true")
    args = parser.parse_args()
    os.chdir(SOURCE)
    import torch
    from rdkit import RDLogger
    from utils.utils import get_model

    RDLogger.DisableLog("rdApp.warning")
    torch.set_num_threads(1)
    root = TABLE4 / "checkpoints"
    ckpt_dir = root / "boltz_T300"
    checkpoint = ckpt_dir / "best_model.pt"
    original = root / "drugs_seed_boltz" / "model_parameters.yml"
    model = get_model(argparse.Namespace(**yaml.safe_load(original.read_text())))
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    model.to("cuda").eval().requires_grad_(False)
    config = yaml.safe_load((ckpt_dir / "model_parameters.yml").read_text())
    if (config["temp"], config["likelihood"]) != (300, "full"):
        raise ValueError("Expected the official 300 K full-likelihood checkpoint")

    cohort = dict(read_cohort())
    if len(cohort) != 453:
        raise ValueError(f"Expected 453 paper test molecules, found {len(cohort)}")
    panel = json.loads((TABLE4 / "panel.json").read_text())
    panel_ids = {row["smiles"]: row["id"] for row in panel}
    full = HERE / "molecules"
    full.mkdir(exist_ok=True)
    panel_root = HERE / "panel"
    panel_root.mkdir(exist_ok=True)
    indices = {smiles: index for index, smiles in enumerate(cohort)}

    for row in panel:
        name, smiles = row["id"], row["smiles"]
        out = panel_root / name
        out.mkdir(exist_ok=True)
        for seed in SEEDS:
            data_path = out / f"seed-{seed}.npz"
            result_path = out / f"seed-{seed}.json"
            if data_path.is_file() and result_path.is_file():
                continue
            result, arrays = evaluate(smiles, cohort[smiles], seed, model, config)
            save_arrays(data_path, **arrays)
            write_json(result_path, result)
        checkpoint_path = full / f"{indices[smiles]:03d}.json"
        if not checkpoint_path.is_file():
            write_json(checkpoint_path, json.loads((out / f"seed-{SEEDS[0]}.json").read_text()))
        print(f"{name}: {len(SEEDS)} decoded seeds", flush=True)

    if args.panel_only:
        return
    rows = []
    for index, (smiles, mol) in enumerate(cohort.items()):
        path = full / f"{index:03d}.json"
        if not path.is_file():
            result, _ = evaluate(smiles, mol, SEEDS[0], model, config)
            write_json(path, result)
        result = json.loads(path.read_text())
        if result["smiles"] != smiles or result["seed"] != SEEDS[0]:
            raise ValueError(f"Mismatched resumed record {path}")
        rows.append(result)
        if len(rows) % 25 == 0 or len(rows) == len(cohort):
            print(f"{len(rows)}/{len(cohort)} molecules", flush=True)
    scores = np.array([row["importance_ess"] for row in rows])
    summary = {
        "temperature_k": 300, "model_steps": STEPS, "samples_per_molecule": SAMPLES,
        "paper_median_importance_ess": PAPER_ESS, "molecule_count": len(rows),
        "mean_importance_ess": float(np.mean(scores)),
        "median_importance_ess": float(np.median(scores)),
        "seed": SEEDS[0], "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "panel_ids": panel_ids, "per_molecule": rows,
    }
    write_json(HERE / "results.json", summary)
    print(f"Median ESS {summary['median_importance_ess']:.6f}, paper {PAPER_ESS}", flush=True)


if __name__ == "__main__":
    main()
