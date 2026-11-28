"""Compare frozen diffusion and fixed Metropolis correction on n-butane."""
import json
import os
import sys
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms
from scipy.spatial.distance import jensenshannon
from scipy.special import softmax

WORKSPACE = Path(__file__).resolve().parents[1]
SOURCE = WORKSPACE / "torsional-diffusion"
MODEL = WORKSPACE / "assets/models/torsional-diffusion/drugs_default"
SMILES = "CCCC"
TEMPERATURE = 300.0
KT = 0.00198720425864083 * TEMPERATURE  # kcal/mol
BINS = np.linspace(-180, 180, 37)
STATES = [-180, -120, 0, 120, 180]
SAMPLES = 128
DIFFUSION_STEPS = 20
CORRECTION_STEPS = 20
PROPOSAL_SIGMA = np.deg2rad(30)
SEEDS = (2026, 2027, 2028)


def histogram(values, bins, weights=None):
    counts = np.histogram(values, bins=bins, weights=weights)[0]
    return counts / counts.sum()


def state_probabilities(angles, weights=None):
    left, gauche_minus, gauche_plus, right = histogram(angles, STATES, weights)
    return np.array([left + right, gauche_minus, gauche_plus])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    options = parser.parse_args()
    output_name = "butane_baseline_cuda" if options.device == "cuda" else "butane_baseline"
    output = WORKSPACE / "debug" / output_name
    # Upstream resolves its torus lookup tables relative to the working directory.
    if options.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    device = torch.device(options.device)
    os.chdir(SOURCE)
    sys.path.insert(0, str(SOURCE))
    np.random.seed(0)  # Upstream estimates score normalization on import.
    from diffusion.sampling import embed_seeds, get_seed, perturb_seeds, sample
    from utils.torsion import modify_conformer
    from utils.utils import get_model

    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    with (MODEL / "model_parameters.yml").open() as config:
        args = SimpleNamespace(**yaml.safe_load(config))
    model = get_model(args)
    model.load_state_dict(torch.load(MODEL / "best_model.pt", map_location="cpu", weights_only=True))
    model.to(device).requires_grad_(False).eval()

    mol, data = get_seed(SMILES, dataset=args.dataset)
    params = AllChem.ETKDGv3()
    params.randomSeed = 2026
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError("Could not embed butane")
    if AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s") != 0:
        raise RuntimeError("Could not optimize the seed geometry")
    Chem.MolToMolFile(mol, str(output / "fixed_geometry.sdf"))
    seed_pos = mol.GetConformer().GetPositions()
    properties = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    field = AllChem.MMFFGetMoleculeForceField(mol, properties)
    edges = data.edge_index.T[data.edge_mask]
    central_bond = next(i for i, edge in enumerate(edges.tolist()) if set(edge) == {1, 2})
    conformer = Chem.Conformer(mol.GetConformer())

    def coordinates(torsions):
        return modify_conformer(seed_pos.copy(), edges, data.mask_rotate, torsions, as_numpy=True)

    def energy(torsions):
        value = field.CalcEnergy(coordinates(torsions).ravel().tolist())
        if not np.isfinite(value):
            raise RuntimeError("Nonfinite MMFF94s energy")
        return value

    seed_angle = rdMolTransforms.GetDihedralDeg(conformer, 0, 1, 2, 3)
    offset = np.zeros(len(edges))
    offset[central_bond] = np.pi / 6
    for atom, position in enumerate(coordinates(offset)):
        conformer.SetAtomPosition(atom, position)
    rotated_angle = rdMolTransforms.GetDihedralDeg(conformer, 0, 1, 2, 3)
    delta = (rotated_angle - seed_angle + 180) % 360 - 180
    np.testing.assert_allclose(abs(delta), 30, atol=1e-8, rtol=0)
    direction = np.sign(delta)
    rotated_mol = Chem.Mol(mol)
    rotated_mol.RemoveAllConformers()
    rotated_mol.AddConformer(conformer)
    direct_field = AllChem.MMFFGetMoleculeForceField(rotated_mol, properties)
    np.testing.assert_allclose(energy(offset), direct_field.CalcEnergy(), atol=1e-8, rtol=0)

    def dihedral(torsions):
        angle = seed_angle + direction * np.rad2deg(torsions[central_bond])
        return (angle + 180) % 360 - 180

    grids = []
    for factor in (2, 4):
        # Integrate over the two methyl torsions to obtain the central-bond marginal.
        resolution = [12 * factor] * len(edges)
        resolution[central_bond] = 72 * factor
        grid = [np.linspace(-np.pi, np.pi, n, endpoint=False) + np.pi / n for n in resolution]
        grid[central_bond] -= direction * np.deg2rad(seed_angle)
        energies = []
        angles = []
        for torsions in product(*grid):
            energies.append(energy(torsions))
            angles.append(dihedral(torsions))
        weights = softmax(-np.array(energies) / KT)
        grids.append((histogram(angles, BINS, weights), state_probabilities(angles, weights)))
        print(f"Integrated MMFF94s reference on grid {resolution}", flush=True)
    reference, reference_states = grids[-1]
    np.testing.assert_allclose(grids[0][1], reference_states, atol=0.005, rtol=0)

    def evaluate(torsions):
        angles = np.array([dihedral(row) for row in torsions])
        states = state_probabilities(angles)
        return angles, {
            "js_distance": float(jensenshannon(histogram(angles, BINS), reference, base=2)),
            "state_mae": float(np.abs(states - reference_states).mean()),
            "state_probabilities": states.tolist(),
        }

    runs = []
    for seed in SEEDS:
        np.random.seed(seed)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        start = perf_counter()
        conformers, _ = embed_seeds(mol, data, SAMPLES, single_conf=True, seed_confs={SMILES: [mol]})
        conformers = sample(
            perturb_seeds(conformers), model, args.sigma_max, args.sigma_min,
            steps=DIFFUSION_STEPS, batch_size=32,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        diffusion_seconds = perf_counter() - start
        initial = np.stack([conf.total_perturb for conf in conformers])
        for conf, row in zip(conformers, initial):
            np.testing.assert_allclose(coordinates(row), conf.pos.numpy(), atol=2e-4, rtol=0)

        start = perf_counter()
        corrected = initial.copy()
        current = np.array([energy(row) for row in corrected])
        accepted = 0
        for _ in range(CORRECTION_STEPS):
            proposal = (corrected + rng.normal(0, PROPOSAL_SIGMA, corrected.shape) + np.pi) % (2 * np.pi) - np.pi
            proposed = np.array([energy(row) for row in proposal])
            keep = np.log(rng.random(SAMPLES)) < (current - proposed) / KT
            corrected[keep] = proposal[keep]
            current[keep] = proposed[keep]
            accepted += int(keep.sum())
        correction_seconds = perf_counter() - start
        print(f"Seed {seed}: diffusion {diffusion_seconds:.2f}s, correction {correction_seconds:.2f}s", flush=True)
        initial_angles, uncorrected = evaluate(initial)
        corrected_angles, fixed = evaluate(corrected)
        np.savez_compressed(
            output / f"samples_{seed}.npz", initial=initial, corrected=corrected,
            initial_dihedral_deg=initial_angles, corrected_dihedral_deg=corrected_angles,
        )
        runs.append({
            "seed": seed,
            "uncorrected": {**uncorrected, "seconds": diffusion_seconds, "energy_evaluations": 0},
            "fixed_mh": {
                **fixed,
                "seconds": diffusion_seconds + correction_seconds,
                "correction_seconds": correction_seconds,
                "energy_evaluations": SAMPLES * (1 + CORRECTION_STEPS),
                "acceptance_rate": accepted / (SAMPLES * CORRECTION_STEPS),
            },
        })

    results = {
        "smiles": SMILES,
        "inference_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "force_field": "MMFF94s",
        "temperature_kelvin": TEMPERATURE,
        "samples_per_run": SAMPLES,
        "diffusion_steps": DIFFUSION_STEPS,
        "correction_steps": CORRECTION_STEPS,
        "proposal_sigma_degrees": 30,
        "state_order": ["anti", "gauche-", "gauche+"],
        "state_boundaries_deg": STATES,
        "reference_state_probabilities": reference_states.tolist(),
        "reference_grid_state_max_delta": float(np.abs(grids[0][1] - reference_states).max()),
        "reference_grid_js_distance": float(jensenshannon(grids[0][0], reference, base=2)),
        "reference_histogram_edges_deg": BINS.tolist(),
        "reference_histogram": reference.tolist(),
        "runs": runs,
    }
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
