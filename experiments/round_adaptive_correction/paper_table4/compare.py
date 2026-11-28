"""Compare correction and paper AIS against one shared, volume-adjusted target."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import os
from pathlib import Path
import pickle
import random
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolTransforms
from scipy.spatial.distance import jensenshannon
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from run import experiment as e
from ensemble_proposal import sample as ensemble_sample
from reference import integrate

SYS_SOURCE = e.SOURCE
TRUTH = e.TABLE.with_name("test_mols.pkl")
PANEL = ROOT / "panel.json"
SEEDS = tuple(range(2026, 2036))
SAMPLES = 32
BUDGET = 20
SIGMAS = (0.25, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)


def sampler():
    from paper_ais import sampler as implementation
    return implementation


class Target:
    """Adapt the source paper log-density to the existing Metropolis interface."""

    def __init__(self, geometry):
        self.geometry = geometry
        self.dimension = geometry.dimension
        self.dihedrals = geometry.dihedrals

    def angles(self, torsions):
        return self.geometry.angles(torsions)

    def energy(self, torsions):
        return -e.KT * self.geometry.log_target(torsions)


def lock_panel():
    if PANEL.is_file():
        return
    cohort = list(sampler().read_cohort())
    assert len(cohort) == 453
    selections = []
    for dimension in (3, 4):
        rows = []
        for smiles, mol in cohort:
            data = e.featurize_mol(mol, "drugs")
            mask, _ = e.get_transformation_mask(data)
            if int(mask.sum()) == dimension:
                rows.append(smiles)
        random.Random(4053 + dimension).shuffle(rows)
        selections.extend({"smiles": smiles, "dimension": dimension} for smiles in rows[:6])
    entries = [{"id": f"molecule-{index:02d}", **entry} for index, entry in enumerate(selections, 1)]
    e.write_json(PANEL, entries)
    print(f"Locked {len(entries)} molecules of 453, six each at 3 and 4 rotors", flush=True)


def tasks():
    with TRUTH.open("rb") as stream:
        truth = pickle.load(stream)
    return [(row, truth[row["smiles"]][0]) for row in json.loads(PANEL.read_text())]


def prepare(task):
    row, mol = task
    path = ROOT / row["id"] / "reference.json"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        geometry = sampler().PaperGeometry(mol)
        print(f"{row['id']} {row['dimension']} rotors: integrating", flush=True)
        reference = integrate(Target(geometry), 22, path.with_name("sobol-progress.npz")) if geometry.dihedrals else None
        reason = None
        if reference is None:
            reason = "reference integration did not converge" if geometry.dihedrals else "no measurable heavy-atom dihedral"
        e.write_json(path, {"converged": reference is not None, "reason": reason, "reference": reference})
    return row["id"], json.loads(path.read_text())["converged"]


def initialize():
    from argparse import Namespace
    from types import SimpleNamespace

    os.chdir(SYS_SOURCE)
    from diffusion.sampling import perturb_seeds, sample
    from utils.utils import get_model

    device = e.torch.device("cuda")
    config = SimpleNamespace(**yaml.safe_load((e.MODEL / "model_parameters.yml").read_text()))
    net = get_model(Namespace(**vars(config)))
    net.load_state_dict(e.torch.load(e.MODEL / "best_model.pt", weights_only=True, map_location="cpu"))
    net.to(device).requires_grad_(False).eval()
    for row, mol in tasks():
        path = ROOT / row["id"]
        path.mkdir(exist_ok=True)
        geometry = sampler().PaperGeometry(mol)
        for seed in SEEDS:
            output = path / f"initial-{seed}.npz"
            if output.is_file():
                continue
            np.random.seed(seed)
            e.torch.manual_seed(seed)
            conformers = [copy.deepcopy(geometry.data) for _ in range(SAMPLES)]
            for conformer in conformers:
                conformer.pos = e.torch.tensor(geometry.coordinates, dtype=e.torch.float32)
            outputs = sample(perturb_seeds(conformers), net, sigma_max=config.sigma_max,
                             sigma_min=config.sigma_min, steps=20, batch_size=32)
            initial = np.stack([conf.total_perturb for conf in outputs])
            np.testing.assert_allclose(geometry.rotate(initial), np.stack([conf.pos.numpy() for conf in outputs]),
                                       atol=2e-4, rtol=0)
            e.save_arrays(output, initial=initial)
        print(f"{row['id']}: initialized", flush=True)


def measures(geometry, reference, torsions, weights=None):
    return measures_angles(reference, geometry.angles(torsions), weights)


def measures_angles(reference, angles, weights=None):
    histogram, states = e.distributions(angles, weights)
    return {"js": float(jensenshannon(histogram, reference["histogram"], axis=1, base=2).mean()),
            "state_mae": float(np.abs(states - reference["states"]).mean())}


def angles_from_positions(geometry, positions):
    molecule = Chem.Mol(geometry.mol)
    conformer = molecule.GetConformer()
    measured = []
    for coordinates in np.asarray(positions, dtype=np.float64):
        for atom, point in enumerate(coordinates):
            conformer.SetAtomPosition(atom, point)
        measured.append([rdMolTransforms.GetDihedralRad(conformer, *quad)
                         for quad in geometry.dihedrals])
    return np.rad2deg(e.periodic(np.asarray(measured)))


def check_local_geometry(geometry, positions):
    graph_distances = Chem.GetDistanceMatrix(geometry.mol)
    pairs = np.transpose(np.nonzero(np.triu((graph_distances > 0) & (graph_distances <= 2), 1)))
    first, second = pairs.T
    original = np.linalg.norm(geometry.coordinates[first] - geometry.coordinates[second], axis=1)
    generated = np.linalg.norm(positions[:, first] - positions[:, second], axis=2)
    error = float(np.max(np.abs(generated - original)))
    if error > 2e-4:
        raise ValueError(f"BG samples changed bond lengths or bond angles by {error:.6g} A")
    return error


def evaluate(task):
    row, mol = task
    folder = ROOT / row["id"]
    reference = json.loads((folder / "reference.json").read_text())["reference"]
    if reference is None:
        return None
    geometry = sampler().PaperGeometry(mol)

    results = []
    for seed in SEEDS:
        with np.load(folder / f"initial-{seed}.npz") as arrays:
            initial = arrays["initial"]
        target = Target(geometry)
        corrected, evals, _, _ = ensemble_sample(target, initial, BUDGET, seed)
        assert evals == SAMPLES * (BUDGET + 1)
        fixed = e.metropolis(target, initial, BUDGET, seed)["fixed"][0]
        samples = {"uncorrected": measures(geometry, reference, initial),
                   "fixed": measures(geometry, reference, fixed),
                   "ensemble": measures(geometry, reference, corrected)}
        for sigma in SIGMAS:
            rng = np.random.default_rng(np.random.SeedSequence([seed, 311]))
            endpoints, weights, ais_evals = sampler().annealed_importance_sample(
                geometry, steps=BUDGET, sigma=sigma, sample_count=SAMPLES, rng=rng)
            assert ais_evals == evals
            samples[f"ais_{sigma:g}"] = {**measures(geometry, reference, endpoints, weights),
                                         "importance_ess": float(1 / np.square(weights).sum())}
        results.append({"seed": seed, "metrics": samples})
    return {**row, "runs": results}


def evaluate_cached(task):
    row, _ = task
    output = ROOT / row["id"] / "comparison.json"
    if output.is_file():
        return json.loads(output.read_text())
    result = evaluate(task)
    if result is not None:
        e.write_json(output, result)
    return result


def summarize(results):
    original = json.loads(PANEL.read_text())
    dimensions = np.array([row["dimension"] for row in results])
    groups = [np.flatnonzero(dimensions == dim) for dim in (3, 4)]
    if any(len(group) == 0 for group in groups):
        raise RuntimeError("A stratum has no converged reference")
    rng = np.random.default_rng(4067)
    indices = [rng.choice(g, size=(20000, len(g))) for g in groups]
    metrics = ("js", "state_mae")
    methods = tuple(results[0]["runs"][0]["metrics"])
    means = {}
    differences = {}
    for metric in metrics:
        by_method = {method: np.array([np.mean([run["metrics"][method][metric] for run in row["runs"]])
                                       for row in results]) for method in methods}
        means[metric] = {name: float(np.mean([x[g].mean() for g in groups])) for name, x in by_method.items()}
        differences[metric] = {}
        for method in methods:
            if method == "ensemble":
                continue
            paired = by_method["ensemble"] - by_method[method]
            replicates = np.mean([paired[index].mean(axis=1) for index in indices], axis=0)
            # Simultaneous intervals for the AIS proposal-width comparisons.
            alpha = .025 / len(SIGMAS) if method.startswith("ais_") else .025
            differences[metric][method] = {
                "ensemble_minus_method": float(np.mean([paired[g].mean() for g in groups])),
                "ci95": np.quantile(replicates, [.025, .975]).tolist(),
                "adjusted_ci": np.quantile(replicates, [alpha, 1 - alpha]).tolist(),
                "molecules_improved": int((paired < 0).sum()),
            }
    return {"sample_count": SAMPLES, "steps": BUDGET, "energy_evaluations": SAMPLES * (BUDGET + 1),
            "selected": len(original), "evaluated": len(results), "means": means,
            "excluded": {row["id"]: json.loads((ROOT / row["id"] / "reference.json").read_text())["reason"]
                         for row in original if row["id"] not in {r["id"] for r in results}},
            "paired_differences": differences, "per_molecule": results}


def compare_bg():
    existing = json.loads((ROOT / "comparison.json").read_text())
    targets = {row["id"]: mol for row, mol in tasks()}
    for row in existing["per_molecule"]:
        geometry = sampler().PaperGeometry(targets[row["id"]])
        folder = ROOT / row["id"]
        reference = json.loads((folder / "reference.json").read_text())["reference"]
        samples_dir = ROOT / "official_bg" / "panel" / row["id"]
        for run in row["runs"]:
            path = samples_dir / f"seed-{run['seed']}.npz"
            with np.load(path) as arrays:
                positions, weights = arrays["positions"], arrays["weights"]
                if (positions.shape != (SAMPLES, len(geometry.coordinates), 3)
                        or weights.shape != (SAMPLES,) or not np.all(np.isfinite(positions))
                        or not np.all(np.isfinite(weights)) or not np.isclose(weights.sum(), 1)):
                    raise ValueError(f"Invalid official BG samples: {path}")
                local_error = check_local_geometry(geometry, positions)
                run["metrics"]["paper_bg_300K"] = {
                    **measures_angles(reference, angles_from_positions(geometry, positions), weights),
                    "importance_ess": float(1 / np.square(weights).sum()),
                    "max_local_geometry_error_angstrom": local_error,
                }
    summary = summarize(existing["per_molecule"])
    summary["boltzmann_generator_cost"] = {
        "energy_evaluations": SAMPLES, "full_divergence_model_forwards_per_batch": "20 * (1 + rotors)",
    }
    summary["ensemble_initialization_model_forwards_per_batch"] = 20
    e.write_json(ROOT / "comparison_with_bg.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "reference", "initialize", "compare", "compare-bg"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    e.RDLogger.DisableLog("rdApp.warning")
    if args.stage == "lock":
        lock_panel()
    elif args.stage == "initialize":
        initialize()
    elif args.stage == "compare-bg":
        compare_bg()
    else:
        jobs = tasks()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            if args.stage == "reference":
                for molecule, converged in pool.map(prepare, jobs):
                    print(molecule, "reference converged:", converged, flush=True)
            else:
                results = []
                for row in pool.map(evaluate_cached, jobs):
                    if row is not None:
                        results.append(row)
                        print(row["id"], "evaluated", flush=True)
                e.write_json(ROOT / "comparison.json", summarize(results))


if __name__ == "__main__":
    main()
