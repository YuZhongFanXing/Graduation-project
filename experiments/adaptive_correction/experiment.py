"""Fixed-geometry Boltzmann references and paired correction experiments."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolTransforms
from scipy.spatial.distance import jensenshannon
from scipy.special import logsumexp
from scipy.stats import qmc, rankdata
import torch
import yaml

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
SOURCE = WORKSPACE / "torsional-diffusion"
TABLE = SOURCE / "data/DRUGS/test_smiles_corrected.csv"
MODEL = WORKSPACE / "assets/models/torsional-diffusion/drugs_default"
BINS = np.linspace(-180, 180, 37)
KT = 0.00198720425864083 * 300
BUDGETS = (8, 20, 40)
SEEDS = tuple(range(2026, 2036))
SAMPLES = 512
PROBE = 4
PROPOSAL_SIGMA = np.deg2rad(30)
sys.path.insert(0, str(SOURCE))

from utils.featurization import drugs_types, featurize_mol
from utils.torsion import get_transformation_mask, modify_conformer


def write_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_arrays(path, **arrays):
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def periodic(value):
    return (value + np.pi) % (2 * np.pi) - np.pi


class Geometry:
    def __init__(self, mol):
        self.mol = mol
        self.data = featurize_mol(mol, "drugs")
        edge_mask, self.data.mask_rotate = get_transformation_mask(self.data)
        self.data.edge_mask = torch.as_tensor(edge_mask)
        self.edges = self.data.edge_index.T[self.data.edge_mask]
        self.dimension = len(self.edges)
        self.coordinates = mol.GetConformer().GetPositions()
        self.dihedrals = []
        self.dihedral_rotors = []
        for index, (u, v) in enumerate(self.edges.tolist()):
            left = [a.GetIdx() for a in mol.GetAtomWithIdx(u).GetNeighbors()
                    if a.GetAtomicNum() > 1 and a.GetIdx() != v]
            right = [a.GetIdx() for a in mol.GetAtomWithIdx(v).GetNeighbors()
                     if a.GetAtomicNum() > 1 and a.GetIdx() != u]
            if left and right:
                self.dihedrals.append((min(left), u, v, min(right)))
                self.dihedral_rotors.append(index)
        properties = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        self.field = AllChem.MMFFGetMoleculeForceField(mol, properties)
        conformer = mol.GetConformer()
        self.offsets = np.array([rdMolTransforms.GetDihedralRad(conformer, *quad)
                                 for quad in self.dihedrals])
        self.directions = self.validate()

    def rotate(self, torsions):
        coords = np.broadcast_to(self.coordinates, (len(torsions), *self.coordinates.shape)).copy()
        for rotor, ((u, v), mask) in enumerate(zip(self.edges.tolist(), self.data.mask_rotate)):
            origin = coords[:, v:v + 1]
            axis = coords[:, u:u + 1] - origin
            axis /= np.linalg.norm(axis, axis=2, keepdims=True)
            relative = coords[:, mask] - origin
            angle = torsions[:, rotor, None, None]
            sine, cosine = np.sin(angle), np.cos(angle)
            projection = (relative * axis).sum(axis=2, keepdims=True) * axis
            coords[:, mask] = origin + relative * cosine + np.cross(axis, relative) * sine + projection * (1 - cosine)
        return coords

    def validate(self):
        test = np.vstack([np.eye(self.dimension) * 0.31,
                          np.random.default_rng(0).uniform(-np.pi, np.pi, (3, self.dimension))])
        actual = self.rotate(test)
        conformer = Chem.Conformer(self.mol.GetConformer())
        measured = []
        for torsions, positions in zip(test, actual):
            upstream = modify_conformer(self.coordinates.copy(), self.edges, self.data.mask_rotate,
                                        torsions, as_numpy=True)
            np.testing.assert_allclose(positions, upstream, atol=1e-10, rtol=0)
            for index, position in enumerate(positions):
                conformer.SetAtomPosition(index, position)
            measured.append([rdMolTransforms.GetDihedralRad(conformer, *quad)
                             for quad in self.dihedrals])
        measured = np.array(measured)
        directions = np.sign(periodic(measured[self.dihedral_rotors, np.arange(len(self.dihedrals))]
                                      - self.offsets))
        predicted = self.offsets + test[:, self.dihedral_rotors] * directions
        np.testing.assert_allclose(periodic(measured - predicted), 0, atol=1e-9, rtol=0)
        return directions

    def angles(self, torsions):
        return np.rad2deg(periodic(self.offsets + torsions[:, self.dihedral_rotors] * self.directions))

    def energy(self, torsions):
        coordinates = self.rotate(torsions).reshape(len(torsions), -1)
        energies = np.fromiter((self.field.CalcEnergy(position) for position in coordinates.tolist()),
                               dtype=float, count=len(torsions))
        if not np.all(np.isfinite(energies)):
            raise ValueError("MMFF94s returned a nonfinite energy")
        return energies


def distributions(angles, weights=None):
    weights = np.ones(len(angles)) if weights is None else weights
    histograms = np.stack([np.histogram(column, BINS, weights=weights)[0] for column in angles.T])
    histograms /= histograms.sum(axis=1, keepdims=True)
    states = np.stack([histograms[:, :6].sum(1) + histograms[:, 30:].sum(1),
                       histograms[:, 6:18].sum(1), histograms[:, 18:30].sum(1)], axis=1)
    return histograms, states


def gaps(left, right):
    return (float(jensenshannon(left[0], right[0], axis=1, base=2).max()),
            float(np.abs(left[1] - right[1]).max()))


def integrate(geometry, max_power):
    start = perf_counter()
    engines = [qmc.Sobol(geometry.dimension, scramble=True, seed=7000 + index) for index in range(4)]
    accumulators = np.full((4, len(geometry.dihedrals), len(BINS) - 1), -np.inf)
    previous = None
    for power in range(16, max_power + 1):
        for index, engine in enumerate(engines):
            new_power = power if power == 16 else power - 1
            points = engine.random_base2(new_power)
            for offset in range(0, len(points), 2048):
                angles = points[offset:offset + 2048] * (2 * np.pi) - np.pi
                log_weights = -geometry.energy(angles) / KT
                bins = np.searchsorted(BINS, geometry.angles(angles), side="right") - 1
                for rotor, column in enumerate(bins.T):
                    np.logaddexp.at(accumulators[index, rotor], column, log_weights)
        pooled_log = logsumexp(accumulators, axis=0)
        pooled = np.exp(pooled_log - logsumexp(pooled_log, axis=1, keepdims=True))
        independent = np.exp(accumulators - logsumexp(accumulators, axis=2, keepdims=True))
        def pack(histogram):
            state = np.column_stack((histogram[:, :6].sum(1) + histogram[:, 30:].sum(1),
                                     histogram[:, 6:18].sum(1), histogram[:, 18:30].sum(1)))
            return histogram, state
        current = pack(pooled)
        between = np.max([gaps(pack(row), current) for row in independent], axis=0)
        across = gaps(previous, current) if previous is not None else (np.inf, np.inf)
        print(f"2^{power}: between={between.round(5)}, refinement={np.round(across, 5)}", flush=True)
        if np.all(between < (0.03, 0.01)) and np.all(np.array(across) < (0.03, 0.01)):
            return {"histogram": current[0].tolist(), "states": current[1].tolist(), "power": power,
                    "between_scrambles": between.tolist(), "refinement": list(across),
                    "seconds": perf_counter() - start}
        previous = current
    return None


def candidates(dimension, excluded_smiles=()):
    seen = set(excluded_smiles)
    with TABLE.open() as source:
        for row, item in enumerate(csv.DictReader(source), start=1):
            smiles = item["corrected_smiles"]
            if smiles in seen:
                continue
            seen.add(smiles)
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
                continue
            mol = Chem.AddHs(mol)
            if any(atom.GetSymbol() not in drugs_types for atom in mol.GetAtoms()):
                continue
            rotors = [bond for bond in mol.GetBonds() if not bond.IsInRing()
                      and min(bond.GetBeginAtom().GetDegree(), bond.GetEndAtom().GetDegree()) > 1]
            if len(rotors) != dimension or not all(
                bond.GetBondType() == Chem.BondType.SINGLE for bond in rotors
            ) or not AllChem.MMFFHasAllMoleculeParams(mol):
                continue
            if not any(all(any(neighbor.GetAtomicNum() > 1 and neighbor.GetIdx() != partner.GetIdx()
                               for neighbor in atom.GetNeighbors())
                           for atom, partner in (ends, ends[::-1]))
                       for ends in ((bond.GetBeginAtom(), bond.GetEndAtom()) for bond in rotors)):
                continue
            yield row, smiles, mol


def prepare_reference(output_root, dimension, row, smiles, mol, max_power):
    directory = output_root / "molecules" / f"d{dimension}-row{row:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "reference.json"
    exclusion = directory / "excluded.json"
    if path.exists():
        return path, None
    if exclusion.exists():
        return None, json.loads(exclusion.read_text())["reason"]

    print(directory.name, smiles, flush=True)
    embed = AllChem.ETKDGv3()
    embed.randomSeed = 2026
    if AllChem.EmbedMolecule(mol, embed) != 0 or AllChem.MMFFOptimizeMolecule(
        mol, mmffVariant="MMFF94s", maxIters=1000
    ) != 0:
        result = None
        reason = "Embedding or optimization failed"
    else:
        geometry = Geometry(mol)
        assert geometry.dimension == dimension
        result = integrate(geometry, max_power)
        reason = f"Reference convergence thresholds failed at 2^{max_power} per scramble"
    if result is None:
        write_json(exclusion, {"row": row, "smiles": smiles, "reason": reason})
        return None, reason

    Chem.MolToMolFile(mol, str(directory / "fixed_geometry.sdf"))
    # The SDF is for inspection. This array preserves full integration precision.
    save_arrays(directory / "geometry.npz", coordinates=geometry.coordinates)
    write_json(path, {**result, "row": row, "smiles": smiles, "dimension": dimension,
                      "dihedrals": geometry.dihedrals, "bins_degrees": BINS.tolist()})
    return path, None


def prepare(dimension, max_power, *, output_root=ROOT, excluded_smiles=(), per_dimension=2):
    count = 0
    exclusions = []
    for row, smiles, mol in candidates(dimension, excluded_smiles):
        path, _ = prepare_reference(output_root, dimension, row, smiles, mol, max_power)
        if path is None:
            exclusions.append(f"d{dimension}-row{row:04d}")
        else:
            count += 1
        if count == per_dimension:
            print(f"Prepared {count} dimension-{dimension} references, exclusions: {exclusions}", flush=True)
            return
    raise RuntimeError(f"Found only {count} converged dimension-{dimension} references")


def metropolis(geometry, initial, budget, seed, *, round_history=None):
    start = perf_counter()
    initial = periodic(initial)
    energies = geometry.energy(initial)
    # Each chain gets the same proposal and uniform sequence across the three policies.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 10]))
    spread = (budget - PROBE) // 2
    shape = (budget + spread, len(initial))
    proposals = rng.normal(0, PROPOSAL_SIGMA, (*shape, initial.shape[1]))
    log_uniform = np.log(rng.random(shape))
    if round_history is not None:
        extra = PROBE + 2 * (budget - PROBE) - shape[0]
        proposals = np.concatenate((proposals, rng.normal(0, PROPOSAL_SIGMA, (extra, *initial.shape))))
        log_uniform = np.concatenate((log_uniform, np.log(rng.random((extra, len(initial))))))
    current, current_energy = initial.copy(), energies.copy()
    accepted = np.zeros(len(initial), dtype=int)

    def step(torsions, energy, acceptances, indices, index):
        proposed = periodic(torsions[indices] + proposals[index, indices])
        trial = geometry.energy(proposed)
        keep = log_uniform[index, indices] < (energy[indices] - trial) / KT
        chosen = indices[keep]
        torsions[chosen] = proposed[keep]
        energy[chosen] = trial[keep]
        acceptances[chosen] += 1

    all_indices = np.arange(len(initial))
    for index in range(PROBE):
        step(current, current_energy, accepted, all_indices, index)
    common_seconds = perf_counter() - start
    result = {}
    methods = ("fixed", "adaptive", "random") if round_history is None else (
        "fixed", "adaptive", "round_random", "round_adaptive"
    )
    for method in methods:
        start = perf_counter()
        torsions, energy, acceptances = current.copy(), current_energy.copy(), accepted.copy()
        allocation = np.full(len(initial), budget, dtype=int)
        assignment_rng = np.random.default_rng(np.random.SeedSequence([seed, 20]))
        evaluations = len(initial) * (1 + PROBE)
        if method.startswith("round_"):
            if len(initial) % 2 or (budget - PROBE) % 4:
                raise ValueError("Four rounds require an even chain count and a divisible remaining budget")
            allocation.fill(PROBE)
            steps_per_round = (budget - PROBE) // 2
            rejection_rate = 1 - accepted / PROBE
            selected = []
            for _ in range(4):
                order = assignment_rng.permutation(len(initial))
                if method == "round_adaptive":
                    priority = rankdata(energy) + rankdata(rejection_rate)
                    order = order[np.argsort(-priority[order], kind="stable")]
                active = order[:len(initial) // 2]
                selected.append(active)
                previously_accepted = acceptances[active].copy()
                for _ in range(steps_per_round):
                    step(torsions, energy, acceptances, active, allocation[active])
                    allocation[active] += 1
                    evaluations += len(active)
                rejection_rate[active] = 1 - (acceptances[active] - previously_accepted) / steps_per_round
            round_history[method] = np.stack(selected)
        elif method != "fixed":
            order = assignment_rng.permutation(len(initial))
            if method == "adaptive":
                score = (rankdata(current_energy) + rankdata(PROBE - accepted)) / (2 * len(initial))
                order = order[np.argsort(-score[order], kind="stable")]
            allocation[order[:len(initial) // 2]] += spread
            allocation[order[len(initial) // 2:]] -= spread
        if not method.startswith("round_"):
            for index in range(PROBE, int(allocation.max())):
                active = np.flatnonzero(allocation > index)
                step(torsions, energy, acceptances, active, index)
                evaluations += len(active)
        assert evaluations == len(initial) * (1 + budget)
        result[method] = (torsions, allocation, evaluations, int(acceptances.sum()) / allocation.sum(),
                          common_seconds + perf_counter() - start)
    return result


def load_geometry(directory, reference):
    mol = Chem.AddHs(Chem.MolFromSmiles(reference["smiles"]))
    conformer = Chem.Conformer(mol.GetNumAtoms())
    with np.load(directory / "geometry.npz") as arrays:
        for index, coordinates in enumerate(arrays["coordinates"]):
            conformer.SetAtomPosition(index, coordinates)
    mol.AddConformer(conformer)
    return Geometry(mol)


def run(validation=False, dimensions=None, *, output_root=ROOT, reference_root=None,
        reuse_initial=False, round_policies=False, per_dimension=2, seeds=SEEDS, reference_paths=None):
    os.chdir(SOURCE)
    torch.set_num_threads(2)
    np.random.seed(0)
    if validation:
        folder = WORKSPACE / "debug/butane_baseline_cuda"
        baseline = json.loads((folder / "results.json").read_text())
        mol = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
        embed = AllChem.ETKDGv3()
        embed.randomSeed = 2026
        assert AllChem.EmbedMolecule(mol, embed) == 0
        assert AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s") == 0
        geometry = Geometry(mol)
        with np.load(folder / "samples_2026.npz") as saved:
            initial = saved["initial"]
            angle = geometry.angles(initial).ravel()
            np.testing.assert_allclose(periodic(np.deg2rad(angle - saved["initial_dihedral_deg"])), 0, atol=1e-6)
        expected_hist, expected_states = distributions(angle[:, None])
        np.testing.assert_allclose(expected_states[0], baseline["runs"][0]["uncorrected"]["state_probabilities"])
        np.testing.assert_allclose(jensenshannon(expected_hist[0], baseline["reference_histogram"], base=2),
                                   baseline["runs"][0]["uncorrected"]["js_distance"])
        for budget in BUDGETS:
            history = {} if round_policies else None
            policies = metropolis(geometry, initial, budget, 2026, round_history=history)
            for method, (torsions, allocation, count, accepted, seconds) in policies.items():
                assert np.abs(torsions).max() <= np.pi
                assert count == len(initial) * (1 + budget)
                assert allocation.mean() == budget
                assert 0 <= accepted <= 1 and seconds > 0
                if method == "fixed":
                    assert np.all(allocation == budget)
                if history and method in history:
                    selected = history[method]
                    assert selected.shape == (4, len(initial) // 2)
                    assert all(len(np.unique(row)) == len(row) for row in selected)
                    steps = PROBE + ((budget - PROBE) // 2) * np.bincount(
                        selected.ravel(), minlength=len(initial))
                    np.testing.assert_array_equal(steps, allocation)
            if round_policies:
                baseline_policies = metropolis(geometry, initial, budget, 2026)
                for method in ("fixed", "adaptive"):
                    for old, new in zip(baseline_policies[method][:4], policies[method][:4]):
                        np.testing.assert_array_equal(old, new)
        print("Butane acceptance checks passed", flush=True)
        return

    if not reuse_initial:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU unavailable")
        from diffusion.sampling import embed_seeds, perturb_seeds, sample
        from utils.utils import get_model
        from types import SimpleNamespace

        config = SimpleNamespace(**yaml.safe_load((MODEL / "model_parameters.yml").read_text()))
        network = get_model(config)
        network.load_state_dict(torch.load(MODEL / "best_model.pt", weights_only=True, map_location="cpu"))
        network.to("cuda").requires_grad_(False).eval()

    if reference_paths is None:
        paths = sorted(((reference_root or output_root) / "molecules").glob("*/reference.json"))
        dimensions = dimensions or (2, 3, 4)
        paths = [path for path in paths if int(path.parent.name[1]) in dimensions]
        for dimension in dimensions:
            count = sum(int(path.parent.name[1]) == dimension for path in paths)
            if count != per_dimension:
                raise RuntimeError(f"Dimension {dimension}: expected {per_dimension} ready references, found {count}")
    else:
        paths = reference_paths
    for path in paths:
        source_directory = path.parent
        directory = output_root / "molecules" / source_directory.name
        directory.mkdir(parents=True, exist_ok=True)
        reference = json.loads(path.read_text())
        if directory != source_directory:
            write_json(directory / "reference.json", reference)
        geometry = load_geometry(source_directory, reference)
        for seed in seeds:
            metrics = directory / f"seed-{seed}.json"
            if metrics.is_file() and metrics.with_suffix(".npz").is_file():
                continue
            if reuse_initial:
                source_metrics = source_directory / metrics.name
                original = json.loads(source_metrics.read_text())
                with np.load(source_metrics.with_suffix(".npz")) as samples:
                    initial = samples["initial"]
                diffusion_seconds = original["records"][0]["diffusion_seconds"]
                gpu, torch_version = original["gpu"], original["torch"]
            else:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.synchronize()
                start = perf_counter()
                mol = geometry.mol
                conformers, _ = embed_seeds(mol, geometry.data, SAMPLES, single_conf=True,
                                            seed_confs={reference["smiles"]: [mol]})
                conformers = sample(perturb_seeds(conformers), network, config.sigma_max, config.sigma_min,
                                    steps=20, batch_size=32)
                torch.cuda.synchronize()
                diffusion_seconds = perf_counter() - start
                initial = np.stack([conf.total_perturb for conf in conformers])
                np.testing.assert_allclose(geometry.rotate(initial), np.stack([conf.pos.numpy() for conf in conformers]),
                                           atol=2e-4, rtol=0)
                gpu, torch_version = torch.cuda.get_device_name(), torch.__version__
            saved = {"initial": initial}
            records = []
            def record(method, budget, torsions, count, acceptance, correction_seconds):
                hist, states = distributions(geometry.angles(torsions))
                js = jensenshannon(hist, np.asarray(reference["histogram"]), axis=1, base=2)
                error = np.abs(states - np.asarray(reference["states"]))
                records.append({"method": method, "budget": budget, "energy_evaluations": count,
                                "accepted_fraction": acceptance, "diffusion_seconds": diffusion_seconds,
                                "correction_seconds": correction_seconds,
                                "total_seconds": diffusion_seconds + correction_seconds,
                                "js_distance": float(js.mean()), "state_mae": float(error.mean()),
                                "histogram": hist.tolist(), "state_probabilities": states.tolist()})
            record("uncorrected", 0, initial, 0, None, 0)
            for budget in BUDGETS:
                history = {} if round_policies else None
                for method, (torsions, allocation, count, acceptance, seconds) in metropolis(
                        geometry, initial, budget, seed, round_history=history).items():
                    saved[f"{method}_{budget}"] = torsions
                    saved[f"{method}_{budget}_steps"] = allocation
                    record(method, budget, torsions, count, acceptance, seconds)
                if history:
                    for method, selected in history.items():
                        saved[f"{method}_{budget}_rounds"] = selected
            save_arrays(metrics.with_suffix(".npz"), **saved)
            write_json(metrics, {"seed": seed, "gpu": gpu, "torch": torch_version,
                                 "samples": SAMPLES, "temperature_kelvin": 300, "records": records})
            print(f"{directory.name} seed {seed} | diffusion {diffusion_seconds:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "validate", "run"))
    parser.add_argument("--dimension", type=int, choices=(2, 3, 4))
    parser.add_argument("--dimensions", nargs="+", type=int, choices=(2, 3, 4))
    parser.add_argument("--max-power", type=int, choices=range(17, 23), default=22)
    options = parser.parse_args()
    RDLogger.DisableLog("rdApp.warning")
    if options.stage == "prepare":
        if options.dimension is None:
            parser.error("prepare requires --dimension")
        prepare(options.dimension, options.max_power)
    else:
        run(validation=options.stage == "validate", dimensions=options.dimensions)
