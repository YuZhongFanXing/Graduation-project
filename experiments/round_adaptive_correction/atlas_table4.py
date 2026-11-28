"""Locked fixed-geometry Boltzmann benchmark for diffusion-atlas proposals."""

import argparse
import copy
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
from rdkit import RDLogger

import atlas_sampler
from atlas_configs import CONFIGS, settings
sys.path.insert(0, str(Path(__file__).resolve().parent / "paper_table4"))
from paper_table4 import compare as previous
from paper_table4.reference import integrate


ROOT = Path(__file__).resolve().parent / "atlas" / "table4"
PANEL = ROOT / "panel.json"
SEEDS = previous.SEEDS
SAMPLES = previous.SAMPLES
BUDGET = previous.BUDGET


class Target:
    def __init__(self, geometry):
        self.geometry = geometry

    def log_density(self, torsions, indices):
        return self.geometry.log_target(torsions)


def lock_panel():
    if PANEL.is_file():
        existing = json.loads(PANEL.read_text())
        if "candidates" in existing:
            return existing
    old = json.loads(previous.PANEL.read_text())
    old_smiles = {row["smiles"] for row in old}
    groups = {3: [], 4: []}
    for smiles, mol in previous.sampler().read_cohort():
        data = previous.e.featurize_mol(mol, "drugs")
        mask, _ = previous.e.get_transformation_mask(data)
        dimension = int(mask.sum())
        if dimension in groups and smiles not in old_smiles:
            groups[dimension].append(smiles)
    if any(len(rows) < 30 for rows in groups.values()):
        raise ValueError("Insufficient independent 3/4-rotor confirm molecules")
    candidates = []
    for dimension, rows in groups.items():
        random.Random(4053 + dimension).shuffle(rows)
        candidates.extend({"id": f"confirm-{dimension}-{i:02d}", "smiles": smiles,
                           "dimension": dimension} for i, smiles in enumerate(rows, 1))
    confirm = [row for row in candidates if int(row["id"].split("-")[-1]) <= 30]
    panel = {"pilot": old, "confirm": confirm, "candidates": candidates,
             "selection": "prelocked rotor strata and seed 4053; first 30 converged references per stratum"}
    ROOT.mkdir(parents=True, exist_ok=True)
    previous.e.write_json(PANEL, panel)
    return panel


def tasks(stage):
    import pickle

    panel = lock_panel()[stage]
    with previous.TRUTH.open("rb") as stream:
        truth = pickle.load(stream)
    return [(row, truth[row["smiles"]][0]) for row in panel]


def folder(row, stage):
    return ROOT / stage / row["id"]


def selected_tasks(stage, limit):
    candidates = tasks(stage)
    if limit is None:
        return candidates
    converged = [task for task in candidates
                 if json.loads((folder(task[0], stage) / "reference.json").read_text())["converged"]]
    return converged[:limit]


def reference(stage):
    jobs = tasks(stage) if stage == "pilot" else candidate_tasks()
    accepted = {3: [], 4: []}
    for row, mol in jobs:
        if stage == "confirm" and len(accepted[row["dimension"]]) == 30:
            continue
        path = folder(row, stage) / "reference.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            result = json.loads(path.read_text())
        else:
            if stage == "pilot":
                source = previous.ROOT / row["id"] / "reference.json"
                result = json.loads(source.read_text())
            else:
                geometry = previous.sampler().PaperGeometry(mol)
                result_value = integrate(previous.Target(geometry), 22,
                                         path.with_name("sobol-progress.npz")) if geometry.dihedrals else None
                result = {"converged": result_value is not None, "reference": result_value,
                          "reason": None if result_value is not None else "reference did not converge"}
            previous.e.write_json(path, result)
        print(f"{stage} {row['id']}: reference converged={result['converged']}", flush=True)
        if stage == "confirm" and result["converged"]:
            accepted[row["dimension"]].append(row)
    if stage == "confirm":
        if any(len(rows) != 30 for rows in accepted.values()):
            raise RuntimeError("Insufficient converged references to fill the locked confirm panel")
        panel = lock_panel()
        panel["confirm"] = [row for dimension in (3, 4) for row in accepted[dimension]]
        previous.e.write_json(PANEL, panel)


def candidate_tasks():
    import pickle

    with previous.TRUTH.open("rb") as stream:
        truth = pickle.load(stream)
    return [(row, truth[row["smiles"]][0]) for row in lock_panel()["candidates"]]


def initialize(stage):
    from argparse import Namespace
    from types import SimpleNamespace

    if stage == "pilot":
        for row in lock_panel()[stage]:
            path = folder(row, stage)
            path.mkdir(parents=True, exist_ok=True)
            for seed in SEEDS:
                output = path / f"initial-{seed}.npz"
                if not output.is_file():
                    source = previous.ROOT / row["id"] / f"initial-{seed}.npz"
                    with np.load(source) as data:
                        previous.e.save_arrays(output, initial=data["initial"])
        return
    os.chdir(previous.SYS_SOURCE)
    from diffusion.sampling import perturb_seeds, sample
    from utils.utils import get_model

    device = previous.e.torch.device("cuda")
    import yaml
    config = SimpleNamespace(**yaml.safe_load((previous.e.MODEL / "model_parameters.yml").read_text()))
    net = get_model(Namespace(**vars(config)))
    net.load_state_dict(previous.e.torch.load(previous.e.MODEL / "best_model.pt",
                                         weights_only=True, map_location="cpu"))
    net.to(device).requires_grad_(False).eval()
    for row, mol in tasks(stage):
        path = folder(row, stage)
        path.mkdir(parents=True, exist_ok=True)
        geometry = previous.sampler().PaperGeometry(mol)
        for seed in SEEDS:
            output = path / f"initial-{seed}.npz"
            if output.is_file():
                continue
            np.random.seed(seed)
            previous.e.torch.manual_seed(seed)
            conformers = [copy.deepcopy(geometry.data) for _ in range(SAMPLES)]
            for conformer in conformers:
                conformer.pos = previous.e.torch.tensor(geometry.coordinates, dtype=previous.e.torch.float32)
            samples = sample(perturb_seeds(conformers), net, sigma_max=config.sigma_max,
                             sigma_min=config.sigma_min, steps=20, batch_size=32)
            initial = np.stack([conf.total_perturb for conf in samples])
            np.testing.assert_allclose(geometry.rotate(initial),
                                       np.stack([conf.pos.numpy() for conf in samples]), atol=2e-4, rtol=0)
            previous.e.save_arrays(output, initial=initial)
        print(f"{stage} {row['id']}: initialized", flush=True)


def evaluate(stage, limit=None):
    methods = ("fixed", "difference", *CONFIGS) if stage == "pilot" else (
        "fixed", "difference", json.loads((ROOT.parent / "selected.json").read_text())["selected"])
    for row, mol in selected_tasks(stage, limit):
        path = folder(row, stage)
        reference_record = json.loads((path / "reference.json").read_text())
        if not reference_record["converged"]:
            continue
        geometry = previous.sampler().PaperGeometry(mol)
        target = Target(geometry)
        for seed in SEEDS[:1] if limit else SEEDS:
            output = path / f"seed-{seed}.json"
            if output.is_file():
                saved = json.loads(output.read_text())
                if tuple(saved["methods"]) != methods:
                    raise ValueError(f"Checkpoint methods differ: {output}")
                continue
            with np.load(path / f"initial-{seed}.npz") as data:
                initial = data["initial"]
            reference_value = reference_record["reference"]
            scores = {"uncorrected": previous.measures(geometry, reference_value, initial)}
            for method in methods:
                samples, calls, moves, seconds = atlas_sampler.sample(
                    target, initial, BUDGET, seed, **settings(method))
                if calls != SAMPLES * (BUDGET + 1):
                    raise AssertionError("Unequal target-evaluation budget")
                scores[method] = {**previous.measures(geometry, reference_value, samples),
                                  "target_evaluations": calls, "moves": moves,
                                  "correction_seconds": seconds}
            previous.e.write_json(output, {"seed": seed, "methods": list(methods), "scores": scores})
        print(f"{stage} {row['id']}: evaluated", flush=True)
    summarize(stage, limit)


def summarize(stage, limit=None):
    rows = []
    for row, _ in selected_tasks(stage, limit):
        path = folder(row, stage)
        runs = [json.loads(p.read_text()) for p in sorted(path.glob("seed-*.json"))]
        if runs:
            rows.append({**row, "runs": runs})
    scores = {}
    if rows:
        methods = rows[0]["runs"][0]["scores"]
        for method in methods:
            scores[method] = {metric: float(np.mean([np.mean([run["scores"][method][metric]
                                                            for run in row["runs"]]) for row in rows]))
                              for metric in ("js", "state_mae")}
    output = ROOT / ("smoke.json" if limit else f"{stage}.json")
    previous.e.write_json(output, {"stage": stage, "selected": len(lock_panel()[stage]),
                                   "evaluated": len(rows), "means": scores, "per_molecule": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "reference", "initialize", "evaluate", "smoke"))
    parser.add_argument("stage", nargs="?", choices=("pilot", "confirm"), default="pilot")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.warning")
    if args.action == "lock":
        print({key: len(value) for key, value in lock_panel().items() if isinstance(value, list)})
    elif args.action == "reference":
        reference(args.stage)
    elif args.action == "initialize":
        initialize(args.stage)
    elif args.action == "smoke":
        evaluate("pilot", 1)
    else:
        evaluate(args.stage)


if __name__ == "__main__":
    main()
