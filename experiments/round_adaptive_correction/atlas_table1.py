"""Table 1 stress test with conditional 300 K volume-adjusted targets."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolTransforms

import atlas_sampler
from atlas_configs import CONFIGS, settings
from paper_ais.sampler import PAPER_KT_300
from paper_table1 import run as legacy
from volume import log_volume


ROOT = Path(__file__).resolve().parent / "atlas" / "table1"
PANEL = ROOT / "panel.json"
PILOT_SIZE = 100
SEED = 4053


class ConditionalTarget:
    def __init__(self, molecules):
        self.molecules = molecules
        mol = Chem.Mol(molecules[0])
        self.edges, self.masks, dihedrals = legacy.ensemble_rotors(mol)
        if not self.edges:
            raise ValueError("No rotatable single bond")
        properties = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        if properties is None:
            raise ValueError("No MMFF94s parameters")
        self.field = AllChem.MMFFGetMoleculeForceField(mol, properties, nonBondedThresh=100.0)
        self.original = np.stack([m.GetConformer().GetPositions() for m in molecules])
        self.initial = np.array([[rdMolTransforms.GetDihedralRad(m.GetConformer(), *quad)
                                  for quad in dihedrals] for m in molecules])
        conformer = mol.GetConformer()
        probe = legacy.rotate(self.original[:1], np.full((1, len(self.edges)), 0.1),
                              self.edges, self.masks)[0]
        for atom, point in enumerate(probe):
            conformer.SetAtomPosition(atom, point)
        difference = legacy.periodic(np.array([rdMolTransforms.GetDihedralRad(conformer, *quad)
                                                for quad in dihedrals]) - self.initial[0])
        if not np.allclose(np.abs(difference), 0.1, atol=1e-7):
            raise ValueError("Undefined torsion coordinates")
        self.signs = np.sign(difference)

    def coordinates(self, angles, indices):
        increments = legacy.periodic((angles - self.initial[indices]) * self.signs)
        return legacy.rotate(self.original[indices], increments, self.edges, self.masks)

    def log_density(self, angles, indices):
        coordinates = self.coordinates(angles, indices)
        flattened = coordinates.reshape(len(coordinates), -1)
        energy = np.fromiter((self.field.CalcEnergy(position) for position in flattened.tolist()),
                             dtype=float, count=len(flattened))
        return -energy / PAPER_KT_300 + log_volume(coordinates, self.edges, self.masks, strict=False)

    def to_molecules(self, angles):
        positions = self.coordinates(angles, np.arange(len(angles)))
        updated = []
        for initial, coordinates in zip(self.molecules, positions):
            molecule = Chem.Mol(initial)
            conformer = molecule.GetConformer()
            for atom, point in enumerate(coordinates):
                conformer.SetAtomPosition(atom, point)
            updated.append(molecule)
        return updated


def lock_panel():
    if PANEL.is_file():
        return json.loads(PANEL.read_text())
    previous = json.loads((legacy.ROOT / "rows_1000_matched" / "results.json").read_text())
    eligible = sorted(row["csv_row"] for row in previous["rows"]
                      if row["status"] in ("ensemble_difference", "gaussian_two_conformers"))
    if len(eligible) != 931:
        raise ValueError(f"Expected 931 eligible original rows, found {len(eligible)}")
    pilot = sorted(random.Random(SEED).sample(eligible, PILOT_SIZE))
    panel = {"selection_seed": SEED, "eligible": eligible, "pilot": pilot,
             "confirm": sorted(set(eligible) - set(pilot)), "source": "original Table 1 eligibility only"}
    ROOT.mkdir(parents=True, exist_ok=True)
    legacy.write_json(PANEL, panel)
    return panel


def evaluate_one(index, raw, corrected, predictions, references, baseline, methods,
                 existing=None, checkpoint=None):
    molecules = predictions[corrected]
    before = {metric: baseline[metric] for metric in legacy.METRICS}
    target = ConditionalTarget(molecules)
    seed = int.from_bytes(hashlib.sha256(f"{legacy.SEED}:{index}".encode()).digest()[:4], "little")
    outputs = dict(existing["methods"]) if existing else {}
    for method in methods:
        if method in outputs:
            continue
        endpoints, evaluations, moves, seconds = atlas_sampler.sample(
            target, target.initial, legacy.BUDGET, seed, **settings(method))
        if evaluations != len(molecules) * (legacy.BUDGET + 1):
            raise AssertionError("Unequal target-evaluation budget")
        outputs[method] = {"metrics": legacy.evaluate(target.to_molecules(endpoints), references),
                           "target_evaluations": evaluations, "moves": moves,
                           "correction_seconds": seconds}
        if checkpoint is not None:
            legacy.write_json(checkpoint, {"csv_row": index, "smiles": corrected,
                                            "generated": len(molecules), "references": len(references),
                                            "baseline": before, "methods": outputs})
    return {"csv_row": index, "smiles": corrected, "generated": len(molecules),
            "references": len(references), "baseline": before, "methods": outputs}


def run_panel(stage, limit=None):
    panel = lock_panel()
    selected = panel[stage][:limit]
    if stage == "pilot":
        methods = ("fixed", "difference", *CONFIGS)
    else:
        selected_method = json.loads((ROOT.parent / "selected.json").read_text())["selected"]
        methods = ("fixed", "difference", selected_method)
    output = ROOT / ("smoke" if limit else stage)
    output.mkdir(exist_ok=True)
    legacy.REFERENCE = legacy.read_pickle(legacy.TRUTH)
    selected_set = set(selected)
    jobs = {index: (raw, corrected) for values in legacy.load_jobs(1000).values()
            for index, raw, corrected in values if index in selected_set}
    grouped = defaultdict(list)
    for index in selected:
        grouped[f"{((index - 1) // 20) * 20 + 1:04d}-{((index - 1) // 20) * 20 + 20:04d}"].append(index)
    completed = 0
    for shard, indices in sorted(grouped.items()):
        predictions = legacy.read_pickle(legacy.OFFICIAL / "shards" / shard / "conformers.pkl")
        for index in indices:
            path = output / f"row-{index:04d}.json"
            record = json.loads(path.read_text()) if path.is_file() else None
            if record is not None:
                saved = tuple(record.get("methods", {}))
                if saved != methods[:len(saved)]:
                    raise ValueError(f"Methods differ from saved checkpoint: {path}")
            if record is not None and ("excluded" in record or len(record["methods"]) == len(methods)):
                completed += 1
                continue
            raw, corrected = jobs[index]
            prior = next(row for row in json.loads((legacy.OFFICIAL / "shards" / shard
                                                    / "metrics.json").read_text())["rows"]
                         if row["smiles"] == raw and row["corrected_smiles"] == corrected)
            references = legacy.clean_reference(raw, corrected)
            try:
                record = evaluate_one(index, raw, corrected, predictions, references, prior, methods,
                                      existing=record, checkpoint=path)
            except ValueError as error:
                record = {"csv_row": index, "smiles": corrected, "excluded": str(error),
                          "baseline": {metric: prior[metric] for metric in legacy.METRICS},
                          "methods": {method: None for method in methods}}
            legacy.write_json(path, record)
            completed += 1
        print(f"{stage}: {completed}/{len(selected)} rows", flush=True)
    summarize(stage, output)


def summarize(stage, output):
    records = [json.loads(path.read_text()) for path in sorted(output.glob("row-*.json"))]
    valid = [record for record in records if "excluded" not in record]
    metrics = {}
    for method in valid[0]["methods"] if valid else ():
        metrics[method] = {}
        for metric in legacy.METRICS:
            pairs = [(record["baseline"][metric], record["methods"][method]["metrics"][metric])
                     for record in valid if record["baseline"][metric] is not None
                     and record["methods"][method]["metrics"][metric] is not None]
            if not pairs:
                metrics[method][metric] = None
                continue
            initial, final = np.asarray(pairs).T
            scale = 100 if "coverage" in metric else 1
            metrics[method][metric] = {"baseline_mean": float(initial.mean() * scale),
                                       "corrected_mean": float(final.mean() * scale),
                                       "difference": float((final - initial).mean() * scale),
                                       "paired": len(pairs)}
    legacy.write_json(output / "results.json", {"stage": stage, "selected": len(records),
                                                  "evaluated": len(valid), "metrics": metrics,
                                                  "excluded": {r["csv_row"]: r["excluded"] for r in records
                                                               if "excluded" in r}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "smoke", "pilot", "confirm"))
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.warning")
    if args.stage == "lock":
        print({key: len(value) for key, value in lock_panel().items() if isinstance(value, list)})
    elif args.stage == "smoke":
        run_panel("pilot", 1)
    else:
        run_panel(args.stage)


if __name__ == "__main__":
    main()
