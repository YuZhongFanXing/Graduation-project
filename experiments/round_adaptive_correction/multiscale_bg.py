"""Official 300 K Boltzmann-generator comparison on the 60-molecule confirm panel."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

import numpy as np
import yaml

import atlas_table4 as source
from paper_table4.official_bg import run as bg


ROOT = Path(__file__).resolve().parent / "multiscale" / "paper_bg"
CONFIRM = ROOT.parent / "confirm.json"
METHOD = "multiscale_p50_n75"


def panel():
    rows = source.lock_panel()["confirm"]
    confirm = json.loads(CONFIRM.read_text())["per_molecule"]
    if len(rows) != 60 or {row["smiles"] for row in rows} != {row["smiles"] for row in confirm}:
        raise ValueError("BG panel differs from the completed 60-molecule confirmation")
    return rows


def load_model():
    import torch
    from utils.utils import get_model

    root = bg.TABLE4 / "checkpoints"
    original = yaml.safe_load((root / "drugs_seed_boltz" / "model_parameters.yml").read_text())
    model = get_model(argparse.Namespace(**original))
    model.load_state_dict(torch.load(root / "boltz_T300" / "best_model.pt",
                                     weights_only=True, map_location="cpu"))
    model.to("cuda").eval().requires_grad_(False)
    config = yaml.safe_load((root / "boltz_T300" / "model_parameters.yml").read_text())
    if (config["temp"], config["likelihood"]) != (300, "full"):
        raise ValueError("Expected the official 300 K full-likelihood checkpoint")
    return model, config


def generate(smoke=False):
    selected = panel()[:1] if smoke else panel()
    os.chdir(bg.SOURCE)
    model, config = load_model()
    cohort = dict(bg.read_cohort())
    for row in selected:
        folder = ROOT / "confirm" / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        for seed in bg.SEEDS[:1] if smoke else bg.SEEDS:
            arrays_path = folder / f"seed-{seed}.npz"
            record_path = folder / f"seed-{seed}.json"
            if arrays_path.is_file() and record_path.is_file():
                record = json.loads(record_path.read_text())
                if record["smiles"] != row["smiles"] or record["seed"] != seed:
                    raise ValueError(f"BG checkpoint differs: {record_path}")
                continue
            record, arrays = bg.evaluate(row["smiles"], cohort[row["smiles"]],
                                         seed, model, config)
            bg.save_arrays(arrays_path, **arrays)
            bg.write_json(record_path, record)
        print(f"BG {row['id']}: generated", flush=True)


def score(smoke=False):
    selected = panel()[:1] if smoke else panel()
    cohort = dict(bg.read_cohort())
    confirmed = {row["id"]: row for row in json.loads(CONFIRM.read_text())["per_molecule"]}
    for row in selected:
        geometry = source.previous.sampler().PaperGeometry(cohort[row["smiles"]])
        reference = json.loads((source.folder(row, "confirm") / "reference.json").read_text())
        if not reference["converged"]:
            raise ValueError(f"Unconverged reference: {row['id']}")
        folder = ROOT / "confirm" / row["id"]
        runs = {run["seed"]: run for run in confirmed[row["id"]]["runs"]}
        for seed in bg.SEEDS[:1] if smoke else bg.SEEDS:
            output = folder / f"score-{seed}.json"
            if output.is_file():
                saved = json.loads(output.read_text())
                if saved["seed"] != seed or saved["id"] != row["id"]:
                    raise ValueError(f"BG score checkpoint differs: {output}")
                continue
            metadata = json.loads((folder / f"seed-{seed}.json").read_text())
            with np.load(folder / f"seed-{seed}.npz") as arrays:
                positions, weights = arrays["positions"], arrays["weights"]
                if (positions.shape != (bg.SAMPLES, len(geometry.coordinates), 3)
                        or weights.shape != (bg.SAMPLES,)
                        or not np.all(np.isfinite(positions))
                        or not np.all(np.isfinite(weights))
                        or np.any(weights < 0) or not np.isclose(weights.sum(), 1)):
                    raise ValueError(f"Invalid BG sample: {row['id']} seed {seed}")
                local_error = source.previous.check_local_geometry(geometry, positions)
                metrics = source.previous.measures_angles(
                    reference["reference"],
                    source.previous.angles_from_positions(geometry, positions), weights)
                ess = float(1 / np.square(weights).sum())
            if (metadata["smiles"] != row["smiles"] or metadata["seed"] != seed
                    or not np.isclose(metadata["importance_ess"], ess)):
                raise ValueError(f"BG metadata differs: {row['id']} seed {seed}")
            result = {"id": row["id"], "seed": seed, "dimension": row["dimension"],
                      "bg": {**metrics, "importance_ess": ess,
                             "max_local_geometry_error_angstrom": local_error,
                             "energy_calls": metadata["energy_calls"],
                             "network_forwards_per_batch": metadata["network_forwards_per_batch"],
                             "elapsed_seconds": metadata["elapsed_seconds"]},
                      "multiscale": {key: runs[seed]["scores"][METHOD][key]
                                     for key in ("js", "state_mae", "target_evaluations",
                                                 "correction_seconds")}}
            bg.write_json(output, result)
        print(f"BG {row['id']}: scored", flush=True)
    if not smoke:
        report()


def report():
    selected = panel()
    per_molecule = []
    bg_times, correction_times = [], []
    for row in selected:
        folder = ROOT / "confirm" / row["id"]
        runs = [json.loads((folder / f"score-{seed}.json").read_text()) for seed in bg.SEEDS]
        if any(run["id"] != row["id"] or run["seed"] != seed
               for run, seed in zip(runs, bg.SEEDS)):
            raise ValueError(f"Incomplete BG scoring: {row['id']}")
        entry = {"id": row["id"], "dimension": row["dimension"]}
        for method in ("bg", "multiscale"):
            entry[method] = {metric: float(np.mean([run[method][metric] for run in runs]))
                             for metric in ("js", "state_mae")}
        per_molecule.append(entry)
        bg_times.extend(run["bg"]["elapsed_seconds"] for run in runs)
        correction_times.extend(run["multiscale"]["correction_seconds"] for run in runs)
    rng = np.random.default_rng(4067)
    comparisons = {}
    for metric in ("js", "state_mae"):
        values = [np.array([row["multiscale"][metric] - row["bg"][metric]
                            for row in per_molecule if row["dimension"] == dimension])
                  for dimension in (3, 4)]
        if any(len(group) != 30 for group in values):
            raise ValueError("BG confirmation requires 30 molecules per stratum")
        draws = np.mean([group[rng.integers(len(group), size=(20000, len(group)))].mean(axis=1)
                         for group in values], axis=0)
        comparisons[metric] = {
            "stratified_mean_multiscale_minus_bg": float(np.mean([group.mean() for group in values])),
            "descriptive_bootstrap_ci95": np.quantile(draws, [.025, .975]).tolist(),
            "molecules_improved": int(sum((group < 0).sum() for group in values))}
    output = {"molecules": len(per_molecule), "seeds_per_molecule": len(bg.SEEDS),
              "inference": "descriptive; methods do not have equal total compute",
              "means": {method: {metric: float(np.mean([row[method][metric]
                                                       for row in per_molecule]))
                                for metric in ("js", "state_mae")}
                        for method in ("bg", "multiscale")},
              "comparisons": comparisons,
              "cost": {"bg_energy_calls_per_seed": bg.SAMPLES,
                       "bg_model_forwards_per_batch": "20 * (1 + rotors)",
                       "bg_median_generation_seconds": median(bg_times),
                       "multiscale_target_evaluations_per_seed": bg.SAMPLES * (source.BUDGET + 1),
                       "multiscale_initialization_model_forwards_per_batch": 20,
                       "multiscale_median_correction_seconds": median(correction_times),
                       "timing_note": "different GPU and CPU stages; timings are descriptive"},
              "per_molecule": per_molecule}
    bg.write_json(ROOT / "report.json", output)
    print(json.dumps({key: value for key, value in output.items() if key != "per_molecule"},
                     indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "generate", "score", "report"))
    action = parser.parse_args().action
    if action == "smoke":
        generate(smoke=True)
        score(smoke=True)
    elif action == "generate":
        generate()
    elif action == "score":
        score()
    else:
        report()
