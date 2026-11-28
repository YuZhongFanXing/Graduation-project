"""Locked independent Table 4 confirmation for the two-width atlas proposal."""

import argparse
import json
from pathlib import Path

import numpy as np

import atlas_sampler
import atlas_table4 as source
from multiscale_sampler import MultiScaleAtlas


ROOT = Path(__file__).resolve().parent / "multiscale"
METHODS = ("difference", "atlas_p50_s30_b2", "atlas_p50_s15_b2", "multiscale_p50_n75")
CONTROLS = ("atlas_p50_s30_b2", "atlas_p50_s15_b2")


def check_lock():
    lock = json.loads((ROOT / "lock.json").read_text())
    if lock["selected"] != METHODS[-1] or tuple(lock["confirm_controls"]) != CONTROLS:
        raise ValueError("Confirmation configuration differs from the frozen lock")


def sample(target, initial, seed, method):
    options = {"global_probability": .5}
    if method == "difference":
        options = {"global_probability": 0, "difference_probability": .5}
    elif method == "atlas_p50_s30_b2":
        options.update(sigma_degrees=30, distance_bias=2)
    elif method == "atlas_p50_s15_b2":
        options.update(sigma_degrees=15, distance_bias=2)
    elif method == "multiscale_p50_n75":
        options["proposal_atlas"] = MultiScaleAtlas(initial, .75)
    else:
        raise ValueError(f"Unknown method: {method}")
    return atlas_sampler.sample(target, initial, source.BUDGET, seed, **options)


def evaluate(smoke=False):
    check_lock()
    stage = "pilot" if smoke else "confirm"
    for row, molecule in source.selected_tasks(stage, 1 if smoke else None):
        folder = source.folder(row, stage)
        reference = json.loads((folder / "reference.json").read_text())
        if not reference["converged"]:
            continue
        geometry = source.previous.sampler().PaperGeometry(molecule)
        target = source.Target(geometry)
        output_folder = ROOT / ("smoke" if smoke else "confirm") / row["id"]
        output_folder.mkdir(parents=True, exist_ok=True)
        for seed in source.SEEDS[:1] if smoke else source.SEEDS:
            output = output_folder / f"seed-{seed}.json"
            if output.exists():
                record = json.loads(output.read_text())
                if record["seed"] != seed or not set(record["scores"]).issubset(
                        {"uncorrected", *METHODS}):
                    raise ValueError(f"Checkpoint differs from the frozen lock: {output}")
            else:
                with np.load(folder / f"initial-{seed}.npz") as data:
                    initial = data["initial"]
                record = {"seed": seed, "scores": {"uncorrected": source.previous.measures(
                    geometry, reference["reference"], initial)}}
            with np.load(folder / f"initial-{seed}.npz") as data:
                initial = data["initial"]
            for method in METHODS:
                if method in record["scores"]:
                    continue
                endpoints, calls, moves, seconds = sample(target, initial, seed, method)
                if calls != source.SAMPLES * (source.BUDGET + 1):
                    raise AssertionError("Unequal target-evaluation budget")
                record["scores"][method] = {
                    **source.previous.measures(geometry, reference["reference"], endpoints),
                    "target_evaluations": calls, "moves": moves,
                    "correction_seconds": seconds}
                source.previous.e.write_json(output, record)
        print(f"{stage} {row['id']}: evaluated", flush=True)
    summarize(smoke)


def summarize(smoke=False):
    stage = "pilot" if smoke else "confirm"
    rows = []
    for row, _ in source.selected_tasks(stage, 1 if smoke else None):
        paths = sorted((ROOT / ("smoke" if smoke else "confirm") / row["id"]).glob("seed-*.json"))
        runs = [json.loads(path.read_text()) for path in (paths[:1] if smoke else paths)]
        if runs:
            if len(runs) != (1 if smoke else len(source.SEEDS)) or any(
                    set(run["scores"]) != {"uncorrected", *METHODS} for run in runs):
                raise ValueError(f"Incomplete checkpoint: {row['id']}")
            rows.append({**row, "runs": runs})
    means = {}
    for method in METHODS:
        means[method] = {metric: float(np.mean([
            np.mean([run["scores"][method][metric] for run in row["runs"]])
            for row in rows])) for metric in ("js", "state_mae")}
    result = {"stage": stage, "molecules": len(rows),
              "seeds_per_molecule": 1 if smoke else len(source.SEEDS),
              "methods": METHODS, "means": means, "per_molecule": rows}
    source.previous.e.write_json(ROOT / ("smoke.json" if smoke else "confirm.json"), result)
    print(json.dumps({"molecules": len(rows), "means": means}, indent=2), flush=True)


def report():
    check_lock()
    confirm = json.loads((ROOT / "confirm.json").read_text())
    rows = confirm["per_molecule"]
    strata = [np.array([row for row in rows if row["dimension"] == dimension], dtype=object)
              for dimension in (3, 4)]
    if len(rows) != 60 or any(len(group) != 30 for group in strata) or any(
            len(row["runs"]) != 10 for row in rows):
        raise ValueError("Independent confirmation panel is incomplete")
    rng = np.random.default_rng(4061)
    comparisons = {}
    for control in CONTROLS:
        values = [np.array([np.mean([
            run["scores"][METHODS[-1]]["js"] - run["scores"][control]["js"]
            for run in row["runs"]]) for row in group]) for group in strata]
        draws = np.mean([v[rng.integers(len(v), size=(20000, len(v)))].mean(axis=1)
                         for v in values], axis=0)
        upper = float(np.quantile(draws, .995))
        comparisons[control] = {
            "stratified_mean_js_difference": float(np.mean([v.mean() for v in values])),
            "one_sided_bonferroni_upper": upper,
            "bootstrap_ci95": np.quantile(draws, [.025, .975]).tolist(),
            "molecules_improved": int(sum((v < 0).sum() for v in values)),
            "passed": upper < 0}
    result = {"selected": METHODS[-1], "temperature_kelvin": 300,
              "molecules": 60, "seeds_per_molecule": 10,
              "target_evaluations_per_method_seed": source.SAMPLES * (source.BUDGET + 1),
              "bootstrap_unit": "molecule, 30 each in 3- and 4-rotor strata",
              "familywise_one_sided_alpha": .01, "means": confirm["means"],
              "comparisons": comparisons,
              "all_passed": all(item["passed"] for item in comparisons.values())}
    source.previous.e.write_json(ROOT / "report.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "confirm", "report"))
    action = parser.parse_args().action
    if action == "report":
        report()
    else:
        evaluate(smoke=action == "smoke")
