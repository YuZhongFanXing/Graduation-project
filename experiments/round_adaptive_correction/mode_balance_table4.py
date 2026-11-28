"""Table 4 pilot, locked selection, and independent confirmation for balanced proposals."""

import argparse
import json
from pathlib import Path

import numpy as np

import atlas_table4 as source
import mode_balance_sampler as sampler


ROOT = Path(__file__).resolve().parent / "mode_balance"
SELECTED = ROOT / "selected.json"


def methods(stage):
    if stage == "pilot":
        return (*sampler.CONTROLS, *sampler.CONFIGS)
    selected = json.loads(SELECTED.read_text())["selected"]
    if selected is None:
        raise ValueError("No pilot configuration qualified for confirmation")
    return (*sampler.CONTROLS, selected)


def evaluate(stage, limit=None):
    selected_methods = methods(stage)
    for row, molecule in source.selected_tasks(stage, limit):
        source_folder = source.folder(row, stage)
        reference_record = json.loads((source_folder / "reference.json").read_text())
        if not reference_record["converged"]:
            continue
        geometry = source.previous.sampler().PaperGeometry(molecule)
        target = source.Target(geometry)
        output_folder = ROOT / stage / row["id"]
        output_folder.mkdir(parents=True, exist_ok=True)
        for seed in source.SEEDS[:1] if limit else source.SEEDS:
            output = output_folder / f"seed-{seed}.json"
            with np.load(source_folder / f"initial-{seed}.npz") as data:
                initial = data["initial"]
            if output.is_file():
                record = json.loads(output.read_text())
                if tuple(record["scores"]) != ("uncorrected", *selected_methods[:len(record["scores"]) - 1]):
                    raise ValueError(f"Method checkpoint differs: {output}")
            else:
                record = {"seed": seed, "scores": {"uncorrected": source.previous.measures(
                    geometry, reference_record["reference"], initial)}}
            for method in selected_methods:
                if method in record["scores"]:
                    continue
                endpoints, calls, moves, seconds = sampler.sample(target, initial, source.BUDGET, seed, method)
                if calls != source.SAMPLES * (source.BUDGET + 1):
                    raise AssertionError("Target-evaluation budget differs between methods")
                record["scores"][method] = {
                    **source.previous.measures(geometry, reference_record["reference"], endpoints),
                    "target_evaluations": calls, "moves": moves, "correction_seconds": seconds}
                source.previous.e.write_json(output, record)
        print(f"{stage} {row['id']}: evaluated", flush=True)
    summarize(stage, limit)


def summarize(stage, limit=None):
    rows = []
    for row, _ in source.selected_tasks(stage, limit):
        folder = ROOT / stage / row["id"]
        runs = [json.loads(path.read_text()) for path in sorted(folder.glob("seed-*.json"))]
        if runs:
            rows.append({**row, "runs": runs})
    means = {}
    if rows:
        for method in rows[0]["runs"][0]["scores"]:
            means[method] = {metric: float(np.mean([
                np.mean([run["scores"][method][metric] for run in row["runs"]]) for row in rows]))
                for metric in ("js", "state_mae")}
    output = ROOT / ("smoke.json" if limit else f"{stage}.json")
    ROOT.mkdir(parents=True, exist_ok=True)
    source.previous.e.write_json(output, {"stage": stage,
                                          "selected": len(source.lock_panel()[stage]),
                                          "evaluated": len(rows), "means": means,
                                          "per_molecule": rows})


def select():
    pilot = json.loads((ROOT / "pilot.json").read_text())
    if pilot["selected"] != 12 or pilot["evaluated"] != 11 or any(
            len(row["runs"]) != 10 for row in pilot["per_molecule"]):
        raise ValueError("Table 4 pilot is incomplete")
    threshold = min(pilot["means"][control]["js"]
                    for control in ("difference", "atlas_p50_s30_b2"))
    eligible = sorted((pilot["means"][method]["js"], method) for method in sampler.CONFIGS
                      if pilot["means"][method]["js"] < threshold)
    choice = eligible[0][1] if eligible else None
    result = {"selected": choice, "pilot_eligible": [name for _, name in eligible],
              "required_js_below": threshold,
              "rule": "minimum pilot JS among configs beating both difference and prior atlas"}
    source.previous.e.write_json(SELECTED, result)
    print(json.dumps(result, indent=2), flush=True)
    if choice is None:
        raise SystemExit("No balanced proposal beat both controls on the locked pilot")


def report():
    confirm = json.loads((ROOT / "confirm.json").read_text())
    selected = json.loads(SELECTED.read_text())["selected"]
    rows = confirm["per_molecule"]
    if selected is None or confirm["evaluated"] != 60 or any(len(row["runs"]) != 10 for row in rows):
        raise ValueError("Independent confirm panel is incomplete")
    strata = [np.flatnonzero([row["dimension"] == dimension for row in rows])
              for dimension in (3, 4)]
    if any(len(group) != 30 for group in strata):
        raise ValueError("Expected 30 molecules in each rotor stratum")
    rng = np.random.default_rng(4053)
    comparisons = {}
    for control in ("difference", "atlas_p50_s30_b2"):
        values = np.array([np.mean([run["scores"][selected]["js"]
                                    - run["scores"][control]["js"] for run in row["runs"]])
                           for row in rows])
        draws = np.mean([values[group][rng.integers(len(group), size=(20000, len(group)))].mean(axis=1)
                         for group in strata], axis=0)
        comparisons[control] = {
            "stratified_mean_js_difference": float(np.mean([values[group].mean() for group in strata])),
            "one_sided_bonferroni_upper": float(np.quantile(draws, .995)),
            "bootstrap_ci95": np.quantile(draws, [.025, .975]).tolist(),
            "molecules_improved": int((values < 0).sum()),
            "passed": bool(np.quantile(draws, .995) < 0)}
    result = {"selected": selected, "temperature_kelvin": 300,
              "molecules": len(rows), "seeds_per_molecule": 10,
              "samples_per_seed": source.SAMPLES,
              "target_evaluations_per_method_seed": source.SAMPLES * (source.BUDGET + 1),
              "bootstrap_unit": "molecule, stratified equally across 3 and 4 rotors",
              "familywise_one_sided_alpha": .01,
              "means": confirm["means"], "comparisons": comparisons,
              "all_passed": all(entry["passed"] for entry in comparisons.values())}
    source.previous.e.write_json(ROOT / "report.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "pilot", "select", "confirm", "report"))
    args = parser.parse_args()
    if args.action == "smoke":
        evaluate("pilot", 1)
    elif args.action in ("pilot", "confirm"):
        evaluate(args.action)
    elif args.action == "select":
        select()
    else:
        report()


if __name__ == "__main__":
    main()
