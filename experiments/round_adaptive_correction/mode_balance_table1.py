"""Held-out Table 1 coverage tradeoff for the selected balanced proposal."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np

import atlas_table1 as source
import mode_balance_sampler as sampler
from paper_table1 import run as legacy


ROOT = Path(__file__).resolve().parent / "mode_balance" / "table1"
PANEL = ROOT / "panel.json"
SELECTED = ROOT.parent / "selected.json"


def lock_panel():
    if PANEL.is_file():
        return json.loads(PANEL.read_text())
    candidates = source.lock_panel()["confirm"]
    rows = sorted(random.Random(4055).sample(candidates, 100))
    original = json.loads((legacy.ROOT / "rows_1000_matched" / "results.json").read_text())
    by_index = {row["csv_row"]: row["smiles"] for row in original["rows"]}
    if len({by_index[index] for index in rows}) != 100:
        raise ValueError("Held-out Table 1 panel contains duplicate molecules")
    result = {"selection_seed": 4055, "rows": rows,
              "source": "100 unique molecules from the 831 unused Table 1 eligible rows"}
    ROOT.mkdir(parents=True, exist_ok=True)
    legacy.write_json(PANEL, result)
    return result


def methods():
    selected = json.loads(SELECTED.read_text())["selected"]
    if selected is None:
        raise ValueError("No qualifying pilot method")
    return (*sampler.CONTROLS, selected)


def evaluate(index, raw, corrected, predictions, references, baseline, selected_methods, output):
    record = json.loads(output.read_text()) if output.is_file() else {
        "csv_row": index, "smiles": corrected, "generated": len(predictions[corrected]),
        "references": len(references), "baseline": {metric: baseline[metric] for metric in legacy.METRICS},
        "methods": {}}
    saved = tuple(record["methods"])
    if saved != selected_methods[:len(saved)]:
        raise ValueError(f"Method checkpoint mismatch: {output}")
    if len(saved) == len(selected_methods):
        return
    target = source.ConditionalTarget(predictions[corrected])
    seed = int.from_bytes(hashlib.sha256(f"{legacy.SEED}:{index}".encode()).digest()[:4], "little")
    for method in selected_methods:
        if method in record["methods"]:
            continue
        endpoints, calls, moves, seconds = sampler.sample(
            target, target.initial, legacy.BUDGET, seed, method)
        if calls != len(target.initial) * (legacy.BUDGET + 1):
            raise AssertionError("Unequal Table 1 target-evaluation budget")
        record["methods"][method] = {
            "metrics": legacy.evaluate(target.to_molecules(endpoints), references),
            "target_evaluations": calls, "moves": moves, "correction_seconds": seconds}
        legacy.write_json(output, record)


def run(limit=None):
    selected_rows = lock_panel()["rows"][:limit]
    selected_methods = methods()
    selected = set(selected_rows)
    jobs = {index: (raw, corrected) for values in legacy.load_jobs(1000).values()
            for index, raw, corrected in values if index in selected}
    legacy.REFERENCE = legacy.read_pickle(legacy.TRUTH)
    groups = defaultdict(list)
    for index in selected_rows:
        groups[f"{((index - 1) // 20) * 20 + 1:04d}-{((index - 1) // 20) * 20 + 20:04d}"].append(index)
    folder = ROOT / ("smoke" if limit else "rows")
    folder.mkdir(parents=True, exist_ok=True)
    completed = 0
    for shard, indices in sorted(groups.items()):
        predictions = legacy.read_pickle(legacy.OFFICIAL / "shards" / shard / "conformers.pkl")
        baselines = {(row["smiles"], row["corrected_smiles"]): row for row in json.loads(
            (legacy.OFFICIAL / "shards" / shard / "metrics.json").read_text())["rows"]}
        for index in indices:
            raw, corrected = jobs[index]
            output = folder / f"row-{index:04d}.json"
            evaluate(index, raw, corrected, predictions, legacy.clean_reference(raw, corrected),
                     baselines[raw, corrected], selected_methods, output)
            completed += 1
        print(f"Table 1 tradeoff: {completed}/{len(selected_rows)} rows", flush=True)
    if limit is None:
        report()


def report():
    rows = [json.loads(path.read_text()) for path in sorted((ROOT / "rows").glob("row-*.json"))]
    selected = methods()
    if len(rows) != 100 or any(tuple(row["methods"]) != selected for row in rows):
        raise ValueError("Held-out Table 1 panel is incomplete")
    rng = np.random.default_rng(4055)
    comparisons = {}
    for method, control in ((name, "baseline") for name in selected):
        comparisons[f"{method}_minus_{control}"] = {}
    for control in sampler.CONTROLS:
        comparisons[f"{selected[-1]}_minus_{control}"] = {}
    for name in comparisons:
        method, control = name.split("_minus_", 1)
        for metric in legacy.METRICS:
            scale = 100 if "coverage" in metric else 1
            pairs = [(row["methods"][method]["metrics"][metric],
                      row["baseline"][metric] if control == "baseline" else
                      row["methods"][control]["metrics"][metric]) for row in rows]
            valid = np.array([(after, before) for after, before in pairs
                              if after is not None and before is not None])
            if len(valid) == 0:
                comparisons[name][metric] = None
                continue
            changes = (valid[:, 0] - valid[:, 1]) * scale
            draws = changes[rng.integers(len(changes), size=(10000, len(changes)))].mean(axis=1)
            comparisons[name][metric] = {
                "mean_change": float(changes.mean()), "paired_molecules": len(changes),
                "descriptive_bootstrap_ci95": np.quantile(draws, [.025, .975]).tolist()}
    result = {"molecules": len(rows), "selected": selected[-1],
              "temperature_kelvin": 300, "proposal_budget_per_chain": legacy.BUDGET,
              "geometry": "original diffusion conformers; no MMFF preprocessing",
              "inference": "descriptive tradeoff, not a formal success gate",
              "comparisons": comparisons}
    legacy.write_json(ROOT / "report.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "smoke", "run", "report"))
    args = parser.parse_args()
    if args.stage == "lock":
        print(f"Locked {len(lock_panel()['rows'])} unique Table 1 molecules")
    elif args.stage == "smoke":
        run(1)
    elif args.stage == "run":
        run()
    else:
        report()


if __name__ == "__main__":
    main()
