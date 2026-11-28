"""Descriptive Table 1 tradeoff on the previously locked 100-row holdout."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

import atlas_sampler
import atlas_table1 as source
import bounded_alignment
from multiscale_sampler import MultiScaleAtlas
from paper_table1 import run as legacy


STUDY = Path(__file__).resolve().parent
ROOT = STUDY / "multiscale" / "table1"
PANEL = STUDY / "mode_balance" / "table1" / "panel.json"
METHODS = ("difference", "atlas_p50_s30_b2", "atlas_p50_s15_b2",
           "multiscale_p50_n75")


def rows():
    panel = json.loads(PANEL.read_text())
    selected = panel["rows"]
    unused = set(source.lock_panel()["confirm"])
    if len(selected) != 100 or len(set(selected)) != 100 or not set(selected) <= unused:
        raise ValueError("Table 1 holdout differs from the locked panel")
    return selected


def sample(target, seed, method):
    options = {"global_probability": .5}
    if method == "difference":
        options = {"global_probability": 0, "difference_probability": .5}
    elif method == "atlas_p50_s30_b2":
        options.update(sigma_degrees=30, distance_bias=2)
    elif method == "atlas_p50_s15_b2":
        options.update(sigma_degrees=15, distance_bias=2)
    elif method == "multiscale_p50_n75":
        options["proposal_atlas"] = MultiScaleAtlas(target.initial, .75)
    else:
        raise ValueError(f"Unknown method: {method}")
    return atlas_sampler.sample(target, target.initial, legacy.BUDGET, seed, **options)


def run(limit=None):
    selected = rows()[:limit]
    jobs = {index: (raw, corrected) for shard in legacy.load_jobs(1000).values()
            for index, raw, corrected in shard if index in set(selected)}
    if len(jobs) != len(selected):
        raise ValueError("Missing locked Table 1 rows")
    legacy.REFERENCE = legacy.read_pickle(legacy.TRUTH)
    grouped = defaultdict(list)
    for index in selected:
        grouped[f"{((index - 1) // 20) * 20 + 1:04d}-{((index - 1) // 20) * 20 + 20:04d}"].append(index)
    folder = ROOT / ("smoke" if limit else "rows")
    folder.mkdir(parents=True, exist_ok=True)
    completed = 0
    for shard, indices in sorted(grouped.items()):
        predictions = legacy.read_pickle(legacy.OFFICIAL / "shards" / shard / "conformers.pkl")
        baselines = {(row["smiles"], row["corrected_smiles"]): row for row in json.loads(
            (legacy.OFFICIAL / "shards" / shard / "metrics.json").read_text())["rows"]}
        for index in indices:
            raw, corrected = jobs[index]
            output = folder / f"row-{index:04d}.json"
            baseline = baselines[raw, corrected]
            if output.exists():
                record = json.loads(output.read_text())
                saved = tuple(record["methods"])
                if record["csv_row"] != index or record["smiles"] != corrected or saved != METHODS[:len(saved)]:
                    raise ValueError(f"Table 1 checkpoint differs: {output}")
            else:
                record = {"csv_row": index, "smiles": corrected,
                          "generated": len(predictions[corrected]),
                          "baseline": {metric: baseline[metric] for metric in legacy.METRICS},
                          "methods": {}}
            if len(record["methods"]) == len(METHODS):
                completed += 1
                continue
            references = legacy.clean_reference(raw, corrected)
            target = source.ConditionalTarget(predictions[corrected])
            seed = int.from_bytes(hashlib.sha256(f"{legacy.SEED}:{index}".encode()).digest()[:4],
                                  "little")
            for method in METHODS:
                if method in record["methods"]:
                    continue
                endpoints, calls, moves, seconds = sample(target, seed, method)
                if calls != len(target.initial) * (legacy.BUDGET + 1):
                    raise AssertionError("Unequal Table 1 target-evaluation budget")
                record["methods"][method] = {
                    "metrics": bounded_alignment.evaluate(target.to_molecules(endpoints), references),
                    "target_evaluations": calls, "moves": moves,
                    "correction_seconds": seconds}
                legacy.write_json(output, record)
            completed += 1
        print(f"Table 1 holdout: {completed}/{len(selected)} rows", flush=True)
    if limit is None:
        report()


def report():
    selected = rows()
    records = [json.loads((ROOT / "rows" / f"row-{index:04d}.json").read_text())
               for index in selected]
    if any(tuple(record["methods"]) != METHODS for record in records):
        raise ValueError("Table 1 holdout is incomplete")
    rng = np.random.default_rng(4065)
    comparisons = {}
    for method in METHODS:
        for control in ("baseline", *METHODS):
            if control == method or (control != "baseline" and method != METHODS[-1]):
                continue
            key = f"{method}_minus_{control}"
            comparisons[key] = {}
            for metric in legacy.METRICS:
                paired = [(record["methods"][method]["metrics"][metric],
                           record["baseline"][metric] if control == "baseline" else
                           record["methods"][control]["metrics"][metric])
                          for record in records]
                values = np.array([(after - before) * (100 if "coverage" in metric else 1)
                                   for after, before in paired if after is not None and before is not None])
                if not len(values):
                    comparisons[key][metric] = None
                    continue
                draws = values[rng.integers(len(values), size=(10000, len(values)))].mean(axis=1)
                comparisons[key][metric] = {
                    "mean_change": float(values.mean()), "paired_molecules": len(values),
                    "descriptive_bootstrap_ci95": np.quantile(draws, [.025, .975]).tolist()}
    result = {"rows": len(records), "methods": METHODS, "geometry": "original diffusion geometry",
              "target": "300 K MMFF94s plus volume factor",
              "inference": "descriptive Table 1 tradeoff; no formal pass gate",
              "units": {"coverage": "percentage points", "amr": "angstrom"},
              "comparisons": comparisons}
    legacy.write_json(ROOT / "report.json", result)
    print(json.dumps({"rows": len(records), "comparisons": comparisons}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "run", "report"))
    action = parser.parse_args().action
    if action == "report":
        report()
    else:
        run(1 if action == "smoke" else None)
