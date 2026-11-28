"""Predeclared pilot selection and molecule-clustered confirmation gates."""

import argparse
import json
from pathlib import Path

import numpy as np

from atlas_configs import CONFIGS
from paper_table1.run import METRICS, write_json


ROOT = Path(__file__).resolve().parent / "atlas"
TABLE1 = ROOT / "table1"
TABLE4 = ROOT / "table4"
SELECTED = ROOT / "selected.json"


def read(path):
    return json.loads(path.read_text())


def select():
    table1 = read(TABLE1 / "pilot" / "results.json")
    table4 = read(TABLE4 / "pilot.json")
    if table1["selected"] != 100 or table4["selected"] != 12 or table4["evaluated"] < 10:
        raise ValueError("Pilot panels are incomplete")
    candidates = []
    for name in CONFIGS:
        metrics = table1["metrics"][name]
        if any(metrics[metric] is None for metric in METRICS):
            continue
        coverage_ok = all(metrics[metric]["difference"] >= -2
                          for metric in ("recall_coverage", "precision_coverage"))
        amr_ok = all(metrics[metric]["difference"] <= 0.02
                     for metric in ("recall_amr", "precision_amr"))
        if coverage_ok and amr_ok:
            candidates.append((table4["means"][name]["js"], name))
    selected = min(candidates)[1] if candidates else None
    result = {"selected": selected, "pilot_eligible": [name for _, name in candidates],
              "rule": "minimum Table 4 JS among configurations satisfying four Table 1 point-estimate guards",
              "pilot_table1_rows": table1["evaluated"], "pilot_table4_molecules": table4["evaluated"]}
    write_json(SELECTED, result)
    print(json.dumps(result, indent=2))
    if selected is None:
        raise SystemExit("No pilot configuration passed the prespecified safeguards")


def cluster_interval(values, rng, alpha=0.01 / 6, strata=None):
    values = np.asarray(values, dtype=float)
    if strata is None:
        indices = rng.integers(len(values), size=(10000, len(values)))
        draws = values[indices].mean(axis=1)
    else:
        draws = np.mean([values[group][rng.integers(len(group), size=(10000, len(group)))].mean(axis=1)
                         for group in strata], axis=0)
    return float(values.mean() if strata is None else np.mean([values[g].mean() for g in strata])), [
        float(np.quantile(draws, alpha)), float(np.quantile(draws, 1 - alpha))]


def report():
    name = read(SELECTED)["selected"]
    if name is None:
        raise ValueError("Pilot found no eligible configuration")
    t1 = sorted(TABLE1.joinpath("confirm").glob("row-*.json"))
    t4 = read(TABLE4 / "confirm.json")
    if len(t1) != 831 or t4["evaluated"] != 60:
        raise ValueError(f"Incomplete confirm panels: Table 1 {len(t1)}/831; Table 4 {t4['evaluated']}/60")
    all_records = [read(path) for path in t1]
    excluded = {row["csv_row"]: row["excluded"] for row in all_records if "excluded" in row}
    records = [row for row in all_records if "excluded" not in row]
    if not records:
        raise ValueError("No evaluable Table 1 confirm rows")
    rng = np.random.default_rng(4053)
    gates = {}
    for metric in METRICS:
        scale = 100 if "coverage" in metric else 1
        delta = [scale * (row["methods"][name]["metrics"][metric] - row["baseline"][metric])
                 for row in records if row["baseline"][metric] is not None
                 and row["methods"][name]["metrics"][metric] is not None]
        if not delta:
            raise ValueError(f"No paired observations for {metric}")
        mean, ci = cluster_interval(delta, rng)
        threshold = -2 if "coverage" in metric else .02
        passed = ci[0] > threshold if "coverage" in metric else ci[1] < threshold
        gates[metric] = {"mean_change": mean, "bonferroni_bounds": ci,
                         "threshold": threshold, "paired_rows": len(delta), "passed": passed}
    rows = t4["per_molecule"]
    strata = [np.flatnonzero([row["dimension"] == dimension for row in rows]) for dimension in (3, 4)]
    if any(len(group) != 30 for group in strata):
        raise ValueError("Expected 30 independent molecules in each confirm stratum")
    for control in ("fixed", "difference"):
        delta = [np.mean([run["scores"][name]["js"] - run["scores"][control]["js"]
                          for run in row["runs"]]) for row in rows]
        mean, ci = cluster_interval(delta, rng, strata=strata)
        gates[f"js_vs_{control}"] = {"mean_change": mean, "bonferroni_bounds": ci,
                                     "threshold": 0, "passed": ci[1] < 0}
    complete = not excluded and all(gate.get("paired_rows", 831) == 831 for gate in gates.values())
    result = {"selected": name, "table1_selected": len(all_records), "table1_evaluated": len(records),
              "table1_excluded": excluded, "table4_molecules": len(rows),
              "bootstrap_unit": "molecule; 10 seeds averaged before bootstrap; 3/4 rotors stratified",
              "interval": "one-sided Bonferroni, six gates, familywise alpha 0.01",
              "gates": gates, "complete_case": complete,
              "all_passed": complete and all(gate["passed"] for gate in gates.values())}
    write_json(ROOT / "report.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "report"))
    args = parser.parse_args()
    (select if args.action == "select" else report)()


if __name__ == "__main__":
    main()
