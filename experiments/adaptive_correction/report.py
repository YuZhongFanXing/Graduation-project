"""Summarize paired seeds and produce figures for the completed molecule panel."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
BUDGETS = (8, 20, 40)
METHODS = {"fixed": ("Fixed", "#2674a4"),
           "adaptive": ("Adaptive", "#c5542d"),
           "random": ("Random allocation", "#70823c")}
METRICS = ("js_distance", "state_mae", "diffusion_seconds", "correction_seconds",
           "total_seconds", "accepted_fraction", "energy_evaluations")


def main(root=ROOT, methods=METHODS, primary="adaptive", comparisons_with=("fixed", "random"),
         *, expected_molecules=6, resample_molecules=False, reference_paths=None,
         equal_stratum_weights=False):
    panel = {}
    rows = []
    if reference_paths is None:
        reference_paths = root.glob("molecules/*/reference.json")
    for reference in sorted(reference_paths):
        name = reference.parent.name
        if len(list(reference.parent.glob("seed-*.json"))) != 10:
            continue
        info = json.loads(reference.read_text())
        panel[name] = (info, {})
        for seed in range(2026, 2036):
            result = json.loads((reference.parent / f"seed-{seed}.json").read_text())
            assert result["samples"] == 512 and result["seed"] == seed
            for entry in result["records"]:
                method, budget = entry["method"], entry["budget"]
                assert entry["energy_evaluations"] == (512 * (1 + budget) if budget else 0)
                panel[name][1].setdefault((method, budget), []).append(entry)
                rows.append({"molecule": name, "smiles": info["smiles"], "dimension": info["dimension"],
                             "seed": seed, "method": method, "budget": budget,
                             **{metric: entry[metric] for metric in METRICS}})
    if len(panel) != expected_molecules:
        raise RuntimeError(f"Report requires {expected_molecules} complete molecules, found {len(panel)}")

    def scores(metric, method, budget):
        return np.array([[entry[metric] for entry in results[(method, budget)]]
                         for _, results in panel.values()])

    weights = np.ones(len(panel))
    rng = np.random.default_rng(2036)
    if resample_molecules:
        dimensions = np.array([info["dimension"] for info, _ in panel.values()])
        strata = {dim: np.flatnonzero(dimensions == dim) for dim in (2, 3, 4)}
        if any(len(stratum) == 0 for stratum in strata.values()):
            raise RuntimeError("Report requires at least one molecule in each torsion dimension")
        if not equal_stratum_weights and any(len(s) != expected_molecules // 3 for s in strata.values()):
            raise RuntimeError("Report requires equal counts in the three torsion dimensions")
        indices = np.concatenate([
            rng.choice(stratum, size=(10000, len(stratum))) for stratum in strata.values()
        ], axis=1)
        if equal_stratum_weights:
            for stratum in strata.values():
                weights[stratum] = 1 / len(stratum)
    else:
        indices = rng.integers(0, 10, size=(10000, len(panel), 10))

    def panel_mean(values):
        if equal_stratum_weights:
            return float(np.average(values.mean(axis=1), weights=weights))
        return float(values.mean())

    comparisons = {}
    budgets = BUDGETS if resample_molecules else (20,)
    for budget in budgets:
        for metric in ("js_distance", "state_mae"):
            for other in comparisons_with:
                delta = scores(metric, primary, budget) - scores(metric, other, budget)
                key = f"{metric}_{primary}_minus_{other}"
                if resample_molecules:
                    molecule_means = delta.mean(axis=1)
                    if equal_stratum_weights:
                        replicate = np.average(molecule_means[indices], axis=1, weights=weights[indices])
                    else:
                        replicate = molecule_means[indices].mean(axis=1)
                    entry = comparisons.setdefault(str(budget), {})
                    entry[key] = {
                        "molecules_improved": int(np.count_nonzero(molecule_means < 0)),
                        "molecule_differences": dict(zip(panel, molecule_means.tolist())),
                    }
                    if equal_stratum_weights:
                        entry[key]["by_dimension"] = {
                            dim: {
                                "molecules": len(stratum),
                                "molecules_improved": int(np.count_nonzero(molecule_means[stratum] < 0)),
                                "mean_difference": float(molecule_means[stratum].mean()),
                            }
                            for dim, stratum in strata.items()
                        }
                else:
                    entry = comparisons
                    entry[key] = {}
                    replicate = delta[np.arange(len(panel))[None, :, None], indices].mean(axis=(1, 2))
                entry[key].update(mean_difference=panel_mean(delta),
                                  ci95=np.quantile(replicate, [0.025, 0.975]).tolist())
    with (root / "seed_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    output = {"molecules": [], "means": [], "paired_bootstrap": comparisons}
    if equal_stratum_weights:
        output["aggregation"] = {"weighting": "equal_torsion_dimensions",
                                 "dimension_counts": {dim: len(stratum) for dim, stratum in strata.items()}}
    per_molecule = []
    for name, (info, policies) in panel.items():
        output["molecules"].append({
            "id": name, "smiles": info["smiles"], "torsion_dimension": info["dimension"],
            "reference_power_per_scramble": info["power"],
            "reference_dihedrals": info["dihedrals"], "reference_seconds": info["seconds"],
        })
        for (method, budget), entries in policies.items():
            per_molecule.append({"molecule": name, "dimension": info["dimension"],
                                 "method": method, "budget": budget,
                                 "js_distance": float(np.mean([entry["js_distance"] for entry in entries])),
                                 "state_mae": float(np.mean([entry["state_mae"] for entry in entries])),
                                 "total_seconds": float(np.mean([entry["total_seconds"] for entry in entries]))})
    with (root / "molecule_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_molecule[0]))
        writer.writeheader()
        writer.writerows(per_molecule)
    for method, budget in next(iter(panel.values()))[1]:
        output["means"].append({"method": method, "budget": budget,
                                **{metric: panel_mean(scores(metric, method, budget))
                                   for metric in METRICS if budget or metric != "accepted_fraction"}})
    (root / "results.json").write_text(json.dumps(output, indent=2) + "\n")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, (metric, label, scale) in zip(axes, (
            ("js_distance", "Jensen–Shannon distance", 1),
            ("state_mae", "State probability MAE (pp)", 100))):
        for method, (name, color) in methods.items():
            means = [panel_mean(scores(metric, method, budget)) * scale for budget in BUDGETS]
            axis.plot(BUDGETS, means, "o-", color=color, label=name)
        axis.axhline(panel_mean(scores(metric, "uncorrected", 0)) * scale,
                    linestyle="--", color="#323232", label="Uncorrected")
        axis.set(xticks=BUDGETS, xlabel="Mean proposals per chain", ylabel=label)
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False)
    figure.savefig(root / "error_vs_budget.png", dpi=220)
    plt.close(figure)

    name = next(key for key in panel if key.startswith("d3"))
    reference, policies = panel[name]
    figure, axis = plt.subplots(figsize=(8, 4.2), layout="constrained")
    bins = reference["bins_degrees"]
    axis.stairs(reference["histogram"][0], bins, label="MMFF94s reference", color="#161616", linewidth=2)
    for method, (label, color) in {"uncorrected": ("Uncorrected", "#666666"), **methods}.items():
        budget = 0 if method == "uncorrected" else 20
        average = np.mean([entry["histogram"][0] for entry in policies[(method, budget)]], axis=0)
        axis.stairs(average, bins, label=label, color=color)
    axis.set(xlabel="Heavy-atom dihedral (degrees)", ylabel="Probability per 10° bin",
             title=f"GEOM-DRUGS CSV row {reference['row']} at 300 K", xlim=(-180, 180))
    axis.legend(frameon=False)
    figure.savefig(root / "representative_dihedral.png", dpi=220)
    plt.close(figure)


if __name__ == "__main__":
    main()
