"""Exploratory narrow-kernel screen on the existing Table 4 pilot."""

import argparse
import json
from pathlib import Path

import numpy as np

import atlas_sampler
import atlas_table4 as source
from multiscale_sampler import MultiScaleAtlas


ROOT = Path(__file__).resolve().parent / "atlas" / "width_screen"
BASELINE = "atlas_p50_s30_b2"
WIDTHS = (25, 20, 15, 10)
MIXTURES = {"multiscale_p50_n50": .5, "multiscale_p50_n75": .75}


def run(limit=None):
    for row, molecule in source.selected_tasks("pilot", limit):
        source_folder = source.folder(row, "pilot")
        reference = json.loads((source_folder / "reference.json").read_text())
        if not reference["converged"]:
            continue
        geometry = source.previous.sampler().PaperGeometry(molecule)
        target = source.Target(geometry)
        folder = ROOT / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        for seed in source.SEEDS[:1] if limit else source.SEEDS:
            output = folder / f"seed-{seed}.json"
            original = json.loads((source_folder / f"seed-{seed}.json").read_text())
            baseline = original["scores"][BASELINE]
            if output.exists():
                record = json.loads(output.read_text())
                if record["seed"] != seed or record["scores"][BASELINE] != baseline:
                    raise ValueError(f"Baseline checkpoint changed: {output}")
            else:
                record = {"seed": seed, "scores": {BASELINE: baseline}}
            with np.load(source_folder / f"initial-{seed}.npz") as data:
                initial = data["initial"]
            for width in WIDTHS:
                method = f"atlas_p50_s{width}_b2"
                if method in record["scores"]:
                    continue
                endpoints, calls, moves, seconds = atlas_sampler.sample(
                    target, initial, source.BUDGET, seed, global_probability=.5,
                    sigma_degrees=width, distance_bias=2)
                if calls != source.SAMPLES * (source.BUDGET + 1):
                    raise AssertionError("Target-evaluation budget changed")
                record["scores"][method] = {
                    **source.previous.measures(geometry, reference["reference"], endpoints),
                    "target_evaluations": calls, "moves": moves,
                    "correction_seconds": seconds}
                source.previous.e.write_json(output, record)
            for method, narrow_probability in MIXTURES.items():
                if method in record["scores"]:
                    continue
                proposal = MultiScaleAtlas(initial, narrow_probability)
                endpoints, calls, moves, seconds = atlas_sampler.sample(
                    target, initial, source.BUDGET, seed, global_probability=.5,
                    proposal_atlas=proposal)
                if calls != source.SAMPLES * (source.BUDGET + 1):
                    raise AssertionError("Target-evaluation budget changed")
                record["scores"][method] = {
                    **source.previous.measures(geometry, reference["reference"], endpoints),
                    "target_evaluations": calls, "moves": moves,
                    "correction_seconds": seconds}
                source.previous.e.write_json(output, record)
        print(f"{row['id']}: width screen complete", flush=True)
    summarize(limit)


def summarize(limit=None):
    rows = []
    for row, _ in source.selected_tasks("pilot", limit):
        paths = sorted((ROOT / row["id"]).glob("seed-*.json"))
        runs = [json.loads(path.read_text()) for path in (paths[:1] if limit else paths)]
        if runs:
            rows.append({"id": row["id"], "dimension": row["dimension"], "runs": runs})
    expected = {BASELINE, *(f"atlas_p50_s{width}_b2" for width in WIDTHS), *MIXTURES}
    if any(set(run["scores"]) != expected for row in rows for run in row["runs"]):
        raise ValueError("Incomplete width-screen checkpoint")
    means = {}
    for method in sorted(expected):
        means[method] = {metric: float(np.mean([
            np.mean([run["scores"][method][metric] for run in row["runs"]])
            for row in rows])) for metric in ("js", "state_mae")}
        moves = [run["scores"][method]["moves"] for row in rows for run in row["runs"]]
        accepted = sum(move["accepted"]["global"] for move in moves)
        attempted = sum(move["attempted"]["global"] for move in moves)
        means[method]["global_acceptance"] = accepted / attempted
    result = {"status": "exploratory pilot reuse", "molecules": len(rows),
              "seeds_per_molecule": 1 if limit else len(source.SEEDS),
              "target_evaluations_per_seed": source.SAMPLES * (source.BUDGET + 1),
              "means": means, "per_molecule": rows}
    source.previous.e.write_json(ROOT / ("smoke.json" if limit else "pilot.json"), result)
    print(json.dumps({"molecules": len(rows), "means": means}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    run(parser.parse_args().limit)
