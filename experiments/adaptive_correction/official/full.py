"""Run the upstream benchmark in resumable CSV shards."""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[2]
SOURCE = WORKSPACE / "torsional-diffusion"
TABLE = SOURCE / "data/DRUGS/test_smiles_corrected.csv"
TRUTH = TABLE.with_name("test_mols.pkl")
MODEL = WORKSPACE / "assets/models/torsional-diffusion/drugs_default"
PAPER = [72.7, 80.0, 0.582, 0.565, 55.2, 56.9, 0.778, 0.729]


def run_shard(stage, table, predictions, output):
    import numpy as np
    os.chdir(SOURCE)
    sys.path.insert(0, str(SOURCE))
    random.seed(2026)
    np.random.seed(2026)
    if stage == "generate":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.manual_seed(2026)
        sys.argv = ["generate_confs.py", "--test_csv", table, "--model_dir", str(MODEL),
                    "--out", output, "--inference_steps", "20", "--batch_size",
                    os.environ.get("TD_OFFICIAL_BATCH_SIZE", "16"), "--no_energy"]
        runpy.run_path(sys.argv[0], run_name="__main__")
    else:
        import pickle
        from functools import lru_cache
        from rdkit import Chem
        from rdkit.Chem import AllChem
        with open(predictions, "rb") as stream:
            generated = pickle.load(stream)
        with open(table) as stream:
            corrected = {row["corrected_smiles"] for row in csv.DictReader(stream)}
        if not corrected.intersection(generated):
            Path(output).write_text(json.dumps({"rows": [], "model_failures": len(corrected)}))
            return
        # GetBestAlignmentTransform uses the same RDKit optimizer and symmetry
        # matching as GetBestRMS, but leaves the probe coordinates alone. This
        # lets each worker reuse its hydrogen-stripped conformers.
        remove_hydrogens = Chem.RemoveHs
        native_rmsd = AllChem.GetBestRMS
        @lru_cache(maxsize=8192)
        def without_hydrogens(molecule):
            return remove_hydrogens(molecule)

        def strip(molecule, *args, **kwargs):
            if args or kwargs:
                return remove_hydrogens(molecule, *args, **kwargs)
            return without_hydrogens(molecule)

        def rmsd(probe, reference):
            return AllChem.GetBestAlignmentTransform(probe, reference, maxIters=50)[0]

        if os.environ.get("TD_OFFICIAL_NATIVE") != "1":
            Chem.RemoveHs = strip
            AllChem.GetBestRMS = rmsd
        # Register the worker globals on a real module so forked Pool workers can pickle the callable.
        import types
        module = types.ModuleType("td_upstream_evaluation")
        sys.modules[module.__name__] = module
        module.__file__ = str(SOURCE / "evaluate_confs.py")
        sys.argv = ["evaluate_confs.py", "--confs", predictions, "--test_csv", table,
                    "--true_mols", str(TRUTH), "--n_workers", "4"]
        try:
            exec(compile(Path(module.__file__).read_bytes(), module.__file__, "exec"), module.__dict__)
        finally:
            Chem.RemoveHs = remove_hydrogens
            AllChem.GetBestRMS = native_rmsd
        index = int(np.flatnonzero(module.threshold_ranges == 0.75)[0])
        rows = []
        for key, stats in zip(module.results, module.stats):
            cr, mr, cp, mp = stats
            rows.append({"smiles": key[0], "corrected_smiles": key[1],
                         "recall_coverage": float(cr[index]), "recall_amr": float(mr) if np.isfinite(mr) else None,
                         "precision_coverage": float(cp[index]), "precision_amr": float(mp) if np.isfinite(mp) else None})
        Path(output).write_text(json.dumps({"rows": rows, "model_failures": module.num_failures},
                                           indent=2, allow_nan=False))


def launch(stage, table, predictions, output, log):
    temporary = output.with_suffix(".partial")
    batch_sizes = ("16", "8", "4", "1") if stage == "generate" else ("16",)
    for batch in batch_sizes:
        with log.open("a") as stream:
            print(f"Starting {stage} with generation batch size {batch}", file=stream, flush=True)
            process = subprocess.run(
                [sys.executable, __file__, stage, str(table), str(predictions), str(temporary)],
                stdout=stream, stderr=subprocess.STDOUT,
                env={**os.environ, "TD_OFFICIAL_BATCH_SIZE": batch},
            )
        if process.returncode == 0:
            temporary.replace(output)
            return
        if stage != "generate" or "out of memory" not in log.read_text().lower() or batch == "1":
            process.check_returncode()


def summarize(shards, count, output):
    import numpy as np
    rows = [row for shard in shards for row in shard["rows"]]
    failures = sum(shard["model_failures"] for shard in shards)
    with output.with_name(f"molecule_metrics_{count}.csv").open("w", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    observed = []
    for key in ("recall_coverage", "recall_amr", "precision_coverage", "precision_amr"):
        values = [row[key] for row in rows if row[key] is not None]
        if "coverage" in key:
            values = [100 * value for value in values] + [0] * failures
        observed.extend([float(np.mean(values)), float(np.median(values))] if values else [None, None])
    labels = [f"{metric}_{stat}" for metric in ("recall_coverage_pct", "recall_amr_angstrom",
                                                "precision_coverage_pct", "precision_amr_angstrom")
              for stat in ("mean", "median")]
    comparison = dict(zip(labels, observed))
    if count == 1000:
        comparison = {key: {"observed": val, "paper": paper, "difference": val - paper if val is not None else None}
                      for key, val, paper in zip(labels, observed, PAPER)}
    output.write_text(json.dumps({"requested": count, "evaluated": len(rows), "model_failures": failures,
                                  "additional_alignment_failures": sum(row["recall_amr"] is None for row in rows),
                                  "no_eligible_reference": count - len(rows) - failures,
                                  "threshold_angstrom": 0.75, "metrics": comparison}, indent=2) + "\n")


def main(count):
    if not TRUTH.is_file():
        raise FileNotFoundError(TRUTH)
    with TABLE.open() as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)[:count]
    assert len(rows) == count
    def evaluate(directory, table, predictions, metrics):
        if not metrics.exists():
            launch("evaluate", table, predictions, metrics, directory / "evaluate.log")
        print(f"Official evaluation checkpoint {directory.name}/{count}", flush=True)
        return json.loads(metrics.read_text())

    futures = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for start in range(0, count, 20):
            directory = ROOT / "shards" / f"{start + 1:04d}-{start + 20:04d}"
            directory.mkdir(parents=True, exist_ok=True)
            table = directory / "test.csv"
            with table.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows[start:start + 20])
            predictions = directory / "conformers.pkl"
            metrics = directory / "metrics.json"
            if not predictions.exists():
                launch("generate", table, predictions, predictions, directory / "generate.log")
                print(f"Generated shard {directory.name}/{count}", flush=True)
            futures.append(pool.submit(evaluate, directory, table, predictions, metrics))
            for future in futures:
                if future.done():
                    future.result()
        results = [future.result() for future in futures]
    summarize(results, count, ROOT / f"comparison_{count}.json")


if __name__ == "__main__":
    if sys.argv[1] in {"generate", "evaluate"}:
        run_shard(*sys.argv[1:])
    else:
        count = int(sys.argv[1])
        if count not in (20, 1000):
            raise SystemExit("Expected 20 or 1000 test molecules")
        main(count)
