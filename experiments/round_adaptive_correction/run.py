"""Run the four-round correction study with disjoint validation and test panels."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent / "adaptive_correction"
sys.path.insert(0, str(BASELINE))

import experiment
import report

METHODS = {
    "fixed": ("Fixed", "#2674a4"),
    "adaptive": ("One-shot adaptive", "#7757a7"),
    "round_random": ("Round-wise random", "#70823c"),
    "round_adaptive": ("Round-wise adaptive", "#c5542d"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "validate", "validation-panel", "test", "report"])
    parser.add_argument("--dimension", type=int, choices=[2, 3, 4])
    options = parser.parse_args()
    experiment.RDLogger.DisableLog("rdApp.warning")

    if options.stage == "prepare":
        if options.dimension is None:
            parser.error("prepare requires --dimension")
        references = list(BASELINE.glob("molecules/*/reference.json"))
        if len(references) != 6:
            raise RuntimeError("Expected six validation molecules")
        excluded = [json.loads(path.read_text())["smiles"] for path in references]
        experiment.prepare(options.dimension, 22, output_root=ROOT, excluded_smiles=excluded)
    elif options.stage == "validate":
        experiment.run(validation=True, round_policies=True)
    elif options.stage == "validation-panel":
        experiment.run(output_root=ROOT / "validation", reference_root=BASELINE,
                       reuse_initial=True, round_policies=True)
    elif options.stage == "test":
        dimensions = [options.dimension] if options.dimension else None
        experiment.run(output_root=ROOT, dimensions=dimensions, round_policies=True)
    else:
        for panel in (ROOT / "validation", ROOT):
            report.main(panel, METHODS, "round_adaptive", ("adaptive", "round_random", "fixed"))


if __name__ == "__main__":
    main()
