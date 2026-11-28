#!/usr/bin/env bash
set -euo pipefail

workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
model_dir="${TD_MODEL_DIR:-$workspace/assets/models/torsional-diffusion/drugs_default}"
python_bin="${TD_PYTHON:-/opt/venv/bin/python}"
run_dir="$workspace/debug"
device="${TD_DEVICE:-cpu}"
output="${TD_SMOKE_OUT:-$run_dir/smoke.pkl}"

(cd "$model_dir" && sha256sum -c SHA256SUMS)
cd "$workspace/torsional-diffusion"
case "$device" in
    cpu) export CUDA_VISIBLE_DEVICES="" ;;
    cuda)
        "$python_bin" -c 'import torch; print("CUDA device:", torch.cuda.get_device_name())'
        ;;
    *) echo "TD_DEVICE must be cpu or cuda" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

"$python_bin" generate_confs.py \
    --model_dir "$model_dir" \
    --test_csv "$run_dir/smoke.csv" \
    --inference_steps 20 \
    --single_conf \
    --confs_per_mol 8 \
    --batch_size 8 \
    --no_energy \
    --out "$output"

"$python_bin" - "$output" <<'PY'
import math
import pickle
import sys
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

with Path(sys.argv[1]).open("rb") as result:
    conformers = pickle.load(result)["CCCC"]

assert len(conformers) == 8, f"Expected 8 conformers, got {len(conformers)}"
assert all(mol.n_rotable_bonds > 0 for mol in conformers), "Model did not run torsional updates"
assert len({mol.GetConformer().GetPositions().round(4).tobytes() for mol in conformers}) > 1
energies = []
for mol in conformers:
    properties = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    assert properties is not None, "MMFF94s parameters are unavailable"
    force_field = AllChem.MMFFGetMoleculeForceField(mol, properties)
    energy = force_field.CalcEnergy()
    assert math.isfinite(energy), "Nonfinite MMFF94s energy"
    energies.append(energy)

print(f"Verified {len(energies)} {Chem.MolToSmiles(Chem.RemoveHs(conformers[0]))} conformers")
print(f"MMFF94s energy range: {min(energies):.6f} to {max(energies):.6f} kcal/mol")
PY
