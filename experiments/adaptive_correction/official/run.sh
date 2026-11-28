#!/usr/bin/env bash
set -euo pipefail
folder="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="$(cd "$folder/../../.." && pwd)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TMPDIR="$workspace/.cache/td-tmp" XDG_CACHE_HOME="$workspace/.cache"
python="$workspace/.envs/td-cuda/bin/python"
cd "$workspace/torsional-diffusion"
csv="$PWD/data/DRUGS/test_smiles_corrected.csv"
truth="$PWD/data/DRUGS/test_mols.pkl"
model="$workspace/assets/models/torsional-diffusion/drugs_default"
(cd "$model" && sha256sum -c SHA256SUMS)
limit="${1:-20}"
output="$folder/conformers_${limit}.pkl"
if [ ! -f "$output" ]; then
    "$python" -u - "$csv" "$model" "$output.partial" "$limit" <<'PY' > "$folder/generate_${limit}.log" 2>&1
import random, runpy, sys
from pathlib import Path
import numpy as np
import torch
csv, model, output, limit = sys.argv[1:]
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(), torch.__version__)
sys_path = str(Path.cwd())
sys.path.insert(0, sys_path)
sys.argv = ['generate_confs.py', '--test_csv', csv, '--model_dir', model, '--out', output,
            '--inference_steps', '20', '--batch_size', '16', '--no_energy']
if int(limit):
    sys.argv += ['--limit_mols', limit]
random.seed(2026)
np.random.seed(2026)
torch.manual_seed(2026)
runpy.run_path('generate_confs.py', run_name='__main__')
PY
    mv "$output.partial" "$output"
fi
if [ ! -f "$truth" ]; then
    echo "Reference conformers unavailable at $truth" >&2
    exit 3
fi
"$python" - "$csv" "$truth" "$limit" <<'PY'
import csv, pickle, sys
from rdkit import Chem
table, reference, limit = sys.argv[1:]
with open(table) as fin:
    rows = list(csv.DictReader(fin))
with open(reference, 'rb') as fin:
    molecules = pickle.load(fin)
rows = rows[:int(limit) or None]
missing = [row['smiles'] for row in rows if not molecules.get(row['smiles'])]
if missing:
    raise SystemExit(f"Missing {len(missing)}/{len(rows)} reference conformer sets")
print(f"Reference keys present for all {len(rows)} rows")
PY
"$python" -u evaluate_confs.py --confs "$output" --test_csv "$csv" --true_mols "$truth" \
    --limit_mols "$limit" --n_workers 4 > "$folder/evaluate_${limit}.log" 2>&1
awk '/^threshold 0.75$/{n=5} n>0{print; n--} /conformer sets compared/' "$folder/evaluate_${limit}.log" > "$folder/metrics_${limit}.txt"
