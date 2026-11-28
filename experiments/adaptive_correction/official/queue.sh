#!/usr/bin/env bash
set -euo pipefail

official="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="$(cd "$official/../../.." && pwd)"
cd "$workspace"

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TMPDIR="$workspace/.cache/td-tmp" XDG_CACHE_HOME="$workspace/.cache"
mkdir -p "$TMPDIR"

python="${TD_PYTHON:-$workspace/.envs/td-cuda/bin/python}"
"$python" -c 'import torch, torch_cluster, torch_scatter; from rdkit import Chem; print(f"PyTorch {torch.__version__} on {torch.cuda.get_device_name()}", flush=True)'
test -s "$workspace/torsional-diffusion/data/DRUGS/test_mols.pkl"
if [[ "${1:-}" == "--check" ]]; then
    exit 0
fi

exec flock -n "$official/full.lock" "$python" -u "$official/full.py" 1000 >> "$official/full.log" 2>&1
