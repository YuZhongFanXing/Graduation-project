#!/usr/bin/env bash
set -euo pipefail

study="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="$(cd "$study/../.." && pwd)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$workspace/.cache/td-tmp" XDG_CACHE_HOME="$workspace/.cache"
mkdir -p "$TMPDIR"
exec 9>"$study/multiscale_queue.lock"
flock -n 9 || { echo "Another multiscale task is running" >&2; exit 1; }
exec > >(tee -a "$study/multiscale_queue.log") 2>&1

if [[ -x /opt/venv/bin/python ]]; then
    cpu="${TD_CPU_PYTHON:-/opt/venv/bin/python}"
    gpu="${TD_PYTHON:-/opt/venv/bin/python}"
else
    cpu="${TD_CPU_PYTHON:-$workspace/.envs/td-debug/bin/python}"
    gpu="${TD_PYTHON:-$workspace/.envs/td-cuda/bin/python}"
fi
"$cpu" -c 'import numpy, scipy, rdkit, torch, torch_geometric, torch_scatter, torch_cluster'

run_stage() {
    local stage="$1"
    echo "$(date -u +'%Y-%m-%dT%H:%M:%SZ') starting $stage"
    case "$stage" in
        confirm-reference) "$cpu" -u "$study/atlas_table4.py" reference confirm ;;
        confirm-initialize)
            "$gpu" -c 'import torch; assert torch.cuda.is_available(), "GPU unavailable"'
            "$gpu" -u "$study/atlas_table4.py" initialize confirm
            ;;
        confirm) "$cpu" -u "$study/multiscale_confirm.py" confirm ;;
        report) "$cpu" -u "$study/multiscale_confirm.py" report ;;
        *) echo "Unknown stage: $stage" >&2; return 2 ;;
    esac
    echo "$(date -u +'%Y-%m-%dT%H:%M:%SZ') finished $stage"
}

if [[ "${1:-}" == all ]]; then
    for stage in confirm-reference confirm-initialize confirm report; do
        run_stage "$stage"
    done
elif [[ -n "${1:-}" ]]; then
    run_stage "$1"
else
    echo "Usage: bash $0 {all|confirm-reference|confirm-initialize|confirm|report}" >&2
    exit 2
fi
