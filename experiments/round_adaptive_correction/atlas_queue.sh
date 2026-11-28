#!/usr/bin/env bash
set -euo pipefail

study="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="$(cd "$study/../.." && pwd)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$workspace/.cache/td-tmp" XDG_CACHE_HOME="$workspace/.cache"
mkdir -p "$TMPDIR"
exec 9>"$study/atlas_queue.lock"
flock -n 9 || { echo "Another atlas task is running" >&2; exit 1; }
exec > >(tee -a "$study/atlas_queue.log") 2>&1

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
        lock)
            "$cpu" -u "$study/atlas_table1.py" lock
            "$cpu" -u "$study/atlas_table4.py" lock
            ;;
        pilot-reference) "$cpu" -u "$study/atlas_table4.py" reference pilot ;;
        pilot-initialize) "$cpu" -u "$study/atlas_table4.py" initialize pilot ;;
        pilot-table4) "$cpu" -u "$study/atlas_table4.py" evaluate pilot ;;
        pilot-table1) "$cpu" -u "$study/atlas_table1.py" pilot ;;
        select) "$cpu" -u "$study/atlas_report.py" select ;;
        diagnose) "$cpu" -u "$study/atlas_diagnostics.py" run ;;
        diagnose-reference) "$cpu" -u "$study/atlas_diagnostics.py" reference ;;
        geometry-relaxation) "$cpu" -u "$study/geometry_relaxation.py" run ;;
        geometry-preprocess) "$cpu" -u "$study/geometry_preprocess.py" run ;;
        confirm-reference) "$cpu" -u "$study/atlas_table4.py" reference confirm ;;
        confirm-initialize)
            "$gpu" -c 'import torch; assert torch.cuda.is_available(), "GPU unavailable"'
            "$gpu" -u "$study/atlas_table4.py" initialize confirm
            ;;
        confirm-table4) "$cpu" -u "$study/atlas_table4.py" evaluate confirm ;;
        confirm-table1) "$cpu" -u "$study/atlas_table1.py" confirm ;;
        report) "$cpu" -u "$study/atlas_report.py" report ;;
        smoke)
            "$cpu" -u "$study/atlas_table4.py" reference pilot
            "$cpu" -u "$study/atlas_table4.py" initialize pilot
            "$cpu" -u "$study/atlas_table4.py" smoke
            "$cpu" -u "$study/atlas_table1.py" smoke
            ;;
        *) echo "Unknown stage: $stage" >&2; return 2 ;;
    esac
    echo "$(date -u +'%Y-%m-%dT%H:%M:%SZ') finished $stage"
}

if [[ "${1:-}" == all ]]; then
    for stage in lock pilot-reference pilot-initialize pilot-table4 pilot-table1 select \
                 confirm-reference confirm-initialize confirm-table4 confirm-table1 report; do
        run_stage "$stage"
    done
elif [[ -n "${1:-}" ]]; then
    run_stage "$1"
else
    echo "Usage: bash $0 {all|lock|smoke|pilot-reference|pilot-initialize|pilot-table4|pilot-table1|select|diagnose|diagnose-reference|geometry-relaxation|geometry-preprocess|confirm-reference|confirm-initialize|confirm-table4|confirm-table1|report}" >&2
    exit 2
fi
