#!/usr/bin/env bash
set -euo pipefail

study="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="$(cd "$study/../.." && pwd)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$workspace/.cache/td-tmp" XDG_CACHE_HOME="$workspace/.cache"
export MPLCONFIGDIR="$workspace/.cache/td-matplotlib"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"

exec 9>"$study/paper_queue.lock"
flock -n 9 || { echo "Another paper comparison task is running" >&2; exit 1; }
exec > >(tee -a "$study/paper_queue.log") 2>&1

if [[ -x /opt/venv/bin/python ]]; then
    cpu="${TD_CPU_PYTHON:-/opt/venv/bin/python}"
    gpu="${TD_PYTHON:-/opt/venv/bin/python}"
elif [[ -f /opt/conda/lib/python3.10/encodings/__init__.py ]]; then
    cpu="${TD_CPU_PYTHON:-/home/jovyan/bishe/.envs/td-debug/bin/python}"
    gpu="${TD_PYTHON:-/home/jovyan/bishe/.envs/td-cuda/bin/python}"
else
    echo "Incompatible image: expected /opt/venv/bin/python or Python 3.10 at /opt/conda." >&2
    exit 2
fi
"$cpu" -c 'import numpy, scipy, rdkit, torch, torch_geometric, torch_scatter, torch_cluster, spyrmsd, yaml'
echo "Using CPU Python: $cpu"
echo "Using GPU Python: $gpu"

run_stage() {
    local stage="$1"
    echo "$(date -u +'%Y-%m-%dT%H:%M:%SZ') starting $stage"
    case "$stage" in
        check)
            "$gpu" -c 'import torch; assert torch.cuda.is_available(), "CUDA GPU is unavailable"; print(torch.cuda.get_device_name(0))'
            ;;
        table1)
            "$cpu" -u "$study/paper_table1/run.py" --rows 1000 --workers 1 --verify-baseline
            ;;
        ais)
            "$cpu" -u "$study/paper_ais/reproduce.py" --workers 1
            ;;
        reference)
            "$cpu" -u "$study/paper_table4/compare.py" reference --workers 1
            ;;
        bg-panel)
            "$gpu" -u "$study/paper_table4/official_bg/run.py" --panel-only
            ;;
        compare)
            "$cpu" -u "$study/paper_table4/compare.py" compare --workers 1
            ;;
        compare-bg)
            "$cpu" -u "$study/paper_table4/compare.py" compare-bg
            ;;
        bg-full)
            "$gpu" -u "$study/paper_table4/official_bg/run.py"
            ;;
        *)
            echo "Unknown stage: $stage" >&2
            return 2
            ;;
    esac
    echo "$(date -u +'%Y-%m-%dT%H:%M:%SZ') finished $stage"
}

if [[ "${1:-all}" == all ]]; then
    run_stage check
    for stage in table1 ais reference bg-panel compare compare-bg bg-full; do
        run_stage "$stage"
    done
else
    run_stage "$1"
fi
