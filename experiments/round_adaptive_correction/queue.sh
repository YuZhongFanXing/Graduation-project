#!/usr/bin/env bash
set -euo pipefail

study="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="$(cd "$study/../.." && pwd)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TMPDIR="$workspace/.cache/td-tmp" XDG_CACHE_HOME="$workspace/.cache"
export MPLCONFIGDIR="$workspace/.cache/td-matplotlib"
mkdir -p "$TMPDIR" "$study/expanded"

if [[ "${1:-}" != "--locked" ]]; then
    exec flock -n "$study/expanded/run.lock" bash "$0" --locked >> "$study/expanded/run.log" 2>&1
fi

gpu_python="${TD_PYTHON:-$workspace/.envs/td-cuda/bin/python}"
cpu_python="${TD_CPU_PYTHON:-$workspace/.envs/td-debug/bin/python}"
"$gpu_python" -u "$study/expanded.py" smoke
"$cpu_python" -u "$study/expanded.py" prepare
"$gpu_python" -u "$study/expanded.py" test
"$cpu_python" -u "$study/expanded.py" report
