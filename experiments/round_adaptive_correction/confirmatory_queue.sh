#!/usr/bin/env bash
set -euo pipefail

study="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="$(cd "$study/../.." && pwd)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TMPDIR="$workspace/.cache/td-tmp" XDG_CACHE_HOME="$workspace/.cache"
export MPLCONFIGDIR="$workspace/.cache/td-matplotlib"
mkdir -p "$TMPDIR" "$study/confirmatory"

exec 9>"$study/confirmatory/run.lock"
flock -n 9
exec >>"$study/confirmatory/run.log" 2>&1
gpu_python="${TD_PYTHON:-$workspace/.envs/td-cuda/bin/python}"
cpu_python="${TD_CPU_PYTHON:-$workspace/.envs/td-debug/bin/python}"
"$cpu_python" -u "$study/confirmatory.py" prepare
"$gpu_python" -u "$study/confirmatory.py" smoke
"$gpu_python" -u "$study/confirmatory.py" test
"$cpu_python" -u "$study/confirmatory.py" report
