#!/usr/bin/env bash
# Run one experiment 744 script on cores 16-23, CPU only, one BLAS thread, in a memory-capped scope.
#
#   ml-experiments/00744-*/e00744_run.sh <memory cap, e.g. 8G> <script.py> [arguments...]
#
# DATA_PATH_INTERNAL and the three NGED_S3_* variables must be exported first, as CLAUDE.md says.
set -euo pipefail
cap="$1"
shift
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
spline="$(ls -d "$repo"/ml-experiments/00743-*)"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"
cd "$repo"
exec systemd-run --user --scope --quiet -p MemoryMax="$cap" -p MemorySwapMax=0 -p OOMPolicy=continue \
    env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 PYTHONPATH="$here:$spline" \
    taskset -c 16-23 "$repo/.venv/bin/python" "$here/$1" "${@:2}"
