#!/usr/bin/env bash
# Experiment 747: run a script of this folder on cores 24 to 29 in a memory-capped scope.
# Usage (from the repository root): bash ml-experiments/00747-*/run.sh e00747_calibrate.py [--smoke]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
pp="$here"
for n in 00704 00668 00667 00521 00087 00377 00378 00511 00435 00578 00422 00397 00410 00510 00402 00391 \
    00400 00381 00428 00565 00454 00404 00470 00448 00425 00407 00418; do
    for d in "$root"/ml-experiments/"$n"-*; do pp="$pp:$d"; done
done
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL first}"
script="$1"
shift
exec systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -p OOMPolicy=continue \
    env PYTHONPATH="$pp" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    POLARS_MAX_THREADS=6 taskset -c 24-29 "$root/.venv/bin/python" "$here/$script" "$@"
