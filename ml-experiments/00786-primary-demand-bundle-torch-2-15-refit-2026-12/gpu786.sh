#!/bin/bash
# Experiment 786: copy of experiment 677's `gpu.sh` that pins the cores and caps memory and swap.
# usage: CORES=28-31 MEM_CAP=14G gpu786.sh SCRIPT [args]; SCRIPT is relative to ml-experiments/ (as in gpu.sh,
# the path is relative to the folder of experiment 677, so `../00786-*/e00786_run.py`). One GPU process,
# 1 thread of OpenMP and BLAS, MemorySwapMax 0.
D="$(cd "$(dirname "$0")/../00677-"* && pwd)"
R=$(cd "$D/../.." && pwd)
cd $R
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
: "${CORES:?set CORES, e.g. 28-31}"
export DATA_PATH_INTERNAL
source ml-experiments/00524*/env.sh
exec systemd-run --user --scope -q -p MemoryMax="${MEM_CAP:-14G}" -p MemorySwapMax=0 -p OOMPolicy=continue \
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 PYTHONPATH="$PYTHONPATH" \
  DATA_PATH_INTERNAL=$DATA_PATH_INTERNAL NGED_S3_BUCKET_URL=x NGED_S3_BUCKET_ACCESS_KEY=x NGED_S3_BUCKET_SECRET=x \
  taskset -c "$CORES" $R/.venv/bin/python $D/"$@"
