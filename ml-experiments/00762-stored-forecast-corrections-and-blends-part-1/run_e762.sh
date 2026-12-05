#!/usr/bin/env bash
# Run one python script of experiment 762 on CPU cores 24-31, capped at 16 GB, one BLAS thread.
# Usage: run_e762.sh <script.py> [args...]   (run from the repository root)
set -euo pipefail
export DATA_PATH_INTERNAL="${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
export NGED_S3_BUCKET_URL=https://example.com NGED_S3_BUCKET_ACCESS_KEY=dummy NGED_S3_BUCKET_SECRET=dummy
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
HERE=ml-experiments/00762-stored-forecast-corrections-and-blends-part-1
PP="ml-experiments/00761-gsp-msa-seam-stitching-and-recalibration:$HERE"
while read -r folder; do PP="$PP:ml-experiments/$folder"; done \
  < ml-experiments/00754-primary-demand-seed-spread-training-settings/pythonpath_folders.txt
script="$1"; shift
exec taskset -c 24-31 systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 \
  -p OOMPolicy=continue env PYTHONPATH="$PP" .venv/bin/python "$HERE/$script" "$@"
