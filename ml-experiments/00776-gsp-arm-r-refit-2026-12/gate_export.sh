#!/bin/bash
# Experiment 776 gate P0: rerun experiment 740's phase B export (prediction only, CPU) for the 2026-10
# refit on the upgraded dependency stack. Reads a copy of arm R's stored networks under
# $DATA_PATH_INTERNAL/ml-experiments/00776-*/gate/arm_R and writes the bundle to gate/bundle_2026-10.
# Nothing under experiment 740's data folder is written. Run from the worktree root.
set -eu
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
source ml-experiments/00524*/env.sh
D=$DATA_PATH_INTERNAL/ml-experiments
G=$(echo $D/00776-*)/gate
OLD=$(echo $D/00740-*)
rm -rf "$G/bundle_2026-10" "$G/bundle_2026-10.partial"
systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 \
  CUDA_VISIBLE_DEVICES="" E00740_ROOT="$G" E00669_HIDE=0 PYTHONPATH="$PYTHONPATH" \
  taskset -c 16-23 .venv/bin/python ml-experiments/00740-*/e00740_bundle.py --month 2026-10 \
  --out "$G/bundle_2026-10" --contrasts "$OLD/scores/test/contrasts.json"
