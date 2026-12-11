#!/bin/bash
# Experiment 787 gate P0: rerun experiment 776's bundle export (prediction only, CPU) on the current lock
# (torch 2.15.0). Reads a copy of experiment 776's stored arm R networks under
# $DATA_PATH_INTERNAL/ml-experiments/00787-*/gate/arm_R and writes the bundle to gate/bundle_2026-12.
# Nothing under experiment 776's data folder is written. `gate_compare.py` then compares the fixtures with
# experiment 776's bundle. Run from the worktree root: CORES=28-31 ml-experiments/00787-*/gate_export.sh
set -eu
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
D=$DATA_PATH_INTERNAL/ml-experiments
X=$(echo $D/00787-*)
O=$(echo $D/00776-*)
G=$X/gate
S=ml-experiments/00787-gsp-bundle-torch-2-15-refit-2026-12
mkdir -p "$G"
rm -rf "$G/arm_R" "$G/bundle_2026-12" "$G/bundle_2026-12.partial"
cp -a --reflink=auto "$O/arm_R" "$G/arm_R"
export E00787_ROOT="$G" E00787_REFIT_TIME=2026-12-08T00:00:00+00:00 E00787_TEST_FROM=2026-12-01 E00669_HIDE=0
CUDA_VISIBLE_DEVICES="" $S/scoped.sh 16G $S/e00787_run.py bundle --month 2026-12 --out "$G/bundle_2026-12"
