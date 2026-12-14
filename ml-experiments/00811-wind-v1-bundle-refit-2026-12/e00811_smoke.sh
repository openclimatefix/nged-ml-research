#!/usr/bin/env bash
# Smoke test of experiment 811: two epochs, one farm, one development month (2026-03-01), on the
# real device and the real input files. Every output goes to a scratch folder, never to the
# experiment's data folder, and no held-out month is read. Run it only after the manager records
# the review markers, on the cores and GPU slot the manager assigns.
#
#   CORES=20-25 bash ml-experiments/00811-*/e00811_smoke.sh
set -euo pipefail
: "${CORES:?set CORES to the assigned cores}"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
SCRATCH="${SCRATCH:-$PWD/.claude/scratch/e00811_smoke}"
mkdir -p "$SCRATCH"
export E00811_DATA_DIR="$SCRATCH"
export E00811_FEATURES_DIR="$DATA_PATH_INTERNAL/ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/wind_features"
export OMP_NUM_THREADS=1
EXPS=ml-experiments
export PYTHONPATH="$EXPS/00666-one-year-backtest-of-simple-wind-and-solar-networks:$EXPS/00742-solar-backtest-with-interpolated-cloudiness:$EXPS/00745-ens-interpolation-fast-path-for-shipping-models:$EXPS/00785-solar-release-refit-2026-12:$(echo $EXPS/00811-*)"
RUN=(systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 taskset -c "$CORES" .venv/bin/python)
SCRIPT="$(echo $EXPS/00811-*)"
# 1. the pure-function self-check (CPU)
"${RUN[@]}" "$SCRIPT/e00811_selfcheck.py"
# 2. one smoke fit per arm on the real GPU: two epochs, farm W1, refit 2026-03-01, seed 100
"${RUN[@]}" "$SCRIPT/e00811_fit.py" --phase dev --epochs 2 --smoke-farm W1 --refits 2026-03-01 --seeds 105
# 3. the scoring path on that fit, at three values of k (validation rows only)
"${RUN[@]}" "$SCRIPT/e00811_calibration.py" --stage smoke
echo "smoke test finished; scratch outputs are in $SCRATCH"
