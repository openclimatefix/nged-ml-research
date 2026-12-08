#!/bin/bash
# usage: E00774_REFIT_TIME=2026-12-08T00:00:00+00:00 run_export.sh MONTH ORIGINS...   (arm drop only)
# Copy of experiment 705's run_export.sh for experiment 774's chain (arms/drop of this experiment's data folder).
# 1. e00774_capture.py reruns the prediction pass of the stored models on the GPU (one process, through
#    experiment 677's gpu.sh, 14 GB host cap) in a scratch root; 2. e00774_export.py (CPU) writes the
#    format 1 bundle; 3. e00774_check.py reloads it in a clean interpreter.
set -e
D="$(cd "$(dirname "$0")" && pwd)"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
: "${E00774_REFIT_TIME:?set E00774_REFIT_TIME}"
M=$1; shift; ORIGINS="$*"
X=$DATA_PATH_INTERNAL/ml-experiments/00774-primary-substation-nn-v1-refit-2026-12
R=$X/arms/drop
CHAIN=$R/chains/5/$M/work
S=$X/scratch/drop_$M
mkdir -p $S $X/logs
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
"$D"/../00677-*/gpu.sh ../$(basename "$D")/e00774_capture.py --arm drop --month $M --origins $ORIGINS \
  --source-root $R --chain-work $CHAIN --stats-work $CHAIN --scratch $S --out $S/dump.npz \
  --refit-time $E00774_REFIT_TIME > $X/logs/capture_drop_$M.log 2>&1
cd "$D/../.."
source ml-experiments/00524*/env.sh
.venv/bin/python "$D"/e00774_export.py --arm drop --month $M --refit-time $E00774_REFIT_TIME --dump $S/dump.npz \
  --out $X/bundles/drop/$M --source-root $R --chain-work $CHAIN --stats-work $CHAIN
.venv/bin/python "$D"/e00774_check.py $X/bundles/drop/$M
