#!/bin/bash
# Experiment 785: release refit at 2026-12-01 (20 seeds) with experiment 745's unedited fit script.
# Run from the worktree root with DATA_PATH_INTERNAL set. Cores 16-23, 1-thread BLAS, light-tier cap 1 h.
set -eu
: "${DATA_PATH_INTERNAL:?}"
E=$DATA_PATH_INTERNAL/ml-experiments/00785-solar-release-refit-2026-12
R=$E/release
export E00745_DATA_DIR=$R NGED_S3_BUCKET_URL=https://example.com NGED_S3_BUCKET_ACCESS_KEY=dummy NGED_S3_BUCKET_SECRET=dummy
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MLFLOW_DISABLE_AGENT_HINT=1
P=ml-experiments
export PYTHONPATH=$P/00666-one-year-backtest-of-simple-wind-and-solar-networks:$P/00742-solar-backtest-with-interpolated-cloudiness:$P/00743-solar-backtest-with-mean-preserving-spline-cloudiness
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU busy"; exit 75; fi
start=$(date -u +%FT%TZ)
set +e
systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 -p OOMPolicy=continue -p RuntimeMaxSec=3600 \
  taskset -c 16-23 .venv/bin/python $P/00745-ens-interpolation-fast-path-for-shipping-models/e00745_solar_fit.py \
  --arm PM30 --refits 2026-12-01 --seeds $(seq -s' ' 100 119)
code=$?
printf 'release_PM30_2026-12-01\tgpu\t%s\t%s\t%s\n' "$start" "$(date -u +%FT%TZ)" "$code" >> "$E/logs/phase_times.tsv"
exit $code
