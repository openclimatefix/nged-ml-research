#!/bin/bash
# Experiment 785: the reproduction refit (2026-05-01) and the release refit (2026-12-01), 20 seeds
# each, made with one torch version, by experiment 745's unedited fit script.
# usage: fit_chain.sh <torch version> <python of that version's environment>   (worktree root)
# Output: <data>/runs/torch-<version>/{repro,release}. Cores 16-23, 1-thread BLAS, 6 GB cap each.
set -eu
: "${DATA_PATH_INTERNAL:?}"
V=$1
PY=$2
E=$DATA_PATH_INTERNAL/ml-experiments/00785-solar-release-refit-2026-12
R=$E/runs/torch-$V
P=ml-experiments
mkdir -p "$R/repro/solar_inputs/PM" "$R/release/solar_inputs" "$E/logs"
for f in "$DATA_PATH_INTERNAL"/ml-experiments/00745-*/solar_inputs/PM/*; do
  ln -sf "$f" "$R/repro/solar_inputs/PM/"
done
[ -e "$R/release/solar_inputs/PM" ] || ln -s "$E/shared/solar_inputs_release/PM" "$R/release/solar_inputs/PM"
for part in repro release; do
  "$PY" "$P/00785-solar-release-refit-2026-12/record_environment.py" "$R/$part" uv.lock
done
export NGED_S3_BUCKET_URL=https://example.com NGED_S3_BUCKET_ACCESS_KEY=dummy NGED_S3_BUCKET_SECRET=dummy
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MLFLOW_DISABLE_AGENT_HINT=1
export PYTHONPATH=$P/00666-one-year-backtest-of-simple-wind-and-solar-networks:$P/00742-solar-backtest-with-interpolated-cloudiness:$P/00743-solar-backtest-with-mean-preserving-spline-cloudiness
while read -r part refit; do
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && [ "${ALLOW_SHARED_GPU:-0}" != 1 ]; then
    echo "GPU busy; $part not started"; exit 75
  fi
  start=$(date -u +%FT%TZ)
  set +e
  E00745_DATA_DIR=$R/$part systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 \
    -p OOMPolicy=continue -p RuntimeMaxSec=3600 taskset -c 16-23 "$PY" \
    $P/00745-ens-interpolation-fast-path-for-shipping-models/e00745_solar_fit.py \
    --arm PM30 --refits "$refit" --seeds $(seq -s' ' 100 119) > "$R/$part/fit.out" 2> "$R/$part/fit.err"
  code=$?
  set -e
  printf 'torch-%s_%s_%s\tgpu\t%s\t%s\t%s\n' "$V" "$part" "$refit" "$start" "$(date -u +%FT%TZ)" "$code" >> "$E/logs/phase_times.tsv"
  [ $code -eq 0 ] || { echo "phase $part failed with $code"; exit 3; }
done <<'PHASES'
repro 2026-05-01
release 2026-12-01
PHASES
echo "fit chain finished"
