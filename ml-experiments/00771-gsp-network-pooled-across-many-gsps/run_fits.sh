#!/bin/bash
# Experiment 771's fits for one arm: stage A and the fine-tune (`chain`), then the read-out, in blocks
# of folds that are not finished. Stops at the first phase that fails.
#
# usage: run_fits.sh ARM        (ARM is O2, PN, or PA)
#
# A fold is finished when the 13-level forecasts of every seed exist. `fit_arm` rebuilds every month
# it is given before its per-seed skip check, so only unfinished folds are passed. The `fits/` tables
# of a fold are deleted after its read-out: the read-out reads `models/`, and the scorer reads
# `seed_preds13/`. The hidden-power gate (fold 2024-11, seed 0: a real chain and read-out, a hidden
# chain, and the comparison) and then the origin-time test run before the first block. The gate is
# skipped only when its passing record `checks/hidden-compare_test_2024-11_s0.json` exists.
set -u
ARM=${1:?usage: run_fits.sh ARM}
D="$(cd "$(dirname "$0")" && pwd)"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
ROOT="${E771_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00771-gsp-network-pooled-across-many-gsps}"
WORK="$ROOT/arm_$ARM/work/$(echo "$ARM" | tr 'A-Z' 'a-z')"
SEEDS=(0 1 2)
BLOCK=5
FOLDS=()
for i in $(seq 0 24); do FOLDS+=("$(date -d "2024-11-01 +$i month" +%Y-%m)"); done

unfinished() {
  local m s
  for m in "${FOLDS[@]}"; do
    for s in "${SEEDS[@]}"; do
      compgen -G "$WORK/seed_preds13/*/${m}_s${s}.parquet" > /dev/null || { echo "$m"; break; }
    done
  done
}

phase() { # phase NAME DEVICE ARGS...
  local name=$1 device=$2 code
  shift 2
  bash "$D/gpu.sh" fixed_code_review "$device" "${name}_$ARM" e00771_fit.py "$@" --arm "$ARM"
  code=$?
  if [ $code -ne 0 ]; then
    echo "phase ${name}_$ARM failed with exit $code; run_fits.sh stops" >&2
    exit $code
  fi
}

if [ ! -f "$ROOT/arm_$ARM/checks/hidden-compare_test_2024-11_s0.json" ]; then
  phase gatechain gpu chain --months 2024-11 --seeds 0
  phase gatereadout gpu readout --months 2024-11 --seeds 0
  phase hiddenchain gpu chain --hidden --months 2024-11 --seeds 0
  phase hiddencompare gpu hidden-compare --months 2024-11 --seeds 0
fi
# The origin-time test builds the weather cache if it is missing, and only a fit phase stamps the
# cache, so the test runs after the gate's first chain.
phase origin cpu origin-test --device cpu
while true; do
  mapfile -t todo < <(unfinished)
  [ ${#todo[@]} -eq 0 ] && break
  block=("${todo[@]:0:$BLOCK}")
  phase chain gpu chain --months "${block[@]}" --seeds "${SEEDS[@]}"
  phase readout gpu readout --months "${block[@]}" --seeds "${SEEDS[@]}"
  for m in "${block[@]}"; do rm -rf "$WORK"/fits/*/"${m}"_*; done
done
echo "arm $ARM: all ${#FOLDS[@]} folds finished"
