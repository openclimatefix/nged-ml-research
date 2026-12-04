#!/bin/bash
# Experiment 750's fit chain: arm R of experiment 740 with seeds 0 to 9, phase by phase through
# gpu.sh. Seeds 0 and 1 run first and must pass the reproduction gate against experiment 740's
# stored forecasts before seeds 2 to 9 start. The chain stops at the first phase that does not exit
# 0 and passes its exit code on (3 a failed phase, 4 the grid check or the reproduction gate failed, 5 a missing or
# stale review marker, 76 too little free GPU memory). Do not merge or rebase the branch during a
# run: the markers hash every closure module and src/studies, so an update stops the chain with 5.
# The smoke run needs reviews/code_review.json and reviews/e740/code_review.json; the full
# run needs reviews/smoke_review.json and reviews/e740/smoke_review.json (see e00750_common.py).
#
# usage: run_fits.sh --smoke   one epoch of every stage on fold 2026-03 with seeds 0 and 9, outputs
#                              under .claude/scratch/e750_smoke, readout on validation rows
#        run_fits.sh           the full chain into the experiment's data folder
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
if [ "${1:-}" = "--smoke" ]; then
  export E750_ROOT="$R/.claude/scratch/e750_smoke"
  SMOKE=(--smoke) M=code_review FIRST=(0 9) REST=() ROWS=validation
else
  unset E750_ROOT
  SMOKE=() M=smoke_review FIRST=(0 1) REST=(2 3 4 5 6 7 8 9) ROWS=test
fi

step() {
  "$D/gpu.sh" "$@"
  code=$?
  if [ $code -ne 0 ]; then
    echo "chain stopped at phase $3 with exit code $code" >&2
    exit $code
  fi
}

fits() {
  local label=$1
  shift
  step $M gpu "pretrain-$label" 740 e00740_fit.py pretrain-wt --arm R --seeds "$@" "${SMOKE[@]}"
  step $M gpu "step2-$label" 740 e00740_fit.py step2 --arm R --seeds "$@" "${SMOKE[@]}"
  step $M gpu "fit-$label" 740 e00740_fit.py fit --arm R --seeds "$@" "${SMOKE[@]}"
  step $M cpu "assemble-$label" 740 e00740_fit.py assemble --arm R --seeds "$@" "${SMOKE[@]}"
  step $M gpu "readout-$label" 740 e00740_fit.py readout --arm R --rows $ROWS --seeds "$@" \
    "${SMOKE[@]}"
}

step $M cpu inputs-build 740 e00740_inputs.py build "${SMOKE[@]}"
step $M cpu grid-check 750 e00750_grid.py
step $M cpu inputs-check 740 e00740_inputs.py check "${SMOKE[@]}"
step $M cpu hashes-before 740 e00740_inputs.py hashes "${SMOKE[@]}"
step $M cpu testrows 740 e00740_fit.py testrows --arm R "${SMOKE[@]}"
fits first "${FIRST[@]}"
if [ ${#SMOKE[@]} -gt 0 ]; then
  step $M gpu readout-test-smoke 740 e00740_fit.py readout --arm R --rows test --seeds 0 "${SMOKE[@]}"
  step $M cpu gate-smoke 750 e00750_gate.py --seeds 0 --months 2026-03 --report-only
else
  step $M cpu gate 750 e00750_gate.py
  fits rest "${REST[@]}"
fi
step $M cpu origin-test 740 e00740_fit.py origin-test --arm R "${SMOKE[@]}"
step $M cpu hashes-compare 740 e00740_inputs.py compare-hashes "${SMOKE[@]}"
echo "chain finished"
