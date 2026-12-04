#!/bin/bash
# Experiment 749's chain, phase by phase, each through gpu.sh. The chain stops at the first phase
# that does not exit 0 and passes that phase's exit code on: 3 a failed phase, 5 a missing or stale
# review marker, 6 the descriptive check's stop rule, 75 or 76 a busy GPU (rerun later; finished
# fits are skipped by the fit code).
#
# usage: run_all.sh --smoke   one epoch of every stage, fold 2026-03, seeds 0 and 1, outputs under
#                             .claude/scratch/e749_smoke, later stages on validation rows; reads the
#                             real weather tables, which must already be built
#        run_all.sh           the full chain into the experiment's data folder
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
SMOKE=()
SEEDS=()
if [ "${1:-}" = "--smoke" ]; then
  export E00749_ROOT="$R/.claude/scratch/e749_smoke"
  SMOKE=(--smoke)
  SEEDS=(--seeds 0 1)
  FIT=code_review ROWS=validation
else
  unset E00749_ROOT
  FIT=smoke_review ROWS=test
  step_area=1
fi

step() {
  "$D/gpu.sh" "$@"
  code=$?
  if [ $code -ne 0 ]; then
    echo "chain stopped at phase $3 with exit code $code" >&2
    exit $code
  fi
}

if [ "${step_area:-0}" = 1 ]; then
  step code_review cpu area e00749_area.py all
  step code_review cpu describe e00749_describe.py
fi
for ARM in A P; do
  step $FIT cpu "testrows-$ARM" e00749_fit.py testrows --arm $ARM "${SMOKE[@]}"
  step $FIT gpu "pretrain-$ARM" e00749_fit.py pretrain-wt --arm $ARM "${SEEDS[@]}" "${SMOKE[@]}"
  step $FIT gpu "step2-$ARM" e00749_fit.py step2 --arm $ARM "${SEEDS[@]}" "${SMOKE[@]}"
  step $FIT gpu "fit-$ARM" e00749_fit.py fit --arm $ARM "${SEEDS[@]}" "${SMOKE[@]}"
  step $FIT cpu "assemble-$ARM" e00749_fit.py assemble --arm $ARM "${SEEDS[@]}" "${SMOKE[@]}"
  step $FIT gpu "readout-$ARM" e00749_fit.py readout --arm $ARM --rows $ROWS "${SEEDS[@]}" "${SMOKE[@]}"
  if [ ${#SMOKE[@]} -gt 0 ]; then
    step $FIT gpu "readout-test-$ARM" e00749_fit.py readout --arm $ARM --rows test --seeds 0 "${SMOKE[@]}"
  fi
  step $FIT cpu "origin-test-$ARM" e00749_fit.py origin-test --arm $ARM "${SMOKE[@]}"
  for STAGE in pretrain-wt step2 fit; do
    step $FIT gpu "hidden-$STAGE-$ARM" e00749_fit.py $STAGE --arm $ARM --hidden --seeds 0 "${SMOKE[@]}"
  done
  step $FIT gpu "hidden-compare-$ARM" e00749_fit.py hidden-compare --arm $ARM --months 2026-03 --seeds 0 "${SMOKE[@]}"
done
step $FIT cpu contrasts e00749_score.py --rows $ROWS "${SEEDS[@]}" "${SMOKE[@]}"
step $FIT cpu report e00749_report.py --rows $ROWS "${SMOKE[@]}"
step $FIT cpu figures e00749_figures.py --rows $ROWS "${SMOKE[@]}"
echo "chain finished"
