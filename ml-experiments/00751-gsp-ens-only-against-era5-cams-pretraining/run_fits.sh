#!/bin/bash
# Experiment 751's fit chain: arms O and R3L, then the climatological-weather readout of arms O,
# R3L, and R3, phase by phase through gpu.sh. The chain stops at the first phase that does not exit
# 0 and passes its exit code on (3 a failed phase, 4 a gate failed, 5 a missing or stale review
# marker, 6 missing inputs or experiment 750 files, 75 or 76 no GPU reading or too little free GPU
# memory). Finished fits are skipped when the chain is rerun. Do not merge or rebase the branch
# during a run: the markers hash every closure module and src/studies, so an update stops the chain
# with 5. The smoke run needs reviews/code_review.json, the full run reviews/smoke_review.json.
#
# usage: run_fits.sh --smoke   one epoch of every stage on fold 2026-03 with seeds 0 and 9, outputs
#                              under .claude/scratch/e751_smoke, readout on validation rows
#        run_fits.sh           the full chain into the experiment's data folder
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
if [ "${1:-}" = "--smoke" ]; then
  export E751_ROOT="$R/.claude/scratch/e751_smoke"
  SMOKE=(--smoke) M=code_review ROWS=validation
else
  unset E751_ROOT
  SMOKE=() M=smoke_review ROWS=test
fi

step() {
  "$D/gpu.sh" "$@"
  code=$?
  if [ $code -ne 0 ]; then
    echo "chain stopped at phase $3 with exit code $code" >&2
    exit $code
  fi
}

echo "fits starting: arms O and R3L, $(date -u +%Y-%m-%dT%H:%M:%SZ)"
for ARM in O R3L; do
  step $M cpu "testrows-$ARM" e00751_fit.py testrows --arm $ARM "${SMOKE[@]}"
  step $M gpu "step2-$ARM" e00751_fit.py step2 --arm $ARM "${SMOKE[@]}"
  step $M gpu "fit-$ARM" e00751_fit.py fit --arm $ARM "${SMOKE[@]}"
  step $M cpu "assemble-$ARM" e00751_fit.py assemble --arm $ARM "${SMOKE[@]}"
  step $M gpu "readout-$ARM" e00751_fit.py readout --arm $ARM --rows $ROWS "${SMOKE[@]}"
  if [ ${#SMOKE[@]} -gt 0 ]; then
    step $M gpu "readout-test-$ARM" e00751_fit.py readout --arm $ARM --rows test --seeds 0 "${SMOKE[@]}"
  fi
  step $M cpu "origin-test-$ARM" e00751_fit.py origin-test --arm $ARM "${SMOKE[@]}"
  step $M gpu "climreadout-$ARM" e00751_fit.py climreadout --arm $ARM --rows $ROWS "${SMOKE[@]}"
  # The hidden-power gate: fold 2026-03, seed 0, every power reading from the cut-off on missing.
  step $M gpu "hidden-step2-$ARM" e00751_fit.py step2 --arm $ARM --hidden --seeds 0 "${SMOKE[@]}"
  step $M gpu "hidden-fit-$ARM" e00751_fit.py fit --arm $ARM --hidden --seeds 0 "${SMOKE[@]}"
  step $M gpu "hidden-compare-$ARM" e00751_fit.py hidden-compare --arm $ARM --months 2026-03 \
    --seeds 0 "${SMOKE[@]}"
done
if [ ${#SMOKE[@]} -gt 0 ]; then
  step $M gpu climreadout-test-R3 e00751_fit.py climreadout --arm R3 --rows test --seeds 0 "${SMOKE[@]}"
fi
step $M gpu climreadout-R3 e00751_fit.py climreadout --arm R3 --rows $ROWS "${SMOKE[@]}"
echo "chain finished"
