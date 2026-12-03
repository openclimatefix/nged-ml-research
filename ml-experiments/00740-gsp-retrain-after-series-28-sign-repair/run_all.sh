#!/bin/bash
# Experiment 740's chain, phase by phase, each through gpu.sh. The chain stops at the first phase
# that does not exit 0 and passes that phase's exit code on: 3 a failed phase, 5 a missing or stale
# review marker, 75 or 76 a busy GPU (rerun later; finished phases are skipped by the fit code).
#
# usage: run_all.sh --smoke             one epoch of every stage, fold 2026-03, outputs under
#                                       .claude/scratch/e740_smoke, later stages on validation rows
#        CAMS_MARGIN=M run_all.sh       the full chain into the experiment's data folder; CAMS-zero
#                                       passes when its CRPS interval's upper bound minus arm R's
#                                       is at most M x arm R's mean CRPS (0.01 = 1%)
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
SMOKE=()
if [ "${1:-}" = "--smoke" ]; then
  export E00740_ROOT="$R/.claude/scratch/e740_smoke"
  SMOKE=(--smoke)
  FIT=code_review CPU=code_review ROWS=validation CAMS=(--cams-margin 0.01)
  MARGINS_OUT=(--out "$E00740_ROOT/margins")
else
  unset E00740_ROOT
  : "${CAMS_MARGIN:?set CAMS_MARGIN, the CAMS-zero margin as a fraction of arm R CRPS (0.01)}"
  FIT=smoke_review CPU=code_review ROWS=test CAMS=(--cams-margin "$CAMS_MARGIN")
  MARGINS_OUT=()
fi

step() {
  "$D/gpu.sh" "$@"
  code=$?
  if [ $code -ne 0 ]; then
    echo "chain stopped at phase $3 with exit code $code" >&2
    exit $code
  fi
}

step $CPU cpu margins e00740_margins.py "${MARGINS_OUT[@]}" "${SMOKE[@]}"
step $CPU cpu inputs-build e00740_inputs.py build "${SMOKE[@]}"
step $CPU cpu inputs-check e00740_inputs.py check "${SMOKE[@]}"
step $CPU cpu hashes-before e00740_inputs.py hashes "${SMOKE[@]}"
for ARM in W R; do
  VARIANTS=(--variants base)
  [ "$ARM" = R ] && VARIANTS=(--variants base camszero)
  step $FIT cpu "testrows-$ARM" e00740_fit.py testrows --arm $ARM "${SMOKE[@]}"
  step $FIT gpu "pretrain-$ARM" e00740_fit.py pretrain-wt --arm $ARM "${SMOKE[@]}"
  step $FIT gpu "step2-$ARM" e00740_fit.py step2 --arm $ARM "${SMOKE[@]}"
  step $FIT gpu "fit-$ARM" e00740_fit.py fit --arm $ARM "${SMOKE[@]}"
  step $FIT cpu "assemble-$ARM" e00740_fit.py assemble --arm $ARM "${SMOKE[@]}"
  step $FIT gpu "readout-$ARM" e00740_fit.py readout --arm $ARM --rows $ROWS "${VARIANTS[@]}" "${SMOKE[@]}"
  if [ ${#SMOKE[@]} -gt 0 ]; then
    step $FIT gpu "readout-test-$ARM" e00740_fit.py readout --arm $ARM --rows test --seeds 0 "${SMOKE[@]}"
  fi
  step $FIT cpu "origin-test-$ARM" e00740_fit.py origin-test --arm $ARM "${SMOKE[@]}"
  for STAGE in pretrain-wt step2 fit; do
    step $FIT gpu "hidden-$STAGE-$ARM" e00740_fit.py $STAGE --arm $ARM --hidden --seeds 0 "${SMOKE[@]}"
  done
  step $FIT gpu "hidden-compare-$ARM" e00740_fit.py hidden-compare --arm $ARM --months 2026-03 --seeds 0 "${SMOKE[@]}"
  step $FIT cpu "baselines-$ARM" e00740_baselines.py --arm $ARM --rows $ROWS "${SMOKE[@]}"
  step $FIT cpu "losses-$ARM" e00740_score.py losses --arm $ARM --rows $ROWS "${SMOKE[@]}"
done
step $FIT cpu contrasts e00740_score.py contrasts --rows $ROWS "${CAMS[@]}" "${SMOKE[@]}"
step $CPU cpu hashes-compare e00740_inputs.py compare-hashes "${SMOKE[@]}"
echo "chain finished"
