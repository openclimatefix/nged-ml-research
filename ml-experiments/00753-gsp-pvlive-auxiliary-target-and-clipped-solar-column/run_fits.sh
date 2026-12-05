#!/bin/bash
# Experiment 753's fit chain: arms X (PV_Live auxiliary target) and S (clipped solar column), each
# preceded by its known-answer gate (X0, S0), phase by phase through gpu.sh. Gate G refits seed 0 of
# the gate arm on the months 2025-12 and 2026-06 and must reproduce experiment 750's stored arm R to
# 1e-3 of capacity (a pass above 1e-4 is reported as loose) before the arm's own fits start. For
# each arm, seeds 0 and 1 run before seeds 2 to 9, so a fault shows early. The chain stops at the
# first phase that does not exit 0 and passes its exit code on (3 a failed phase, 4 the grid check
# or a gate failed, 5 a missing or stale review marker, 75 another GPU phase is running, 76 too
# little free GPU memory), and with exit code 77 when the summed GPU-process-hours of
# `logs/phase_times.tsv` pass `GPU_HOURS_STOP` (default 2.75, the brief's budget; the plan's
# estimate is 1.65). Do not merge or rebase the branch during a run: the markers hash every
# closure module and src/studies, so an update stops the chain with 5.
#
# Stop rule 2 (arm X's auxiliary loss) runs right after the first seeds' pre-training, and stop rule
# 3 (arm S's origin test for `u`) runs on the gate months right after gate S0; both repeat in the
# `checks` phase over every fold.
#
# The smoke run needs reviews/code_review.json and reviews/e740/code_review.json; the full run
# needs reviews/smoke_review.json and reviews/e740/smoke_review.json (see e00753_common.py).
#
# usage: run_fits.sh --smoke   fold 2026-03, seeds 0 and 9, arms R (experiment 740's script), X0,
#                              S0, X, and S, 3 pre-training epochs for arm X and 1 epoch elsewhere,
#                              outputs under .claude/scratch/e753_smoke, readout on validation rows
#        run_fits.sh [ARM ...] the full chain for the arms named (default X S), into the data folder
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
GPU_HOURS_STOP="${GPU_HOURS_STOP:-2.75}"
if [ "${1:-}" = "--smoke" ]; then
  export E753_ROOT="$R/.claude/scratch/e753_smoke"
  SMOKE=(--smoke) M=code_review ROWS=validation FIRST=(0 9) REST=() ARMS=(R X0 S0 X S)
  GATE_ARGS=(--seeds 0 --months 2026-03 --reference-arm R --report-only)
else
  unset E753_ROOT
  SMOKE=() M=smoke_review ROWS=test FIRST=(0 1) REST=(2 3 4 5 6 7 8 9)
  if [ $# -eq 0 ]; then ARMS=(X S); else ARMS=("$@"); fi
fi
TOP="${E753_ROOT:-${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}/ml-experiments/00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column}"

gpu_hours() {
  [ -f "$TOP/logs/phase_times.tsv" ] || { echo 0; return; }
  awk -F'\t' '$3=="gpu" {s += $8 - $7} END {printf "%.3f", s / 3600}' "$TOP/logs/phase_times.tsv"
}

step() {
  E753_ARM=$ARM "$D/gpu.sh" "$@"
  code=$?
  if [ $code -ne 0 ]; then
    echo "chain stopped at phase $3 of arm $ARM with exit code $code" >&2
    exit $code
  fi
  if [ "$2" = "gpu" ]; then
    hours=$(gpu_hours)
    echo "GPU-process-hours so far: $hours (stop at $GPU_HOURS_STOP)"
    if awk -v h="$hours" -v l="$GPU_HOURS_STOP" 'BEGIN {exit !(h > l)}'; then
      echo "GPU-hours stop line passed at phase $3; ask the manager before continuing" >&2
      exit 77
    fi
  fi
}

# fit ARM_SCRIPT_FOLDER: run one command of the fit script of the arm, with the months and seeds given
fitstep() {
  local device=$1 phase=$2 command=$3
  shift 3
  if [ "$ARM" = "R" ]; then
    step $M "$device" "$ARM-$phase" 740 e00740_fit.py "$command" --arm R "$@" "${SMOKE[@]}"
  else
    step $M "$device" "$ARM-$phase" 753 e00753_fit.py "$command" --arm "$ARM" "$@" "${SMOKE[@]}"
  fi
}

inputs() {
  step $M cpu "$ARM-inputs-build" 740 e00740_inputs.py build "${SMOKE[@]}"
  step $M cpu "$ARM-grid-check" 753 e00753_grid.py "$ARM"
  step $M cpu "$ARM-inputs-check" 740 e00740_inputs.py check "${SMOKE[@]}"
  step $M cpu "$ARM-hashes-before" 740 e00740_inputs.py hashes "${SMOKE[@]}"
  fitstep cpu testrows testrows
}

fits() {
  local label=$1
  shift
  local scope=("$@")
  fitstep gpu "pretrain-$label" pretrain-wt "${MONTHS_ARGS[@]}" --seeds "${scope[@]}"
  # Stop rule 2 runs on the first seeds' pre-training histories, before step 2 and fine-tuning.
  if [ "$ARM" = "X" ] && [ "$label" = "first" ]; then
    fitstep cpu "aux-check-early" aux-check "${MONTHS_ARGS[@]}" --seeds "${scope[@]}"
  fi
  fitstep gpu "step2-$label" step2 "${MONTHS_ARGS[@]}" --seeds "${scope[@]}"
  fitstep gpu "fit-$label" fit "${MONTHS_ARGS[@]}" --seeds "${scope[@]}"
  fitstep cpu "assemble-$label" assemble "${MONTHS_ARGS[@]}" --seeds "${scope[@]}"
  fitstep gpu "readout-$label" readout "${MONTHS_ARGS[@]}" --rows $ROWS --seeds "${scope[@]}"
}

shared() {
  ARM=${ARMS[0]}
  if [ "$ARM" = "R" ]; then ARM=X0; fi
  # The solar grid and the PV_Live labels are functions of valid time only, so they are built once.
  if [ ! -f "$TOP/inputs/solar_grid.npz" ]; then
    step $M cpu solar-grid 753 e00753_columns.py solar-grid
  fi
  step $M cpu labels-check 753 e00753_columns.py labels-check
}

checks() {
  local arm=$1
  ARM=$arm
  case $arm in
    S) fitstep gpu u-origin-test u-origin-test "${MONTHS_ARGS[@]}"
       fitstep cpu kg-log kg-log "${MONTHS_ARGS[@]}" --seeds "${SEEDS_ALL[@]}" ;;
    X) fitstep cpu aux-check aux-check "${MONTHS_ARGS[@]}" --seeds "${SEEDS_ALL[@]}" ;;
  esac
  fitstep cpu origin-test origin-test "${MONTHS_ARGS[@]}"
  step $M cpu "$arm-hashes-compare" 740 e00740_inputs.py compare-hashes "${SMOKE[@]}"
}

if [ ${#SMOKE[@]} -gt 0 ]; then
  MONTHS_ARGS=()
  SEEDS_ALL=("${FIRST[@]}")
  shared
  for ARM in "${ARMS[@]}"; do
    inputs
    fits first "${FIRST[@]}"
    fitstep gpu readout-test-smoke readout --rows test --seeds 0
  done
  ARM=X0; step $M cpu gate-smoke 753 e00753_gate.py --arm X0 "${GATE_ARGS[@]}"
  ARM=S0; step $M cpu gate-smoke 753 e00753_gate.py --arm S0 "${GATE_ARGS[@]}"
  checks X
  checks S
  echo "smoke chain finished"
  exit 0
fi

SEEDS_ALL=("${FIRST[@]}" "${REST[@]}")
ARM=X0
shared
for arm in "${ARMS[@]}"; do
  gate_arm="${arm}0"
  MONTHS_ARGS=(--months 2025-12 2026-06)
  ARM=$gate_arm
  inputs
  fits gate 0
  step $M cpu gate 753 e00753_gate.py --arm "$gate_arm"
  # Stop rule 3 runs on the gate months, before any of arm S's own fits. Arm S0 builds the same
  # solar columns as arm S, and the test reads no fitted weight.
  if [ "$arm" = "S" ]; then
    fitstep gpu "u-origin-test-gate" u-origin-test "${MONTHS_ARGS[@]}"
  fi
  MONTHS_ARGS=()
  ARM=$arm
  inputs
  fits first "${FIRST[@]}"
  fits rest "${REST[@]}"
  checks "$arm"
done
echo "chain finished"
