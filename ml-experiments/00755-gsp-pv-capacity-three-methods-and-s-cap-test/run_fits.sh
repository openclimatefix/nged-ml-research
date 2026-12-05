#!/bin/bash
# Experiment 755's GPU chain: arm S1 (the ratio held at 1) and its known-answer gate, then the
# S-cap arms SP, SV, SL, and the stale-path arm SQ, phase by phase through gpu.sh. Every arm copies
# experiment 753's arm S pre-trained states (`prepare`), so no phase pre-trains. Gate G refits seed
# 0 of arm S1 on the months 2025-12 and 2026-06 and must reproduce experiment 753's stored arm S to
# 1e-3 of capacity (a pass above 1e-4 is reported as loose) before any S-cap arm's own fits start.
# For each arm, seeds 0 and 1 run before seeds 2 to 9, so a fault shows early.
#
# The chain stops at the first phase that does not exit 0 and passes its exit code on: 3 a failed
# phase, 4 the gate failed, 5 a missing or stale review marker, 75 another GPU phase of this
# experiment is running, 76 too little free GPU memory, 78 a fit's loss was not finite. Exit code
# 77 means the summed GPU-process-hours of `logs/phase_times.tsv` passed `GPU_HOURS_STOP` (4.0):
# ask the manager. At `GPU_HOURS_NOTE` (3.5) the chain prints a warning and carries on, because the
# stale-path arm is mandatory. Do not merge or rebase the branch during a run: the markers hash
# this folder's scripts.
#
# Markers (files <755 data>/reviews/<name>.ok): the smoke run needs code_review; arm S1 and its gate
# need smoke_review; every S-cap arm also needs paths_frozen and second_review.
#
# usage: run_fits.sh --smoke   fold 2026-03, seed 0, arms S1, SP, SV, SL, and SQ (flat paths),
#                              1 epoch each, outputs under .claude/scratch/e755_smoke, readout on
#                              validation rows; needs the smoke path table, which
#                              `e00755_paths.py smoke-flat` writes (only code_review is needed)
#        run_fits.sh gate      arm S1 on the gate months and seed 0, then the known-answer gate
#        run_fits.sh [ARM ...] the full chain for the arms named (default: the arms of the
#                              entering paths in paths_frozen.ok, then SQ)
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
PY="$R/.venv/bin/python"
cd "$R" || exit 3
if [ -z "${E755_ENV_SOURCED:-}" ]; then source ml-experiments/00524*/env.sh; export E755_ENV_SOURCED=1; fi  # a second source would double PYTHONPATH past the 128 KB limit of one environment string
GPU_HOURS_NOTE="${GPU_HOURS_NOTE:-3.5}"
GPU_HOURS_STOP="${GPU_HOURS_STOP:-4.0}"
noted=0
if [ "${1:-}" = "--smoke" ]; then
  export E755_ROOT="$R/.claude/scratch/e755_smoke" E755_SMOKE=1
  SMOKE=(--smoke) ARMS=(S1 SP SV SL SQ) FIRST=(0) REST=() ROWS=validation
  MONTHS_ARGS=(--months 2026-03)
  GATE_ARGS=(--seeds 0 --months 2026-03 --report-only)
  MODE=smoke
elif [ "${1:-}" = "gate" ]; then
  unset E755_ROOT
  SMOKE=() ARMS=(S1) FIRST=(0) REST=() ROWS=test
  MONTHS_ARGS=(--months 2025-12 2026-06)
  GATE_ARGS=()
  MODE=gate
else
  unset E755_ROOT
  SMOKE=() FIRST=(0 1) REST=(2 3 4 5 6 7 8 9) ROWS=test MONTHS_ARGS=()
  if [ $# -eq 0 ]; then
    ARMS_TEXT=$("$PY" "$D/e00755_scap_common.py" arms)
    code=$?
    if [ $code -eq 5 ]; then exit 5; elif [ $code -ne 0 ]; then exit 3; fi
    read -r -a ARMS <<<"$ARMS_TEXT"
  else
    ARMS=("$@")
  fi
  MODE=full
fi
# Stop rule 2: the guard tests are the first phase of every chain.
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
if ! (cd "$R" && "$PY" -m pytest "$D" -q -x); then
  echo "stop rule 2: the guard tests of experiment 755 failed; no GPU phase runs" >&2
  exit 3
fi
TOP="${E755_ROOT:-${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}/ml-experiments/00755-gsp-pv-capacity-three-methods-and-s-cap-test}"

markers_of() {
  if [ "$MODE" = smoke ]; then echo code_review
  elif [ "$1" = S1 ]; then echo smoke_review
  else echo smoke_review,paths_frozen,second_review
  fi
}

step() {
  local markers=$1 device=$2 phase=$3
  E755_ARM=$ARM "$D/gpu.sh" "$@"
  code=$?
  if [ $code -ne 0 ]; then
    echo "chain stopped at phase $phase of arm $ARM with exit code $code" >&2
    exit $code
  fi
  if [ "$device" = "gpu" ]; then
    hours=$(E755_ROOT="$TOP" "$PY" "$D/e00755_scap_common.py" hours)
    echo "GPU-process-hours so far: $hours (note at $GPU_HOURS_NOTE, stop at $GPU_HOURS_STOP)"
    if awk -v h="$hours" -v l="$GPU_HOURS_STOP" 'BEGIN {exit !(h > l)}'; then
      echo "GPU-hours stop line passed at phase $phase; ask the manager before continuing" >&2
      exit 77
    fi
    if [ $noted -eq 0 ] && awk -v h="$hours" -v l="$GPU_HOURS_NOTE" 'BEGIN {exit !(h > l)}'; then
      echo "NOTE: past $GPU_HOURS_NOTE GPU-process-hours; the stale-path arm still runs" >&2
      noted=1
    fi
  fi
}

# fitstep DEVICE PHASE COMMAND [args]: one command of e00755_fit.py for the current arm
fitstep() {
  local device=$1 phase=$2 command=$3
  shift 3
  step "$(markers_of "$ARM")" "$device" "$ARM-$phase" e00755_fit.py "$command" --arm "$ARM" "$@" "${SMOKE[@]}"
}

fits() {
  local label=$1
  shift
  local scope=("$@")
  fitstep gpu "step2-$label" step2 "${MONTHS_ARGS[@]}" --seeds "${scope[@]}"
  fitstep gpu "fit-$label" fit "${MONTHS_ARGS[@]}" --seeds "${scope[@]}"
  fitstep cpu "assemble-$label" assemble "${MONTHS_ARGS[@]}" --seeds "${scope[@]}"
  fitstep gpu "readout-$label" readout "${MONTHS_ARGS[@]}" --rows $ROWS --seeds "${scope[@]}"
}

for ARM in "${ARMS[@]}"; do
  fitstep cpu prepare prepare
  # The r origin test runs on the gate months before the arm's own fits, and over every fold after.
  if [ "$MODE" = full ]; then
    fitstep gpu r-origin-test-gate r-origin-test --months 2025-12 2026-06
  else
    fitstep gpu r-origin-test r-origin-test "${MONTHS_ARGS[@]}"
  fi
  if [ "$MODE" = full ] && [ "$ARM" != S1 ]; then
    if ! "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$TOP/S1/checks/known_answer_gate.json'))['passed'] else 1)" 2>/dev/null; then
      echo "stop rule 1: arm S1's known-answer gate has not passed; no S-cap arm runs" >&2
      exit 4
    fi
  fi
  fits first "${FIRST[@]}"
  if [ ${#REST[@]} -gt 0 ]; then fits rest "${REST[@]}"; fi
  if [ "$MODE" = smoke ]; then
    fitstep gpu readout-test-smoke readout "${MONTHS_ARGS[@]}" --rows test --seeds 0
  fi
  if [ "$ARM" = S1 ]; then
    step "$(markers_of S1)" cpu "S1-gate" e00755_gate.py "${GATE_ARGS[@]}"
  fi
  if [ "$MODE" != gate ]; then
    fitstep cpu kg-log kg-log "${MONTHS_ARGS[@]}" --seeds "${FIRST[@]}" "${REST[@]}"
  fi
  if [ "$MODE" = full ]; then
    fitstep gpu r-origin-test-all r-origin-test
  fi
done
echo "chain finished ($MODE)"
