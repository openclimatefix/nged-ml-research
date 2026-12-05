#!/bin/bash
# Experiment 757's GPU chain: arm K refits experiment 753's arm S from its stored pre-trained
# states with the two solar columns multiplied by a constant on training rows (exactly 1 on test
# rows); arm K1 is the same code with every constant 1 and is the known-answer gate. Every arm
# copies experiment 753's arm S pre-trained states and experiment 755's frozen path table
# (`prepare`), so no phase pre-trains. Each phase runs through gpu.sh. For arm K, seeds 0 and 1 run
# before seeds 2 to 9, so a fault shows early.
#
# The chain stops at the first phase that does not exit 0 and passes its exit code on: 3 a failed
# phase, 4 the known-answer gate failed, 5 a missing or stale review marker, 75 another GPU phase
# of this experiment is running, 76 too little free GPU memory or a GPU peak over 12 GiB, 78 a
# fit's loss was not finite, 79 the constants or the copied path table were refused. Exit code 77
# means the summed GPU-process-hours of `logs/phase_times.tsv` passed `GPU_HOURS_STOP` (2.0): ask
# the manager. At `GPU_HOURS_NOTE` (1.5) the chain prints a warning and carries on. The smoke
# run's GPU time is logged in the scratch log and is not counted in the 2.0 stop. Do not merge or
# rebase the branch during a run: the markers hash this folder's scripts.
#
# Markers (files <757 data>/reviews/<name>.ok): the smoke run and `prepare` need code_review;
# `c-build` and the gate need smoke_review and second_review; every fit of arm K also needs
# constants_frozen, which a session writes after inspecting `inputs/constants.parquet`, as the JSON
# {"constants_sha256": <SHA-256 of the table>, "scripts": <the hashes `e00757_common.py hashes` prints>}.
#
# usage: run_fits.sh smoke   fold 2026-03, seed 0, arms K1 and K, 1 epoch each, outputs under
#                            .claude/scratch/e757_smoke (cleaned first), readout on validation rows;
#                            needs only code_review
#        run_fits.sh cbuild  arm K: prepare, then c-build for all 12 folds (the 48 constants)
#        (session)           inspect inputs/constants.parquet; write reviews/constants_frozen.ok
#        run_fits.sh gate    arm K1 on the gate months and seed 0, then the known-answer gate
#        run_fits.sh fits    arm K: k-origin-test on the gate months, seeds 0 and 1, seeds 2 to 9,
#                            kg-log, k-origin-test on every fold (refuses unless the gate passed)
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
PY="$R/.venv/bin/python"
cd "$R" || exit 3
if [ -z "${E757_ENV_SOURCED:-}" ]; then source ml-experiments/00524*/env.sh; export E757_ENV_SOURCED=1; fi  # a second source would double PYTHONPATH past the 128 KB limit of one environment string
GPU_HOURS_NOTE="${GPU_HOURS_NOTE:-1.5}"
GPU_HOURS_STOP="${GPU_HOURS_STOP:-2.0}"
noted=0
PHASE_NAME="${1:-}"
case "$PHASE_NAME" in
  smoke|cbuild|gate|fits) ;;
  *) echo "usage: run_fits.sh smoke|cbuild|gate|fits" >&2; exit 3 ;;
esac
if [ "$PHASE_NAME" = smoke ]; then
  export E757_SMOKE=1
  export E757_ROOT="$R/.claude/scratch/e757_smoke"
  SMOKE=(--smoke) ROWS=validation MONTHS_ARGS=(--months 2026-03)
else
  unset E757_ROOT E757_SMOKE
  SMOKE=() ROWS=test MONTHS_ARGS=()
fi
TOP="${E757_ROOT:-${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}/ml-experiments/00757-gsp-constant-scaling-control-of-the-solar-column}"
export DATA_PATH_INTERNAL
# Stop rule 1: the guard tests are the first phase of every chain.
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
if ! (cd "$R" && "$PY" -m pytest "$D" -q -x); then
  echo "stop rule 1: the guard tests of experiment 757 failed; no GPU phase runs" >&2
  exit 3
fi
if [ "$PHASE_NAME" = smoke ]; then
  # The smoke root is only ever the repository's scratch folder; clear the previous smoke run.
  case "$TOP" in
    "$R"/.claude/scratch/e757_smoke) rm -rf "$TOP" ;;
    *) echo "refusing to clear $TOP" >&2; exit 3 ;;
  esac
fi

step() {
  local markers=$1 device=$2 phase=$3
  E757_ARM=$ARM "$D/gpu.sh" "$@"
  code=$?
  if [ $code -ne 0 ]; then
    echo "chain stopped at phase $phase of arm $ARM with exit code $code" >&2
    exit $code
  fi
  if [ "$device" = "gpu" ]; then
    hours=$(E755_ROOT="$TOP" "$PY" "$D/e00757_common.py" hours)
    echo "GPU-process-hours so far: $hours (note at $GPU_HOURS_NOTE, stop at $GPU_HOURS_STOP)"
    if awk -v h="$hours" -v l="$GPU_HOURS_STOP" 'BEGIN {exit !(h > l)}'; then
      echo "GPU-hours stop line passed at phase $phase; ask the manager before continuing" >&2
      exit 77
    fi
    if [ $noted -eq 0 ] && awk -v h="$hours" -v l="$GPU_HOURS_NOTE" 'BEGIN {exit !(h > l)}'; then
      echo "NOTE: past $GPU_HOURS_NOTE GPU-process-hours; send the manager a line" >&2
      noted=1
    fi
  fi
}

# markers_of: the review markers the current arm and command need in this mode
markers_of() {
  local command=$1
  if [ "$PHASE_NAME" = smoke ] || [ "$command" = prepare ]; then echo code_review
  elif [ "$command" = c-build ] || [ "$ARM" = K1 ]; then echo smoke_review,second_review
  else echo smoke_review,second_review,constants_frozen
  fi
}

# fitstep DEVICE PHASE COMMAND [args]: one command of e00757_fit.py for the current arm
fitstep() {
  local device=$1 phase=$2 command=$3
  shift 3
  step "$(markers_of "$command")" "$device" "$ARM-$phase" e00757_fit.py "$command" --arm "$ARM" "$@" "${SMOKE[@]}"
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

gate_passed() {
  "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$TOP/K1/checks/known_answer_gate.json'))['passed'] else 1)" 2>/dev/null
}

case "$PHASE_NAME" in
  smoke)
    for ARM in K1 K; do fitstep cpu prepare prepare; done
    ARM=K; fitstep gpu c-build c-build "${MONTHS_ARGS[@]}"
    ARM=K; fitstep gpu k-origin-test k-origin-test "${MONTHS_ARGS[@]}"
    for ARM in K1 K; do fits smoke 0; done
    ARM=K1; fitstep gpu readout-test-smoke readout "${MONTHS_ARGS[@]}" --rows test --seeds 0
    ARM=K1; step code_review cpu K1-gate e00757_gate.py --seeds 0 --months 2026-03 --report-only
    ARM=K; fitstep cpu kg-log kg-log "${MONTHS_ARGS[@]}" --seeds 0
    ;;
  cbuild)
    ARM=K; fitstep cpu prepare prepare
    ARM=K; fitstep gpu c-build c-build
    echo "constants written; inspect $TOP/K/inputs/constants.parquet, then write reviews/constants_frozen.ok" >&2
    ;;
  gate)
    ARM=K1; fitstep cpu prepare prepare
    ARM=K1; MONTHS_ARGS=(--months 2025-12 2026-06); fits gate 0
    ARM=K1; step smoke_review,second_review cpu K1-gate e00757_gate.py
    ;;
  fits)
    if ! gate_passed; then
      echo "stop rule 1: arm K1's known-answer gate has not passed; no arm K fit runs" >&2
      exit 4
    fi
    ARM=K
    fitstep gpu k-origin-test-gate k-origin-test --months 2025-12 2026-06
    fits first 0 1
    fits rest 2 3 4 5 6 7 8 9
    fitstep cpu kg-log kg-log --seeds 0 1 2 3 4 5 6 7 8 9
    fitstep gpu k-origin-test-all k-origin-test
    ;;
esac
echo "chain finished ($PHASE_NAME)"
