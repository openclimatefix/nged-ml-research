#!/bin/bash
# Experiment 756's phases P0 to P7, P8A, P8R, P8B, P9, and P3H (the hidden-power gate), each through
# gpu.sh. Run one phase per call:
#
#   run_phases.sh [--dry-run] PHASE     (P0 ... P7, P8A, P8R, P8B, P9, P3H)
#   run_phases.sh [--dry-run] --smoke   the smoke run (phase P1)
#
# P1 always runs under the smoke root, `.claude/scratch/e756_smoke`, with E756_SMOKE=1: its first step
# builds the smoke root's own chain (`checks inputs`), and its fits, forecasts, and scores are for
# seed 0 and one pass per stage. P3 fits and forecasts fold 2026-03 at seed 0, scores it with
# `--seeds 0`, and stops with exit 4 when the projection from its time-log lines exceeds 8.0
# GPU-process-hours. P3H fits M0 and M1 from the hidden power file and compares their forecasts
# with P3's, so it needs P3's forecasts.
#
# Every step that builds a fold's data (the adapter, origin, ens-fallback, synthetic, poison, and
# poison-train checks, the hidden-power check, and the gallery) is a `gpu` step with `--device cuda`,
# because experiment 574's `attach_tables` uploads a table to the GPU while it builds the data. Those
# steps take the GPU lock, the free-memory check, and the GPU-hours count.
#
# P8A scores the eight folds and the report-only fold 2026-10 (seeds 0 and 1) and writes the report
# and `verdict.json`; P8R runs the CAMS-zero read-out, which needs `verdict.json`; P8B scores the
# stored-forecast checks, which need the CAMS-zero forecasts, and writes the report again. P1 copies
# its GPU lines into the main time log (phase names prefixed `smoke:`) so the total counts them.
#
# `--dry-run` prints every step with its marker, device, and script, checks that each script exists,
# and runs nothing: no marker check, no GPU step, and no CPU step.
#
# Each phase checks the review marker it needs through gpu.sh, which exits 5 when the marker is
# missing or stale. After every GPU step, and again after every phase, the chain sums the
# GPU-process-hours and stops with exit 4 at 8.0. A phase that does not exit 0 stops the chain and
# passes its exit code on (3 failed, 4 a check or gate failed, 5 marker missing, 75 another GPU
# phase is running, 76 too little free GPU memory). P5 also needs `scores/screen_passed.json`.
# Do not merge or rebase the branch during a run: the markers hash every closure module.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
DRY=0
PHASE=""
for arg in "$@"; do
  case $arg in
    --dry-run) DRY=1 ;;
    --smoke) PHASE=P1 ;;
    *) PHASE=$arg ;;
  esac
done
[ -n "$PHASE" ] || { echo "usage: run_phases.sh [--dry-run] P0..P7|P8A|P8R|P8B|P9|P3H|--smoke" >&2; exit 3; }
if [ "$PHASE" = "P1" ]; then
  export E756_ROOT="${E756_ROOT:-$R/.claude/scratch/e756_smoke}" E756_SMOKE=1
fi
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
cd "$R" || exit 3
source ml-experiments/00524*/env.sh
TOP="${E756_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00756-gsp-msa-level-following-arms-part-1}"
PY="$R/.venv/bin/python"
ARMS=(M0 M1 M2 M3)
FOLDS=(2025-11 2025-12 2026-01 2026-02 2026-03 2026-04 2026-05 2026-06)
SCREEN=(2025-11 2026-01 2026-03 2026-06)
OTHER=(2025-12 2026-02 2026-04 2026-05)
SEEDS="0 1 2 3 4"
HIDDEN_FOLD=2026-03
REPORT_FOLD=2026-10
# The marker that gates the phase's own storage check.
case $PHASE in
  P0|P1) PHASE_MARKER=code_review ;;
  P2|P8A|P8B) PHASE_MARKER=fixed_code_review ;;
  P9) PHASE_MARKER=results_review ;;
  *) PHASE_MARKER=smoke_review ;;
esac

hours_check() {
  [ $DRY -eq 1 ] && return 0
  hours=$(E756_ROOT="$TOP" "$PY" "$D/e00756_common.py" gpu-hours)
  code=$?
  echo "GPU-process-hours so far: $hours" >&2
  if [ $code -ne 0 ]; then
    echo "GPU-process-hours at the stop line" >&2
    exit 4
  fi
}

step() {
  if [ $DRY -eq 1 ]; then
    [ -f "$D/$5" ] || echo "DRY RUN: $5 does not exist yet" >&2
    echo "DRY RUN: marker=$1 device=$2 phase=$3 arm=$4 script=$5 args=${*:6}"
    return 0
  fi
  "$D/gpu.sh" "$@"
  code=$?
  if [ $code -ne 0 ]; then
    echo "phase $PHASE stopped at step $3 with exit code $code" >&2
    exit $code
  fi
  [ "$2" = "gpu" ] && hours_check
  return 0
}

after() {
  hours_check
  step "$PHASE_MARKER" cpu storage - e00756_checks.py storage
}

# fit_predict MARKER FOLD SEEDS ROWS [extra fit args]: M0 first, then the other arms
fit_predict() {
  local marker=$1 fold=$2 seeds=$3 rows=$4
  shift 4
  for arm in "${ARMS[@]}"; do
    # shellcheck disable=SC2086
    step "$marker" gpu "$arm-fit-$fold" "$arm" e00756_fit.py --arm "$arm" --fold "$fold" --seeds $seeds "$@"
    # shellcheck disable=SC2086
    step "$marker" gpu "$arm-predict-$fold" "$arm" e00756_predict.py --arm "$arm" --fold "$fold" --seeds $seeds --rows "$rows"
  done
}

case $PHASE in
  P0)
    for c in inputs detector delta-reach pvlive-coverage; do
      step code_review cpu "check-$c" - e00756_checks.py "$c"
    done
    for fold in "${FOLDS[@]}" "$REPORT_FOLD"; do
      for c in adapter origin ens-fallback; do
        step code_review gpu "check-$c-$fold" - e00756_checks.py "$c" --fold "$fold" --device cuda
      done
    done
    step code_review gpu "check-synthetic" - e00756_checks.py synthetic --fold "$HIDDEN_FOLD" --device cuda
    step code_review gpu gallery - e00756_gallery.py --device cuda
    ;;
  P1)
    # The trap counts the smoke GPU time even when a smoke step fails and `step` exits.
    [ $DRY -eq 1 ] || trap 'E756_ROOT="$TOP" "$PY" "$D/e00756_common.py" import-smoke-hours' EXIT
    step code_review cpu check-inputs - e00756_checks.py inputs
    fit_predict code_review 2026-03 "0" validation --smoke
    step code_review cpu score - e00756_score.py
    step code_review cpu report - e00756_report.py report
    ;;
  P2)
    for c in hidden-power poison poison-train; do
      step fixed_code_review gpu "check-$c" - e00756_checks.py "$c" --fold "$HIDDEN_FOLD" --device cuda
    done
    ;;
  P3)
    fit_predict smoke_review 2026-03 "0" test
    step smoke_review cpu timing - e00756_score.py --months 2026-03 --seeds 0
    if [ $DRY -eq 0 ]; then
      E756_ROOT="$TOP" "$PY" "$D/e00756_common.py" projection || {
        echo "timing gate: the projection exceeds the stop line; ask the manager" >&2
        exit 4
      }
    fi
    ;;
  P3H)
    # the normal forecasts of M0 and M1 (P3) must exist before the hidden fits are compared with them
    for arm in M0 M1; do
      step smoke_review gpu "$arm-fit-hidden" "$arm" e00756_fit.py --arm "$arm" --fold "$HIDDEN_FOLD" --seeds 0 --hidden
      step smoke_review gpu "$arm-predict-hidden" "$arm" e00756_predict.py --arm "$arm" --fold "$HIDDEN_FOLD" --seeds 0 --rows test --hidden
    done
    step smoke_review cpu check-hidden-compare - e00756_checks.py hidden-compare
    ;;
  P4)
    for fold in "${SCREEN[@]}"; do fit_predict smoke_review "$fold" "$SEEDS" test; done
    step smoke_review cpu score - e00756_score.py --months "${SCREEN[@]}"
    step smoke_review cpu screen - e00756_report.py screen
    [ $DRY -eq 1 ] || printf '{"screen_passed": true}\n' > "$TOP/scores/screen_passed.json"
    ;;
  P5)
    [ $DRY -eq 1 ] || [ -f "$TOP/scores/screen_passed.json" ] || { echo "screen_passed record is missing" >&2; exit 5; }
    for fold in "${OTHER[@]}"; do fit_predict smoke_review "$fold" "$SEEDS" test; done
    ;;
  P6)
    fit_predict smoke_review 2026-10 "0 1" test
    ;;
  P7)
    for c in follow attention; do
      step smoke_review gpu "readouts-$c" - e00756_readouts.py "$c"
    done
    ;;
  P8A)
    step fixed_code_review cpu score - e00756_score.py
    step fixed_code_review cpu score-report-fold - e00756_score.py --months "$REPORT_FOLD" --seeds 0 1
    step fixed_code_review cpu report - e00756_report.py report
    ;;
  P8R)
    # needs scores/verdict.json, which P8A's report writes
    step smoke_review gpu readouts-camszero - e00756_readouts.py camszero
    ;;
  P8B)
    step fixed_code_review cpu stored - e00756_stored.py
    step fixed_code_review cpu report - e00756_report.py report
    ;;
  P9)
    step results_review cpu figures - e00756_figures.py
    ;;
  *) echo "unknown phase $PHASE" >&2; exit 3 ;;
esac
after
