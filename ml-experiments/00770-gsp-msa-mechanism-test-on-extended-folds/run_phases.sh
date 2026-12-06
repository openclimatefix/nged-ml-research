#!/bin/bash
# Experiment 770's phases P0 to P10 and P3H, each through gpu.sh. Run one phase per call:
#
#   run_phases.sh [--dry-run] PHASE     (P0 ... P10, P3H)
#   run_phases.sh [--dry-run] --smoke   the smoke run (phase P1)
#
# P0   inputs, storage, and the adapter, origin, ens-fallback, and synthetic checks on spot folds
#      (the default sources and, with --fresh, M0f's sources), and the training-window fallback
#      share of every fold from the stored table (a CPU step).
# P1   the smoke run. It runs under the smoke root, `.claude/scratch/e770_smoke`, with E770_SMOKE=1,
#      on fold 2025-03: every arm fits seed 0 for one pass per stage and forecasts the scored
#      origins, and the scorer scores seed 0. The smoke run builds the states that P2's poison
#      check forecasts from. Its GPU lines are copied into the main time log as `smoke:...`.
# P2   the hidden-power build, and the poison and poison-train checks on fold 2025-03. It needs the
#      smoke states of P1 and runs before any long fit; gated on code_review. After the
#      fixed_code_review marker is written, run P2 (and P0's origin checks) again: P4 refuses
#      unless every leakage record is newer than that marker (`e00770_common.py checks-gate`).
# P3   the timing fold 2026-01: every arm fits and forecasts seed 0, the scorer scores it, and the
#      timing projection runs. A projection over 12.0 GPU-process-hours with M0g writes
#      `logs/m0g_dropped` (later phases skip M0g; tell the manager). A projection over 12.0 without
#      M0g stops with exit 4.
# P3H  the hidden-power gate: M0, M1, and M0f fit and forecast from the hidden power file, and the
#      forecasts are compared with P3's.
# P4   the four screen folds (all seeds), the scorer, and the futility screen. It refuses (exit 4)
#      unless the poison, origin, hidden-power, and hidden-compare records exist and are newer than
#      the fixed_code_review marker.
# P5   the other 16 development folds. It needs `scores/screen_passed.json`.
# P6   the two sealed folds, fitted and forecast only (nothing scores them here).
# P7   the follow-share bank on `FOLLOW_FOLDS`.
# P8A  the development scorer and the report (writes `scores/verdict.json`).
# P9   the injected-step gallery (GPU data build) and the figures.
# P10  the sealed scorer (it refuses without the sealed marker, exit 5).
#
# `--dry-run` prints every step with its marker, device, and script, checks that each script exists,
# and runs nothing. After every GPU step, and again after every phase, the chain sums the
# GPU-process-hours and stops with exit 4 at 12.0. A phase that does not exit 0 stops the chain and
# passes its exit code on (3 failed, 4 a check or gate failed, 5 marker missing, 75 another GPU
# phase is running, 76 too little free GPU memory). Do not merge or rebase the branch during a run:
# a marker hashes this folder's modules that the script imports and both shell files, experiment
# 761's stitching, experiment 740's files, and the modules of experiments 581, 632, 713, 725, and
# 753 that `EXTERNAL_GLOBS` in `e00770_common.py` lists. A fit's code hash covers the common,
# recipe, inputs, level, model, patch, train, and fit modules and the same external modules; a
# change to any of them makes finished fits and forecasts stale. The shell files are not in a code
# hash, so editing them leaves finished fits valid.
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
[ -n "$PHASE" ] || { echo "usage: run_phases.sh [--dry-run] P0..P10|P3H|--smoke" >&2; exit 3; }
if [ "$PHASE" = "P1" ]; then
  export E770_ROOT="${E770_ROOT:-$R/.claude/scratch/e770_smoke}" E770_SMOKE=1
fi
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
cd "$R" || exit 3
[ -n "${E770_ENV_DONE:-}" ] || { source ml-experiments/00524*/env.sh; export E770_ENV_DONE=1; }  # once: PYTHONPATH doubled exceeds the 128 KiB limit on one environment string
TOP="${E770_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00770-gsp-msa-mechanism-test-on-extended-folds}"
PY="$R/.venv/bin/python"
SEEDS="0 1 2 3 4"
SMOKE_FOLD=2025-03
TIMING_FOLD=2026-01
HIDDEN_FOLD=2026-01
# shellcheck disable=SC2207
SPOT=($("$PY" "$D/e00770_common.py" months spot))
# shellcheck disable=SC2207
SCREEN=($("$PY" "$D/e00770_common.py" months screen))
# shellcheck disable=SC2207
OTHER=($("$PY" "$D/e00770_common.py" months other))
# shellcheck disable=SC2207
SEALED=($("$PY" "$D/e00770_common.py" months sealed))
# shellcheck disable=SC2207
DEV=($("$PY" "$D/e00770_common.py" months dev))
# M0 first (the warm arms read its stage 1), then the warm arms, then the other cold arms.
ARMS=(M0 M1 M1P MH M0f M0g)
[ -f "$TOP/logs/m0g_dropped" ] && ARMS=(M0 M1 M1P MH M0f)
# The marker that gates the phase's own storage check.
case $PHASE in
  P0|P1) PHASE_MARKER=code_review ;;
  P2) PHASE_MARKER=code_review ;;
  P8A|P10) PHASE_MARKER=fixed_code_review ;;
  P9) PHASE_MARKER=results_review ;;
  *) PHASE_MARKER=smoke_review,fixed_code_review ;;
esac

hours_check() {
  [ $DRY -eq 1 ] && return 0
  hours=$(E770_ROOT="$TOP" "$PY" "$D/e00770_common.py" gpu-hours)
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
  step "$PHASE_MARKER" cpu storage - e00770_checks.py storage
}

# fit_predict MARKER FOLD SEEDS [extra fit args]: the arms in order, forecasting the scored origins
fit_predict() {
  local marker=$1 fold=$2 seeds=$3
  shift 3
  for arm in "${ARMS[@]}"; do
    # shellcheck disable=SC2086
    step "$marker" gpu "$arm-fit-$fold" "$arm" e00770_fit.py --arm "$arm" --fold "$fold" --seeds $seeds "$@"
    # shellcheck disable=SC2086
    step "$marker" gpu "$arm-predict-$fold" "$arm" e00770_predict.py --arm "$arm" --fold "$fold" --seeds $seeds --rows test
  done
}

case $PHASE in
  P0)
    step code_review cpu check-inputs - e00770_checks.py inputs
    for fold in "${SPOT[@]}"; do
      for c in adapter origin ens-fallback; do
        step code_review gpu "check-$c-$fold" - e00770_checks.py "$c" --fold "$fold" --device cuda
        step code_review gpu "check-$c-fresh-$fold" - e00770_checks.py "$c" --fold "$fold" --device cuda --fresh
      done
    done
    step code_review cpu check-ens-fallback-all - e00770_checks.py ens-fallback-all --device cpu
    step code_review gpu check-synthetic - e00770_checks.py synthetic --fold "$TIMING_FOLD" --device cuda
    ;;
  P1)
    # The trap counts the smoke GPU time even when a smoke step fails and `step` exits.
    [ $DRY -eq 1 ] || trap 'E770_ROOT="$TOP" "$PY" "$D/e00770_common.py" import-smoke-hours' EXIT
    # the smoke log records the script hashes the smoke run used
    [ $DRY -eq 1 ] || { mkdir -p "$TOP/logs"; "$PY" "$D/e00770_common.py" hashes > "$TOP/logs/smoke_script_hashes.json"; }
    step code_review cpu check-inputs - e00770_checks.py inputs
    fit_predict code_review "$SMOKE_FOLD" "0" --smoke
    step code_review cpu score - e00770_score.py --months "$SMOKE_FOLD" --seeds 0
    ;;
  P2)
    step code_review gpu check-hidden-power - e00770_checks.py hidden-power --device cuda
    for c in poison poison-train; do
      step code_review gpu "check-$c" - e00770_checks.py "$c" --fold "$SMOKE_FOLD" --device cuda
      step code_review gpu "check-$c-fresh" - e00770_checks.py "$c" --fold "$SMOKE_FOLD" --device cuda --fresh
    done
    ;;
  P3)
    fit_predict smoke_review,fixed_code_review "$TIMING_FOLD" "0"
    step smoke_review,fixed_code_review cpu timing - e00770_score.py --months "$TIMING_FOLD" --seeds 0
    if [ $DRY -eq 0 ]; then
      E770_ROOT="$TOP" "$PY" "$D/e00770_common.py" projection || {
        echo "timing gate: the projection exceeds the stop line even without M0g; ask the manager" >&2
        exit 4
      }
    fi
    ;;
  P3H)
    # the normal forecasts of M0, M1, and M0f (P3) must exist before the hidden fits are compared with them
    for arm in M0 M1 M0f; do
      step smoke_review,fixed_code_review gpu "$arm-fit-hidden" "$arm" e00770_fit.py --arm "$arm" --fold "$HIDDEN_FOLD" --seeds 0 --hidden
      step smoke_review,fixed_code_review gpu "$arm-predict-hidden" "$arm" e00770_predict.py --arm "$arm" --fold "$HIDDEN_FOLD" --seeds 0 --rows test --hidden
    done
    step smoke_review,fixed_code_review cpu check-hidden-compare - e00770_checks.py hidden-compare
    ;;
  P4)
    [ $DRY -eq 1 ] || "$PY" "$D/e00770_common.py" checks-gate || { echo "the leakage checks do not clear P4" >&2; exit 4; }
    for fold in "${SCREEN[@]}"; do fit_predict smoke_review,fixed_code_review "$fold" "$SEEDS"; done
    step smoke_review,fixed_code_review cpu score - e00770_score.py --months "${SCREEN[@]}"
    step smoke_review,fixed_code_review cpu screen - e00770_report.py screen
    [ $DRY -eq 1 ] || printf '{"screen_passed": true}\n' > "$TOP/scores/screen_passed.json"
    ;;
  P5)
    [ $DRY -eq 1 ] || [ -f "$TOP/scores/screen_passed.json" ] || { echo "screen_passed record is missing" >&2; exit 5; }
    for fold in "${OTHER[@]}"; do fit_predict smoke_review,fixed_code_review "$fold" "$SEEDS"; done
    ;;
  P6)
    [ $DRY -eq 1 ] || [ -f "$TOP/scores/screen_passed.json" ] || { echo "screen_passed record is missing" >&2; exit 5; }
    for fold in "${SEALED[@]}"; do fit_predict smoke_review,fixed_code_review "$fold" "$SEEDS"; done
    ;;
  P7)
    for fold in 2025-08 2026-01; do
      step smoke_review,fixed_code_review gpu "readouts-follow-$fold" - e00770_readouts.py follow --fold "$fold"
    done
    step smoke_review,fixed_code_review cpu readouts-merge - e00770_readouts.py follow
    ;;
  P8A)
    step fixed_code_review cpu score - e00770_score.py --months "${DEV[@]}"
    step fixed_code_review cpu report - e00770_report.py report
    ;;
  P9)
    step results_review gpu gallery - e00770_gallery.py --device cuda
    step results_review cpu figures - e00770_figures.py
    ;;
  P10)
    step fixed_code_review cpu sealed - e00770_sealed.py
    ;;
  *) echo "unknown phase $PHASE" >&2; exit 3 ;;
esac
after
