#!/bin/bash
# Experiment 755's scoring chain: the per-row scorer, the report, the checks, and the figures, each
# as one cpu phase through gpu.sh (cores 8-15, a 16 GB scope with swap off, one arm and seed read at
# a time). Run it after the fit chain (run_fits.sh) has finished and arm S1's gate has passed. A run
# stops at the first phase that does not exit 0 and passes its exit code on (3 a failed phase, 5 a
# missing or stale review marker).
#
# Markers (files <755 data>/reviews/<name>.ok): the scorer, the report, and the checks need
# second_review and paths_frozen; the figures need results_review. The report's and the checks'
# output is kept in $TOP/logs/report.txt and $TOP/logs/checks_stdout.txt. Every phase runs as arm
# S1, whose root holds the cleaned readings.
#
# Three invocations, because the figures phase needs the results review, which can only exist after
# the report has been read:
#   run_score.sh [score]   the scorer, then the report, then the checks (the default)
#   run_score.sh figures   the figures only
#   run_score.sh --smoke   all four stages once, in smoke mode: E755_SMOKE=1, E755_ROOT at the
#                          scratch folder .claude/scratch/e755_smoke of the repository, fold
#                          2026-03, seed 0, the validation forecasts of the smoke arms against the
#                          smoke run's arm S1, and the code_review marker only. Never reads test
#                          rows or writes the docs folder. Its numbers are smoke-only.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
export E755_ARM=S1
if [ "${1:-score}" = "--smoke" ]; then
  export E755_SMOKE=1
  export E755_ROOT="${E755_ROOT:-$(cd "$D/../.." && pwd)/.claude/scratch/e755_smoke}"
fi
TOP="${E755_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00755-gsp-pv-capacity-three-methods-and-s-cap-test}"

step() {
  "$D/gpu.sh" "$@"
  code=$?
  if [ $code -ne 0 ]; then
    echo "chain stopped at phase $3 with exit code $code" >&2
    exit $code
  fi
}

case "${1:-score}" in
  score)
    step second_review,paths_frozen cpu score e00755_score.py
    mkdir -p "$TOP/logs"
    step second_review,paths_frozen cpu report e00755_report.py | tee "$TOP/logs/report.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    step second_review,paths_frozen cpu checks e00755_checks.py | tee "$TOP/logs/checks_stdout.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    ;;
  figures)
    step results_review cpu figures e00755_figures.py
    ;;
  --smoke)
    mkdir -p "$TOP/logs"
    step code_review cpu score e00755_score.py
    step code_review cpu report e00755_report.py --resamples 2000 | tee "$TOP/logs/report.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    step code_review cpu checks e00755_checks.py --resamples 2000 | tee "$TOP/logs/checks_stdout.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    step code_review cpu figures e00755_figures.py
    ;;
  *)
    echo "usage: run_score.sh [score|figures|--smoke]" >&2
    exit 2
    ;;
esac
echo "scoring chain finished (${1:-score})"
