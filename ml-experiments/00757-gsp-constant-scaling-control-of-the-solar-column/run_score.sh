#!/bin/bash
# Experiment 757's scoring chain: the per-row scorer, the report, the checks, the shift analyses,
# and the figures, each as one cpu phase through gpu.sh (cores 8-15, a 6 GB scope with swap off, one
# model and seed read at a time). Run it after the fit chain (run_fits.sh fits) has finished. A run
# stops at the first phase that does not exit 0 and passes its exit code on (3 a failed phase, 5 a
# missing or stale review marker, 80 the scorer did not reproduce experiment 755's CP).
#
# Markers (files <757 data>/reviews/<name>.ok): the scorer and the report need second_review and constants_frozen;
# the checks, the shift analyses, and the figures need results_review. The report's, the checks',
# and the shift analyses' output is kept in $TOP/logs/report.txt, $TOP/logs/checks_stdout.txt, and
# $TOP/logs/shift_stdout.txt. Every phase runs as arm K, whose root holds the cleaned readings.
#
# Four invocations, because the checks and the figures need the results review, which can only
# exist after the report has been read:
#   run_score.sh [score]   the scorer, then the report (the default)
#   run_score.sh checks    the checks, then the shift analyses
#   run_score.sh figures   the figures only
#   run_score.sh --smoke   all five stages once, in smoke mode: E757_SMOKE=1, E757_ROOT at the
#                          scratch folder .claude/scratch/e757_smoke of the repository, fold
#                          2026-03, seed 0, the validation forecasts of the smoke arm K1 (standing
#                          in for S1 and SP) against arm K, and the code_review marker only. Never
#                          reads test rows or writes the docs folder. Its numbers are smoke-only.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
export E757_ARM=K
if [ "${1:-score}" = "--smoke" ]; then
  export E757_SMOKE=1
  export E757_ROOT="${E757_ROOT:-$(cd "$D/../.." && pwd)/.claude/scratch/e757_smoke}"
else
  unset E757_ROOT E757_SMOKE
fi
TOP="${E757_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00757-gsp-constant-scaling-control-of-the-solar-column}"
export MEM_CAP="${MEM_CAP:-6G}"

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
    step second_review,constants_frozen cpu score e00757_score.py
    mkdir -p "$TOP/logs"
    step second_review,constants_frozen cpu report e00757_report.py | tee "$TOP/logs/report.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    ;;
  checks)
    mkdir -p "$TOP/logs"
    step results_review cpu checks e00757_checks.py | tee "$TOP/logs/checks_stdout.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    step results_review cpu shift e00757_shift.py | tee "$TOP/logs/shift_stdout.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    ;;
  figures)
    step results_review cpu figures e00757_figures.py
    ;;
  --smoke)
    mkdir -p "$TOP/logs"
    step code_review cpu score e00757_score.py
    step code_review cpu report e00757_report.py --resamples 2000 | tee "$TOP/logs/report.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    step code_review cpu checks e00757_checks.py --resamples 2000 | tee "$TOP/logs/checks_stdout.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    step code_review cpu shift e00757_shift.py | tee "$TOP/logs/shift_stdout.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    step code_review cpu figures e00757_figures.py
    ;;
  *)
    echo "usage: run_score.sh [score|checks|figures|--smoke]" >&2
    exit 3
    ;;
esac
echo "chain finished (${1:-score})"
