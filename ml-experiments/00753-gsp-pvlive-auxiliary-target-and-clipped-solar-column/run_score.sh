#!/bin/bash
# Experiment 753's scoring chain: the per-row scorer, the report, the checks, and the figures, each
# as one cpu phase through gpu.sh (cores 8-15, a 16 GB scope with swap off). Run it after the fit
# chain (run_fits.sh) has finished, both known-answer gates have passed, and the code and results
# reviews have written their markers. A run stops at the first phase that does not exit 0 and
# passes its exit code on (3 a failed phase, 5 a missing or stale review marker).
#
# Markers: the scorer, the report, and the checks need reviews/fixed_code_review.json; the figures
# need reviews/results_review.json (see e00753_common.py). The report's and the checks' output is
# kept in $TOP/logs/report.txt and $TOP/logs/checks.txt. The scorer reads arm X's root for the
# cleaned truth (arm R's power, as every arm holds it), so every phase runs as arm X.
#
# Three invocations, because the figures phase needs the results review, which can only exist after
# the report has been read:
#   run_score.sh [score]   the scorer, then the report, then the checks (the default)
#   run_score.sh figures   the figures only
#   run_score.sh --smoke   all four stages once, in smoke mode: E753_SMOKE=1, E753_ROOT at the
#                          scratch folder .claude/scratch/e753_smoke of the repository (unless
#                          E753_ROOT is set), fold 2026-03, seeds 0 and 9, the validation
#                          forecasts of arms X and S against the smoke run's arm R, and the
#                          code_review marker only (its hashes are not compared). Never reads test
#                          rows, experiment 750's data, or the later markers, and never writes the
#                          docs folder. Its numbers are smoke-only.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
export E753_ARM=X
if [ "${1:-score}" = "--smoke" ]; then
  export E753_SMOKE=1
  export E753_ROOT="${E753_ROOT:-$(cd "$D/../.." && pwd)/.claude/scratch/e753_smoke}"
fi
TOP="${E753_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column}"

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
    step fixed_code_review cpu score 753 e00753_score.py
    mkdir -p "$TOP/logs"
    step fixed_code_review cpu report 753 e00753_report.py | tee "$TOP/logs/report.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    step fixed_code_review cpu checks 753 e00753_checks.py | tee "$TOP/logs/checks_stdout.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    ;;
  figures)
    step results_review cpu figures 753 e00753_figures.py
    ;;
  --smoke)
    mkdir -p "$TOP/logs"
    step code_review cpu score 753 e00753_score.py
    step code_review cpu report 753 e00753_report.py --resamples 2000 | tee "$TOP/logs/report.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    step code_review cpu checks 753 e00753_checks.py --resamples 2000 | tee "$TOP/logs/checks_stdout.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    step code_review cpu figures 753 e00753_figures.py
    ;;
  *)
    echo "usage: run_score.sh [score|figures|--smoke]" >&2
    exit 2
    ;;
esac
echo "scoring chain finished (${1:-score})"
