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
# Two invocations, because the figures phase needs the results review, which can only exist after
# the report has been read:
#   run_score.sh [score]   the scorer, then the report, then the checks (the default)
#   run_score.sh figures   the figures only
set -u
D="$(cd "$(dirname "$0")" && pwd)"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
TOP="${E753_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column}"
export E753_ARM=X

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
  *)
    echo "usage: run_score.sh [score|figures]" >&2
    exit 2
    ;;
esac
echo "scoring chain finished (${1:-score})"
