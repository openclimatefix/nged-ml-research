#!/bin/bash
# Experiment 750's scoring chain: the per-row scorer, the report, and the figures, each as one cpu
# phase through gpu.sh (cores 24-29, a 16 GB scope with swap off). Run it after the fit chain
# (run_fits.sh) has finished, the reproduction gate has passed, and the code and results reviews
# have written their markers. A run stops at the first phase that does not exit 0 and passes
# its exit code on (3 a failed phase, 5 a missing or stale review marker).
#
# Markers: the scorer and the report need reviews/fixed_code_review.json; the figures need
# reviews/results_review.json (see e00750_common.py). The report's output is kept in
# $ROOT/logs/report.txt.
#
# Two invocations, because the figures phase needs the results review, which can only exist after
# the report has been read:
#   run_score.sh [score]   the scorer, then the report (the default)
#   run_score.sh figures   the figures only
set -u
D="$(cd "$(dirname "$0")" && pwd)"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
ROOT="${E750_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00750-gsp-lag-network-ten-seeds}"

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
    step fixed_code_review cpu score 750 e00750_score.py
    mkdir -p "$ROOT/logs"
    step fixed_code_review cpu report 750 e00750_report.py | tee "$ROOT/logs/report.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || exit "${PIPESTATUS[0]}"
    ;;
  figures)
    step results_review cpu figures 750 e00750_figures.py
    ;;
  *)
    echo "usage: run_score.sh [score|figures]" >&2
    exit 2
    ;;
esac
echo "scoring chain finished (${1:-score})"
