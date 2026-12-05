#!/bin/bash
# Experiment 755's CPU chain: the capacity estimates, the lag-masked probe of experiment 750's
# networks, the injection grid, the paths and the gate, the agreement table, and the capacity
# charts. Every phase is one process under a memory-capped systemd scope with swap off, pinned to
# cores 8-15, with the BLAS thread counts set to 1 BEFORE Python starts (a worker process of
# Python 3.14 does not pick up a setting made after numpy is imported). Each phase appends one line
# to $TOP/logs/phase_times.tsv, in the format of gpu.sh (arm CAP, device cpu).
#
# usage: run_capacity.sh [chain]   every phase below up to the paths, the table, and the checks
#        run_capacity.sh figures   the capacity charts only (they need the results_review marker)
#        run_capacity.sh smoke     the cadence timing, ONE convex knot, ONE probe knot, one injection
#                                  job set per method, probe750 for one refit month, and the flat
#                                  smoke path table, all under .claude/scratch/e755_smoke; needs only
#                                  the code_review marker
#        run_capacity.sh inputs    build and validate the inputs (needs the code_review marker)
#
# Phase order of `chain`: the probe's smoke timing (which fixes the cadence of the probe's knots
# before any estimate is read), the season-year fits and the as-of fits of both methods, the
# lag-masked probe of experiment 750 (prepare, one process over the 12 refits, merge), the injection
# grid of both methods, the paths and the gate, and the agreement table. Needs the smoke_review
# marker (files <755 data>/reviews/<name>.ok); every script must be among the hashes it lists.
# The chain stops at the first phase that does not exit 0 and passes its exit code on: 3 a failed
# phase, 5 a missing or stale review marker.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
cd "$R" || exit 3
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
export DATA_PATH_INTERNAL MLFLOW_DISABLE_AGENT_HINT=1
if [ -z "${E755_ENV_SOURCED:-}" ]; then source ml-experiments/00524*/env.sh; export E755_ENV_SOURCED=1; fi  # a second source would double PYTHONPATH past the 128 KB limit of one environment string
TOP="${E755_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00755-gsp-pv-capacity-three-methods-and-s-cap-test}"
if [ "${1:-}" = "smoke" ]; then
  # Smoke outputs go only under the repository's scratch folder
  TOP="$R/.claude/scratch/e755_smoke"
  export E755_SMOKE=1
fi
PY="$R/.venv/bin/python"

# phase MARKERS PHASE SCRIPT [args]: one phase; EXTRA_ENV holds extra NAME=value pairs for it
EXTRA_ENV=()
phase() {
  local markers=$1 name=$2 script=$3
  shift 3
  local needed gate
  IFS=',' read -ra needed <<< "$markers"
  for marker in "${needed[@]}"; do
    env E755_ROOT="$TOP" "$PY" "$D/e00755_scap_common.py" require "$marker" "$script"
    gate=$?
    # Only the marker check's own refusal is a 5; an import error or a hashing error is a failure.
    [ $gate -eq 5 ] && exit 5
    [ $gate -ne 0 ] && exit 3
  done
  mkdir -p "$TOP/logs"
  local start start_s end end_s code
  start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  start_s=$(date -u +%s)
  systemd-run --user --scope -q -p MemoryMax="${MEM_CAP:-16G}" -p MemorySwapMax=0 \
    -p OOMPolicy=continue taskset -c 8-15 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-1}" CUDA_VISIBLE_DEVICES= \
    PYTHONPATH="$PYTHONPATH" E755_ROOT="$TOP" E755_SMOKE="${E755_SMOKE:-}" E00669_HIDE=0 \
    DATA_PATH_INTERNAL="$DATA_PATH_INTERNAL" MLFLOW_DISABLE_AGENT_HINT=1 \
    NGED_S3_BUCKET_URL=x NGED_S3_BUCKET_ACCESS_KEY=x NGED_S3_BUCKET_SECRET=x \
    "${EXTRA_ENV[@]}" "$PY" "$D/$script" "$@"
  code=$?
  end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  end_s=$(date -u +%s)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' CAP "$name" cpu "$start" "$end" "$code" \
    "$start_s" "$end_s" >> "$TOP/logs/phase_times.tsv"
  if [ $code -ne 0 ]; then
    echo "chain stopped at phase $name with exit code $code" >&2
    case $code in 5) exit 5 ;; *) exit 3 ;; esac
  fi
}

case "${1:-chain}" in
  inputs)
    phase code_review inputs-build e00755_inputs.py build
    phase code_review inputs-validate e00755_inputs.py validate
    ;;
  chain)
    phase smoke_review probe-smoke e00755_probe.py smoke
    phase smoke_review convex-seasonyear e00755_convex.py seasonyear
    phase smoke_review probe-seasonyear e00755_probe.py seasonyear
    phase smoke_review convex-asof e00755_convex.py asof
    phase smoke_review probe-asof e00755_probe.py asof
    # The lag-masked probe of experiment 750's stored networks; experiment 750's folder is read only
    EXTRA_ENV=(E00740_ROOT="$TOP/probe750")
    phase smoke_review probe750-prepare e00755_probe750.py prepare
    phase smoke_review probe750-run e00755_probe750.py run
    phase smoke_review probe750-merge e00755_probe750.py merge
    EXTRA_ENV=()
    phase smoke_review convex-inject e00755_convex.py inject
    phase smoke_review probe-inject e00755_probe.py inject
    phase smoke_review paths e00755_paths.py build
    phase smoke_review table e00755_table.py
    ;;
  smoke)
    # One knot, one injection job, and one refit month per method, under the smoke root only
    phase code_review smoke-probe-cadence e00755_probe.py smoke
    phase code_review smoke-convex-knot e00755_convex.py smoke-knot
    phase code_review smoke-probe-knot e00755_probe.py smoke-knot
    phase code_review smoke-convex-inject e00755_convex.py smoke-inject
    phase code_review smoke-probe-inject e00755_probe.py smoke-inject
    EXTRA_ENV=(E00740_ROOT="$TOP/probe750")
    phase code_review smoke-probe750-prepare e00755_probe750.py prepare
    MONTH=$("$PY" "$D/e00755_probe750.py" months | cut -d' ' -f1)
    phase code_review smoke-probe750-run e00755_probe750.py run --months "$MONTH"
    EXTRA_ENV=()
    phase code_review smoke-paths e00755_paths.py smoke-flat
    ;;
  figures)
    phase results_review capacity-figures e00755_capacity_figures.py
    ;;
  *)
    echo "usage: run_capacity.sh [chain|figures|inputs|smoke]" >&2
    exit 2
    ;;
esac
echo "capacity chain finished (${1:-chain})"
