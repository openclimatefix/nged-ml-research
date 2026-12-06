#!/usr/bin/env bash
# Run experiment 765's fit and export phases in order, one process at a time, on cores 8-11.
#
# Usage: DATA_PATH_INTERNAL=<internal data folder> bash e00765_run_all.sh
#
# Phases: F (fit arm SR20, GPU) and X (export arm SR20, CPU). Every script skips an output whose
# stamp matches and refuses to overwrite any other, so a rerun is safe. The GPU budget is
# GPU_BUDGET_SECONDS (default 3600, one GPU-process-hour); the fit script stops with exit code 8
# when it is spent, and this launcher stops with exit code 4. Any other failure exits with code 1
# after appending the step, its exit code, and the last 60 lines of its stderr to failures.log.
set -euo pipefail

readonly SLUG=00765-solar-network-on-smooth-rescale-shortwave
readonly FIT_BUDGET_EXIT=8
GPU_BUDGET_SECONDS="${GPU_BUDGET_SECONDS:-3600}"

if [[ -z "${DATA_PATH_INTERNAL:-}" ]]; then
    echo "DATA_PATH_INTERNAL must name the internal data folder" >&2
    exit 2
fi
cd "$(git rev-parse --show-toplevel)"
readonly CODE="ml-experiments/${SLUG}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
M=ml-experiments
export PYTHONPATH="$M/00666-one-year-backtest-of-simple-wind-and-solar-networks:$M/00742-solar-backtest-with-interpolated-cloudiness:$M/00743-solar-backtest-with-mean-preserving-spline-cloudiness:$M/00744-ens-half-hourly-interpolation-against-observed-weather:$M/00745-ens-interpolation-fast-path-for-shipping-models:$CODE"

OUT="${E00765_DATA_DIR:-${DATA_PATH_INTERNAL}/ml-experiments/${SLUG}}"
readonly OUT
readonly TIME_LOG="${OUT}/time_log.csv"
readonly FAILURES_LOG="${OUT}/failures.log"
mkdir -p "${OUT}/logs"
[[ -f "${TIME_LOG}" ]] || echo "phase,step,start_utc,end_utc,seconds,exit_code,gpu" > "${TIME_LOG}"

utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
log() { echo "$(utc) $*" | tee -a "${OUT}/run_all.log" >&2; }
gpu_spent() { awk -F, 'NR > 1 && $7 == 1 { t += $5 } END { printf "%d\n", t }' "${TIME_LOG}"; }

run_step() { # run_step <phase> <name> <gpu 0|1> <script> [args...]
    local phase="$1" name="$2" gpu="$3" script="$4"
    shift 4
    local stamp started began rc=0
    stamp="$(date -u +%Y%m%dT%H%M%SZ)"
    started="$(utc)"
    began="$(date +%s)"
    log "START ${phase} ${name}: ${script} $*"
    systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c 8-11 .venv/bin/python "${CODE}/${script}" "$@" \
        > "${OUT}/logs/${name}_${stamp}.out" 2> "${OUT}/logs/${name}_${stamp}.err" || rc=$?
    local seconds=$(($(date +%s) - began))
    echo "${phase},${name},${started},$(utc),${seconds},${rc},${gpu}" >> "${TIME_LOG}"
    log "END ${phase} ${name}: exit ${rc}, ${seconds} s"
    ((rc == 0)) && return 0
    if ((gpu == 1 && rc == FIT_BUDGET_EXIT)); then
        log "BUDGET STOP: raise GPU_BUDGET_SECONDS and rerun"
        exit 4
    fi
    { echo "== $(utc) ${phase} ${name}: exit ${rc}"; tail -n 60 "${OUT}/logs/${name}_${stamp}.err"; } >> "${FAILURES_LOG}"
    log "FAILED ${phase} ${name}: exit ${rc}; see ${FAILURES_LOG}"
    exit 1
}

remaining=$((GPU_BUDGET_SECONDS - $(gpu_spent)))
if ((remaining <= 0)); then
    log "BUDGET STOP: ${GPU_BUDGET_SECONDS} s of GPU time are spent"
    exit 4
fi
run_step F fit_SR20 1 e00765_solar_fit.py --arm SR20 --budget-seconds "${remaining}"
run_step X export_SR20 0 e00765_export.py --arm SR20
log "DONE: GPU seconds spent $(gpu_spent) of ${GPU_BUDGET_SECONDS}"
