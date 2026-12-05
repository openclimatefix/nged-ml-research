#!/usr/bin/env bash
# Run experiment 745's real phases in order, one process at a time.
#
# Usage: DATA_PATH_INTERNAL=<internal data folder> bash e00745_run_all.sh [--from <phase>]
#
# Phases, in order: S0 (solar inputs), S2 (predict only), S3 (solar fits), S4a (solar exports),
# W1 (wind inputs), W3 (wind fits), W4a (wind exports). `--from` resumes at a phase. Every script
# skips an output whose stamp matches and refuses to overwrite any other, so a rerun is safe;
# phase S2 is skipped when its attribution file exists, because the script runs once.
#
# The GPU budget is GPU_BUDGET_SECONDS (default 43200, twelve hours of GPU process time) across
# S2, S3, and W3. The launcher adds up the wall time of those phases from time_log.csv, passes the
# remainder to each fit as --budget-seconds, and stops with exit code 4 and a "BUDGET STOP" line
# when a fit script exits with its budget code (8) or no budget remains. Any other failure exits
# with code 1 after appending the step, its exit code, and the last 60 lines of its stderr to
# failures.log.
set -euo pipefail

readonly PHASES=(S0 S2 S3 S4a W1 W3 W4a)
readonly SLUG=00745-ens-interpolation-fast-path-for-shipping-models
readonly FIT_BUDGET_EXIT=8
readonly BUDGET_STOP_EXIT=4
GPU_BUDGET_SECONDS="${GPU_BUDGET_SECONDS:-43200}"

if [[ -z "${DATA_PATH_INTERNAL:-}" ]]; then
    echo "DATA_PATH_INTERNAL must name the internal data folder" >&2
    exit 2
fi

start_phase="${PHASES[0]}"
if [[ "${1:-}" == "--from" ]]; then
    start_phase="${2:-}"
    if [[ ! " ${PHASES[*]} " =~ " ${start_phase} " ]]; then
        echo "--from takes one of: ${PHASES[*]}" >&2
        exit 2
    fi
elif [[ $# -gt 0 ]]; then
    echo "usage: $0 [--from <phase>]" >&2
    exit 2
fi

cd "$(git rev-parse --show-toplevel)"
readonly CODE="ml-experiments/${SLUG}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
export PYTHONPATH="ml-experiments/00666-one-year-backtest-of-simple-wind-and-solar-networks:ml-experiments/00742-solar-backtest-with-interpolated-cloudiness:ml-experiments/00743-solar-backtest-with-mean-preserving-spline-cloudiness"

OUT="${E00745_DATA_DIR:-${DATA_PATH_INTERNAL}/ml-experiments/${SLUG}}"
readonly OUT
readonly RUN_LOG="${OUT}/run_all.log"
readonly FAILURES_LOG="${OUT}/failures.log"
readonly TIME_LOG="${OUT}/time_log.csv"
mkdir -p "${OUT}/logs"
if [[ ! -f "${TIME_LOG}" ]]; then
    echo "phase,step,start_utc,end_utc,seconds,exit_code,gpu" > "${TIME_LOG}"
fi

utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
log() { echo "$(utc) $*" | tee -a "${RUN_LOG}" >&2; }

# Print the GPU seconds already spent, from every logged GPU step.
gpu_spent() {
    awk -F, 'NR > 1 && $7 == 1 { total += $5 } END { printf "%d\n", total }' "${TIME_LOG}"
}

# Stop with exit code 4 unless some GPU budget remains; print the remaining seconds.
gpu_remaining() {
    local remaining=$((GPU_BUDGET_SECONDS - $(gpu_spent)))
    if ((remaining <= 0)); then
        log "BUDGET STOP: ${GPU_BUDGET_SECONDS} s of GPU time are spent; rerun with a larger GPU_BUDGET_SECONDS and --from to continue"
        exit "${BUDGET_STOP_EXIT}"
    fi
    echo "${remaining}"
}

# run_step <phase> <step name> <gpu 0|1> <script> [args...]
run_step() {
    local phase="$1" name="$2" gpu="$3" script="$4"
    shift 4
    local stamp
    stamp="$(date -u +%Y%m%dT%H%M%SZ)"
    local out_file="${OUT}/logs/${name}_${stamp}.out"
    local err_file="${OUT}/logs/${name}_${stamp}.err"
    local started ended began
    started="$(utc)"
    began="$(date +%s)"
    log "START ${phase} ${name}: ${script} $*"
    local rc=0
    systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c 0-7 .venv/bin/python "${CODE}/${script}" "$@" \
        > "${out_file}" 2> "${err_file}" || rc=$?
    ended="$(utc)"
    local seconds=$(($(date +%s) - began))
    echo "${phase},${name},${started},${ended},${seconds},${rc},${gpu}" >> "${TIME_LOG}"
    log "END ${phase} ${name}: exit ${rc}, ${seconds} s, stdout ${out_file}"
    if ((rc == 0)); then
        return 0
    fi
    if ((gpu == 1 && rc == FIT_BUDGET_EXIT)); then
        log "BUDGET STOP: ${name} stopped on its GPU budget; rerun with a larger GPU_BUDGET_SECONDS and --from ${phase} to continue"
        exit "${BUDGET_STOP_EXIT}"
    fi
    {
        echo "== $(utc) ${phase} ${name}: exit ${rc}; last 60 lines of ${err_file}"
        tail -n 60 "${err_file}"
    } >> "${FAILURES_LOG}"
    log "FAILED ${phase} ${name}: exit ${rc}; see ${FAILURES_LOG}"
    exit 1
}

reached=0
in_phase() {
    [[ "$1" == "${start_phase}" ]] && reached=1
    ((reached == 1))
}

fit() { # fit <phase> <script> <arm>
    local remaining
    remaining="$(gpu_remaining)"
    run_step "$1" "$3" 1 "$2" --arm "$3" --budget-seconds "${remaining}"
}

if in_phase S0; then
    # Arm C is rebuilt from today's store and compared with experiment 666's stored inputs.
    run_step S0 solar_inputs_C 0 e00745_solar_inputs.py --inputs C --check
    for inputs in PM PMS; do
        run_step S0 "solar_inputs_${inputs}" 0 e00745_solar_inputs.py --inputs "${inputs}"
    done
fi
if in_phase S2; then
    if [[ -f "${OUT}/predict_only/attribution.json" ]]; then
        log "SKIP S2: ${OUT}/predict_only/attribution.json exists"
    else
        gpu_remaining > /dev/null || exit $?
        run_step S2 predict_only 1 e00745_predict_only.py
    fi
fi
if in_phase S3; then
    for arm in C30 PM30 IX30 PMw10; do
        fit S3 e00745_solar_fit.py "${arm}"
    done
fi
if in_phase S4a; then
    for arm in C30 PM30 IX30 PMw10; do
        run_step S4a "export_${arm}" 0 e00745_export.py --arm "${arm}"
    done
fi
if in_phase W1; then
    run_step W1 wind_inputs 0 e00745_wind_inputs.py
fi
if in_phase W3; then
    for arm in WC20 WS20; do
        fit W3 e00745_wind_fit.py "${arm}"
    done
fi
if in_phase W4a; then
    for arm in WC20 WS20; do
        run_step W4a "export_${arm}" 0 e00745_export.py --arm "${arm}"
    done
fi
log "DONE: every phase from ${start_phase} finished; GPU seconds spent $(gpu_spent) of ${GPU_BUDGET_SECONDS}"
