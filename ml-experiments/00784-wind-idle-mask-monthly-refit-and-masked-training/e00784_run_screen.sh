#!/usr/bin/env bash
# Run experiment 784's development screen: arms R, Z, and D, seeds 100 to 104, the 8 refits from
# 2025-11-01 to 2026-06-01, in two parallel single-thread workers on cores 16-23.
#
# Usage: DATA_PATH_INTERNAL=<internal data folder> bash e00784_run_screen.sh
#
# The script refuses to start unless the review verdict file ends in PASS, and appends each job's
# device, start time, and end time to time_log.csv. Every fit script skips a fit whose stamp
# matches and refuses to overwrite any other, so a rerun is safe. Each worker stops after
# WORKER_BUDGET_SECONDS of fit time (default 7200), the screen's share of the 6.5
# GPU-process-hour stop line.
set -euo pipefail

readonly SLUG=00784-wind-idle-mask-monthly-refit-and-masked-training
readonly REFITS=(2025-11-01 2025-12-01 2026-01-01 2026-02-01 2026-03-01 2026-04-01 2026-05-01 2026-06-01)
WORKER_BUDGET_SECONDS="${WORKER_BUDGET_SECONDS:-7200}"

if [[ -z "${DATA_PATH_INTERNAL:-}" ]]; then
    echo "DATA_PATH_INTERNAL must name the internal data folder" >&2
    exit 2
fi
readonly DATA="${DATA_PATH_INTERNAL}/ml-experiments/${SLUG}"
readonly VERDICT="${DATA}/review_fit_code_verdict.md"
if [[ "$(grep -v '^[[:space:]]*$' "${VERDICT}" | tail -n 1)" != "PASS" ]]; then
    echo "${VERDICT} does not end in PASS; the review gate is closed" >&2
    exit 2
fi

here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "${here}/../.." && pwd)"
export PYTHONPATH="$(ls -d "${root}"/ml-experiments/00666-*):$(ls -d "${root}"/ml-experiments/00742-*):$(ls -d "${root}"/ml-experiments/00745-*)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "${DATA}"
log="${DATA}/time_log.csv"
[[ -f "${log}" ]] || echo "worker,arm,seeds,device,start_utc,end_utc,exit" > "${log}"

worker() {
    local name="$1"; shift
    local seeds=("$@")
    for arm in R Z D; do
        local start; start="$(date -u +%FT%TZ)"
        set +e
        systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 \
            taskset -c 16-23 uv run --no-sync python "${here}/e00784_wind_fit.py" \
            --arm "${arm}" --seeds "${seeds[@]}" --refits "${REFITS[@]}" \
            --budget-seconds "${WORKER_BUDGET_SECONDS}" \
            >> "${DATA}/fit_${name}.log" 2>&1
        local code=$?
        set -e
        echo "${name},${arm},${seeds[*]},cuda,${start},$(date -u +%FT%TZ),${code}" >> "${log}"
        if [[ "${code}" -ne 0 ]]; then
            echo "worker ${name}: arm ${arm} exited ${code}" >&2
            return "${code}"
        fi
    done
}

worker a 100 101 102 &
pid_a=$!
worker b 103 104 &
pid_b=$!
status=0
wait "${pid_a}" || status=$?
wait "${pid_b}" || status=$?
exit "${status}"
