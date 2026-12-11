#!/usr/bin/env bash
# Run experiment 782's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00782-*/e00782_phases.sh [--smoke] [phase ...]
#
# The phases, in order: checks, smoke, identity, fits, cells_dev, analysis_dev, charts_dev, cells_conf,
# analysis_conf, analysis_conf_post_hoc, charts_conf. Marker files live in <data folder>/review_markers/<name>.ok:
#
#   checks         no marker
#   smoke          code_review          (an Opus review of the new code, before any phase runs)
#   identity, fits smoke_review and fixed_code_review
#   cells_dev, analysis_dev, charts_dev          fixed_code_review
#   cells_conf, analysis_conf, charts_conf       development (written by the worker after the
#                                                development report is committed)
#
# A phase without its marker exits with code 5. A failed phase exits with code 3, a fit process that
# hits its time budget exits with code 8, and neither equals 4, the code of a launcher that refuses
# to start a GPU job while the GPU is busy. Each phase appends one line (phase, device, start and
# end in UTC, seconds, status) to <data folder>/time_log.csv. Every Python step runs in a systemd
# scope with no swap and a memory cap, pinned to the slot's cores with one BLAS thread, through
# `.venv/bin/python` (never `uv run`, which moves its child out of the scope).
#
# Settings (environment variables): CORES (default 24-31), FIT_WORKERS (default 3, at most 3),
# FIT_CAP (the cap of one fit process, default 6G, the identity step's 3.14 GB host peak plus margin
# for the later refits, which train on more rows; check the printed host peak of the last refit),
# CELL_CAP (default 8G), ANALYSIS_CAP (default 12G), FIT_STOP_SECONDS (the stop line over all fit
# processes,
# default 32400, the stop line of 9 GPU-process-hours in all, which a restart counts from the fit
# lines already in the time log).
#
# --smoke runs checks, smoke (a one-epoch fit of every family on one farm and two seeds, the fit
# identity check, cells, analysis, and charts on the origin months 2025-09 and 2025-10, validation
# rows only), with E00782_SMOKE=1 and the data folder .claude/scratch/782-smoke.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
E="$ROOT/ml-experiments"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00743-solar-backtest-with-mean-preserving-spline-cloudiness:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00775-solar-effective-capacity-part-1:$HERE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"

SMOKE=0
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=1
    shift
fi
REAL_DIR="$DATA_PATH_INTERNAL/ml-experiments/00782-solar-seasonal-bias-calendar-input-and-monthly-refits"
if [[ $SMOKE == 1 ]]; then
    export E00782_SMOKE=1 E00782_DATA_DIR="$ROOT/.claude/scratch/782-smoke"
    DATA_DIR="$E00782_DATA_DIR"
else
    unset E00782_SMOKE E00782_DATA_DIR
    DATA_DIR="$REAL_DIR"
fi
MARKER_DIR="$REAL_DIR/review_markers"
mkdir -p "$DATA_DIR/logs" "$MARKER_DIR"
CORES="${CORES:-24-31}"
FIT_WORKERS="${FIT_WORKERS:-3}"
FIT_CAP="${FIT_CAP:-6G}"
CELL_CAP="${CELL_CAP:-8G}"
ANALYSIS_CAP="${ANALYSIS_CAP:-12G}"
FIT_STOP_SECONDS="${FIT_STOP_SECONDS:-32400}"
PY="$ROOT/.venv/bin/python"

need() {  # need <marker>...: exit 5 unless every marker exists
    for m in "$@"; do
        if [[ ! -f "$MARKER_DIR/$m.ok" ]]; then
            echo "e00782_phases.sh: review marker $m.ok is missing; refusing to start $PHASE" >&2
            exit 5
        fi
    done
}

scoped() {  # scoped <cap> <command...>: run in a capped systemd scope on the slot's cores
    local cap="$1"
    shift
    systemd-run --user --scope --quiet -p MemoryMax="$cap" -p MemorySwapMax=0 \
        taskset -c "$CORES" "$@"
}

log_phase() {  # log_phase <phase> <device> <start epoch> <status>
    local end
    end=$(date +%s)
    if [[ ! -f "$DATA_DIR/time_log.csv" ]]; then
        echo "job,device,start_utc,end_utc,seconds,status" >"$DATA_DIR/time_log.csv"
    fi
    echo "phase $1,$2,$(date -u -d "@$3" +%Y-%m-%dT%H:%M:%SZ),$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ),$((end - $3)),$4" \
        >>"$DATA_DIR/time_log.csv"
}

run_phase() {  # run_phase <phase> <device> <command...>
    PHASE="$1"
    local device="$2"
    shift 2
    local start
    start=$(date +%s)
    echo "== phase $PHASE: $(date -u +%H:%M:%SZ)" | tee -a "$DATA_DIR/run_log.txt"
    local rc=0
    "$@" 2>&1 | tee -a "$DATA_DIR/logs/$PHASE.log" || rc=${PIPESTATUS[0]}
    if [[ $rc -ne 0 ]]; then
        log_phase "$PHASE" "$device" "$start" "failed($rc)"
        echo "e00782_phases.sh: phase $PHASE failed with code $rc" | tee -a "$DATA_DIR/run_log.txt" >&2
        if [[ $rc -eq 8 || $rc -eq 5 ]]; then exit "$rc"; fi
        exit 3
    fi
    log_phase "$PHASE" "$device" "$start" ok
}

fit_all() {
    local pids=() k rc=0 code spent budget
    local args=("$@")
    # Fit seconds already in the time log count against the stop line, so a restart does not reset it.
    spent=0
    if [[ -f "$DATA_DIR/time_log.csv" ]]; then
        spent=$(awk -F, '$1 ~ /^fit /{s += $5} END{printf "%d", s}' "$DATA_DIR/time_log.csv")
    fi
    budget=$(((FIT_STOP_SECONDS - spent) / FIT_WORKERS))
    if [[ $budget -le 0 ]]; then
        echo "fit budget: $spent s of fits already logged, at or over $FIT_STOP_SECONDS s" >&2
        return 8
    fi
    for ((k = 0; k < FIT_WORKERS; k++)); do
        scoped "$FIT_CAP" "$PY" "$HERE/e00782_solar_fit.py" --worker "$k" --workers "$FIT_WORKERS" \
            --budget-seconds "$budget" "${args[@]}" &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do
        code=0
        wait "$pid" || code=$?
        if [[ $code -ne 0 && $code -ne 8 ]]; then rc=$code; elif [[ $code -eq 8 && $rc -eq 0 ]]; then rc=8; fi
    done
    return "$rc"
}

want() {  # want <phase>: true when no phase was named or this one was
    [[ ${#REQUESTED[@]} -eq 0 ]] && return 0
    for p in "${REQUESTED[@]}"; do [[ "$p" == "$1" ]] && return 0; done
    return 1
}
REQUESTED=("$@")

if want checks; then
    PHASE=checks
    run_phase checks CPU scoped "$ANALYSIS_CAP" "$PY" "$HERE/e00782_checks.py"
fi
if [[ $SMOKE == 1 ]]; then
    PHASE=smoke
    need code_review
    run_phase smoke_fit GPU fit_all --refits 2025-09-01 2025-10-01 --epochs 1 --sites A \
        --init-to 2025-10-31
    run_phase smoke_identity GPU scoped "$FIT_CAP" "$PY" "$HERE/e00782_identity.py"
    run_phase smoke_cells CPU scoped "$CELL_CAP" "$PY" "$HERE/e00782_cells.py" --part dev
    run_phase smoke_analysis CPU scoped "$ANALYSIS_CAP" "$PY" "$HERE/e00782_analysis.py" --part dev
    run_phase smoke_charts CPU scoped "$ANALYSIS_CAP" "$PY" "$HERE/e00782_charts.py" --part dev
    exit 0
fi
if want identity; then
    PHASE=identity
    need smoke_review fixed_code_review
    run_phase identity GPU scoped "$FIT_CAP" "$PY" "$HERE/e00782_identity.py"
fi
if want fits; then
    PHASE=fits
    need smoke_review fixed_code_review
    if ! grep -q '"passed": true' "$DATA_DIR/controls.json" 2>/dev/null; then
        echo "e00782_phases.sh: controls.json is missing or the identity check failed" >&2
        exit 3
    fi
    run_phase fits GPU fit_all
fi
if want cells_dev; then
    PHASE=cells_dev
    need fixed_code_review
    run_phase cells_dev CPU scoped "$CELL_CAP" "$PY" "$HERE/e00782_cells.py" --part dev
fi
if want analysis_dev; then
    PHASE=analysis_dev
    need fixed_code_review
    run_phase analysis_dev CPU scoped "$ANALYSIS_CAP" "$PY" "$HERE/e00782_analysis.py" --part dev
fi
if want charts_dev; then
    PHASE=charts_dev
    need fixed_code_review
    run_phase charts_dev CPU scoped "$ANALYSIS_CAP" "$PY" "$HERE/e00782_charts.py" --part dev
fi
if want cells_conf; then
    PHASE=cells_conf
    need development
    run_phase cells_conf CPU scoped "$CELL_CAP" "$PY" "$HERE/e00782_cells.py" --part conf
fi
if want analysis_conf; then
    PHASE=analysis_conf
    need development
    run_phase analysis_conf CPU scoped "$ANALYSIS_CAP" "$PY" "$HERE/e00782_analysis.py" --part conf
fi
if want analysis_conf_post_hoc; then
    PHASE=analysis_conf_post_hoc
    need development
    run_phase analysis_conf_post_hoc CPU scoped "$ANALYSIS_CAP" "$PY" "$HERE/e00782_analysis.py" \
        --part conf --post-hoc-all-arms
fi
if want charts_conf; then
    PHASE=charts_conf
    need development
    run_phase charts_conf CPU scoped "$ANALYSIS_CAP" "$PY" "$HERE/e00782_charts.py" --part conf
fi
