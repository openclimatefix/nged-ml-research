#!/usr/bin/env bash
# Run experiment 795's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00795-*/e00795_phases.sh [--smoke] [phase ...]
#
# The phases, in order: fetch, inputs, checks, smoke, fits, fits_e0s, score_dev, score_confirm.
# Marker files live in <data folder>/review/<name>.json:
#
#   fetch, inputs, checks   no marker (CPU only; the fetch also needs the download review PASS)
#   smoke                   code_review         (an Opus review of the new code, before any fit)
#   fits, fits_e0s          smoke_review and fixed_code_review
#   score_dev               fixed_code_review
#   score_confirm           fixed_code_review, and facts_dev.json committed (checked by the scorer)
#
# A phase without its marker exits with code 5. A failed phase exits with code 3, a fit process that
# hits its time budget exits with code 8, and a launcher that refuses to start a GPU job while the
# GPU is busy exits with code 75 (and 76 for too little free GPU memory), none of which equals
# another. Each phase appends one line (phase, device, start and end in UTC, seconds, status) to
# <data folder>/time_log.csv. Every Python step runs in a systemd scope with no swap and a memory
# cap, pinned to the slot's cores with one BLAS thread, through `.venv/bin/python`, never `uv run`.
#
# Settings: FIT_CAP (default 12G per fit process), SCORE_CAP (default 12G), FIT_STOP_SECONDS
# (default 21600, the plan's stop line of 6 GPU-process-hours, counted from the fit-process lines
# already in the time log), FIT_WARN_SECONDS (default 14400, the warn line of 4), WORKERS (default 3, reduced
# so that at most 3 GPU processes run on the machine in total).
#
# --smoke runs smoke (a one-epoch fit of every family on one farm and one seed, refits 2025-08-01
# and 2025-09-01, then scoring of origin month 2025-09, a development month; the one-epoch numbers are not read), with E00795_SMOKE=1
# and the data folder .claude/scratch/795-smoke.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
E="$ROOT/ml-experiments"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00743-solar-backtest-with-mean-preserving-spline-cloudiness:$E/00744-ens-half-hourly-interpolation-against-observed-weather:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00775-solar-effective-capacity-part-1:$E/00782-solar-seasonal-bias-calendar-input-and-monthly-refits:$E/00788-solar-autumn-bias-decomposition:$E/00791-solar-network-trained-on-cams-and-era5-autumn-bias:$E/00792-solar-network-extra-ens-weather-inputs:$ROOT/studies/weather_downloads:$ROOT/studies/stage1_pilot:$HERE"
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
REAL_DIR="$DATA_PATH_INTERNAL/ml-experiments/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens"
if [[ $SMOKE == 1 ]]; then
    export E00795_SMOKE=1 E00795_DATA_DIR="$ROOT/.claude/scratch/795-smoke"
    DATA_DIR="$E00795_DATA_DIR"
    mkdir -p "$DATA_DIR/inputs"
    # The smoke test reads the real analysis inputs through a link, and writes nothing there.
    [[ -e "$DATA_DIR/inputs/analysis_half_hours" ]] || ln -s "$REAL_DIR/inputs/analysis_half_hours" "$DATA_DIR/inputs/analysis_half_hours"
else
    unset E00795_SMOKE E00795_DATA_DIR
    DATA_DIR="$REAL_DIR"
fi
MARKER_DIR="$REAL_DIR/review"
mkdir -p "$DATA_DIR/logs" "$MARKER_DIR"
FIT_CAP="${FIT_CAP:-12G}"
SCORE_CAP="${SCORE_CAP:-12G}"
FIT_STOP_SECONDS="${FIT_STOP_SECONDS:-21600}"
FIT_WARN_SECONDS="${FIT_WARN_SECONDS:-14400}"
WORKERS="${WORKERS:-3}"
WORKER_CORES=("14-15" "16-17" "18-19")
SCORE_CORES="${SCORE_CORES:-14-19}"
PY="$ROOT/.venv/bin/python"

need() {  # need <marker>...: exit 5 unless every marker exists and matches the folder's files
    for m in "$@"; do
        if ! "$PY" - "$MARKER_DIR/$m.json" "$HERE" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
marker, code = Path(sys.argv[1]), Path(sys.argv[2])
if not marker.exists():
    sys.exit(1)
now = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code.glob("*.py"))}
sys.exit(0 if json.loads(marker.read_text()).get("scripts") == now else 1)
PYEOF
        then
            echo "e00795_phases.sh: review marker $m is missing or stale; refusing to start $PHASE" >&2
            exit 5
        fi
    done
}

scoped() {  # scoped <cap> <cores> <command...>: run in a capped systemd scope on the given cores
    local cap="$1" cores="$2"
    shift 2
    systemd-run --user --scope --quiet -p MemoryMax="$cap" -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c "$cores" "$@"
}

gpu_workers_or_exit() {  # print how many fit workers may start; exit 75 or 76 if none
    local busy free allowed
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
    allowed=$((3 - busy))
    if [[ $allowed -gt $WORKERS ]]; then allowed=$WORKERS; fi
    if [[ $allowed -le 0 ]]; then
        echo "GPU busy: $busy compute processes; $PHASE not started" >&2
        exit 75
    fi
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [[ "$free" -lt $((allowed * 12000)) ]]; then
        allowed=$((free / 12000))
        if [[ $allowed -le 0 ]]; then
            echo "GPU has $free MiB free, under 12000; $PHASE not started" >&2
            exit 76
        fi
    fi
    echo "$allowed"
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
        echo "e00795_phases.sh: phase $PHASE failed with code $rc" | tee -a "$DATA_DIR/run_log.txt" >&2
        if [[ $rc -eq 8 || $rc -eq 5 || $rc -eq 75 || $rc -eq 76 ]]; then exit "$rc"; fi
        exit 3
    fi
    log_phase "$PHASE" "$device" "$start" ok
}

fit_seconds_spent() {  # sum of the seconds of every fit process (wall time, data loading included) in the time log
    if [[ -f "$DATA_DIR/time_log.csv" ]]; then
        awk -F, '$1 ~ /^process worker /{s += $5} END{printf "%d", s}' "$DATA_DIR/time_log.csv"
    else
        echo 0
    fi
}

fit_all() {  # fit_all <fit args...>: n worker processes in parallel, stop line from the time log
    local spent budget n k pids=() rc=0
    spent=$(fit_seconds_spent)
    if [[ $spent -ge $FIT_WARN_SECONDS ]]; then
        echo "WARNING: $spent s of fits logged, at or over the warn line of $FIT_WARN_SECONDS s; tell the manager" >&2
    fi
    n=$(gpu_workers_or_exit) || return $?
    budget=$(((FIT_STOP_SECONDS - spent) / n))
    if [[ $budget -le 0 ]]; then
        echo "fit budget: $spent s of fits already logged, at or over $FIT_STOP_SECONDS s" >&2
        return 8
    fi
    for ((k = 0; k < n; k++)); do
        scoped "$FIT_CAP" "${WORKER_CORES[$k]}" "$PY" "$HERE/e00795_solar_fit.py" \
            --worker "$k" --workers "$n" --budget-seconds "$budget" "$@" &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || rc=$?
    done
    return $rc
}

want() {  # want <phase>: true when no phase was named or this one was
    [[ ${#REQUESTED[@]} -eq 0 ]] && return 0
    for p in "${REQUESTED[@]}"; do [[ "$p" == "$1" ]] && return 0; done
    return 1
}
REQUESTED=("$@")

if [[ $SMOKE == 1 ]]; then
    PHASE=smoke
    need code_review
    WORKERS=1
    run_phase smoke_checks CPU scoped "$SCORE_CAP" 18-19 "$PY" "$HERE/e00795_checks.py" --part inputs --sites A
    run_phase smoke_fit GPU fit_all --families E0 A2 E0S --refits 2025-08-01 2025-09-01 --epochs 1 --sites A --init-to 2025-10-31
    run_phase smoke_score CPU scoped "$SCORE_CAP" 18-19 "$PY" "$HERE/e00795_score.py" --part dev --months 2025-09 --sites A
    exit 0
fi
if want fetch; then
    PHASE=fetch
    if ! tail -n 1 "$MARKER_DIR/download_review.md" | grep -qx PASS; then
        echo "the download review is not PASS" >&2
        exit 5
    fi
    run_phase fetch CPU scoped 4G 18-19 "$PY" "$HERE/e00795_fetch_cams15.py"
    run_phase validate_cams CPU scoped "$SCORE_CAP" 18-19 "$PY" "$HERE/e00795_validate_cams15.py"
fi
if want inputs; then
    PHASE=inputs
    run_phase inputs CPU scoped "$SCORE_CAP" 18-19 "$PY" "$HERE/e00795_inputs.py"
fi
if want checks; then
    PHASE=checks
    run_phase checks CPU scoped "$SCORE_CAP" 18-19 "$PY" "$HERE/e00795_checks.py" --part inputs
    run_phase verdict_test CPU scoped "$SCORE_CAP" 18-19 "$PY" "$HERE/e00795_checks.py" --part verdict
fi
if want fits; then
    PHASE=fits
    need fixed_code_review smoke_review
    WORKERS=1
    run_phase known_answer_fits GPU fit_all --known-answer
    run_phase known_answer_check CPU scoped "$SCORE_CAP" 18-19 "$PY" "$HERE/e00795_checks.py" --part known-answer
    WORKERS="${WORKERS_MAIN:-3}"
    run_phase fits GPU fit_all
    run_phase keys CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00795_checks.py" --part keys
fi
if want fits_e0s; then
    PHASE=fits_e0s
    need fixed_code_review smoke_review
    WORKERS="${WORKERS_MAIN:-3}"
    run_phase fits_e0s GPU fit_all --families E0S
fi
if want score_dev; then
    PHASE=score_dev
    need fixed_code_review
    run_phase score_dev CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00795_score.py" --part dev
fi
if want score_confirm; then
    PHASE=score_confirm
    need fixed_code_review
    run_phase score_confirm CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00795_score.py" --part confirm
fi
