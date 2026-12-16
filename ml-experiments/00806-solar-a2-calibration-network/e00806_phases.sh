#!/usr/bin/env bash
# Run experiment 806's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00806-*/e00806_phases.sh [--smoke] [phase ...]
#
# The phases, in order: checks_cheap, smoke, refits, fit_cal, checks_data, score_dev, score_confirm,
# verify_folders. The folder check (the contents of experiment 795's and 796's folders against the
# fingerprints) also runs just before each scoring phase, because the scorer needs its result. Marker files live in <data folder>/review/<name>.json and hold the SHA-256 of
# every `*.py` of this folder (`need` compares them):
#
#   checks_cheap            no marker (CPU only, no data read except the folder fingerprints)
#   smoke                   code_review         (an Opus review of the new code, before any fit)
#   refits                  smoke_review and fixed_code_review   (100 A2 fits on the GPU)
#   fit_cal, checks_data    fixed_code_review                    (330 calibrator fits on the CPU)
#   score_dev               fixed_code_review
#   score_confirm           fixed_code_review, and facts_dev.json committed (checked by the scorer)
#   verify_folders          no marker
#
# A phase without its marker exits with code 5. A failed phase exits with code 3, a phase that
# reaches its stop line exits with code 8, and a launcher that refuses to start a GPU job while the
# GPU is busy exits with code 75 (76 for too little free GPU memory). Each phase appends one line
# (phase, device, start and end in UTC, seconds, status) to <data folder>/time_log.csv. Every Python
# step runs in a systemd scope with no swap and a memory cap, pinned to the slot's cores 20-25 with
# one BLAS thread, through `.venv/bin/python`, never `uv run`.
#
# Environment. Only the refit worker sets E00795_DATA_DIR (to <data folder>/a2_refits, so that the
# 100 extra A2 fits never write into experiment 795's folder); every other process runs with
# E00795_DATA_DIR, E00795_SMOKE, and E00796_DATA_DIR unset, and the Python code asserts that.
#
# Stop lines. The extra refits stop at 1.5 GPU-process-hours (warn at 1.0), counted from the
# `process worker` lines of a2_refits/time_log.csv. The calibrator phases stop at 7.0
# CPU-process-hours (warn at 6.0), counted from the `fit` and `build rows` lines of time_log.csv.
#
# --smoke deletes its two scratch folders first, then runs one epoch of one A2 refit on one farm and
# one seed, two epochs of every calibrator arm for the fold 2026-04 on one farm, predicting only the
# stopping rows of run month 2026-02 (inside that fold's stopping window; the fold's own test month
# is never read), the CPU projection, and the scoring of those validation rows; the numbers are not
# read. K is never touched. Outputs go to .claude/scratch/806-smoke and 806-refit-smoke.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
E="$ROOT/ml-experiments"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00743-solar-backtest-with-mean-preserving-spline-cloudiness:$E/00744-ens-half-hourly-interpolation-against-observed-weather:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00775-solar-effective-capacity-part-1:$E/00782-solar-seasonal-bias-calendar-input-and-monthly-refits:$E/00788-solar-autumn-bias-decomposition:$E/00791-solar-network-trained-on-cams-and-era5-autumn-bias:$E/00792-solar-network-extra-ens-weather-inputs:$E/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens:$E/00796-solar-a2-band-recalibration:$ROOT/studies/weather_downloads:$ROOT/studies/stage1_pilot:$HERE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"
unset E00795_SMOKE E00795_DATA_DIR E00796_DATA_DIR

SMOKE=0
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=1
    shift
fi
REAL_DIR="$DATA_PATH_INTERNAL/ml-experiments/00806-solar-a2-calibration-network"
EARLIER_795="$DATA_PATH_INTERNAL/ml-experiments/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens"
if [[ $SMOKE == 1 ]]; then
    export E00806_DATA_DIR="$ROOT/.claude/scratch/806-smoke"
    DATA_DIR="$E00806_DATA_DIR"
    REFIT_DIR="$ROOT/.claude/scratch/806-refit-smoke"
else
    unset E00806_DATA_DIR
    DATA_DIR="$REAL_DIR"
    REFIT_DIR="$REAL_DIR/a2_refits"
fi
MARKER_DIR="$REAL_DIR/review"
if [[ $SMOKE == 1 ]]; then
    # A smoke run starts from empty scratch folders, so no earlier output is reused or read.
    rm -rf "$DATA_DIR" "$REFIT_DIR"
fi
mkdir -p "$DATA_DIR/logs" "$MARKER_DIR" "$REFIT_DIR/inputs"
# The refit worker reads the real analysis inputs through a link and writes nothing there.
[[ -e "$REFIT_DIR/inputs/analysis_half_hours" ]] || ln -s "$EARLIER_795/inputs/analysis_half_hours" "$REFIT_DIR/inputs/analysis_half_hours"
FIT_CAP="${FIT_CAP:-12G}"
CAL_CAP="${CAL_CAP:-6G}"
SCORE_CAP="${SCORE_CAP:-12G}"
CAL_WORKERS="${CAL_WORKERS:-5}"
CAL_CORES=("20" "21" "22" "23" "24")
REFIT_CORE="${REFIT_CORE:-25}"
SCORE_CORES="${SCORE_CORES:-20-24}"
GPU_WARN_SECONDS="${GPU_WARN_SECONDS:-3600}"
GPU_STOP_SECONDS="${GPU_STOP_SECONDS:-5400}"
CPU_WARN_SECONDS="${CPU_WARN_SECONDS:-21600}"
CPU_STOP_SECONDS="${CPU_STOP_SECONDS:-25200}"
EXTRA_MONTHS=(2024-10-01 2024-11-01 2024-12-01 2025-01-01 2025-02-01 2025-03-01 2025-04-01 2025-05-01 2025-06-01 2025-07-01)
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
            echo "e00806_phases.sh: review marker $m is missing or stale; refusing to start $PHASE" >&2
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

gpu_free_or_exit() {  # exit 75 if another process uses the GPU, 76 if too little memory is free
    local busy free
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
    if [[ $busy -ge 2 ]]; then
        echo "GPU busy: $busy compute processes; $PHASE not started" >&2
        exit 75
    fi
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [[ "$free" -lt 12000 ]]; then
        echo "GPU has $free MiB free, under 12000; $PHASE not started" >&2
        exit 76
    fi
}

log_phase() {  # log_phase <phase> <device> <start epoch> <status>
    local end
    end=$(date +%s)
    if [[ ! -f "$DATA_DIR/time_log.csv" ]]; then
        echo "job,device,start_utc,end_utc,seconds,status,peak_rss_mib" >"$DATA_DIR/time_log.csv"
    fi
    echo "phase $1,$2,$(date -u -d "@$3" +%Y-%m-%dT%H:%M:%SZ),$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ),$((end - $3)),$4," \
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
        echo "e00806_phases.sh: phase $PHASE failed with code $rc" | tee -a "$DATA_DIR/run_log.txt" >&2
        if [[ $rc -eq 8 || $rc -eq 5 || $rc -eq 75 || $rc -eq 76 ]]; then exit "$rc"; fi
        exit 3
    fi
    log_phase "$PHASE" "$device" "$start" ok
}

gpu_seconds_spent() {  # the wall time of every refit worker process
    if [[ -f "$REFIT_DIR/time_log.csv" ]]; then
        awk -F, '$1 ~ /^process worker /{s += $5} END{printf "%d", s}' "$REFIT_DIR/time_log.csv"
    else
        echo 0
    fi
}

cpu_seconds_spent() {  # the build and fit seconds of every calibrator job
    if [[ -f "$DATA_DIR/time_log.csv" ]]; then
        awk -F, '$1 ~ /^(fit |build rows)/{s += $5} END{printf "%d", s}' "$DATA_DIR/time_log.csv"
    else
        echo 0
    fi
}

refit_a2() {  # refit_a2 <fit args...>: the one worker that sets E00795_DATA_DIR
    local spent budget
    spent=$(gpu_seconds_spent)
    if [[ $spent -ge $GPU_WARN_SECONDS ]]; then
        echo "WARNING: $spent s of refits logged, at or over the warn line of $GPU_WARN_SECONDS s; tell the manager" >&2
    fi
    budget=$((GPU_STOP_SECONDS - spent))
    if [[ $budget -le 0 ]]; then
        echo "refit budget: $spent s already logged, at or over $GPU_STOP_SECONDS s" >&2
        return 8
    fi
    gpu_free_or_exit
    E00795_DATA_DIR="$REFIT_DIR" scoped "$FIT_CAP" "$REFIT_CORE" "$PY" "$E/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/e00795_solar_fit.py" \
        --families A2 --worker 0 --workers 1 --budget-seconds "$budget" "$@"
}

fit_calibrators() {  # fit_calibrators <fit args...>: five CPU workers, stop line from the time log
    local spent k pids=() rc=0
    spent=$(cpu_seconds_spent)
    if [[ $spent -ge $CPU_STOP_SECONDS ]]; then
        echo "calibrator budget: $spent s already logged, at or over $CPU_STOP_SECONDS s" >&2
        return 8
    fi
    if [[ $spent -ge $CPU_WARN_SECONDS ]]; then
        echo "WARNING: $spent s of calibrator CPU logged, at or over the warn line of $CPU_WARN_SECONDS s; tell the manager" >&2
    fi
    for ((k = 0; k < CAL_WORKERS; k++)); do
        scoped "$CAL_CAP" "${CAL_CORES[$k]}" "$PY" "$HERE/e00806_fit.py" \
            --worker "$k" --workers "$CAL_WORKERS" "$@" &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || rc=$?
    done
    if [[ $(cpu_seconds_spent) -ge $CPU_STOP_SECONDS ]]; then
        echo "calibrator stop line reached after this phase" >&2
        return 8
    fi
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
    FOLD_MONTH=2026-04       # the fold whose calibrator trains; its test month is never read
    VALIDATION_MONTH=2026-02 # a run month wholly inside that fold's stopping window
    run_phase smoke_checks CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00806_checks.py" --part all-cheap
    run_phase smoke_refit GPU refit_a2 --refits 2025-07-01 --seeds 310 --epochs 1 --sites A --init-to 2025-07-31
    run_phase smoke_fit CPU fit_calibrators --months "$FOLD_MONTH" --validation-month "$VALIDATION_MONTH" --epochs 2 --sites A --from-month 2025-08
    run_phase smoke_projection CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00806_checks.py" --part projection
    run_phase smoke_look_ahead CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00806_checks.py" --part look-ahead --from-month 2025-08 --months "$FOLD_MONTH" --sites A
    run_phase smoke_score CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00806_score.py" --part dev --months "$VALIDATION_MONTH" --sites A --full
    exit 0
fi
if want checks_cheap; then
    PHASE=checks_cheap
    run_phase checks_cheap CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00806_checks.py" --part all-cheap
    run_phase fingerprints CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00806_checks.py" --part folders --mode write
fi
if want refits; then
    PHASE=refits
    need fixed_code_review smoke_review
    [[ -f "$REAL_DIR/earlier_experiment_fingerprints.json" ]] || { echo "run checks_cheap first (the fingerprints)" >&2; exit 5; }
    run_phase refits GPU refit_a2 --refits "${EXTRA_MONTHS[@]}"
    n=$(find "$EARLIER_795/fits/A2" -name '*.parquet' ! -name '*.stamp.json' | wc -l)
    [[ "$n" -eq 160 ]] || { echo "experiment 795's fits/A2 holds $n parquet files, expected 160" >&2; exit 3; }
fi
if want fit_cal; then
    PHASE=fit_cal
    need fixed_code_review
    run_phase fit_cal CPU fit_calibrators
fi
if want checks_data; then
    PHASE=checks_data
    need fixed_code_review
    run_phase checks_data CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00806_checks.py" --part look-ahead
fi
if want score_dev; then
    PHASE=score_dev
    need fixed_code_review
    run_phase folders_before_score_dev CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00806_checks.py" --part folders --mode verify
    run_phase score_dev CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00806_score.py" --part dev
fi
if want score_confirm; then
    PHASE=score_confirm
    need fixed_code_review
    run_phase folders_before_score_confirm CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00806_checks.py" --part folders --mode verify
    run_phase score_confirm CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00806_score.py" --part confirm
fi
if want verify_folders; then
    PHASE=verify_folders
    run_phase verify_folders CPU scoped "$SCORE_CAP" "$SCORE_CORES" "$PY" "$HERE/e00806_checks.py" --part folders --mode verify
fi
