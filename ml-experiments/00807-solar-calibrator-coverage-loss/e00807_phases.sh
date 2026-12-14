#!/usr/bin/env bash
# Run experiment 807's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00807-*/e00807_phases.sh hash              # print the code hash for the reviews
#   ml-experiments/00807-*/e00807_phases.sh [--smoke] [phase ...]
#
# Phases, in order: checks_cheap, a2_predict, smoke, fit_cmed, select_fit, select, fit_deciding,
# trail, step1, low_sun, checks_data, score_dev, score_confirm, verify_folders.
#
# Review markers are text files in <data folder>/review/. Each must end in the line `PASS`. The
# files `fixed_code_review` and `smoke_review` must also hold `code_sha256: <hash>` with the current
# hash of this folder's Python files (`hash` prints it), so an edit after a review refuses the
# phases (exit 5). `smoke` needs `code_review`. Every other phase except checks_cheap needs
# `fixed_code_review`; the phases on real data after the smoke test also need `smoke_review`.
# CPU only. The launcher stops at 5.0 CPU-process-hours logged in time_log.csv (exit 8) and warns at
# 4.0. A phase that fails exits with its own code, and 75 and 76 (the GPU guard) pass through.
# Every Python step runs in a systemd scope (no swap, a memory cap) pinned to cores 20-25 with one
# BLAS thread, through `.venv/bin/python`, never `uv run`.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
E="$ROOT/ml-experiments"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00743-solar-backtest-with-mean-preserving-spline-cloudiness:$E/00744-ens-half-hourly-interpolation-against-observed-weather:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00775-solar-effective-capacity-part-1:$E/00782-solar-seasonal-bias-calendar-input-and-monthly-refits:$E/00788-solar-autumn-bias-decomposition:$E/00791-solar-network-trained-on-cams-and-era5-autumn-bias:$E/00792-solar-network-extra-ens-weather-inputs:$E/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens:$E/00796-solar-a2-band-recalibration:$ROOT/studies/weather_downloads:$ROOT/studies/stage1_pilot:$HERE"
[ -n "${E00807_DATA_DIR:-}" ] || export E00807_REAL_RUN=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=6
export CUDA_VISIBLE_DEVICES=""
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"
unset E00795_SMOKE E00795_DATA_DIR E00796_DATA_DIR E00792_SMOKE E00792_DATA_DIR
PY="$ROOT/.venv/bin/python"
REAL_DIR="$DATA_PATH_INTERNAL/ml-experiments/00807-solar-calibrator-coverage-loss"
REVIEW_DIR="$REAL_DIR/review"

code_hash() {
    (cd "$HERE" && find . -name '*.py' | LC_ALL=C sort | while read -r f; do echo "$f"; cat "$f"; done | sha256sum | cut -d' ' -f1)
}

if [[ "${1:-}" == "hash" ]]; then
    code_hash
    exit 0
fi

SMOKE=0
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=1
    shift
fi
if [[ $SMOKE == 1 ]]; then
    export E00807_DATA_DIR="$ROOT/.claude/scratch/807-smoke"
    DATA_DIR="$E00807_DATA_DIR"
else
    unset E00807_DATA_DIR
    DATA_DIR="$REAL_DIR"
fi
mkdir -p "$DATA_DIR/logs"
CAP="${CAP:-40G}"
CORES="${CORES:-20-25}"
WORKERS="${WORKERS:-6}"
CPU_WARN_SECONDS="${CPU_WARN_SECONDS:-14400}"
CPU_STOP_SECONDS="${CPU_STOP_SECONDS:-18000}"

need() {  # need <marker> [hashed]
    local file="$REVIEW_DIR/$1" last
    last="$(grep -v '^[[:space:]]*$' "$file" 2>/dev/null | tail -1 | tr -d '[:space:]*' || true)"
    if [[ "$last" != "PASS" ]]; then
        echo "e00807_phases.sh: marker $1 is missing or does not end in PASS; refusing $PHASE" >&2
        exit 5
    fi
    if [[ "${2:-}" == "hashed" ]] && ! grep -q "code_sha256: $(code_hash)" "$file"; then
        echo "e00807_phases.sh: marker $1 is stale (code changed); refusing $PHASE" >&2
        exit 5
    fi
}

cpu_seconds_so_far() {
    if [[ -f "$DATA_DIR/time_log.csv" ]]; then
        awk -F, 'NR>1 && $6=="ok" {s+=$5} END {printf "%d\n", s+0}' "$DATA_DIR/time_log.csv"
    else
        echo 0
    fi
}

run_phase() {  # run_phase <name> <command...>; the Python steps append their own time-log lines
    local name="$1" used status=0
    shift
    used="$(cpu_seconds_so_far)"
    if [[ $used -ge $CPU_STOP_SECONDS ]]; then
        echo "stop line reached: $used CPU-seconds logged; refusing $name" >&2
        exit 8
    fi
    if [[ $used -ge $CPU_WARN_SECONDS ]]; then
        echo "WARNING: $used CPU-seconds logged, over the warn line" >&2
    fi
    systemd-run --user --scope --quiet -p MemoryMax="$CAP" -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c "$CORES" "$@" 2>&1 | tee -a "$DATA_DIR/logs/$name.log" || status=${PIPESTATUS[0]}
    if [[ $status -ne 0 ]]; then
        echo "phase $name failed with exit code $status" >&2
        exit "$status"
    fi
}

run_workers() {  # run_workers <name> <script> <args...>: WORKERS parallel workers in one scope
    local name="$1" script="$2" status=0
    shift 2
    local used
    used="$(cpu_seconds_so_far)"
    if [[ $used -ge $CPU_STOP_SECONDS ]]; then
        echo "stop line reached: $used CPU-seconds logged; refusing $name" >&2
        exit 8
    fi
    if [[ $used -ge $CPU_WARN_SECONDS ]]; then
        echo "WARNING: $used CPU-seconds logged, over the warn line" >&2
    fi
    local pids=() w
    for ((w = 0; w < WORKERS; w++)); do
        systemd-run --user --scope --quiet -p MemoryMax="$CAP" -p MemorySwapMax=0 -p OOMPolicy=continue \
            taskset -c "$CORES" "$PY" "$script" --worker "$w" --workers "$WORKERS" "$@" \
            >>"$DATA_DIR/logs/$name.worker$w.log" 2>&1 &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || status=$?
    done
    if [[ $status -ne 0 ]]; then
        echo "phase $name failed with exit code $status (see $DATA_DIR/logs)" >&2
        exit "$status"
    fi
}

PHASES=("$@")
if [[ ${#PHASES[@]} -eq 0 ]]; then
    PHASES=(checks_cheap)
    if [[ $SMOKE == 1 ]]; then PHASES=(smoke); fi
fi
for PHASE in "${PHASES[@]}"; do
    case "$PHASE" in
        checks_cheap)
            run_phase checks_cheap "$PY" "$HERE/e00807_checks.py" --part all-cheap
            ;;
        smoke)
            need code_review
            SITE="${SMOKE_SITE:-$("$PY" -c "from studies.pv_dataset import pv_sites; print(pv_sites()['site'][0])")}"
            run_phase smoke_a2 "$PY" "$HERE/e00807_a2_predict.py" --refits 2025-09-01 --sites "$SITE"
            run_phase smoke_fit "$PY" "$HERE/e00807_fit.py" --arms Cmed Vcov --months 2025-09 \
                --sites "$SITE" --epochs 1 --from-month 2025-08
            run_phase smoke_score "$PY" "$HERE/e00807_score.py" --part dev --sites "$SITE" --months 2025-09
            ;;
        a2_predict)
            need fixed_code_review hashed
            run_workers a2_predict "$HERE/e00807_a2_predict.py"
            ;;
        fit_cmed)
            need fixed_code_review hashed; need smoke_review hashed
            run_workers fit_cmed "$HERE/e00807_fit.py" --arms Cmed
            ;;
        select_fit)
            need fixed_code_review hashed; need smoke_review hashed
            run_workers select_fit "$HERE/e00807_fit.py" --arms SelF1a SelF1b SelF2 SelF3 SelF4
            ;;
        select)
            need fixed_code_review hashed; need smoke_review hashed
            run_phase select "$PY" "$HERE/e00807_score.py" --part select
            ;;
        fit_deciding)
            need fixed_code_review hashed; need smoke_review hashed
            run_workers fit_deciding "$HERE/e00807_fit.py"
            ;;
        trail)
            need fixed_code_review hashed; need smoke_review hashed
            run_phase trail "$PY" "$HERE/e00807_score.py" --part trail
            ;;
        step1)
            need fixed_code_review hashed; need smoke_review hashed
            run_phase step1 "$PY" "$HERE/e00807_score.py" --part step1
            ;;
        low_sun)
            need fixed_code_review hashed; need smoke_review hashed
            run_phase low_sun "$PY" "$HERE/e00807_score.py" --part low-sun
            ;;
        checks_data)
            need fixed_code_review hashed; need smoke_review hashed
            for part in a2 look-ahead low-sun-filter projection; do
                run_phase "checks_$part" "$PY" "$HERE/e00807_checks.py" --part "$part"
            done
            ;;
        score_dev)
            need fixed_code_review hashed; need smoke_review hashed
            run_phase score_dev "$PY" "$HERE/e00807_score.py" --part dev
            ;;
        score_confirm)
            need fixed_code_review hashed; need smoke_review hashed
            run_phase score_confirm "$PY" "$HERE/e00807_score.py" --part confirm
            ;;
        verify_folders)
            need fixed_code_review hashed
            run_phase verify_folders "$PY" "$HERE/e00807_checks.py" --part folders --mode verify
            ;;
        *) echo "unknown phase $PHASE" >&2; exit 2 ;;
    esac
done
