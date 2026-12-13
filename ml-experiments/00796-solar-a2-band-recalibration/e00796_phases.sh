#!/usr/bin/env bash
# Run experiment 796's phases in order, each one only after the light-tier review verdict passes.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00796-*/e00796_phases.sh hash                  # print the code hash for the review
#   ml-experiments/00796-*/e00796_phases.sh [--smoke] [phase ...]
#
# The phases, in order: smoke, arms, checks, score_dev, charts, score_confirm, charts_k (the charts
# again with the November 2026 panel, after facts_confirm.json exists).
#
# Light tier (CPU only, no model is fitted, 0 GPU-process-hours): no markers. A phase on real rows
# needs review/light_tier_review.md to end in `PASS` and to hold the line `code_sha256: <hash>`
# with the current hash of this experiment's Python files (`hash` prints it); an edit after the
# PASS therefore refuses every phase (exit 5). score_confirm also refuses until the scorer finds
# facts_dev.json committed. A failed phase exits 3. Each phase appends one line to
# <data folder>/time_log.csv, and the launcher stops at 3 CPU-process-hours (warns at 2).
# Every Python step runs in a systemd scope (no swap, a memory cap) pinned to cores 20-25 with one
# BLAS thread, through `.venv/bin/python`, never `uv run`.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
E="$ROOT/ml-experiments"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00743-solar-backtest-with-mean-preserving-spline-cloudiness:$E/00744-ens-half-hourly-interpolation-against-observed-weather:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00775-solar-effective-capacity-part-1:$E/00782-solar-seasonal-bias-calendar-input-and-monthly-refits:$E/00788-solar-autumn-bias-decomposition:$E/00791-solar-network-trained-on-cams-and-era5-autumn-bias:$E/00792-solar-network-extra-ens-weather-inputs:$E/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens:$ROOT/studies/weather_downloads:$ROOT/studies/stage1_pilot:$HERE:$HERE/post"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=6
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"
unset E00795_SMOKE E00795_DATA_DIR
PY="$ROOT/.venv/bin/python"
REAL_DIR="$DATA_PATH_INTERNAL/ml-experiments/00796-solar-a2-band-recalibration"
REVIEW="$REAL_DIR/review/light_tier_review.md"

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
    export E00796_DATA_DIR="$ROOT/.claude/scratch/796-smoke"
    DATA_DIR="$E00796_DATA_DIR"
else
    unset E00796_DATA_DIR
    DATA_DIR="$REAL_DIR"
fi
mkdir -p "$DATA_DIR/logs"
SCORE_CAP="${SCORE_CAP:-16G}"
CORES="${CORES:-20-25}"
CPU_WARN_SECONDS="${CPU_WARN_SECONDS:-7200}"
CPU_STOP_SECONDS="${CPU_STOP_SECONDS:-10800}"

need_pass() {
    local last
    last="$(grep -v '^[[:space:]]*$' "$REVIEW" 2>/dev/null | tail -1 | tr -d '[:space:]*' || true)"
    if [[ "$last" != "PASS" ]] || ! grep -q "code_sha256: $(code_hash)" "$REVIEW"; then
        echo "e00796_phases.sh: light_tier_review.md is missing, not PASS, or stale; refusing $PHASE" >&2
        exit 5
    fi
}

cpu_seconds_so_far() {
    if [[ -f "$DATA_DIR/time_log.csv" ]]; then
        awk -F, 'NR>1 {s+=$5} END {print s+0}' "$DATA_DIR/time_log.csv"
    else
        echo 0
    fi
}

run_phase() {  # run_phase <phase> <command...>
    PHASE="$1"
    shift
    local used start status end
    used="$(cpu_seconds_so_far)"
    if [[ $used -ge $CPU_STOP_SECONDS ]]; then
        echo "stop line reached: $used CPU-seconds logged; refusing $PHASE" >&2
        exit 8
    fi
    if [[ $used -ge $CPU_WARN_SECONDS ]]; then
        echo "WARNING: $used CPU-seconds logged, over the warn line" >&2
    fi
    start=$(date +%s)
    status=0
    systemd-run --user --scope --quiet -p MemoryMax="$SCORE_CAP" -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c "$CORES" "$@" 2>&1 | tee -a "$DATA_DIR/logs/$PHASE.log" || status=${PIPESTATUS[0]}
    end=$(date +%s)
    if [[ ! -f "$DATA_DIR/time_log.csv" ]]; then
        echo "job,device,start_utc,end_utc,seconds,status" >"$DATA_DIR/time_log.csv"
    fi
    echo "$PHASE,CPU,$(date -u -d @"$start" +%FT%TZ),$(date -u -d @"$end" +%FT%TZ),$((end - start)),$status" >>"$DATA_DIR/time_log.csv"
    if [[ $status -ne 0 ]]; then
        echo "phase $PHASE failed with exit code $status" >&2
        exit "$status"
    fi
}

PHASES=("$@")
if [[ ${#PHASES[@]} -eq 0 ]]; then
    PHASES=(arms checks score_dev charts)
    if [[ $SMOKE == 1 ]]; then PHASES=(smoke); fi
fi
for PHASE in "${PHASES[@]}"; do
    need_pass
    case "$PHASE" in
        smoke)
            SITE="${SMOKE_SITE:-$("$PY" -c "from studies.pv_dataset import pv_sites; print(pv_sites()['site'][0])")}"
            run_phase smoke_arms "$PY" "$HERE/e00796_arms.py"
            run_phase smoke_checks "$PY" "$HERE/e00796_checks.py"
            run_phase smoke_score "$PY" "$HERE/e00796_score.py" --part dev --sites "$SITE" --months 2025-09
            ;;
        arms) run_phase arms "$PY" "$HERE/e00796_arms.py" ;;
        checks) run_phase checks "$PY" "$HERE/e00796_checks.py" ;;
        score_dev) run_phase score_dev "$PY" "$HERE/e00796_score.py" --part dev ;;
        charts) run_phase charts "$PY" "$HERE/post/e00796_charts.py" ;;
        charts_k) run_phase charts_k "$PY" "$HERE/post/e00796_charts.py" --with-k ;;
        score_confirm) run_phase score_confirm "$PY" "$HERE/e00796_score.py" --part confirm ;;
        *) echo "unknown phase $PHASE" >&2; exit 2 ;;
    esac
done
