#!/usr/bin/env bash
# Run experiment 805's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00805-*/e00805_phases.sh [--smoke] [phase ...]
#
# The phases, in order: tree_before, unit_checks, smoke (own flag), extra_fits, reused_fit, checks,
# features, arms, score_dev, score_confirm. Marker files live in <data folder>/review/<name>.json:
#
#   tree_before, unit_checks   no marker (they read only files and run synthetic cases)
#   smoke                      code_review          (a fresh Opus review of the new code)
#   extra_fits, reused_fit     smoke_review and fixed_code_review
#   checks, features, arms     smoke_review and fixed_code_review
#   score_dev                  fixed_code_review
#   score_confirm              fixed_code_review, and facts_dev.json committed (checked by the scorer)
#
# A phase without its marker exits with code 5, a failed phase with code 3, a fit process that hits
# its time budget with code 8, and a launcher that finds the GPU busy with code 75 (76 for too
# little free GPU memory). After every phase that reads the protected folders (experiments 795 and
# 796) the script hashes every file in them again and fails when any file changed, was added, or
# was removed. Each phase appends one line to <data folder>/time_log.csv. Every Python step runs in a
# systemd scope with no swap and a memory cap, on cores 8 to 13, with `.venv/bin/python`.
#
# --smoke runs one fold (2026-01) on scratch folders with 60 combiner steps and one seed, then
# checks and scoring on that fold only; the smoke numbers are not read.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
E="$ROOT/ml-experiments"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00743-solar-backtest-with-mean-preserving-spline-cloudiness:$E/00744-ens-half-hourly-interpolation-against-observed-weather:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00775-solar-effective-capacity-part-1:$E/00782-solar-seasonal-bias-calendar-input-and-monthly-refits:$E/00788-solar-autumn-bias-decomposition:$E/00791-solar-network-trained-on-cams-and-era5-autumn-bias:$E/00792-solar-network-extra-ens-weather-inputs:$E/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens:$E/00796-solar-a2-band-recalibration:$ROOT/studies/weather_downloads:$ROOT/studies/stage1_pilot:$HERE"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}" MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 POLARS_MAX_THREADS=6
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"

SMOKE=0
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=1
    shift
fi
REAL_DIR="$DATA_PATH_INTERNAL/ml-experiments/00805-solar-learned-28-day-correction"
REAL_795="$DATA_PATH_INTERNAL/ml-experiments/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens"
if [[ $SMOKE == 1 ]]; then
    export E00805_DATA_DIR="$ROOT/.claude/scratch/805-smoke"
    DATA_DIR="$E00805_DATA_DIR"
else
    unset E00805_DATA_DIR
    DATA_DIR="$REAL_DIR"
fi
MARKER_DIR="$REAL_DIR/review"
mkdir -p "$DATA_DIR/logs" "$MARKER_DIR"
FIT_CAP="${FIT_CAP:-12G}"
SCORE_CAP="${SCORE_CAP:-12G}"
CORES="${CORES:-8-13}"
FIT_STOP_SECONDS="${FIT_STOP_SECONDS:-5400}"   # the plan's stop line of 1.5 GPU-process-hours
FIT_WARN_SECONDS="${FIT_WARN_SECONDS:-3600}"   # the warn line of 1 GPU-process-hour
CPU_STOP_SECONDS="${CPU_STOP_SECONDS:-57600}"  # the stop line of 16 CPU-process-hours
BUDGET_SECONDS=86400  # set by run_phase before each phase
PY="$ROOT/.venv/bin/python"
SCRATCH_FIT="$ROOT/.claude/scratch/805-reused-fit"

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
            echo "e00805_phases.sh: review marker $m is missing or stale; refusing to start $PHASE" >&2
            exit 5
        fi
    done
}

scoped() {  # scoped <cap> <command...>: run in a capped systemd scope on the slot's cores
    local cap="$1"
    shift
    systemd-run --user --scope --quiet -p MemoryMax="$cap" -p MemorySwapMax=0 -p OOMPolicy=continue \
        timeout --signal=TERM "${BUDGET_SECONDS:-86400}" taskset -c "$CORES" "$@"
}

gpu_free_or_exit() {  # exit 75 or 76 unless no other compute process runs and 12 GB are free
    local busy free
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
    if [[ $busy -ge 3 ]]; then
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
        echo "job,device,start_utc,end_utc,seconds,status" >"$DATA_DIR/time_log.csv"
    fi
    echo "phase $1,$2,$(date -u -d "@$3" +%Y-%m-%dT%H:%M:%SZ),$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ),$((end - $3)),$4" \
        >>"$DATA_DIR/time_log.csv"
}

hours_spent() {  # hours_spent <device>: summed seconds of every logged phase of one device, failed ones too
    if [[ -f "$DATA_DIR/time_log.csv" ]]; then
        awk -F, -v d="$1" '$2 == d {s += $5} END {printf "%d", s}' "$DATA_DIR/time_log.csv"
    else
        echo 0
    fi
}

budget_left() {  # budget_left <device>: seconds left before the device's stop line (at least 60)
    local spent stop left
    spent=$(hours_spent "$1")
    if [[ "$1" == GPU ]]; then stop=$FIT_STOP_SECONDS; else stop=$CPU_STOP_SECONDS; fi
    left=$((stop - spent))
    echo $((left > 60 ? left : 60))
}

run_phase() {  # run_phase <phase> <device> <command...>
    PHASE="$1"
    local device="$2"
    shift 2
    local spent
    spent=$(hours_spent "$device")
    if [[ "$device" == GPU && $spent -ge $FIT_WARN_SECONDS ]]; then
        echo "WARNING: $spent s of GPU phases logged, at or over the warn line; tell the manager" >&2
    fi
    if [[ "$device" == GPU && $spent -ge $FIT_STOP_SECONDS ]] || [[ "$device" == CPU && $spent -ge $CPU_STOP_SECONDS ]]; then
        echo "stop line reached: $spent s of $device phases logged" >&2
        exit 8
    fi
    local start
    start=$(date +%s)
    echo "== phase $PHASE: $(date -u +%H:%M:%SZ)" | tee -a "$DATA_DIR/run_log.txt"
    local rc=0
    # A phase never runs past its device's stop line: `scoped` wraps the command in `timeout`
    # with the seconds left (exit code 124 becomes 8).
    BUDGET_SECONDS=$(budget_left "$device")
    "$@" 2>&1 | tee -a "$DATA_DIR/logs/$PHASE.log" || rc=${PIPESTATUS[0]}
    if [[ $rc -eq 124 ]]; then rc=8; fi
    if [[ $rc -ne 0 ]]; then
        log_phase "$PHASE" "$device" "$start" "failed($rc)"
        echo "e00805_phases.sh: phase $PHASE failed with code $rc" | tee -a "$DATA_DIR/run_log.txt" >&2
        if [[ $rc -eq 8 || $rc -eq 5 || $rc -eq 75 || $rc -eq 76 ]]; then exit "$rc"; fi
        exit 3
    fi
    log_phase "$PHASE" "$device" "$start" ok
}

guard_tree() {  # fail unless every file of experiments 795 and 796 is unchanged since tree_before
    run_phase "tree_after_$PHASE" CPU scoped 4G "$PY" "$HERE/e00805_checks.py" --check tree_after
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
    run_phase tree_before CPU scoped 4G "$PY" "$HERE/e00805_checks.py" --check tree_before
    # A one-epoch fit of experiment 795's code writes into this experiment's scratch folder only.
    mkdir -p "$DATA_DIR/e0_extra/inputs"
    [[ -e "$DATA_DIR/e0_extra/inputs/analysis_half_hours" ]] \
        || ln -s "$REAL_795/inputs/analysis_half_hours" "$DATA_DIR/e0_extra/inputs/analysis_half_hours"
    gpu_free_or_exit
    run_phase smoke_extra_fit GPU \
        scoped "$FIT_CAP" env E00795_DATA_DIR="$DATA_DIR/e0_extra" E00795_SMOKE=1 "$PY" "$E/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/e00795_solar_fit.py" \
        --families E0 --seeds 310 --refits 2025-07-01 --epochs 1 --sites A --init-to 2025-08-31 \
        --budget-seconds "$(budget_left GPU)"
    run_phase smoke_unit CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00805_checks.py" --check signs all_zero windows train_mask
    run_phase smoke_features CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00805_arms.py" --part features
    run_phase smoke_arms CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00805_arms.py" --part arms
    run_phase smoke_checks CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00805_checks.py" --check look_ahead brute_force train_mask window_difference
    run_phase smoke_score CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00805_score.py" --part dev
    guard_tree
    exit 0
fi
if want tree_before; then
    PHASE=tree_before
    run_phase tree_before CPU scoped 4G "$PY" "$HERE/e00805_checks.py" --check tree_before
fi
if want unit_checks; then
    PHASE=unit_checks
    run_phase unit_checks CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00805_checks.py" --check signs all_zero windows train_mask
fi
if want extra_fits; then
    PHASE=extra_fits
    need smoke_review fixed_code_review
    gpu_free_or_exit
    mkdir -p "$REAL_DIR/e0_extra/inputs"
    [[ -e "$REAL_DIR/e0_extra/inputs/analysis_half_hours" ]] \
        || ln -s "$REAL_795/inputs/analysis_half_hours" "$REAL_DIR/e0_extra/inputs/analysis_half_hours"
    refits=(2024-12-01 2025-01-01 2025-02-01 2025-03-01 2025-04-01 2025-05-01 2025-06-01 2025-07-01)
    run_phase extra_fits GPU \
        scoped "$FIT_CAP" env E00795_DATA_DIR="$REAL_DIR/e0_extra" "$PY" "$E/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/e00795_solar_fit.py" \
        --families E0 --budget-seconds "$(budget_left GPU)" --refits "${refits[@]}"
    guard_tree
fi
if want reused_fit; then
    PHASE=reused_fit
    need smoke_review fixed_code_review
    gpu_free_or_exit
    mkdir -p "$SCRATCH_FIT/inputs"
    [[ -e "$SCRATCH_FIT/inputs/analysis_half_hours" ]] \
        || ln -s "$REAL_795/inputs/analysis_half_hours" "$SCRATCH_FIT/inputs/analysis_half_hours"
    run_phase reused_fit_job GPU \
        scoped "$FIT_CAP" env E00795_DATA_DIR="$SCRATCH_FIT" "$PY" "$E/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens/e00795_solar_fit.py" \
        --families E0 --seeds 310 --budget-seconds "$(budget_left GPU)" --refits 2025-08-01
    run_phase reused_fit_check CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00805_checks.py" --check reused_fit --scratch "$SCRATCH_FIT"
    guard_tree
fi
if want checks; then
    PHASE=checks
    need smoke_review fixed_code_review
    run_phase checks CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00805_checks.py" --check observed_counts known_answer_e0b
    guard_tree
fi
if want features; then
    PHASE=features
    need smoke_review fixed_code_review
    run_phase features CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00805_arms.py" --part features
    run_phase feature_checks CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00805_checks.py" --check look_ahead brute_force window_difference
    guard_tree
fi
if want arms; then
    PHASE=arms
    need smoke_review fixed_code_review
    run_phase arms CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00805_arms.py" --part arms
    guard_tree
fi
if want score_dev; then
    PHASE=score_dev
    need fixed_code_review
    run_phase score_dev CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00805_score.py" --part dev
    guard_tree
fi
if want score_confirm; then
    PHASE=score_confirm
    need fixed_code_review
    run_phase score_confirm CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00805_score.py" --part confirm
    guard_tree
fi
