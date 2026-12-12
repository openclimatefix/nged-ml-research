#!/usr/bin/env bash
# Run experiment 792's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00792-*/e00792_phases.sh [--smoke] [phase ...]
#
# The phases, in order: inputs, checks, smoke, fits, score_dev, score_confirm. Marker files live in
# <data folder>/review/<name>.json:
#
#   inputs, checks   no marker (CPU only; writes only to this experiment's folder)
#   smoke            code_review
#   fits             smoke_review and fixed_code_review
#   score_dev        fixed_code_review
#   score_confirm    fixed_code_review, and scores/facts_dev.json (the development report committed)
#
# A phase without its marker exits with code 5. A failed phase exits with code 3, a fit process that
# hits its time budget exits with code 8, and a launcher that refuses to start a GPU job while the
# GPU is busy exits with code 75 (and 76 for too little free GPU memory), none of which equals
# another. Each phase appends one line (phase, device, start and end in UTC, seconds, status) to
# <data folder>/time_log.csv. Every Python step runs in a systemd scope with no swap and a memory
# cap, pinned to the slot's cores with one BLAS thread, through `.venv/bin/python`.
#
# GPU_SHARE_OK=1 lets a job start while other jobs use the GPU (the manager's grant for two
# processes at once); the free-memory check stays on.
#
# Settings: CORES (default 16-23), FIT_CAP (default 16G), SCORE_CAP (default 16G), FIT_STOP_SECONDS
# (default 21600, the plan's stop line of 6 GPU-process-hours, counted from the fit lines already
# in the time log).
#
# --smoke runs smoke (a one-epoch fit of every arm on one farm and one seed, on the refits
# 2026-03-01 and 2026-04-01, then scoring on those origin months), with E00792_SMOKE=1 and the data
# folder .claude/scratch/792-smoke; it reads validation-period rows only.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
E="$ROOT/ml-experiments"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00743-solar-backtest-with-mean-preserving-spline-cloudiness:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00775-solar-effective-capacity-part-1:$E/00782-solar-seasonal-bias-calendar-input-and-monthly-refits:$E/00788-solar-autumn-bias-decomposition:$HERE"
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
REAL_DIR="$DATA_PATH_INTERNAL/ml-experiments/00792-solar-network-extra-ens-weather-inputs"
if [[ $SMOKE == 1 ]]; then
    export E00792_SMOKE=1 E00792_DATA_DIR="$ROOT/.claude/scratch/792-smoke"
    DATA_DIR="$E00792_DATA_DIR"
    # The smoke test reads the real input tables through a link, and writes nothing there.
    mkdir -p "$DATA_DIR"
    [[ -e "$DATA_DIR/inputs" ]] || ln -s "$REAL_DIR/inputs" "$DATA_DIR/inputs"
else
    unset E00792_SMOKE E00792_DATA_DIR
    DATA_DIR="$REAL_DIR"
fi
MARKER_DIR="$REAL_DIR/review"
mkdir -p "$DATA_DIR/logs" "$MARKER_DIR"
CORES="${CORES:-16-23}"
FIT_CAP="${FIT_CAP:-16G}"
SCORE_CAP="${SCORE_CAP:-16G}"
FIT_STOP_SECONDS="${FIT_STOP_SECONDS:-21600}"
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
            echo "e00792_phases.sh: review marker $m is missing or stale; refusing to start $PHASE" >&2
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

gpu_free_or_exit() {  # exit 75 when another process uses the GPU, 76 when it has under 8 GB free
    local busy free
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
    if [[ "$busy" -gt 0 && "${GPU_SHARE_OK:-0}" != 1 ]]; then
        echo "GPU busy: $busy compute process(es); $PHASE not started" >&2
        exit 75
    fi
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [[ "$free" -lt 8000 ]]; then
        echo "GPU has $free MiB free, under 8000; $PHASE not started" >&2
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
        echo "e00792_phases.sh: phase $PHASE failed with code $rc" | tee -a "$DATA_DIR/run_log.txt" >&2
        if [[ $rc -eq 8 || $rc -eq 5 || $rc -eq 75 || $rc -eq 76 ]]; then exit "$rc"; fi
        exit 3
    fi
    log_phase "$PHASE" "$device" "$start" ok
}

fit_all() {  # one fit process, with the stop line counted from the fit lines already logged
    local spent=0 budget
    if [[ -f "$DATA_DIR/time_log.csv" ]]; then
        spent=$(awk -F, '$1 ~ /^fit /{s += $5} END{printf "%d", s}' "$DATA_DIR/time_log.csv")
    fi
    budget=$((FIT_STOP_SECONDS - spent))
    if [[ $budget -le 0 ]]; then
        echo "fit budget: $spent s of fits already logged, at or over $FIT_STOP_SECONDS s" >&2
        return 8
    fi
    gpu_free_or_exit
    scoped "$FIT_CAP" "$PY" "$HERE/e00792_solar_fit.py" --budget-seconds "$budget" "$@"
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
    run_phase smoke_checks CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00792_checks.py"
    run_phase smoke_fit GPU fit_all --refits 2026-03-01 2026-04-01 --epochs 1 --sites A
    run_phase smoke_score CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00792_score.py" --part dev --sites A
    exit 0
fi
if want inputs; then
    PHASE=inputs
    run_phase inputs CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00792_inputs.py"
fi
if want checks; then
    PHASE=checks
    run_phase checks CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00792_checks.py"
fi
if want fits; then
    PHASE=fits
    need fixed_code_review smoke_review
    run_phase fits GPU fit_all
fi
if want score_dev; then
    PHASE=score_dev
    need fixed_code_review
    run_phase score_dev CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00792_score.py" --part dev
fi
if want score_confirm; then
    PHASE=score_confirm
    need fixed_code_review
    run_phase score_confirm CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00792_score.py" --part confirm
fi
