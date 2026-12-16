#!/usr/bin/env bash
# Run experiment 813's stage 1 phases in order, each one only after its review markers exist.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00813-*/e00813_phases.sh [phase ...]
#
# Phases, in order: gate, fallback, fits, score.
#   gate      control C through this experiment's loader at 2026-11-01, seed 310, against experiment
#             795's stored table (GPU, one fit).
#   fallback  the power climatology F of every refit (CPU).
#   fits      arms A, B, and C, every refit, seeds 310 to 314 (GPU, one process at a time).
#   score     the stage 1 judge (CPU).
#
# Review markers are JSON files <data folder>/review/<marker>.json written by
# ml-experiments/gate_record.py, each holding the SHA-256 of every `*.py` of this folder under the
# key `scripts`. Every phase needs `fixed_code_review` and `smoke_review`; a missing or stale marker
# (any `*.py` edited since) exits with code 5. A failed phase exits with code 3; 8 is the GPU stop
# line (10 GPU-process-hours, summed from time_log.csv), 75 is 3 or more GPU compute processes, and
# 76 is under 12000 MiB of GPU memory free. Runs use cores 8 to 13, one BLAS thread, `.venv/bin/python`
# (never `uv run`), and a capped systemd scope. E00813_PHASES_DRY=1 prints every command and the
# marker check but runs nothing.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
E="$ROOT/ml-experiments"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00743-solar-backtest-with-mean-preserving-spline-cloudiness:$E/00744-ens-half-hourly-interpolation-against-observed-weather:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00785-solar-release-refit-2026-12:$E/00791-solar-network-trained-on-cams-and-era5-autumn-bias:$E/00792-solar-network-extra-ens-weather-inputs:$E/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens:$ROOT/studies/weather_downloads:$ROOT/studies/stage1_pilot:$HERE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=4
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"
unset E00795_SMOKE E00795_DATA_DIR E00813_DATA_DIR
PY="$ROOT/.venv/bin/python"
DRY="${E00813_PHASES_DRY:-0}"
DATA_DIR="$DATA_PATH_INTERNAL/ml-experiments/00813-solar-farm-nn-missing-weather-training"
MARKER_DIR="$DATA_DIR/review"
CORES="${CORES:-8-13}"
FIT_CAP="${FIT_CAP:-14G}"
CPU_CAP="${CPU_CAP:-8G}"
GPU_STOP_SECONDS="${GPU_STOP_SECONDS:-36000}"
GPU_WARN_SECONDS="${GPU_WARN_SECONDS:-28800}"
mkdir -p "$DATA_DIR/logs"

need() {  # need <marker>...: exit 5 unless each marker's `scripts` equals this folder's file hashes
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
            echo "e00813_phases.sh: review marker $m is missing or stale; refusing to start $PHASE" >&2
            exit 5
        fi
    done
}

gpu_seconds_so_far() {
    if [[ -f "$DATA_DIR/time_log.csv" ]]; then
        awk -F, 'NR>1 && $2=="GPU" {s+=$5} END {printf "%d\n", s+0}' "$DATA_DIR/time_log.csv"
    else
        echo 0
    fi
}

gpu_guard_or_exit() {  # exit 8 at the GPU stop line, 75 or 76 if the GPU cannot take one process
    local busy free used
    if [[ $DRY == 1 ]]; then return 0; fi
    used=$(gpu_seconds_so_far)
    if [[ "$used" -ge $GPU_STOP_SECONDS ]]; then
        echo "GPU stop line reached ($used s); refusing $PHASE" >&2
        exit 8
    fi
    if [[ "$used" -ge $GPU_WARN_SECONDS ]]; then
        echo "GPU warn line reached ($used s of $GPU_STOP_SECONDS)" >&2
    fi
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
    if [[ $((${E00813_GPU_PROCESS_LIMIT:-3} - busy)) -le 0 ]]; then
        echo "GPU busy: $busy compute processes; $PHASE not started" >&2
        exit 75
    fi
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [[ "$free" -lt 12000 ]]; then
        echo "GPU has $free MiB free, under 12000; $PHASE not started" >&2
        exit 76
    fi
}

run_phase() {  # run_phase <name> <cap> <gpu|cpu> <command...>
    local name="$1" cap="$2" kind="$3" status=0
    shift 3
    PHASE="$name"
    echo "== phase $name: $*" | tee -a "$DATA_DIR/run_log.txt"
    need fixed_code_review smoke_review
    if [[ $DRY == 1 ]]; then return 0; fi
    if [[ $kind == gpu ]]; then gpu_guard_or_exit; fi
    systemd-run --user --scope --quiet -p MemoryMax="$cap" -p MemorySwapMax=0 \
        taskset -c "$CORES" "$@" 2>&1 | tee -a "$DATA_DIR/logs/$name.log" || status=${PIPESTATUS[0]}
    if [[ $status -ne 0 ]]; then
        echo "phase $name failed with exit code $status" >&2
        exit "$status"
    fi
    mkdir -p "$DATA_DIR/phase_ok" && touch "$DATA_DIR/phase_ok/$name"
}

want() {
    [[ ${#REQUESTED[@]} -eq 0 ]] && return 0
    for p in "${REQUESTED[@]}"; do [[ "$p" == "$1" ]] && return 0; done
    return 1
}
REQUESTED=("$@")
PHASE_NAMES=(gate fallback fits score)
for p in "${REQUESTED[@]}"; do
    [[ " ${PHASE_NAMES[*]} " == *" $p "* ]] || { echo "unknown phase $p" >&2; exit 2; }
done

want gate && run_phase gate "$FIT_CAP" gpu "$PY" "$HERE/e00813_fit.py" --gate
want fallback && run_phase fallback "$CPU_CAP" cpu "$PY" "$HERE/e00813_fallback.py"
want fits && run_phase fits "$FIT_CAP" gpu "$PY" "$HERE/e00813_fit.py" --arms A B C
want score && run_phase score "$CPU_CAP" cpu "$PY" "$HERE/e00813_score.py"
exit 0
