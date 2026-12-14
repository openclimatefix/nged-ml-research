#!/usr/bin/env bash
# Run experiment 812's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00812-*/e00812_phases.sh [phase ...]
#
# Phases, in order: refit_gate, a2_release, a2_levels, calibrator_gate, calibrator_release,
# december_inputs, a2_levels_december, climatology, export, reference_check, gates, december_score.
#
# Review markers are JSON files <data folder>/review/<marker>.json written by
# ml-experiments/gate_record.py, each holding the SHA-256 of every `*.py` of this folder under the
# key `scripts`. Every real phase needs `fixed_code_review` and `smoke_review`; a missing or stale
# marker (any `*.py` edited since) exits with code 5. A phase that fails exits with code 3; 8
# (CPU or GPU stop line, 3.0 CPU-hours or 1.0 GPU-process-hours summed from time_log.csv), 5,
# 75 (3 or more GPU compute processes), and 76 (under 12000 MiB of GPU memory free) pass through.
# The A2 fits use the GPU, one process at a time, only when the GPU guard admits the job; inside
# the 10-seed a2_release phase, e00812_a2_release.py checks the GPU stop line again before each seed
# and exits with 8. CPU phases run pinned to cores 20-23 with one BLAS thread through
# `.venv/bin/python`, never `uv run`, each in a capped systemd scope.
# E00812_PHASES_DRY=1 prints every command and the marker check but runs nothing.
#
# Experiment 807's code is imported from a read-only checkout pinned to one commit
# (E00812_807_DIR, the checkout's root folder, which holds ml-experiments/), which `export`
# records as the research commit.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
E="$ROOT/ml-experiments"
PINNED_807="${E00812_807_DIR:?set E00812_807_DIR to the pinned checkout of experiment 807}"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00743-solar-backtest-with-mean-preserving-spline-cloudiness:$E/00744-ens-half-hourly-interpolation-against-observed-weather:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00775-solar-effective-capacity-part-1:$E/00782-solar-seasonal-bias-calendar-input-and-monthly-refits:$E/00785-solar-release-refit-2026-12:$E/00788-solar-autumn-bias-decomposition:$E/00791-solar-network-trained-on-cams-and-era5-autumn-bias:$E/00792-solar-network-extra-ens-weather-inputs:$E/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens:$E/00796-solar-a2-band-recalibration:$E/00808-solar-input-refresh-2026-12:$PINNED_807/ml-experiments/00807-solar-calibrator-coverage-loss:$ROOT/studies/weather_downloads:$ROOT/studies/stage1_pilot:$HERE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=4
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"
unset E00795_SMOKE E00795_DATA_DIR E00796_DATA_DIR E00792_SMOKE E00792_DATA_DIR E00812_DATA_DIR
PY="$ROOT/.venv/bin/python"
DRY="${E00812_PHASES_DRY:-0}"
DATA_DIR="$DATA_PATH_INTERNAL/ml-experiments/00812-solar-farm-nn-v1-bundle-2026-12"
MARKER_DIR="$DATA_DIR/review"
CORES="${CORES:-20-23}"
A2_CAP="${A2_CAP:-12G}"
CPU_CAP="${CPU_CAP:-6G}"
CPU_STOP_SECONDS="${CPU_STOP_SECONDS:-10800}"
GPU_STOP_SECONDS="${GPU_STOP_SECONDS:-3600}"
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
            echo "e00812_phases.sh: review marker $m is missing or stale; refusing to start $PHASE" >&2
            exit 5
        fi
    done
}

cpu_seconds_so_far() {
    if [[ -f "$DATA_DIR/time_log.csv" ]]; then
        awk -F, 'NR>1 && $2=="CPU" {s+=$5} END {printf "%d\n", s+0}' "$DATA_DIR/time_log.csv"
    else
        echo 0
    fi
}

gpu_seconds_so_far() {
    if [[ -f "$DATA_DIR/time_log.csv" ]]; then
        awk -F, 'NR>1 && $2=="GPU" {s+=$5} END {printf "%d\n", s+0}' "$DATA_DIR/time_log.csv"
    else
        echo 0
    fi
}

gpu_guard_or_exit() {  # exit 8 at the GPU stop line, 75 or 76 if the GPU cannot take one A2 worker
    local busy free
    if [[ $DRY == 1 ]]; then return 0; fi
    if [[ "$(gpu_seconds_so_far)" -ge $GPU_STOP_SECONDS ]]; then
        echo "GPU stop line reached; refusing $PHASE" >&2
        exit 8
    fi
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
    if [[ $((${E00812_GPU_PROCESS_LIMIT:-3} - busy)) -le 0 ]]; then
        echo "GPU busy: $busy compute processes; $PHASE not started" >&2
        exit 75
    fi
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [[ "$free" -lt 12000 ]]; then
        echo "GPU has $free MiB free, under 12000; $PHASE not started" >&2
        exit 76
    fi
}

run_phase() {  # run_phase <name> <cap> <command...>
    local name="$1" cap="$2" status=0
    shift 2
    PHASE="$name"
    echo "== phase $name: $*" | tee -a "$DATA_DIR/run_log.txt"
    need fixed_code_review smoke_review
    if [[ $DRY == 1 ]]; then return 0; fi
    if [[ "$(cpu_seconds_so_far)" -ge $CPU_STOP_SECONDS ]]; then
        echo "CPU stop line reached; refusing $name" >&2
        exit 8
    fi
    case "$name" in refit_gate | a2_release) gpu_guard_or_exit ;; esac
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
PHASE_NAMES=(gates refit_gate a2_release a2_levels calibrator_gate calibrator_release december_inputs a2_levels_december climatology export reference_check december_score)
for p in "${REQUESTED[@]}"; do
    [[ " ${PHASE_NAMES[*]} " == *" $p "* ]] || { echo "unknown phase $p" >&2; exit 2; }
done

want refit_gate && run_phase refit_gate "$A2_CAP" "$PY" "$HERE/e00812_a2_release.py" --gate
want a2_release && run_phase a2_release "$A2_CAP" "$PY" "$HERE/e00812_a2_release.py" --release
want a2_levels && run_phase a2_levels "$CPU_CAP" "$PY" "$HERE/e00812_a2_release.py" --levels
want calibrator_gate && run_phase calibrator_gate "$CPU_CAP" "$PY" "$HERE/e00812_calibrator_release.py" --gate
want calibrator_release && run_phase calibrator_release "$CPU_CAP" "$PY" "$HERE/e00812_calibrator_release.py"
want december_inputs && run_phase december_inputs "$CPU_CAP" "$PY" "$HERE/e00812_december_inputs.py"
want a2_levels_december && run_phase a2_levels_december "$CPU_CAP" "$PY" "$HERE/e00812_a2_release.py" --levels --december
want climatology && run_phase climatology "$CPU_CAP" "$PY" "$HERE/e00812_export_bundle.py" --climatology
want export && run_phase export "$CPU_CAP" "$PY" "$HERE/e00812_export_bundle.py"
want reference_check && run_phase reference_check "$CPU_CAP" "$PY" -I "$DATA_DIR/bundle/reference_check.py"
want gates && run_phase gates "$CPU_CAP" "$PY" "$HERE/e00812_gates.py"
want december_score && run_phase december_score "$CPU_CAP" "$PY" "$HERE/e00812_scores.py"
echo "e00812_phases.sh: done"
