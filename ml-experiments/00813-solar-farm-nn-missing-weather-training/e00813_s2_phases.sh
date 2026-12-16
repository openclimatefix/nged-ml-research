#!/usr/bin/env bash
# Run experiment 813's stage 2 (EXPLORATORY) phases in order, each only after its review markers.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00813-*/e00813_s2_phases.sh [phase ...]
#
# Phases, in order (`reproduce` comes first, so a moved experiment 812 stops the run early):
#   reproduce     experiment 812's December shares from its stored forecasts (CPU).
#   dec_fit       arm A and control C at the December refit 2026-12-01, 10 seeds each (GPU).
#   fallback_dec  the power climatology F of the refit 2026-12-01 (CPU).
#   cal           the 15 folds x 5 calibrator seeds, 6 workers on cores 8-13 (CPU).
#   cal_combine   the seed average of each fold (CPU).
#   cal_dec       the December fold, 5 calibrator seeds (CPU).
#   cal_dec_combine  the seed average of the December fold (CPU).
#   score         the 14 decisive months and the confirmatory month 2026-11 (CPU).
#   score_dec     the December check (CPU; runs the reproduction first).
#
# Every phase needs the three review markers `code_review`, `fixed_code_review`, and
# `smoke_review`, which `ml-experiments/gate_record.py` writes (it accepts only those names and
# refuses a data folder whose name differs from the code folder's). They live in
#   <DATA_PATH_INTERNAL>/ml-experiments/00813-stage2-markers/00813-solar-farm-nn-missing-weather-training/review/
# and each holds the SHA-256 of every `*.py` of this folder under the key `scripts`; a missing or
# stale marker exits with 5. The hash covers only `*.py`: this script and `STAGE2_DESIGN.md` are
# not covered, and are not edited after the review. A failed phase exits with 3; 8 is the GPU stop
# line (10 GPU-process-hours summed from time_log.csv; 3.33 hours had been logged at the code
# review), 75 is 3 or more GPU compute processes already running (counted before this job
# starts, so it excludes the job), 76 under 12000 MiB free.
# `reproduce` and `score_dec` need the pinned checkout of experiment 807 (commit
# cb90043ba8ba93d3efc36e5187969a513562ba9e) in $E00812_807_DIR, default <repo>/.claude/scratch/wt807;
# they exit 4 if it is missing or at another commit.
# E00813_PHASES_DRY=1 prints every command and the marker check but runs nothing.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
E="$ROOT/ml-experiments"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00743-solar-backtest-with-mean-preserving-spline-cloudiness:$E/00744-ens-half-hourly-interpolation-against-observed-weather:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00785-solar-release-refit-2026-12:$E/00791-solar-network-trained-on-cams-and-era5-autumn-bias:$E/00792-solar-network-extra-ens-weather-inputs:$E/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens:$E/00807-solar-calibrator-coverage-loss:$E/00808-solar-input-refresh-2026-12:$E/00812-solar-farm-nn-v1-bundle-2026-12:$ROOT/studies/weather_downloads:$ROOT/studies/stage1_pilot:$HERE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=4
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"
unset E00795_SMOKE E00795_DATA_DIR E00813_DATA_DIR
PY="$ROOT/.venv/bin/python"
DRY="${E00813_PHASES_DRY:-0}"
DATA_DIR="$DATA_PATH_INTERNAL/ml-experiments/00813-solar-farm-nn-missing-weather-training"
MARKER_DIR="$DATA_PATH_INTERNAL/ml-experiments/00813-stage2-markers/00813-solar-farm-nn-missing-weather-training/review"
E807_DIR="${E00812_807_DIR:-$ROOT/.claude/scratch/wt807}"
E807_COMMIT="cb90043ba8ba93d3efc36e5187969a513562ba9e"
export E00812_807_DIR="$E807_DIR"
FIT_CAP="${FIT_CAP:-12G}"
CPU_CAP="${CPU_CAP:-8G}"
WORKER_CAP="${WORKER_CAP:-4G}"
WORKER_CORES=(8 9 10 11 12 13)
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
            echo "e00813_s2_phases.sh: review marker $m is missing or stale; refusing to start $PHASE" >&2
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

run_phase() {  # run_phase <name> <cap> <gpu|cpu> <core list> <command...>
    local name="$1" cap="$2" kind="$3" cores="$4" status=0
    shift 4
    PHASE="$name"
    echo "== phase $name: $*" | tee -a "$DATA_DIR/run_log.txt"
    need code_review fixed_code_review smoke_review
    if [[ $DRY == 1 ]]; then return 0; fi
    if [[ $kind == gpu ]]; then gpu_guard_or_exit; fi
    systemd-run --user --scope --quiet -p MemoryMax="$cap" -p MemorySwapMax=0 \
        taskset -c "$cores" "$@" 2>&1 | tee -a "$DATA_DIR/logs/$name.log" || status=${PIPESTATUS[0]}
    if [[ $status -ne 0 ]]; then
        echo "phase $name failed with exit code $status" >&2
        exit "$status"
    fi
    mkdir -p "$DATA_DIR/phase_ok" && touch "$DATA_DIR/phase_ok/$name"
}

run_workers() {  # run_workers <name> <extra args...>: six single-core workers of e00813_s2_cal.py
    local name="$1" pids=() failed=0 i
    shift
    PHASE="$name"
    need code_review fixed_code_review smoke_review
    echo "== phase $name: 6 workers of e00813_s2_cal.py $*" | tee -a "$DATA_DIR/run_log.txt"
    if [[ $DRY == 1 ]]; then return 0; fi
    for i in 0 1 2 3 4 5; do
        systemd-run --user --scope --quiet -p MemoryMax="$WORKER_CAP" -p MemorySwapMax=0 \
            taskset -c "${WORKER_CORES[$i]}" "$PY" "$HERE/e00813_s2_cal.py" \
            --worker "$i" --workers 6 "$@" >> "$DATA_DIR/logs/$name.$i.log" 2>&1 &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if [[ $failed -ne 0 ]]; then
        echo "phase $name failed; see $DATA_DIR/logs/$name.*.log" >&2
        exit 3
    fi
    mkdir -p "$DATA_DIR/phase_ok" && touch "$DATA_DIR/phase_ok/$name"
}

need_807() {  # exit 4 unless the pinned checkout of experiment 807 exists at its pinned commit
    local commit
    commit=$(git -C "$E807_DIR" rev-parse HEAD 2>/dev/null || true)
    if [[ "$commit" != "$E807_COMMIT" ]]; then
        echo "e00813_s2_phases.sh: $E807_DIR is missing or not at $E807_COMMIT (found '${commit}');" >&2
        echo "  create it: git worktree add --detach $E807_DIR $E807_COMMIT" >&2
        exit 4
    fi
}

want() {
    [[ ${#REQUESTED[@]} -eq 0 ]] && return 0
    for p in "${REQUESTED[@]}"; do [[ "$p" == "$1" ]] && return 0; done
    return 1
}
REQUESTED=("$@")
PHASE_NAMES=(reproduce dec_fit fallback_dec cal cal_combine cal_dec cal_dec_combine score score_dec)
for p in "${REQUESTED[@]}"; do
    [[ " ${PHASE_NAMES[*]} " == *" $p "* ]] || { echo "unknown phase $p" >&2; exit 2; }
done

want reproduce && need_807
want reproduce && run_phase reproduce "$CPU_CAP" cpu 8-13 "$PY" "$HERE/e00813_s2_score.py" --reproduce-812
want dec_fit && run_phase dec_fit "$FIT_CAP" gpu 8-13 "$PY" "$HERE/e00813_dec_fit.py"
want fallback_dec && run_phase fallback_dec "$CPU_CAP" cpu 8-13 "$PY" "$HERE/e00813_fallback.py" --refits 2026-12-01
want cal && run_workers cal
want cal_combine && run_phase cal_combine "$CPU_CAP" cpu 8-13 "$PY" "$HERE/e00813_s2_cal.py" --combine
want cal_dec && run_workers cal_dec --december
want cal_dec_combine && run_phase cal_dec_combine "$CPU_CAP" cpu 8-13 "$PY" "$HERE/e00813_s2_cal.py" --combine --december
want score && run_phase score "$CPU_CAP" cpu 8-13 "$PY" "$HERE/e00813_s2_score.py"
want score_dec && need_807
want score_dec && run_phase score_dec "$CPU_CAP" cpu 8-13 "$PY" "$HERE/e00813_s2_score.py" --december
exit 0
