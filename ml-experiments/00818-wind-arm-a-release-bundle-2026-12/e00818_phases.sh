#!/usr/bin/env bash
# Run experiment 818's phases in order, each one only after its review markers exist.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00818-*/e00818_phases.sh [phase ...]
#
# Phases, in order: seed_shift, dev_fit, choose_k, amend_k, release, forecast, report, export.
# `dev_fit` and `release` use the GPU and run two processes at once. `release` runs experiment
# 814's own fit driver
# (`--phase release --arm A`) with its data folder redirected to this experiment's `release/`.
#
# Review markers are JSON files <data folder>/review/<marker>.json written by
# ml-experiments/gate_record.py, each holding the SHA-256 of every `*.py` of this folder under the
# key `scripts`. Every phase needs `code_review`, `fixed_code_review`, and `smoke_review`; a missing
# or stale marker (any `*.py` edited since) exits with code 5.
#
# The GPU ledger is <data folder>/time_log.csv: every job's device, start, end, seconds, and exit
# status, failed jobs and the smoke test included. The warn line is 2.5 and the stop line 3.0
# GPU-process-hours of its GPU rows; each GPU process gets a budget of its share of the remaining
# seconds and exits with 8 when it is spent. The GPU guard exits with 75 when the busy GPU compute
# processes plus the ones the phase starts (1 or 2) would exceed 3. Jobs run on cores 8-13 with
# one BLAS thread through `.venv/bin/python`, never `uv run`, in a scope capped at MemoryMax=16G
# (experiment 814's cap).
# E00818_PHASES_DRY=1 prints every command and the marker check but runs nothing.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
E="$ROOT/ml-experiments"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00785-solar-release-refit-2026-12:$E/00811-wind-v1-bundle-refit-2026-12:$E/00814-wind-network-with-missing-weather:$HERE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"
unset E00818_DATA_DIR E00814_DATA_DIR
PY="$ROOT/.venv/bin/python"
DRY="${E00818_PHASES_DRY:-0}"
DATA_DIR="$DATA_PATH_INTERNAL/ml-experiments/00818-wind-arm-a-release-bundle-2026-12"
MARKER_DIR="$DATA_DIR/review"
CORES="${CORES:-8-13}"
CAP="${CAP:-16G}"
STOP_SECONDS="${GPU_STOP_SECONDS:-10800}"
WARN_SECONDS="${GPU_WARN_SECONDS:-9000}"
mkdir -p "$DATA_DIR/logs"

need() {  # exit 5 unless each marker's `scripts` equals this folder's file hashes
    for m in code_review fixed_code_review smoke_review; do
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
            echo "e00818_phases.sh: review marker $m is missing or stale; refusing to start $PHASE" >&2
            exit 5
        fi
    done
}

gpu_seconds_so_far() {  # the ledger: seconds of every GPU row of time_log.csv, failures included
    "$PY" - "$DATA_DIR/time_log.csv" <<'PYEOF'
import csv, sys
from pathlib import Path
path = Path(sys.argv[1])
total = 0.0
if path.exists():
    for row in csv.DictReader(path.open()):
        if row["device"] == "GPU":
            total += float(row["seconds"])
print(int(total))
PYEOF
}

gpu_guard_or_exit() {  # exit 8 at the stop line, 75 when busy plus the processes started would exceed 3
    local busy sofar smi
    if [[ $DRY == 1 ]]; then return 0; fi
    sofar=$(gpu_seconds_so_far)
    if [[ "$sofar" -ge $WARN_SECONDS ]]; then
        echo "WARNING: $sofar GPU-process seconds used; the warn line is $WARN_SECONDS" >&2
    fi
    if [[ "$sofar" -ge $STOP_SECONDS ]]; then
        echo "GPU stop line reached ($sofar s); refusing $PHASE" >&2
        exit 8
    fi
    smi=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || {
        echo "nvidia-smi failed" >&2; exit 75; }
    busy=$(grep -c . <<<"$smi" || true)
    if [[ $((busy + ${1:-1})) -gt 3 ]]; then
        echo "GPU busy: $busy compute processes and $PHASE needs ${1:-1}; not started" >&2
        exit 75
    fi
}

log_time() {  # log_time <job> <device> <start> <seconds> <status>
    local f="$DATA_DIR/time_log.csv"
    [[ -f "$f" ]] || echo "job,device,start_utc,end_utc,seconds,status" > "$f"
    echo "$1,$2,$3,$(date -u +%FT%TZ),$4,$5" >> "$f"
}

run_scoped() {  # run_scoped <name> <device> <command...>: capped scope, pinned cores, logged
    local name="$1" device="$2" status=0 start t0
    shift 2
    start=$(date -u +%FT%TZ); t0=$(date +%s)
    systemd-run --user --scope --quiet -p MemoryMax="$CAP" -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c "$CORES" "$@" 2>&1 | tee -a "$DATA_DIR/logs/$name.log" || status=${PIPESTATUS[0]}
    log_time "$name" "$device" "$start" "$(( $(date +%s) - t0 ))" "$status"
    return "$status"
}

run_phase() {  # run_phase <name> <device> <command...>
    local name="$1" device="$2" status=0
    shift 2
    PHASE="$name"
    echo "== phase $name: $*" | tee -a "$DATA_DIR/run_log.txt"
    need
    if [[ $DRY == 1 ]]; then return 0; fi
    if [[ $device == GPU ]]; then gpu_guard_or_exit 1; fi
    run_scoped "$name" "$device" "$@" || status=$?
    if [[ $status -ne 0 ]]; then
        echo "phase $name failed with exit code $status" >&2
        exit "$status"
    fi
    mkdir -p "$DATA_DIR/phase_ok" && touch "$DATA_DIR/phase_ok/$name"
}

run_two() {  # run_two <name> <commandA> <commandB>: two GPU processes, each half the budget
    local name="$1" a="$2" b="$3" pids=() status=0 budget i
    PHASE="$name"
    echo "== phase $name: two processes" | tee -a "$DATA_DIR/run_log.txt"
    need
    if [[ $DRY == 1 ]]; then echo "A: $a"; echo "B: $b"; return 0; fi
    gpu_guard_or_exit 2
    budget=$(( (STOP_SECONDS - $(gpu_seconds_so_far)) / 2 ))
    i=0
    for cmd in "$a" "$b"; do
        i=$((i + 1))
        # shellcheck disable=SC2086
        run_scoped "${name}_$i" GPU $cmd --budget-seconds "$budget" &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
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
PHASE_NAMES=(seed_shift dev_fit choose_k amend_k release forecast report export)
for p in "${REQUESTED[@]}"; do
    [[ " ${PHASE_NAMES[*]} " == *" $p "* ]] || { echo "unknown phase $p" >&2; exit 2; }
done

want seed_shift && run_phase seed_shift CPU "$PY" "$HERE/e00818_seed_shift.py"
want dev_fit && run_two dev_fit \
    "$PY $HERE/e00818_choose_k.py --stage fit --refits 2025-11-01 2025-12-01 2026-01-01 2026-02-01" \
    "$PY $HERE/e00818_choose_k.py --stage fit --refits 2026-03-01 2026-04-01 2026-05-01 2026-06-01"
want choose_k && run_phase choose_k CPU "$PY" "$HERE/e00818_choose_k.py" --stage choose
want amend_k && run_phase amend_k CPU "$PY" "$HERE/e00818_choose_k.py" --stage amend
if want release; then
    mkdir -p "$DATA_DIR/release"
    export E00814_DATA_DIR="$DATA_DIR/release"
    run_two release \
        "$PY $E/00814-wind-network-with-missing-weather/e00814_fit.py --phase release --arm A --seeds 100 101 102 103 104 105 106 107 108 109" \
        "$PY $E/00814-wind-network-with-missing-weather/e00814_fit.py --phase release --arm A --seeds 110 111 112 113 114 115 116 117 118 119"
    unset E00814_DATA_DIR
fi
want forecast && run_phase forecast CPU "$PY" "$HERE/e00818_score.py" --stage forecast
want report && run_phase report CPU "$PY" "$HERE/e00818_score.py" --stage report
want export && run_phase export CPU "$PY" "$HERE/e00818_export_bundle.py"
echo "e00818_phases.sh: done"
