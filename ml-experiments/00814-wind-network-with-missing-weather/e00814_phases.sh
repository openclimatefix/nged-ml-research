#!/usr/bin/env bash
# Run experiment 814's phases in order, each one only after its review markers exist.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00814-*/e00814_phases.sh [phase ...]
#
# Phases, in order: selfcheck, gate, held_out, forecast, report, release (with ARM=A or ARM=B for the
# release). `held_out` fits arms A and B in two parallel processes.
#
# Review markers are JSON files <data folder>/review/<marker>.json written by
# ml-experiments/gate_record.py, each holding the SHA-256 of every `*.py` of this folder under the
# key `scripts`. Every real phase needs `code_review`, `fixed_code_review`, and `smoke_review`; a
# missing or stale marker (any `*.py` edited since) exits with code 5.
#
# The GPU stop line is 10 GPU-process-hours, warned at 8, summed from the `seconds` of every fit
# history in fits/A and fits/B (each fit once; the gate in fits/gate is excluded). Each fit process
# gets a budget of its share of the remaining seconds and exits with 8 when it is spent. The GPU
# guard exits with 75 at 3 or more GPU compute processes, and at most two processes of this
# experiment run at once. Fits run on cores 14-19 with one BLAS thread through `.venv/bin/python`,
# never `uv run`, in a capped systemd scope. E00814_PHASES_DRY=1 prints every command and the marker
# check but runs nothing.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
E="$ROOT/ml-experiments"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00785-solar-release-refit-2026-12:$E/00811-wind-v1-bundle-refit-2026-12:$HERE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"
unset E00814_DATA_DIR
PY="$ROOT/.venv/bin/python"
DRY="${E00814_PHASES_DRY:-0}"
DATA_DIR="$DATA_PATH_INTERNAL/ml-experiments/00814-wind-network-with-missing-weather"
MARKER_DIR="$DATA_DIR/review"
CORES="${CORES:-14-19}"
CAP="${CAP:-16G}"
STOP_SECONDS="${GPU_STOP_SECONDS:-36000}"
WARN_SECONDS="${GPU_WARN_SECONDS:-28800}"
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
            echo "e00814_phases.sh: review marker $m is missing or stale; refusing to start $PHASE" >&2
            exit 5
        fi
    done
}

gpu_seconds_so_far() {  # the ledger: every fit's history seconds in fits/A and fits/B, once each
    "$PY" - "$DATA_DIR" <<'PYEOF'
import json, sys
from pathlib import Path
total = 0.0
for arm in ("A", "B"):
    for path in sorted((Path(sys.argv[1]) / "fits" / arm).glob("*.json")):
        total += float(json.loads(path.read_text()).get("seconds", 0.0))
print(int(total))
PYEOF
}

gpu_guard_or_exit() {  # exit 8 at the stop line, 75 at 3 or more GPU compute processes
    local busy sofar
    if [[ $DRY == 1 ]]; then return 0; fi
    sofar=$(gpu_seconds_so_far)
    if [[ "$sofar" -ge $WARN_SECONDS ]]; then
        echo "WARNING: $sofar GPU-process seconds used; the warn line is $WARN_SECONDS" >&2
    fi
    if [[ "$sofar" -ge $STOP_SECONDS ]]; then
        echo "GPU stop line reached ($sofar s); refusing $PHASE" >&2
        exit 8
    fi
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
    if [[ $((3 - busy)) -le 0 ]]; then
        echo "GPU busy: $busy compute processes; $PHASE not started" >&2
        exit 75
    fi
}

log_time() {  # log_time <job> <device> <start> <seconds> <status>
    local f="$DATA_DIR/time_log.csv"
    [[ -f "$f" ]] || echo "job,device,start_utc,end_utc,seconds,status" > "$f"
    echo "$1,$2,$3,$(date -u +%FT%TZ),$4,$5" >> "$f"
}

run_scoped() {  # run_scoped <name> <command...>: capped scope, pinned cores, logged
    local name="$1" status=0 start t0
    shift
    start=$(date -u +%FT%TZ); t0=$(date +%s)
    systemd-run --user --scope --quiet -p MemoryMax="$CAP" -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c "$CORES" "$@" 2>&1 | tee -a "$DATA_DIR/logs/$name.log" || status=${PIPESTATUS[0]}
    log_time "$name" "$DEVICE" "$start" "$(( $(date +%s) - t0 ))" "$status"
    return "$status"
}

run_phase() {  # run_phase <name> <command...>
    local name="$1" status=0
    shift
    PHASE="$name"
    echo "== phase $name: $*" | tee -a "$DATA_DIR/run_log.txt"
    need
    if [[ $DRY == 1 ]]; then return 0; fi
    DEVICE=CPU
    case "$name" in gate | release) DEVICE=GPU; gpu_guard_or_exit ;; esac
    run_scoped "$name" "$@" || status=$?
    if [[ $status -ne 0 ]]; then
        echo "phase $name failed with exit code $status" >&2
        exit "$status"
    fi
    mkdir -p "$DATA_DIR/phase_ok" && touch "$DATA_DIR/phase_ok/$name"
}

run_held_out() {  # arms A and B in two parallel processes, each with half the remaining budget
    PHASE=held_out
    echo "== phase held_out: arms A and B in parallel" | tee -a "$DATA_DIR/run_log.txt"
    need
    if [[ $DRY == 1 ]]; then return 0; fi
    DEVICE=GPU
    gpu_guard_or_exit
    local budget=$(( (STOP_SECONDS - $(gpu_seconds_so_far)) / 2 )) pids=() status=0 arm
    for arm in A B; do
        run_scoped "held_out_$arm" "$PY" "$HERE/e00814_fit.py" --phase held-out --arm "$arm" \
            --budget-seconds "$budget" &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
    if [[ $status -ne 0 ]]; then
        echo "phase held_out failed with exit code $status" >&2
        exit "$status"
    fi
    touch "$DATA_DIR/phase_ok/held_out" 2>/dev/null || { mkdir -p "$DATA_DIR/phase_ok"; touch "$DATA_DIR/phase_ok/held_out"; }
}

want() {
    [[ ${#REQUESTED[@]} -eq 0 ]] && return 0
    for p in "${REQUESTED[@]}"; do [[ "$p" == "$1" ]] && return 0; done
    return 1
}
REQUESTED=("$@")
PHASE_NAMES=(selfcheck gate held_out forecast report release)
for p in "${REQUESTED[@]}"; do
    [[ " ${PHASE_NAMES[*]} " == *" $p "* ]] || { echo "unknown phase $p" >&2; exit 2; }
done
if want release && [[ ${#REQUESTED[@]} -gt 0 ]]; then
    : "${ARM:?set ARM=A or ARM=B for the release phase}"
fi

want selfcheck && run_phase selfcheck "$PY" "$HERE/e00814_selfcheck.py"
want gate && run_phase gate "$PY" "$HERE/e00814_fit.py" --phase gate --arm A
want held_out && run_held_out
want forecast && run_phase forecast "$PY" "$HERE/e00814_score.py" --stage forecast
want report && run_phase report "$PY" "$HERE/e00814_score.py" --stage report
if [[ ${#REQUESTED[@]} -gt 0 ]] && want release; then
    run_phase release "$PY" "$HERE/e00814_fit.py" --phase release --arm "$ARM" \
        --budget-seconds "$(( STOP_SECONDS - $(gpu_seconds_so_far) ))"
fi
echo "e00814_phases.sh: done"
