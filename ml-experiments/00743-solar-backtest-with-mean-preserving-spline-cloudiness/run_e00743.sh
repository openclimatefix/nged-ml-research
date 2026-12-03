#!/usr/bin/env bash
# Run experiment 743's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00743-solar-backtest-with-mean-preserving-spline-cloudiness/run_e00743.sh [--smoke]
#
# The phases, in order: synthetic, inputs_S, reproduce_I, fit_I, fit_S, export_S, export_I10,
# score, charts. reproduce_I refits arm I's seed 0 at the first refit into this experiment's folder
# and reports how far it is from experiment 742's stored file (a difference is reported, not
# fatal); fit_I fits arm I's seeds 3 to 9 on experiment 742's arm I inputs into fits/I_extra;
# fit_S fits arm S's seeds 0 to 9. The three GPU phases share a budget of 1.5 GPU-hours (5,400 s
# of phase time): a fit script stops before its next fit once the budget is spent, which fails
# the phase. Before a phase
# starts, the script checks for <data folder>/review_markers/<phase>.ok and refuses to start the
# phase without it (exit 5). Before the full run it also checks that experiment 742 has finished
# (its run log ends a run with "run_e00742.sh: every phase finished", and its private labels, its
# six arm I input files, and its arm I and arm P exports and 12 fit files each exist), and refuses
# to start without them (exit 7), because experiment 743 reads them as its benchmark and never
# refits them; that refusal is written to the run log as well as to stderr. Before each GPU
# phase it waits until
# `nvidia-smi` lists no compute process, re-checking every 60 s for up to 6 hours, and exits with
# code 4 if the GPU stays busy, or with code 6 if `nvidia-smi` itself fails. A failed phase exits
# with code 3, except a fit stopped at the GPU budget, which exits with code 8. Each phase
# appends one line (phase, device, start and end in UTC, seconds, peak resident memory in KB,
# status) to <data folder>/time_log.csv, a failed phase included. The run log records the
# commit, whether the tree is clean, the interpreter, and the `ml_core` commit. A
# successful input phase deletes arm S's fits, network states, and export, so no fit on older
# inputs survives (the fit script also refits any fit whose input fingerprint changed). Every
# Python step runs in a memory-capped systemd scope on cores 8-15 with one BLAS thread; the fits
# are the only GPU steps and run one at a time.
#
# --smoke runs every phase once on validation-period rows only, matching experiment 742's smoke
# test: one farm, the 00 UTC runs 2025-07-01 to 2025-10-03, one refit on 2025-10-01 (forecast
# origins 2025-10-01 to 2025-10-03, before the backtest year), two seeds per arm (arm I's seed 0
# from experiment 742's smoke folder, seed 1 refitted here), two epochs, and a few hundred
# resamples. Its data folder is .claude/scratch/743-smoke, and it reads experiment 742's
# arm I and arm P from experiment 742's smoke folder (E00742_SMOKE_DIR) and leaves experiment
# 666's file out, which holds no origin before 2025-11-01.

set -Eeuo pipefail
on_error() {
    local message="run_e00743.sh: phase ${PHASE:-setup} failed"
    echo "$message" >&2
    if [[ -n "${DATA_DIR:-}" && -d "$DATA_DIR" ]]; then
        echo "$message" >>"$DATA_DIR/run_log.txt"
        rm -f "$DATA_DIR"/.peak.*
        if [[ -n "${PHASE_START:-}" ]]; then
            echo "$PHASE,${PHASE_DEVICE:-},$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,failed" \
                >>"$DATA_DIR/time_log.csv"
        fi
    fi
    exit 3
}
trap on_error ERR

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$EXP_DIR/../.." && pwd)"
E666_DIR="$(ls -d "$REPO"/ml-experiments/00666-*)"
E742_DIR="$(ls -d "$REPO"/ml-experiments/00742-*)"
SLUG="00743-solar-backtest-with-mean-preserving-spline-cloudiness"
CORES="8-15"

: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the internal data folder}"
export DATA_PATH_INTERNAL
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
export MLFLOW_DISABLE_AGENT_HINT=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$E666_DIR:$E742_DIR:$EXP_DIR"

SMOKE=0
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=1
fi

if ((SMOKE)); then
    DATA_DIR="$REPO/.claude/scratch/743-smoke"
    export E00743_DATA_DIR="$DATA_DIR"
    : "${E00742_SMOKE_DIR:?set E00742_SMOKE_DIR to the smoke folder of experiment 742}"
    export E00742_DATA_DIR="$E00742_SMOKE_DIR"
    SMOKE_SITE="${SMOKE_SITE:-F}"
    SITES=(--sites "$SMOKE_SITE")
    INIT=(--init-from 2025-07-01 --init-to 2025-10-03)
    FIT=(--refits 2025-10-01 --epochs 2 "${SITES[@]}" "${INIT[@]}")
    SEEDS_S=(--seeds 0 1)
    SEEDS_I_EXTRA=(--seeds 1)
    EXPORT=(--partial --seeds 0 1)
    SYNTHETIC=(--site "$SMOKE_SITE")
    SCORE=(--smoke --no-e666 --refits 2025-10-01 --resamples 200 --seeds 0 1)
    CHART=(--site "$SMOKE_SITE" --days 2025-10-02 2025-10-03 2025-10-04)
else
    DATA_DIR="$DATA_PATH_INTERNAL/ml-experiments/$SLUG"
    unset E00743_DATA_DIR E00742_DATA_DIR
    SITES=()
    INIT=()
    FIT=()
    SEEDS_S=(--seeds 0 1 2 3 4 5 6 7 8 9)
    SEEDS_I_EXTRA=(--seeds 3 4 5 6 7 8 9)
    EXPORT=()
    SYNTHETIC=()
    SCORE=()
    CHART=()
fi

mkdir -p "$DATA_DIR"

log() {
    # Print a message to stderr and append it to the run log.
    echo "$1" >&2
    echo "$1" >>"$DATA_DIR/run_log.txt"
}

if ((!SMOKE)); then
    E742_DATA="$DATA_PATH_INTERNAL/ml-experiments/00742-solar-backtest-with-interpolated-cloudiness"
    if ! grep -qx "run_e00742.sh: every phase finished" "$E742_DATA/run_log.txt" 2>/dev/null \
        || [[ ! -f "$E742_DATA/private/labels.json" ]] \
        || [[ "$(ls "$E742_DATA/solar_inputs/I"/*.parquet 2>/dev/null | wc -l)" -ne 6 ]]; then
        log "run_e00743.sh: experiment 742 has not finished (run log, labels, or arm I inputs); stopping"
        exit 7
    fi
    for arm in I P; do
        if [[ ! -f "$E742_DATA/export/$arm/solar.parquet" ]] \
            || [[ "$(ls "$E742_DATA/fits/$arm"/refit=*_seed=*.parquet 2>/dev/null | wc -l)" -ne 12 ]]; then
            log "run_e00743.sh: experiment 742's arm $arm is not finished; stopping"
            exit 7
        fi
    done
fi

# Memory caps, set from the smoke peaks (see the plan's Method section) scaled to the full run's
# rows with at least a factor of two to spare.
CAP_SYNTHETIC=8G
CAP_INPUTS=16G
CAP_FIT=16G
GPU_BUDGET_SECONDS=5400
GPU_USED=0
CAP_EXPORT=16G
CAP_SCORE=32G
CAP_CHARTS=16G

TIME_LOG="$DATA_DIR/time_log.csv"
[[ -f "$TIME_LOG" ]] || echo "phase,device,start_utc,end_utc,seconds,peak_rss_kb,status" >"$TIME_LOG"

PY=(uv run --no-sync --project "$REPO" python)
{
    echo "run started $(date -u +%Y-%m-%dT%H:%M:%SZ), smoke=$SMOKE"
    echo "commit $(git -C "$REPO" rev-parse HEAD)"
    dirty="$(git -C "$REPO" status --porcelain -- . ':!.claude/scratch')"
    if [[ -z "$dirty" ]]; then
        echo "working tree clean (outside .claude/scratch)"
    else
        echo "working tree NOT clean; status and diff hash follow"
        echo "$dirty"
        echo "diff sha256 $(git -C "$REPO" diff HEAD | sha256sum | cut -d' ' -f1)"
    fi
    echo "experiment 742's folder: ${E00742_DATA_DIR:-default}"
    "${PY[@]}" - <<'EOF'
import json
import sys
from importlib.metadata import distribution

url = json.loads(distribution("ml_core").read_text("direct_url.json") or "{}")
print(f"interpreter {sys.executable}")
print(f"ml_core {url.get('vcs_info', {}).get('commit_id', 'unknown')}")
EOF
} | tee -a "$DATA_DIR/run_log.txt"

wait_for_gpu() {
    # Start a GPU phase only when no other process holds the GPU; give up after 6 hours.
    local waited=0 busy
    while true; do
        if ! busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; then
            log "run_e00743.sh: nvidia-smi failed before $PHASE; stopping"
            exit 6
        fi
        if [[ -z "$busy" ]]; then
            return 0
        fi
        if ((waited >= 21600)); then
            log "run_e00743.sh: the GPU stayed busy for 6 hours before $PHASE; stopping"
            exit 4
        fi
        log "run_e00743.sh: GPU busy (pids $(echo "$busy" | tr '\n' ' ')); waiting before $PHASE"
        sleep 60
        waited=$((waited + 60))
    done
}

run_phase() {
    # run_phase <phase> <device> <memory cap> <script> [arguments...]
    PHASE="$1"
    local device="$2" cap="$3" script="$4"
    shift 4
    if [[ ! -f "$DATA_DIR/review_markers/$PHASE.ok" ]]; then
        log "run_e00743.sh: no review marker $DATA_DIR/review_markers/$PHASE.ok; stopping"
        exit 5
    fi
    if [[ "$device" == GPU ]]; then
        wait_for_gpu
    fi
    local start end peak_file status=0
    start="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    PHASE_START="$start"
    PHASE_DEVICE="$device"
    peak_file="$(mktemp -p "$DATA_DIR" ".peak.XXXXXX")"
    echo "== $PHASE ($device, cap $cap) from $start" | tee -a "$DATA_DIR/run_log.txt"
    systemd-run --user --scope --quiet -p MemoryMax="$cap" -p MemorySwapMax=0 \
        -p OOMPolicy=continue \
        taskset -c "$CORES" /usr/bin/time -f "%M" -o "$peak_file" \
        "${PY[@]}" "$EXP_DIR/$script" "$@" 2>&1 | tee -a "$DATA_DIR/run_log.txt" \
        || status="${PIPESTATUS[0]}"
    if ((status == 8)) && [[ "$device" == GPU ]]; then
        log "run_e00743.sh: phase $PHASE stopped at the GPU budget of $GPU_BUDGET_SECONDS s; stopping"
        echo "$PHASE,$device,$start,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,budget" >>"$TIME_LOG"
        rm -f "$peak_file"
        exit 8
    fi
    if ((status != 0)); then
        on_error
    fi
    end="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local seconds=$(($(date -d "$end" +%s) - $(date -d "$start" +%s)))
    local peak
    peak="$(tail -n 1 "$peak_file")"
    rm -f "$peak_file"
    echo "$PHASE,$device,$start,$end,$seconds,$peak,ok" >>"$TIME_LOG"
    if [[ "$device" == GPU ]]; then
        GPU_USED=$((GPU_USED + seconds))
    fi
    PHASE_START=""
    echo "== $PHASE done in $seconds s, peak $peak KB" | tee -a "$DATA_DIR/run_log.txt"
}

budget() {
    # The GPU seconds left of the budget, never below zero.
    local left=$((GPU_BUDGET_SECONDS - GPU_USED))
    echo $((left > 0 ? left : 0))
}

run_phase synthetic CPU "$CAP_SYNTHETIC" e00743_synthetic_check.py "${SYNTHETIC[@]}"
run_phase inputs_S CPU "$CAP_INPUTS" e00743_solar_inputs.py "${SITES[@]}" "${INIT[@]}"
rm -rf "${DATA_DIR:?}/fits/S" "${DATA_DIR:?}/models/S" "${DATA_DIR:?}/export/S"
run_phase reproduce_I GPU "$CAP_FIT" e00743_solar_fit.py --arm I --reproduce "${FIT[@]}" \
    --budget-seconds "$(budget)"
run_phase fit_I GPU "$CAP_FIT" e00743_solar_fit.py --arm I "${SEEDS_I_EXTRA[@]}" "${FIT[@]}" \
    --budget-seconds "$(budget)"
run_phase fit_S GPU "$CAP_FIT" e00743_solar_fit.py --arm S "${SEEDS_S[@]}" "${FIT[@]}" \
    --budget-seconds "$(budget)"
log "run_e00743.sh: the GPU phases took $GPU_USED s of the $GPU_BUDGET_SECONDS s budget"
run_phase export_S CPU "$CAP_EXPORT" e00743_export.py --arm S "${EXPORT[@]}"
run_phase export_I10 CPU "$CAP_EXPORT" e00743_export.py --arm I10 "${EXPORT[@]}"
run_phase score CPU "$CAP_SCORE" e00743_score.py "${SCORE[@]}"
run_phase charts CPU "$CAP_CHARTS" e00743_charts.py "${CHART[@]}"
PHASE=done
echo "run_e00743.sh: every phase finished" | tee -a "$DATA_DIR/run_log.txt"
