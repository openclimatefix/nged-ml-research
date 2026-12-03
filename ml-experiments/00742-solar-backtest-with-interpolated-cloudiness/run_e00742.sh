#!/usr/bin/env bash
# Run experiment 742's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00742-solar-backtest-with-interpolated-cloudiness/run_e00742.sh [--smoke]
#
# The phases, in order: inputs_I, inputs_IX, synthetic, fit_I, fit_IX, fit_P, export_I,
# export_IX, export_P, score, charts_I, charts_IX. Before a phase starts, the script checks for
# <data folder>/review_markers/<phase>.ok and refuses to start the phase without it (exit 5).
# Before each GPU phase, it waits until `nvidia-smi` lists no compute process, re-checking every
# 60 s for up to 6 hours so that it yields to other experiments' GPU phases, and exits with code 4
# if the GPU stays busy, or with code 6 if `nvidia-smi` itself fails. A failed phase exits with
# code 3. Each phase writes to its own folder, and appends one line
# (phase, device, start and end in UTC, seconds, peak resident memory in KB, status) to
# <data folder>/time_log.csv, a failed phase included. A successful input phase deletes that arm's
# fits and network states, so no fit on older inputs survives. Every Python step runs in a memory-capped systemd scope on cores 0-7
# with one BLAS thread; the fits are the only GPU steps and run one at a time.
#
# --smoke runs every phase once on validation-period rows only: one farm, the 00 UTC runs
# 2025-07-01 to 2025-10-03, one refit on 2025-10-01 (so the forecast origins are 2025-10-01 to
# 2025-10-03, before the backtest year), one seed, two epochs, and a few hundred resamples. Its data
# folder is .claude/scratch/742-smoke2, and it reads the review markers there. Because experiment
# 666's stored file holds no origin before 2025-11-01, the smoke score and charts use arm P's file
# as the reference.

set -Eeuo pipefail
on_error() {
    local message="run_e00742.sh: phase ${PHASE:-setup} failed"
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
SLUG="00742-solar-backtest-with-interpolated-cloudiness"

: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the internal data folder}"
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
export MLFLOW_DISABLE_AGENT_HINT=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$E666_DIR:$EXP_DIR"

SMOKE=0
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=1
fi

if ((SMOKE)); then
    DATA_DIR="$REPO/.claude/scratch/742-smoke2"
    export E00742_DATA_DIR="$DATA_DIR"
    SMOKE_SITE="${SMOKE_SITE:-F}"
    SITES=(--sites "$SMOKE_SITE")
    INIT=(--init-from 2025-07-01 --init-to 2025-10-03)
    FIT=(--refits 2025-10-01 --seeds 0 --epochs 2 "${SITES[@]}" "${INIT[@]}")
    EXPORT=(--partial)
    SCORE=(--reference "$DATA_DIR/export/P/solar.parquet" --reference-fits "$DATA_DIR/fits/P"
        --refits 2025-10-01 --resamples 200 --workers 2)
    CHART=(--reference "$DATA_DIR/export/P/solar.parquet" --site "$SMOKE_SITE"
        --days 2025-10-02 2025-10-03 2025-10-04)
else
    DATA_DIR="$DATA_PATH_INTERNAL/ml-experiments/$SLUG"
    unset E00742_DATA_DIR
    SITES=()
    INIT=()
    FIT=()
    EXPORT=()
    SCORE=(--workers 8)
    CHART=()
fi

# Memory caps. The smoke peaks were 1.4 GB (inputs, one farm, 95 runs), 0.4 GB (synthetic),
# 1.8 GB (each fit), 0.4 to 1.5 GB (exports), 1.0 GB (score, two workers), and 1.4 GB (charts).
# Each cap is that peak scaled to the full run's rows (6 farms, 940 runs, 4 refits, 8 score
# workers) with at least a factor of two to spare.
CAP_INPUTS=16G
CAP_SYNTHETIC=4G
CAP_FIT=16G
CAP_EXPORT=16G
CAP_SCORE=32G
CAP_CHARTS=16G

mkdir -p "$DATA_DIR"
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
    "${PY[@]}" - <<'EOF'
import json
import sys
from importlib.metadata import distribution

url = json.loads(distribution("ml_core").read_text("direct_url.json") or "{}")
print(f"interpreter {sys.executable}")
print(f"ml_core {url.get('vcs_info', {}).get('commit_id', 'unknown')}")
EOF
} | tee -a "$DATA_DIR/run_log.txt"

log() {
    # Print a message to stderr and append it to the run log.
    echo "$1" >&2
    echo "$1" >>"$DATA_DIR/run_log.txt"
}

wait_for_gpu() {
    # Start a GPU phase only when no other process holds the GPU; give up after 6 hours.
    local waited=0 busy
    while true; do
        if ! busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; then
            log "run_e00742.sh: nvidia-smi failed before $PHASE; stopping"
            exit 6
        fi
        if [[ -z "$busy" ]]; then
            return 0
        fi
        if ((waited >= 21600)); then
            log "run_e00742.sh: the GPU stayed busy for 6 hours before $PHASE; stopping"
            exit 4
        fi
        log "run_e00742.sh: GPU busy (pids $(echo "$busy" | tr '\n' ' ')); waiting before $PHASE"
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
        log "run_e00742.sh: no review marker $DATA_DIR/review_markers/$PHASE.ok; stopping"
        exit 5
    fi
    if [[ "$device" == GPU ]]; then
        wait_for_gpu
    fi
    local start end peak_file
    start="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    PHASE_START="$start"
    PHASE_DEVICE="$device"
    peak_file="$(mktemp -p "$DATA_DIR" ".peak.XXXXXX")"
    echo "== $PHASE ($device, cap $cap) from $start" | tee -a "$DATA_DIR/run_log.txt"
    systemd-run --user --scope --quiet -p MemoryMax="$cap" -p MemorySwapMax=0 \
        -p OOMPolicy=continue \
        taskset -c 0-7 /usr/bin/time -f "%M" -o "$peak_file" \
        "${PY[@]}" "$EXP_DIR/$script" "$@" 2>&1 | tee -a "$DATA_DIR/run_log.txt"
    end="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local seconds=$(($(date -d "$end" +%s) - $(date -d "$start" +%s)))
    local peak
    peak="$(tail -n 1 "$peak_file")"
    rm -f "$peak_file"
    echo "$PHASE,$device,$start,$end,$seconds,$peak,ok" >>"$TIME_LOG"
    PHASE_START=""
    echo "== $PHASE done in $seconds s, peak $peak KB" | tee -a "$DATA_DIR/run_log.txt"
}

for arm in I IX; do
    run_phase "inputs_$arm" CPU "$CAP_INPUTS" e00742_solar_inputs.py --arm "$arm" "${SITES[@]}" \
        "${INIT[@]}"
    rm -rf "${DATA_DIR:?}/fits/$arm" "${DATA_DIR:?}/models/$arm"
done
run_phase synthetic CPU "$CAP_SYNTHETIC" e00742_synthetic_check.py
for arm in I IX P; do
    run_phase "fit_$arm" GPU "$CAP_FIT" e00742_solar_fit.py --arm "$arm" "${FIT[@]}"
done
for arm in I IX P; do
    run_phase "export_$arm" CPU "$CAP_EXPORT" e00742_export.py --arm "$arm" "${EXPORT[@]}"
done
run_phase score CPU "$CAP_SCORE" e00742_score.py "${SCORE[@]}"
for arm in I IX; do
    run_phase "charts_$arm" CPU "$CAP_CHARTS" e00742_charts.py --arm "$arm" "${CHART[@]}"
done
PHASE=done
echo "run_e00742.sh: every phase finished" | tee -a "$DATA_DIR/run_log.txt"
