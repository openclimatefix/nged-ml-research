#!/usr/bin/env bash
# Run experiment 775's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00775-solar-effective-capacity-part-1/e00775_phases.sh [--smoke] [phase ...]
#
# The phases, in order: parameters, known_answer, file_identity, predict_rpo, data_look,
# predict_arms, score, charts. Before a phase starts, the script checks for
# <data folder>/review_markers/<phase>.ok and refuses to start the phase without it (exit 5). A
# failed phase exits with code 3 (the code of `e00775_common.FAILURE_EXIT_CODE`), a phase that hit
# the CPU-core-hour stop line exits with code 8, and neither equals 4, the exit code of the launcher
# that refuses to start a GPU job while the GPU is busy; every job here runs on the CPU, so this
# launcher never waits for the GPU. With phase names given, only those phases run, in the order
# above. Each phase appends one line (phase, device, start and end in UTC, seconds, peak resident
# memory in KB, status) to <data folder>/time_log.csv, a failed phase included, and the predict
# phases print the CPU-core-hours that `job_log.csv` records. Every Python step runs in a
# memory-capped systemd scope on the slot's cores (default 0-7) with one BLAS thread, through
# `.venv/bin/python` (never `uv run`, which moves its child out of the scope).
#
# --smoke runs every phase once on validation rows only: one farm (SMOKE_SITE, default F), two
# seeds of PM30 at refit 1, the origins 2025-09-15 to 2025-11-04 (valid times before 2025-11-01 are
# scored, and the first three backtest origins are compared with the stored per-seed tables on
# forecast quantiles only), and a few hundred resamples. The smoke data folder is
# .claude/scratch/775-smoke; it holds its own review_markers, which the reviewing agent creates.

set -Eeuo pipefail
on_error() {
    local message="e00775_phases.sh: phase ${PHASE:-setup} failed"
    echo "$message" >&2
    if [[ -n "${DATA_DIR:-}" && -d "$DATA_DIR" ]]; then
        echo "$message" >>"$DATA_DIR/run_log.txt"
        rm -f "$DATA_DIR"/.peak.*
        if [[ -n "${PHASE_START:-}" ]]; then
            echo "$PHASE,CPU,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,failed" \
                >>"$DATA_DIR/time_log.csv"
        fi
    fi
    exit 3
}
trap on_error ERR

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$EXP_DIR/../.." && pwd)"
E666_DIR="$(ls -d "$REPO"/ml-experiments/00666-*)"
E668_DIR="$(ls -d "$REPO"/ml-experiments/00668-*)"
E742_DIR="$(ls -d "$REPO"/ml-experiments/00742-*)"
E745_DIR="$(ls -d "$REPO"/ml-experiments/00745-*)"
SLUG="00775-solar-effective-capacity-part-1"

: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the internal data folder}"
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
export MLFLOW_DISABLE_AGENT_HINT=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$E666_DIR:$E668_DIR:$E742_DIR:$E745_DIR:$EXP_DIR"
CORES="${E775_CORES:-0-7}"
WORKERS="${E775_WORKERS:-8}"

SMOKE=0
SELECTED=()
for argument in "$@"; do
    if [[ "$argument" == "--smoke" ]]; then
        SMOKE=1
    else
        SELECTED+=("$argument")
    fi
done

REAL_DATA_DIR="$DATA_PATH_INTERNAL/ml-experiments/$SLUG"
if ((SMOKE)); then
    DATA_DIR="$REPO/.claude/scratch/775-smoke"
    export E00775_DATA_DIR="$DATA_DIR"
    if [[ -f "$REAL_DATA_DIR/private/identity_query.json" ]]; then
        export E00775_IDENTITY_QUERY="$REAL_DATA_DIR/private/identity_query.json"
    fi
    SITE="${SMOKE_SITE:-F}"
    PARAMETERS=(--refits 2025-11-01)
    PREDICT=(--files PM30 --refits 2025-11-01 --seeds 100 101 --sites "$SITE" --workers 2
        --origin-from 2025-09-15 --origin-to 2025-11-04)
    SCORE=(--smoke --workers 2 --resamples 200)
    LOOK=(--smoke)
    CHARTS=(--smoke)
    WORKERS=2
else
    DATA_DIR="$REAL_DATA_DIR"
    unset E00775_DATA_DIR
    PARAMETERS=()
    PREDICT=(--workers "$WORKERS")
    SCORE=(--workers "$WORKERS")
    LOOK=()
    CHARTS=()
fi

CAP_PARAMETERS=8G
CAP_KNOWN=8G
CAP_IDENTITY=8G
CAP_PREDICT=24G
CAP_LOOK=16G
CAP_SCORE=32G
CAP_CHARTS=16G
if ((SMOKE)); then
    CAP_PREDICT=12G
fi

mkdir -p "$DATA_DIR/review_markers"
TIME_LOG="$DATA_DIR/time_log.csv"
[[ -f "$TIME_LOG" ]] || echo "phase,device,start_utc,end_utc,seconds,peak_rss_kb,status" >"$TIME_LOG"

PY="$REPO/.venv/bin/python"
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
    echo "script hashes:"
    (cd "$EXP_DIR" && sha256sum e00775_*.py e00775_phases.sh)
} | tee -a "$DATA_DIR/run_log.txt"

log() {
    echo "$1" >&2
    echo "$1" >>"$DATA_DIR/run_log.txt"
}

run_phase() {
    # run_phase <phase> <memory cap> <script> [arguments...]
    PHASE="$1"
    local cap="$2" script="$3"
    shift 3
    if [[ ${#SELECTED[@]} -gt 0 ]] && [[ ! " ${SELECTED[*]} " =~ " $PHASE " ]]; then
        return 0
    fi
    if [[ ! -f "$DATA_DIR/review_markers/$PHASE.ok" ]]; then
        log "e00775_phases.sh: no review marker $DATA_DIR/review_markers/$PHASE.ok; stopping"
        exit 5
    fi
    local start end peak_file status
    start="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    PHASE_START="$start"
    peak_file="$(mktemp -p "$DATA_DIR" ".peak.XXXXXX")"
    echo "== $PHASE (CPU, cap $cap, cores $CORES) from $start" | tee -a "$DATA_DIR/run_log.txt"
    set +e
    systemd-run --user --scope --quiet -p MemoryMax="$cap" -p MemorySwapMax=0 \
        -p OOMPolicy=continue \
        taskset -c "$CORES" /usr/bin/time -f "%M" -o "$peak_file" \
        "$PY" "$EXP_DIR/$script" "$@" 2>&1 | tee -a "$DATA_DIR/run_log.txt"
    status="${PIPESTATUS[0]}"
    set -e
    end="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local seconds=$(($(date -d "$end" +%s) - $(date -d "$start" +%s)))
    local peak
    peak="$(tail -n 1 "$peak_file")"
    rm -f "$peak_file"
    if [[ "$status" == 8 ]]; then
        echo "$PHASE,CPU,$start,$end,$seconds,$peak,budget-stop" >>"$TIME_LOG"
        log "e00775_phases.sh: $PHASE hit the CPU-core-hour stop line; ask the manager"
        exit 8
    fi
    if [[ "$status" != 0 ]]; then
        false
    fi
    echo "$PHASE,CPU,$start,$end,$seconds,$peak,ok" >>"$TIME_LOG"
    PHASE_START=""
    echo "== $PHASE done in $seconds s, peak $peak KB" | tee -a "$DATA_DIR/run_log.txt"
    if [[ -f "$DATA_DIR/job_log.csv" ]]; then
        awk -F, 'NR>1{s+=$8} END{printf "predict jobs so far: %.2f CPU-core-hours\n", s/3600}' \
            "$DATA_DIR/job_log.csv" | tee -a "$DATA_DIR/run_log.txt"
    fi
}

run_phase parameters "$CAP_PARAMETERS" e00775_parameters.py "${PARAMETERS[@]}"
run_phase known_answer "$CAP_KNOWN" e00775_known_answer.py
if ((SMOKE)) && [[ -z "${E00775_IDENTITY_QUERY:-}" ]]; then
    log "smoke: no private identity query found; the file_identity phase is skipped"
else
    run_phase file_identity "$CAP_IDENTITY" e00775_file_identity.py
fi
run_phase predict_rpo "$CAP_PREDICT" e00775_predict.py --stage rpo "${PREDICT[@]}"
run_phase data_look "$CAP_LOOK" e00775_score.py --stage look "${LOOK[@]}"
run_phase predict_arms "$CAP_PREDICT" e00775_predict.py --stage arms "${PREDICT[@]}"
run_phase score "$CAP_SCORE" e00775_score.py --stage all "${SCORE[@]}"
run_phase charts "$CAP_CHARTS" e00775_charts.py "${CHARTS[@]}"
PHASE=done
echo "e00775_phases.sh: every selected phase finished" | tee -a "$DATA_DIR/run_log.txt"
