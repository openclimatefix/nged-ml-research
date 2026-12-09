#!/usr/bin/env bash
# Run experiment 777's phases in order, each one only behind its review marker.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00777-solar-effective-capacity-part-2-training-rule/e00777_phases.sh \
#       [--smoke] [phase ...]
#
# The phases, in order: tolerances (not in the smoke run), saturation, known_answer,
# identifiability, fit_R2_TA, reproduce (not in the smoke run), estimates, fit_F_E, fit_D_C,
# predict_pb, deliverable. (export, score, and charts have no code here yet: they go in
# analysis/ behind their own marker; the script logs that it skips them.) Before a phase starts the
# script checks for <data folder>/review_markers/<phase>.ok, and each Python step checks again that
# every file hash the marker lists equals the file now (exit 5 otherwise, passed through). A failed
# phase exits 3, R2 missing PM30 by more than the frozen stop threshold 7, a budget stop with 8,
# a failed `nvidia-smi` query with 6, and a load wait that ran out with 9; none equals 4, the
# exit code with which a GPU phase refuses to start while another process holds the GPU. Each phase appends one line (phase, device, start and end in UTC, seconds, status) to
# <data folder>/time_log.csv; each GPU fit also appends a line (with its training and prediction
# seconds) to gpu_ledger.csv, which the fits read for the stop line of 15.0 GPU-process-hours. A GPU phase runs two fit processes at once,
# each in its own systemd scope capped at 16 GB with no swap, and starts the pair only when
# `e00777_ledger.py` projects that the pair stays under the stop line from the smoke ledger.
# The CPU phases hide the GPU. Every Python step runs through `.venv/bin/python` (never `uv run`,
# which moves its child out of the scope) with one BLAS thread. Before each phase the script waits
# until `free -g` shows at least 25 GB available and the 1-minute load average is at most 24.
#
# --smoke runs every implemented step once at the smoke refit 2025-09-01 (ENS runs from 2025-05-01
# to 2025-09-30), 2 epochs (and every arm again at 1 epoch, for the ledger's rate), one farm (SMOKE_SITE, default A), seeds 100 and 101, into
# .claude/scratch/777-smoke, behind the single marker review_markers/smoke.ok there. It adds the
# two-refit warm-start check on synthetic CPU rows, the identifiability phase on two farms
# (SMOKE_SITE and SMOKE_SITE_2, default B), and repeat fits of R2 and C compared with the first.

set -Eeuo pipefail
on_error() {
    local message="e00777_phases.sh: phase ${PHASE:-setup} failed"
    echo "$message" >&2
    if [[ -n "${DATA_DIR:-}" && -d "$DATA_DIR" ]]; then
        echo "$message" >>"$DATA_DIR/run_log.txt"
        if [[ -n "${PHASE_START:-}" ]]; then
            echo "$PHASE,${PHASE_DEVICE:-CPU},$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,failed" \
                >>"$DATA_DIR/time_log.csv"
        fi
    fi
    exit 3
}
trap on_error ERR

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$EXP_DIR/../.." && pwd)"
SLUG="00777-solar-effective-capacity-part-2-training-rule"
folder() { ls -d "$REPO"/ml-experiments/"$1"-*; }

: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the internal data folder}"
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
export MLFLOW_DISABLE_AGENT_HINT=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
PYTHONPATH="$(folder 00618):$(folder 00666):$(folder 00742):$(folder 00745):$(folder 00775)"
export PYTHONPATH="$PYTHONPATH:$EXP_DIR"

SMOKE=0
SELECTED=()
for argument in "$@"; do
    if [[ "$argument" == "--smoke" ]]; then
        SMOKE=1
    else
        SELECTED+=("$argument")
    fi
done

SMOKE_DIR="$REPO/.claude/scratch/777-smoke"
if ((SMOKE)); then
    DATA_DIR="$SMOKE_DIR"
    export E00777_DATA_DIR="$DATA_DIR"
    SITE="${SMOKE_SITE:-A}"
    FIT=(--smoke --epochs 2 --sites "$SITE" --seeds 100 101)
    ONE="--variant one_epoch --smoke --epochs 1 --sites $SITE --seeds 100 101"
    REFIT_1=(--smoke --epochs 1 --sites "$SITE" "${SMOKE_SITE_2:-B}" --seeds 100 101)
    SMOKE_FLAG=(--smoke)
else
    DATA_DIR="$DATA_PATH_INTERNAL/ml-experiments/$SLUG"
    unset E00777_DATA_DIR
    FIT=()
    REFIT_1=(--refits 2025-11-01 --seeds 100 101)
    SMOKE_FLAG=()
fi

CAP=16G
MIN_FREE_GB=25
MAX_LOAD=24
LOAD_WAIT_SECONDS=300
LOAD_WAIT_CHECKS=24

mkdir -p "$DATA_DIR/review_markers"
TIME_LOG="$DATA_DIR/time_log.csv"
[[ -f "$TIME_LOG" ]] || echo "phase,device,start_utc,end_utc,seconds,status" >"$TIME_LOG"
PY="$REPO/.venv/bin/python"
{
    echo "run started $(date -u +%Y-%m-%dT%H:%M:%SZ), smoke=$SMOKE"
    echo "commit $(git -C "$REPO" rev-parse HEAD)"
    echo "working tree: $(git -C "$REPO" status --porcelain -- . ':!.claude/scratch' | wc -l) changed paths"
    (cd "$EXP_DIR" && sha256sum e00777_*.py e00777_phases.sh)
} | tee -a "$DATA_DIR/run_log.txt"

log() {
    echo "$1" >&2
    echo "$1" >>"$DATA_DIR/run_log.txt"
}

wait_for_room() {
    local available load check
    while true; do
        available="$(free -g | awk '/^Mem:/{print $7}')"
        ((available >= MIN_FREE_GB)) && break
        log "e00777_phases.sh: $available GB available, under $MIN_FREE_GB GB; waiting 60 s"
        sleep 60
    done
    for ((check = 1; check <= LOAD_WAIT_CHECKS; check++)); do
        load="$(awk '{print $1}' /proc/loadavg)"
        if awk -v l="$load" -v m="$MAX_LOAD" 'BEGIN{exit !(l <= m)}'; then
            return 0
        fi
        log "e00777_phases.sh: 1-minute load $load above $MAX_LOAD; waiting $LOAD_WAIT_SECONDS s"
        sleep "$LOAD_WAIT_SECONDS"
    done
    log "e00777_phases.sh: the load stayed above $MAX_LOAD for 2 hours; not starting"
    exit 9
}

check_gpu_free() {
    local apps
    if ! apps="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)"; then
        log "e00777_phases.sh: the nvidia-smi query failed; not starting a GPU phase"
        exit 6
    fi
    if [[ -n "$apps" ]]; then
        log "e00777_phases.sh: the GPU is busy (pids $(echo "$apps" | tr '\n' ' ')); not starting"
        exit 4
    fi
}

selected() {
    [[ ${#SELECTED[@]} -eq 0 ]] || [[ " ${SELECTED[*]} " =~ " $1 " ]]
}

begin_phase() {
    # begin_phase <phase> <device>: the marker check, the room check, and the start line.
    PHASE="$1"
    PHASE_DEVICE="$2"
    local marker="$PHASE"
    ((SMOKE)) && marker=smoke
    if [[ ! -f "$DATA_DIR/review_markers/$marker.ok" ]]; then
        log "e00777_phases.sh: no review marker $DATA_DIR/review_markers/$marker.ok; stopping"
        exit 5
    fi
    wait_for_room
    [[ "$PHASE_DEVICE" == GPU ]] && check_gpu_free
    PHASE_START="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "== $PHASE ($PHASE_DEVICE) from $PHASE_START" | tee -a "$DATA_DIR/run_log.txt"
}

end_phase() {
    local end seconds
    end="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    seconds=$(($(date -d "$end" +%s) - $(date -d "$PHASE_START" +%s)))
    echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$end,$seconds,ok" >>"$TIME_LOG"
    echo "== $PHASE done in $seconds s" | tee -a "$DATA_DIR/run_log.txt"
    PHASE_START=""
}

step() {
    # step <script> [arguments...]: one CPU step in its own scope, with the GPU hidden.
    local status
    set +e
    CUDA_VISIBLE_DEVICES="" systemd-run --user --scope --quiet -p MemoryMax="$CAP" \
        -p MemorySwapMax=0 -p OOMPolicy=continue \
        "$PY" "$EXP_DIR/$1" "${@:2}" 2>&1 | tee -a "$DATA_DIR/run_log.txt"
    status="${PIPESTATUS[0]}"
    set -e
    finish "$status"
}

finish() {
    if [[ "$1" == 5 ]]; then
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,hash-mismatch" \
            >>"$TIME_LOG"
        log "e00777_phases.sh: $PHASE: a file differs from its review marker's hash; stopping"
        exit 5
    fi
    if [[ "$1" == 7 ]]; then
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,reproduction-stop" \
            >>"$TIME_LOG"
        log "e00777_phases.sh: R2 misses PM30 beyond the stop threshold; stopping; tell the manager"
        exit 7
    fi
    if [[ "$1" == 8 ]]; then
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,budget-stop" \
            >>"$TIME_LOG"
        log "e00777_phases.sh: $PHASE hit the stop line of 15.0 GPU-process-hours; ask the manager"
        exit 8
    fi
    [[ "$1" == 0 ]] || false
}

pair() {
    # pair "<fit arguments A>" "<fit arguments B>": two GPU fit processes at once.
    local a=($1) b=($2) pid_a pid_b status_a status_b
    systemd-run --user --scope --quiet -p MemoryMax="$CAP" -p MemorySwapMax=0 \
        -p OOMPolicy=continue "$PY" "$EXP_DIR/e00777_fit.py" "${a[@]}" \
        >>"$DATA_DIR/run_log.txt" 2>&1 &
    pid_a=$!
    systemd-run --user --scope --quiet -p MemoryMax="$CAP" -p MemorySwapMax=0 \
        -p OOMPolicy=continue "$PY" "$EXP_DIR/e00777_fit.py" "${b[@]}" \
        >>"$DATA_DIR/run_log.txt" 2>&1 &
    pid_b=$!
    set +e
    wait "$pid_a"
    status_a=$?
    wait "$pid_b"
    status_b=$?
    set -e
    log "e00777_phases.sh: fit ${a[*]} exited $status_a; fit ${b[*]} exited $status_b"
    if [[ "$status_a" == 5 || "$status_b" == 5 ]]; then
        finish 5
    fi
    if [[ "$status_a" == 8 || "$status_b" == 8 ]]; then
        finish 8
    fi
    finish $((status_a | status_b))
}

project() {
    # project <arm> <arm>: refuse the pair when the projection crosses the stop line.
    ((SMOKE)) && return 0
    step e00777_ledger.py --smoke-ledger "$SMOKE_DIR/gpu_ledger.csv" "$@"
}

skipped() {
    log "e00777_phases.sh: phase $1 has no code yet; skipped"
}

if ((!SMOKE)) && selected tolerances; then
    begin_phase tolerances CPU
    step e00777_tolerances.py
    end_phase
fi

if ((SMOKE)); then
    begin_phase smoke CPU
    step e00777_quadrature.py
    step e00777_capacity.py --stage selftest
    step e00777_capacity_known_answer.py --synthetic
    step e00777_fit.py --check two-refits --smoke
    end_phase
fi

if selected saturation; then
    begin_phase saturation CPU
    step e00777_capacity.py --stage saturation "${SMOKE_FLAG[@]}"
    end_phase
fi

if selected known_answer; then
    begin_phase known_answer CPU
    step e00777_capacity_known_answer.py "${SMOKE_FLAG[@]}"
    step e00777_capacity.py --stage gates "${SMOKE_FLAG[@]}"
    end_phase
fi

if ((SMOKE)); then
    begin_phase margin_identity GPU
    pair "--arm TA --check margin-identity ${FIT[*]}" "--arm R2 ${FIT[*]}"
    end_phase
fi

if selected identifiability; then
    begin_phase identifiability GPU
    pair "--arm D --variant unplanted ${REFIT_1[*]}" "--arm E --variant unplanted ${REFIT_1[*]}"
    step e00777_identifiability.py --stage select
    PLANTS="$("$PY" -c 'import json, sys; print(" ".join(json.load(open(sys.argv[1]))["plant_args"]))' \
        "$DATA_DIR/identifiability/plants.json")"
    if [[ -n "$PLANTS" ]]; then
        pair "--arm D --variant planted --plant $PLANTS ${REFIT_1[*]}" \
            "--arm E --variant planted --plant $PLANTS ${REFIT_1[*]}"
    fi
    pair "--arm C --variant c_start1 ${REFIT_1[*]}" \
        "--arm C --variant c_start2 --second-start ${REFIT_1[*]}"
    step e00777_identifiability.py --stage compare
    end_phase
fi

if selected fit_R2_TA; then
    begin_phase fit_R2_TA GPU
    project R2 TA
    if ((SMOKE)); then
        pair "--arm TA ${FIT[*]}" "--arm C ${FIT[*]}"
        pair "--arm R2 $ONE" "--arm TA $ONE"
        pair "--arm R2 --variant repeat ${FIT[*]}" "--arm C --variant repeat ${FIT[*]}"
        step e00777_fit.py --check repeat --arm R2 "${FIT[@]}"
        step e00777_fit.py --check repeat --arm C "${FIT[@]}"
    else
        pair "--arm R2" "--arm TA"
    fi
    end_phase
fi

if ((!SMOKE)) && selected reproduce; then
    begin_phase reproduce CPU
    step e00777_reproduce.py
    end_phase
fi

if selected estimates; then
    begin_phase estimates CPU
    step e00777_capacity.py --stage estimates "${SMOKE_FLAG[@]}"
    end_phase
fi

if selected fit_F_E; then
    begin_phase fit_F_E GPU
    project F E
    pair "--arm F ${FIT[*]}" "--arm E ${FIT[*]}"
    if ((SMOKE)); then pair "--arm F $ONE" "--arm E $ONE"; fi
    end_phase
fi

if selected fit_D_C; then
    begin_phase fit_D_C GPU
    project D C
    if ((SMOKE)); then
        pair "--arm D ${FIT[*]}" "--arm C --variant smoke_d_c ${FIT[*]}"
        pair "--arm D $ONE" "--arm C $ONE"
    else
        pair "--arm D" "--arm C"
    fi
    end_phase
fi


if selected predict_pb; then
    begin_phase predict_pb CPU
    if ((SMOKE)); then
        step e00777_predict_pb.py --smoke --sites "$SITE" --seeds 100 101
    else
        step e00777_predict_pb.py
    fi
    end_phase
fi

for phase in export score charts; do
    if selected "$phase"; then skipped "$phase"; fi
done

if selected deliverable; then
    begin_phase deliverable CPU
    step e00777_capacity.py --stage deliverable "${SMOKE_FLAG[@]}"
    end_phase
fi
PHASE=done
echo "e00777_phases.sh: every selected phase finished" | tee -a "$DATA_DIR/run_log.txt"
