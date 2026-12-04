#!/usr/bin/env bash
# Run experiment 754's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00754-primary-demand-seed-spread-training-settings/run_e00754.sh [--smoke] [PHASE...]
#
# The phases, in order: smoke, gate, fit_heldin, fit_heldout, fit_pf, score, checks, charts. With
# no PHASE arguments the script runs every phase from the first that has not finished; with
# arguments it runs only those phases, in the order given.
#
# Review markers: a phase starts only when <data folder>/review_markers/<phase>.ok exists
# (exit code 5 otherwise). The marker of `smoke` records the Opus code review of these scripts, the
# marker of `gate` the review of the smoke test's output, and the marker of every later phase the
# manager's go for it. Each fit phase also needs a passing gate.json made with the current code
# (e00754_gate.py --verify; exit code 11 otherwise), unless E00754_CONTROL_REFIT_ALL=1 is set
# after a failed gate: arm C then refits seeds 0 to 2 at all four held-in refits as well, and
# gate.json (passed: false) only has to exist.
#
# smoke runs every arm (C, CD, LQ, PF) for 1 epoch per stage at 2025-11 with seeds 0 and 1 into
# .claude/scratch/754-smoke, then the scorer, the checks, and the charts on those files with the
# scores suppressed, and checks the history files and time-log lines. It writes no score.
# gate runs `e00754_train.py --selftest`, refits arm C's seeds 0 to 2 at 2026-04, then runs
# e00754_gate.py, which exits with code 10 on failure (this script then stops with code 10).
# The fit phases run two processes at once, because the chain's checks file locks one refit of an
# arm at a time: process A runs arm C at the four held-in refits (seeds 3 to 19), then LQ at 2025-11
# and 2026-02; process B runs CD at the four, then LQ at 2026-04 and 2026-06. fit_heldout: A runs C
# then LQ at 2026-08 (seeds 0 to 9), B runs CD. fit_pf: A runs PF at 2025-11, B at 2026-04.
#
# Time log: every chain step appends one GPU line to <data folder>/time_log.csv
# (phase,device,start_utc,end_utc,seconds,peak_rss_kb,status); the chain refuses to start a step
# once those lines sum to 10.5 hours (exit code 8, and this script stops with code 8). Each phase
# appends one line of its own (device GPU-phase or CPU), which the GPU sum ignores. A Python
# script's own failure exits with code 9 and writes its exception and traceback to
# <data folder>/failures/. Any other failed phase exits with code 3. Every Python step runs with
# one BLAS thread, in its own memory-capped systemd scope, pinned with taskset.

set -Eeuo pipefail
on_error() {
    local message="run_e00754.sh: phase ${PHASE:-setup} failed"
    echo "$message" >&2
    if [[ -n "${DATA_DIR:-}" && -d "$DATA_DIR" ]]; then
        echo "$message" >>"$DATA_DIR/run_log.txt"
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
SLUG="00754-primary-demand-seed-spread-training-settings"
CORES_A="${CORES_A:-8-9}"
CORES_B="${CORES_B:-10-11}"
CORES_CPU="${CORES_CPU:-8-11}"

: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the internal data folder}"
export DATA_PATH_INTERNAL
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
export MLFLOW_DISABLE_AGENT_HINT=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$REPO"
# Only the experiment folders this experiment imports (pythonpath_folders.txt): every folder of the
# repository together make PYTHONPATH about 115 kB, too long for the child processes to start.
PYTHONPATH="$(sed "s|^|$PWD/ml-experiments/|; s|\$|/:|" "$(dirname "${BASH_SOURCE[0]:-$0}")/pythonpath_folders.txt" | tr -d '\n')${PYTHONPATH:-}"
export PYTHONPATH

SMOKE=0
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=1
    shift
fi
if ((SMOKE)); then
    DATA_DIR="$REPO/.claude/scratch/754-smoke"
    export E00754_DATA_DIR="$DATA_DIR"
    export E00754_SMOKE_EPOCHS=1
else
    DATA_DIR="$DATA_PATH_INTERNAL/ml-experiments/$SLUG"
    unset E00754_DATA_DIR E00754_SMOKE_EPOCHS
fi
export E00754_DATA_DIR="$DATA_DIR"
case "$DATA_DIR" in *754*) ;; *) echo "data folder $DATA_DIR must contain 754"; exit 1 ;; esac
case "$DATA_DIR" in */00667-*|*/00677-*|*/00704-*) echo "data folder is under an earlier experiment"; exit 1 ;; esac

CAP_SCORE=12G
CAP_CHARTS=8G
mkdir -p "$DATA_DIR/logs" "$DATA_DIR/scores"
TIME_LOG="$DATA_DIR/time_log.csv"
[[ -f "$TIME_LOG" ]] || echo "phase,device,start_utc,end_utc,seconds,peak_rss_kb,status" >"$TIME_LOG"
PY=("$REPO/.venv/bin/python")
CHAIN="$EXP_DIR/e00754_chain.sh"

{
    echo "run started $(date -u +%Y-%m-%dT%H:%M:%SZ), smoke=$SMOKE"
    echo "commit $(git -C "$REPO" rev-parse HEAD)"
    dirty="$(git -C "$REPO" status --porcelain -- . ':!.claude/scratch')"
    if [[ -z "$dirty" ]]; then
        echo "working tree clean (outside .claude/scratch)"
    else
        echo "working tree NOT clean; diff sha256 $(git -C "$REPO" diff HEAD | sha256sum | cut -d' ' -f1)"
    fi
    for script in "$EXP_DIR"/*.py "$EXP_DIR"/*.sh; do
        echo "sha256 $(sha256sum "$script" | cut -d' ' -f1) $(basename "$script")"
    done
} | tee -a "$DATA_DIR/run_log.txt"

log() {
    echo "$1" >&2
    echo "$1" >>"$DATA_DIR/run_log.txt"
}

gpu_hours() {
    awk -F, '$2 == "GPU" { s += $5 } END { printf "%.3f", s / 3600 }' "$TIME_LOG"
}

check_marker() {
    if [[ ! -f "$DATA_DIR/review_markers/$PHASE.ok" ]]; then
        log "run_e00754.sh: no review marker $DATA_DIR/review_markers/$PHASE.ok; stopping"
        exit 5
    fi
}

check_gate() {
    # A fit phase needs a passing gate.json made with the current code (or, after a failed gate,
    # E00754_CONTROL_REFIT_ALL=1 and an existing gate.json).
    if [[ "${E00754_CONTROL_REFIT_ALL:-0}" == 1 && -f "$DATA_DIR/gate.json" ]]; then
        CONTROL_SEEDS="$(seq -s ' ' 0 19)"
        export E00754_REQUIRE_GATE=0
        return
    fi
    if ! "${PY[@]}" "$EXP_DIR/e00754_gate.py" --verify; then
        log "run_e00754.sh: a fit phase refuses to start: gate.json is missing, failed, or stale"
        echo "$PHASE,GPU-phase,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,no gate" >>"$TIME_LOG"
        exit 11
    fi
    CONTROL_SEEDS="$(seq -s ' ' 3 19)"
    export E00754_REQUIRE_GATE=1
}

finish_phase() {
    local device="$1" start="$2" end seconds
    end="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    seconds=$(($(date -d "$end" +%s) - $(date -d "$start" +%s)))
    echo "$PHASE,$device,$start,$end,$seconds,,ok" >>"$TIME_LOG"
    PHASE_START=""
    echo "== $PHASE done in $seconds s; GPU lines sum to $(gpu_hours) h" | tee -a "$DATA_DIR/run_log.txt"
}

stop_on() {
    # stop_on <exit code>: stop the run with a code that names the failure.
    local status="$1"
    ((status == 0)) && return 0
    case "$status" in
    8) log "run_e00754.sh: phase $PHASE stopped at the GPU budget ($(gpu_hours) h logged)"
       echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,budget" >>"$TIME_LOG"; exit 8 ;;
    11) log "run_e00754.sh: a chain refused to start without a passing gate.json"
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,no gate" >>"$TIME_LOG"; exit 11 ;;
    10) log "run_e00754.sh: the replay gate failed; see $DATA_DIR/gate.json"
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,gate failed" >>"$TIME_LOG"; exit 10 ;;
    esac
    log "run_e00754.sh: a script in phase $PHASE exited with code $status"
    on_error
}

python_step() {
    # python_step <cores> <memory cap> <log file> <script> [arguments...]: one memory-capped, pinned process.
    local cores="$1" cap="$2" log_file="$3" script="$4"
    shift 4
    trap - ERR
    set +e
    systemd-run --user --scope --quiet -p MemoryMax="$cap" -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c "$cores" "${PY[@]}" "$EXP_DIR/$script" "$@" 2>&1 | tee -a "$log_file" "$DATA_DIR/run_log.txt"
    local status="${PIPESTATUS[0]}"
    set -e
    trap on_error ERR
    return "$status"
}

chain_run() {
    # chain_run <cores> <seeds> <arm> <refit>...: arm at each refit, one after the other.
    local cores="$1" seeds="$2" arm="$3"
    shift 3
    local refit
    for refit in "$@"; do
        CORES="$cores" SEEDS="$seeds" "$CHAIN" "$arm" "$refit" || return $?
    done
}

two_processes() {
    # two_processes <A command> <B command>: run two shell functions at once; stop on the first bad code.
    local pids=() statuses=() pid status
    (trap - ERR; set +e; "$1") &
    pids+=("$!")
    (trap - ERR; set +e; "$2") &
    pids+=("$!")
    for pid in "${pids[@]}"; do
        status=0
        wait "$pid" || status=$?
        statuses+=("$status")
    done
    for status in "${statuses[@]}"; do ((status == 8)) && stop_on 8; done
    for status in "${statuses[@]}"; do ((status == 11)) && stop_on 11; done
    for status in "${statuses[@]}"; do stop_on "$status"; done
}

start_phase() {
    PHASE="$1"
    PHASE_DEVICE="$2"
    check_marker
    PHASE_START="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "== $PHASE ($PHASE_DEVICE) from $PHASE_START" | tee -a "$DATA_DIR/run_log.txt"
}

phase_smoke() {
    start_phase smoke GPU-phase
    local status=0 arm
    python_step "$CORES_A" 16G "$DATA_DIR/logs/smoke.log" e00754_train.py --selftest || status=$?
    stop_on "$status"
    for arm in C CD LQ PF; do
        CORES="$CORES_A" SEEDS="0 1" "$CHAIN" "$arm" 2025-11 2>&1 | tee -a "$DATA_DIR/logs/smoke.log" || status=${PIPESTATUS[0]}
        stop_on "$status"
        for stage in step2 ft; do
            [[ -s "$DATA_DIR/arms/$arm/history/$stage/2025-11_s1.json" ]] || { log "smoke: no $stage history for arm $arm"; on_error; }
        done
        [[ "$arm" == PF ]] || [[ -s "$DATA_DIR/arms/$arm/history/pre/2025-11_s1.json" ]] || { log "smoke: no pre history for arm $arm"; on_error; }
    done
    [[ "$(grep -c ',ok$' "$TIME_LOG")" -ge 15 ]] || { log "smoke: fewer than 15 ok time-log lines"; on_error; }
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/smoke.log" e00754_score.py --smoke --pf \
        --refits 2025-11 --seeds 2 --resamples 300 --draws 50 || status=$?
    stop_on "$status"
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/smoke.log" e00754_checks.py --smoke \
        --refits 2025-11 --resamples 300 || status=$?
    stop_on "$status"
    python_step "$CORES_CPU" "$CAP_CHARTS" "$DATA_DIR/logs/smoke.log" e00754_charts.py --smoke \
        --loss-refit 2025-11 --out-dir "$DATA_DIR/svg" || status=$?
    stop_on "$status"
    finish_phase GPU-phase "$PHASE_START"
}

phase_gate() {
    start_phase gate GPU-phase
    local status=0
    python_step "$CORES_A" 16G "$DATA_DIR/logs/gate.log" e00754_train.py --selftest || status=$?
    stop_on "$status"
    E00754_REQUIRE_GATE=0 chain_run "$CORES_A" "0 1 2" C 2026-04 2>&1 | tee -a "$DATA_DIR/logs/gate.log" \
        || status=${PIPESTATUS[0]}
    stop_on "$status"
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/gate.log" e00754_gate.py || status=$?
    stop_on "$status"
    finish_phase GPU-phase "$PHASE_START"
}

HELD_IN_REFITS=(2025-11 2026-02 2026-04 2026-06)

phase_fit_heldin() {
    start_phase fit_heldin GPU-phase
    check_gate
    process_a() { chain_run "$CORES_A" "$CONTROL_SEEDS" C "${HELD_IN_REFITS[@]}" && chain_run "$CORES_A" "$(seq -s ' ' 0 19)" LQ 2025-11 2026-02; }
    process_b() { chain_run "$CORES_B" "$(seq -s ' ' 0 19)" CD "${HELD_IN_REFITS[@]}" && chain_run "$CORES_B" "$(seq -s ' ' 0 19)" LQ 2026-04 2026-06; }
    two_processes process_a process_b
    finish_phase GPU-phase "$PHASE_START"
}

phase_fit_heldout() {
    start_phase fit_heldout GPU-phase
    check_gate
    local seeds
    seeds="$(seq -s ' ' 0 9)"
    process_a() { chain_run "$CORES_A" "$seeds" C 2026-08 && chain_run "$CORES_A" "$seeds" LQ 2026-08; }
    process_b() { chain_run "$CORES_B" "$seeds" CD 2026-08; }
    two_processes process_a process_b
    finish_phase GPU-phase "$PHASE_START"
}

phase_fit_pf() {
    start_phase fit_pf GPU-phase
    check_gate
    local seeds
    seeds="$(seq -s ' ' 0 9)"
    process_a() { chain_run "$CORES_A" "$seeds" PF 2025-11; }
    process_b() { chain_run "$CORES_B" "$seeds" PF 2026-04; }
    two_processes process_a process_b
    finish_phase GPU-phase "$PHASE_START"
}

phase_score() {
    start_phase score CPU
    local status=0
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/score.log" e00754_score.py --pf || status=$?
    stop_on "$status"
    finish_phase CPU "$PHASE_START"
}

phase_checks() {
    start_phase checks CPU
    local status=0
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/checks.log" e00754_checks.py || status=$?
    stop_on "$status"
    finish_phase CPU "$PHASE_START"
}

phase_charts() {
    start_phase charts CPU
    local status=0
    python_step "$CORES_CPU" "$CAP_CHARTS" "$DATA_DIR/logs/charts.log" e00754_charts.py || status=$?
    stop_on "$status"
    finish_phase CPU "$PHASE_START"
}

PHASES=(smoke gate fit_heldin fit_heldout fit_pf score checks charts)
if (($# > 0)); then PHASES=("$@"); fi
if ((SMOKE)); then PHASES=(smoke); fi
for phase in "${PHASES[@]}"; do
    "phase_$phase"
done
PHASE=done
echo "run_e00754.sh: every requested phase finished" | tee -a "$DATA_DIR/run_log.txt"
