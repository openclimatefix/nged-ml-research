#!/usr/bin/env bash
# Run experiment 759's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00759-primary-level-following-persistent-steps-part-1/run_e00759.sh [--smoke] [PHASE...]
#
# The phases, in order: smoke, gallery, gate, fit_first, interim, fit_p0_new, fit_rest, fit_p1l,
# banks, score_dev, reach, sealed_fit, sealed_score, charts. With no PHASE arguments the script runs
# every phase in that order; with arguments it runs only those phases, in the order given.
#
# Review markers: a phase starts only when <data folder>/review_markers/<phase>.ok exists (exit code 5
# otherwise). The marker of `smoke` records the Opus code review of these scripts, and the marker of
# every later phase the manager's go for it. The phases gate, fit_first, fit_p0_new, fit_rest, fit_p1l,
# and banks also need review_markers/gallery.ok, which the session writes after the gallery plots are
# embedded in the plan (exit 5). Each fit phase also needs a passing gate.json made with the current
# code (e00759_gate.py --verify; exit code 11 otherwise). The sealed phases need the sealed marker
# (review_markers/sealed_commit.txt, exit code 12 otherwise).
#
# Exit codes: 3 a phase failed, 4 futility fired, 5 a review marker is missing, 8 the GPU budget is
# reached, 9 a Python step failed (its exception is in <data folder>/failures/), 10 the reproduction
# gate failed, 11 no passing gate.json, 12 the sealed marker is refused, 13 the timing gate projects
# a total over the budget (or the step draws are too slow).
#
# smoke (1 epoch per stage, into .claude/scratch/759-smoke; it writes no score): P0 in full at 2024-11
# and P0 stages 2 and 3 at 2025-11 (seed 0), P1, P1P, and P1L at 2025-11 from experiment 754's stage-1
# state, both banks for P1 at 2025-11 with one pass, the gate script, the scorer's --smoke, the sealed
# scorer's refusal, the gallery's --check, and a deliberate failure that must exit 9 and leave a
# failure record.
# gallery: e00759_gallery.py on real rows of the 2025-11 refit (CPU only, no fit).
# gate: e00759_train.py --selftest, P0 stages 2 and 3 at 2026-04 seeds 0 to 2, then e00759_gate.py.
# fit_first: P1 and P1P at 2025-11, the timing gate, P1 and P1P at 2026-02, and (when the gate fell
# back) P0 stages 2 and 3 at 2025-11 and 2026-02.
# Time log: every chain step appends one GPU line to <data folder>/time_log.csv
# (phase,device,start_utc,end_utc,seconds,peak_rss_kb,status); the chain refuses to start a step once
# those lines sum to 9 hours (exit code 8). Each phase appends one line of its own (device GPU-phase or
# CPU), which the GPU sum ignores. Every Python step runs with one BLAS thread, in its own
# memory-capped systemd scope, pinned with taskset.

set -Eeuo pipefail
on_error() {
    local message="run_e00759.sh: phase ${PHASE:-setup} failed"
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
SLUG="00759-primary-level-following-persistent-steps-part-1"
CORES_GPU="${CORES_GPU:-16-23}"
CORES_CPU="${CORES_CPU:-16-23}"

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
PYTHONPATH="$(sed "s|^|$PWD/ml-experiments/|; s|\$|/:|" "$EXP_DIR/pythonpath_folders.txt" | tr -d '\n')${PYTHONPATH:-}"
export PYTHONPATH

SMOKE=0
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=1
    shift
fi
if ((SMOKE)); then
    DATA_DIR="$REPO/.claude/scratch/759-smoke"
    export E00759_SMOKE_EPOCHS=1
else
    DATA_DIR="$DATA_PATH_INTERNAL/ml-experiments/$SLUG"
    unset E00759_DATA_DIR E00759_SMOKE_EPOCHS
fi
export E00759_DATA_DIR="$DATA_DIR"
case "$DATA_DIR" in *759*) ;; *) echo "data folder $DATA_DIR must contain 759"; exit 1 ;; esac
case "$DATA_DIR" in */00667-*|*/00677-*|*/00704-*|*/00754-*) echo "data folder is under an earlier experiment"; exit 1 ;; esac

CAP_SCORE=8G
CAP_CHARTS=8G
CAP_GPU=16G
mkdir -p "$DATA_DIR/logs" "$DATA_DIR/scores" "$DATA_DIR/review_markers"
TIME_LOG="$DATA_DIR/time_log.csv"
[[ -f "$TIME_LOG" ]] || echo "phase,device,start_utc,end_utc,seconds,peak_rss_kb,status" >"$TIME_LOG"
PY=("$REPO/.venv/bin/python")
CHAIN="$EXP_DIR/e00759_chain.sh"
SEEDS_DEV="$(seq -s ' ' 0 9)"
SEEDS_SEALED="$(seq -s ' ' 0 4)"
DEV_NEW=(2024-11 2024-12 2025-01 2025-03)
DEV_REUSED=(2025-11 2026-02 2026-04 2026-06)
FIRST_TWO=(2025-11 2026-02)
REST_REFITS=(2024-11 2024-12 2025-01 2025-03 2026-04 2026-06)
SEALED_ALL=(2026-07 2026-08 2026-09 2026-10)
SEALED_P0=(2026-07 2026-09 2026-10)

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

PHASE_PEAK_KB=0  # the largest peak resident set (kB) of the python steps of the running phase

log() {
    echo "$1" >&2
    echo "$1" >>"$DATA_DIR/run_log.txt"
}

gpu_hours() {
    awk -F, '$2 == "GPU" { s += $5 } END { printf "%.3f", s / 3600 }' "$TIME_LOG"
}

check_marker() {
    # check_marker [extra marker]: the phase's own review marker, and the gallery marker where named.
    if [[ ! -f "$DATA_DIR/review_markers/$PHASE.ok" ]]; then
        log "run_e00759.sh: no review marker $DATA_DIR/review_markers/$PHASE.ok; stopping"
        exit 5
    fi
    case "$PHASE" in
    gate | fit_first | fit_p0_new | fit_rest | fit_p1l | banks)
        if [[ ! -f "$DATA_DIR/review_markers/gallery.ok" ]]; then
            log "run_e00759.sh: no review marker $DATA_DIR/review_markers/gallery.ok; stopping"
            exit 5
        fi
        ;;
    esac
}

check_gate() {
    # A fit phase needs a passing gate.json made with the current code.
    if ! "${PY[@]}" "$EXP_DIR/e00759_gate.py" --verify; then
        log "run_e00759.sh: a fit phase refuses to start: gate.json is missing, failed, or stale"
        echo "$PHASE,GPU-phase,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,no gate" >>"$TIME_LOG"
        exit 11
    fi
    export E00759_REQUIRE_GATE=1
}

check_sealed() {
    # The sealed phases refuse to start without an acceptable commit marker.
    if ! "${PY[@]}" -c "import e00759_common as c; c.require_sealed_marker()"; then
        log "run_e00759.sh: the sealed marker is refused"
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,sealed marker refused" >>"$TIME_LOG"
        exit 12
    fi
}

check_interim() {
    # check_interim [require]: refuse (exit 4) when the interim futility fired; with "require", also
    # refuse (exit 4) when scores/interim.json does not exist yet.
    local file="$DATA_DIR/scores/interim.json"
    if [[ -f "$file" ]] && grep -q '"fired": true' "$file"; then
        log "run_e00759.sh: the interim futility check fired ($file); phase $PHASE refuses to start"
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,futility" >>"$TIME_LOG"
        exit 4
    fi
    if [[ "${1:-}" == require && ! -f "$file" ]]; then
        log "run_e00759.sh: no $file; run the interim phase first"
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,no interim" >>"$TIME_LOG"
        exit 4
    fi
}

use_stored() {
    grep -q '"use_stored": true' "$DATA_DIR/gate.json" 2>/dev/null
}

finish_phase() {
    local device="$1" start="$2" end seconds
    end="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    seconds=$(($(date -d "$end" +%s) - $(date -d "$start" +%s)))
    echo "$PHASE,$device,$start,$end,$seconds,${PHASE_PEAK_KB/#0/},ok" >>"$TIME_LOG"
    PHASE_PEAK_KB=0
    PHASE_START=""
    echo "== $PHASE done in $seconds s; GPU lines sum to $(gpu_hours) h" | tee -a "$DATA_DIR/run_log.txt"
}

stop_on() {
    # stop_on <exit code>: stop the run with a code that names the failure.
    local status="$1"
    ((status == 0)) && return 0
    case "$status" in
    4) log "run_e00759.sh: futility fired in phase $PHASE; the verdict is not supported"
       echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,futility" >>"$TIME_LOG"; exit 4 ;;
    8) log "run_e00759.sh: phase $PHASE stopped at the GPU budget ($(gpu_hours) h logged)"
       echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,budget" >>"$TIME_LOG"; exit 8 ;;
    10) log "run_e00759.sh: the reproduction gate failed; see $DATA_DIR/gate.json"
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,gate failed" >>"$TIME_LOG"; exit 10 ;;
    11) log "run_e00759.sh: a chain refused to start without a passing gate.json"
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,no gate" >>"$TIME_LOG"; exit 11 ;;
    12) log "run_e00759.sh: the sealed marker is refused"
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,sealed marker refused" >>"$TIME_LOG"; exit 12 ;;
    13) log "run_e00759.sh: the timing gate projects a total over the budget; see the log"
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,timing gate" >>"$TIME_LOG"; exit 13 ;;
    esac
    log "run_e00759.sh: a script in phase $PHASE exited with code $status"
    on_error
}

python_step() {
    # python_step <cores> <memory cap> <log file> <script> [arguments...]: one memory-capped, pinned process.
    local cores="$1" cap="$2" log_file="$3" script="$4"
    shift 4
    trap - ERR
    set +e
    local peak_file
    peak_file="$(mktemp)"
    systemd-run --user --scope --quiet -p MemoryMax="$cap" -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c "$cores" /usr/bin/time -f %M -o "$peak_file" "${PY[@]}" "$EXP_DIR/$script" "$@" 2>&1 \
        | tee -a "$log_file" "$DATA_DIR/run_log.txt"
    local status="${PIPESTATUS[0]}" peak
    peak="$(tail -n 1 "$peak_file" 2>/dev/null)"
    rm -f "$peak_file"
    if [[ "$peak" =~ ^[0-9]+$ ]] && ((peak > PHASE_PEAK_KB)); then PHASE_PEAK_KB="$peak"; fi
    set -e
    trap on_error ERR
    return "$status"
}

chain_run() {
    # chain_run <seeds> <arm> <refit>...: the arm at each refit, one after the other (default steps).
    local seeds="$1" arm="$2"
    shift 2
    local refit
    for refit in "$@"; do
        CORES="$CORES_GPU" SEEDS="$seeds" "$CHAIN" "$arm" "$refit" || return $?
    done
}

chain_steps() {
    # chain_steps <seeds> <arm> <refit> <steps>: one arm at one refit with the named steps.
    local seeds="$1" arm="$2" refit="$3" steps="$4"
    # shellcheck disable=SC2086
    CORES="$CORES_GPU" SEEDS="$seeds" "$CHAIN" "$arm" "$refit" $steps
}

run_chain() {
    # run_chain <log file> <command...>: a chain command with its output logged; stop on its code.
    local log_file="$1" status=0
    shift
    trap - ERR
    set +e
    "$@" 2>&1 | tee -a "$log_file" "$DATA_DIR/run_log.txt"
    status="${PIPESTATUS[0]}"
    set -e
    trap on_error ERR
    stop_on "$status"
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
    local status=0 stage arm
    python_step "$CORES_GPU" "$CAP_GPU" "$DATA_DIR/logs/smoke.log" e00759_train.py --selftest || status=$?
    stop_on "$status"
    # 1. P0 in full at 2024-11 (the early-month data path, the empty-Primary guard, the month list), and
    # P0 stages 2 and 3 at 2025-11 (the gate script's smoke comparison)
    run_chain "$DATA_DIR/logs/smoke.log" chain_steps "0" P0 2024-11 "pretrain step2 fit pfit"
    run_chain "$DATA_DIR/logs/smoke.log" chain_steps "0" P0 2025-11 "step2 fit pfit"
    # 2. P1, P1P, P1L at 2025-11 from experiment 754's stage-1 state
    for arm in P1 P1P P1L; do
        run_chain "$DATA_DIR/logs/smoke.log" chain_steps "0" "$arm" 2025-11 "step2 fit pfit"
        for stage in step2 ft; do
            [[ -s "$DATA_DIR/arms/$arm/history/$stage/2025-11_s0.json" ]] || { log "smoke: no $stage history for arm $arm"; on_error; }
        done
    done
    # 3. both banks for P1, one pass each
    PASSES=0 run_chain "$DATA_DIR/logs/smoke.log" chain_steps "0" P1 2025-11 "bankt bankp"
    [[ "$(grep -c ',ok$' "$TIME_LOG")" -ge 17 ]] || { log "smoke: fewer than 17 ok time-log lines"; on_error; }
    # 4. the gate script on the smoke files (it may fail on 1-epoch fits; it must run and write gate.json)
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/smoke.log" e00759_gate.py --smoke \
        --refit 2025-11 --seeds 0 || status=$?
    [[ "$status" == 0 || "$status" == 10 ]] || stop_on "$status"
    [[ -s "$DATA_DIR/gate.json" ]] || { log "smoke: the gate script wrote no gate.json"; on_error; }
    status=0
    # 5. the scorer's smoke mode, the sealed scorer's refusal, the gallery's check
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/smoke.log" e00759_score.py --smoke || status=$?
    stop_on "$status"
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/smoke.log" e00759_sealed.py || status=$?
    [[ "$status" == 12 ]] || { log "smoke: the sealed scorer exited with $status, not 12"; on_error; }
    status=0
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/smoke.log" e00759_gallery.py --check || status=$?
    stop_on "$status"
    # 6. a deliberate failure must exit 9 and leave a failure record
    status=0
    E00759_ARM=bad python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/smoke.log" e00759_run.py \
        "00759-*/e00759_k1.py" k1 step2 || status=$?
    [[ "$status" == 9 ]] || { log "smoke: the deliberate failure exited with $status, not 9"; on_error; }
    [[ -n "$(ls "$DATA_DIR/failures" 2>/dev/null)" ]] || { log "smoke: no failure record"; on_error; }
    # 7. the time log has one line per step with device and peak memory
    awk -F, 'NR > 1 && $1 ~ /^chain_/ && ($2 != "GPU" || $6 == "") { bad = 1 } END { exit bad }' "$TIME_LOG" \
        || { log "smoke: a chain time-log line lacks its device or peak memory"; on_error; }
    finish_phase GPU-phase "$PHASE_START"
}

phase_gallery() {
    start_phase gallery CPU
    local status=0
    E00759_P0_STORED=1 python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/gallery.log" e00759_gallery.py \
        --refit 2025-11 --out-dir "$REPO/.claude/scratch/759-gallery" || status=$?
    stop_on "$status"
    finish_phase CPU "$PHASE_START"
}

phase_gate() {
    start_phase gate GPU-phase
    local status=0
    python_step "$CORES_GPU" "$CAP_GPU" "$DATA_DIR/logs/gate.log" e00759_train.py --selftest || status=$?
    stop_on "$status"
    # delete the gate refit's old P0 files (574's step2 and fit_arm skip seeds that have them) and record the start
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/gate.log" e00759_gate.py --clean || status=$?
    stop_on "$status"
    E00759_REQUIRE_GATE=0 run_chain "$DATA_DIR/logs/gate.log" chain_steps "0 1 2" P0 2026-04 "step2 fit pfit"
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/gate.log" e00759_gate.py || status=$?
    stop_on "$status"
    finish_phase GPU-phase "$PHASE_START"
}

phase_fit_first() {
    start_phase fit_first GPU-phase
    check_gate
    local status=0 refit
    run_chain "$DATA_DIR/logs/fit_first.log" chain_run "$SEEDS_DEV" P1 2025-11
    run_chain "$DATA_DIR/logs/fit_first.log" chain_run "$SEEDS_DEV" P1P 2025-11
    # the timing gate: project the total from the time log and read the per-epoch cost of the steps
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/fit_first.log" e00759_gate.py --timing || status=$?
    stop_on "$status"
    run_chain "$DATA_DIR/logs/fit_first.log" chain_run "$SEEDS_DEV" P1 2026-02
    run_chain "$DATA_DIR/logs/fit_first.log" chain_run "$SEEDS_DEV" P1P 2026-02
    if ! use_stored; then
        for refit in "${FIRST_TWO[@]}"; do
            run_chain "$DATA_DIR/logs/fit_first.log" chain_run "$SEEDS_DEV" P0 "$refit"
        done
    fi
    finish_phase GPU-phase "$PHASE_START"
}

phase_interim() {
    start_phase interim CPU
    local status=0
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/interim.log" e00759_score.py --interim \
        --refits "${FIRST_TWO[@]}" || status=$?
    stop_on "$status"
    finish_phase CPU "$PHASE_START"
}

phase_fit_p0_new() {
    start_phase fit_p0_new GPU-phase
    check_interim
    check_gate
    run_chain "$DATA_DIR/logs/fit_p0_new.log" chain_run "$SEEDS_DEV" P0 "${DEV_NEW[@]}"
    finish_phase GPU-phase "$PHASE_START"
}

phase_fit_rest() {
    start_phase fit_rest GPU-phase
    check_interim require
    check_gate
    local refit
    for refit in "${REST_REFITS[@]}"; do
        run_chain "$DATA_DIR/logs/fit_rest.log" chain_run "$SEEDS_DEV" P1 "$refit"
        run_chain "$DATA_DIR/logs/fit_rest.log" chain_run "$SEEDS_DEV" P1P "$refit"
    done
    # On the gate fallback, P0 at the two remaining reused refits. The gate's seeds 0 to 2 at 2026-04 are
    # not refitted: experiment 574's step2 and fit_arm skip a seed whose stage-2 file, saved model, and
    # forecast file already exist (e00574_fit.py lines 1036 and 983), which the gate's fit left in P0's folder.
    if ! use_stored; then
        for refit in 2026-04 2026-06; do
            run_chain "$DATA_DIR/logs/fit_rest.log" chain_run "$SEEDS_DEV" P0 "$refit"
        done
    fi
    finish_phase GPU-phase "$PHASE_START"
}

phase_fit_p1l() {
    start_phase fit_p1l GPU-phase
    check_interim
    check_gate
    if [[ -f "$DATA_DIR/review_markers/drop_p1l" ]]; then
        log "fit_p1l: skipped, the timing gate said to drop P1L"
    else
        run_chain "$DATA_DIR/logs/fit_p1l.log" chain_run "$SEEDS_DEV" P1L "${DEV_REUSED[@]}"
    fi
    finish_phase GPU-phase "$PHASE_START"
}

phase_banks() {
    start_phase banks GPU-phase
    check_interim
    check_gate
    local arm refit
    for arm in P0 P1 P1P; do
        for refit in "${DEV_REUSED[@]}"; do
            run_chain "$DATA_DIR/logs/banks.log" chain_steps "0 1 2" "$arm" "$refit" "bankt bankp"
        done
    done
    finish_phase GPU-phase "$PHASE_START"
}

phase_score_dev() {
    start_phase score_dev CPU
    check_interim require
    local status=0
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/score_dev.log" e00759_score.py || status=$?
    stop_on "$status"
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/score_dev.log" e00759_banks.py || status=$?
    stop_on "$status"
    finish_phase CPU "$PHASE_START"
}

phase_reach() {
    start_phase reach CPU
    local status=0
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/reach.log" e00759_reach.py || status=$?
    stop_on "$status"
    finish_phase CPU "$PHASE_START"
}

phase_sealed_fit() {
    start_phase sealed_fit GPU-phase
    check_gate
    check_sealed
    local refit
    for refit in "${SEALED_P0[@]}"; do
        run_chain "$DATA_DIR/logs/sealed_fit.log" chain_run "$SEEDS_SEALED" P0 "$refit"
    done
    for refit in "${SEALED_ALL[@]}"; do
        run_chain "$DATA_DIR/logs/sealed_fit.log" chain_run "$SEEDS_SEALED" P1 "$refit"
        run_chain "$DATA_DIR/logs/sealed_fit.log" chain_run "$SEEDS_SEALED" P1P "$refit"
    done
    finish_phase GPU-phase "$PHASE_START"
}

phase_sealed_score() {
    start_phase sealed_score CPU
    check_sealed
    local status=0
    python_step "$CORES_CPU" "$CAP_SCORE" "$DATA_DIR/logs/sealed_score.log" e00759_sealed.py || status=$?
    stop_on "$status"
    finish_phase CPU "$PHASE_START"
}

phase_charts() {
    start_phase charts CPU
    local status=0
    python_step "$CORES_CPU" "$CAP_CHARTS" "$DATA_DIR/logs/charts.log" e00759_charts.py || status=$?
    stop_on "$status"
    # Optimise every SVG with svgo, then fail on any file over 500 KB (the repository's size hook).
    local svg
    for svg in "$DATA_DIR"/charts/*.svg; do
        npx --yes svgo@4 --multipass --precision=1 --final-newline "$svg" 2>&1 | tee -a "$DATA_DIR/logs/charts.log" || status=$?
    done
    stop_on "$status"
    python_step "$CORES_CPU" "$CAP_CHARTS" "$DATA_DIR/logs/charts.log" e00759_charts.py --check-sizes || status=$?
    stop_on "$status"
    finish_phase CPU "$PHASE_START"
}

PHASES=(smoke gallery gate fit_first interim fit_p0_new fit_rest fit_p1l banks score_dev reach sealed_fit sealed_score charts)
if (($# > 0)); then PHASES=("$@"); fi
if ((SMOKE)); then PHASES=(smoke); fi
for phase in "${PHASES[@]}"; do
    "phase_$phase"
done
PHASE=done
echo "run_e00759.sh: every requested phase finished" | tee -a "$DATA_DIR/run_log.txt"
