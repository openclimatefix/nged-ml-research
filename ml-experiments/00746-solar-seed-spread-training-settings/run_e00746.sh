#!/usr/bin/env bash
# Run experiment 746's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00746-solar-seed-spread-training-settings/run_e00746.sh [--smoke]
#
# The phases, in order: gate, fit_constant, fit_cosine, fit_short, fit_low, fit_large, score,
# charts. Before a phase starts, the script checks for <data folder>/review_markers/<phase>.ok and
# refuses to start the phase without it (exit 5).
#
# gate runs e00746_fit.py --selftest, fits the constant run's seeds 0 to 2 at the three refits
# (one process), then runs
# e00746_gate.py, which compares arm B with experiment 742's stored arm IX fits and exits with
# code 10 if any differs by more than 1e-5 of capacity; this script then stops with code 10. Each
# fit phase runs two worker processes at once, one with the run's even seeds on cores 8-11 and one
# with its odd seeds on cores 12-15, each in its own memory-capped systemd scope; the fit script
# skips any fit already finished with the same inputs and settings, so the gate's three seeds are
# not refitted. The GPU is shared with another experiment, so the script does not wait for an
# empty GPU; it runs at most two GPU processes, and each fit process caps its own GPU memory at
# 12 GB.
#
# Each fit appends a GPU line to <data folder>/time_log.csv. A fit script stops before its next
# fit once those lines sum to 6 GPU-process-hours (exit code 8), and this script then stops with
# code 8. Each phase appends one line (phase, device, start and end in UTC, seconds, peak resident
# memory in KB, status); a fit phase's line has device GPU-phase (its wall time, both workers),
# so it does not enter the GPU sum. A fit outside the gate phase refuses to start, and this script
# stops with code 11, when gate.json is missing, failed, or holds a fingerprint other than the
# constant run's current one. Any other failed phase exits with code 3. A Python script's own
# failure exits with code 9 and writes its exception and traceback to <data folder>/failures/.
# Every Python step runs with one BLAS thread.
#
# --smoke runs every phase once on validation-period rows only, as experiment 743's smoke test
# did: one farm (SMOKE_SITE, default F), the 00 UTC runs 2025-07-01 to 2025-10-03, one refit on
# 2025-10-01 (forecast origins 2025-10-01 to 2025-10-03, valid before 2025-10-18, before the
# backtest year), two epochs, seeds 0 and 1 in every run, and a few hundred resamples. Experiment
# 742 stored no fit on those rows, so the smoke gate fits experiment 742's own loop on the same rows
# and compares arm B with it (e00746_gate.py --recompute). Its data folder is
# .claude/scratch/746-smoke, the charts' SVGs go to its svg/ folder, and it reads the review
# markers there.

set -Eeuo pipefail
on_error() {
    local message="run_e00746.sh: phase ${PHASE:-setup} failed"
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
SLUG="00746-solar-seed-spread-training-settings"
CORES="8-15"
WORKER_CORES=("8-11" "12-15")

: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the internal data folder}"
export DATA_PATH_INTERNAL
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
export MLFLOW_DISABLE_AGENT_HINT=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$E666_DIR:$E742_DIR:$EXP_DIR"
unset E00742_DATA_DIR

SMOKE=0
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=1
fi

if ((SMOKE)); then
    DATA_DIR="$REPO/.claude/scratch/746-smoke"
    export E00746_DATA_DIR="$DATA_DIR"
    SMOKE_SITE="${SMOKE_SITE:-F}"
    SLICE=(--sites "$SMOKE_SITE" --init-from 2025-07-01 --init-to 2025-10-03)
    FIT=(--refits 2025-10-01 --epochs 2 "${SLICE[@]}")
    GATE_SEEDS=(0 1)
    GATE=(--recompute --refits 2025-10-01 --seeds 0 1 --epochs 2 "${SLICE[@]}")
    declare -A RUN_SEEDS=([constant]="0 1" [cosine]="0 1" [short]="0 1" [low]="0 1" [large]="0 1")
    SCORE=(--smoke --seeds 0 1 --refits 2025-10-01 --resamples 300 --seed-draws 50)
    CHART=(--refit 2025-10-01 --refits 2025-10-01 --loss-seeds 0 1 --seeds 0 1
        --site "$SMOKE_SITE" --day 2025-10-03 --out-dir "$DATA_DIR/svg")
else
    DATA_DIR="$DATA_PATH_INTERNAL/ml-experiments/$SLUG"
    unset E00746_DATA_DIR
    FIT=()
    GATE_SEEDS=(0 1 2)
    GATE=()
    declare -A RUN_SEEDS=(
        [constant]="$(seq -s ' ' 0 39)"
        [cosine]="$(seq -s ' ' 0 39)"
        [short]="$(seq -s ' ' 0 19)"
        [low]="$(seq -s ' ' 0 19)"
        [large]="$(seq -s ' ' 0 19)"
    )
    SCORE=()
    CHART=()
fi

# Memory caps. Experiment 743's fits peaked at 4.4 GB resident, and the scoring is planned to stay
# under 8 GB; each cap leaves a factor of about two to spare. Two fit workers run at once.
CAP_FIT=10G
CAP_SCORE=16G
CAP_CHARTS=8G

mkdir -p "$DATA_DIR/logs"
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
    for script in "$EXP_DIR"/*.py "$EXP_DIR"/run_e00746.sh; do
        echo "sha256 $(sha256sum "$script" | cut -d' ' -f1) $(basename "$script")"
    done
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

gpu_hours() {
    # The time log's GPU lines (one per fit), summed, in hours.
    awk -F, '$2 == "GPU" { s += $5 } END { printf "%.3f", s / 3600 }' "$TIME_LOG"
}

check_marker() {
    if [[ ! -f "$DATA_DIR/review_markers/$PHASE.ok" ]]; then
        log "run_e00746.sh: no review marker $DATA_DIR/review_markers/$PHASE.ok; stopping"
        exit 5
    fi
}

finish_phase() {
    # finish_phase <device> <start> <peak KB>: write the phase's time-log line.
    local device="$1" start="$2" peak="$3" end seconds
    end="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    seconds=$(($(date -d "$end" +%s) - $(date -d "$start" +%s)))
    echo "$PHASE,$device,$start,$end,$seconds,$peak,ok" >>"$TIME_LOG"
    PHASE_START=""
    echo "== $PHASE done in $seconds s, peak $peak KB; GPU lines sum to $(gpu_hours) h" \
        | tee -a "$DATA_DIR/run_log.txt"
}

python_step() {
    # python_step <cores> <memory cap> <peak file> <log file> <script> [arguments...]
    # Run one Python script in its own memory-capped scope; return its exit code.
    local cores="$1" cap="$2" peak_file="$3" log_file="$4" script="$5"
    shift 5
    trap - ERR
    set +e
    systemd-run --user --scope --quiet -p MemoryMax="$cap" -p MemorySwapMax=0 \
        -p OOMPolicy=continue \
        taskset -c "$cores" /usr/bin/time -f "%M" -o "$peak_file" \
        "${PY[@]}" "$EXP_DIR/$script" "$@" 2>&1 | tee -a "$log_file" "$DATA_DIR/run_log.txt"
    local status="${PIPESTATUS[0]}"
    set -e
    trap on_error ERR
    return "$status"
}

stop_on() {
    # stop_on <exit code>: stop the run with a code that names the failure.
    local status="$1"
    if ((status == 0)); then
        return 0
    fi
    rm -f "$DATA_DIR"/.peak.*
    if ((status == 8)); then
        log "run_e00746.sh: phase $PHASE stopped at the GPU budget ($(gpu_hours) h logged)"
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,budget" \
            >>"$TIME_LOG"
        exit 8
    fi
    if ((status == 11)); then
        log "run_e00746.sh: a fit refused to start: $DATA_DIR/gate.json is missing, failed, or stale"
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,no gate" \
            >>"$TIME_LOG"
        exit 11
    fi
    if ((status == 10)); then
        log "run_e00746.sh: the reproducibility gate failed; see $DATA_DIR/gate.json"
        echo "$PHASE,$PHASE_DEVICE,$PHASE_START,$(date -u +%Y-%m-%dT%H:%M:%SZ),,,gate failed" \
            >>"$TIME_LOG"
        exit 10
    fi
    log "run_e00746.sh: a script in phase $PHASE exited with code $status"
    on_error
}

run_phase() {
    # run_phase <phase> <device> <memory cap> <script> [arguments...]: one process on cores 8-15.
    PHASE="$1"
    local device="$2" cap="$3" script="$4" status=0
    shift 4
    check_marker
    PHASE_START="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    PHASE_DEVICE="$device"
    local peak_file
    peak_file="$(mktemp -p "$DATA_DIR" ".peak.XXXXXX")"
    echo "== $PHASE ($device, cap $cap) from $PHASE_START" | tee -a "$DATA_DIR/run_log.txt"
    python_step "$CORES" "$cap" "$peak_file" "$DATA_DIR/logs/$PHASE.log" "$script" "$@" \
        || status=$?
    stop_on "$status"
    local peak
    peak="$(tail -n 1 "$peak_file")"
    rm -f "$peak_file"
    finish_phase "$device" "$PHASE_START" "$peak"
}

run_gate() {
    # The gate phase: run the fit script's selftest, fit the constant run's gate seeds, then
    # compare arm B with the reference.
    PHASE=gate
    local status=0
    check_marker
    PHASE_START="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    PHASE_DEVICE=GPU-phase
    local peak_test peak_fit peak_gate
    peak_test="$(mktemp -p "$DATA_DIR" ".peak.XXXXXX")"
    peak_fit="$(mktemp -p "$DATA_DIR" ".peak.XXXXXX")"
    peak_gate="$(mktemp -p "$DATA_DIR" ".peak.XXXXXX")"
    echo "== gate (GPU-phase, cap $CAP_FIT) from $PHASE_START" | tee -a "$DATA_DIR/run_log.txt"
    python_step "$CORES" "$CAP_FIT" "$peak_test" "$DATA_DIR/logs/gate.log" e00746_fit.py \
        --selftest || status=$?
    stop_on "$status"
    python_step "$CORES" "$CAP_FIT" "$peak_fit" "$DATA_DIR/logs/gate.log" e00746_fit.py \
        --run constant --seeds "${GATE_SEEDS[@]}" --worker gate "${FIT[@]}" || status=$?
    stop_on "$status"
    python_step "$CORES" "$CAP_FIT" "$peak_gate" "$DATA_DIR/logs/gate.log" e00746_gate.py \
        "${GATE[@]}" || status=$?
    stop_on "$status"
    local peak
    peak="$(sort -n "$peak_test" "$peak_fit" "$peak_gate" | tail -n 1)"
    rm -f "$peak_test" "$peak_fit" "$peak_gate"
    finish_phase GPU-phase "$PHASE_START" "$peak"
}

run_fit_phase() {
    # run_fit_phase <run>: two workers at once, even seeds on cores 8-11, odd on 12-15.
    local run="$1"
    PHASE="fit_$run"
    check_marker
    PHASE_START="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    PHASE_DEVICE=GPU-phase
    local even=() odd=() seed
    for seed in ${RUN_SEEDS[$run]}; do
        if ((seed % 2 == 0)); then even+=("$seed"); else odd+=("$seed"); fi
    done
    echo "== $PHASE (two workers, cap $CAP_FIT each) from $PHASE_START" \
        | tee -a "$DATA_DIR/run_log.txt"
    local pids=() peaks=() worker=0 name
    for name in even odd; do
        local -n chosen="$name"
        if ((${#chosen[@]} == 0)); then
            worker=$((worker + 1))
            continue
        fi
        local peak_file
        peak_file="$(mktemp -p "$DATA_DIR" ".peak.XXXXXX")"
        peaks+=("$peak_file")
        python_step "${WORKER_CORES[$worker]}" "$CAP_FIT" "$peak_file" \
            "$DATA_DIR/logs/${PHASE}_$name.log" e00746_fit.py --run "$run" \
            --seeds "${chosen[@]}" --worker "$name" "${FIT[@]}" &
        pids+=("$!")
        worker=$((worker + 1))
        unset -n chosen
    done
    local statuses=() pid status
    for pid in "${pids[@]}"; do
        status=0
        wait "$pid" || status=$?
        statuses+=("$status")
    done
    for status in "${statuses[@]}"; do
        if ((status == 8)); then stop_on 8; fi
    done
    for status in "${statuses[@]}"; do
        stop_on "$status"
    done
    local peak
    peak="$(sort -n "${peaks[@]}" | tail -n 1)"
    rm -f "${peaks[@]}"
    finish_phase GPU-phase "$PHASE_START" "$peak"
}

run_gate
for run in constant cosine short low large; do
    run_fit_phase "$run"
done
log "run_e00746.sh: the fits' GPU lines sum to $(gpu_hours) GPU-process-hours"
run_phase score CPU "$CAP_SCORE" e00746_score.py "${SCORE[@]}"
cp "$DATA_DIR/logs/score.log" "$DATA_DIR/scores/score_report.txt"
run_phase charts CPU "$CAP_CHARTS" e00746_charts.py "${CHART[@]}"
PHASE=done
echo "run_e00746.sh: every phase finished" | tee -a "$DATA_DIR/run_log.txt"
