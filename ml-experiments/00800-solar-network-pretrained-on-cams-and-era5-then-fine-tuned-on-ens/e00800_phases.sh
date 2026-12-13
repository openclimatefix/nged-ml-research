#!/usr/bin/env bash
# Run experiment 800's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   export CORES=<core range for taskset, for example 14-15>   # the manager assigned 26-31, the default
#   ml-experiments/00800-*/e00800_phases.sh [--smoke] [phase ...]
#
# The plan's phases, in order, and the script phases that make them up:
#
#   1  checks, power_check, known_answer   the look-ahead and unit checks, the pre-fit interval-width
#                                          measurement (writes scores/facts_power_check.json), and
#                                          the known-answer reloads of the stored A2 and E0 states
#   2  smoke                               (`--smoke`) one epoch per arm on the real device, scratch
#   3  fits_ft                             F and E0F (160 fine-tunes each)
#   4  score_dev                           D (and Y) for F, FB, E0F, E0FB; commit facts_dev.json
#   5  score_confirm                       K once for F, FB, E0F, E0FB; commit facts_confirm.json
#   6  fits_m                              M, then MF
#   7  score_dev_m, score_confirm_m        D, then K, for M, MB, MF, MFB
#
# Marker files live in <data folder>/review/<name>.json (hashes of this folder's scripts):
#
#   checks, power_check            no marker (CPU only)
#   known_answer, smoke            code_review
#   fits_ft, fits_m                smoke_review and fixed_code_review, and (fits_ft) h_committed
#   score_dev, score_confirm,
#   score_dev_m, score_confirm_m   fixed_code_review (and h_committed, which the verdict reads)
#
# `review/h_committed.json` is written by the manager once the value of h and the predicted verdict
# are committed to the plan page. It holds `h`, `predicted_verdict`, and `commit`. The script checks
# that its `h` equals the one in scores/facts_power_check.json, that the commit exists and is an
# ancestor of HEAD, and that the plan page at that commit holds exactly one registration line,
#     Registered before phase 3: h = <h to 2 decimals> points; predicted verdict: `<verdict>`.
# whose h and verdict equal the file's (the manager commits that line when h is registered; the
# pattern is REGISTRATION_PATTERN in e00800_checks.py). A scorer refuses to score block K until the
# matching facts_dev file equals the copy committed at HEAD.
#
# The script refuses to run (exit 5) unless its own sha256 equals PHASES_SH_SHA256 in
# e00800_checks.py, which the review markers cover and no fit's stamp does; editing this script
# means editing that constant.
#
# Exit codes, none equal to another: 3 a phase failed, 5 a review marker is missing or stale (or this
# script differs from PHASES_SH_SHA256), 6 the
# committed h and predicted verdict are missing, 8 a fit process hit its time budget or a stop line
# was reached, 75 the GPU is busy, 76 the GPU has too little free memory, 2 CORES is set but empty.
# Each phase appends one line (phase, device, start and end in UTC, seconds, status) to
# <data folder>/time_log.csv. Every Python step runs in a systemd scope with no swap and a memory
# cap, pinned to CORES with one BLAS thread, through `.venv/bin/python`, never `uv run`.
#
# Settings: FIT_CAP and SCORE_CAP (default 8G), FIT_STOP_SECONDS (default 18000, the plan's stop
# line of 5 GPU-process-hours, counted from the fit-process lines already in the time log),
# FIT_WARN_SECONDS (default 14400, the warn line of 4), CPU_STOP_SECONDS (default 14400, the stop line
# of 4 CPU-process-hours) and CPU_WARN_SECONDS (default 10800, the warn line of 3), counted from the
# CPU phase lines. WORKERS (default 1, one GPU process). CPU scoring runs after the GPU stop line.
# Tell the manager at a warn line and at a "fits starting" line (printed before each fit phase).
#
# --smoke runs the smoke phase (a one-epoch fit of every family on one farm and one seed, refits
# 2025-08-01 and 2025-09-01, then scoring of origin month 2025-09, a development month; the
# one-epoch numbers are not read), with E00800_SMOKE=1, E00795_SMOKE=1, and the data folder
# .claude/scratch/800-smoke. It then runs the deciding path on experiment 795's stored tables
# (E00800_STANDIN=1, data folder .claude/scratch/800-standin, CPU only, three farms): experiment
# 795's E0S and A2 tables stand in for F, E0F, M, and MF, and the scorer runs `--part dev` and
# `--part confirm` for both groups, so that first_group_dev, decide, the per-seed and
# leave-one-farm-out readings, and confirm_facts run on real tables before any fit. The numbers are
# not read.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
want_sha=$(grep -oP 'PHASES_SH_SHA256: Final\[str\] = "\K[0-9a-f]{64}' "$HERE/e00800_checks.py" || true)
have_sha=$(sha256sum "$HERE/e00800_phases.sh" | cut -d' ' -f1)
if [[ "$want_sha" != "$have_sha" ]]; then
    echo "e00800_phases.sh: this script's sha256 differs from PHASES_SH_SHA256 in e00800_checks.py; refusing to run" >&2
    exit 5
fi
ROOT="$(cd "$HERE/../.." && pwd)"
E="$ROOT/ml-experiments"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00743-solar-backtest-with-mean-preserving-spline-cloudiness:$E/00744-ens-half-hourly-interpolation-against-observed-weather:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00775-solar-effective-capacity-part-1:$E/00782-solar-seasonal-bias-calendar-input-and-monthly-refits:$E/00788-solar-autumn-bias-decomposition:$E/00791-solar-network-trained-on-cams-and-era5-autumn-bias:$E/00792-solar-network-extra-ens-weather-inputs:$E/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens:$ROOT/studies/weather_downloads:$ROOT/studies/stage1_pilot:$HERE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"
CORES="${CORES-26-31}"
if [[ -z "$CORES" ]]; then
    echo "e00800_phases.sh: CORES is not set; the manager assigns the cores (for example CORES=14-15)" >&2
    exit 2
fi

SMOKE=0
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=1
    shift
fi
SLUG="00800-solar-network-pretrained-on-cams-and-era5-then-fine-tuned-on-ens"
REAL_DIR="$DATA_PATH_INTERNAL/ml-experiments/$SLUG"
if [[ $SMOKE == 1 ]]; then
    # E00795_SMOKE=1 makes experiment 795's constants (two refits, one seed) the smoke test's.
    export E00800_SMOKE=1 E00795_SMOKE=1 E00800_DATA_DIR="$ROOT/.claude/scratch/800-smoke"
    unset E00795_DATA_DIR
    DATA_DIR="$E00800_DATA_DIR"
else
    unset E00800_SMOKE E00800_DATA_DIR E00795_SMOKE E00795_DATA_DIR
    DATA_DIR="$REAL_DIR"
fi
MARKER_DIR="$REAL_DIR/review"
mkdir -p "$DATA_DIR/logs" "$DATA_DIR/scores" "$MARKER_DIR"
FIT_CAP="${FIT_CAP:-8G}"
SCORE_CAP="${SCORE_CAP:-8G}"
FIT_STOP_SECONDS="${FIT_STOP_SECONDS:-18000}"
FIT_WARN_SECONDS="${FIT_WARN_SECONDS:-14400}"
CPU_STOP_SECONDS="${CPU_STOP_SECONDS:-14400}"
CPU_WARN_SECONDS="${CPU_WARN_SECONDS:-10800}"
WORKERS="${WORKERS:-1}"
PY="$ROOT/.venv/bin/python"
PHASE=start

need() {  # need <marker>...: exit 5 unless every marker exists and matches the folder's files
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
            echo "e00800_phases.sh: review marker $m is missing or stale; refusing to start $PHASE" >&2
            exit 5
        fi
    done
}

need_registration() {  # exit 6 unless the committed h and the predicted verdict match the pre-fit file
    if ! "$PY" - "$MARKER_DIR/h_committed.json" "$REAL_DIR/scores/facts_power_check.json" "$ROOT" "$SLUG" <<'PYEOF'
import json, re, subprocess, sys
from pathlib import Path
registered, power, root, slug = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
if not registered.exists() or not power.exists():
    sys.exit(1)
claim = json.loads(registered.read_text())
measured = json.loads(power.read_text())
if abs(float(claim["h"]) - float(measured["h"])) > 1e-9 or not claim.get("predicted_verdict"):
    sys.exit(1)
commit = claim["commit"]
git = ["git", "-C", root]
if subprocess.run([*git, "cat-file", "-e", f"{commit}^{{commit}}"], check=False).returncode:
    sys.exit(1)
if subprocess.run([*git, "merge-base", "--is-ancestor", commit, "HEAD"], check=False).returncode:
    sys.exit(1)
page = subprocess.run(
    [*git, "show", f"{commit}:docs/ml-experiments/{slug}/result.md"],
    capture_output=True, text=True, check=False,
).stdout
lines = re.findall(
    r"^Registered before phase 3: h = (\d+\.\d{2}) points; predicted verdict: `([a-z ]+)`\.$",
    page, flags=re.MULTILINE,
)
ok = len(lines) == 1 and lines[0][0] == f"{float(claim['h']):.2f}" and lines[0][1] == claim["predicted_verdict"]
sys.exit(0 if ok else 1)
PYEOF
    then
        echo "e00800_phases.sh: review/h_committed.json is missing or does not match a commit of the plan page; refusing to start $PHASE" >&2
        exit 6
    fi
}

scoped() {  # scoped <cap> <command...>: run in a capped systemd scope on CORES
    local cap="$1"
    shift
    systemd-run --user --scope --quiet -p MemoryMax="$cap" -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c "$CORES" "$@"
}

gpu_workers_or_exit() {  # print how many fit workers may start; exit 75 or 76 if none
    local busy free allowed
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
    allowed=$((3 - busy))
    if [[ $allowed -gt $WORKERS ]]; then allowed=$WORKERS; fi
    if [[ $allowed -le 0 ]]; then
        echo "GPU busy: $busy compute processes; $PHASE not started" >&2
        exit 75
    fi
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [[ "$free" -lt $((allowed * 12000)) ]]; then
        allowed=$((free / 12000))
        if [[ $allowed -le 0 ]]; then
            echo "GPU has $free MiB free, under 12000; $PHASE not started" >&2
            exit 76
        fi
    fi
    echo "$allowed"
}

log_phase() {  # log_phase <phase> <device> <start epoch> <status>
    local end
    end=$(date +%s)
    if [[ ! -f "$DATA_DIR/time_log.csv" ]]; then
        echo "job,device,start_utc,end_utc,seconds,status" >"$DATA_DIR/time_log.csv"
    fi
    echo "phase $1,$2,$(date -u -d "@$3" +%Y-%m-%dT%H:%M:%SZ),$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ),$((end - $3)),$4" \
        >>"$DATA_DIR/time_log.csv"
}

cpu_seconds_spent() {  # sum of the seconds of every CPU phase line in the time log
    if [[ -f "$DATA_DIR/time_log.csv" ]]; then
        awk -F, '$1 ~ /^phase / && $2 == "CPU" {s += $5} END{printf "%d", s}' "$DATA_DIR/time_log.csv"
    else
        echo 0
    fi
}

run_phase() {  # run_phase <phase> <device> <command...>
    PHASE="$1"
    local device="$2"
    shift 2
    if [[ "$device" == "CPU" ]]; then
        local spent
        spent=$(cpu_seconds_spent)
        if [[ $spent -ge $CPU_STOP_SECONDS ]]; then
            echo "CPU stop line: $spent s of CPU phases logged, at or over $CPU_STOP_SECONDS s; $PHASE not started" >&2
            exit 8
        fi
        if [[ $spent -ge $CPU_WARN_SECONDS ]]; then
            echo "WARNING: $spent s of CPU phases logged, at or over the warn line of $CPU_WARN_SECONDS s; tell the manager" >&2
        fi
    fi
    local start
    start=$(date +%s)
    echo "== phase $PHASE: $(date -u +%H:%M:%SZ)" | tee -a "$DATA_DIR/run_log.txt"
    local rc=0
    "$@" 2>&1 | tee -a "$DATA_DIR/logs/$PHASE.log" || rc=${PIPESTATUS[0]}
    if [[ $rc -ne 0 ]]; then
        log_phase "$PHASE" "$device" "$start" "failed($rc)"
        echo "e00800_phases.sh: phase $PHASE failed with code $rc" | tee -a "$DATA_DIR/run_log.txt" >&2
        if [[ $rc -eq 8 || $rc -eq 5 || $rc -eq 6 || $rc -eq 75 || $rc -eq 76 ]]; then exit "$rc"; fi
        exit 3
    fi
    log_phase "$PHASE" "$device" "$start" ok
}

fit_seconds_spent() {  # sum of the seconds of every fit process (wall time, data loading included)
    if [[ -f "$DATA_DIR/time_log.csv" ]]; then
        awk -F, '$1 ~ /^process worker /{s += $5} END{printf "%d", s}' "$DATA_DIR/time_log.csv"
    else
        echo 0
    fi
}

fit_all() {  # fit_all <fit args...>: the fit processes in parallel, stop line from the time log
    local spent budget n k pids=() rc=0
    spent=$(fit_seconds_spent)
    if [[ $spent -ge $FIT_WARN_SECONDS ]]; then
        echo "WARNING: $spent s of fits logged, at or over the warn line of $FIT_WARN_SECONDS s; tell the manager" >&2
    fi
    n=$(gpu_workers_or_exit) || return $?
    budget=$(((FIT_STOP_SECONDS - spent) / n))
    if [[ $budget -le 0 ]]; then
        echo "fit budget: $spent s of fits already logged, at or over $FIT_STOP_SECONDS s" >&2
        return 8
    fi
    echo "fits starting: $PHASE, $n process(es) on cores $CORES, $spent s of fits logged so far"
    for ((k = 0; k < n; k++)); do
        scoped "$FIT_CAP" "$PY" "$HERE/e00800_solar_fit.py" \
            --worker "$k" --workers "$n" --budget-seconds "$budget" "$@" &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || rc=$?
    done
    return $rc
}

want() {  # want <phase>: true when no phase was named or this one was
    [[ ${#REQUESTED[@]} -eq 0 ]] && return 0
    for p in "${REQUESTED[@]}"; do [[ "$p" == "$1" ]] && return 0; done
    return 1
}
REQUESTED=("$@")

if [[ $SMOKE == 1 ]]; then
    PHASE=smoke
    need code_review
    WORKERS=1
    run_phase smoke_unit CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_checks.py" --part synthetic
    run_phase smoke_guards CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_checks.py" --part guards
    run_phase smoke_checks CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_checks.py" --part inputs --sites A
    run_phase smoke_fit_ft GPU fit_all --families F E0F M --refits 2025-08-01 2025-09-01 --epochs 1 --sites A --init-to 2025-10-31
    run_phase smoke_fit_mf GPU fit_all --families MF --refits 2025-08-01 2025-09-01 --epochs 1 --sites A --init-to 2025-10-31
    run_phase smoke_score CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_score.py" --part dev --group second --months 2025-09 --sites A
    # The deciding path on experiment 795's stored tables, in its own scratch folder, with the
    # real constants of experiment 795 (all refits and seeds): CPU only.
    STANDIN_DIR="$ROOT/.claude/scratch/800-standin"
    rm -rf "$STANDIN_DIR"  # scratch only: the dry run starts from nothing
    mkdir -p "$STANDIN_DIR/logs"
    DATA_DIR="$STANDIN_DIR"
    for group in first second; do
        for part in dev confirm; do
            run_phase "standin_${part}_${group}" CPU scoped "$SCORE_CAP" \
                env -u E00795_SMOKE -u E00800_SMOKE E00800_STANDIN=1 E00800_DATA_DIR="$STANDIN_DIR" \
                "$PY" "$HERE/e00800_score.py" --part "$part" --group "$group"
        done
    done
    run_phase standin_check CPU scoped "$SCORE_CAP" \
        env -u E00795_SMOKE -u E00800_SMOKE E00800_STANDIN=1 E00800_DATA_DIR="$STANDIN_DIR" \
        "$PY" "$HERE/e00800_checks.py" --part standin
    exit 0
fi
if want checks; then
    PHASE=checks
    run_phase checks CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_checks.py" --part inputs
    run_phase verdict_test CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_checks.py" --part verdict
    run_phase synthetic_test CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_checks.py" --part synthetic
    run_phase guard_test CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_checks.py" --part guards
fi
if want power_check; then
    PHASE=power_check
    run_phase power_check CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_score.py" --part power-check
fi
if want known_answer; then
    PHASE=known_answer
    need code_review
    WORKERS=1
    run_phase known_answer_fits GPU fit_all --known-answer
    run_phase known_answer_check CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_checks.py" --part known-answer
fi
if want fits_ft; then
    PHASE=fits_ft
    need fixed_code_review smoke_review
    need_registration
    run_phase fits_ft GPU fit_all --families F E0F
    run_phase keys_ft CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_checks.py" --part keys
fi
if want score_dev; then
    PHASE=score_dev
    need fixed_code_review
    need_registration
    run_phase score_dev CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_score.py" --part dev --group first
fi
if want score_confirm; then
    PHASE=score_confirm
    need fixed_code_review
    need_registration
    run_phase score_confirm CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_score.py" --part confirm --group first
fi
if want fits_m; then
    PHASE=fits_m
    need fixed_code_review smoke_review
    spent_now=$(fit_seconds_spent)
    if [[ $spent_now -ge $FIT_STOP_SECONDS ]]; then
        echo "GPU stop line reached after phase 3 ($spent_now s); M and MF are not run and the verdict stands on F"
        log_phase fits_m GPU "$(date +%s)" "skipped(stop line)"
    else
        run_phase fits_m GPU fit_all --families M
        run_phase fits_mf GPU fit_all --families MF
    fi
fi
if want score_dev_m; then
    PHASE=score_dev_m
    need fixed_code_review
    run_phase score_dev_m CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_score.py" --part dev --group second
fi
if want score_confirm_m; then
    PHASE=score_confirm_m
    need fixed_code_review
    run_phase score_confirm_m CPU scoped "$SCORE_CAP" "$PY" "$HERE/e00800_score.py" --part confirm --group second
fi
