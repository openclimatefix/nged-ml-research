#!/usr/bin/env bash
# Run experiment 807's phases in order, each one only after its review marker exists.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   ml-experiments/00807-*/e00807_phases.sh [--smoke] [phase ...]
#
# Phases, in order: checks_cheap, smoke, a2_predict, fit_cmed, select_fit, select, fit_deciding,
# trail, step1, checks_data, score_dev, score_confirm, verify_folders.
#
# Review markers are JSON files <data folder>/review/<marker>.json, written by
# ml-experiments/gate_record.py, each holding the SHA-256 of every `*.py` directly in this folder
# under the key `scripts` (`need` compares them, as experiment 806's launcher does). A phase without
# its marker, or with a stale one (any `*.py` edited since), exits with code 5:
#
#   checks_cheap            no marker (CPU only; also writes the folder fingerprints, first)
#   smoke                   code_review
#   a2_predict              fixed_code_review and smoke_review
#   fit_cmed ... score_confirm   fixed_code_review and smoke_review
#   verify_folders          no marker (also run last)
#
# The folder check also runs just before each scoring phase, because the scorer's controls read its
# result. CPU only. The launcher stops at 5.0 CPU-process-hours logged in time_log.csv (exit 8) and
# warns at 4.0. A phase that fails exits with code 3; 8, 5, 75 and 76 pass through. Each fit or A2
# worker runs in its own systemd scope (no swap, 6G), pinned to cores 20-25, with one BLAS thread,
# through `.venv/bin/python`, never `uv run`. Real runs set E00807_REAL_RUN=1; every writer refuses
# the real data folder without it (a smoke test sets E00807_DATA_DIR to a scratch folder instead).
# E00807_PHASES_DRY=1 prints every command and the marker check but runs nothing (the tests use it).
#
# --smoke deletes `.claude/scratch/807-smoke`, then runs every arm for two epochs on one farm: the
# fold 2026-04 trains on the rows of 2025-08 onward, and the predictions and the scoring read the
# validation month 2026-02, which lies inside that fold's stopping window. The fold's own test
# month is never predicted or scored, and K is never touched. The smoke run covers the A2 pass for
# that farm, the selection, V-trail, the checks, and the scorer.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
E="$ROOT/ml-experiments"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00743-solar-backtest-with-mean-preserving-spline-cloudiness:$E/00744-ens-half-hourly-interpolation-against-observed-weather:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00775-solar-effective-capacity-part-1:$E/00782-solar-seasonal-bias-calendar-input-and-monthly-refits:$E/00788-solar-autumn-bias-decomposition:$E/00791-solar-network-trained-on-cams-and-era5-autumn-bias:$E/00792-solar-network-extra-ens-weather-inputs:$E/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens:$E/00796-solar-a2-band-recalibration:$ROOT/studies/weather_downloads:$ROOT/studies/stage1_pilot:$HERE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=6
export CUDA_VISIBLE_DEVICES=""
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"
unset E00795_SMOKE E00795_DATA_DIR E00796_DATA_DIR E00792_SMOKE E00792_DATA_DIR
PY="$ROOT/.venv/bin/python"
DRY="${E00807_PHASES_DRY:-0}"
REAL_DIR="$DATA_PATH_INTERNAL/ml-experiments/00807-solar-calibrator-coverage-loss"
MARKER_DIR="$REAL_DIR/review"

SMOKE=0
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=1
    shift
fi
if [[ $SMOKE == 1 ]]; then
    export E00807_DATA_DIR="${E00807_SMOKE_DIR:-$ROOT/.claude/scratch/807-smoke}"
    unset E00807_REAL_RUN
    DATA_DIR="$E00807_DATA_DIR"
    # The smoke folder is deleted below, so it must lie under this repository's .claude/scratch.
    case "$(realpath -m "$DATA_DIR")" in
        "$ROOT/.claude/scratch/"?*) ;;
        *) echo "E00807_SMOKE_DIR must be under $ROOT/.claude/scratch; got $DATA_DIR" >&2; exit 2 ;;
    esac
    # A smoke run starts from an empty scratch folder, so no earlier output is reused or read.
    [[ $DRY == 1 ]] || rm -rf "$DATA_DIR"
else
    unset E00807_DATA_DIR
    export E00807_REAL_RUN=1
    DATA_DIR="$REAL_DIR"
fi
mkdir -p "$DATA_DIR/logs"
WORKER_CAP="${WORKER_CAP:-6G}"
SCORE_CAP="${SCORE_CAP:-24G}"
CORES="${CORES:-20-25}"
WORKERS="${WORKERS:-6}"
CPU_WARN_SECONDS="${CPU_WARN_SECONDS:-14400}"
CPU_STOP_SECONDS="${CPU_STOP_SECONDS:-18000}"
FIT_ARMS_BASE=(Cmed)
SEL_ARMS=(SelF1a SelF1b SelF2 SelF3 SelF4)
FIT_ARMS_DECIDING=(Vcov Vrecent Vclean Vtcc VtccP VcovTcc VcovTccP VcovNM Cmed806clip)
SMOKE_FOLD=2026-04       # the fold whose calibrators train; its test month is never read
SMOKE_VALIDATION=2026-02 # a run month wholly inside that fold's stopping window
SMOKE_FROM=2025-08
SMOKE_REFITS=(2025-08-01 2025-09-01 2025-10-01 2025-11-01 2025-12-01 2026-01-01 2026-02-01 2026-03-01 2026-04-01)

need() {  # need <marker>...: exit 5 unless every marker's `scripts` equals this folder's file hashes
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
            echo "e00807_phases.sh: review marker $m is missing or stale; refusing to start $PHASE" >&2
            exit 5
        fi
    done
}

cpu_seconds_so_far() {
    if [[ -f "$DATA_DIR/time_log.csv" ]]; then
        awk -F, 'NR>1 && $6=="ok" {s+=$5} END {printf "%d\n", s+0}' "$DATA_DIR/time_log.csv"
    else
        echo 0
    fi
}

check_stop_line() {  # exit 8 at the stop line, warn at the warn line
    local used
    used="$(cpu_seconds_so_far)"
    if [[ $used -ge $CPU_STOP_SECONDS ]]; then
        echo "stop line reached: $used CPU-seconds logged; refusing $1" >&2
        exit 8
    fi
    if [[ $used -ge $CPU_WARN_SECONDS ]]; then
        echo "WARNING: $used CPU-seconds logged, over the warn line" >&2
    fi
}

scoped() {  # scoped <cap> <cores> <command...>
    local cap="$1" cores="$2"
    shift 2
    systemd-run --user --scope --quiet -p MemoryMax="$cap" -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c "$cores" "$@"
}

run_phase() {  # run_phase <name> <command...>: one scored or checking step in a capped scope
    local name="$1" status=0
    shift
    echo "== phase $name: $*" | tee -a "$DATA_DIR/run_log.txt"
    if [[ $DRY == 1 ]]; then return 0; fi
    check_stop_line "$name"
    scoped "$SCORE_CAP" "$CORES" "$@" 2>&1 | tee -a "$DATA_DIR/logs/$name.log" || status=${PIPESTATUS[0]}
    if [[ $status -ne 0 ]]; then
        echo "phase $name failed with exit code $status" >&2
        exit "$status"
    fi
}

run_workers() {  # run_workers <name> <script> <args...>: WORKERS workers, each in a 6G scope
    local name="$1" script="$2" status=0 pids=() w
    shift 2
    echo "== phase $name: $WORKERS workers of $script $*" | tee -a "$DATA_DIR/run_log.txt"
    if [[ $DRY == 1 ]]; then return 0; fi
    check_stop_line "$name"
    for ((w = 0; w < WORKERS; w++)); do
        scoped "$WORKER_CAP" "$CORES" "$PY" "$script" --worker "$w" --workers "$WORKERS" "$@" \
            >>"$DATA_DIR/logs/$name.worker$w.log" 2>&1 &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || status=$?
    done
    if [[ $status -ne 0 ]]; then
        echo "phase $name failed with exit code $status (see $DATA_DIR/logs)" >&2
        exit "$status"
    fi
}

fingerprints_present() {
    [[ $DRY == 1 || -f "$DATA_DIR/earlier_experiment_fingerprints.json" ]] || {
        echo "run checks_cheap first: the folder fingerprints are missing" >&2
        exit 5
    }
}

verify_folders() {  # verify_folders <name>
    run_phase "$1" "$PY" "$HERE/e00807_checks.py" --part folders --mode verify
}

want() {  # want <phase>: true when no phase was named or this one was
    [[ ${#REQUESTED[@]} -eq 0 ]] && return 0
    for p in "${REQUESTED[@]}"; do [[ "$p" == "$1" ]] && return 0; done
    return 1
}
REQUESTED=("$@")
PHASE_NAMES=(checks_cheap a2_predict fit_cmed select_fit select fit_deciding trail step1 checks_data score_dev score_confirm verify_folders)
for p in "${REQUESTED[@]}"; do
    if [[ $SMOKE == 1 ]]; then
        [[ "$p" == smoke ]] && continue
    fi
    if [[ ! " ${PHASE_NAMES[*]} " == *" $p "* ]]; then
        echo "e00807_phases.sh: unknown phase $p" >&2
        exit 2
    fi
done

if [[ $SMOKE == 1 ]]; then
    PHASE=smoke
    need code_review
    SITE="${SMOKE_SITE:-$("$PY" -c "from studies.pv_dataset import pv_sites; print(pv_sites()['site'][0])")}"
    FOLD=(--months "$SMOKE_FOLD" --validation-month "$SMOKE_VALIDATION" --epochs 2 --sites "$SITE" --from-month "$SMOKE_FROM" --any-month)
    run_phase smoke_checks "$PY" "$HERE/e00807_checks.py" --part all-cheap
    run_phase smoke_fingerprints "$PY" "$HERE/e00807_checks.py" --part folders --mode write
    run_phase smoke_a2 "$PY" "$HERE/e00807_a2_predict.py" --refits "${SMOKE_REFITS[@]}" --sites "$SITE"
    run_phase smoke_fit_base "$PY" "$HERE/e00807_fit.py" --arms "${FIT_ARMS_BASE[@]}" "${SEL_ARMS[@]}" "${FOLD[@]}"
    run_phase smoke_select "$PY" "$HERE/e00807_score.py" --part select --months "$SMOKE_VALIDATION" --sites "$SITE"
    run_phase smoke_fit_deciding "$PY" "$HERE/e00807_fit.py" --arms "${FIT_ARMS_DECIDING[@]}" "${FOLD[@]}"
    run_phase smoke_trail "$PY" "$HERE/e00807_score.py" --part trail --months "$SMOKE_VALIDATION"
    # The smoke test scores one validation month, so the cloud list Tc is that month.
    run_phase smoke_tc "$PY" -c "import e00807_common as p; p.write_json_atomic(payload={'folds': {}, 'tc': ['$SMOKE_VALIDATION']}, path=p.TC_PATH)"
    run_phase smoke_projection "$PY" "$HERE/e00807_checks.py" --part projection
    run_phase smoke_checks_a2 "$PY" "$HERE/e00807_checks.py" --part a2
    run_phase smoke_look_ahead "$PY" "$HERE/e00807_checks.py" --part look-ahead --from-month "$SMOKE_FROM" --months "$SMOKE_FOLD" --sites "$SITE"
    verify_folders smoke_folders_before_score
    run_phase smoke_score "$PY" "$HERE/e00807_score.py" --part dev --months "$SMOKE_VALIDATION" --sites "$SITE"
    exit 0
fi
if want checks_cheap; then
    PHASE=checks_cheap
    run_phase checks_cheap "$PY" "$HERE/e00807_checks.py" --part all-cheap
    # A resumed run keeps its baseline: the fingerprints are written once.
    if [[ ! -f "$DATA_DIR/earlier_experiment_fingerprints.json" ]]; then
        run_phase fingerprints "$PY" "$HERE/e00807_checks.py" --part folders --mode write
    fi
fi
if want a2_predict; then
    PHASE=a2_predict
    need fixed_code_review smoke_review
    fingerprints_present
    run_workers a2_predict "$HERE/e00807_a2_predict.py"
fi
if want fit_cmed; then
    PHASE=fit_cmed
    need fixed_code_review smoke_review
    fingerprints_present
    run_workers fit_cmed "$HERE/e00807_fit.py" --arms "${FIT_ARMS_BASE[@]}"
fi
if want select_fit; then
    PHASE=select_fit
    need fixed_code_review smoke_review
    run_workers select_fit "$HERE/e00807_fit.py" --arms "${SEL_ARMS[@]}"
fi
if want select; then
    PHASE=select
    need fixed_code_review smoke_review
    run_phase select "$PY" "$HERE/e00807_score.py" --part select
fi
if want fit_deciding; then
    PHASE=fit_deciding
    need fixed_code_review smoke_review
    run_workers fit_deciding "$HERE/e00807_fit.py"
fi
if want trail; then
    PHASE=trail
    need fixed_code_review smoke_review
    run_phase trail "$PY" "$HERE/e00807_score.py" --part trail
fi
if want step1; then
    PHASE=step1
    need fixed_code_review smoke_review
    run_phase step1 "$PY" "$HERE/e00807_score.py" --part step1
fi
if want checks_data; then
    PHASE=checks_data
    need fixed_code_review smoke_review
    for part in a2 look-ahead low-sun-filter projection; do
        run_phase "checks_$part" "$PY" "$HERE/e00807_checks.py" --part "$part"
    done
fi
if want score_dev; then
    PHASE=score_dev
    need fixed_code_review smoke_review
    verify_folders folders_before_score_dev
    run_phase score_dev "$PY" "$HERE/e00807_score.py" --part dev
fi
if want score_confirm; then
    PHASE=score_confirm
    need fixed_code_review smoke_review
    verify_folders folders_before_score_confirm
    run_phase score_confirm "$PY" "$HERE/e00807_score.py" --part confirm
fi
if want verify_folders; then
    PHASE=verify_folders
    verify_folders verify_folders
fi
