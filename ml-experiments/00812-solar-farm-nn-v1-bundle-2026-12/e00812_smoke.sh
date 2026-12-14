#!/usr/bin/env bash
# Smoke test of experiment 812: every stage on the real input files, development data only.
#
#   export DATA_PATH_INTERNAL=<path to the internal data folder>
#   export E00812_807_DIR=<root of the read-only checkout of experiment 807 at the pinned commit,
#                          the folder that holds ml-experiments/>
#   export E00812_PROD_CHECKOUT=<optional: a checkout of nged-substation-forecast on branch
#                          serve-solar-forecast-1755 with its own .venv, for the last step>
#   ml-experiments/00812-*/e00812_smoke.sh
#
# The smoke test runs every farm, every seed, and two epochs per fit (so the bundle holds all 10 A2
# seeds and all 5 calibrator seeds, trained for two epochs only). Every output goes to
# `.claude/scratch/812-smoke`, which the script deletes first and refuses to use unless it lies under
# this repository's `.claude/scratch`. It reads training and stopping rows only (valid time before
# 2026-11-30), never scores the December check, and never reads a fold's test month for a score.
# It covers the torch paths that the unit tests skip: the A2 fit on the GPU (when the GPU guard
# admits the job), the CPU 13-level read-out, the calibrator fit, and the export main path with its
# fixtures and `reference_check.py` (its numbers are meaningless after two epochs, and the export
# checks that depend on trained weights, such as the reference-check tolerance on stored fits, are
# read as pipeline checks only). The scorer is covered only by its unit tests, because the
# December check is scored once.
#
# The optional last step runs production's golden test (`tests/test_solar_forecaster_golden.py`) against
# the smoke bundle, which loads the bundle with production's `load_bundle` and compares every
# fixture's null pattern with the one production expects. The step runs only when
# `E00812_PROD_CHECKOUT` names that checkout, and prints `skipped: E00812_PROD_CHECKOUT not set`
# otherwise. The test finds the bundle through `Settings().solar_bundle_path`, which the step sets
# with `SOLAR_BUNDLE_PATH`. The step fails when the golden test skips any test, and the script never builds an environment for it.
#
# The `code_review` marker must exist (exit 5 otherwise). The smoke test writes no marker.

set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"
: "${E00812_807_DIR:?set E00812_807_DIR to the pinned checkout of experiment 807}"
SMOKE_DIR="$(realpath -m "${E00812_SMOKE_DIR:-$ROOT/.claude/scratch/812-smoke}")"
case "$(realpath -m "$SMOKE_DIR")" in
    "$ROOT/.claude/scratch/"?*) ;;
    *) echo "E00812_SMOKE_DIR must be under $ROOT/.claude/scratch; got $SMOKE_DIR" >&2; exit 2 ;;
esac
REAL_DIR="$DATA_PATH_INTERNAL/ml-experiments/00812-solar-farm-nn-v1-bundle-2026-12"
PY="$ROOT/.venv/bin/python"
CORES="${CORES:-20-23}"
CAP="${CAP:-12G}"

if ! "$PY" - "$REAL_DIR/review/code_review.json" "$HERE" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
marker, code = Path(sys.argv[1]), Path(sys.argv[2])
if not marker.exists():
    sys.exit(1)
now = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code.glob("*.py"))}
sys.exit(0 if json.loads(marker.read_text()).get("scripts") == now else 1)
PYEOF
then
    echo "e00812_smoke.sh: review marker code_review is missing or stale" >&2
    exit 5
fi

busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
if [[ $busy -ge ${E00812_GPU_PROCESS_LIMIT:-3} ]]; then
    echo "GPU busy: $busy compute processes; smoke test not started" >&2
    exit 75
fi
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [[ "$free" -lt 12000 ]]; then
    echo "GPU has $free MiB free, under 12000; smoke test not started" >&2
    exit 76
fi

rm -rf "$SMOKE_DIR"
mkdir -p "$SMOKE_DIR"
export E00812_DATA_DIR="$SMOKE_DIR"
E="$ROOT/ml-experiments"
export PYTHONPATH="$E/00666-one-year-backtest-of-simple-wind-and-solar-networks:$E/00742-solar-backtest-with-interpolated-cloudiness:$E/00743-solar-backtest-with-mean-preserving-spline-cloudiness:$E/00744-ens-half-hourly-interpolation-against-observed-weather:$E/00745-ens-interpolation-fast-path-for-shipping-models:$E/00775-solar-effective-capacity-part-1:$E/00782-solar-seasonal-bias-calendar-input-and-monthly-refits:$E/00785-solar-release-refit-2026-12:$E/00788-solar-autumn-bias-decomposition:$E/00791-solar-network-trained-on-cams-and-era5-autumn-bias:$E/00792-solar-network-extra-ens-weather-inputs:$E/00795-solar-network-trained-on-cams-and-era5-forecast-with-ens:$E/00796-solar-a2-band-recalibration:$E/00808-solar-input-refresh-2026-12:$E00812_807_DIR/ml-experiments/00807-solar-calibrator-coverage-loss:$ROOT/studies/weather_downloads:$ROOT/studies/stage1_pilot:$HERE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=4
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
unset E00795_SMOKE E00795_DATA_DIR E00796_DATA_DIR E00792_SMOKE E00792_DATA_DIR

step() {  # step <name> <command...>
    local name="$1"
    shift
    echo "== smoke step $name: $*" | tee -a "$SMOKE_DIR/run_log.txt"
    systemd-run --user --scope --quiet -p MemoryMax="$CAP" -p MemorySwapMax=0 \
        taskset -c "$CORES" "$@" 2>&1 | tee -a "$SMOKE_DIR/$name.log"
}

step a2_gate "$PY" "$HERE/e00812_a2_release.py" --gate --epochs 2
step a2_fit "$PY" "$HERE/e00812_a2_release.py" --release --epochs 2
step a2_levels "$PY" "$HERE/e00812_a2_release.py" --levels --epochs 2
step calibrator "$PY" "$HERE/e00812_calibrator_release.py" --epochs 2 --from-month 2025-08
step climatology "$PY" "$HERE/e00812_export_bundle.py" --climatology
step export "$PY" "$HERE/e00812_export_bundle.py"
step reference_check "$PY" -I "$SMOKE_DIR/bundle/reference_check.py"
if [[ -n "${E00812_PROD_CHECKOUT:-}" ]]; then
    PROD_PY="$E00812_PROD_CHECKOUT/.venv/bin/python"
    GOLDEN="tests/test_solar_forecaster_golden.py"
    test -f "$E00812_PROD_CHECKOUT/$GOLDEN"
    echo "== smoke step production_golden: $GOLDEN" | tee -a "$SMOKE_DIR/run_log.txt"
    (cd "$E00812_PROD_CHECKOUT" && SOLAR_BUNDLE_PATH="$SMOKE_DIR/bundle" \
        taskset -c "$CORES" env -u PYTHONPATH "$PROD_PY" -m pytest "$GOLDEN" -q -rs) \
        2>&1 | tee "$SMOKE_DIR/production_golden.log"
    test "${PIPESTATUS[0]}" -eq 0
    if grep -Eqi '[0-9]+ skipped|^SKIPPED' "$SMOKE_DIR/production_golden.log"; then
        echo "production_golden: the golden test skipped; the bundle holds no usable fixtures" >&2
        exit 1
    fi
    tee -a "$SMOKE_DIR/run_log.txt" < "$SMOKE_DIR/production_golden.log" > /dev/null
else
    echo "skipped: E00812_PROD_CHECKOUT not set" | tee -a "$SMOKE_DIR/run_log.txt"
fi
echo "e00812_smoke.sh: done; outputs in $SMOKE_DIR"
