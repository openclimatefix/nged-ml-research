#!/usr/bin/env bash
# Smoke test of experiment 814: two epochs, all farms, one development refit (2026-03-01), both
# arms, then the scoring path (forecast and report stages) on those fits. Every output goes to a
# scratch folder, never to the experiment's data folder, and no held-out month is read: the scoring
# path scores the development refit's rows. Run it only after the manager records the
# `code_review` and `fixed_code_review` markers, on the cores and GPU slot the manager assigns.
#
#   CORES=14-19 bash ml-experiments/00814-*/e00814_smoke.sh
set -euo pipefail
: "${CORES:?set CORES to the assigned cores}"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
SCRATCH="${SCRATCH:-$PWD/.claude/scratch/e00814_smoke}"
SCRATCH="$(realpath -m "$SCRATCH")"
case "$SCRATCH" in
    "$(realpath -m "$PWD/.claude/scratch")"/?*) rm -rf "$SCRATCH" ;;
    *) echo "refusing to clean $SCRATCH: it is not under .claude/scratch/" >&2; exit 1 ;;
esac
mkdir -p "$SCRATCH"
MARKERS="$DATA_PATH_INTERNAL/ml-experiments/00814-wind-network-with-missing-weather/review"
for m in code_review fixed_code_review; do
    [[ -f "$MARKERS/$m.json" ]] || { echo "marker $m is missing" >&2; exit 5; }
done
export E00814_DATA_DIR="$SCRATCH"
export OMP_NUM_THREADS=1
EXPS=ml-experiments
SCRIPT="$(echo $EXPS/00814-*)"
export PYTHONPATH="$EXPS/00666-one-year-backtest-of-simple-wind-and-solar-networks:$EXPS/00742-solar-backtest-with-interpolated-cloudiness:$EXPS/00745-ens-interpolation-fast-path-for-shipping-models:$EXPS/00785-solar-release-refit-2026-12:$(echo $EXPS/00811-*):$SCRIPT"
RUN=(systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue taskset -c "$CORES" .venv/bin/python)
"${RUN[@]}" "$SCRIPT/e00814_selfcheck.py"
for arm in A B; do
    "${RUN[@]}" "$SCRIPT/e00814_fit.py" --phase held-out --arm "$arm" --epochs 2 --refits 2026-03-01 --seeds 100
done
"${RUN[@]}" "$SCRIPT/e00814_score.py" --stage forecast --smoke --seeds 100
"${RUN[@]}" "$SCRIPT/e00814_score.py" --stage report --smoke
echo "smoke test finished; scratch outputs are in $SCRATCH"
