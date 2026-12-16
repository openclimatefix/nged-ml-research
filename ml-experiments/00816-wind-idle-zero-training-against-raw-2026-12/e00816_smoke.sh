#!/usr/bin/env bash
# Smoke test of experiment 816: two epochs of arm Z on one farm and one development month
# (2026-03-01), on the real device and the real input files, then the scoring path on that month's
# validation rows. Every output goes to a scratch folder, never to the experiment's data folder, and
# no held-out month is read. Run it only after the manager records the review markers, on the cores
# and GPU slot the manager assigns.
#
#   CORES=26-31 bash ml-experiments/00816-*/e00816_smoke.sh
set -euo pipefail
: "${CORES:?set CORES to the assigned cores}"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
: "${E00784_LABEL_SEED:?set E00784_LABEL_SEED to the private label seed of experiment 784}"
SCRATCH="${SCRATCH:-$PWD/.claude/scratch/e00816_smoke}"
# Remove a leftover scratch folder only when it resolves under .claude/scratch/ of this checkout.
SCRATCH="$(realpath -m "$SCRATCH")"
case "$SCRATCH" in
    "$(realpath -m "$PWD/.claude/scratch")"/?*) rm -rf "$SCRATCH" ;;
    *) echo "refusing to clean $SCRATCH: it is not under .claude/scratch/" >&2; exit 1 ;;
esac
mkdir -p "$SCRATCH"
export E00816_DATA_DIR="$SCRATCH"
export OMP_NUM_THREADS=1
EXPS=ml-experiments
export PYTHONPATH="$EXPS/00210-wind-idle-noise-mva-artefact:$EXPS/00666-one-year-backtest-of-simple-wind-and-solar-networks:$EXPS/00742-solar-backtest-with-interpolated-cloudiness:$EXPS/00745-ens-interpolation-fast-path-for-shipping-models:$EXPS/00784-wind-idle-mask-monthly-refit-and-masked-training:$EXPS/00785-solar-release-refit-2026-12:$EXPS/00811-wind-v1-bundle-refit-2026-12:$(echo $EXPS/00816-*)"
RUN=(systemd-run --user --scope -p MemoryMax=16G -p OOMPolicy=continue -p MemorySwapMax=0 taskset -c "$CORES" .venv/bin/python)
SCRIPT="$(echo $EXPS/00816-*)"
# 1. two smoke fits of arm Z (seeds 105 and 106 are never experiment 784's stored seeds), one farm
"${RUN[@]}" "$SCRIPT/e00816_fit.py" --phase dev --epochs 2 --smoke-farm W1 --refits 2026-03-01 --seeds 105 106
# 2. the empty-mask control path on the same month (a smoke test of the path, not the gate)
"${RUN[@]}" "$SCRIPT/e00816_fit.py" --phase empty-mask --epochs 2 --smoke-farm W1 --refits 2026-03-01 --seeds 100
# 3. the scoring path on the smoke fits: three targets, the contrast, the q99 harm bound, the verdict map
"${RUN[@]}" "$SCRIPT/e00816_report.py" --stage smoke
