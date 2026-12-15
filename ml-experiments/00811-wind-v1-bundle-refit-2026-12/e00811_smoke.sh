#!/usr/bin/env bash
# Smoke test of experiment 811: two epochs, all farms, one development month (2026-03-01), on the
# real device and the real input files. Every output goes to a scratch folder, never to the
# experiment's data folder, and no held-out month is read. Run it only after the manager records
# the review markers, on the cores and GPU slot the manager assigns.
#
#   CORES=20-25 bash ml-experiments/00811-*/e00811_smoke.sh
set -euo pipefail
: "${CORES:?set CORES to the assigned cores}"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
: "${E00784_LABEL_SEED:?set E00784_LABEL_SEED to the private label seed of experiment 784}"
SCRATCH="${SCRATCH:-$PWD/.claude/scratch/e00811_smoke}"
# Remove a leftover scratch folder only when it resolves under .claude/scratch/ of this checkout.
SCRATCH="$(realpath -m "$SCRATCH")"
case "$SCRATCH" in
    "$(realpath -m "$PWD/.claude/scratch")"/?*) rm -rf "$SCRATCH" ;;
    *) echo "refusing to clean $SCRATCH: it is not under .claude/scratch/" >&2; exit 1 ;;
esac
mkdir -p "$SCRATCH"
export E00811_DATA_DIR="$SCRATCH"
export E00811_FEATURES_DIR="$DATA_PATH_INTERNAL/ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/wind_features"
export OMP_NUM_THREADS=1
EXPS=ml-experiments
export PYTHONPATH="$EXPS/00666-one-year-backtest-of-simple-wind-and-solar-networks:$EXPS/00742-solar-backtest-with-interpolated-cloudiness:$EXPS/00745-ens-interpolation-fast-path-for-shipping-models:$EXPS/00785-solar-release-refit-2026-12:$(echo $EXPS/00811-*)"
RUN=(systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 taskset -c "$CORES" .venv/bin/python)
SCRIPT="$(echo $EXPS/00811-*)"
# 1. the pure-function self-check (CPU)
"${RUN[@]}" "$SCRIPT/e00811_selfcheck.py"
# 2. one smoke fit per arm on the real GPU: two epochs, every farm, refit 2026-03-01; arm WS at
#    seeds 105 and 106 (the stored seeds 100 to 104 are experiment 784's), arm WL at seed 100
"${RUN[@]}" "$SCRIPT/e00811_fit.py" --phase dev --epochs 2 --refits 2026-03-01 --seeds 105 106
"${RUN[@]}" "$SCRIPT/e00811_fit.py" --phase wl --epochs 2 --refits 2026-03-01 --seeds 100
# 3. the read-out gate against experiment 784's stored network (CPU)
"${RUN[@]}" "$SCRIPT/e00811_calibration.py" --stage readout-gate
# 4. the scoring path on the smoke fits (validation rows only): metrics, climatology, bootstrap,
#    the verdict map, and the WS-minus-WL contrast with its "no worse" verdicts
"${RUN[@]}" "$SCRIPT/e00811_calibration.py" --stage smoke
# 5. the export and reference_check.py on the smoke fits, with a made-up k in the scratch folder
echo '{"k": 1.2}' > "$SCRATCH/k_choice.json"
"${RUN[@]}" "$SCRIPT/e00811_export_bundle.py"
echo "smoke test finished; scratch outputs are in $SCRATCH"
