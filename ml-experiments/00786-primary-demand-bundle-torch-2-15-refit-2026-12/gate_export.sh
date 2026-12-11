#!/bin/bash
# Experiment 786 gate P0: rerun experiment 774's capture and export on the current lock (torch 2.15.0), reading
# experiment 774's stored networks and chain folder (read only), and writing under this experiment's
# `gate/` folder. Then `gate_compare.py` compares the golden fixtures with experiment 774's bundle.
# usage: CORES=28-31 gate_export.sh      Run from anywhere; E00786_REFIT_TIME is fixed below.
set -e
D="$(cd "$(dirname "$0")" && pwd)"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
export E00786_REFIT_TIME=2026-12-08T00:00:00+00:00
M=2026-12
X774=$(echo "$DATA_PATH_INTERNAL"/ml-experiments/00774-*)
X=$(echo "$DATA_PATH_INTERNAL"/ml-experiments/00786-*)
R=$X774/arms/drop
CHAIN=$R/chains/5/$M/work
S=$X/gate/scratch
mkdir -p "$S" "$X/logs"
rm -rf "$X/gate_bundles"
"$D"/gpu786.sh ../$(basename "$D")/e00786_capture.py --arm drop --month $M \
  --origins 2026-12-01 2026-12-02 2026-12-05 2026-12-06 2026-12-07 \
  --source-root "$R" --chain-work "$CHAIN" --stats-work "$CHAIN" --scratch "$S" --out "$S/dump.npz" \
  --refit-time "$E00786_REFIT_TIME" > "$X/logs/gate_capture.log" 2>&1
cd "$D/../.."
source ml-experiments/00524*/env.sh
.venv/bin/python "$D"/e00786_export.py --arm drop --month $M --refit-time "$E00786_REFIT_TIME" --dump "$S/dump.npz" \
  --out "$X/gate_bundles/drop/$M" --source-root "$R" --chain-work "$CHAIN" --stats-work "$CHAIN"
