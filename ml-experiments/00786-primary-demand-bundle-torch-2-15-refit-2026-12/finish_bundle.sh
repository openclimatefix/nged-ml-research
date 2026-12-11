#!/bin/bash
# Experiment 786: after run_export.sh, turn the format 1 bundle into the production bundle, and check it.
# Runs experiment 727's and 741's scripts unchanged. Their assertions need an output path under a folder named
# 00727-* or 00741-*, so the outputs go under `shadow/00727-shadow` and `shadow/00741-shadow` in this
# experiment's data folder, and nothing under the data folders of experiments 727 and 741 is written.
# usage: finish_bundle.sh      (run from the worktree root; DATA_PATH_INTERNAL set)
set -eu
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
source ml-experiments/00524*/env.sh
X=$(echo "$DATA_PATH_INTERNAL"/ml-experiments/00786-*)
SH=$X/shadow
P=$PWD/.venv/bin/python
M=2026-12
mkdir -p "$SH/00727-shadow/bundles/drop" "$SH/00741-shadow/bundles/drop" "$SH/00741-shadow/bundles_column_renames/drop" "$X/bundle"
$P ml-experiments/00727-*/e00727_reexport.py --src "$X/bundles/drop/$M" --out "$SH/00727-shadow/bundles/drop/$M"
$P ml-experiments/00741-*/e00741_rename.py --src "$SH/00727-shadow/bundles/drop/$M" --out "$SH/00741-shadow/bundles/drop/$M"
$P ml-experiments/00741-*/e00741_rename_columns.py --src "$SH/00741-shadow/bundles/drop/$M" \
  --out "$SH/00741-shadow/bundles_column_renames/drop/$M"
rm -rf "$X/bundle/$M"
cp -a "$SH/00741-shadow/bundles_column_renames/drop/$M" "$X/bundle/$M"
$P ml-experiments/00786-*/e00786_set_release.py "$X/bundle/$M"
(cd "$X/bundle/$M" && $P -I reference_check.py .)
