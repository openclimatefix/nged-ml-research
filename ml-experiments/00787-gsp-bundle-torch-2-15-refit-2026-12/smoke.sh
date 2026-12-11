#!/bin/bash
# Experiment 787 smoke test: one epoch of each fit stage and a validation-rows readout, on the real
# device and real inputs, writing under .claude/scratch/e787_smoke (never the experiment's data folder).
set -eu
export E00787_ROOT="$PWD/.claude/scratch/e787_smoke" E00787_REFIT_TIME=2026-12-08T00:00:00+00:00 E00787_TEST_FROM=2026-12-01
export E00669_HIDE=0
S=ml-experiments/00787-gsp-bundle-torch-2-15-refit-2026-12
for cmd in "pretrain-wt" "step2" "fit" "readout --rows validation"; do
  echo "== $cmd"; $S/scoped.sh 16G $S/e00787_run.py fit $cmd --arm R --smoke --seeds 0 1
done
