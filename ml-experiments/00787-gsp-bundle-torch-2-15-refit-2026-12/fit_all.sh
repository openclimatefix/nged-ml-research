#!/bin/bash
# Experiment 787: the real fit chain for the 2026-12 refit of arm R, one phase at a time, with a time log.
# Stops at the first failing phase. Run from the worktree root with DATA_PATH_INTERNAL, E00787_REFIT_TIME,
# and E00787_TEST_FROM set.
set -u
S=ml-experiments/00787-gsp-bundle-torch-2-15-refit-2026-12
LOG=$(echo "$DATA_PATH_INTERNAL"/ml-experiments/00787-*)/logs/phase_times.tsv
export E00669_HIDE=0
while read -r name device args; do
  start=$(date -u +%FT%TZ)
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then
    echo "GPU busy; $name not started"; exit 75
  fi
  $S/scoped.sh 16G $S/e00787_run.py fit $args --arm R --months 2026-12 --seeds 0 1
  code=$?
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$device" "$start" "$(date -u +%FT%TZ)" "$code" >> "$LOG"
  [ $code -eq 0 ] || { echo "phase $name failed with $code"; exit 3; }
done <<'PHASES'
pretrain gpu pretrain-wt
step2 gpu step2
finetune gpu fit
readout-test gpu readout --rows test
origin-test cpu origin-test
PHASES
echo "fit chain finished"
