#!/bin/bash
# Experiment 770's launcher: one phase, one process, pinned to cores 0-7, under a memory-capped
# systemd scope with swap off, and at most one GPU process of this experiment at a time.
#
# usage: gpu.sh MARKER {cpu|gpu} PHASE ARM SCRIPT [args]
#   MARKER  the review marker the phase needs (code_review, smoke_review, fixed_code_review,
#           results_review), or several separated by commas; a missing or stale marker gives exit 5
#   PHASE   a short name for the time log
#   ARM     the arm's name for the time log, or - for a phase that belongs to no arm
#   SCRIPT  an e00770_*.py file of this folder
#
# E770_ROOT (default: the experiment's data folder) holds every output; a smoke run sets it under
# the repository's .claude/scratch together with E770_SMOKE=1. Each phase appends one line to
# $E770_ROOT/logs/phase_times.tsv: arm, phase, device, start and end (UTC), exit code, and the start
# and end as seconds since the epoch (`e00770_common.py gpu-hours` sums the gpu lines).
#
# Exit codes: 0 done; 3 the phase failed; 4 a check or a gate failed, or the GPU-process-hours
# reached 12.0; 5 the review marker is missing or stale; 75 another GPU phase of this experiment is
# running; 76 the GPU has under 4000 MiB free.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
cd "$R" || exit 3
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
export DATA_PATH_INTERNAL MLFLOW_DISABLE_AGENT_HINT=1
[ -n "${E770_ENV_DONE:-}" ] || { source ml-experiments/00524*/env.sh; export E770_ENV_DONE=1; }  # once: PYTHONPATH doubled exceeds the 128 KiB limit on one environment string
MARKER=$1 DEVICE=$2 PHASE=$3 ARM=$4 SCRIPT=$5
shift 5
TOP="${E770_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00770-gsp-msa-mechanism-test-on-extended-folds}"
PY="$R/.venv/bin/python"
export E770_ROOT="$TOP"
# MARKER may name several markers, separated by commas; every one must hold.
for m in ${MARKER//,/ }; do
  "$PY" "$D/e00770_common.py" require "$m" "e770/$SCRIPT"
  gate=$?
  # Only the marker check's own refusal is a 5; an import error or a hashing error is a failure.
  [ $gate -eq 5 ] && exit 5
  [ $gate -ne 0 ] && exit 3
done
mkdir -p "$TOP/logs"
if [ "$DEVICE" = "gpu" ]; then
  exec 9>"$TOP/logs/gpu.lock"
  flock -n 9 || { echo "another GPU phase of experiment 770 is running; $PHASE not started" >&2; exit 75; }
  VISIBLE="${CUDA_VISIBLE_DEVICES:-0}"
  # Query the first GPU that the process will see, not whichever GPU nvidia-smi lists first.
  free=$(nvidia-smi -i "${VISIBLE%%,*}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ -n "$free" ] || { echo "nvidia-smi gave no free memory; $PHASE not started" >&2; exit 76; }
  if [ "$free" -lt 4000 ]; then
    echo "GPU has $free MiB free, under 4000; $PHASE not started" >&2
    exit 76
  fi
else
  VISIBLE=""
fi
start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
start_s=$(date -u +%s)
systemd-run --user --scope -q -p MemoryMax="${E770_MEM:-32G}" -p MemorySwapMax=0 \
  -p OOMPolicy=continue taskset -c 0-7 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-1}" \
  CUDA_VISIBLE_DEVICES="$VISIBLE" PYTHONPATH="$PYTHONPATH" E770_ROOT="$TOP" \
  E770_SMOKE="${E770_SMOKE:-}" DATA_PATH_INTERNAL="$DATA_PATH_INTERNAL" \
  MLFLOW_DISABLE_AGENT_HINT=1 \
  NGED_S3_BUCKET_URL=x NGED_S3_BUCKET_ACCESS_KEY=x NGED_S3_BUCKET_SECRET=x \
  "$PY" "$D/$SCRIPT" "$@"
code=$?
end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
end_s=$(date -u +%s)
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$ARM" "$PHASE" "$DEVICE" "$start" "$end" "$code" \
  "$start_s" "$end_s" >> "$TOP/logs/phase_times.tsv"
case $code in
  0|3|4|5) exit "$code" ;;
  *)
    "$PY" "$D/e00770_common.py" exit-record "$PHASE" "$ARM" "$code"
    exit 3 ;;
esac
