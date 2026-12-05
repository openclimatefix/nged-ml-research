#!/bin/bash
# Experiment 749's launcher: one phase, one process, under a memory-capped systemd scope.
#
# usage: gpu.sh MARKER {cpu|gpu} PHASE SCRIPT [args]
#   MARKER  the review marker the phase needs (code_review, smoke_review, results_review), or
#           "none" for a check that writes only under a scratch E00749_ROOT
#   PHASE   a short name for the time log
#
# Exit codes: 0 done; 3 the phase failed (a failure record is under $ROOT/logs, also written here
# for an exit code Python did not set, such as 137 after an OOM kill); 5 the review marker is
# missing or stale; 6 the descriptive check's stop rule fired; 75 the GPU is busy with another
# process; 76 the GPU has too little free memory. The time log ($ROOT/logs/phase_times.tsv) gets
# one line per phase: phase, device, start, end, and exit code.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
cd "$R" || exit 3
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
export DATA_PATH_INTERNAL MLFLOW_DISABLE_AGENT_HINT=1
source ml-experiments/00524*/env.sh
PYTHONPATH="$D:$R/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair:$R/ml-experiments/00748-gsp-series-28-median-bias-diagnosis-and-recentring:$R/studies/stage1_pilot:${PYTHONPATH:-}"
MARKER=$1 DEVICE=$2 PHASE=$3
shift 3
SCRIPT=$1
ROOT="${E00749_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00749-gsp-weather-over-the-served-area}"
PY="$R/.venv/bin/python"
if [ "$MARKER" != "none" ]; then
  env PYTHONPATH="$PYTHONPATH" E00749_ROOT="${E00749_ROOT:-}" "$PY" "$D/e00749_common.py" require "$MARKER" "$SCRIPT" \
    || exit 5
fi
if [ "$DEVICE" = "gpu" ]; then
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
  if [ "$busy" -gt 0 ]; then
    echo "GPU busy: $busy compute process(es); $PHASE not started" >&2
    exit 75
  fi
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$free" -lt 25000 ]; then
    echo "GPU has $free MiB free, under 25000; $PHASE not started" >&2
    exit 76
  fi
  VISIBLE="${CUDA_VISIBLE_DEVICES:-0}"
  CORES=""
else
  VISIBLE=""
  CORES="taskset -c ${CPU_CORES:-30,31}"
fi
mkdir -p "$ROOT/logs"
start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
systemd-run --user --scope -q -p MemoryMax="${MEM_CAP:-16G}" -p MemorySwapMax=0 \
  -p OOMPolicy=continue $CORES env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-1}" CUDA_VISIBLE_DEVICES="$VISIBLE" \
  PYTHONPATH="$PYTHONPATH" E00749_ROOT="${E00749_ROOT:-}" E00669_HIDE=0 \
  DATA_PATH_INTERNAL="$DATA_PATH_INTERNAL" MLFLOW_DISABLE_AGENT_HINT=1 \
  NGED_S3_BUCKET_URL=x NGED_S3_BUCKET_ACCESS_KEY=x NGED_S3_BUCKET_SECRET=x \
  "$PY" "$D/$@"
code=$?
end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf '%s\t%s\t%s\t%s\t%s\n' "$PHASE" "$DEVICE" "$start" "$end" "$code" >> "$ROOT/logs/phase_times.tsv"
case $code in
  0) exit 0 ;;
  3|5|6) exit $code ;;
  *)
    # A code Python's guard did not set (an OOM kill, a signal, a crash): record it, then fail.
    ARM=$(printf '%s\n' "$@" | grep -A1 -x -- --arm | tail -1)
    env PYTHONPATH="$PYTHONPATH" E00749_ROOT="${E00749_ROOT:-}" "$PY" "$D/e00749_common.py" exit-record "$PHASE" "${ARM:--}" "$code"
    exit 3 ;;
esac
