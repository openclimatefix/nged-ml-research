#!/bin/bash
# Experiment 751's launcher: one phase, one process, pinned to the cores that TASKSET_CORES names
# (default 8-15), under a memory-capped systemd scope with swap off, one BLAS and one Polars thread.
#
# usage: gpu.sh MARKER {cpu|gpu} PHASE SCRIPT [args]
#   MARKER  the review marker the phase needs (code_review, smoke_review, results_review)
#   PHASE   a short name for the time log
#   SCRIPT  a script of this folder
#
# E751_ROOT (default: the experiment's data folder) is the root every output goes under; a smoke
# run sets it under the repository's .claude/scratch. E00740_ROOT is set to the same folder, so
# that experiment 740's failure records and peak logs land there and never in experiment 740's own
# data folder.
#
# Exit codes: 0 done; 3 the phase failed (a failure record is under $ROOT/logs, also written here
# for an exit code Python did not set, such as 137 after an OOM kill); 4 a gate failed (the scalers
# are not arm R3's, or the hidden-power gate); 5 the review marker is missing or stale; 6 the inputs
# or experiment 750's stored networks are missing; 75 nvidia-smi gave no reading; 76 the GPU has
# under 13000 MiB free. The GPU is shared with other sessions, so another session's process does
# not stop a phase; the manager allows one GPU process of ours beside the others, and the phases
# run in series. The time log ($ROOT/logs/phase_times.tsv) gets one line per phase: phase, device,
# start, end, and exit code.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
cd "$R" || exit 3
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
export DATA_PATH_INTERNAL MLFLOW_DISABLE_AGENT_HINT=1
source ml-experiments/00524*/env.sh
MARKER=$1 DEVICE=$2 PHASE=$3
shift 3
SCRIPT=$1
ROOT="${E751_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00751-gsp-ens-only-against-era5-cams-pretraining}"
PY="$R/.venv/bin/python"
env E751_ROOT="$ROOT" E00740_ROOT="$ROOT" "$PY" "$D/e00751_common.py" require "$MARKER" "e751/$SCRIPT"
gate=$?
# Only the marker check's own refusal is a 5; an import error or a hashing error is a failure.
[ $gate -eq 5 ] && exit 5
[ $gate -ne 0 ] && exit 3
if [ "$DEVICE" = "gpu" ]; then
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ -n "$free" ] || { echo "nvidia-smi gave no free memory; $PHASE not started" >&2; exit 75; }
  if [ "$free" -lt 13000 ]; then
    echo "GPU has $free MiB free, under 13000; $PHASE not started" >&2
    exit 76
  fi
  VISIBLE="${CUDA_VISIBLE_DEVICES:-0}"
else
  VISIBLE=""
fi
mkdir -p "$ROOT/logs"
start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
systemd-run --user --scope -q -p MemoryMax="${MEM_CAP:-16G}" -p MemorySwapMax=0 \
  -p OOMPolicy=continue taskset -c "${TASKSET_CORES:-8-15}" env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 CUDA_VISIBLE_DEVICES="$VISIBLE" \
  PYTHONPATH="$PYTHONPATH" E751_ROOT="$ROOT" E00740_ROOT="$ROOT" E00669_HIDE=0 \
  DATA_PATH_INTERNAL="$DATA_PATH_INTERNAL" MLFLOW_DISABLE_AGENT_HINT=1 \
  NGED_S3_BUCKET_URL=https://example.com NGED_S3_BUCKET_ACCESS_KEY=dummy \
  NGED_S3_BUCKET_SECRET=dummy "$PY" "$D/$@"
code=$?
end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf '%s\t%s\t%s\t%s\t%s\n' "$PHASE" "$DEVICE" "$start" "$end" "$code" >> "$ROOT/logs/phase_times.tsv"
case $code in
  0) exit 0 ;;
  3|4|5|6) exit $code ;;
  *)
    # A code Python's guard did not set (an OOM kill, a signal, a crash): record it, then fail.
    ARM=$(printf '%s\n' "$@" | grep -A1 -x -- --arm | tail -1)
    env E751_ROOT="$ROOT" E00740_ROOT="$ROOT" "$PY" "$D/e00751_common.py" \
      exit-record "$PHASE" "${ARM:--}" "$code"
    exit 3 ;;
esac
