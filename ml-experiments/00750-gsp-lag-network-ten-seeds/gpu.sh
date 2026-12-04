#!/bin/bash
# Experiment 750's launcher: one phase, one process, pinned to cores 24-29, under a memory-capped
# systemd scope with swap off.
#
# usage: gpu.sh MARKER {cpu|gpu} PHASE {740|750} SCRIPT [args]
#   MARKER  experiment 750's review marker the phase needs (code_review, fixed_code_review,
#           smoke_review, results_review)
#   PHASE   a short name for the time log
#   740|750 the folder SCRIPT lives in: experiment 740's reviewed scripts run unchanged through
#           e00750_run740.py, with E00740_ROOT set to experiment 750's root
#
# Experiment 750's marker must record SCRIPT under its `e750/` key: for experiment 740's scripts,
# the marker body (`e00750_common.py hashes`) holds their hashes under the bare names, so the check
# asks for `e750/e00750_run740.py` and the hashes of every experiment 740 script are compared too.
#
# E750_ROOT (default: the experiment's data folder) is the root every output goes under; a smoke run
# sets it under the repository's .claude/scratch.
#
# Exit codes: 0 done; 4 the grid check or reproduction gate failed; 3 the phase failed (a failure
# record for a code Python did not set is written
# by experiment 740's exit-record); 5 the review marker is missing or stale; 76 the GPU has under
# 4000 MiB free. The GPU is shared with other sessions, so another session's process does not stop a
# phase; experiment 750 runs one GPU process at a time because the phases run in series.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
cd "$R" || exit 3
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
export DATA_PATH_INTERNAL MLFLOW_DISABLE_AGENT_HINT=1
source ml-experiments/00524*/env.sh
MARKER=$1 DEVICE=$2 PHASE=$3 FOLDER=$4
shift 4
SCRIPT=$1
case $FOLDER in
  740) RUN=("$D/e00750_run740.py" "$(ls -d "$R"/ml-experiments/00740-*/)$SCRIPT") ;;
  750) RUN=("$D/$SCRIPT") ;;
  *) echo "folder must be 740 or 750" >&2; exit 3 ;;
esac
ROOT="${E750_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00750-gsp-lag-network-ten-seeds}"
PY="$R/.venv/bin/python"
env E750_ROOT="$ROOT" "$PY" "$D/e00750_common.py" require "$MARKER" "e750/${RUN[0]##*/}"
gate=$?
# Only the marker check's own refusal is a 5; an import error or a hashing error is a failure.
[ $gate -eq 5 ] && exit 5
[ $gate -ne 0 ] && exit 3
if [ "$DEVICE" = "gpu" ]; then
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ -n "$free" ] || { echo "nvidia-smi gave no free memory; $PHASE not started" >&2; exit 76; }
  if [ "$free" -lt 4000 ]; then
    echo "GPU has $free MiB free, under 4000; $PHASE not started" >&2
    exit 76
  fi
  VISIBLE="${CUDA_VISIBLE_DEVICES:-0}"
else
  VISIBLE=""
fi
mkdir -p "$ROOT/logs"
start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
systemd-run --user --scope -q -p MemoryMax="${MEM_CAP:-16G}" -p MemorySwapMax=0 \
  -p OOMPolicy=continue taskset -c 24-29 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-1}" \
  CUDA_VISIBLE_DEVICES="$VISIBLE" PYTHONPATH="$PYTHONPATH" E00740_ROOT="$ROOT" E750_ROOT="$ROOT" \
  E00669_HIDE=0 DATA_PATH_INTERNAL="$DATA_PATH_INTERNAL" MLFLOW_DISABLE_AGENT_HINT=1 \
  NGED_S3_BUCKET_URL=x NGED_S3_BUCKET_ACCESS_KEY=x NGED_S3_BUCKET_SECRET=x \
  "$PY" "${RUN[@]}" "${@:2}"
code=$?
end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf '%s\t%s\t%s\t%s\t%s\n' "$PHASE" "$DEVICE" "$start" "$end" "$code" >> "$ROOT/logs/phase_times.tsv"
case $code in
  0) exit 0 ;;
  5) exit 5 ;;
  3) exit 3 ;;
  4) exit 4 ;;
  *)
    env E00740_ROOT="$ROOT" "$PY" "$(ls -d "$R"/ml-experiments/00740-*/)e00740_common.py" \
      exit-record "$PHASE" R "$code"
    exit 3 ;;
esac
