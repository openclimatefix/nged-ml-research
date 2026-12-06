#!/bin/bash
# Experiment 766's launcher: one phase, one process, pinned to the cores that TASKSET_CORES names
# (default 24-31), under a memory-capped systemd scope with swap off, one BLAS and one Polars thread.
#
# usage: gpu.sh MARKER {cpu|gpu} PHASE SCRIPT [args]
#   MARKER  the review marker the phase needs (code_review, smoke_review, gate_review,
#           primary_review, fixed_code_review, results_review)
#   PHASE   a short name for the time log
#   SCRIPT  a script of this folder
#
# E766_ROOT (default: the experiment's data folder) is the root every output goes under; a smoke
# run sets it under the repository's .claude/scratch. E00740_ROOT and E760_ROOT are set to the
# run's own folder by the script itself, so that experiment 740's and 760's failure records and
# peak logs never land in those experiments' data folders.
#
# Exit codes: 0 done; 3 the phase failed (a failure record with the message and the traceback is
# under $ROOT/logs, also written here for an exit code Python did not set, such as 137 after an OOM
# kill); 4 a gate failed (a look-ahead rule, the reproduction gate, the hidden-power gate, or the
# GPU total above 6.0 hours); 5 the review marker is missing or stale; 6 the control files are
# missing; 7 a dependency (experiment 759's or 760's code) is not at its pinned commit or has
# uncommitted changes; 75 nvidia-smi gave no reading; 76 the GPU has under 4000 MiB free. The
# launcher's own codes (75, 76) never collide with the script's codes (3 to 7). The GPU is shared
# with other sessions, so another session's process does not stop a phase, and the phases run in
# series. The time log ($ROOT/logs/phase_times.tsv) gets one line per phase: phase, device, start,
# end, and exit code.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
cd "$R" || exit 3
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
export DATA_PATH_INTERNAL MLFLOW_DISABLE_AGENT_HINT=1
NAME=00766-weekly-refit-of-the-final-fine-tune-at-gsps-and-primaries
MARKER=$1 DEVICE=$2 PHASE=$3
shift 3
SCRIPT=$1
ROOT="${E766_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/$NAME}"
PY="$R/.venv/bin/python"
GPU_STOP_H=6.0
# The module search path is the folders this experiment imports, 55 of the repository's folders
# plus experiments 759 and 760; the whole set of folders is longer than one environment string may be.
PYPATH=$(env E766_ROOT="$ROOT" "$PY" "$D/e00766_common.py" pythonpath) || exit 3
export PYTHONPATH="$PYPATH:${PYTHONPATH:-}"
gate=$(env E766_ROOT="$ROOT" "$PY" "$D/e00766_common.py" require "$MARKER" "e766/$SCRIPT" 2>&1 >/dev/null; echo $?)
code_gate=${gate##*$'\n'}
# Only the marker check's own refusals are 5 and 7; an import error or a hashing error is a failure.
[ "$code_gate" -eq 5 ] && { echo "$gate" >&2; exit 5; }
[ "$code_gate" -eq 7 ] && { echo "$gate" >&2; exit 7; }
[ "$code_gate" -ne 0 ] && { echo "$gate" >&2; exit 3; }
if [ "$DEVICE" = "gpu" ]; then
  used=$(env E766_ROOT="$ROOT" "$PY" "$D/e00766_common.py" gpu-hours "$ROOT/logs/phase_times.tsv")
  if awk -v u="$used" -v s="$GPU_STOP_H" 'BEGIN { exit !(u > s) }'; then
    echo "GPU total $used h is over $GPU_STOP_H h; $PHASE not started; ask the manager" >&2
    exit 4
  fi
  free=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  case "$free" in
    ''|*[!0-9]*) echo "nvidia-smi gave no numeric free memory; $PHASE not started" >&2; exit 75 ;;
  esac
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
  -p OOMPolicy=continue taskset -c "${TASKSET_CORES:-24-31}" env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 CUDA_VISIBLE_DEVICES="$VISIBLE" \
  PYTHONPATH="$PYTHONPATH" E766_ROOT="$ROOT" E760_ROOT="$ROOT" E00740_ROOT="$ROOT" E00669_HIDE=0 \
  DATA_PATH_INTERNAL="$DATA_PATH_INTERNAL" MLFLOW_DISABLE_AGENT_HINT=1 \
  NGED_S3_BUCKET_URL=https://example.com NGED_S3_BUCKET_ACCESS_KEY=dummy \
  NGED_S3_BUCKET_SECRET=dummy "$PY" "$D/$@"
code=$?
end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf '%s\t%s\t%s\t%s\t%s\n' "$PHASE" "$DEVICE" "$start" "$end" "$code" >> "$ROOT/logs/phase_times.tsv"
case $code in
  0) exit 0 ;;
  3|4|5|6|7) exit $code ;;
  *)
    # A code Python's guard did not set (an OOM kill, a signal, a crash): record it, then fail.
    ARM=$(printf '%s\n' "$@" | grep -A1 -x -- --arm | tail -1)
    env E766_ROOT="$ROOT" "$PY" "$D/e00766_common.py" exit-record "$PHASE" "${ARM:--}" "$code"
    exit 3 ;;
esac
