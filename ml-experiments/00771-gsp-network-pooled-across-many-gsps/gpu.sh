#!/bin/bash
# Experiment 771's launcher: one phase, one process, pinned to cores 16-23 (TASKSET_CORES), under a
# memory-capped systemd scope with swap off, one BLAS and one Polars thread.
#
# usage: gpu.sh MARKER {cpu|gpu} PHASE SCRIPT [args]
#   MARKER  the review marker the phase needs (code_review, smoke_review, fixed_code_review,
#           results_review)
#   PHASE   a short name for the time log
#   SCRIPT  a script of this folder
#
# E771_ROOT (default: the experiment's data folder) is the root every output goes under; a smoke
# run sets it under the repository's .claude/scratch. E00740_ROOT is set to the same folder, so that
# experiment 740's failure records and peak logs land there.
#
# Exit codes: 0 done; 3 the phase failed (a failure record is under $ROOT/logs, also written here
# for an exit code Python did not set, such as 137 after an OOM kill); 4 a gate failed or the GPU
# total is above the stop line; 5 the review marker is missing or stale; 6 an input is missing; 75
# nvidia-smi gave no reading; 76 the GPU has under 4000 MiB free. The time log
# ($ROOT/logs/phase_times.tsv) gets one line per phase: phase, device, start, end, exit code.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
cd "$R" || exit 3
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
export DATA_PATH_INTERNAL MLFLOW_DISABLE_AGENT_HINT=1
# env.sh prepends every experiment folder to PYTHONPATH on each sourcing; two copies exceed the
# 128 KiB limit on one environment string, so source it only when PYTHONPATH lacks this folder.
case ":${PYTHONPATH:-}:" in
  *":$R/ml-experiments/00771-gsp-network-pooled-across-many-gsps/:"*) ;;
  *) source ml-experiments/00524*/env.sh ;;
esac
MARKER=$1 DEVICE=$2 PHASE=$3
shift 3
SCRIPT=$1
ROOT="${E771_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00771-gsp-network-pooled-across-many-gsps}"
mkdir -p "$ROOT/logs"
# One GPU process at a time: a second launcher waits here, before it reads the GPU total, so two
# phases cannot both pass the 9.0 line.
if [ "$DEVICE" = "gpu" ]; then
  exec 9>"$ROOT/logs/gpu.lock"
  flock 9
fi
PY="$R/.venv/bin/python"
GPU_STOP_H=9.0
env E771_ROOT="$ROOT" E00740_ROOT="$ROOT" "$PY" "$D/e00771_control.py" require "$MARKER" "e771/$SCRIPT"
gate=$?
[ $gate -eq 5 ] && exit 5
[ $gate -ne 0 ] && exit 3
if [ "$DEVICE" = "gpu" ]; then
  used=$(env E771_ROOT="$ROOT" E00740_ROOT="$ROOT" "$PY" "$D/e00771_control.py" gpu-hours "$ROOT/logs/phase_times.tsv")
  case "$used" in
    ''|*[!0-9.]*|*.*.*) echo "gpu-hours gave no number ('$used'); $PHASE not started" >&2; exit 4 ;;
  esac
  if awk -v u="$used" -v s="$GPU_STOP_H" 'BEGIN { exit !(u >= s) }'; then
    echo "GPU total $used h has reached $GPU_STOP_H h; $PHASE not started" >&2
    exit 4
  fi
  # The phase may run only for the hours that are left; `timeout` kills it at the line, and the
  # time log below counts the killed phase's hours.
  # Rounded up, so that a limit under one second is one second, never 0 (`timeout 0` has no limit).
  LIMIT=$(awk -v u="$used" -v s="$GPU_STOP_H" 'BEGIN { x = (s - u) * 3600; n = int(x); if (n < x) n++; print n }')
  if [ "$LIMIT" -lt 1 ]; then
    echo "no GPU time left ($used of $GPU_STOP_H h); $PHASE not started" >&2
    exit 4
  fi
  LIMIT_CMD=(timeout -k 60 --signal=TERM "$LIMIT")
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
  LIMIT_CMD=()
fi
mkdir -p "$ROOT/logs"
start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
systemd-run --user --scope -q -p MemoryMax="${MEM_CAP:-32G}" -p MemorySwapMax=0 \
  -p OOMPolicy=continue "${LIMIT_CMD[@]}" taskset -c "${TASKSET_CORES:-16-23}" env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 CUDA_VISIBLE_DEVICES="$VISIBLE" \
  PYTHONPATH="$PYTHONPATH" E771_ROOT="$ROOT" E00740_ROOT="$ROOT" E00669_HIDE=0 \
  DATA_PATH_INTERNAL="$DATA_PATH_INTERNAL" MLFLOW_DISABLE_AGENT_HINT=1 \
  NGED_S3_BUCKET_URL=https://example.com NGED_S3_BUCKET_ACCESS_KEY=dummy \
  NGED_S3_BUCKET_SECRET=dummy "$PY" "$D/$@"
code=$?
end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf '%s\t%s\t%s\t%s\t%s\n' "$PHASE" "$DEVICE" "$start" "$end" "$code" >> "$ROOT/logs/phase_times.tsv"
case $code in
  0) exit 0 ;;
  3|4|5|6) exit $code ;;
  124)
    echo "$PHASE reached the GPU stop line of $GPU_STOP_H h and was stopped" >&2
    exit 4 ;;
  *)
    ARM=$(printf '%s\n' "$@" | grep -A1 -x -- --arm | tail -1)
    env E771_ROOT="$ROOT" E00740_ROOT="$ROOT" "$PY" "$D/e00771_control.py" \
      exit-record "$PHASE" "${ARM:--}" "$code"
    exit 3 ;;
esac
