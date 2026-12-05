#!/bin/bash
# Experiment 763's launcher: one phase, one process, pinned to cores 12-15, under a memory-capped
# systemd scope with swap off, and at most one GPU process of this experiment at a time.
#
# usage: E763_ARM=ARM [E763_PHASE=B] gpu.sh {cpu|gpu} PHASE SCRIPT [args]
#   E763_ARM    the arm whose root the phase works in: Ca0, Ca, or Ta in phase A; Ca0, Cb0, Ca, Ta,
#               Cb, or Tb in phase B
#   E763_PHASE  `B` runs phase B, whose arms live under $E763_ROOT/phase_b/ (default: phase A)
#   PHASE       a short name for the time log
#   SCRIPT      a script of this folder
#
# The script itself refuses to run a stage whose review marker is missing (`e00763_common.py
# gate_command`), so the launcher does not name markers. E763_ROOT (default: the experiment's data
# folder) is the folder that holds the arms; a smoke run sets it under the repository's
# .claude/scratch and E763_SMOKE=1. Each phase appends one line to $E763_ROOT/logs/phase_times.tsv:
# arm, phase, device (cpu or gpu), start and end (UTC), exit code, and the start and end as seconds
# since the epoch, which `run_fits.sh` sums into GPU-process-hours.
#
# Exit codes: 0 done; 3 the phase failed; 4 a gate failed; 5 a review marker is missing or stale;
# 6 experiment 751's inputs or experiment 750's stored networks are missing;
# 75 another GPU phase of this experiment is running; 76 the GPU has under 13000 MiB free; 78 a
# fit's loss was not finite. Codes 75 and 76 belong to this launcher alone, so a chain can tell a
# busy GPU from a failed fit.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
cd "$R" || exit 3
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
: "${E763_ARM:?set E763_ARM to Ca0, Ca, or Ta}"
export DATA_PATH_INTERNAL MLFLOW_DISABLE_AGENT_HINT=1
if [ -z "${E763_ENV_SOURCED:-}" ]; then source ml-experiments/00524*/env.sh; export E763_ENV_SOURCED=1; fi  # a second source would double PYTHONPATH past the 128 KB limit of one environment string
DEVICE=$1 PHASE=$2 SCRIPT=$3
shift 3
E763_PHASE="${E763_PHASE:-A}"
case $E763_PHASE in
  A) case $E763_ARM in
       Ca0|Ca|Ta) ;;
       *) echo "E763_ARM must be Ca0, Ca, or Ta in phase A (Cb0, Cb, and Tb belong to phase B)" >&2; exit 3 ;;
     esac ;;
  B) case $E763_ARM in
       Ca0|Cb0|Ca|Ta|Cb|Tb) ;;
       *) echo "E763_ARM must be Ca0, Cb0, Ca, Ta, Cb, or Tb in phase B" >&2; exit 3 ;;
     esac ;;
  *) echo "E763_PHASE must be A or B" >&2; exit 3 ;;
esac
case $DEVICE in
  cpu|gpu) ;;
  *) echo "device must be cpu or gpu" >&2; exit 3 ;;
esac
TOP="${E763_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00763-gsp-capacity-awareness-cheat-arms}"
if [ "$E763_PHASE" = "B" ]; then ROOT="$TOP/phase_b/$E763_ARM"; else ROOT="$TOP/$E763_ARM"; fi
PY="$R/.venv/bin/python"
mkdir -p "$TOP/logs" "$ROOT"
if [ "$DEVICE" = "gpu" ]; then
  exec 9>"$TOP/logs/gpu.lock"
  flock -n 9 || { echo "another GPU phase of experiment 763 is running; $PHASE not started" >&2; exit 75; }
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ -n "$free" ] || { echo "nvidia-smi gave no free memory; $PHASE not started" >&2; exit 76; }
  if [ "$free" -lt 13000 ]; then
    echo "GPU has $free MiB free, under 13000; $PHASE not started" >&2
    exit 76
  fi
  VISIBLE="${CUDA_VISIBLE_DEVICES:-0}"
else
  VISIBLE=""
fi
start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
start_s=$(date -u +%s)
systemd-run --user --scope -q -p MemoryMax="${MEM_CAP:-16G}" -p MemorySwapMax=0 \
  -p OOMPolicy=continue taskset -c 12-15 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-1}" \
  CUDA_VISIBLE_DEVICES="$VISIBLE" PYTHONPATH="$PYTHONPATH" E00740_ROOT="$ROOT" E751_ROOT="$ROOT" \
  E763_ROOT="$TOP" E763_ARM="$E763_ARM" E763_PHASE="$E763_PHASE" E763_SMOKE="${E763_SMOKE:-}" \
  E00669_HIDE=0 \
  DATA_PATH_INTERNAL="$DATA_PATH_INTERNAL" MLFLOW_DISABLE_AGENT_HINT=1 \
  NGED_S3_BUCKET_URL=x NGED_S3_BUCKET_ACCESS_KEY=x NGED_S3_BUCKET_SECRET=x \
  "$PY" "$D/$SCRIPT" "$@"
code=$?
end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
end_s=$(date -u +%s)
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$E763_ARM" "$PHASE" "$DEVICE" "$start" "$end" "$code" \
  "$start_s" "$end_s" "$E763_PHASE" >> "$TOP/logs/phase_times.tsv"
case $code in
  0|3|4|5|6|78) exit $code ;;
  *)
    env E00740_ROOT="$ROOT" "$PY" "$(ls -d "$R"/ml-experiments/00740-*/)e00740_common.py" \
      exit-record "$PHASE" "$E763_ARM" "$code"
    exit 3 ;;
esac
