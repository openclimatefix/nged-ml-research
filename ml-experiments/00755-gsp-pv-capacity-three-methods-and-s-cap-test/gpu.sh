#!/bin/bash
# Experiment 755's launcher: one phase, one process, pinned to cores 8-15, under a memory-capped
# systemd scope with swap off, and at most one GPU process of this experiment at a time.
#
# usage: E755_ARM=ARM gpu.sh MARKERS {cpu|gpu} PHASE SCRIPT [args]
#   E755_ARM  the arm whose root the phase works in: S1, SP, SV, SL, or SQ
#   MARKERS   the review markers the phase needs, separated by commas (code_review,
#             smoke_review, paths_frozen, second_review, results_review); each is a file
#             <755 data>/reviews/<name>.ok, and the SCRIPT must be among the hashes a marker lists
#             if it lists any
#   PHASE     a short name for the time log
#   SCRIPT    a script of this folder
#
# E755_ROOT (default: the experiment's data folder) is the folder that holds the arms; a smoke run
# sets it under the repository's .claude/scratch and E755_SMOKE=1. Each phase appends one line to
# $E755_ROOT/logs/phase_times.tsv: arm, phase, device, start and end (UTC), exit code, and the
# start and end as seconds since the epoch (which `run_fits.sh` sums into GPU-process-hours).
#
# Exit codes: 0 done; 3 the phase failed (a failure record for a code Python did not set is written
# by experiment 740's exit-record); 4 a known-answer gate failed; 5 a review marker is missing or
# stale; 75 another GPU phase of this experiment is running; 76 the GPU has under 4000 MiB free;
# 78 a fit's loss was not finite. Codes 75 and 76 belong to this launcher alone, so a chain can
# tell a busy GPU from a failed fit. The GPU is shared with other sessions, so another session's
# process does not stop a phase, but experiment 755 never runs two GPU processes at once.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
cd "$R" || exit 3
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
: "${E755_ARM:?set E755_ARM to S1, SP, SV, SL, or SQ}"
export DATA_PATH_INTERNAL MLFLOW_DISABLE_AGENT_HINT=1
if [ -z "${E755_ENV_SOURCED:-}" ]; then source ml-experiments/00524*/env.sh; export E755_ENV_SOURCED=1; fi  # a second source would double PYTHONPATH past the 128 KB limit of one environment string
MARKERS=$1 DEVICE=$2 PHASE=$3 SCRIPT=$4
shift 4
case $E755_ARM in
  S1|SP|SV|SL|SQ) ;;
  *) echo "E755_ARM must be S1, SP, SV, SL, or SQ" >&2; exit 3 ;;
esac
case $DEVICE in
  cpu|gpu) ;;
  *) echo "device must be cpu or gpu" >&2; exit 3 ;;
esac
TOP="${E755_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00755-gsp-pv-capacity-three-methods-and-s-cap-test}"
ROOT="$TOP/$E755_ARM"
PY="$R/.venv/bin/python"
IFS=',' read -ra NEEDED <<< "$MARKERS"
for marker in "${NEEDED[@]}"; do
  env E755_ROOT="$TOP" "$PY" "$D/e00755_scap_common.py" require "$marker" "$SCRIPT"
  gate=$?
  # Only the marker check's own refusal is a 5; an import error or a hashing error is a failure.
  [ $gate -eq 5 ] && exit 5
  [ $gate -ne 0 ] && exit 3
done
mkdir -p "$TOP/logs" "$ROOT"
if [ "$DEVICE" = "gpu" ]; then
  exec 9>"$TOP/logs/gpu.lock"
  flock -n 9 || { echo "another GPU phase of experiment 755 is running; $PHASE not started" >&2; exit 75; }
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
start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
start_s=$(date -u +%s)
systemd-run --user --scope -q -p MemoryMax="${MEM_CAP:-16G}" -p MemorySwapMax=0 \
  -p OOMPolicy=continue taskset -c 8-15 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-1}" \
  CUDA_VISIBLE_DEVICES="$VISIBLE" PYTHONPATH="$PYTHONPATH" E00740_ROOT="$ROOT" E755_ROOT="$TOP" \
  E755_ARM="$E755_ARM" E755_SMOKE="${E755_SMOKE:-}" E00669_HIDE=0 \
  DATA_PATH_INTERNAL="$DATA_PATH_INTERNAL" MLFLOW_DISABLE_AGENT_HINT=1 \
  NGED_S3_BUCKET_URL=x NGED_S3_BUCKET_ACCESS_KEY=x NGED_S3_BUCKET_SECRET=x \
  "$PY" "$D/$SCRIPT" "$@"
code=$?
end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
end_s=$(date -u +%s)
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$E755_ARM" "$PHASE" "$DEVICE" "$start" "$end" "$code" \
  "$start_s" "$end_s" >> "$TOP/logs/phase_times.tsv"
case $code in
  0|3|4|5|78) exit $code ;;
  *)
    env E00740_ROOT="$ROOT" "$PY" "$(ls -d "$R"/ml-experiments/00740-*/)e00740_common.py" \
      exit-record "$PHASE" "$E755_ARM" "$code"
    exit 3 ;;
esac
