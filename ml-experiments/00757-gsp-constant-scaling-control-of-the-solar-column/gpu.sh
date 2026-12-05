#!/bin/bash
# Experiment 757's launcher: one phase, one process, pinned to cores 8-15, under a memory-capped
# systemd scope with swap off, and at most one GPU process of this experiment at a time.
#
# usage: E757_ARM=ARM gpu.sh MARKERS {cpu|gpu} PHASE SCRIPT [args]
#   E757_ARM  the arm whose root the phase works in: K or K1
#   MARKERS   the review markers the phase needs, separated by commas (plan_review, code_review,
#             smoke_review, second_review, constants_frozen, results_review); each is a file
#             <757 data>/reviews/<name>.ok, and the SCRIPT must be among the hashes a marker lists
#             if it lists any
#   PHASE     a short name for the time log
#   SCRIPT    a script of this folder
#
# E757_ROOT (default: the experiment's data folder) is the folder that holds the arms; a smoke run
# sets it under the repository's .claude/scratch and E757_SMOKE=1. The launcher exports it as
# E755_ROOT too, because experiment 755's helpers resolve their folders through that variable and
# fall back to experiment 755's own data folder without it (`e00757_common.bind_root` refuses a
# root that is experiment 755's). Each phase appends one line to $E757_ROOT/logs/phase_times.tsv:
# arm, phase, device, start and end (UTC), exit code, and the start and end as seconds since the
# epoch (which `run_fits.sh` sums into GPU-process-hours).
#
# Exit codes: 0 done; 3 the phase failed (a failure record for a code Python did not set is written
# by experiment 740's exit-record); 4 the known-answer gate failed; 5 a review marker is missing or
# stale; 75 another GPU phase of this experiment is running; 76 the GPU has under 4000 MiB free
# (or the process went over its 12 GiB GPU cap); 78 a fit's loss was not finite; 79 the constants
# were refused (out of range, or the copied path table does not match experiment 755's frozen
# hash); 80 the scorer did not reproduce experiment 755's CP. Codes 75 and 76 belong to this
# launcher alone, so a chain can tell a busy GPU from a failed fit. The GPU is shared with other
# sessions, so another session's process does not stop a phase, but experiment 757 never runs two
# GPU processes at once. MEM_CAP defaults to 16G; the scoring and report phases pass MEM_CAP=6G.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
cd "$R" || exit 3
[ -n "${DATA_PATH_INTERNAL:-}" ] || { echo "set DATA_PATH_INTERNAL to the private data folder" >&2; exit 3; }
[ -n "${E757_ARM:-}" ] || { echo "set E757_ARM to K or K1" >&2; exit 3; }
export DATA_PATH_INTERNAL MLFLOW_DISABLE_AGENT_HINT=1
if [ -z "${E757_ENV_SOURCED:-}" ]; then source ml-experiments/00524*/env.sh; export E757_ENV_SOURCED=1; fi  # a second source would double PYTHONPATH past the 128 KB limit of one environment string
MARKERS=$1 DEVICE=$2 PHASE=$3 SCRIPT=$4
shift 4
case $E757_ARM in
  K|K1) ;;
  *) echo "E757_ARM must be K or K1" >&2; exit 3 ;;
esac
case $DEVICE in
  cpu|gpu) ;;
  *) echo "device must be cpu or gpu" >&2; exit 3 ;;
esac
TOP="${E757_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00757-gsp-constant-scaling-control-of-the-solar-column}"
case "$(realpath -m "$TOP")" in
  "$(realpath -m "$DATA_PATH_INTERNAL")/ml-experiments/00757-gsp-constant-scaling-control-of-the-solar-column")
    [ -z "${E757_SMOKE:-}" ] || { echo "refusing root $TOP: E757_SMOKE is set" >&2; exit 3; } ;;
  "$(realpath -m "$R")/.claude/scratch/e757_smoke")
    [ "${E757_SMOKE:-}" = 1 ] || { echo "refusing root $TOP: E757_SMOKE is not 1" >&2; exit 3; } ;;
  *) echo "refusing root $TOP" >&2; exit 3 ;;
esac
ROOT="$TOP/$E757_ARM"
PY="$R/.venv/bin/python"
IFS=',' read -ra NEEDED <<< "$MARKERS"
for marker in "${NEEDED[@]}"; do
  env E755_ROOT="$TOP" E757_ROOT="$TOP" "$PY" "$D/e00757_common.py" require "$marker" "$SCRIPT"
  gate=$?
  # Only the marker check's own refusal is a 5; an import error or a hashing error is a failure.
  [ $gate -eq 5 ] && exit 5
  [ $gate -ne 0 ] && exit 3
done
mkdir -p "$TOP/logs" "$ROOT"
if [ "$DEVICE" = "gpu" ]; then
  exec 9>"$TOP/logs/gpu.lock"
  flock -n 9 || { echo "another GPU phase of experiment 757 is running; $PHASE not started" >&2; exit 75; }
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
  E757_ROOT="$TOP" E757_ARM="$E757_ARM" E757_SMOKE="${E757_SMOKE:-}" E755_SMOKE="${E757_SMOKE:-}" \
  E00669_HIDE=0 DATA_PATH_INTERNAL="$DATA_PATH_INTERNAL" MLFLOW_DISABLE_AGENT_HINT=1 \
  NGED_S3_BUCKET_URL=x NGED_S3_BUCKET_ACCESS_KEY=x NGED_S3_BUCKET_SECRET=x \
  "$PY" "$D/$SCRIPT" "$@"
code=$?
end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
end_s=$(date -u +%s)
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$E757_ARM" "$PHASE" "$DEVICE" "$start" "$end" "$code" \
  "$start_s" "$end_s" >> "$TOP/logs/phase_times.tsv"
case $code in
  0|3|4|5|76|78|79|80) exit $code ;;
  *)
    env E00740_ROOT="$ROOT" "$PY" "$(ls -d "$R"/ml-experiments/00740-*/)e00740_common.py" \
      exit-record "$PHASE" "$E757_ARM" "$code"
    exit 3 ;;
esac
