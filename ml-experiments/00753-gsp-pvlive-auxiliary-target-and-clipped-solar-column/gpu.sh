#!/bin/bash
# Experiment 753's launcher: one phase, one process, pinned to cores 8-15, under a memory-capped
# systemd scope with swap off, and at most one GPU process of this experiment at a time.
#
# usage: E753_ARM=ARM gpu.sh MARKER {cpu|gpu} PHASE {740|753} SCRIPT [args]
#   E753_ARM  the arm whose root the phase works in: X, S, X0, S0, or R (the smoke run's copy of
#             experiment 740's arm R)
#   MARKER    experiment 753's review marker the phase needs (code_review, fixed_code_review,
#             smoke_review, results_review)
#   PHASE     a short name for the time log
#   740|753   the folder SCRIPT lives in: experiment 740's reviewed scripts run unchanged through
#             e00753_run740.py, with E00740_ROOT set to the arm's root
#
# Experiment 753's marker must record SCRIPT under its `e753/` key: for experiment 740's scripts the
# marker body (`e00753_common.py hashes`) holds their hashes under the bare names, so the check asks
# for `e753/e00753_run740.py` and the hashes of every experiment 740 script are compared too.
#
# E753_ROOT (default: the experiment's data folder) is the folder that holds the arms; a smoke run
# sets it under the repository's .claude/scratch. Each phase appends one line to
# $E753_ROOT/logs/phase_times.tsv: arm, phase, device, start and end (UTC), exit code, and the start
# and end as seconds since the epoch (which `run_fits.sh` sums into GPU-process-hours).
#
# Exit codes: 0 done; 4 the grid check or a known-answer gate failed; 3 the phase failed (a failure
# record for a code Python did not set is written by experiment 740's exit-record); 5 the review
# marker is missing or stale; 75 another GPU phase of this experiment is running; 76 the GPU has
# under 4000 MiB free. The GPU is shared with other sessions, so another session's process does
# not stop a phase, but experiment 753 never runs two GPU processes at once.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
cd "$R" || exit 3
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
: "${E753_ARM:?set E753_ARM to X, S, X0, S0, or R}"
export DATA_PATH_INTERNAL MLFLOW_DISABLE_AGENT_HINT=1
source ml-experiments/00524*/env.sh
MARKER=$1 DEVICE=$2 PHASE=$3 FOLDER=$4
shift 4
SCRIPT=$1
case $FOLDER in
  740) RUN=("$D/e00753_run740.py" "$(ls -d "$R"/ml-experiments/00740-*/)$SCRIPT") ;;
  753) RUN=("$D/$SCRIPT") ;;
  *) echo "folder must be 740 or 753" >&2; exit 3 ;;
esac
case $E753_ARM in
  X|S|X0|S0|R) ;;
  *) echo "E753_ARM must be X, S, X0, S0, or R" >&2; exit 3 ;;
esac
TOP="${E753_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column}"
ROOT="$TOP/$E753_ARM"
PY="$R/.venv/bin/python"
env E753_ROOT="$TOP" "$PY" "$D/e00753_common.py" require "$MARKER" "e753/${RUN[0]##*/}"
gate=$?
# Only the marker check's own refusal is a 5; an import error or a hashing error is a failure.
[ $gate -eq 5 ] && exit 5
[ $gate -ne 0 ] && exit 3
mkdir -p "$TOP/logs" "$ROOT"
if [ "$DEVICE" = "gpu" ]; then
  exec 9>"$TOP/logs/gpu.lock"
  flock -n 9 || { echo "another GPU phase of experiment 753 is running; $PHASE not started" >&2; exit 75; }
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
  CUDA_VISIBLE_DEVICES="$VISIBLE" PYTHONPATH="$PYTHONPATH" E00740_ROOT="$ROOT" E753_ROOT="$TOP" \
  E753_ARM="$E753_ARM" E753_SMOKE="${E753_SMOKE:-}" E00669_HIDE=0 DATA_PATH_INTERNAL="$DATA_PATH_INTERNAL" \
  MLFLOW_DISABLE_AGENT_HINT=1 \
  NGED_S3_BUCKET_URL=x NGED_S3_BUCKET_ACCESS_KEY=x NGED_S3_BUCKET_SECRET=x \
  "$PY" "${RUN[@]}" "${@:2}"
code=$?
end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
end_s=$(date -u +%s)
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$E753_ARM" "$PHASE" "$DEVICE" "$start" "$end" "$code" \
  "$start_s" "$end_s" >> "$TOP/logs/phase_times.tsv"
case $code in
  0) exit 0 ;;
  5) exit 5 ;;
  3) exit 3 ;;
  4) exit 4 ;;
  *)
    env E00740_ROOT="$ROOT" "$PY" "$(ls -d "$R"/ml-experiments/00740-*/)e00740_common.py" \
      exit-record "$PHASE" "$E753_ARM" "$code"
    exit 3 ;;
esac
