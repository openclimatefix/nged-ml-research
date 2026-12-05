#!/bin/bash
# Experiment 752, driver: stage 1 ("pretrain"), stage 2 ("step2"), stage 3 ("fit": train phase),
# and the prediction pass ("pfit") of one arm at one refit month, or the smoke test's validation-row
# forecast ("valpred"). Every arm trains its own stage 1 (the encoder has more inputs than experiment
# 677's stored one), under this experiment's own data folder; experiment 704's folder is read only for
# the stored B1 statistics of its CAMS-free arm.
#
# README. Runs `e00752_k1.py`, which relies on experiments 677, 574, 581, 591, 510, 437, 560, and 704 (read
# only: its CAMS-free trailing tables and stored B1 statistics), on experiment 707's back-fill through
# `e00752_longwindow.py`, and on this folder's `e00752_arms.py`, `e00752_features.py`, `e00752_model.py`,
# `e00752_rows.py`, and `e00752_stage1.py`. PYTHONPATH: this script sources `ml-experiments/00524*/env.sh`,
# which puts every experiment folder on it. Needs `uv sync --group gpu` and runs `.venv/bin/python` directly
# (never `uv run`, which would move the job out of its scope).
#
# usage: [GATE=1] e00752_run.sh ARM MONTH PHASE   ARM: R1 TH THP; MONTH: 2024-12 .. 2026-06;
#                                         PHASE: pretrain | step2 | fit | pfit | valpred | all (pretrain, step2, fit, pfit)
# env:   DATA_PATH_INTERNAL (required), SEEDS ("0 1 2"), CORES (default 22,23),
#        CAP (system memory cap of one process, default 16G), GPU_CAP_GB (GPU memory cap of one process, default
#        12, enforced inside the process through `torch.cuda.set_per_process_memory_fraction`),
#        R752 and R704 (data folders; R752 must contain 00752-temperature-history-features-for-primary-demand-in-cold-snaps
#        or 00752-smoke, and not 00677; R704 is experiment 704's folder). GATE=1: the replay gate (arm R1, month
#        2026-02, experiment 677's own 730-day window and experiment 704's CAMS-free tables), written to $R752/gate.
#        SMOKE=1: one epoch per stage, output to .claude/scratch/e752_smoke/00752-smoke, never the experiment's data folder.
# The CPU dry run (`e00752_k1.py k1_ARM dryrun`) is not a phase of this launcher. It builds the scored month's test rows
# and writes a code-hash marker under E00677_ROOT, so it refuses any root but a scratch folder whose name contains
# `00752-dryrun` (for example .claude/scratch/e752_dryrun/00752-dryrun); never point it at the experiment's data folder.
# This launcher checks no review markers: only `e00752_phases.py` does, so run phases through it.
# `STOP_HOURS` from the environment is read by `e00752_phases.py` only, and is clamped to at most 13.0.
# Every stage is skipped when its output exists. Each Python command runs in a systemd scope with a memory
# cap and no swap, one BLAS thread, pinned to CORES. Phase times go to $R752/logs/phase_times.csv.
# EXIT CODES of this launcher and of `e00752_phases.py` (the only place that lists them; the Python
# scripts point here):
#   0   done
#   2   bad usage, missing input, or a phase without its review marker (run.sh and phases.py)
#   20  a stage of the chain failed (run.sh and phases.py)
#   21  phases.py only: the GPU-hours stop line was reached
#   22  e00752_score.py --gate (passed through by phases.py): the replay gate FAILED
#   75  the GPU is busy (run.sh, passed through by phases.py): nothing was started and nothing failed;
#       wait and run the same command again. The guard is the one of part 1 (`nvidia-smi` totals leave
#       room for one process's 12 GB under 36 GB, at most 2 GPU processes across all agents, so at most
#       2 processes of experiment 752, one lock file per slot).
#   1   is never used on purpose: it is a Python crash.
set -uo pipefail
ARM=$1; M=$2; PHASE=$3
D="$(cd "$(dirname "$0")" && pwd)"
REPO=$(cd "$D/../.." && pwd)
cd "$REPO"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
R704=${R704:-$DATA_PATH_INTERNAL/ml-experiments/00704-cams-free-inference-for-the-primaries-step-5-network}
if [ "${SMOKE:-0}" = 1 ]; then
  R752=$REPO/.claude/scratch/e752_smoke/00752-smoke
  export E00752_SMOKE=1
else
  R752=${R752:-$DATA_PATH_INTERNAL/ml-experiments/00752-temperature-history-features-for-primary-demand-in-cold-snaps}
  export E00752_SMOKE=0
fi
[[ "$R752" == *00752-temperature-history-features-for-primary-demand-in-cold-snaps* || "$R752" == *00752-smoke* ]] || { echo "R752 must be experiment 752's data folder: $R752"; exit 2; }
[[ "$R752" != *00677* ]] || { echo "never write under experiment 677's folder"; exit 2; }
case $ARM in R1|TH|THP) ;; *) echo "bad arm $ARM"; exit 2 ;; esac
SEEDS=${SEEDS:-0 1 2}
CORES=${CORES:-22,23}
CAP=${CAP:-16G}
GPU_CAP_GB=${GPU_CAP_GB:-12}
source "$(ls -d ml-experiments/00524*)/env.sh"   # PYTHONPATH, OMP_NUM_THREADS=1
if [ "${GATE:-0}" = 1 ]; then
  [ "$ARM" = R1 ] && [ "$M" = 2026-02 ] || { echo "the gate is arm R1 at 2026-02"; exit 2; }
  R752=$R752/gate; export E00752_GATE=1
else
  export E00752_GATE=0
fi
mkdir -p "$R752/logs"
export E00677_ROOT=$R752 E00677_SPAN=1 E00677_MONTH=$M E00752_ARM=$ARM
export STATS677=$R704/arms/drop/chains/5/$M/work   # experiment 704's stored CAMS-free (drop) B1 statistics, read only; the name is kept
[ -f "$STATS677/stats/B1/$M.npz" ] || echo "no stored B1 statistics of experiment 704 for $M; stage 1 writes its own"
A="--months $M --seeds $SEEDS"
ARMDIR=$R752/arms/k1_${ARM}_sp1/work
TAG=${M}_${ARM}
[ "${SMOKE:-0}" = 1 ] && TAG=smoke_${M}_${ARM}

py() {  # one Python process: memory cap, no swap, one BLAS thread, pinned cores
  systemd-run --user --scope -q -p MemoryMax="$CAP" -p MemorySwapMax=0 -p OOMPolicy=continue \
    env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PYTHONPATH" \
    DATA_PATH_INTERNAL="$DATA_PATH_INTERNAL" NGED_S3_BUCKET_URL=x NGED_S3_BUCKET_ACCESS_KEY=x NGED_S3_BUCKET_SECRET=x \
    E00677_ROOT="$R752" E00677_SPAN=1 E00677_MONTH="$M" E00752_ARM="$ARM" E00752_SMOKE="$E00752_SMOKE" E00752_GATE="$E00752_GATE" E00752_GPU_CAP_GB="$GPU_CAP_GB" \
    STATS677="$STATS677" E00677_PHASE="$E00677_PHASE" \
    taskset -c "$CORES" "$REPO/.venv/bin/python" "$@"
}

phase_time() {  # phase_time PHASE DEVICE START END: one CSV row per run phase
  local f=$R752/logs/phase_times.csv
  ( flock 9
    [ -s "$f" ] || echo "arm,month,phase,device,start_utc,end_utc" >&9
    echo "$ARM,$M,$1,$2,$3,$4" >&9 ) 9>>"$f"
}

CODE_HASH=$(cat "$D/e00752_k1.py" "$D/e00752_arms.py" "$D/e00752_features.py" "$D/e00752_longwindow.py" "$D/e00752_model.py" "$D/e00752_rows.py" "$D/e00752_stage1.py" | sha256sum | cut -d' ' -f1)  # the same files in the same order as HASHED_FILES in e00752_k1.py
check_code_hash() {  # a changed code state must not reuse earlier outputs (the smoke fits, for example)
  local marker=$ARMDIR/code_hash_$M.txt
  if [ -f "$marker" ] && [ "$(tr -d '[:space:]' < "$marker")" != "$CODE_HASH" ]; then
    echo "the experiment 752 code changed since $ARM $M was fitted: delete $ARMDIR outputs for $M first"; return 1
  fi
  return 0
}
have_pretrain() { for s in $SEEDS; do [ -f "$ARMDIR/pretrained_P2/${M}_s$s.pt" ] || return 1; done; }
have_step2() { for s in $SEEDS; do [ -f "$ARMDIR/step2/P5/${M}_s$s.pt" ] || return 1; done; }
have_models() { for s in $SEEDS; do [ -f "$ARMDIR/models/P5/${M}_d0_s$s.pt" ] || return 1; done; }
have_fits() { for s in $SEEDS; do [ -f "$ARMDIR/fits/P5/${M}_d0_s$s.parquet" ] || return 1; done; }
have_valpred() { for s in $SEEDS; do [ -f "$ARMDIR/valpred/${M}_d0_s$s.parquet" ] || return 1; done; }

EXIT_BUSY=75
gpu_guard() {  # refuse to start while the GPU is busy; the slot's lock is held until this script exits
  command -v nvidia-smi >/dev/null || return 0
  local used_mb ours=0 others=0 pid slot
  used_mb=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
  if [ $((used_mb + GPU_CAP_GB * 1024)) -gt 36864 ]; then
    echo "the GPU holds ${used_mb} MB; ${GPU_CAP_GB} GB more would pass the 36 GB total" >&2; return 1
  fi
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    if tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q 'e00752'; then ours=$((ours + 1)); else others=$((others + 1)); fi
  done
  if [ "$others" -ge 5 ]; then  # manager 2026-12-04: others limit raised from 2 to 5 (7 processes in total)
    echo "GPU processes: ${ours} of experiment 752 and ${others} of others; at most 5 GPU processes of others are allowed beside ours (limit raised from 2 by the manager)" >&2; return 1
  fi
  mkdir -p "$HOME/.cache"
  for slot in 1 2; do  # two slots: two processes of experiment 752 may run at once, each capped at GPU_CAP_GB
    exec 8>"$HOME/.cache/e00752_gpu_$slot.lock"
    if flock -n 8; then return 0; fi
  done
  echo "both GPU slots of experiment 752 are held" >&2
  return 1
}

run_stage() {  # run_stage NAME PHASE-ENV COMMAND ARGS...: time one Python stage; the log keeps the traceback
  local name=$1 phase=$2; shift 2
  gpu_guard || { echo "$M $ARM $name not started: GPU busy (exit $EXIT_BUSY)"; return $EXIT_BUSY; }
  local t0; t0=$(date -u +%FT%TZ)
  # The stage-1 log is appended to, so that a resumed stage 1 keeps the lines of the seeds that finished earlier
  # (the R1 reproduction check reads them); every other stage's log is truncated.
  local log="$R752/logs/${TAG}_$name.log"
  [ "$name" = pretrain ] || : > "$log"
  E00677_PHASE=$phase py "$D/e00752_k1.py" "k1_$ARM" "$@" $A >> "$log" 2>&1
  local code=$?
  phase_time "$name" cuda "$t0" "$(date -u +%FT%TZ)"
  if [ $code -ne 0 ]; then echo "$M $ARM $name FAILED with exit code $code (see $R752/logs/${TAG}_$name.log)"; return 20; fi
  echo "$M $ARM $name done $(date -u +%T)"
}

run_pretrain() {
  check_code_hash || return 20
  if have_pretrain; then echo "$M $ARM pretrain exists"; return 0; fi
  run_stage pretrain train pretrain
}

run_step2() {
  check_code_hash || return 20
  have_pretrain || { echo "missing stage-1 weights for $ARM $M: run pretrain first"; return 20; }
  if have_step2; then echo "$M $ARM step2 exists"; return 0; fi
  run_stage step2 train step2
}

run_fit() {
  check_code_hash || return 20
  have_step2 || { echo "missing step-2 weights for $ARM $M: run step2 first"; return 20; }
  if have_models && [ -f "$R752/logs/${TAG}_fit.log" ] && grep -q "CHECKS PASSED" "$R752/logs/${TAG}_fit.log"; then echo "$M $ARM fit exists"; return 0; fi
  run_stage fit train fit
}

run_pfit() {
  check_code_hash || return 20
  have_models || { echo "missing .pt files for $ARM $M: $SEEDS"; return 20; }
  grep -q "CHECKS PASSED" "$R752/logs/${TAG}_fit.log" || { echo "train log of $ARM $M lacks CHECKS PASSED"; return 20; }
  if have_fits; then echo "$M $ARM pfit exists"; return 0; fi
  rm -f "$ARMDIR"/fits/P5/${M}_d0_s?.empty  # the train phase's markers; fit_arm would skip on them
  run_stage pfit predict fit
}

run_valpred() {
  check_code_hash || return 20
  have_models || { echo "missing .pt files for $ARM $M: $SEEDS"; return 20; }
  if have_valpred; then echo "$M $ARM valpred exists"; return 0; fi
  run_stage valpred train valpred
}

case $PHASE in
  pretrain) run_pretrain ;;
  step2) run_step2 ;;
  fit) run_fit ;;
  pfit) run_pfit ;;
  valpred) run_valpred ;;
  all) run_pretrain && run_step2 && run_fit && run_pfit ;;
  *) echo "bad phase $PHASE"; exit 2 ;;
esac
