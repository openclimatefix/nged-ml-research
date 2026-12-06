#!/bin/bash
# Experiment 763's phase A chain: arm Ca0 (the known-answer gate), arm Ca, the hidden-power gate,
# arm Ta, the readout variants of Ca, and the interim scorer, phase by phase through gpu.sh.
# Every arm refits experiment 751's arm R3L from experiment 750's stored stage 1 networks, so no
# phase pre-trains. Cb, Tb, and Cb0 (phase B) are refused by every script in phase A.
#
# With --phase-b the chain is phase B: the known-answer gates Ca0 and Cb0 (each against experiment
# 760's arm RL, so each gate exits 6 until arm RL's forecasts exist), the arms Ca, Ta, Cb, and Tb
# on 25 folds (2024-11 to 2026-11) and seeds 0 to 9 from experiment 760's arm R stage 1 networks,
# the hidden-power gates of Ca and Cb at fold 2024-11, the origin tests, and the development
# scorer (20 folds, 2024-11 to 2026-06) with the verdict writer. The 5 folds 2026-07 to 2026-11
# are fitted and read out but never scored by this chain; `--phase-b --sealed` runs only the
# sealed scorer, which refuses (exit 5) unless `scores/verdict.json` is committed and
# `reviews/sealed_marker.json` names that commit. Phase B's outputs are under
# <root>/phase_b/. Phase B costs about 1.05 GPU-process-hours per arm over 25 folds.
#
# The chain stops at the first phase that does not exit 0 and passes its exit code on: 3 a failed
# phase, 4 a gate failed, 5 a review marker is missing or stale, 6 experiment 751's inputs or
# experiment 750's stored networks are missing, 75 another GPU phase of this
# experiment is running, 76 too little free GPU memory, 78 a fit's loss was not finite. Exit code 77
# means the summed GPU-process-hours of `logs/phase_times.tsv` passed the stop line (9.0): ask the
# manager. The chain prints a note at 3.9 (phase A) or 5.8 (phase B; the log is cumulative, so phase B's
# 4.6 projected hours sit on top of the 1.15 that phase A has already logged). Do not merge or
# rebase the branch during a run: the markers hash this folder's scripts.
# A manual `readout` re-run after a prune needs `assemble` first: the prune deletes the assembled
# variants and the stored 11-level forecasts that the readout compares with.
#
# Every script checks the review marker of its own stage, so the chain needs no marker list:
# `prepare`, `capacity-tables`, `testrows` need code_review; every other stage of a real run needs
# smoke_review; Ca and Ta also need Ca0's known-answer gate. A smoke run needs only code_review.
#
# usage: run_fits.sh --dry-run   print every phase and the projected GPU-process-hours; run nothing
#        run_fits.sh --phase-b   the phase B chain (with --dry-run, --smoke as for phase A;
#                                --phase-b --sealed runs the sealed scorer only)
#        run_fits.sh --smoke     fold 2026-03, seed 0 for each arm and seeds 0 and 1 for the gate,
#                                every arm, 1 epoch each, outputs
#                                under .claude/scratch/e763_smoke. Each arm is read out on validation
#                                rows and, for seed 0, also on the test rows of fold 2026-03 (a
#                                development fold), because the known-answer gate and the scorer
#                                read `seed_preds13`, which holds test rows; RL's stored forecasts
#                                and Ca-cut are test rows only. The scorer runs on fold 2026-03 and
#                                seed 0, skipping the baselines and the check of RL against
#                                experiment 751's headline, which need all 10 seeds and 8 folds
#        run_fits.sh             the full phase A chain
# The flags --smoke, --dry-run, --phase-b, and --sealed may be given together, in any order; any
# other argument is refused (exit 2). --sealed needs --phase-b and is refused with --smoke.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
PY="$R/.venv/bin/python"
cd "$R" || exit 3
if [ -z "${E763_ENV_SOURCED:-}" ]; then source ml-experiments/00524*/env.sh; export E763_ENV_SOURCED=1; fi  # a second source would double PYTHONPATH past the 128 KB limit of one environment string
GPU_HOURS_NOTE_SET="${GPU_HOURS_NOTE:-}"
DRY=0
SMOKE=()
ROWS=test
MONTHS=()
GATE_MONTHS=(--months 2026-05 2026-06)
HIDDEN_ARGS=(--hidden --months 2025-11 --seeds 0)
SCORE_ARGS=()
FIRST=(0 1)
REST=(2 3 4 5 6 7 8 9)
SMOKE_RUN=0
PHASE_B=0
SEALED=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --smoke) SMOKE_RUN=1 ;;
    --phase-b) PHASE_B=1 ;;
    --sealed) SEALED=1 ;;
    *) echo "unknown argument: $arg (use --dry-run, --smoke, --phase-b, --sealed)" >&2; exit 2 ;;
  esac
done
if [ $SEALED -eq 1 ] && { [ $PHASE_B -eq 0 ] || [ $SMOKE_RUN -eq 1 ]; }; then
  echo "--sealed needs --phase-b and cannot be a smoke run" >&2
  exit 2
fi
if [ $PHASE_B -eq 1 ]; then export E763_PHASE=B; else unset E763_PHASE; fi
if [ $SMOKE_RUN -eq 1 ]; then
  export E763_ROOT="$R/.claude/scratch/e763_smoke" E763_SMOKE=1
  SMOKE=(--smoke) ROWS=validation MONTHS=(--months 2026-03) GATE_MONTHS=(--months 2026-03)
  HIDDEN_ARGS=(--hidden --months 2026-03 --seeds 0)
  SCORE_ARGS=(--months 2026-03 --seeds 0)
  FIRST=(0) REST=()
else
  unset E763_ROOT E763_SMOKE
  if [ $PHASE_B -eq 1 ]; then HIDDEN_ARGS=(--hidden --months 2024-11 --seeds 0); fi
fi
# Projected GPU-process-hours per phase, from experiment 751's timings (step 2 11.3 min, fine-tune
# 5.2 min, readout 2.0 min for 120 chains): about 0.32 per arm over 12 folds.
PROJECT_GATE=0.06 PROJECT_ARM=0.35 PROJECT_HIDDEN=0.05 PROJECT_TESTS=0.10 PROJECT_VARIANTS=0.05
projected=0
TOP="${E763_ROOT:-${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}/ml-experiments/00763-gsp-capacity-awareness-cheat-arms}"
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
noted=0
if [ $DRY -eq 0 ]; then
  # Stop rule: the guard tests are the first phase of every chain.
  # The tests run without the smoke variables, which a smoke run has exported above.
  if ! (cd "$R" && env -u E763_SMOKE -u E763_ROOT taskset -c 12-15 "$PY" -m pytest "$D" -q -x -p no:xdist); then
    echo "stop rule: the guard tests of experiment 763 failed; no phase runs" >&2
    exit 3
  fi
fi

# step DEVICE PHASE SCRIPT [args]: one gpu.sh phase of the current $ARM, then the GPU-hours line
step() {
  local device=$1 phase=$2
  if [ $DRY -eq 1 ]; then
    echo "[dry-run] $device $ARM-$phase ${*:3}"
    return 0
  fi
  E763_ARM=$ARM "$D/gpu.sh" "$@"
  local code=$?
  if [ $code -ne 0 ]; then
    echo "chain stopped at phase $phase of arm $ARM with exit code $code" >&2
    exit $code
  fi
  if [ "$device" = "gpu" ]; then
    hours=$(E763_ROOT="$TOP" "$PY" "$D/e00763_common.py" hours)
    echo "GPU-process-hours so far: $hours (note at $GPU_HOURS_NOTE, stop at 9.0)"
    if ! E763_ROOT="$TOP" "$PY" "$D/e00763_common.py" stop; then
      echo "GPU-hours stop line passed at phase $phase; ask the manager before continuing" >&2
      exit 77
    fi
    if [ $noted -eq 0 ] && awk -v h="$hours" -v l="$GPU_HOURS_NOTE" 'BEGIN {exit !(h > l)}'; then
      echo "NOTE: past $GPU_HOURS_NOTE GPU-process-hours, the unconditional estimate" >&2
      noted=1
    fi
  fi
}

project() { projected=$(awk -v a="$projected" -v b="$1" 'BEGIN {print a + b}'); }

fit() {  # fit LABEL SEEDS...: step 2, fine-tune, assemble, readout for the current arm
  local label=$1
  shift
  step gpu "step2-$label" e00763_fit.py step2 --arm "$ARM" "${MONTHS[@]}" --seeds "$@" "${SMOKE[@]}"
  step gpu "fit-$label" e00763_fit.py fit --arm "$ARM" "${MONTHS[@]}" --seeds "$@" "${SMOKE[@]}"
  step cpu "assemble-$label" e00763_fit.py assemble --arm "$ARM" "${MONTHS[@]}" --seeds "$@" "${SMOKE[@]}"
  step gpu "readout-$label" e00763_fit.py readout --arm "$ARM" "${MONTHS[@]}" --rows $ROWS --seeds "$@" "${SMOKE[@]}"
  if [ ${#SMOKE[@]} -gt 0 ]; then
    step gpu "readout-test-$label" e00763_fit.py readout --arm "$ARM" "${MONTHS[@]}" --rows test --seeds 0 "${SMOKE[@]}"
  fi
}

# --- phase B ---------------------------------------------------------------------------------
if [ $PHASE_B -eq 1 ]; then
  # Projected GPU-process-hours, from experiment 751's timings scaled to 25 folds: about 1.05 per
  # arm (step 2, fine-tune, readout, pruning), 0.025 per arm for the capacity origin test, 0.06
  # per known-answer gate, 0.05 per hidden-power gate, and 0.10 for Ca's readout variants.
  PROJECT_GATE_B=0.06 PROJECT_ARM_B=1.05 PROJECT_HIDDEN_B=0.05 PROJECT_VARIANTS_B=0.10
  PROJECT_CAPTEST_B=0.025
  GPU_HOURS_NOTE="${GPU_HOURS_NOTE_SET:-5.8}"
  if [ $SEALED -eq 1 ]; then
    ARM=Ca0
    step cpu sealed e00763_sealed.py
    echo "sealed scorer finished"
    exit 0
  fi
  # Phase B0: the shared CPU tables, and every arm's inputs (stage 1 hashes, linked test rows).
  ARM=Ca0
  step cpu capacity-tables e00763_fit.py capacity-tables "${SMOKE[@]}"
  for ARM in Ca0 Cb0 Ca Ta Cb Tb; do
    step cpu prepare e00763_fit.py prepare --arm "$ARM" "${SMOKE[@]}"
    step cpu testrows-link e00763_fit.py testrows-link --arm "$ARM" "${SMOKE[@]}"
  done
  # Phase B1: the known-answer gates. Each gate arm is its network's code with the new weights
  # pinned to zero, so it must reproduce experiment 760's arm RL; the gate exits 6 until arm RL
  # has forecasts for the gate folds.
  for ARM in Ca0 Cb0; do
    step gpu cap-origin-test-gate e00763_fit.py cap-origin-test --arm "$ARM" "${GATE_MONTHS[@]}" "${SMOKE[@]}"
    step gpu step2-gate e00763_fit.py step2 --arm "$ARM" "${GATE_MONTHS[@]}" --seeds 0 1 "${SMOKE[@]}"
    step gpu fit-gate e00763_fit.py fit --arm "$ARM" "${GATE_MONTHS[@]}" --seeds 0 1 "${SMOKE[@]}"
    step cpu assemble-gate e00763_fit.py assemble --arm "$ARM" "${GATE_MONTHS[@]}" --seeds 0 1 "${SMOKE[@]}"
    step gpu readout-gate e00763_fit.py readout --arm "$ARM" "${GATE_MONTHS[@]}" --rows $ROWS --seeds 0 1 "${SMOKE[@]}"
    if [ ${#SMOKE[@]} -gt 0 ]; then
      step gpu readout-test-gate e00763_fit.py readout --arm "$ARM" "${GATE_MONTHS[@]}" --rows test --seeds 0 "${SMOKE[@]}"
    fi
    step cpu weights-log-gate e00763_fit.py weights-log --arm "$ARM" "${GATE_MONTHS[@]}" --seeds 0 1 "${SMOKE[@]}"
    step cpu known-answer e00763_fit.py known-answer --arm "$ARM" "${SMOKE[@]}"
    project $PROJECT_GATE_B
  done
  # Phase B2: the four arms on 25 folds, the hidden-power gates of Ca and Cb, the origin tests.
  for ARM in Ca Ta Cb Tb; do
    step gpu cap-origin-test e00763_fit.py cap-origin-test --arm "$ARM" "${MONTHS[@]}" "${SMOKE[@]}"
    project $PROJECT_CAPTEST_B
    fit first "${FIRST[@]}"
    if [ ${#REST[@]} -gt 0 ]; then fit rest "${REST[@]}"; fi
    step cpu weights-log e00763_fit.py weights-log --arm "$ARM" "${MONTHS[@]}" --seeds "${FIRST[@]}" "${REST[@]}" "${SMOKE[@]}"
    project $PROJECT_ARM_B
    if [ "$ARM" = Ca ]; then
      step gpu readout-variants e00763_fit.py readout-variants --arm Ca "${MONTHS[@]}" --seeds "${FIRST[@]}" "${REST[@]}" "${SMOKE[@]}"
      project $PROJECT_VARIANTS_B
    fi
    if [ "$ARM" = Ca ] || [ "$ARM" = Cb ]; then
      step gpu hidden-step2 e00763_fit.py step2 --arm "$ARM" "${HIDDEN_ARGS[@]}" "${SMOKE[@]}"
      step gpu hidden-fit e00763_fit.py fit --arm "$ARM" "${HIDDEN_ARGS[@]}" "${SMOKE[@]}"
      step gpu hidden-compare e00763_fit.py hidden-compare --arm "$ARM" "${SMOKE[@]}"
      step gpu origin-test e00763_fit.py origin-test --arm "$ARM" "${MONTHS[@]}" "${SMOKE[@]}"
      project $PROJECT_HIDDEN_B
    fi
  done
  # Phase B3: the development scorer (CPU) of RL, Ca, Ta, Cb, Tb, and Ca-cut, with the verdict
  # writer, under arm Ca0's root. It never reads a fold after 2026-06.
  ARM=Ca0
  step cpu score e00763_score.py "${SCORE_ARGS[@]}" --verdict
  if [ $DRY -eq 1 ]; then
    echo "[dry-run] projected GPU-process-hours (unconditional phase B): $projected; stop line 9.0"
  else
    echo "phase B chain finished"
  fi
  exit 0
fi

GPU_HOURS_NOTE="${GPU_HOURS_NOTE_SET:-3.9}"
# Phase A0: the shared CPU tables, and every arm's inputs.
ARM=Ca0
step cpu capacity-tables e00763_fit.py capacity-tables "${SMOKE[@]}"
for ARM in Ca0 Ca Ta; do
  step cpu prepare e00763_fit.py prepare --arm "$ARM" "${SMOKE[@]}"
  step cpu testrows e00763_fit.py testrows --arm "$ARM" "${SMOKE[@]}"
done

# Phase A1: the known-answer gate. Ca0 is Ca's code with the capacity weights pinned to zero.
ARM=Ca0
step gpu cap-origin-test-gate e00763_fit.py cap-origin-test --arm Ca0 "${GATE_MONTHS[@]}" "${SMOKE[@]}"
step gpu step2-gate e00763_fit.py step2 --arm Ca0 "${GATE_MONTHS[@]}" --seeds 0 1 "${SMOKE[@]}"
step gpu fit-gate e00763_fit.py fit --arm Ca0 "${GATE_MONTHS[@]}" --seeds 0 1 "${SMOKE[@]}"
step cpu assemble-gate e00763_fit.py assemble --arm Ca0 "${GATE_MONTHS[@]}" --seeds 0 1 "${SMOKE[@]}"
step gpu readout-gate e00763_fit.py readout --arm Ca0 "${GATE_MONTHS[@]}" --rows $ROWS --seeds 0 1 "${SMOKE[@]}"
if [ ${#SMOKE[@]} -gt 0 ]; then
  step gpu readout-test-gate e00763_fit.py readout --arm Ca0 "${GATE_MONTHS[@]}" --rows test --seeds 0 "${SMOKE[@]}"
fi
step cpu weights-log-gate e00763_fit.py weights-log --arm Ca0 "${GATE_MONTHS[@]}" --seeds 0 1 "${SMOKE[@]}"
step cpu known-answer e00763_fit.py known-answer "${SMOKE[@]}"
project $PROJECT_GATE

# Phase A2: Ca on 12 folds, its readout variants, the hidden-power gate, and the origin tests.
for ARM in Ca Ta; do
  step gpu cap-origin-test e00763_fit.py cap-origin-test --arm "$ARM" "${MONTHS[@]}" "${SMOKE[@]}"
  fit first "${FIRST[@]}"
  if [ ${#REST[@]} -gt 0 ]; then fit rest "${REST[@]}"; fi
  step cpu weights-log e00763_fit.py weights-log --arm "$ARM" "${MONTHS[@]}" --seeds "${FIRST[@]}" "${REST[@]}" "${SMOKE[@]}"
  project $PROJECT_ARM
  project $PROJECT_TESTS
  if [ "$ARM" = Ca ]; then
    step gpu readout-variants e00763_fit.py readout-variants --arm Ca "${MONTHS[@]}" --seeds "${FIRST[@]}" "${REST[@]}" "${SMOKE[@]}"
    step gpu hidden-step2 e00763_fit.py step2 --arm Ca "${HIDDEN_ARGS[@]}" "${SMOKE[@]}"
    step gpu hidden-fit e00763_fit.py fit --arm Ca "${HIDDEN_ARGS[@]}" "${SMOKE[@]}"
    step gpu hidden-compare e00763_fit.py hidden-compare --arm Ca "${SMOKE[@]}"
    step gpu origin-test e00763_fit.py origin-test --arm Ca "${MONTHS[@]}" "${SMOKE[@]}"
    project $PROJECT_VARIANTS
    project $PROJECT_HIDDEN
  fi
done

# Phase A3: the interim scorer (CPU) of RL, Ca, Ta, and Ca-cut, under arm Ca0's root.
ARM=Ca0
step cpu score e00763_score.py "${SCORE_ARGS[@]}"
if [ $DRY -eq 1 ]; then
  echo "[dry-run] projected GPU-process-hours (unconditional phase A): $projected; stop line 9.0"
else
  echo "chain finished"
fi
