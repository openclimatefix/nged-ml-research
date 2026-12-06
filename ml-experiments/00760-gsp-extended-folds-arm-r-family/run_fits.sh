#!/bin/bash
# Experiment 760's chain, one phase per call, each step through gpu.sh. A phase refuses to start
# without the review marker that gpu.sh names for it, stops at the first step that does not exit 0,
# and passes that exit code on (3 a failed step, 4 a gate failed, 5 a missing or stale review
# marker, 6 missing inputs or control files, 75 or 76 no GPU reading or too little free GPU
# memory). Finished work is skipped when a phase is rerun. Do not merge or rebase the branch
# between phases: the markers hash every closure module and src/studies, so an update stops the
# chain with 5.
#
# usage: run_fits.sh [--dry-run] PHASE
#   D   data extension                       marker data_review
#   P1  smoke run, root .claude/scratch/e760_smoke   code_review
#   P2  arm R on the six reproduction folds, then the reproduction gate   smoke_review
#   P3  arm R on the other 19 folds and the ship fold
#   P4  arm RL on all 25 folds and the ship fold
#   P5  arm RZ on all 25 folds
#   P6  arm RG (groups gsp_d1 and gsp_d6, then the merge) on all 25 folds
#   P7  hidden-power gates and the determinism controls they ask for
#   P8  baselines, development scores, report (exit 4 if the climatology rule fires)   fixed_code_review
#   P9  figures                              results_review
#   PS  sealed block, once, after the development verdict is committed   fixed_code_review and
#       reviews/sealed_marker.json
# --dry-run prints each step and runs none.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
DRY=0
if [ "${1:-}" = "--dry-run" ]; then
  DRY=1
  shift
fi
PHASE_NAME=${1:?usage: run_fits.sh [--dry-run] PHASE}
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
# env.sh builds PYTHONPATH from $PWD, so run from the worktree root. Source it only when PYTHONPATH
# lacks this folder (gpu.sh checks the same): a second sourcing doubles PYTHONPATH past the 128 KiB
# limit on one environment string.
cd "$R" || exit 3
case ":${PYTHONPATH:-}:" in
  *":$R/ml-experiments/00760-gsp-extended-folds-arm-r-family/:"*) ;;
  *) source ml-experiments/00524*/env.sh ;;
esac
PY="$R/.venv/bin/python"
NAME=00760-gsp-extended-folds-arm-r-family
SMOKE=() M=smoke_review ROWS=test
if [ "$PHASE_NAME" = "P1" ]; then
  export E760_ROOT="$R/.claude/scratch/e760_smoke"
  SMOKE=(--smoke) M=code_review ROWS=validation
else
  unset E760_ROOT
fi
ROOT="${E760_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/$NAME}"

# Load the named month sets once, at top level, so that an empty answer stops the phase (an exit
# inside a command substitution would only end the substitution).
for set_name in gate rest folds all; do
  out=$(env E760_ROOT="$ROOT" "$PY" "$D/e00760_common.py" months "$set_name")
  if [ -z "$out" ]; then
    echo "months $set_name printed nothing; PYTHONPATH or the folder sets are wrong" >&2
    exit 3
  fi
  declare "MONTHS_$set_name=$out"
done

step() {
  if [ $DRY -eq 1 ]; then
    echo "DRY: gpu.sh $*"
    return 0
  fi
  "$D/gpu.sh" "$@"
  local code=$?
  if [ $code -ne 0 ]; then
    echo "chain stopped at phase $3 with exit code $code" >&2
    exit $code
  fi
}

# fits LABEL ARM GROUP_ARGS MONTHS...: the five stages and the prune, fold by fold, so that a
# crash costs one fold. GROUP_ARGS is "-" or "--group NAME". Arm RL has no stage-1 pre-training
# of its own: its step 2 reads arm R's.
fits() {
  local label=$1 arm=$2 group=$3
  shift 3
  local g=()
  [ "$group" != "-" ] && g=(--group "$group")
  step $M cpu "testrows-$label" e00760_fit.py testrows-link --arm "$arm" "${g[@]}" "${SMOKE[@]}"
  for m in "$@"; do
    [ "$arm" != RL ] && step $M gpu "pretrain-$label-$m" e00760_fit.py pretrain-wt --arm "$arm" "${g[@]}" --months "$m" "${SMOKE[@]}"
    step $M gpu "step2-$label-$m" e00760_fit.py step2 --arm "$arm" "${g[@]}" --months "$m" "${SMOKE[@]}"
    step $M gpu "fit-$label-$m" e00760_fit.py fit --arm "$arm" "${g[@]}" --months "$m" "${SMOKE[@]}"
    if [ "$m" != 2026-12 ]; then
      step $M cpu "assemble-$label-$m" e00760_fit.py assemble --arm "$arm" "${g[@]}" --months "$m" "${SMOKE[@]}"
    fi
    # The ship fold is read out on test rows only (no truth is read by a readout).
    local rows=$ROWS
    [ "$m" = 2026-12 ] && rows=test
    step $M gpu "readout-$label-$m" e00760_fit.py readout --arm "$arm" "${g[@]}" --months "$m" --rows $rows "${SMOKE[@]}"
    step $M cpu "prune-$label-$m" e00760_fit.py prune --arm "$arm" "${g[@]}" --months "$m" "${SMOKE[@]}"
  done
}

# hidden LABEL ARM GROUP_ARGS MONTH: the hidden-power gate of one fold, seed 0. When the gate
# reports that its difference needs the determinism control, the real chain is repeated once
# under determinism/ and the comparison runs again.
hidden() {
  local label=$1 arm=$2 group=$3 m=$4
  local g=() tag=$arm
  [ "$group" != "-" ] && g=(--group "$group") tag=${arm}_$group
  local one=(--arm "$arm" "${g[@]}" --months "$m" --seeds 0)
  [ "$arm" != RL ] && step $M gpu "hidden-pretrain-$label-$m" e00760_fit.py pretrain-wt "${one[@]}" --hidden "${SMOKE[@]}"
  step $M gpu "hidden-step2-$label-$m" e00760_fit.py step2 "${one[@]}" --hidden "${SMOKE[@]}"
  step $M gpu "hidden-fit-$label-$m" e00760_fit.py fit "${one[@]}" --hidden "${SMOKE[@]}"
  if [ ${#SMOKE[@]} -gt 0 ]; then
    # The smoke fits read out on validation rows only; the comparison needs the real network's test rows.
    step $M gpu "readout-test-$label-$m" e00760_fit.py readout "${one[@]}" --rows test "${SMOKE[@]}"
  fi
  step $M gpu "hidden-compare-$label-$m" e00760_fit.py hidden-compare "${one[@]}" "${SMOKE[@]}"
  [ $DRY -eq 1 ] && return 0
  if grep -q '"needs_determinism": true' "$ROOT/checks/hidden_gate_${tag}_$m.json" 2>/dev/null; then
    if [ "$arm" = RL ]; then
      # Arm RL's repeat reads arm R's stage 1 under arm_R/determinism; repeat it first when absent,
      # so that the repeat measures the nondeterminism of the whole chain as the hidden run does.
      if ! ls "$ROOT"/arm_R/determinism/work/*/pretrained_*/${m}_s0.pt >/dev/null 2>&1; then
        step $M gpu "repeat-pretrain-R-for-RL-$m" e00760_fit.py pretrain-wt --arm R --months "$m" --seeds 0 --repeat "${SMOKE[@]}"
      fi
    else
      step $M gpu "repeat-pretrain-$label-$m" e00760_fit.py pretrain-wt "${one[@]}" --repeat "${SMOKE[@]}"
    fi
    step $M gpu "repeat-step2-$label-$m" e00760_fit.py step2 "${one[@]}" --repeat "${SMOKE[@]}"
    step $M gpu "repeat-fit-$label-$m" e00760_fit.py fit "${one[@]}" --repeat "${SMOKE[@]}"
    step $M gpu "repeat-readout-$label-$m" e00760_fit.py readout "${one[@]}" --repeat "${SMOKE[@]}"
    step $M gpu "hidden-compare2-$label-$m" e00760_fit.py hidden-compare "${one[@]}" "${SMOKE[@]}"
  fi
}

# arm_g ARM MONTHS...: run an arm (arm RG as its two groups, then the merge) over the months.
arm_all() {
  local arm=$1
  shift
  if [ "$arm" = RG ]; then
    fits RG-d1 RG gsp_d1 "$@"
    fits RG-d6 RG gsp_d6 "$@"
    step $M cpu "merge-RG" e00760_fit.py merge --arm RG --months "$@" --rows $ROWS "${SMOKE[@]}"
  else
    fits "$arm" "$arm" - "$@"
  fi
}

echo "phase $PHASE_NAME starting: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
case $PHASE_NAME in
  D)
    for c in observed flags check-summaries summaries cams trailing rows testrows step-check hashes; do
      step data_review cpu "data-$c" e00760_data.py $c
    done ;;
  P1)
    for a in R RL RZ RG; do
      arm_all $a 2025-03
    done
    fits R-ship R - 2026-12
    hidden R R - 2025-03
    step $M cpu baselines e00760_baselines.py --rows validation --smoke
    step $M cpu score e00760_score.py --rows validation --smoke
    step $M cpu report e00760_report.py --smoke ;;
  P2)
    # shellcheck disable=SC2046
    fits R R - $MONTHS_gate
    step $M cpu gate e00760_gate.py
    step $M cpu audit e00760_gate.py --audit ;;
  P3)
    # shellcheck disable=SC2046
    fits R R - $MONTHS_rest 2026-12
    step $M cpu origin-test-R e00760_fit.py origin-test --arm R
    step $M cpu origin-test-R-ship e00760_fit.py origin-test --arm R --months 2026-12 ;;
  P4)
    # shellcheck disable=SC2046
    arm_all RL $MONTHS_all
    step $M cpu rl-against-751 e00760_gate.py --rl
    step $M cpu origin-test-RL e00760_fit.py origin-test --arm RL
    step $M cpu origin-test-RL-ship e00760_fit.py origin-test --arm RL --months 2026-12 ;;
  P5)
    # shellcheck disable=SC2046
    arm_all RZ $MONTHS_folds
    step $M cpu origin-test-RZ e00760_fit.py origin-test --arm RZ ;;
  P6)
    # shellcheck disable=SC2046
    arm_all RG $MONTHS_folds
    step $M cpu origin-test-RG-d1 e00760_fit.py origin-test --arm RG --group gsp_d1
    step $M cpu origin-test-RG-d6 e00760_fit.py origin-test --arm RG --group gsp_d6 ;;
  P7)
    for a in R RL RZ; do
      hidden $a $a - 2024-11
    done
    hidden RG-d1 RG gsp_d1 2024-11
    hidden RG-d6 RG gsp_d6 2024-11
    hidden R-ship R - 2026-12
    hidden RL-ship RL - 2026-12 ;;
  P8)
    MEM_CAP=8G step fixed_code_review cpu baselines e00760_baselines.py
    MEM_CAP=8G step fixed_code_review cpu score e00760_score.py
    MEM_CAP=8G step fixed_code_review cpu report e00760_report.py ;;
  P9)
    if [ ! -f "$D/e00760_figures.py" ]; then
      echo "e00760_figures.py does not exist yet; write it after the results review" >&2
      exit 3
    fi
    step results_review cpu figures e00760_figures.py ;;
  PS)
    step fixed_code_review cpu sealed e00760_sealed.py ;;
  *)
    echo "unknown phase $PHASE_NAME" >&2
    exit 2 ;;
esac
echo "phase $PHASE_NAME finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
