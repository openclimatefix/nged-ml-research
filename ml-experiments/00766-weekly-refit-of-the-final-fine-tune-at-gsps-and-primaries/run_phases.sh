#!/bin/bash
# Experiment 766's chain, one phase per call, each step through gpu.sh. A phase refuses to start
# without the review marker that gpu.sh names for it, stops at the first step that does not exit 0,
# and passes that exit code on (3 a failed step, 4 a gate failed, 5 a missing or stale review
# marker, 6 missing control files, 7 a dependency not at its pin, 75 or 76 no GPU reading or too
# little free GPU memory). A step whose output files exist is skipped by the script it runs, so a
# rerun resumes. Do not merge or rebase the branch between phases: the markers hash every script, so
# a change stops the chain with 5. A phase also accepts any marker later in the chain than the one
# it names (code, smoke, gate, primary, fixed_code, results).
#
# usage: run_phases.sh [--dry-run] PHASE
#   P0  import checks (CPU)                                       code_review
#   P1  smoke run, root .claude/scratch/e766_smoke                 code_review
#   P2g reproduction gates L5 at both networks, then compare       smoke_review
#   P2  control13 read-outs of the stored Primary day-0 networks   smoke_review (every development refit)
#   P3g hidden-power gates L4 at both networks, then compare       smoke_review
#   P4  grid supply points: arm W fits, read-outs, assembly        gate_review
#   P5  grid supply points: arm P                                  gate_review
#   P6  Primaries: arm W                                           primary_review
#   P7  Primaries: arm P                                           primary_review
#   P8  scans (L1 to L3) and development scores, report            fixed_code_review
#   P9  figures                                                    results_review
#   PSF the sealed block's fits, read-outs, assembly, origin tests, and scans   fixed_code_review
#   PS  the sealed block's scores, once, after the development verdict is committed  fixed_code_review
# --dry-run prints each step and runs none.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
R=$(cd "$D/../.." && pwd)
DRY=0
if [ "${1:-}" = "--dry-run" ]; then
  DRY=1
  shift
fi
PHASE_NAME=${1:?usage: run_phases.sh [--dry-run] PHASE}
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
cd "$R" || exit 3
PY="$R/.venv/bin/python"
NAME=00766-weekly-refit-of-the-final-fine-tune-at-gsps-and-primaries
SMOKE=()
if [ "$PHASE_NAME" = "P1" ]; then
  export E766_ROOT="$R/.claude/scratch/e766_smoke"
  SMOKE=(--smoke)
elif [ "$PHASE_NAME" = "P0" ]; then
  export E766_ROOT="$R/.claude/scratch/e766_import"
else
  unset E766_ROOT
fi
ROOT="${E766_ROOT:-$DATA_PATH_INTERNAL/ml-experiments/$NAME}"
PYPATH=$(env E766_ROOT="$ROOT" "$PY" "$D/e00766_common.py" pythonpath) || exit 3
export PYTHONPATH="$PYPATH:${PYTHONPATH:-}"
load() {  # load the named month or refit set once, so that an empty answer stops the phase
  local out
  out=$(env E766_ROOT="$ROOT" "$PY" "$D/e00766_common.py" "$1" "$2")
  if [ -z "$out" ]; then
    echo "$1 $2 printed nothing; PYTHONPATH or the sets are wrong" >&2
    exit 3
  fi
  echo "$out"
}
GSP_L5=$(load months l5)
GSP_DEV=$(load months dev)
GSP_SMOKE=$(load months smoke)
PRI_DEV=$(load refits dev)
PRI_SMOKE=$(load refits smoke)
PRI_L5_REFIT=2026-04

run() {  # run MARKER DEVICE PHASE SCRIPT [args]: one step; stop the phase at the first failure
  if [ "$DRY" = 1 ]; then
    echo "gpu.sh $*"
    return 0
  fi
  "$D/gpu.sh" "$@"
  local code=$?
  if [ "$code" -ne 0 ]; then
    echo "step $3 failed with exit code $code" >&2
    exit "$code"
  fi
}
gsp() { run "$1" "$2" "$3" e00766_gsp.py "${@:4}" "${SMOKE[@]}"; }
pri() { run "$1" "$2" "$3" e00766_primary.py "${@:4}" "${SMOKE[@]}"; }

case $PHASE_NAME in
  P0)
    gsp code_review cpu import_check_gsp import-check --months $GSP_SMOKE --seeds 0
    pri code_review cpu import_check_primary import-check --refit $PRI_SMOKE --seeds 0 ;;
  P1)
    gsp code_review gpu smoke_gsp_fit_W fit --arm W --months $GSP_SMOKE --rows validation
    gsp code_review gpu smoke_gsp_read_W readout --arm W --months $GSP_SMOKE --rows validation
    gsp code_review cpu smoke_gsp_assemble assemble --arm W --months $GSP_SMOKE --rows validation
    gsp code_review cpu smoke_gsp_origin origin-test --arm W --months $GSP_SMOKE
    gsp code_review gpu smoke_gsp_fit_P fit --arm P --months $GSP_SMOKE --rows validation  # one cut-off, day 7
    pri code_review gpu smoke_primary_control13 control13 --refit $PRI_SMOKE
    pri code_review gpu smoke_primary_fit_W fit --arm W --refit $PRI_SMOKE --seeds 0
    pri code_review gpu smoke_primary_read_W readout --arm W --refit $PRI_SMOKE --seeds 0
    pri code_review gpu smoke_primary_fit_P fit --arm P --refit $PRI_SMOKE --seeds 0
    run code_review cpu smoke_unchanged_gsp e00766_unchanged.py gsp "${GSP_SMOKE%% *}"
    run code_review cpu smoke_unchanged_primary e00766_unchanged.py primary "$PRI_SMOKE" ;;
  P2)
    for m in $PRI_DEV; do
      pri smoke_review gpu "primary_control13_$m" control13 --refit "$m"
    done ;;
  P2g)
    for m in $GSP_L5; do
      gsp smoke_review gpu "l5_gsp_fit_$m" gate-fit --gate l5 --months "$m"
      gsp smoke_review gpu "l5_gsp_read_$m" gate-readout --gate l5 --months "$m"
    done
    run smoke_review cpu l5_gsp_compare e00766_gate.py l5-gsp
    pri smoke_review gpu l5_primary_control13 control13 --refit "$PRI_L5_REFIT"
    pri smoke_review gpu l5_primary_fit gate-fit --gate l5
    pri smoke_review gpu l5_primary_read gate-readout --gate l5
    run smoke_review cpu l5_primary_compare e00766_gate.py l5-primary ;;
  P3g)
    for g in l4_real l4_hidden l4_repeat; do
      gsp smoke_review gpu "l4_gsp_fit_$g" gate-fit --gate "$g"
      gsp smoke_review gpu "l4_gsp_read_$g" gate-readout --gate "$g"
      pri smoke_review gpu "l4_primary_fit_$g" gate-fit --gate "$g"
      pri smoke_review gpu "l4_primary_read_$g" gate-readout --gate "$g"
    done
    run smoke_review cpu l4_gsp_compare e00766_gate.py l4-gsp
    run smoke_review cpu l4_primary_compare e00766_gate.py l4-primary ;;
  P4|P5)
    arm=W
    [ "$PHASE_NAME" = P5 ] && arm=P
    for m in $GSP_DEV; do
      gsp gate_review gpu "gsp_fit_${arm}_$m" fit --arm $arm --months "$m"
      gsp gate_review gpu "gsp_read_${arm}_$m" readout --arm $arm --months "$m"
      gsp gate_review cpu "gsp_assemble_${arm}_$m" assemble --arm $arm --months "$m"
      [ "$arm" = W ] && gsp gate_review cpu "gsp_origin_$m" origin-test --arm W --months "$m"
    done ;;
  P6|P7)
    arm=W
    [ "$PHASE_NAME" = P7 ] && arm=P
    for m in $PRI_DEV; do
      pri primary_review gpu "primary_fit_${arm}_$m" fit --arm $arm --refit "$m"
      pri primary_review gpu "primary_read_${arm}_$m" readout --arm $arm --refit "$m"
      pri primary_review cpu "primary_origin_${arm}_$m" origin-test --arm $arm --refit "$m"
    done ;;
  P8)
    for arm in W P; do
      run fixed_code_review cpu "scan_gsp_$arm" e00766_gate.py scan-gsp --arm $arm
      run fixed_code_review cpu "scan_primary_$arm" e00766_gate.py scan-primary --arm $arm
    done
    run fixed_code_review cpu score_gsp e00766_score.py gsp
    run fixed_code_review cpu score_primary e00766_score.py primary
    run fixed_code_review cpu report e00766_report.py ;;
  P9)
    run results_review cpu figures e00766_figures.py ;;
  PSF)
    if [ ! -f "$ROOT/scores/dev/verdict.json" ] && [ "$DRY" = 0 ]; then
      echo "the development verdict $ROOT/scores/dev/verdict.json is missing; PSF waits for it" >&2
      exit 6
    fi
    for m in $(load months sealed); do
      gsp fixed_code_review gpu "gsp_fit_W_$m" fit --arm W --months "$m"
      gsp fixed_code_review gpu "gsp_read_W_$m" readout --arm W --months "$m"
      gsp fixed_code_review cpu "gsp_assemble_W_$m" assemble --arm W --months "$m"
      gsp fixed_code_review cpu "gsp_origin_$m" origin-test --arm W --months "$m"
    done
    for m in $(load refits sealed); do
      pri fixed_code_review gpu "primary_control13_$m" control13 --refit "$m"
      pri fixed_code_review gpu "primary_fit_W_$m" fit --arm W --refit "$m"
      pri fixed_code_review gpu "primary_read_W_$m" readout --arm W --refit "$m"
      pri fixed_code_review cpu "primary_origin_W_$m" origin-test --arm W --refit "$m"
    done
    run fixed_code_review cpu scan_gsp_sealed e00766_gate.py scan-gsp --arm W --sealed
    run fixed_code_review cpu scan_primary_sealed e00766_gate.py scan-primary --arm W --sealed ;;
  PS)
    run fixed_code_review cpu sealed e00766_sealed.py ;;
  *)
    echo "unknown phase $PHASE_NAME" >&2
    exit 3 ;;
esac
exit 0
