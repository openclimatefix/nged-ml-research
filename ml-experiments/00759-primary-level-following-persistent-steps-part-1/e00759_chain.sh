#!/bin/bash
# usage: e00759_chain.sh ARM MONTH [STEP...]   ARM is P0, P1, P1P, P1L, or P2 (E00759_ARM, see e00759_common.py).
# A copy of experiment 754's e00754_chain.sh for experiment 759's arms: experiment 677's step 5w with a
# monthly refit (span 1). Steps, in the order given (default below):
#   pretrain  stage 1 (train phase; only P0 at a refit that experiment 754 did not fit)
#   step2     stage 2 (train phase: held-out power hidden)
#   fit       stage 3 (train phase)
#   pfit      stage 3's forecast (predict phase: the month's window opened)
#   bankt     experiment 677's held-out (temporary) bank on the arm's saved models (predict phase)
#   bankp     the persistent-step bank on the arm's saved models (predict phase)
# Differences from e00754_chain.sh:
# - the stage-1 states of seeds $SEEDS and the B1 statistics are copied (cp -n) before every step that is
#   not pretrain, from experiment 754's arm C (the reused refits and 2026-08) or from this experiment's
#   P0 (every other refit); every copy is logged with its SHA-256 in $BASE/inputs_manifest.csv, and a
#   missing source file ends the chain;
# - the sealed refits (2026-07 to 2026-10) refuse to start without an acceptable sealed marker (exit 12);
# - every step appends one time-log line (phase,device,start_utc,end_utc,seconds,peak_rss_kb,status)
#   and refuses to start once the log's GPU lines sum to the budget (exit 8); a failed step exits with
#   code 9; E00759_REQUIRE_GATE=1 refuses to start without a passing gate.json (exit 11).
# Environment: SEEDS (default "0 1 2"), CORES (taskset list), E00759_DATA_DIR, MEMORY_MAX (default 16G),
# PASSES (bankp passes, default "0 1 2 3 4 5").
# fit and pfit write one checks_fit.json per arm folder, so they run under a lock (one fold of an arm at a
# time) and the file is copied to checks/<month>_<step>.json after each.
D="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$D/../.." && pwd)"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
BASE=${E00759_DATA_DIR:-$DATA_PATH_INTERNAL/ml-experiments/00759-primary-level-following-persistent-steps-part-1}
case $BASE in *759*) ;; *) echo "data folder $BASE must contain 759"; exit 1 ;; esac
case $BASE in */00667-*|*/00677-*|*/00704-*|*/00754-*) echo "data folder $BASE is under an earlier experiment"; exit 1 ;; esac
D754=$DATA_PATH_INTERNAL/ml-experiments/00754-primary-demand-seed-spread-training-settings/arms/C
ARM=$1; M=$2; shift 2
case $ARM in P0|P1|P1P|P1L|P2) ;; *) echo "bad arm $ARM"; exit 1 ;; esac
R=$BASE/arms/$ARM
export E00759_DATA_DIR=$BASE E00759_ARM=$ARM E00677_ROOT=$R E00677_SPAN=1 E00677_MONTH=$M
export CHAIN677=$R/chains/5/$M/work STATS677=$R/chains/5/$M/work
SEEDS_LIST=${SEEDS:-0 1 2}
PASSES_LIST=${PASSES:-0 1 2 3 4 5}
# the stage-1 source of this refit: experiment 754's arm C where it holds the refit, this experiment's P0 otherwise
case $M in
  2025-11|2026-02|2026-04|2026-06|2026-08) SRC=$D754/chains/5/$M/work; OWN_STAGE1=0 ;;
  *) SRC=$BASE/arms/P0/chains/5/$M/work; OWN_STAGE1=1 ;;
esac
if [ "$ARM" = P0 ] && [ "$OWN_STAGE1" = 1 ]; then DEFAULT_STEPS="pretrain step2 fit pfit"; else DEFAULT_STEPS="step2 fit pfit"; fi
STEPS=${*:-$DEFAULT_STEPS}
A="--months $M --seeds $SEEDS_LIST"
PY=$REPO/.venv/bin/python
TIME_LOG=$BASE/time_log.csv
BUDGET_SECONDS=$(awk 'BEGIN { printf "%d", 9.0 * 3600 }')
set -e
if [ "${E00759_REQUIRE_GATE:-0}" = 1 ]; then
  if ! grep -q '"passed": true' "$BASE/gate.json" 2>/dev/null; then
    echo "$BASE/gate.json is missing or failed"; exit 11
  fi
fi

mkdir -p $R/logs $CHAIN677 $R/checks
cd "$REPO"
# Only the experiment folders this experiment imports (pythonpath_folders.txt): every folder of the
# repository together make PYTHONPATH about 115 kB, too long for the child processes to start.
PYTHONPATH="$(sed "s|^|$PWD/ml-experiments/|; s|\$|/:|" "$D/pythonpath_folders.txt" | tr -d '\n')${PYTHONPATH:-}"
export PYTHONPATH

case $M in  # the sealed refits need the committed development verdict
  2026-07|2026-08|2026-09|2026-10)
    "$PY" -c "import e00759_common as c; c.require_sealed_marker()" || exit 12 ;;
esac

log_line() {  # PHASE START END PEAK STATUS: one time-log line (GPU device), under a lock
  local seconds=$(( $(date -d "$3" +%s) - $(date -d "$2" +%s) ))
  mkdir -p "$BASE"
  (
    flock 8
    [ -s "$TIME_LOG" ] || echo "phase,device,start_utc,end_utc,seconds,peak_rss_kb,status" >> "$TIME_LOG"
    echo "$1,GPU,$2,$3,$seconds,$4,$5" >> "$TIME_LOG"
  ) 8>"$TIME_LOG.lock"
}
gpu_seconds() {  # the sum of the time log's GPU lines
  [ -f "$TIME_LOG" ] || { echo 0; return; }
  awk -F, '$2 == "GPU" { s += $5 } END { printf "%d", s }' "$TIME_LOG"
}
run() {  # run SCRIPT [args]: one GPU process in its own memory-capped scope; sets PEAK_KB
  local script=$1; shift
  local peak; peak=$(mktemp)
  local pin=()
  if [ -n "${CORES:-}" ]; then pin=(taskset -c "$CORES"); fi
  set +e
  systemd-run --user --scope -q -p MemoryMax="${MEMORY_MAX:-16G}" -p MemorySwapMax=0 -p OOMPolicy=continue \
    "${pin[@]}" /usr/bin/time -f %M -o "$peak" \
    env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" "$D/e00759_run.py" "$script" "$@"
  local status=$?
  set -e
  PEAK_KB=$(tail -n 1 "$peak" 2>/dev/null || echo "")
  rm -f "$peak"
  return $status
}
step() {  # step NAME CMD...: budget check, run, time-log line, exit 9 on failure
  local name=$1; shift
  if [ "$(gpu_seconds)" -ge "$BUDGET_SECONDS" ]; then
    echo "GPU budget reached: $(gpu_seconds) s logged"; exit 8
  fi
  local start; start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  local status=0
  "$@" || status=$?
  local end; end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  if [ "$status" -ne 0 ]; then
    log_line "chain_${ARM}_${M}_$name" "$start" "$end" "${PEAK_KB:-}" failed
    echo "step $name failed with status $status"; exit 9
  fi
  log_line "chain_${ARM}_${M}_$name" "$start" "$end" "${PEAK_KB:-}" ok
}
keep_checks() {  # STEP START: copy checks_fit.json of this month, refusing a file that holds another month
  local src=$R/arms/k1_5w_sp1/checks_fit.json
  [ -f "$src" ] && [ "$(stat -c %Y "$src")" -ge "$2" ] || { echo "no fresh $src"; exit 1; }
  "$PY" -I - "$src" "$M" <<'PYEOF'
import json
import sys

months = set(json.load(open(sys.argv[1])).get("months", {}))
if months != {sys.argv[2]}:
    sys.exit(f"{sys.argv[1]} holds months {sorted(months)}, not {sys.argv[2]}: another fold wrote it")
PYEOF
  [ $? -eq 0 ] || { echo "months check of $src failed"; exit 1; }
  cp "$src" "$R/checks/${M}_$1.json" || { echo "cannot copy $src"; exit 1; }
}
touch $R/logs/.start_${M}_$$
checks() {  # the checks of experiment 704's e00704_checks.py; any failure ends the chain
  "$PY" "$D/../00704-cams-free-inference-for-the-primaries-step-5-network/e00704_checks.py" "$@"
}
stats_check() { E00704_ARM=drop checks stats drop $CHAIN677/stats/B1/$M.npz; }
manifest_line() {  # ARM,REFIT,SEED,FILE,SHA256 of a copied input
  local sha; sha=$(sha256sum "$1" | cut -d' ' -f1)
  (
    flock 7
    [ -s "$BASE/inputs_manifest.csv" ] || echo "arm,refit,seed,file,sha256" >> "$BASE/inputs_manifest.csv"
    echo "$ARM,$M,$2,$1,$sha" >> "$BASE/inputs_manifest.csv"
  ) 7>"$BASE/inputs_manifest.csv.lock"
}
prelude() {  # the stage-1 states of the seeds and the B1 statistics, copied from $SRC
  mkdir -p "$CHAIN677/pretrained_P2" "$CHAIN677/stats/B1"
  local k f
  for k in $SEEDS_LIST; do
    f=$SRC/pretrained_P2/${M}_s$k.pt
    [ -f "$f" ] || { echo "no stage-1 file $f"; exit 1; }
    cp -n "$f" "$CHAIN677/pretrained_P2/${M}_s$k.pt"
    manifest_line "$f" "$k"
  done
  f=$SRC/stats/B1/$M.npz
  [ -f "$f" ] || { echo "no B1 statistics $f"; exit 1; }
  cp -n "$f" "$CHAIN677/stats/B1/$M.npz"
  manifest_line "$f" stats
}
case " $STEPS " in
  *" pretrain "*) ;;
  *) if [ "$ARM" != P0 ] || [ "$OWN_STAGE1" = 0 ]; then prelude; fi
     stats_check ;;  # the chain starts after pretrain: the stored standardiser must already be right
esac
do_pretrain() {
  E00677_PHASE=train run "00759-*/e00759_k1.py" k1 pretrain --step 5 $A > $R/logs/${M}_5w_pretrain.log 2>&1 || return $?
  stats_check
}
do_step2() {
  E00677_PHASE=train run "00759-*/e00759_k1.py" k1 step2 --step 5 $A > $R/logs/${M}_5w_step2.log 2>&1
}
do_fit() {
  local start; start=$(date +%s)
  exec 9>$R/.checks.lock; flock 9
  E00677_PHASE=train run "00759-*/e00759_k1.py" k1_5w fit --step 5 --synthetic 1 $A > $R/logs/${M}_5w_fit.log 2>&1 || return $?
  keep_checks fit $start
  mkdir -p $R/checks/logs  # the fit's own logs (epochs); the pfit that follows overwrites them
  for f in $R/arms/k1_5w_sp1/work/logs/P5/${M}_d0_s*.json; do
    if grep -q '"epochs"' "$f"; then cp "$f" $R/checks/logs/ || return 1; fi
  done
  flock -u 9
}
do_pfit() {
  local start; start=$(date +%s)
  exec 9>$R/.checks.lock; flock 9
  rm -f $R/arms/k1_5w_sp1/work/fits/P5/${M}_d0_s*.empty  # the train phase's markers; fit_arm would skip on them (s*, not s?: seeds 10 to 19)
  E00677_PHASE=predict run "00759-*/e00759_k1.py" k1_5w fit --step 5 --synthetic 1 $A > $R/logs/${M}_5w_pfit.log 2>&1 || return $?
  keep_checks pfit $start
  flock -u 9
}
models_dir() {  # the saved stage-3 models of the arm at this refit (experiment 754's for P0 when the gate used its files)
  if [ "$ARM" = P0 ] && [ "$OWN_STAGE1" = 0 ] && grep -q '"use_stored": true' "$BASE/gate.json" 2>/dev/null; then
    echo "$D754/arms/k1_5w_sp1/work/models/P5"
  else
    echo "$R/arms/k1_5w_sp1/work/models/P5"
  fi
}
do_bankt() {  # experiment 677's held-out bank, through e00759_run.py so that E00704_ARM=drop holds
  E00677_ROOT=$BASE/banks/temporary/$ARM E00677_PHASE=predict MEMORY_MAX=${BANK_MEMORY_MAX:-20G} \
    run "00677-*/e00677_cand.py" P0+D50 bank --models-from "$(models_dir)" --work-suffix "_${M}_${ARM}_sp1" \
    --synthetic 1 --months $M --seeds $SEEDS_LIST > $BASE/banks/temporary/logs_${ARM}_${M}_bankt.log 2>&1
}
do_bankp() {  # the persistent-step bank on this arm's models
  E00677_PHASE=predict run "00759-*/e00759_k1.py" k1_5w bankp --step 5 --synthetic 1 $A --passes $PASSES_LIST \
    > $R/logs/${M}_5w_bankp.log 2>&1
}
mkdir -p "$BASE/banks/temporary" "$BASE/banks/persistent/$ARM"
for s in $STEPS; do
  case $s in
    pretrain) [ "$ARM" = P0 ] && [ "$OWN_STAGE1" = 1 ] || { echo "only P0 at a refit that experiment 754 did not fit has a pretrain step"; exit 1; }
      step pretrain do_pretrain ;;
    step2) step step2 do_step2 ;;
    fit) step fit do_fit ;;
    pfit) step pfit do_pfit ;;
    bankt) step bankt do_bankt ;;
    bankp) step bankp do_bankp ;;
    *) echo "bad step $s"; exit 1 ;;
  esac
  echo "$ARM $M $s done $(date -u +%T)"
done
# nothing may be written under the original experiments' data folders (other sessions may also write there: a warning, not a failure)
for o in 00667 00677 00704 00754; do
  find $DATA_PATH_INTERNAL/ml-experiments/$o-* -newer $R/logs/.start_${M}_$$ -type f 2>/dev/null | head -5 | sed "s/^/WARNING: file written under experiment $o: /"
done
