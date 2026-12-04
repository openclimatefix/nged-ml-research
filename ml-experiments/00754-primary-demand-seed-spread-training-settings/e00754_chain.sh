#!/bin/bash
# usage: e00754_chain.sh ARM MONTH [STEP...]   ARM is C, CD, LQ, or PF (E00754_ARM, see e00754_common.py).
# A copy of experiment 704's chain677.sh for experiment 754's arms: experiment 677's step 5w with a
# monthly refit (span 1), steps (default all, in order) pretrain, step2, fit (train phase: held-out
# power hidden), pfit (predict phase: the month's window opened). Differences from chain677.sh:
# - every python step runs through e00754_run.py, with the arm's stage-1 settings patched in, and
#   the output root is arms/<ARM>/ of this experiment's data folder (E00754_DATA_DIR, default
#   $DATA_PATH_INTERNAL/ml-experiments/00754-*); CHAIN677 and STATS677 are both the arm's own chain
#   folder, and the B1 standardiser that pretrain writes stays there;
# - the train phase's markers are removed with the glob ${M}_d0_s*.empty (chain677.sh's s?.empty
#   matches one-digit seeds only, so seeds 10 to 19 would be skipped in the predict phase);
# - arm PF has no pretrain step: it copies arm C's seed-0 stage-1 file from experiment 704's chain
#   folder (read only) to pretrained_P2/<month>_s<k>.pt for every seed k, and the B1 standardiser;
# - every step appends one time-log line (phase,device,start_utc,end_utc,seconds,peak_rss_kb,status)
#   and refuses to start once the log's GPU lines sum to the budget (exit 8); a failed step exits
#   with code 9; E00754_REQUIRE_GATE=1 refuses to start without a passing gate.json (exit 11).
# Environment: SEEDS (default "0 1 2"), CORES (taskset list), E00754_DATA_DIR, MEMORY_MAX (default 16G).
# fit and pfit write one checks_fit.json per arm folder, so they run under a lock (one fold of an
# arm at a time) and the file is copied to checks/<month>_<step>.json after each.
D="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$D/../.." && pwd)"
D677=$(echo "$D"/../00677-*/)
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
BASE=${E00754_DATA_DIR:-$DATA_PATH_INTERNAL/ml-experiments/00754-primary-demand-seed-spread-training-settings}
case $BASE in *754*) ;; *) echo "data folder $BASE must contain 754"; exit 1 ;; esac
case $BASE in */00667-*|*/00677-*|*/00704-*) echo "data folder $BASE is under an earlier experiment"; exit 1 ;; esac
E704=$DATA_PATH_INTERNAL/ml-experiments/00704-cams-free-inference-for-the-primaries-step-5-network/arms/drop
ARM=$1; M=$2; shift 2
case $ARM in C|CD|LQ|PF) ;; *) echo "bad arm $ARM"; exit 1 ;; esac
R=$BASE/arms/$ARM
export E00754_DATA_DIR=$BASE E00754_ARM=$ARM E00677_ROOT=$R E00677_SPAN=1 E00677_MONTH=$M
export CHAIN677=$R/chains/5/$M/work STATS677=$R/chains/5/$M/work
SEEDS_LIST=${SEEDS:-0 1 2}
if [ "$ARM" = PF ]; then STEPS=${*:-step2 fit pfit}; else STEPS=${*:-pretrain step2 fit pfit}; fi
A="--months $M --seeds $SEEDS_LIST"
PY=$REPO/.venv/bin/python
TIME_LOG=$BASE/time_log.csv
BUDGET_SECONDS=$(awk 'BEGIN { printf "%d", 10.5 * 3600 }')
set -e
if [ "${E00754_REQUIRE_GATE:-0}" = 1 ]; then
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
export E00754_DATA_DIR=$BASE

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
    env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" "$D/e00754_run.py" "$script" "$@"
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
keep_checks() {  # STEP: copy checks_fit.json of this month, refusing a file that holds another month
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
pf_prelude() {  # arm PF: arm C's seed-0 stage-1 weights under every seed's name, and the standardiser
  local src=$E704/chains/5/$M/work
  # a failed gate means arm C's own seed 0 differs from experiment 704's file: re-anchor on arm C's
  if ! grep -q '"use_stored": true' "$BASE/gate.json" 2>/dev/null; then
    src=$BASE/arms/C/chains/5/$M/work
  fi
  [ -f "$src/pretrained_P2/${M}_s0.pt" ] || { echo "no stage-1 file $src/pretrained_P2/${M}_s0.pt"; exit 1; }
  mkdir -p "$CHAIN677/pretrained_P2" "$CHAIN677/stats/B1"
  for k in $SEEDS_LIST; do cp -n "$src/pretrained_P2/${M}_s0.pt" "$CHAIN677/pretrained_P2/${M}_s$k.pt"; done
  cp -n "$src/stats/B1/$M.npz" "$CHAIN677/stats/B1/$M.npz"
}
if [ "$ARM" = PF ]; then pf_prelude; fi
case " $STEPS " in
  " pretrain "*) ;;
  *) stats_check ;;  # the chain starts after pretrain: the stored standardiser must already be right
esac
do_pretrain() {
  E00677_PHASE=train run "00677-*/e00677_k1.py" k1 pretrain --step 5 $A > $R/logs/${M}_5w_pretrain.log 2>&1 || return $?
  stats_check
}
do_step2() {
  E00677_PHASE=train run "00677-*/e00677_k1.py" k1 step2 --step 5 $A > $R/logs/${M}_5w_step2.log 2>&1
}
do_fit() {
  local start; start=$(date +%s)
  exec 9>$R/.checks.lock; flock 9
  E00677_PHASE=train run "00677-*/e00677_k1.py" k1_5w fit --step 5 --synthetic 1 $A > $R/logs/${M}_5w_fit.log 2>&1 || return $?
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
  E00677_PHASE=predict run "00677-*/e00677_k1.py" k1_5w fit --step 5 --synthetic 1 $A > $R/logs/${M}_5w_pfit.log 2>&1 || return $?
  keep_checks pfit $start
  flock -u 9
}
for s in $STEPS; do
  case $s in
    pretrain) [ "$ARM" != PF ] || { echo "arm PF has no pretrain step"; exit 1; }
      step pretrain do_pretrain ;;
    step2) step step2 do_step2 ;;
    fit) step fit do_fit ;;
    pfit) step pfit do_pfit ;;
    *) echo "bad step $s"; exit 1 ;;
  esac
  echo "$ARM $M $s done $(date -u +%T)"
done
# nothing may be written under the original experiments' data folders (other sessions may also write there: a warning, not a failure)
for o in 00667 00677 00704; do
  find $DATA_PATH_INTERNAL/ml-experiments/$o-* -newer $R/logs/.start_${M}_$$ -type f 2>/dev/null | head -5 | sed "s/^/WARNING: file written under experiment $o: /"
done
