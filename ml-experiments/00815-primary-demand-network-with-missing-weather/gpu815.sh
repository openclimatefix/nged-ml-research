#!/bin/bash
# Experiment 815's launcher for one GPU process of one chain step (copy of experiment 786's gpu786.sh
# with the controls of the worker rules added).
# usage: gpu815.sh SCRIPT [args]; SCRIPT is relative to the folder of experiment 677, so
# `../00815-*/e00815_run.py`.
# Controls, in order:
# - cores: pinned to cores 20-25 (the slot of experiment 815); any other CORES value exits 3;
# - scratch runs: E00815_ARMS_DIR must name a folder under `scratch_smoke/`; E00815_SMOKE_EPOCHS is
#   refused outside such a folder (exit 3);
# - review markers: a real run (no E00815_ARMS_DIR) needs review/code_review.json,
#   review/fixed_code_review.json, and review/smoke_review.json in the data folder, each holding the
#   sha256 of every .py file of this folder, else exit 5;
# - GPU guard: exit 75 when 3 or more compute processes use the GPU or 2 of this experiment's
#   processes run; exit 76 when under 8000 MiB are free;
# - compute ledger: logs/gpu_ledger.tsv holds one line per step (start and end seconds since the
#   epoch); the launcher warns from 8 GPU-process-hours and exits 8 from 10.
# One OMP and BLAS thread, memory cap MEM_CAP (default 14G), no swap.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
D677="$(cd "$D"/../00677-* && pwd)"
R=$(cd "$D/../.." && pwd)
cd "$R" || exit 3
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL to the private data folder}"
export DATA_PATH_INTERNAL
BASE=$DATA_PATH_INTERNAL/ml-experiments/00815-primary-demand-network-with-missing-weather
CORES="${CORES:-20-25}"
[ "$CORES" = "20-25" ] || { echo "gpu815.sh: experiment 815 owns cores 20-25 only" >&2; exit 3; }
SCRATCH=0
if [ -n "${E00815_ARMS_DIR:-}" ]; then
  case "$E00815_ARMS_DIR" in */scratch_smoke/*) SCRATCH=1 ;; *) echo "gpu815.sh: E00815_ARMS_DIR must lie under scratch_smoke/" >&2; exit 3 ;; esac
fi
if [ -n "${E00815_SMOKE_EPOCHS:-}" ] && [ "$SCRATCH" = 0 ]; then
  echo "gpu815.sh: E00815_SMOKE_EPOCHS is set outside a scratch folder" >&2; exit 3
fi
PY=$R/.venv/bin/python
if [ "$SCRATCH" = 0 ]; then
  for m in code_review fixed_code_review smoke_review; do
    "$PY" -I - "$BASE/review/$m.json" "$D" <<'PYEOF' || { echo "gpu815.sh: review marker $m is missing or stale" >&2; exit 5; }
import hashlib, json, sys
from pathlib import Path
marker, code = Path(sys.argv[1]), Path(sys.argv[2])
if not marker.exists():
    sys.exit(1)
now = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code.glob("*.py"))}
sys.exit(0 if json.loads(marker.read_text()).get("scripts") == now else 1)
PYEOF
  done
fi
mkdir -p "$BASE/logs"
exec 9>"$BASE/logs/gpu.lock"
flock 9  # one launcher at a time checks the guard and starts its job; released 20 s after the start
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
ours=$(pgrep -fc "^/[^ ]*/[.]venv/bin/python [^ ]*e00815_run[.]py" || true)
if [ "$busy" -ge 3 ] || [ "$ours" -ge 2 ]; then
  echo "gpu815.sh: GPU busy ($busy compute processes, $ours of ours); step not started" >&2; exit 75
fi
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
[ "${free:-0}" -ge 8000 ] || { echo "gpu815.sh: GPU has ${free:-0} MiB free; step not started" >&2; exit 76; }
LEDGER=$BASE/logs/gpu_ledger.tsv
spent=$(awk -F'\t' '{s += $2 - $1} END {printf "%.3f", s / 3600}' "$LEDGER" 2>/dev/null || echo 0)
spent=${spent:-0}
if awk "BEGIN {exit !($spent >= 10)}"; then echo "gpu815.sh: ledger holds $spent GPU-process-hours, the stop line is 10" >&2; exit 8; fi
if awk "BEGIN {exit !($spent >= 8)}"; then echo "gpu815.sh: WARNING ledger holds $spent GPU-process-hours (warn at 8, stop at 10)" >&2; fi
start_s=$(date -u +%s)
source ml-experiments/00524*/env.sh
systemd-run --user --scope -q -p MemoryMax="${MEM_CAP:-14G}" -p MemorySwapMax=0 -p OOMPolicy=continue \
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 PYTHONPATH="$PYTHONPATH" \
  DATA_PATH_INTERNAL=$DATA_PATH_INTERNAL NGED_S3_BUCKET_URL=x NGED_S3_BUCKET_ACCESS_KEY=x NGED_S3_BUCKET_SECRET=x \
  taskset -c "$CORES" "$PY" "$D677/$1" "${@:2}" &
job=$!
sleep 20
flock -u 9
wait $job
code=$?
printf '%s\t%s\t%s\t%s\n' "$start_s" "$(date -u +%s)" "$SCRATCH" "$code" >> "$LEDGER"
exit $code
