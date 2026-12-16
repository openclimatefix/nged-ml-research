#!/usr/bin/env bash
# Smoke test of experiment 818: two epochs, all farms, one development refit (2026-03-01) and one
# seed, on the real device and the real input files. It runs the fit, the choice of k, a release-style
# fit by experiment 814's driver, the scoring stages on the development refit's rows, and the bundle
# export with its reference check, every output in a scratch folder. No held-out month is read, and
# the only file written to the experiment's data folder is the GPU ledger `time_log.csv`. Run it
# only after the manager records the `code_review` and `fixed_code_review` markers.
#
#   CORES=8-13 bash ml-experiments/00818-*/e00818_smoke.sh
set -euo pipefail
: "${CORES:?set CORES to the assigned cores}"
: "${DATA_PATH_INTERNAL:?set DATA_PATH_INTERNAL}"
export NGED_S3_BUCKET_URL="${NGED_S3_BUCKET_URL:-https://example.com}"
export NGED_S3_BUCKET_ACCESS_KEY="${NGED_S3_BUCKET_ACCESS_KEY:-dummy}"
export NGED_S3_BUCKET_SECRET="${NGED_S3_BUCKET_SECRET:-dummy}"
SCRATCH="${SCRATCH:-$PWD/.claude/scratch/e00818_smoke}"
SCRATCH="$(realpath -m "$SCRATCH")"
case "$SCRATCH" in
    "$(realpath -m "$PWD/.claude/scratch")"/?*) rm -rf "$SCRATCH" ;;
    *) echo "refusing to clean $SCRATCH: it is not under .claude/scratch/" >&2; exit 1 ;;
esac
mkdir -p "$SCRATCH"
DATA="$DATA_PATH_INTERNAL/ml-experiments/00818-wind-arm-a-release-bundle-2026-12"
MARKERS="$DATA/review"
HERE_PY="$(echo "$PWD"/ml-experiments/00818-*)"
for m in code_review fixed_code_review; do
    # the marker must exist and hold the hash of every `*.py` of this folder
    .venv/bin/python - "$MARKERS/$m.json" "$HERE_PY" <<'PYEOF' || { echo "marker $m is missing or stale" >&2; exit 5; }
import hashlib, json, sys
from pathlib import Path
marker, code = Path(sys.argv[1]), Path(sys.argv[2])
if not marker.exists():
    sys.exit(1)
now = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code.glob("*.py"))}
sys.exit(0 if json.loads(marker.read_text()).get("scripts") == now else 1)
PYEOF
done
export E00818_DATA_DIR="$SCRATCH"
export E00814_DATA_DIR="$SCRATCH/release"
export OMP_NUM_THREADS=1
EXPS=ml-experiments
HERE="$(echo $EXPS/00818-*)"
export PYTHONPATH="$EXPS/00666-one-year-backtest-of-simple-wind-and-solar-networks:$EXPS/00742-solar-backtest-with-interpolated-cloudiness:$EXPS/00745-ens-interpolation-fast-path-for-shipping-models:$EXPS/00785-solar-release-refit-2026-12:$(echo $EXPS/00811-*):$(echo $EXPS/00814-*):$HERE"
RUN=(systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue taskset -c "$CORES" .venv/bin/python)
LEDGER="$DATA/time_log.csv"
[[ -f "$LEDGER" ]] || echo "job,device,start_utc,end_utc,seconds,status" > "$LEDGER"
STOP_SECONDS="${GPU_STOP_SECONDS:-10800}"
gpu_seconds() {  # the ledger's GPU seconds, failures and earlier smoke tests included
    .venv/bin/python - "$LEDGER" <<'PYEOF'
import csv, sys
total = 0.0
for row in csv.DictReader(open(sys.argv[1])):
    if row["device"] == "GPU":
        total += float(row["seconds"])
print(int(total))
PYEOF
}
gpu_guard() {  # refuse at the stop line, or when one more process would make more than 3 busy
    local sofar busy smi
    sofar=$(gpu_seconds)
    [[ "$sofar" -lt $STOP_SECONDS ]] || { echo "GPU stop line reached ($sofar s)" >&2; exit 8; }
    smi=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || {
        echo "nvidia-smi failed" >&2; exit 75; }
    busy=$(grep -c . <<<"$smi" || true)
    [[ $((busy + 1)) -le 3 ]] || { echo "GPU busy: $busy processes" >&2; exit 75; }
}
timed() {  # timed <job> <device> <command...>: runs the command and appends it to the ledger
    local job="$1" device="$2" status=0 start t0
    shift 2
    if [[ $device == GPU ]]; then gpu_guard; fi
    start=$(date -u +%FT%TZ); t0=$(date +%s)
    "$@" || status=$?
    echo "smoke_$job,$device,$start,$(date -u +%FT%TZ),$(( $(date +%s) - t0 )),$status" >> "$LEDGER"
    return "$status"
}
timed fit GPU "${RUN[@]}" "$HERE/e00818_choose_k.py" --stage fit --epochs 2 --refits 2026-03-01 --seeds 100 --budget-seconds 3600
echo '{"shift_20_minus_dev_seeds": 0.0, "smoke": true}' > "$SCRATCH/seed_shift.json"
timed choose CPU "${RUN[@]}" "$HERE/e00818_choose_k.py" --stage choose --refits 2026-03-01 --seeds 100
echo '{"k": 1.0, "smoke": true}' > "$SCRATCH/k_choice.json"
cp "$SCRATCH/k_choice.json" "$SCRATCH/k_choice_amended.json"
timed release GPU "${RUN[@]}" "$EXPS/00814-wind-network-with-missing-weather/e00814_fit.py" \
    --phase release --arm A --epochs 2 --seeds 100 --budget-seconds 3600
timed forecast CPU "${RUN[@]}" "$HERE/e00818_score.py" --stage forecast
timed report CPU "${RUN[@]}" "$HERE/e00818_score.py" --stage report
timed export CPU "${RUN[@]}" "$HERE/e00818_export_bundle.py"
echo "smoke test finished; scratch outputs are in $SCRATCH"
