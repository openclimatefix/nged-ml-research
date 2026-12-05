#!/usr/bin/env bash
# Run Test 2: extract SARAH-3 at Test 2's points once, then score the 121 weekly ENS 00Z runs.
#
#   ml-experiments/00744-*/e00744_launch_test2.sh [extra arguments for e00744_test2.py]
#
# The runs are every Tuesday from 2024-04-02 to 2026-07-21, the size "Sizing Test 2 from the smoke
# test" in the plan fixes: 121 runs, whose valid times reach 2026-08-05. SARAH-3 is extracted at
# every point over 2024-04-01 to 2026-08-06 into the experiment's data folder (or the file that
# E00744_TEST2_SARAH names), and the extraction is skipped when that file exists. Test 2 skips a run
# whose tables carry the current code stamp, so the launcher can be rerun after a crash; it exits 3
# if any run failed.
#
# For a smoke test, E00744_TEST2_RUNS (space-separated dates) replaces the 121 runs,
# E00744_TEST2_SITES (space-separated labels) limits the points, and --smoke is passed through:
#   E00744_TEST2_RUNS="2024-04-02 2025-06-17" E00744_TEST2_SITES="A W1 D1" \
#       E00744_TEST2_SARAH=.claude/scratch/e00744_smoke/truth/sarah_test2.parquet \
#       ml-experiments/00744-*/e00744_launch_test2.sh --smoke
#
# DATA_PATH_INTERNAL and the three NGED_S3_* variables must be exported first, as CLAUDE.md says.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"
cap="${E00744_TEST2_CAP:-8G}"
slug="00744-ens-half-hourly-interpolation-against-observed-weather"
sarah="${E00744_TEST2_SARAH:-$DATA_PATH_INTERNAL/ml-experiments/$slug/truth/sarah_test2.parquet}"

if [[ -n "${E00744_TEST2_RUNS:-}" ]]; then
    read -r -a runs <<<"$E00744_TEST2_RUNS"
else
    runs=()
    day="2024-04-02"
    while [[ "$day" < "2026-07-22" ]]; do
        runs+=("$day")
        day="$(date -u -d "$day + 7 days" +%F)"
    done
    if [[ "${#runs[@]}" -ne 121 ]]; then
        echo "expected 121 weekly runs, made ${#runs[@]}"
        exit 3
    fi
fi
sites=()
if [[ -n "${E00744_TEST2_SITES:-}" ]]; then
    read -r -a labels <<<"$E00744_TEST2_SITES"
    sites=(--sites "${labels[@]}")
fi

if [[ ! -f "$sarah" ]]; then
    mkdir -p "$(dirname "$sarah")"
    echo "$(date -u +%FT%TZ) extract SARAH-3 to $sarah"
    "$here/e00744_run.sh" "$cap" e00744_truth.py --first 2024-04-01 --last 2026-08-06 \
        --out "$sarah" "${sites[@]}"
fi
echo "$(date -u +%FT%TZ) start Test 2: ${#runs[@]} runs"
"$here/e00744_run.sh" "$cap" e00744_test2.py --runs "${runs[@]}" --sarah "$sarah" \
    "${sites[@]}" "$@"
echo "$(date -u +%FT%TZ) done Test 2"
