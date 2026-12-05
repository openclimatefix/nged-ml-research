#!/usr/bin/env bash
# Run Test 1 for every truth and group, one job at a time, each through e00744_run.sh.
#
#   ml-experiments/00744-*/e00744_launch_test1.sh [extra arguments for e00744_test1.py, e.g. --smoke]
#
# Each job scores its truth's whole span on disk, which e00744_test1.py takes from
# e00744_truth.TRUTH_SPANS when --first and --last are not given (MIDAS Open from 2017-01-01,
# SARAH-3 from 2021-01-01, CAMS and ERA5 from 2019-09-01, every truth to 2026-06-30 or the end of
# its files). A job whose part files carry the current code stamp skips those series, so the
# launcher can be rerun after a crash. A job that fails is logged and the launcher moves on; the
# launcher exits 3 if any job failed.
#
# The 15-minute CAMS job runs only with E00744_CAMS15=1, as its own job after the others, over
# 2019-09-01 to 2026-06-30 (--first 2019-09-01; TRUTH_SPANS keeps the first download's span). The
# launcher refuses that job while e00744_fetch_cams15.py is running, and unless the file's
# validation record is newer than the file and starts at 2019-09-01:
#   E00744_CAMS15=1 ml-experiments/00744-*/e00744_launch_test1.sh
# runs every job, and every job but cams15 then skips its series on their current stamps.
#
# DATA_PATH_INTERNAL and the three NGED_S3_* variables must be exported first, as CLAUDE.md says.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${DATA_PATH_INTERNAL:?export DATA_PATH_INTERNAL first}"
cap="${E00744_TEST1_CAP:-8G}"
cams15="$DATA_PATH_INTERNAL/studies/weather/CAMS/fifteen_minute/cams_fifteen_minute.parquet"

jobs=(
    "cams shortwave"
    "sarah shortwave"
    "midas_radiation shortwave"
    "era5 shortwave"
    "era5 longwave"
    "era5 precipitation"
    "era5 temperature"
    "era5 dew_point"
    "era5 wind_10m"
    "era5 wind_100m"
    "era5 surface_pressure"
    "midas temperature"
    "midas dew_point"
    "midas wind_10m"
)
cams15_first="2019-09-01"
if [[ "${E00744_CAMS15:-0}" == "1" ]]; then
    validation="$(dirname "$cams15")/validation.json"
    if [[ ! -f "$cams15" ]]; then
        echo "no 15-minute CAMS file at the expected path: cannot run the cams15 job"
        exit 3
    fi
    if pgrep -f "python.* e00744_fetch_cams15.py" >/dev/null; then
        echo "e00744_fetch_cams15.py is still running: the cams15 job waits for the fetch"
        exit 3
    fi
    if [[ ! "$validation" -nt "$cams15" ]] \
        || ! grep -q "\"first_time_utc\": \"${cams15_first} 00:15" "$validation"; then
        echo "the 15-minute CAMS file has no validation from ${cams15_first}: run the validator"
        exit 3
    fi
    jobs+=("cams15 shortwave")
fi

failed=0
for job in "${jobs[@]}"; do
    read -r truth group <<<"$job"
    echo "$(date -u +%FT%TZ) start ${truth} ${group}"
    span=()
    if [[ "$truth" == "cams15" ]]; then
        span=(--first "$cams15_first")
    fi
    if "$here/e00744_run.sh" "$cap" e00744_test1.py --truth "$truth" --group "$group" \
        "${span[@]}" "$@"; then
        echo "$(date -u +%FT%TZ) done ${truth} ${group}"
    else
        echo "$(date -u +%FT%TZ) FAILED ${truth} ${group} (exit $?)"
        failed=1
    fi
done
if [[ "$failed" -ne 0 ]]; then
    exit 3
fi
