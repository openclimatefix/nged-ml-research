"""Validate the 15-minute CAMS extension that `e00795_fetch_cams15.py` fetched.

Checks (the `data-validation` skill's list): one row per site per 15 minutes with no gap or
duplicate, no negative or NaN flux, no irradiance where the clear-sky value is zero (night),
no stuck daytime run, a plausible monthly and hour-of-day profile, continuity with the shared
15-minute file at the join, and the match of hourly means of four rows against the hourly CAMS files
on daylight hours (mean absolute difference under 1 W/m², as experiment 744 required). Writes
`validation.json` beside the extension.

    Run it with `.venv/bin/python`, with `PYTHONPATH` set to `studies/weather_downloads`,
    `studies/stage1_pilot`, the experiment 744 folder, and this folder.
"""

import datetime
import json
import sys
from typing import Final

import e00744_validate_cams15 as validate744  # ty: ignore[unresolved-import]
import e00795_fetch_cams15 as fetch
import polars as pl
from studies.sources import CAMS_PRODUCT_DIR

MAX_MEAN_DIFFERENCE_W_M2: Final[float] = 1.0
HOURLY_GLOB: Final[str] = "beam_diffuse_cams*.parquet"
FLUX_COLUMNS: Final[list[str]] = ["ghi_w_m2", "bhi_w_m2", "dhi_direct_w_m2", "clear_sky_ghi_w_m2"]


def main() -> int:
    """Run the checks, write `validation.json`, and return 0 only if every check passes."""
    frame = pl.read_parquet(fetch.OUTPUT_PATH)
    start = datetime.datetime.combine(fetch.FIRST_DATE, datetime.time(0, 15), tzinfo=datetime.UTC)
    end = datetime.datetime.combine(
        fetch.LAST_DATE + datetime.timedelta(days=1), datetime.time(), tzinfo=datetime.UTC
    )
    grid = pl.datetime_range(
        start,
        end,
        interval="15m",
        time_unit=frame.schema["time"].time_unit,
        eager=True,  # ty: ignore[unresolved-attribute]
    ).alias("time")
    expected = frame.select("site").unique().join(grid.to_frame(), how="cross")
    missing = expected.join(frame.select("site", "time"), on=["site", "time"], how="anti")
    result: dict[str, object] = {
        "rows": frame.height,
        "sites": sorted(frame["site"].unique().to_list()),
        "rows_per_site": frame.group_by("site").len().sort("site").to_dicts(),
        "missing_stamps": missing.height,
        "duplicate_keys": frame.height - frame.unique(subset=["site", "time"]).height,
        "null_or_nan": {
            column: frame[column].null_count() + int(frame[column].is_nan().sum())
            for column in FLUX_COLUMNS
        },
        "negative_flux_rows": {column: int((frame[column] < 0).sum()) for column in FLUX_COLUMNS},
        "night_rows_with_ghi_above_zero": frame.filter(
            (pl.col("clear_sky_ghi_w_m2") == 0) & (pl.col("ghi_w_m2") > 0)
        ).height,
        "ghi_above_clear_sky_by_more_than_100_w_m2": frame.filter(
            pl.col("ghi_w_m2") > pl.col("clear_sky_ghi_w_m2") + 100
        ).height,
        "max_ghi_w_m2": float(frame["ghi_w_m2"].max()),  # ty: ignore[invalid-argument-type]
        "stuck_runs": validate744.stuck_daytime_runs(frame=frame),
        "monthly_profile": validate744.monthly_profile(frame=frame),
        "hour_of_day_profile": validate744.hour_of_day_profile(frame=frame),
    }
    shared = pl.read_parquet(
        CAMS_PRODUCT_DIR / "fifteen_minute" / "cams_fifteen_minute.parquet"
    ).filter(pl.col("site").is_in(sorted(frame["site"].unique())))
    result["shared_file_last_time"] = shared["time"].max()
    result["extension_first_time"] = frame["time"].min()
    result["shared_file_ends_one_step_before_extension"] = (
        shared["time"].max() + datetime.timedelta(minutes=15) == frame["time"].min()
    )
    hourly = pl.concat(
        [
            pl.read_parquet(path).select("site", "time", *FLUX_COLUMNS)
            for path in sorted((CAMS_PRODUCT_DIR / "site_points").glob(HOURLY_GLOB))
        ]
    ).unique(subset=["site", "time"])
    ours = validate744.to_hourly(frame=frame, columns=FLUX_COLUMNS)
    joined = ours.join(hourly, on=["site", "time"], how="inner", suffix="_hourly")
    daylight = joined.filter(pl.col("ghi_w_m2_hourly") > 0)
    comparison: dict[str, object] = {
        "hourly_files_cover_to": hourly["time"].max(),
        "hours_compared": joined.height,
        "daylight_hours_compared": daylight.height,
        "hours_with_fewer_than_4_steps": ours.filter(pl.col("steps") != 4).height,
    }
    worst = 0.0
    for column in FLUX_COLUMNS:
        difference = (daylight[column] - daylight[f"{column}_hourly"]).abs()
        mean_difference = float(difference.mean())  # ty: ignore[invalid-argument-type]
        worst = max(worst, mean_difference)
        comparison[column] = {
            "mean_abs_difference_w_m2": mean_difference,
            "max_abs_difference_w_m2": float(difference.max()),  # ty: ignore[invalid-argument-type]
        }
    result["hourly_match_daylight"] = comparison
    passed = (
        result["missing_stamps"] == 0
        and result["duplicate_keys"] == 0
        and not any(result["null_or_nan"].values())  # ty: ignore[unresolved-attribute]
        and not any(result["negative_flux_rows"].values())  # ty: ignore[unresolved-attribute]
        and result["shared_file_ends_one_step_before_extension"]
        and daylight.height > 0
        and worst < MAX_MEAN_DIFFERENCE_W_M2
    )
    result["passed"] = passed
    (fetch.OUTPUT_DIR / "validation.json").write_text(json.dumps(result, indent=2, default=str))
    print(
        json.dumps({k: v for k, v in result.items() if "profile" not in k}, indent=1, default=str)
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
