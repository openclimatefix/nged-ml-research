"""Run the data-validation checklist on experiment 751's 15-minute CAMS file.

The checks are the `data-validation` skill's, applied to the Parquet file that
`e00751_fetch_cams15.py` writes: the exact row count per point, gaps, duplicate keys, nulls and
NaNs, irradiance at night, zero GHI in daylight, global horizontal irradiance above clear-sky,
internal consistency of the irradiance components, the hour-of-day profile, monthly steps, stuck
daytime runs, and the file size and query time. Two checks compare with other files. The first
month's raw CSV starts one day early, and its overlapping day must match experiment 744's values
within 1e-3 W/m². Hourly means of GHI and clear-sky GHI must match the hourly CAMS demand-point
file, a separate request at a 1-hour step, over every hour the two files share.

**The coordinates are used only to compute the solar zenith for the night check; no coordinate is
printed or written.**

    PYTHONPATH=studies/weather_downloads:studies/stage1_pilot uv run --no-sync python \
        ml-experiments/00751-gsp-ens-only-against-era5-cams-pretraining/e00751_validate_cams15.py
"""

import datetime
import json
import time
from pathlib import Path
from typing import Final

import e00751_fetch_cams15 as fetch  # ty: ignore[unresolved-import]
import numpy as np
import polars as pl
from studies.solar import zenith
from studies.sources import CAMS_PRODUCT_DIR

VALIDATION_PATH: Final[Path] = fetch.OUTPUT_DIR / "validation.json"
PREVIOUS_PATH: Final[Path] = CAMS_PRODUCT_DIR / "fifteen_minute" / "cams_fifteen_minute.parquet"
"""Experiment 744's combined 15-minute file, read only."""
NIGHT_ZENITH_DEG: Final[float] = 91.0
"""A 15-minute period is night when the zenith is above this at both its start and its end."""
CONSISTENCY_TOLERANCE_W_M2: Final[float] = 0.01
"""The CSV holds 4 decimals of Wh/m² per 15 minutes, so 4 x 0.0001 W/m² is one rounding step."""
OVERLAP_TOLERANCE_W_M2: Final[float] = 1e-3
"""The largest difference allowed between the overlapping day and experiment 744's values."""
STUCK_RUN_STEPS: Final[int] = 8
"""A daytime run of identical non-zero GHI longer than 2 hours is reported as stuck."""
EXTRATERRESTRIAL_CEILING_W_M2: Final[float] = 1500.0
"""Above the solar constant plus the cloud-edge enhancement; a mean over 15 minutes stays below."""
HOURLY_DEMAND_PATH: Final[Path] = CAMS_PRODUCT_DIR / "demand_points" / "cams_demand_points.parquet"
"""The hourly CAMS file at the demand points, an independent request at a 1-hour step, read only."""
HOURLY_COLUMNS: Final[tuple[str, ...]] = ("ghi_w_m2", "clear_sky_ghi_w_m2")
"""The flux columns the hourly demand-point file holds, as `Float32`."""
HOURLY_TOLERANCE_W_M2: Final[float] = 0.1
"""Float32 rounding of the hourly file reaches about 0.06 W/m² at 1000 W/m²."""
DAYTIME_CLEAR_SKY_W_M2: Final[float] = 50.0
"""A zero GHI while the clear-sky GHI is above this is counted as a spurious daytime zero."""


def gaps_per_site(*, frame: pl.DataFrame) -> dict[str, int]:
    """Return the number of missing 15-minute stamps per site, where it is not zero."""
    expected = pl.datetime_range(
        start=datetime.datetime.combine(
            fetch.FIRST_DATE, datetime.time(0, 15), tzinfo=datetime.UTC
        ),
        end=datetime.datetime.combine(
            fetch.LAST_DATE + datetime.timedelta(days=1), datetime.time(), tzinfo=datetime.UTC
        ),
        interval="15m",
        time_unit=frame.schema["time"].time_unit,  # ty: ignore[unresolved-attribute]
        eager=True,
    ).alias("time")
    grid = frame.select("site").unique().join(expected.to_frame(), how="cross")
    missing = grid.join(frame.select("site", "time"), on=["site", "time"], how="anti")
    return {row["site"]: row["len"] for row in missing.group_by("site").len().to_dicts()}


def night_irradiance(*, frame: pl.DataFrame) -> dict[str, float]:
    """Count rows with irradiance while the sun is below the horizon for the whole period."""
    night_rows = 0
    night_with_ghi = 0
    night_with_clear_sky = 0
    max_night_ghi = 0.0
    for point in fetch.load_points().to_dicts():
        site = frame.filter(pl.col("site") == point["site"])
        ends = site["time"]
        start_zenith = zenith(
            stamps=ends - datetime.timedelta(minutes=fetch.STEP_MINUTES),
            latitude=point["latitude"],
            longitude=point["longitude"],
        )
        end_zenith = zenith(stamps=ends, latitude=point["latitude"], longitude=point["longitude"])
        night = (start_zenith > NIGHT_ZENITH_DEG) & (end_zenith > NIGHT_ZENITH_DEG)
        ghi = site["ghi_w_m2"].to_numpy()
        clear = site["clear_sky_ghi_w_m2"].to_numpy()
        night_rows += int(night.sum())
        night_with_ghi += int((ghi[night] > 0).sum())
        night_with_clear_sky += int((clear[night] > 0).sum())
        if night.any():
            max_night_ghi = max(max_night_ghi, float(np.nanmax(ghi[night])))
    return {
        "night_rows": night_rows,
        "night_rows_with_ghi_above_zero": night_with_ghi,
        "night_rows_with_clear_sky_above_zero": night_with_clear_sky,
        "max_night_ghi_w_m2": max_night_ghi,
    }


def hourly_match(*, frame: pl.DataFrame) -> dict:
    """Compare hourly means of the 15-minute values with the hourly CAMS demand-point file.

    The hourly file is a separate request at a 1-hour step, so a match checks the factor of 4 and
    the period-end label over every hour the two files share, not only the overlapping day.

    Args:
        frame: The 15-minute CAMS frame.

    Returns:
        The hours compared, the last hour the hourly file covers, the hours with fewer than four
        15-minute values, and for each column the largest and the mean absolute difference in W/m²
        and the count above `HOURLY_TOLERANCE_W_M2`.
    """
    columns = list(HOURLY_COLUMNS)
    ours = (
        frame.with_columns(
            time=(pl.col("time") - pl.duration(minutes=fetch.STEP_MINUTES)).dt.truncate("1h")
            + pl.duration(hours=1)
        )
        .group_by("site", "time")
        .agg(pl.col(columns).mean(), steps=pl.len())
    )
    stored = (
        pl.read_parquet(HOURLY_DEMAND_PATH)
        .filter(pl.col("site").is_in(sorted(fetch.DEMAND_LABELS)))
        .select("site", "time", *columns)
    )
    joined = ours.join(stored, on=["site", "time"], how="inner", suffix="_hourly")
    result: dict = {
        "hours_compared": joined.height,
        "hourly_file_last_time_utc": str(stored["time"].max()),
        "hours_with_fewer_than_4_steps": ours.filter(pl.col("steps") != 4).height,
    }
    for column in columns:
        difference = (joined[column] - joined[f"{column}_hourly"].cast(pl.Float64)).abs()
        result[column] = {
            "max_abs_difference_w_m2": float(difference.max() or 0.0),  # ty: ignore[invalid-argument-type]
            "mean_abs_difference_w_m2": float(difference.mean() or 0.0),  # ty: ignore[invalid-argument-type]
            "hours_above_tolerance": int((difference > HOURLY_TOLERANCE_W_M2).sum()),
        }
    return result


def spurious_daytime_zeros(*, frame: pl.DataFrame) -> dict:
    """Count rows with zero GHI while the clear-sky GHI says the sun is well up."""
    zeros = frame.filter(
        pl.col("ghi_w_m2") == 0, pl.col("clear_sky_ghi_w_m2") > DAYTIME_CLEAR_SKY_W_M2
    )
    return {
        "rows": zeros.height,
        "rows_per_site": {
            row["site"]: row["len"] for row in zeros.group_by("site").len().sort("site").to_dicts()
        },
    }


def stuck_daytime_runs(*, frame: pl.DataFrame) -> dict:
    """Return the longest run of identical non-zero GHI, and how many runs exceed 2 hours."""
    runs = (
        frame.sort("site", "time")
        .with_columns(
            run_id=(pl.col("ghi_w_m2") != pl.col("ghi_w_m2").shift(1)).cum_sum().over("site")
        )
        .group_by("site", "run_id")
        .agg(run_length=pl.len(), value=pl.col("ghi_w_m2").first())
        .filter(pl.col("value") > 0)
    )
    return {
        "longest_nonzero_run_steps": int(runs["run_length"].max() or 0),  # ty: ignore[invalid-argument-type]
        "nonzero_runs_longer_than_2_hours": runs.filter(
            pl.col("run_length") > STUCK_RUN_STEPS
        ).height,
    }


def monthly_profile(*, frame: pl.DataFrame) -> list[dict]:
    """Return the mean GHI and clear-sky GHI and the mean reliability per month."""
    return (
        frame.group_by(month=pl.col("time").dt.truncate("1mo").dt.strftime("%Y-%m"))
        .agg(
            ghi_mean=pl.col("ghi_w_m2").mean().round(2),
            clear_sky_mean=pl.col("clear_sky_ghi_w_m2").mean().round(2),
            reliability_mean=pl.col("reliability").mean().round(3),
        )
        .sort("month")
        .to_dicts()
    )


def hour_of_day_profile(*, frame: pl.DataFrame) -> list[dict]:
    """Return mean GHI by UTC hour and minute of the period end, for the shape of the day."""
    return (
        frame.group_by(slot=pl.col("time").dt.strftime("%H:%M"))
        .agg(ghi_mean=pl.col("ghi_w_m2").mean().round(2))
        .sort("slot")
        .to_dicts()
    )


def overlap_with_previous_file() -> dict:
    """Compare the overlapping day in the raw CSV with experiment 744's file.

    Returns:
        The last stamp of experiment 744's file and the first of this file for each point, the rows
        compared per point, and for each flux column the largest and the mean absolute difference in
        W/m² and the count of rows above `OVERLAP_TOLERANCE_W_M2`.
    """
    sites = sorted(fetch.DEMAND_LABELS)
    previous = pl.read_parquet(PREVIOUS_PATH).filter(pl.col("site").is_in(sites))
    first_chunk = fetch.date_chunks()[0]
    fresh = pl.concat(
        [
            fetch.read_one(
                chunk=fetch.PointChunk(
                    site=site,
                    latitude=0.0,
                    longitude=0.0,
                    first=first_chunk[0],
                    last=first_chunk[1],
                )
            )
            for site in sites
        ]
    )
    overlap = fresh.filter(pl.col("time") <= fetch.FIRST_PERIOD_END)
    columns = [*fetch.OUTPUT_COLUMNS, "reliability"]
    joined = overlap.join(previous, on=["site", "time"], how="inner", suffix="_previous")
    result: dict = {
        "previous_file_last_time_utc_per_site": {
            row["site"]: str(row["time"])
            for row in previous.group_by("site").agg(pl.col("time").max()).to_dicts()
        },
        "overlap_rows_in_new_raw_csv_per_site": overlap.group_by("site")
        .len()
        .sort("site")
        .to_dicts(),
        "overlap_rows_matched_per_site": joined.group_by("site").len().sort("site").to_dicts(),
        "overlap_rows_expected_per_site": fetch.OVERLAP_DAYS * fetch.STEPS_PER_DAY,
    }
    for column in columns:
        difference = (joined[column] - joined[f"{column}_previous"]).abs()
        result[column] = {
            "max_abs_difference_w_m2": float(difference.max() or 0.0),  # ty: ignore[invalid-argument-type]
            "mean_abs_difference_w_m2": float(difference.mean() or 0.0),  # ty: ignore[invalid-argument-type]
            "rows_above_tolerance": int((difference > OVERLAP_TOLERANCE_W_M2).sum()),
            "null_mismatches": int(
                (joined[column].is_null() != joined[f"{column}_previous"].is_null()).sum()
            ),
        }
    return result


def main() -> None:
    """Run every check, print a summary, and write `validation.json`."""
    frame = pl.read_parquet(fetch.OUTPUT_PATH)
    flux_columns = list(fetch.OUTPUT_COLUMNS)
    expected_rows_per_site = ((fetch.LAST_DATE - fetch.FIRST_DATE).days + 1) * fetch.STEPS_PER_DAY
    started = time.monotonic()
    pl.scan_parquet(fetch.OUTPUT_PATH).filter(pl.col("site") == "D6").collect()
    query_seconds = time.monotonic() - started
    excess = frame.filter(
        pl.col("ghi_w_m2") > pl.col("clear_sky_ghi_w_m2") + CONSISTENCY_TOLERANCE_W_M2
    )
    checks = {
        "rows": frame.height,
        "expected_rows": len(fetch.DEMAND_LABELS) * expected_rows_per_site,
        "expected_rows_per_site": expected_rows_per_site,
        "rows_per_site": {
            row["site"]: row["len"] for row in frame.group_by("site").len().sort("site").to_dicts()
        },
        "sites": sorted(frame["site"].unique().to_list()),
        "first_time_utc": str(frame["time"].min()),
        "last_time_utc": str(frame["time"].max()),
        "time_dtype": str(frame.schema["time"]),
        "schema_matches_previous_file": dict(frame.schema)
        == dict(pl.scan_parquet(PREVIOUS_PATH).collect_schema()),
        "missing_stamps_per_site": gaps_per_site(frame=frame),
        "duplicate_keys": frame.height - frame.unique(subset=["site", "time"]).height,
        "null_counts": {c: frame[c].null_count() for c in frame.columns},
        "nan_counts": {c: int(frame[c].is_nan().sum()) for c in [*flux_columns, "reliability"]},
        "negative_values": {c: int((frame[c] < 0).sum()) for c in flux_columns},
        "min_max": {
            c: [float(frame[c].min()), float(frame[c].max())]  # ty: ignore[invalid-argument-type]
            for c in [*flux_columns, "reliability"]
        },
        "rows_ghi_above_extraterrestrial_ceiling": int(
            (frame["ghi_w_m2"] > EXTRATERRESTRIAL_CEILING_W_M2).sum()
        ),
        "night": night_irradiance(frame=frame),
        "ghi_minus_bhi_minus_dhi_max_abs_w_m2": float(
            (frame["ghi_w_m2"] - frame["bhi_w_m2"] - frame["dhi_direct_w_m2"]).abs().max()  # ty: ignore[invalid-argument-type]
        ),
        "rows_ghi_above_clear_sky": excess.height,
        "max_ghi_above_clear_sky_w_m2": float(
            (excess["ghi_w_m2"] - excess["clear_sky_ghi_w_m2"]).max() or 0.0  # ty: ignore[invalid-argument-type]
        ),
        "spurious_daytime_zero_ghi": spurious_daytime_zeros(frame=frame),
        "stuck_runs": stuck_daytime_runs(frame=frame),
        "parquet_mb": round(fetch.OUTPUT_PATH.stat().st_size / 1e6, 1),
        "one_site_query_seconds": round(query_seconds, 3),
        "monthly_profile": monthly_profile(frame=frame),
        "hour_of_day_profile_utc_period_end": hour_of_day_profile(frame=frame),
        "overlap_with_previous_file": overlap_with_previous_file(),
        "hourly_match_demand_points": hourly_match(frame=frame),
    }
    VALIDATION_PATH.write_text(json.dumps(checks, indent=2, default=str) + "\n")
    summary = {
        k: v
        for k, v in checks.items()
        if k not in {"monthly_profile", "hour_of_day_profile_utc_period_end"}
    }
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
