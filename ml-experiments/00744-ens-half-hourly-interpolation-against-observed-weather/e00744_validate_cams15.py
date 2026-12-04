"""Run the data-validation checklist on the 15-minute CAMS file and write `validation.json`.

The checks are the `data-validation` skill's, applied to `cams_fifteen_minute.parquet`, which
`e00744_fetch_cams15.py` writes: the exact row count and gaps per point, duplicate keys, nulls and
NaNs, irradiance at night, GHI = BHI + DHI, GHI above clear-sky, the hour-of-day profile, monthly
steps, stuck daytime runs, the file size and query time, and the match of hourly means of the
15-minute values against the hourly CAMS files (all four fluxes at the six farms, GHI and clear-sky
GHI at the demand points).

**The coordinates are used only to compute the solar zenith for the night check; no coordinate is
printed or written.**

    PYTHONPATH=studies/weather_downloads:studies/stage1_pilot uv run --no-sync python \
        ml-experiments/00744-ens-half-hourly-interpolation-against-observed-weather/\
e00744_validate_cams15.py
"""

import datetime
import json
import time
from pathlib import Path
from typing import Final

import e00744_fetch_cams15 as fetch  # ty: ignore[unresolved-import]
import numpy as np
import polars as pl
from studies.solar import zenith
from studies.sources import CAMS_PRODUCT_DIR, CAMS_SITE_POINTS_DIR

VALIDATION_PATH: Final[Path] = fetch.OUTPUT_DIR / "validation.json"
HOURLY_FARMS_PATH: Final[Path] = CAMS_SITE_POINTS_DIR / "beam_diffuse_cams.parquet"
HOURLY_DEMAND_PATH: Final[Path] = CAMS_PRODUCT_DIR / "demand_points" / "cams_demand_points.parquet"
NIGHT_ZENITH_DEG: Final[float] = 91.0
"""A 15-minute period is night when the zenith is above this at both its start and its end."""
CONSISTENCY_TOLERANCE_W_M2: Final[float] = 0.01
"""The CSV holds 4 decimals of Wh/m² per 15 minutes, so 4 x 0.0001 W/m² is one rounding step."""
STUCK_RUN_STEPS: Final[int] = 8
"""A daytime run of identical non-zero GHI longer than 2 hours is reported as stuck."""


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
    points = fetch.load_points()
    night_rows = 0
    night_with_ghi = 0
    night_with_clear_sky = 0
    max_night_ghi = 0.0
    for point in points.to_dicts():
        site = frame.filter(pl.col("site") == point["site"])
        ends = site["time"]
        start_zenith = zenith(
            stamps=ends - datetime.timedelta(minutes=15),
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


def to_hourly(*, frame: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """Average each hour's four 15-minute values, labelled at the hour's end."""
    return (
        frame.with_columns(
            time=(pl.col("time") - pl.duration(minutes=15)).dt.truncate("1h") + pl.duration(hours=1)
        )
        .group_by("site", "time")
        .agg(pl.col(columns).mean(), steps=pl.len())
    )


def hourly_match(*, frame: pl.DataFrame, hourly_path: Path, columns: list[str]) -> dict:
    """Compare hourly means of the 15-minute values with a stored hourly CAMS file.

    Args:
        frame: The 15-minute values, with `site`, `time`, and `columns`.
        hourly_path: The stored hourly CAMS Parquet file to compare with.
        columns: The irradiance columns compared, in W/m².

    Returns:
        The hours compared, the hours with fewer than four 15-minute values, and for each column
        the largest and the mean absolute difference in W/m² and the count above 0.01 W/m².
    """
    ours = to_hourly(frame=frame, columns=columns)
    stored = pl.read_parquet(hourly_path).select("site", "time", *columns)
    joined = ours.join(stored, on=["site", "time"], how="inner", suffix="_hourly")
    result: dict = {
        "hours_compared": joined.height,
        "hours_in_15_minute_file": ours.height,
        "hours_with_fewer_than_4_steps": ours.filter(pl.col("steps") != 4).height,
    }
    for column in columns:
        difference = (joined[column] - joined[f"{column}_hourly"].cast(pl.Float64)).abs()
        result[column] = {
            "max_abs_difference_w_m2": float(difference.max()),  # ty: ignore[invalid-argument-type]
            "mean_abs_difference_w_m2": float(difference.mean()),  # ty: ignore[invalid-argument-type]
            "hours_above_0p01_w_m2": int((difference > CONSISTENCY_TOLERANCE_W_M2).sum()),
        }
    return result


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


def main() -> None:
    """Run every check, print a summary, and write `validation.json`."""
    frame = pl.read_parquet(fetch.OUTPUT_PATH)
    flux_columns = list(fetch.OUTPUT_COLUMNS)
    expected_rows = len(fetch.FARM_LABELS | fetch.DEMAND_LABELS) * (
        ((fetch.LAST_DATE - fetch.FIRST_DATE).days + 1) * fetch.STEPS_PER_DAY
    )
    started = time.monotonic()
    pl.scan_parquet(fetch.OUTPUT_PATH).filter(pl.col("site") == "D7").collect()
    query_seconds = time.monotonic() - started
    excess = frame.filter(
        pl.col("ghi_w_m2") > pl.col("clear_sky_ghi_w_m2") + CONSISTENCY_TOLERANCE_W_M2
    )
    farms = frame.filter(pl.col("site").is_in(list(fetch.FARM_LABELS)))
    demand = frame.filter(pl.col("site").is_in(list(fetch.DEMAND_LABELS)))
    checks = {
        "rows": frame.height,
        "expected_rows": expected_rows,
        "rows_per_site": sorted(set(frame.group_by("site").len()["len"].to_list())),
        "sites": frame["site"].n_unique(),
        "first_time_utc": str(frame["time"].min()),
        "last_time_utc": str(frame["time"].max()),
        "time_dtype": str(frame.schema["time"]),
        "missing_stamps_per_site": gaps_per_site(frame=frame),
        "duplicate_keys": frame.height - frame.unique(subset=["site", "time"]).height,
        "null_counts": {c: frame[c].null_count() for c in frame.columns},
        "nan_counts": {c: int(frame[c].is_nan().sum()) for c in [*flux_columns, "reliability"]},
        "negative_values": {c: int((frame[c] < 0).sum()) for c in flux_columns},
        "min_max": {
            c: [float(frame[c].min()), float(frame[c].max())]  # ty: ignore[invalid-argument-type]
            for c in [*flux_columns, "reliability"]
        },
        "night": night_irradiance(frame=frame),
        "ghi_minus_bhi_minus_dhi_max_abs_w_m2": float(
            (frame["ghi_w_m2"] - frame["bhi_w_m2"] - frame["dhi_direct_w_m2"]).abs().max()  # ty: ignore[invalid-argument-type]
        ),
        "rows_ghi_above_clear_sky": excess.height,
        "max_ghi_above_clear_sky_w_m2": float(
            (excess["ghi_w_m2"] - excess["clear_sky_ghi_w_m2"]).max() or 0.0  # ty: ignore[invalid-argument-type]
        ),
        "stuck_runs": stuck_daytime_runs(frame=frame),
        "hourly_match_farms": hourly_match(
            frame=farms, hourly_path=HOURLY_FARMS_PATH, columns=[*flux_columns, "reliability"]
        ),
        "hourly_match_demand_points": hourly_match(
            frame=demand,
            hourly_path=HOURLY_DEMAND_PATH,
            columns=["ghi_w_m2", "clear_sky_ghi_w_m2", "reliability"],
        ),
        "parquet_mb": round(fetch.OUTPUT_PATH.stat().st_size / 1e6, 1),
        "one_site_query_seconds": round(query_seconds, 3),
        "monthly_profile": monthly_profile(frame=frame),
        "hour_of_day_profile_utc_period_end": hour_of_day_profile(frame=frame),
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
