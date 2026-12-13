"""Validate the CAMS hourly extract at the 10 MIDAS Open radiation stations (experiment 794).

Applies the `data-validation` checklist to `cams_at_midas_stations.parquet` and writes
`validation.json` next to it. The lag scan correlates CAMS with MIDAS Open at hour lags to confirm
that both label the hour ending at `time`.

Run: `.venv/bin/python ml-experiments/00794-*/e00794_validate_cams_stations.py`
"""

import json
from datetime import timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from studies.sources import MIDAS_OPEN_PRODUCT_DIR, OBSERVATIONS_DOWNLOADS_DIR

DIR: Final[Path] = OBSERVATIONS_DOWNLOADS_DIR / "CAMS-at-MIDAS-stations"
PATH: Final[Path] = DIR / "cams_at_midas_stations.parquet"
FIRST_HOUR_END: Final[str] = "2024-01-01 01:00:00"
LAST_HOUR_END: Final[str] = "2026-12-01 00:00:00"
LAGS_HOURS: Final[tuple[int, ...]] = (-2, -1, 0, 1, 2)


def main() -> None:
    """Run the checks, print the findings, and write `validation.json`."""
    frame = pl.read_parquet(PATH)
    report: dict[str, object] = {}
    hours = pl.datetime_range(
        pl.lit(FIRST_HOUR_END).str.to_datetime(time_zone="UTC"),
        pl.lit(LAST_HOUR_END).str.to_datetime(time_zone="UTC"),
        interval="1h",
        eager=True,
    )
    points = sorted(frame["point_id"].unique().to_list())
    report["rows"] = frame.height
    report["expected_rows"] = len(hours) * len(points)
    report["duplicate_keys"] = (
        frame.group_by("point_id", "time").len().filter(pl.col("len") > 1).height
    )
    report["nulls"] = frame.null_count().to_dicts()[0]
    report["nan_ghi"] = int(frame["ghi_w_m2"].is_nan().sum())
    grid = pl.DataFrame({"point_id": points}).join(hours.to_frame("time"), how="cross")
    missing = grid.join(frame.select("point_id", "time"), on=["point_id", "time"], how="anti")
    report["missing_hours_by_point"] = {
        r["point_id"]: r["len"] for r in missing.group_by("point_id").len().to_dicts()
    }
    report["ghi_min_max"] = [frame["ghi_w_m2"].min(), frame["ghi_w_m2"].max()]
    report["rows_ghi_above_clear_sky_plus_1"] = frame.filter(
        pl.col("ghi_w_m2") > pl.col("clear_sky_ghi_w_m2") + 1.0
    ).height
    report["rows_night_ghi_positive"] = frame.filter(
        (pl.col("clear_sky_ghi_w_m2") == 0) & (pl.col("ghi_w_m2") > 0)
    ).height
    report["reliability_share_below_1"] = float((frame["reliability"] < 1.0).mean())  # ty: ignore[invalid-argument-type]
    profile = (
        frame.with_columns(hour=pl.col("time").dt.hour())
        .group_by("hour")
        .agg(pl.col("ghi_w_m2").mean())
        .sort("hour")
    )
    peak_hour = int(profile.sort("ghi_w_m2", descending=True)["hour"][0])
    report["hour_of_day_peak_label_utc"] = peak_hour
    runs = (
        frame.sort("point_id", "time")
        .with_columns(
            run=(pl.col("ghi_w_m2") != pl.col("ghi_w_m2").shift(1)).cum_sum().over("point_id")
        )
        .group_by("point_id", "run")
        .agg(length=pl.len(), value=pl.col("ghi_w_m2").first())
        .filter(pl.col("value") > 0)
        .sort("length", descending=True)
    )
    report["longest_stuck_positive_run"] = runs.head(3).to_dicts()
    monthly = (
        frame.filter(pl.col("clear_sky_ghi_w_m2") > 100)
        .with_columns(month=pl.col("time").dt.truncate("1mo"))
        .group_by("month")
        .agg(k=(pl.col("ghi_w_m2") / pl.col("clear_sky_ghi_w_m2")).mean())
        .sort("month")
    )
    report["monthly_mean_clear_sky_index"] = {
        str(r["month"].date()): round(r["k"], 3) for r in monthly.to_dicts()
    }
    midas = (
        pl.scan_parquet(MIDAS_OPEN_PRODUCT_DIR / "uk_radiation_obs_hourly.parquet")
        .filter(pl.col("ob_hour_count") == 1)
        .select(
            point_id=pl.concat_str(pl.lit("midas_"), pl.col("src_id")),
            time=pl.col("time"),
            station=pl.col("glbl_irad_amt") / 3.6,
        )
        .collect()
    )
    corr: dict[str, float] = {}
    for lag in LAGS_HOURS:
        joined = (
            frame.with_columns(time=pl.col("time") + timedelta(hours=lag))
            .join(midas, on=["point_id", "time"])
            .filter(pl.col("clear_sky_ghi_w_m2") > 50)
        )
        corr[str(lag)] = float(np.corrcoef(joined["ghi_w_m2"], joined["station"])[0, 1])
    report["correlation_with_midas_by_lag_hours"] = corr
    joined0 = frame.join(midas, on=["point_id", "time"]).filter(pl.col("clear_sky_ghi_w_m2") > 50)
    report["mean_cams_minus_station_w_m2_2024_2025"] = float(
        (joined0["ghi_w_m2"] - joined0["station"]).mean()  # ty: ignore[invalid-argument-type]
    )
    (DIR / "validation.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
