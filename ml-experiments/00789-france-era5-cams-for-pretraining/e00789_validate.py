r"""Validate the ERA5 and CAMS data of experiment 789, following the `data-validation` checklist.

The script reads the population-weighted tables that `e00789_build_weighted.py` wrote, and the raw
chunk records that `e00789_fetch_era5.py` wrote, and checks them: gaps, duplicates, NaNs,
implausible values, the hour-of-day profile, stuck runs, steps between releases, internal
consistency, the hour-ending convention, the join to experiment 778's calendar, and the agreement
with 778's station weather. Each result goes to `validation/validation.json`, and the tables that
the write-up quotes go to `validation/*.parquet`.

**Conventions.** ERA5 instantaneous fields are at the stamp, and accumulations (converted here to
W per square metre) are the mean over the hour ending at the stamp. CAMS fluxes are the mean over
the 15-minute step ending at the stamp. Experiment 778's `stations_hourly.parquet` row labelled `t`
holds the mean of readings at `t` and `t + 1 h` (temperature and dew point) and the radiation
reading labelled `t + 1 h` (the mean over the hour ending there), so the comparisons below align
rows by those rules.

    PYTHONPATH=ml-experiments/00789-france-era5-cams-for-pretraining uv run --no-sync python \\
      ml-experiments/00789-france-era5-cams-for-pretraining/e00789_validate.py [--era5-only]
"""

import argparse
import datetime
import json
import logging
import time
from pathlib import Path
from typing import Any, Final

import e00789_common as common
import numpy as np
import pandas as pd  # noqa: TID251  # pvlib takes only a pandas DatetimeIndex
import polars as pl
import pvlib

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
_LOG: Final[logging.Logger] = logging.getLogger("e00789_validate")

OUT_DIR: Final[Path] = common.DATA_DIR / f"validation{common.OUTPUT_SUFFIX}"
ERA5_TABLE: Final[Path] = (
    common.TABLES_DIR / f"era5_population_weighted{common.OUTPUT_SUFFIX}.parquet"
)
CAMS_TABLE: Final[Path] = (
    common.TABLES_DIR / f"cams15_population_weighted{common.OUTPUT_SUFFIX}.parquet"
)

ROUNDING_TOLERANCE: Final[float] = 1e-6
"""The share of a limit's range by which float rounding of a weighted sum may cross the limit."""
LIMITS: Final[dict[str, tuple[float, float]]] = {
    "t2m_k": (220.0, 330.0),
    "d2m_k": (210.0, 320.0),
    "u10_m_s": (-60.0, 60.0),
    "v10_m_s": (-60.0, 60.0),
    "tcc": (0.0, 1.0),
    "ssrd_w_m2": (0.0, 1100.0),
    "strd_w_m2": (50.0, 550.0),
    "tp_mm": (0.0, 100.0),
    "t925_k": (230.0, 325.0),
    "inversion_k": (-25.0, 25.0),
}
"""Plausible limits of a population-weighted hourly value, which is smoother than a cell."""
VALUE_COLUMNS: Final[tuple[str, ...]] = tuple(LIMITS)
CAMS_LIMITS: Final[dict[str, tuple[float, float]]] = {
    "ghi_w_m2": (0.0, 1200.0),
    "clear_sky_ghi_w_m2": (0.0, 1200.0),
    "bhi_w_m2": (0.0, 1200.0),
    "dhi_w_m2": (0.0, 700.0),
    "bni_w_m2": (0.0, 1200.0),
    "toa_w_m2": (0.0, 1500.0),
}


def expected_hours() -> pl.Series:
    """Return every hourly stamp from `FIRST_DATE` 00:00 to `LAST_DATE` 23:00 UTC."""
    return pl.datetime_range(
        datetime.datetime.combine(common.FIRST_DATE, datetime.time(), tzinfo=datetime.UTC),
        datetime.datetime.combine(common.LAST_DATE, datetime.time(23), tzinfo=datetime.UTC),
        interval="1h",
        time_unit="us",
        eager=True,
    ).alias("time")


def longest_runs(*, frame: pl.DataFrame, column: str, nonzero_only: bool) -> dict[str, Any]:
    """Return the longest run of identical consecutive values of `column`, per series.

    Args:
        frame: Rows sorted by series and time.
        column: The value column.
        nonzero_only: Whether to ignore runs of exactly zero (the night, for radiation).

    Returns:
        For each series, the longest run's length in rows and its value.
    """
    marked = frame.sort("series_id", "time").with_columns(
        run_id=(pl.col(column) != pl.col(column).shift(1))
        .fill_null(True)
        .cum_sum()
        .over("series_id")
    )
    runs = marked.group_by("series_id", "run_id").agg(
        pl.len().alias("length"), pl.col(column).first().alias("value")
    )
    if nonzero_only:
        runs = runs.filter(pl.col("value") != 0.0)
    best = runs.sort("length", descending=True).group_by("series_id", maintain_order=True).first()
    return {row["series_id"]: [row["length"], row["value"]] for row in best.to_dicts()}


def check_era5_table(*, table: pl.DataFrame) -> dict[str, Any]:
    """Run the checklist on the population-weighted ERA5 table.

    Args:
        table: The `era5_population_weighted.parquet` frame.

    Returns:
        A JSON-serialisable record of each check.
    """
    out: dict[str, Any] = {}
    hours = expected_hours()
    out["expected_hours"] = hours.len()
    out["rows"] = table.height
    out["rows_expected"] = hours.len() * len(common.SERIES_IDS)
    per_series = table.group_by("series_id").len()
    out["rows_per_series"] = {r["series_id"]: r["len"] for r in per_series.to_dicts()}
    grid = pl.DataFrame({"series_id": list(common.SERIES_IDS)}).join(hours.to_frame(), how="cross")
    missing = grid.join(table.select("series_id", "time"), on=["series_id", "time"], how="anti")
    out["missing_series_hours"] = missing.height
    out["missing_by_series"] = {
        r["series_id"]: r["len"] for r in missing.group_by("series_id").len().to_dicts()
    }
    out["duplicate_keys"] = int(
        table.select(pl.struct("series_id", "time").is_duplicated().sum()).item()
    )
    out["null_counts"] = {c: int(table[c].null_count()) for c in VALUE_COLUMNS}
    out["nan_counts"] = {c: int(table[c].is_nan().sum()) for c in VALUE_COLUMNS}
    out["out_of_range"] = {
        c: int(
            table.filter(
                (pl.col(c) < lo - ROUNDING_TOLERANCE * (hi - lo))
                | (pl.col(c) > hi + ROUNDING_TOLERANCE * (hi - lo))
            ).height
        )
        for c, (lo, hi) in LIMITS.items()
    }
    out["min_max"] = {c: [table[c].min(), table[c].max()] for c in VALUE_COLUMNS}
    out["expver_hours"] = {
        r["expver_instant"]: r["len"] for r in table.group_by("expver_instant").len().to_dicts()
    }
    newest_final = table.filter(pl.col("expver_instant") == "0001")["time"].max()
    oldest_prelim = table.filter(pl.col("expver_instant") != "0001")["time"].min()
    out["newest_final_hour"] = str(newest_final)
    out["oldest_preliminary_hour"] = str(oldest_prelim)
    france = table.filter(pl.col("series_id") == "FR").sort("time")
    out["longest_equal_runs_FR"] = {
        c: longest_runs(frame=france, column=c, nonzero_only=c in {"ssrd_w_m2", "tp_mm"})["FR"]
        for c in ("t2m_k", "d2m_k", "u10_m_s", "ssrd_w_m2", "strd_w_m2", "t925_k")
    }
    zero_runs = (
        france.with_columns(zero=pl.col("ssrd_w_m2") == 0.0)
        .with_columns(run=(pl.col("zero") != pl.col("zero").shift(1)).fill_null(True).cum_sum())
        .filter(pl.col("zero"))
        .group_by("run")
        .len()
    )
    out["longest_ssrd_zero_run_hours_FR"] = int(
        common.scalar(frame=zero_runs, expression=pl.col("len").max())
    )
    out["hour_of_day_FR_utc"] = (
        france.with_columns(hour=pl.col("time").dt.hour())
        .group_by("hour")
        .agg(
            *[pl.col(c).mean().alias(c) for c in ("t2m_k", "ssrd_w_m2", "strd_w_m2", "tcc")],
        )
        .sort("hour")
        .to_dicts()
    )
    out["consistency"] = {
        "dewpoint_above_temperature_share": common.scalar(
            frame=table, expression=(pl.col("d2m_k") > pl.col("t2m_k") + 1e-6).mean()
        ),
        "negative_inversion_share": common.scalar(
            frame=table, expression=(pl.col("inversion_k") < 0).mean()
        ),
    }
    return out


def monthly_anomaly_table(*, table: pl.DataFrame) -> pl.DataFrame:
    """Return monthly means of each variable for France and the anomaly against its calendar month.

    A step change that no season explains shows as an anomaly far from the others.
    """
    france = table.filter(pl.col("series_id") == "FR")
    monthly = france.group_by(month=pl.col("time").dt.truncate("1mo")).agg(
        *[pl.col(c).mean() for c in VALUE_COLUMNS], expver_hours=pl.col("expver_instant").n_unique()
    )
    monthly = monthly.with_columns(calendar_month=pl.col("month").dt.month()).sort("month")
    return monthly.with_columns(
        *[
            (pl.col(c) - pl.col(c).mean().over("calendar_month")).alias(f"{c}_anomaly")
            for c in VALUE_COLUMNS
        ]
    )


def france_solar_position(*, stamps: pl.Series) -> pl.DataFrame:
    """Return the solar elevation at the middle of each hour ending at a stamp, for `FR`.

    The position is for the `FR` population-weighted centre, computed in blocks of 2,000 stamps
    because pvlib's NumPy solar-position code allocates arrays of about 1,000 times the block.

    Args:
        stamps: UTC stamps of hours ending at the stamp.

    Returns:
        `time`, `elevation_deg` at the hour's mid-point, and the extraterrestrial flux on a
        horizontal plane at that elevation (W per square metre).
    """
    weights = common.load_cell_weights().filter(pl.col("series_id") == "FR")
    latitude = float((weights["latitude"] * weights["weight"]).sum())
    longitude = float((weights["longitude"] * weights["weight"]).sum())
    middles = (stamps.dt.offset_by("-30m")).dt.replace_time_zone(None).to_numpy()
    elevations: list[np.ndarray] = []
    extras: list[np.ndarray] = []
    block = 2000
    for start in range(0, len(middles), block):
        index = pd.DatetimeIndex(middles[start : start + block]).tz_localize("UTC")
        position = pvlib.solarposition.get_solarposition(index, latitude, longitude)
        elevations.append(position["elevation"].to_numpy())
        extras.append(pvlib.irradiance.get_extra_radiation(index).to_numpy())
    elevation = np.concatenate(elevations)
    extra = np.concatenate(extras)
    return pl.DataFrame(
        {
            "time": stamps,
            "elevation_deg": elevation,
            "extraterrestrial_horizontal_w_m2": np.maximum(
                extra * np.sin(np.radians(np.clip(elevation, 0.0, 90.0))), 0.0
            ),
        }
    )


def compare_with_stations(*, table: pl.DataFrame) -> dict[str, Any]:
    """Compare ERA5 with experiment 778's station weather, per month, in the right alignment.

    Args:
        table: The population-weighted ERA5 table.

    Returns:
        The monthly bias and mean absolute difference of temperature for `FR`, the same for the
        dew point and the radiation, and the temperature comparison at a lag of -2 to +2 hours to
        confirm the alignment.
    """
    stations = pl.read_parquet(common.STATIONS_HOURLY_PATH).with_columns(
        pl.col("time").dt.replace_time_zone("UTC")
    )
    era5 = table.select(
        "series_id",
        "time",
        (pl.col("t2m_k") - 273.15).alias("t2m_c"),
        (pl.col("d2m_k") - 273.15).alias("d2m_c"),
        "ssrd_w_m2",
    ).sort("series_id", "time")
    # A station row labelled `t` is the mean over [t, t + 1 h]: align ERA5's snapshots at `t` and
    # `t + 1 h`, and ERA5's hour ending at `t + 1 h`.
    next_hour = era5.with_columns(pl.col("time").dt.offset_by("-1h")).select(
        "series_id",
        "time",
        pl.col("t2m_c").alias("t2m_c_next"),
        pl.col("d2m_c").alias("d2m_c_next"),
        pl.col("ssrd_w_m2").alias("ssrd_w_m2_next"),
    )
    aligned = era5.join(next_hour, on=["series_id", "time"]).select(
        "series_id",
        "time",
        ((pl.col("t2m_c") + pl.col("t2m_c_next")) / 2).alias("era5_temperature_c"),
        ((pl.col("d2m_c") + pl.col("d2m_c_next")) / 2).alias("era5_dew_point_c"),
        pl.col("ssrd_w_m2_next").alias("era5_radiation_w_m2"),
    )
    joined = aligned.join(stations, on=["series_id", "time"]).with_columns(
        month=pl.col("time").dt.truncate("1mo")
    )
    joined = joined.filter(pl.col("temperature_c").is_not_null())
    joined = joined.with_columns(
        temperature_difference=pl.col("era5_temperature_c") - pl.col("temperature_c"),
        dew_point_difference=pl.col("era5_dew_point_c") - pl.col("dew_point_c"),
        radiation_difference=pl.col("era5_radiation_w_m2") - pl.col("radiation_w_m2"),
    )
    by_month = (
        joined.group_by("series_id", "month")
        .agg(
            pl.col("temperature_difference").mean().alias("temperature_bias_c"),
            pl.col("temperature_difference").abs().mean().alias("temperature_mad_c"),
            pl.col("dew_point_difference").mean().alias("dew_point_bias_c"),
            pl.col("dew_point_difference").abs().mean().alias("dew_point_mad_c"),
            pl.col("radiation_difference").mean().alias("radiation_bias_w_m2"),
            pl.col("radiation_difference").abs().mean().alias("radiation_mad_w_m2"),
            pl.len().alias("hours"),
        )
        .sort("series_id", "month")
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_month.write_parquet(OUT_DIR / "era5_minus_stations_by_month.parquet")
    france = by_month.filter(pl.col("series_id") == "FR")
    lags = {}
    for lag in range(-3, 4):
        shifted = era5.with_columns(pl.col("time").dt.offset_by(f"{lag}h")).join(
            stations.filter(pl.col("series_id") == "FR"), on=["series_id", "time"]
        )
        lags[str(lag)] = common.scalar(
            frame=shifted, expression=(pl.col("t2m_c") - pl.col("temperature_c")).abs().mean()
        )
    return {
        "monthly_FR_rows": france.height,
        "months_with_bias_within_1c_FR": int((france["temperature_bias_c"].abs() <= 1.0).sum()),
        "months_with_mad_under_1_5c_FR": int((france["temperature_mad_c"] < 1.5).sum()),
        "worst_bias_months_FR": france.sort(pl.col("temperature_bias_c").abs(), descending=True)
        .head(5)
        .select("month", "temperature_bias_c", "temperature_mad_c")
        .to_dicts(),
        "overall_FR": joined.filter(pl.col("series_id") == "FR")
        .select(
            pl.col("temperature_difference").mean().alias("bias_c"),
            pl.col("temperature_difference").abs().mean().alias("mad_c"),
            pl.col("dew_point_difference").mean().alias("dew_bias_c"),
            pl.col("radiation_difference").mean().alias("radiation_bias_w_m2"),
            pl.col("radiation_difference").abs().mean().alias("radiation_mad_w_m2"),
        )
        .to_dicts()[0],
        "mad_by_alignment_lag_hours_FR": lags,
        "months_per_series_with_bias_within_1c": {
            r["series_id"]: r["n"]
            for r in by_month.filter(pl.col("temperature_bias_c").abs() <= 1.0)
            .group_by("series_id")
            .agg(pl.len().alias("n"))
            .to_dicts()
        },
    }


def check_cams(*, era5: pl.DataFrame) -> dict[str, Any]:
    """Run the checklist on the weighted CAMS table and compare it with ERA5.

    Args:
        era5: The population-weighted ERA5 table.

    Returns:
        A record of each check, including the alignment test that shifts the CAMS hourly mean
        against ERA5's `ssrd_w_m2`.
    """
    cams = pl.read_parquet(CAMS_TABLE)
    out: dict[str, Any] = {"rows": cams.height}
    first = datetime.datetime.combine(common.FIRST_DATE, datetime.time(0, 15), tzinfo=datetime.UTC)
    last = datetime.datetime.combine(
        common.LAST_DATE + datetime.timedelta(days=1), datetime.time(), tzinfo=datetime.UTC
    )
    steps = pl.datetime_range(first, last, interval="15m", time_unit="us", eager=True).alias("time")
    out["expected_steps_per_series"] = steps.len()
    out["rows_per_series"] = {
        r["series_id"]: r["len"] for r in cams.group_by("series_id").len().to_dicts()
    }
    out["duplicate_keys"] = int(
        cams.select(pl.struct("series_id", "time").is_duplicated().sum()).item()
    )
    out["null_counts"] = {c: int(cams[c].null_count()) for c in CAMS_LIMITS}
    out["out_of_range"] = {
        c: int(cams.filter((pl.col(c) < lo) | (pl.col(c) > hi)).height)
        for c, (lo, hi) in CAMS_LIMITS.items()
    }
    out["min_max"] = {c: [cams[c].min(), cams[c].max()] for c in CAMS_LIMITS}
    out["weight_present_min"] = cams["weight_present"].min()
    france = cams.filter(pl.col("series_id") == "FR").sort("time")
    out["hour_of_day_FR_utc"] = (
        france.with_columns(hour=pl.col("time").dt.hour(), minute=pl.col("time").dt.minute())
        .group_by("hour", "minute")
        .agg(pl.col("ghi_w_m2").mean(), pl.col("clear_sky_ghi_w_m2").mean())
        .sort("hour", "minute")
        .to_dicts()
    )
    out["internal_consistency"] = {
        "beam_plus_diffuse_minus_global_mean_abs_w_m2": common.scalar(
            frame=france,
            expression=(pl.col("bhi_w_m2") + pl.col("dhi_w_m2") - pl.col("ghi_w_m2")).abs().mean(),
        ),
        "ghi_above_clear_sky_by_100_share": common.scalar(
            frame=france,
            expression=(pl.col("ghi_w_m2") > pl.col("clear_sky_ghi_w_m2") + 100).mean(),
        ),
    }
    # Hourly mean of the four 15-minute steps that end in the hour (t - 45 min ... t).
    hourly = (
        france.with_columns(
            hour_end=pl.col("time").dt.offset_by("-1us").dt.truncate("1h").dt.offset_by("1h")
        )
        .group_by("hour_end")
        .agg(pl.col("ghi_w_m2").mean().alias("cams_ghi_w_m2"), pl.len().alias("steps"))
        .filter(pl.col("steps") == 4)
        .rename({"hour_end": "time"})
        .sort("time")
    )
    reference = era5.filter(pl.col("series_id") == "FR").select("time", "ssrd_w_m2")
    shifts: dict[str, Any] = {}
    for shift in (-2, -1, 0, 1, 2):
        joined = hourly.with_columns(pl.col("time").dt.offset_by(f"{shift}h")).join(
            reference, on="time"
        )
        gap = joined.select((pl.col("cams_ghi_w_m2") - pl.col("ssrd_w_m2")).alias("d")).drop_nulls()
        shifts[str(shift)] = {
            "mean_abs_w_m2": common.scalar(frame=gap, expression=pl.col("d").abs().mean()),
            "bias_w_m2": common.scalar(frame=gap, expression=pl.col("d").mean()),
            "rows": gap.height,
        }
    out["hourly_cams_minus_era5_by_shift_hours_FR"] = shifts
    joined = hourly.join(reference, on="time").with_columns(
        month=pl.col("time").dt.truncate("1mo"),
        difference=pl.col("cams_ghi_w_m2") - pl.col("ssrd_w_m2"),
    )
    by_month = (
        joined.group_by("month")
        .agg(
            pl.col("difference").mean().alias("bias_w_m2"),
            pl.col("difference").abs().mean().alias("mad_w_m2"),
            pl.col("cams_ghi_w_m2").mean().alias("cams_mean_w_m2"),
            pl.col("ssrd_w_m2").mean().alias("era5_mean_w_m2"),
        )
        .sort("month")
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_month.write_parquet(OUT_DIR / "cams_minus_era5_ssrd_by_month.parquet")
    daylight = joined.filter(pl.col("ssrd_w_m2") > 10)
    out["daylight_mean_abs_w_m2_FR"] = common.scalar(
        frame=daylight, expression=pl.col("difference").abs().mean()
    )
    out["daylight_bias_w_m2_FR"] = common.scalar(
        frame=daylight, expression=pl.col("difference").mean()
    )
    out["months_over_60_w_m2_mad"] = int((by_month["mad_w_m2"] > 60).sum())
    return out


def main() -> None:
    """Parse the command line, run the checks, and write `validation.json`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--era5-only", action="store_true")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {}
    table = pl.read_parquet(ERA5_TABLE)
    result["era5_table"] = check_era5_table(table=table)
    monthly = monthly_anomaly_table(table=table)
    monthly.write_parquet(OUT_DIR / "era5_france_monthly_anomalies.parquet")
    result["era5_monthly_anomaly_extremes"] = {
        c: monthly.sort(pl.col(f"{c}_anomaly").abs(), descending=True)
        .head(3)
        .select("month", f"{c}_anomaly")
        .to_dicts()
        for c in VALUE_COLUMNS
    }
    france = table.filter(pl.col("series_id") == "FR").sort("time")
    sun = france_solar_position(stamps=france["time"])
    solar = france.join(sun, on="time")
    result["era5_solar_geometry"] = {
        "ssrd_positive_while_sun_below_horizon_hours": int(
            solar.filter((pl.col("elevation_deg") < -3) & (pl.col("ssrd_w_m2") > 5)).height
        ),
        "ssrd_above_extraterrestrial_by_50_w_m2_hours": int(
            solar.filter(
                pl.col("ssrd_w_m2") > pl.col("extraterrestrial_horizontal_w_m2") + 50
            ).height
        ),
        "largest_ssrd_excess_over_extraterrestrial_w_m2": common.scalar(
            frame=solar,
            expression=(pl.col("ssrd_w_m2") - pl.col("extraterrestrial_horizontal_w_m2")).max(),
        ),
    }
    started = time.monotonic()
    pl.scan_parquet(ERA5_TABLE).filter(pl.col("series_id") == "FR").collect()
    result["era5_table_query_seconds"] = time.monotonic() - started
    result["era5_table_bytes"] = ERA5_TABLE.stat().st_size
    result["stations_comparison"] = compare_with_stations(table=table)
    if not args.era5_only:
        result["cams"] = check_cams(era5=table)
        result["cams_table_bytes"] = CAMS_TABLE.stat().st_size
    path = OUT_DIR / "validation.json"
    path.write_text(json.dumps(result, indent=2, default=str))
    _LOG.info("wrote %s", path)
    era5_record = result["era5_table"]
    failures = []
    if era5_record["missing_series_hours"]:
        failures.append("missing ERA5 series-hours")
    if era5_record["duplicate_keys"]:
        failures.append("duplicate ERA5 keys")
    if era5_record["rows"] != era5_record["rows_expected"]:
        failures.append("ERA5 row count")
    if any(era5_record["out_of_range"].values()):
        failures.append("ERA5 values out of range")
    lags = result["stations_comparison"]["mad_by_alignment_lag_hours_FR"]
    if min(lags, key=lambda k: lags[k]) not in {"0", "-1"}:
        failures.append("station alignment minimum is not at lag 0 or -1")
    if not args.era5_only:
        cams_record = result["cams"]
        if cams_record["duplicate_keys"] or any(cams_record["out_of_range"].values()):
            failures.append("CAMS duplicates or out-of-range values")
        shifts = cams_record["hourly_cams_minus_era5_by_shift_hours_FR"]
        if min(shifts, key=lambda k: shifts[k]["mean_abs_w_m2"]) != "0":
            failures.append("CAMS hour alignment minimum is not at shift 0")
    if failures:
        raise SystemExit(f"VALIDATION FAILED: {failures}")


if __name__ == "__main__":
    main()
