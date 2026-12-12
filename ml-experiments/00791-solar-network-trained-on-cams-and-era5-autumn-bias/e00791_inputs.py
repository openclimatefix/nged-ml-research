"""Build experiment 791's analysis-weather inputs: one row per farm and half-hour.

Each farm's table holds the 11 inputs of `e00791_common.COLUMNS` for every half-hour from
2024-03-31 to 2026-10-31 23:00 (the end stamp of the half-hour), built from estimates of past
weather alone:

- **Irradiance** is the farm's CAMS hourly mean (the hour ending at its stamp), spread over the two
  half-hours of the hour by the half-hour's cosine of the zenith over the hour's mean cosine, and
  capped at the service's clear-sky value in the same proportion. Where the hour's mean cosine is
  under 0.02 the hour's value is used as it is.
- **Temperature, wind speed, dew point, pressure, and precipitation** are ERA5 values at the
  farm's nearest of the 20 grid cells, linearly interpolated to the half-hour's end stamp (the mean
  of the two hourly values for a stamp at half past the hour), as production's upsampler does for
  continuous ENS fields. Temperature is the Open-Meteo frame of `studies.pv_dataset`; the other
  four come from `e00791_fetch_era5.py`. Precipitation is converted from mm per hour to a rate in
  kg m-2 s-1 and pressure from hPa to Pa, the units of the ENS table, so that a network sees one
  unit in training and in the ENS-fed scoring.
- **Relative humidity** is the Magnus formula of arm PM on the temperature and dew point; the
  physics-lite power and Faiman cell temperature are experiment 666's `physics_lite`; the sun's
  elevation and azimuth come from experiment 666's `sun_grid`, which arm PM also uses.

Where the main CAMS or ERA5 file and an extension file overlap, the main file wins and the largest
difference is printed. Every hour of the span must be present, or the script raises.

    PYTHONPATH=<folder of experiment 666> .venv/bin/python ml-experiments/00791-*/e00791_inputs.py
"""

import os
import sys
from datetime import UTC, datetime, timedelta
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_solar_inputs as old
import e00791_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites
from studies.sources import CAMS_SITE_POINTS_DIR, ERA5_SITE_POINTS_DIR

from studies import pv_dataset

FIRST_STAMP: Final[datetime] = datetime(2024, 3, 31, 0, 30, tzinfo=UTC)
MIN_MEAN_COSINE: Final[float] = 0.02
SECONDS_PER_HOUR: Final[float] = 3600.0
PASCAL_PER_HPA: Final[float] = 100.0
"""ERA5 here is in mm per hour and hPa; the ENS table holds a rate in kg m-2 s-1 and Pa."""
HOUR: Final[timedelta] = timedelta(hours=1)
CELL_KEYS: Final[list[str]] = ["latitude", "longitude"]


def _union(*, files: list[str], keys: list[str]) -> tuple[pl.DataFrame, float]:
    """Return the files' rows with the first file winning an overlap, and the largest difference."""
    frames = [pl.read_parquet(f).with_columns(_rank=pl.lit(i)) for i, f in enumerate(files)]
    both = pl.concat(frames, how="diagonal_relaxed")
    value_columns = [
        c for c in both.columns if c not in {*keys, "_rank"} and both[c].dtype.is_float()
    ]
    first = both.filter(pl.col("_rank") == 0)
    worst = 0.0
    for later in frames[1:]:
        joined = first.join(later, on=keys, suffix="_late")
        for c in value_columns:
            if f"{c}_late" in joined.columns and joined.height:
                diff = (joined[c] - joined[f"{c}_late"]).abs().to_numpy()
                worst = max(worst, float(np.nanmax(diff)) if diff.size else 0.0)
    merged = both.sort("_rank").unique(subset=keys, keep="first", maintain_order=True)
    return merged.drop("_rank").sort(keys), worst


def hourly_table(*, site: str, latitude: float, longitude: float) -> pl.DataFrame:
    """Return the farm's hourly analysis weather, one row per hour-ending stamp."""
    cams_files = [str(f) for f in sorted(CAMS_SITE_POINTS_DIR.glob("beam_diffuse_cams*.parquet"))]
    main_cams = str(CAMS_SITE_POINTS_DIR / "beam_diffuse_cams.parquet")
    cams_files = [main_cams, *[f for f in cams_files if f != main_cams]]
    cams, cams_worst = _union(files=cams_files, keys=["site", "time"])
    cams = cams.filter(pl.col("site") == site).select(
        "time", "ghi_w_m2", "clear_sky_ghi_w_m2", "reliability"
    )
    om_main = str(ERA5_SITE_POINTS_DIR / "beam_diffuse_open_meteo.parquet")
    om_files = [
        om_main,
        *[
            f
            for f in sorted(
                [str(f) for f in ERA5_SITE_POINTS_DIR.glob("beam_diffuse_open_meteo*.parquet")]
            )
            if f != om_main
        ],
    ]
    om, om_worst = _union(files=om_files, keys=["time", *CELL_KEYS])
    extra = pl.concat([pl.read_parquet(f) for f in sorted(paths.ERA5_EXTRA_DIR.glob("*.parquet"))])
    sites = pl.DataFrame({"latitude": [latitude], "longitude": [longitude]})
    cell = pv_dataset.nearest_era5_cell(sites=sites, era5=om).row(0, named=True)
    at_cell = (pl.col("latitude") == cell["cell_latitude"]) & (
        pl.col("longitude") == cell["cell_longitude"]
    )
    weather = (
        om.filter(at_cell)
        .select("time", "temp_c")
        .join(extra.filter(at_cell).drop(CELL_KEYS), on="time", how="inner")
    )
    print(
        f"farm {site}: CAMS overlap largest difference {cams_worst:.3g}, Open-Meteo overlap "
        f"{om_worst:.3g}",
        flush=True,
    )
    return cams.join(weather, on="time", how="inner").sort("time")


def half_hours(*, hourly: pl.DataFrame, latitude: float, longitude: float) -> pl.DataFrame:
    """Return the 11 inputs for every half-hour stamp from `FIRST_STAMP` to `LAST_VALID`."""
    grid = old.sun_grid(latitude=latitude, longitude=longitude).filter(
        (pl.col("time") >= FIRST_STAMP) & (pl.col("time") <= paths.LAST_VALID)
    )
    grid = grid.with_columns(
        hour_end=(pl.col("time") - timedelta(microseconds=1)).dt.truncate("1h") + HOUR
    ).with_columns(mean_cos=pl.col("cosine").mean().over("hour_end"))
    on_hour = pl.col("time") == pl.col("hour_end")
    previous = hourly.select(
        pl.col("time").alias("prev_end"),
        *[pl.col(c).alias(f"{c}_prev") for c in hourly.columns if c != "time"],
    )
    frame = (
        grid.join(hourly.rename({"time": "hour_end"}), on="hour_end", how="left")
        .with_columns(prev_end=pl.col("hour_end") - HOUR)
        .join(previous, on="prev_end", how="left")
    )
    if frame.select(pl.col("ghi_w_m2").is_null().any()).item():
        msg = "an hour of the span has no analysis weather"
        raise ValueError(msg)
    share = pl.when(pl.col("mean_cos") >= MIN_MEAN_COSINE).then(
        pl.col("cosine") / pl.col("mean_cos")
    )
    ghi_hour = pl.col("ghi_w_m2")
    cap = pl.col("clear_sky_ghi_w_m2") * share
    frame = frame.with_columns(
        ghi=pl.when(share.is_not_null())
        .then(pl.min_horizontal(ghi_hour * share, cap))
        .otherwise(pl.when(pl.col("cosine") > 0.0).then(ghi_hour).otherwise(0.0))
        .clip(lower_bound=0.0)
    )

    def mix(name: str) -> pl.Expr:
        return (
            pl.when(on_hour)
            .then(pl.col(name))
            .otherwise((pl.col(name) + pl.col(f"{name}_prev")) / 2.0)
        )

    frame = frame.with_columns(
        temp=mix("temp_c"),
        dew=mix("dew_point_c"),
        wind=mix("wind_speed_ms"),
        pressure=mix("pressure_hpa"),
        precipitation_out=mix("precipitation_mm"),
    )
    if frame.select(
        pl.any_horizontal(pl.col("temp", "dew", "wind", "pressure").is_null()).any()
    ).item():
        msg = "a half-hour of the span has an interpolated weather value missing"
        raise ValueError(msg)
    ghi = frame["ghi"].to_numpy()
    temp = frame["temp"].to_numpy()
    wind = frame["wind"].to_numpy()
    power, cell = old.physics_lite(ghi=ghi, temp=temp, wind=wind)
    dew = frame["dew"].to_numpy()
    humidity = np.clip(
        100.0 * np.exp(17.625 * dew / (243.04 + dew)) / np.exp(17.625 * temp / (243.04 + temp)),
        0.0,
        100.0,
    )
    azimuth = np.radians(frame["sun_azimuth_deg"].to_numpy())
    return frame.select("time").with_columns(
        ghi_mean=pl.Series(ghi),
        temp_mean=pl.Series(temp),
        wind_mean=pl.Series(wind),
        relative_humidity=pl.Series(humidity),
        precipitation=frame["precipitation_out"] / SECONDS_PER_HOUR,
        pressure_surface=frame["pressure"] * PASCAL_PER_HPA,
        pl_mean=pl.Series(power),
        cell_mean=pl.Series(cell),
        elevation_deg=pl.Series(90.0 - frame["zenith_deg"].to_numpy()),
        azimuth_sin=pl.Series(np.sin(azimuth)),
        azimuth_cos=pl.Series(np.cos(azimuth)),
        reliability=frame["reliability"],
    )


def main() -> None:
    """Write one table per farm to `ANALYSIS_DIR`, skipping tables that exist."""
    paths.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    for row in pv_sites().iter_rows(named=True):
        out = paths.ANALYSIS_DIR / f"{row['site']}.parquet"
        if out.exists():
            print(f"farm {row['site']}: exists", flush=True)
            continue
        hourly = hourly_table(
            site=row["site"], latitude=row["latitude"], longitude=row["longitude"]
        )
        table = half_hours(hourly=hourly, latitude=row["latitude"], longitude=row["longitude"])
        table.write_parquet(out.with_suffix(".tmp"))
        out.with_suffix(".tmp").rename(out)
        print(f"farm {row['site']}: {table.height:,} half-hours", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
    sys.exit(0)
