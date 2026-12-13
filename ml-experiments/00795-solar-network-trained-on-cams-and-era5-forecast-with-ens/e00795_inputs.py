"""Build experiment 795's analysis-weather tables: 791's with irradiance from 15-minute CAMS.

Each farm's table is experiment 791's analysis half-hour table (`ANALYSIS_791_DIR`, 2024-03-31 to
2026-10-31 23:00, the 11 inputs of `e00795_common.COLUMNS`) with three columns replaced:

- **`ghi_mean`** is the mean of the farm's two 15-minute CAMS rows that end at the half-hour's stamp
  minus 15 minutes and at the stamp (the stamp is the end of the half-hour), in W m-2.
- **`pl_mean` and `cell_mean`** are experiment 666's `physics_lite` on that irradiance and the
  table's own temperature and wind (the Faiman cell temperature and the physics-lite power).

Every other column is kept as experiment 791 built it. The 15-minute CAMS is the shared file (to
2026-07-01 00:00) and the extension of `e00795_fetch_cams15.py` (from 2026-07-01 00:15). The script
raises when a half-hour lacks either 15-minute row, and prints the mean absolute difference
between the new and the old irradiance on daylight half-hours.

    PYTHONPATH=<folders of experiments 666, 791, and 795> .venv/bin/python e00795_inputs.py
"""

import os
import sys
from datetime import timedelta

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_solar_inputs as old
import e00795_common as paths
import polars as pl
from studies.pv_dataset import pv_sites

STEP: timedelta = timedelta(minutes=15)


def cams_half_hourly(*, site: str) -> pl.DataFrame:
    """Return the farm's 15-minute CAMS irradiance averaged to half-hour end stamps.

    Args:
        site: The farm label.

    Returns:
        One row per half-hour stamp with `time` and `ghi_15`, the mean of the two 15-minute values
        ending at the stamp minus 15 minutes and at the stamp.

    Raises:
        ValueError: If a 15-minute value is null or a stamp is duplicated across the two files.
    """
    pieces = [
        pl.read_parquet(path).filter(pl.col("site") == site).select("time", "ghi_w_m2")
        for path in (paths.CAMS_SHARED_PATH, paths.CAMS_EXTENSION_PATH)
    ]
    fifteen = pl.concat(pieces).sort("time")
    if fifteen["time"].is_duplicated().any():
        msg = f"farm {site}: a 15-minute stamp appears in both CAMS files"
        raise ValueError(msg)
    if fifteen["ghi_w_m2"].null_count():
        msg = f"farm {site}: {fifteen['ghi_w_m2'].null_count()} null 15-minute irradiance values"
        raise ValueError(msg)
    previous = fifteen.select(
        (pl.col("time") + STEP).alias("time"), pl.col("ghi_w_m2").alias("ghi_previous")
    )
    joined = fifteen.join(previous, on="time", how="left").filter(
        pl.col("time").dt.minute().is_in([0, 30])
    )
    return joined.select("time", ghi_15=(pl.col("ghi_w_m2") + pl.col("ghi_previous")) / 2.0)


def rebuild(*, site: str) -> tuple[pl.DataFrame, float]:
    """Return the farm's new table and the mean absolute irradiance change on daylight rows."""
    table = pl.read_parquet(paths.ANALYSIS_791_DIR / f"{site}.parquet")
    merged = table.join(cams_half_hourly(site=site), on="time", how="left", validate="1:1")
    if merged["ghi_15"].null_count():
        msg = f"farm {site}: {merged['ghi_15'].null_count()} half-hours lack 15-minute CAMS values"
        raise ValueError(msg)
    ghi = merged["ghi_15"].to_numpy()
    power, cell = old.physics_lite(
        ghi=ghi, temp=merged["temp_mean"].to_numpy(), wind=merged["wind_mean"].to_numpy()
    )
    daylight = merged["elevation_deg"] >= paths.MIN_ELEVATION_DEG
    change = float((merged["ghi_15"] - merged["ghi_mean"]).abs().filter(daylight).to_numpy().mean())
    rebuilt = merged.with_columns(
        ghi_mean=pl.col("ghi_15"), pl_mean=pl.Series(power), cell_mean=pl.Series(cell)
    ).drop("ghi_15")
    return rebuilt.select(table.columns), change


def main() -> None:
    """Write one table per farm to `ANALYSIS_DIR`, skipping tables that exist."""
    paths.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    for site in pv_sites()["site"].to_list():
        out = paths.ANALYSIS_DIR / f"{site}.parquet"
        if out.exists():
            print(f"farm {site}: exists", flush=True)
            continue
        table, change = rebuild(site=site)
        tmp = out.with_suffix(".tmp")
        table.write_parquet(tmp)
        tmp.rename(out)
        print(
            f"farm {site}: {table.height:,} half-hours; mean absolute change of ghi_mean on "
            f"daylight rows {change:.2f} W/m2",
            flush=True,
        )


if __name__ == "__main__":
    paths.guarded_main(main)
    sys.exit(0)
