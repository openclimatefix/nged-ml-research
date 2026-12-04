"""Post hoc check: do the area-mean and home-cell ENS shortwave differ once the cycles are removed?

The pre-registered stop rule of experiment 749 compares raw midday shortwave, which carries the
daily and seasonal cycle. This check, written after the stop rule fired, removes each GSP's
month-by-half-hour mean from both series and from PV_Live's load factor (ex post), and reports per
GSP and lead day: the raw and anomaly correlations of area and home cell, the root-mean-square gap
in W per square metre, and each series' anomaly correlation with PV_Live's. It reads origins from
2025-11-01 and valid times before 2026-07-01, on the half-hours ending 09:00 to 15:30 UTC.

Run:

    .venv/bin/python \
        ml-experiments/00749-gsp-weather-over-the-served-area/e00749_posthoc_anomaly.py
"""

import datetime as dt
from typing import Final

import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

DATA: Final = ML_EXPERIMENTS_DATA_DIR / "00749-gsp-weather-over-the-served-area"
FIRST_INIT: Final[str] = "2025-11-01"
CUTOFF: Final = dt.datetime(2026, 7, 1, tzinfo=dt.UTC)
PVLIVE_TO_SERIES: Final[dict[int, int]] = {24: 28, 298: 27}


def main() -> None:
    """Print the post hoc anomaly table and write it beside the descriptive check."""
    files = [
        path
        for path in sorted((DATA / "inputs" / "ens_runs").glob("init=*.parquet"))
        if FIRST_INIT <= path.stem.removeprefix("init=") < CUTOFF.date().isoformat()
    ]
    ens = (
        pl.scan_parquet(files)
        .select("time_series_id", "kind", "origin_us", "valid_us", "shortwave")
        .with_columns(
            valid=pl.from_epoch("valid_us", time_unit="us").dt.replace_time_zone("UTC"),
            origin=pl.from_epoch("origin_us", time_unit="us").dt.replace_time_zone("UTC"),
        )
        # The scored window starts 3 hours after the native origin (relabelled 12:00 UTC).
        .with_columns(lead_day=((pl.col("valid") - pl.col("origin")).dt.total_hours() - 3) // 24)
        .filter(pl.col("valid") < CUTOFF, pl.col("valid").dt.hour().is_between(9, 15))
        .collect()
    )
    wide = ens.pivot(
        on="kind", index=["time_series_id", "origin_us", "valid", "lead_day"], values="shortwave"
    ).with_columns(
        month=pl.col("valid").dt.month(),
        half_hour=pl.col("valid").dt.hour() * 2 + pl.col("valid").dt.minute() // 30,
    )
    cell = ("time_series_id", "month", "half_hour")
    pvlive = (
        pl.read_parquet(DATA / "pvlive" / "pvlive_gsp.parquet")
        .with_columns(
            time_series_id=pl.col("gsp_id").replace_strict(PVLIVE_TO_SERIES).cast(pl.Int32),
            load_factor=pl.col("generation_mw") / pl.col("capacity_mwp"),
        )
        .select("time_series_id", pl.col("datetime_gmt").alias("valid"), "load_factor")
    )
    wide = wide.join(pvlive, on=["time_series_id", "valid"], how="left").with_columns(
        (pl.col(name) - pl.col(name).mean().over(cell)).alias(f"{name}_anomaly")
        for name in ("area", "home", "load_factor")
    )
    table = (
        wide.group_by("time_series_id", pl.col("lead_day").clip(0, 3).alias("lead_day_capped"))
        .agg(
            raw_correlation=pl.corr("area", "home"),
            anomaly_correlation=pl.corr("area_anomaly", "home_anomaly"),
            rms_gap_w_m2=(pl.col("area") - pl.col("home")).pow(2).mean().sqrt(),
            home_anomaly_sd_w_m2=pl.col("home_anomaly").std(),
            pvlive_correlation_area=pl.corr("area_anomaly", "load_factor_anomaly"),
            pvlive_correlation_home=pl.corr("home_anomaly", "load_factor_anomaly"),
            rows=pl.len(),
        )
        .sort("time_series_id", "lead_day_capped")
        .with_columns(label=pl.lit("post hoc; PV_Live ex post"))
    )
    with pl.Config(tbl_cols=-1, tbl_rows=-1, float_precision=4):
        print(table)
    table.write_parquet(DATA / "describe" / "posthoc_anomaly.parquet")


if __name__ == "__main__":
    main()
