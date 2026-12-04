# ruff: noqa: E501, E731
"""Experiment 752: cold snaps per heating season from ERA5, mean over the 16 Primaries.

README. A cold day has an ERA5 daily mean at or below 3 degrees C (Europe/London local dates, the
mean over the 16 Primaries). The script prints each run of at least 3 cold days and, per heating
season (1 September to 31 August), the number of runs, of runs of at least 5 days, of cold days, and the
cold-night hours per Primary. It shows how many winters each training stage sees.
PYTHONPATH: source `ml-experiments/00524*/env.sh`. Usage: `python e00752_winters.py`.
"""

import e00752_features as feat
import polars as pl

ERA5 = feat.ERA5_PATH
ids = feat.primaries()["time_series_id"].to_list()
hh = (
    pl.scan_parquet(ERA5)
    .filter(pl.col("time_series_id").is_in(ids))
    .select("valid_time", "time_series_id", "temperature_2m")
    .with_columns(
        local=(pl.col("valid_time") - pl.duration(minutes=15)).dt.convert_time_zone("Europe/London")
    )
    .collect()
)
night = hh.filter((pl.col("local").dt.hour() >= 19) | (pl.col("local").dt.hour() < 6)).with_columns(
    cold=pl.col("temperature_2m") <= 3.0, d=pl.col("local").dt.date()
)
day = (
    hh.with_columns(d=pl.col("local").dt.date())
    .group_by("d")
    .agg(t=pl.col("temperature_2m").mean())
    .sort("d")
    .with_columns(c=pl.col("t") <= 3.0)
    .with_columns(run=(pl.col("c") != pl.col("c").shift(1)).fill_null(True).cum_sum())
)
season = lambda col: (
    pl.when(pl.col(col).dt.month() >= 9)
    .then(pl.col(col).dt.year())
    .otherwise(pl.col(col).dt.year() - 1)
)
runs = (
    day.filter(pl.col("c"))
    .group_by("run")
    .agg(start=pl.col("d").min(), n=pl.len(), tmin=pl.col("t").min())
    .filter(pl.col("n") >= 3)
    .with_columns(season=season("start"))
    .sort("start")
)
print(runs)
cn = night.group_by(season("d").alias("season")).agg(
    cold_night_hours=pl.col("cold").sum() / pl.col("time_series_id").n_unique()
)
summary = (
    runs.group_by("season")
    .agg(snaps=pl.len(), long_snaps=(pl.col("n") >= 5).sum(), snap_days=pl.col("n").sum())
    .join(cn, on="season", how="full", coalesce=True)
    .sort("season")
)
print(summary)
