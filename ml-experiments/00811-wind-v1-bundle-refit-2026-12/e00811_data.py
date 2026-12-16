"""Build experiment 811's cases, and a refit's training and target frames, from the merged tables.

The cases are experiment 745's, as `e00745_wind_fit.load_cases` builds them, with no idle mask: arm
R trains on raw power. A refit trains on the cases whose run stamp and valid time are both before
the refit, and forecasts the 672 half-hours from 12:00 UTC of each run of the following month.
"""

import os
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00666_wind_fit as old  # ty: ignore[import-not-found]
import e00811_common as paths
import polars as pl
from studies.power import scan_power

paths.require_attributes(
    required={
        common: ("capacity_before", "RUN_TO_ORIGIN_HOURS", "RUN_TO_PUBLICATION_HOURS"),
        old: ("KEYS", "WEATHER", "next_month"),
    }
)


def load_cases(*, sites: pl.DataFrame, folder: Path) -> pl.DataFrame:
    """Return every case with its summaries, lead, and raw normalised reading, with no mask.

    Args:
        sites: The wind farms (`wind_sites()`), with `site`, `time_series_id`, and capacity.
        folder: The folder of one parquet per farm (`e00811_common.features_dir`).

    Returns:
        One row per farm, run, and valid time, with `actual_norm` (the reading over the farm's
        stored effective capacity, null where no reading exists) and `lead_hours` (from the run's
        09:00 UTC stamp).
    """
    features = pl.concat(
        [pl.read_parquet(folder / f"{s}.parquet") for s in sites["site"].to_list()]
    ).join(sites.select("time_series_id", "site", "effective_capacity_mw"), on="time_series_id")
    names = [*old.WEATHER, "pl_mean", "pl_sd"]
    missing = sum(features[n].null_count() + features[n].is_nan().sum() for n in names)
    if missing:
        msg = f"{missing} cases have no member summaries"
        raise ValueError(msg)
    power = (
        scan_power()
        .filter(pl.col("time_series_id").is_in(sites["time_series_id"].to_list()))
        .select("time_series_id", valid_time="time", power="power")
        .collect()
    )
    return (
        features.join(power, on=["time_series_id", "valid_time"], how="left", validate="m:1")
        .with_columns(
            actual_norm=pl.col("power") / pl.col("effective_capacity_mw"),
            lead_hours=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_minutes()
            / 60.0,
        )
        .sort("site", *old.KEYS)
    )


def capacities(*, sites: pl.DataFrame, refit: datetime) -> dict[str, dict[str, float]]:
    """Return each farm's capacity record (`old_mw`, `new_mw`, `ratio`) at `refit`."""
    return {
        row["site"]: common.capacity_before(
            time_series_id=row["time_series_id"], refit=refit, old_mw=row["effective_capacity_mw"]
        )
        for row in sites.iter_rows(named=True)
    }


def refit_frames(
    *, frame: pl.DataFrame, sites: pl.DataFrame, refit: datetime, max_valid: datetime | None = None
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, dict[str, float]]]:
    """Return a refit's training frame, target frame, and capacities.

    Args:
        frame: The output of `load_cases`.
        sites: The wind farms.
        refit: The refit time; every training case's run stamp and valid time are before it.
        max_valid: When given, the target keeps only valid times at or before this instant.

    Returns:
        The training frame with `target` (the reading over `new_mw`), the target frame (the 672
        half-hours from 12:00 UTC of each run of the month from the refit), and the capacities.
    """
    cap = capacities(sites=sites, refit=refit)
    names = sites["site"].to_list()
    scale = pl.col("site").replace_strict(
        {f: cap[f]["ratio"] for f in names}, return_dtype=pl.Float64
    )
    train = frame.filter(
        (pl.col("power_fcst_init_time") < refit)
        & (pl.col("valid_time") < refit)
        & pl.col("actual_norm").is_finite()
    ).with_columns(target=pl.col("actual_norm") / scale)
    if train.height == 0:
        msg = f"refit {refit:%Y-%m-%d}: no training cases"
        raise ValueError(msg)
    last_train = train.select(pl.col("valid_time").max()).item()
    last_stamp = train.select(pl.col("power_fcst_init_time").max()).item()
    if not (last_train < refit and last_stamp < refit):
        msg = (
            f"refit {refit:%Y-%m-%d}: a training case is valid at {last_train} "
            f"or stamped {last_stamp}"
        )
        raise AssertionError(msg)
    first_valid = pl.col("power_fcst_init_time") + timedelta(
        hours=common.RUN_TO_ORIGIN_HOURS - common.RUN_TO_PUBLICATION_HOURS
    )
    upper = old.next_month(day=refit)
    target = frame.filter(
        (pl.col("power_fcst_init_time") >= refit)
        & (pl.col("power_fcst_init_time") < upper)
        & (pl.col("valid_time") >= first_valid)
        & (pl.col("valid_time") < first_valid + timedelta(days=14))
    )
    if max_valid is not None:
        target = target.filter(pl.col("valid_time") <= max_valid)
    if target.height == 0:
        msg = f"refit {refit:%Y-%m-%d}: no target cases"
        raise ValueError(msg)
    return train, target, cap
