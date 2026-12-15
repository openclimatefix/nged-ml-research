"""Climatology tables for the wind farms, from experiment 785's `climatology()` function.

Experiment 785's `main()` hard-codes `pv_sites()` and a one-day cut-off, so only its
`climatology()` function is reused. The cut-off here is the refit time, which is also the training
cut-off recorded in the manifest. A table holds 12 months times 48 half-hours of the 13 delivery
levels in MW, from every valid time from 2024-04-01 (experiment 666's first valid time).
"""

import os
from datetime import UTC, datetime
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00785_climatology as clim  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00811_common as paths
import numpy as np
import polars as pl
from studies.power import scan_power

paths.require_attributes(required={clim: ("climatology", "LEVEL_COLUMNS")})

FIRST_TIME: Final[datetime] = datetime(2024, 4, 1, tzinfo=UTC)
CELLS: Final[int] = 12 * 48


def farm_table(*, time_series_id: int, refit: datetime) -> pl.DataFrame:
    """Return one farm's climatology table, from readings before `refit`.

    Args:
        time_series_id: The farm's series.
        refit: The refit time, which is the cut-off (exclusive).

    Returns:
        One row per month and half-hour with `n` and the 13 levels in MW.
    """
    power = (
        scan_power()
        .filter(
            (pl.col("time_series_id") == time_series_id)
            & (pl.col("time") >= FIRST_TIME)
            & (pl.col("time") < refit)
            & pl.col("power").is_not_null()
        )
        .select("time", "power")
        .collect()
    )
    table = clim.climatology(power=power)
    if table.height != CELLS or not np.isfinite(table.select(clim.LEVEL_COLUMNS).to_numpy()).all():
        msg = f"series {time_series_id}: {table.height} cells, or a non-finite level"
        raise ValueError(msg)
    return table


def fractions(*, frame: pl.DataFrame, table: pl.DataFrame, new_mw: float) -> np.ndarray:
    """Return the climatology quantiles for `frame`'s rows, as fractions of `new_mw`, sorted."""
    keyed = frame.select(
        month=pl.col("valid_time").dt.month().cast(pl.Int8),
        half_hour=(
            (pl.col("valid_time").dt.hour() * 2 + pl.col("valid_time").dt.minute() // 30 - 1) % 48
        ).cast(pl.Int8),
    ).join(table, on=["month", "half_hour"], how="left")
    values = keyed.select(clim.LEVEL_COLUMNS).to_numpy().astype(np.float64) / new_mw
    return np.sort(np.clip(values, 0.0, paths.CAP), axis=1)
