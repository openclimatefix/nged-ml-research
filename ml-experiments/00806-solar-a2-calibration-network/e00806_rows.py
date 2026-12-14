"""Build experiment 806's calibration rows: A2's stored quantiles joined to the scored rows.

One row is one daylight half-hour of one farm on one 00 UTC run. The rows are experiment 792's
scored rows (`e00792_score.base_rows`: sun at least 5 degrees up, observed power present, the data
gap dropped) for the 25 origin months 2024-10 to 2026-11, joined to the seed-averaged A2 quantiles
of the refit of the run's own month (experiment 795's fits for 2025-08 onwards, the extra refits of
this experiment before that) and to the four ENS standard deviations of the run.

Every input of a row is known at the row's origin: the A2 quantiles are the network's forecast
from the origin's ENS, the standard deviations are the ENS members of the same run, and the lead
and the sun elevation need no data. The columns that carry a value of the future are `actual` (the
target) and `cap_mw`, which only scale the target.
"""

from datetime import date, datetime, timedelta
from typing import Final

import e00792_common as p792
import e00792_score as e792
import e00795_score as e795
import e00806_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

KEYS: Final[list[str]] = paths.KEYS
ALL_REFITS: Final[tuple[datetime, ...]] = (*paths.EXTRA_REFITS, *paths.REFITS_795)
ALL_MONTHS: Final[tuple[date, ...]] = tuple(r.date() for r in ALL_REFITS)
INPUT_COLUMNS: Final[tuple[str, ...]] = (
    "q50_frac",
    *(f"off_{q}" for q in paths.QUANTILES if q != "q50"),
    *paths.SPREAD_COLUMNS,
    "lead_scaled",
    "elevation_deg",
    "doy_sin",
    "doy_cos",
)
"""The 19 input columns of the calibrator, in order."""
MONTH_COLUMNS: Final[tuple[str, ...]] = ("doy_sin", "doy_cos")


def a2_table(*, refit: datetime, seeds: list[int]) -> pl.DataFrame:
    """Return the seed-averaged A2 quantiles of one refit's own month of runs."""
    root = paths.EXTRA_FIT_DIR if refit in paths.EXTRA_REFITS else None
    if root is None:
        return e795.served(family="A2", refit=refit, seeds=seeds)
    return e795.served(family="A2", refit=refit, seeds=seeds, root=root)


def spread_table(*, sites: list[str]) -> pl.DataFrame:
    """Return the four ENS standard deviations of every run and half-hour of the farms."""
    return pl.concat(
        [
            pl.read_parquet(
                p792.input_path(site=site), columns=[*KEYS, *paths.SPREAD_COLUMNS]
            ).with_columns(pl.col("time_series_id").cast(pl.Int8))
            for site in sites
        ]
    )


def calibration_rows(
    *, refits: tuple[datetime, ...] | list[datetime], sites: list[str], seeds: list[int]
) -> pl.DataFrame:
    """Return the scored rows of the origin months with A2's quantiles and the ENS spreads.

    Args:
        refits: The first days of the origin months.
        sites: The farms.
        seeds: The A2 seeds to average.

    Returns:
        The rows of `e00792_score.base_rows` with `new_mw`, `mean_mw`, the 11 quantiles in MW, and
        the four spread columns, sorted by the row keys.

    Raises:
        ValueError: If a scored row has no A2 forecast, or an input is null or NaN.
    """
    rows = e792.base_rows(refits=list(refits), sites=sites)
    served = pl.concat([a2_table(refit=r, seeds=seeds) for r in refits])
    joined = (
        rows.join(served, on=KEYS, how="left", validate="1:1")
        .join(spread_table(sites=sites), on=KEYS, how="left", validate="1:1")
        .sort(KEYS)
    )
    for column in ("new_mw", "q50", *paths.SPREAD_COLUMNS):
        bad = joined.select(
            (pl.col(column).is_null() | pl.col(column).is_nan()).sum().alias("n")
        ).item()
        if bad:
            msg = f"{bad} scored rows have a null or NaN {column}"
            raise ValueError(msg)
    return joined


def feature_frame(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return the 19 input columns (before standardising) of the rows, as plain floats."""
    nm = pl.col("new_mw")
    doy = pl.col("time").dt.ordinal_day().cast(pl.Float64) * (2.0 * np.pi / 366.0)
    return rows.select(
        q50_frac=pl.col("q50") / nm,
        **{f"off_{q}": (pl.col(q) - pl.col("q50")) / nm for q in paths.QUANTILES if q != "q50"},
        **{c: pl.col(c) for c in paths.SPREAD_COLUMNS},
        lead_scaled=pl.col("lead_hours") / paths.MAX_LEAD_HOURS,
        elevation_deg=pl.col("elevation_deg"),
        doy_sin=doy.sin(),
        doy_cos=doy.cos(),
    ).cast(pl.Float64)


def columns_for(*, use_month: bool, use_spread: bool) -> list[str]:
    """Return the input columns an arm reads, in the table's order."""
    return [
        c
        for c in INPUT_COLUMNS
        if (use_month or c not in MONTH_COLUMNS) and (use_spread or c not in paths.SPREAD_COLUMNS)
    ]


def split_fold(
    *, rows: pl.DataFrame, fold_month: date, late_only: bool
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Return the training, stopping, and test rows of one fold.

    The training pool holds rows whose run is in an earlier month than the fold's and whose valid
    time is before the fold's refit minus one day. The stopping rows are the pool's last 61 days of
    valid time, and the training rows are the rest of the pool.

    Args:
        rows: The calibration rows of every month.
        fold_month: The first day of the scored origin month.
        late_only: True to keep only rows from refits with at least 10 months of history.

    Returns:
        The training rows, the stopping rows, and the test rows (the runs of the fold's month).

    Raises:
        ValueError: If a late-only fold has fewer than six months of rows.
    """
    refit = paths.month_start(month=fold_month)
    last_valid = refit - timedelta(days=paths.REFIT_GAP_DAYS)
    stop_start = last_valid - timedelta(days=paths.STOP_WINDOW_DAYS)
    pool = rows.filter((pl.col("month_start") < fold_month) & (pl.col("time") < last_valid))
    if late_only:
        pool = pool.filter(pl.col("month_start") >= paths.LATE_FIRST_REFIT.date())
        months = pool["month_start"].n_unique()
        if months < paths.MIN_LATE_MONTHS:
            msg = f"fold {fold_month}: only {months} months of mature-refit rows"
            raise ValueError(msg)
    train = pool.filter(pl.col("time") < stop_start)
    stop = pool.filter(pl.col("time") >= stop_start)
    test = rows.filter(pl.col("month_start") == fold_month)
    return train, stop, test


def all_sites() -> list[str]:
    """Return the six solar farms' site names."""
    return pv_sites()["site"].to_list()
