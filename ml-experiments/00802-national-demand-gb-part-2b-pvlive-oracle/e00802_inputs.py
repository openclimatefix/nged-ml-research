"""Experiment 802: the oracle's input columns, the placebo shuffle, and the look-ahead audit.

PV_Live's half-hourly generation (`e00802_fetch_pv_live.py`) becomes two hourly columns per series:

- `pv_live_generation_mw`: the mean generation of the two half-hours of the target hour, in MW;
- `pv_live_load_factor`: that mean divided by the mean `capacity_mwp` of the same half-hours.

The national series (`GB`) reads PV_Live's national area, and each GSP group reads its own licence
area. Both columns are post-origin by design: they hold what happened in the target hour, which no
forecast knows at 09:00 UTC on the day before. `add_pv_live` joins them to a rows table of
experiment 799, and `placebo_donors` gives the placebo arm another date's values instead.

`audit_oracle_rows` is the look-ahead check of this experiment: it proves that the oracle rows
equal experiment 799's rows in every other column, that no PV_Live column is missing, and that
every lag the expected-input table reads for the PV_Live columns ends by the measured cutoff.
"""

import random
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Final

import polars as pl
from e00799_settings import NATIONAL_SERIES_ID
from e00802_settings import EXPERIMENT_SLUG, PV_COLUMNS
from studies.sources import ML_EXPERIMENTS_DATA_DIR

PV_LIVE_PATH: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / EXPERIMENT_SLUG / "inputs" / "pv_live" / "pv_live.parquet"
)
"""The download of `e00802_fetch_pv_live.py`."""
PV_LIVE_NATIONAL_AREA: Final[str] = "GB"
"""PV_Live's national area, as the download names it."""
HALF_HOURS_PER_HOUR: Final[int] = 2
MIN_CAPACITY_MWP: Final[float] = 1.0
"""Capacity below this is read as missing, so a load factor never divides by zero."""


def pv_live_hourly(*, path: Path = PV_LIVE_PATH) -> pl.DataFrame:
    """Return PV_Live's hourly generation and load factor of each series.

    Each hour needs both of its half-hours; an hour with fewer is left out, so the join leaves a
    null that the caller's audit catches.

    Args:
        path: The download's parquet.

    Returns:
        Columns `series_id`, `time` (the UTC start of the hour, naive), `pv_live_generation_mw`,
        and `pv_live_load_factor`.
    """
    series = (
        pl.when(pl.col("area") == PV_LIVE_NATIONAL_AREA)
        .then(pl.lit(NATIONAL_SERIES_ID))
        .otherwise(pl.col("area"))
    )
    return (
        pl.scan_parquet(path)
        .with_columns(
            series_id=series,
            hour=pl.col("time").dt.truncate("1h").dt.replace_time_zone(None),
        )
        .group_by("series_id", "hour")
        .agg(
            half_hours=pl.len(),
            generation=pl.col("generation_mw").mean(),
            capacity=pl.col("capacity_mwp").mean(),
        )
        .filter(pl.col("half_hours") == HALF_HOURS_PER_HOUR)
        .select(
            "series_id",
            time="hour",
            pv_live_generation_mw="generation",
            pv_live_load_factor=pl.when(pl.col("capacity") >= MIN_CAPACITY_MWP)
            .then(pl.col("generation") / pl.col("capacity"))
            .otherwise(None),
        )
        .collect()
    )


def placebo_donors(*, dates: list[date], seed: int) -> dict[date, date]:
    """Return, for each date, the other date of its calendar month whose PV_Live it borrows.

    The dates of each calendar month are put in a random order and each date borrows from the
    next date in that order (the last borrows from the first), so no date borrows from itself and
    the mapping is one cycle per month. A month with a single date maps to itself.

    Args:
        dates: The dates to map (each local date of the rows).
        seed: The seed of the random orders.

    Returns:
        Each date mapped to its donor.
    """
    by_month: dict[tuple[int, int], list[date]] = defaultdict(list)
    for day in sorted(set(dates)):
        by_month[day.year, day.month].append(day)
    rng = random.Random(seed)
    donors: dict[date, date] = {}
    for month_dates in by_month.values():
        order = list(month_dates)
        rng.shuffle(order)
        for index, day in enumerate(order):
            donors[day] = order[(index + 1) % len(order)]
    return donors


def add_pv_live(
    *, rows: pl.DataFrame, pv: pl.DataFrame, placebo_seed: int | None = None
) -> pl.DataFrame:
    """Join the oracle's two columns to experiment 799's rows.

    With a `placebo_seed`, each row takes the values of the same series and UTC hour of its
    donor date (`placebo_donors`), the same donor for every series, so a day's regions stay
    consistent with one another. The row count and order do not change.

    Args:
        rows: Experiment 799's rows, with `series_id`, `time` (naive UTC), and `local_date`.
        pv: The output of `pv_live_hourly`.
        placebo_seed: The seed of the placebo shuffle, or None for the oracle.

    Returns:
        The rows with `pv_live_generation_mw` and `pv_live_load_factor`.

    Raises:
        ValueError: If the rows already hold one of the columns, or the join changes the row count,
            or a PV_Live value is missing.
    """
    clash = [column for column in PV_COLUMNS if column in rows.columns]
    if clash:
        msg = f"the rows already hold {clash}"
        raise ValueError(msg)
    keyed = rows.with_columns(_row=pl.int_range(pl.len()))
    if placebo_seed is None:
        keyed = keyed.with_columns(pv_time=pl.col("time"))
    else:
        donors = placebo_donors(dates=keyed["local_date"].unique().to_list(), seed=placebo_seed)
        shift = pl.DataFrame(
            {
                "local_date": list(donors),
                "shift_days": [(donor - day).days for day, donor in donors.items()],
            },
            schema={"local_date": pl.Date, "shift_days": pl.Int64},
        )
        keyed = keyed.join(shift, on="local_date", how="left").with_columns(
            pv_time=pl.col("time") + pl.duration(days=pl.col("shift_days"))
        )
    joined = (
        keyed.join(
            pv.rename({"time": "pv_time"}),
            on=["series_id", "pv_time"],
            how="left",
        )
        .sort("_row")
        .drop("_row", "pv_time", "shift_days", strict=False)
    )
    if joined.height != rows.height:
        msg = f"the PV_Live join changed the row count from {rows.height} to {joined.height}"
        raise ValueError(msg)
    missing = {column: joined[column].null_count() for column in PV_COLUMNS}
    if any(missing.values()):
        msg = f"PV_Live is missing for some rows: {missing}"
        raise ValueError(msg)
    return joined


def audit_oracle_rows(
    *,
    original: pl.DataFrame,
    oracle: pl.DataFrame,
    lag_end_columns: tuple[str, ...] = ("day_lag_end", "week_lag_end"),
    cutoff_column: str = "measured_cutoff",
) -> dict[str, Any]:
    """Prove that the oracle rows differ from experiment 799's rows only by the PV_Live columns.

    Args:
        original: Experiment 799's rows.
        oracle: The same rows after `add_pv_live`.
        lag_end_columns: The columns that hold the end of each lag's hour.
        cutoff_column: The column that holds the measured cutoff of the row's origin.

    Returns:
        The report: the row count, the PV_Live columns as the only post-origin inputs, the
        columns that differ from experiment 799's, and the number of rows whose lag ends after the
        measured cutoff. The report's `violations` lists each failed rule.
    """
    added = [column for column in oracle.columns if column not in original.columns]
    kept = oracle.select(original.columns)
    differing = [column for column in original.columns if not kept[column].equals(original[column])]
    late = {
        column: int(
            oracle.filter(pl.col(column).is_not_null() & (pl.col(column) > pl.col(cutoff_column)))
            .select(pl.len())
            .item()
        )
        for column in lag_end_columns
        if column in oracle.columns and cutoff_column in oracle.columns
    }
    violations = []
    if sorted(added) != sorted(PV_COLUMNS):
        violations.append(f"the oracle added {added}, not {list(PV_COLUMNS)}")
    if differing:
        violations.append(f"columns differ from experiment 799's rows: {differing}")
    if oracle.height != original.height:
        violations.append("the row count differs")
    if any(late.values()):
        violations.append(f"lags end after the measured cutoff: {late}")
    return {
        "rows": oracle.height,
        "post_origin_columns": added,
        "columns_differing_from_799": differing,
        "lags_ending_after_cutoff": late,
        "violations": violations,
    }
