"""Experiment 801: build the 15-by-25 grid samples of Great Britain and its 14 GSP groups.

This module reads no torch, so its tests run on any CPU. One sample is one series and one target
day (a British calendar day). Its grid has 15 rows of 25 columns: row 0 is the target day, rows 1 to
14 are history rows, and column `j` is local hour `j`, with column 24 holding the second of the two
local hours that share a clock reading on the day the clocks go back. On the day the clocks go
forward the missing local hour's column does not exist (`World.token_exists` is False there).

The arrays come from experiment 799's rows (`e00799_world.read_rows`, built from experiment 793's
tables), through experiment 799's builders:

- **The target row** reads experiment 799's rows: the ENS means of the run that the origin allows
  (09:00 UTC on the day before the target day, the 00:00 UTC run of that day), the products of the
  weather and NESO's capacity, the spreads, the lead, and the temperature-history columns.
  `e00799_world.assert_known_at_origin` checks those rows.
- **The date-time columns** of every row are experiment 799's (`e00799_world.build_grid`). The two
  capacity levels of a history row are the levels known at the sample's origin, which are the target
  row's, so a history row never reads a capacity published after the origin.
- **The history weather** of a token at UTC hour `t` is the ENS mean of the run of 00:00 UTC on
  `t`'s own UTC date (leads 0 to 23), unless that run was committed after the sample's origin. Row
  1, the day before the target day, reads the newest run the origin permits instead, which is the
  target row's run, whenever that run is older than the token's own (`row1_weather`); every other
  row reads its own day's run (`own_weather`). A run missing on disk falls back to the newest older
  run on disk whose lead reaches the token. A row whose own run was committed after the sample's
  origin does not exist for that sample.
- **The history demand** is each token's value from the newest settlement run published at or
  before the sample's own origin (`VintageIndex.lookup`, with that origin for every history token,
  in training and in forecasting alike). A token's demand is visible only where its hour ends at or
  before the measured cutoff (the origin minus 1 hour), a run had been published by the origin, and
  the history day lies outside every lockdown window. Experiment 780 gave every region one cutoff;
  a GSP group's settlement runs arrive 3.1 days or more after the hour (median 5.7 days), so its
  newest history rows are partly or wholly hidden. A row with every demand token hidden still
  exists, and its weather is read; `first_fully_visible_row` reports where the rows stop being
  hidden.

`history_ages` gives each sample's 14 history rows: ages 1 to 14 (days before the target day) for
`recent`, and the placebo draws of arm `q` (`draw_placebo`). `history_index` turns ages into the
history days, the rows that exist, the visible tokens, and each visible token's value and
publication time; `assert_history_known` checks every history token against the origin;
`history_inputs` assembles the raw history inputs with numpy, which the look-ahead test's poison
check and the torch assembly's equivalence test use.
"""

import math
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from e00778_gate import month_bounds
from e00799_settings import NATIONAL_SERIES_ID, SCOTTISH_GROUPS
from e00799_world import (
    CAPACITY_LEVEL_COLUMNS,
    DATETIME_COLUMNS,
    INPUT_ARCHIVES,
    STANDARD_CLIP,
    Layout,
    OriginError,
    Standardiser,
    TargetScale,
    apply_training_targets,
    assert_known_at_origin,
    assert_targets_known_at_cutoff,
    bank_holiday_sets,
    build_grid,
    ens_mean_columns,
    read_rows,
    read_vintages,
    scan_ens,
    sealed_start,
    source_dir,
    training_cutoff_time,
    with_calendar,
)
from e00801_gate import input_tables, reference_root
from e00801_settings import (
    EXTRA_COLUMN,
    N_COLUMNS,
    N_HISTORY,
    HistoryDrawType,
    MsaArm,
    MsaSettings,
)

NO_HOUR: Final[int] = -(2**62)
"""The hour stamp of a token or run that does not exist (far before every real hour)."""
NO_SECOND: Final[int] = 2**62
"""The publication second of a value that was never published (far after every real second)."""
EPOCH: Final[datetime] = datetime(1970, 1, 1)  # noqa: DTZ001 - 793's times are naive UTC
"""Hour and second stamps count from this naive UTC instant."""
HOURS_PER_DAY: Final[int] = 24
SECONDS_PER_HOUR: Final[int] = 3600
MICROSECONDS_PER_SECOND: Final[int] = 1_000_000
"""Microseconds in one second."""
PAIR_COLUMNS: Final[tuple[str, ...]] = (
    "downward_short_wave_radiation_flux_surface_mean",
    "wind_speed_100m_mean",
)
"""The two raw weather columns that a history row multiplies by the capacity levels."""
PRODUCT_COLUMNS: Final[tuple[str, ...]] = ("solar_times_capacity", "wind_times_capacity")
"""The layout's weather columns that are a pair column times a capacity level, in pair order."""
DAY_TYPE_BANK_HOLIDAY: Final[int] = 7
DAY_TYPE_AFTER_HOLIDAY: Final[int] = 8
DAY_TYPE_CHRISTMAS: Final[int] = 9
N_DAY_TYPES: Final[int] = 10
"""The day types, in precedence order from the highest: the Christmas period (24 December to 1
January) is `DAY_TYPE_CHRISTMAS`; a bank holiday of the series' nation is `DAY_TYPE_BANK_HOLIDAY`;
a Monday to Friday whose day before is a bank holiday of the nation is `DAY_TYPE_AFTER_HOLIDAY`;
every other day takes its weekday, Monday to Sunday as 0 to 6. The groups `_N` and `_P` and no
other series read Scotland's bank holidays; the national series and the other groups read England
and Wales's. There is no bridge-day type."""
CHRISTMAS_FIRST: Final[tuple[int, int]] = (12, 24)
CHRISTMAS_LAST: Final[tuple[int, int]] = (1, 1)
ENS_MEANS_FILE: Final[str] = "ens_means.parquet"
"""The cache of the hourly ENS means that the history weather reads, in the output's `tables/`."""
ENS_KEY_COLUMNS: Final[tuple[str, ...]] = ("init_time", "valid_time", "lead_hours", "series_id")


@dataclass(frozen=True)
class DayAxis:
    """The local days of the dense arrays: day number `n` is `first_day + n` days.

    Attributes:
        first_day: The first local day.
        n_days: The number of days.
    """

    first_day: date
    n_days: int

    def number(self, *, day: date) -> int:
        """Return the day number of a local date."""
        return (day - self.first_day).days

    def numbers(self, *, dates: pl.Expr) -> pl.Expr:
        """Return the day numbers of a `Date` expression, as Int64."""
        return (dates - pl.lit(self.first_day)).dt.total_days().cast(pl.Int64)

    def day(self, *, number: int) -> date:
        """Return the local date of a day number."""
        return self.first_day + timedelta(days=number)


@dataclass
class VintageIndex:
    """Every value of every series with the time it was published, as dense arrays.

    Attributes:
        first_hour: The hour stamp of hour column 0.
        published: (S, H, R) the publication second of each run of each hour, ascending along the
            last axis, `NO_SECOND` where the hour has fewer than R runs.
        value: (S, H, R) the run's value in MW, NaN where `published` is `NO_SECOND`.
    """

    first_hour: int
    published: np.ndarray
    value: np.ndarray

    @classmethod
    def build(
        cls,
        *,
        vintages: pl.DataFrame,
        series_ids: tuple[str, ...],
        first_hour: int,
        last_hour: int,
    ) -> VintageIndex:
        """Scatter a vintages table into dense arrays.

        Args:
            vintages: Columns `series_id`, `time` (naive UTC hour start), `published_at`, and
                `value_mw`, one row per series, hour, and publication time.
            series_ids: The series, in index order.
            first_hour: The first hour stamp to keep.
            last_hour: The last hour stamp to keep.

        Returns:
            The index.
        """
        index = {series: k for k, series in enumerate(series_ids)}
        rows = (
            vintages.filter(pl.col("series_id").is_in(list(series_ids)))
            .with_columns(
                hour=hour_stamp(times=pl.col("time")),
                second=second_stamp(times=pl.col("published_at")),
            )
            .filter((pl.col("hour") >= first_hour) & (pl.col("hour") <= last_hour))
            .drop_nulls(["second", "value_mw"])
            .filter(pl.col("value_mw").cast(pl.Float64).is_not_nan())
            .sort("series_id", "hour", "second")
            .with_columns(rank=pl.int_range(pl.len()).over("series_id", "hour"))
        )
        n_hours = last_hour - first_hour + 1
        n_runs = int(rows["rank"].to_numpy().max()) + 1 if rows.height else 1
        published = np.full((len(series_ids), n_hours, n_runs), NO_SECOND, dtype=np.int64)
        value = np.full((len(series_ids), n_hours, n_runs), np.nan, dtype=np.float32)
        if rows.height:
            s = rows["series_id"].replace_strict(index, return_dtype=pl.Int64).to_numpy()
            h = rows["hour"].to_numpy() - first_hour
            r = rows["rank"].to_numpy()
            published[s, h, r] = rows["second"].to_numpy()
            value[s, h, r] = rows["value_mw"].cast(pl.Float64).to_numpy()
        return cls(first_hour=first_hour, published=published, value=value)

    def lookup(
        self, *, series: np.ndarray, hours: np.ndarray, known_by: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return each token's value from the newest run published at or before `known_by`.

        Args:
            series: Series indices, any shape.
            hours: Hour stamps of the tokens, the same shape.
            known_by: Publication seconds the run may not exceed (equality counts), the same
                shape.

        Returns:
            The value in MW (NaN where no run had published the hour) and the run's publication
            second (`NO_SECOND` where none), each of the input shape.
        """
        position = hours - self.first_hour
        inside = (position >= 0) & (position < self.published.shape[1])
        clipped = np.where(inside, position, 0)
        stamps = self.published[series, clipped]
        count = (stamps <= known_by[..., None]).sum(axis=-1) * inside
        pick = np.maximum(count - 1, 0)
        value = np.take_along_axis(self.value[series, clipped], pick[..., None], axis=-1)[..., 0]
        second = np.take_along_axis(stamps, pick[..., None], axis=-1)[..., 0]
        found = count > 0
        return (
            np.where(found, value, np.nan).astype(np.float32),
            np.where(found, second, NO_SECOND).astype(np.int64),
        )


@dataclass
class World:
    """Every dense array of one fold, before standardisation (S series, D days).

    Attributes:
        axis: The day axis.
        series_ids: The series, in index order (the national series first).
        token_hour: (D, 25) the UTC hour start of each token, in hours since `EPOCH`, `NO_HOUR`
            where the column does not exist that day.
        token_exists: (D, 25) whether the column exists that day.
        day_type: (S, D) the day type of each series' day (`N_DAY_TYPES` types).
        lockdown: (D,) whether the day lies in a lockdown window.
        vintages: Every value with its publication time.
        demand_complete_second: (S, D) the second at which every existing token of the day had some
            published run (the latest of the tokens' first publications), `NO_SECOND` where some
            token never had one.
        weather_columns: The history weather columns, in order.
        own_weather: (S, D, 25, W) the history weather of each day from its own run.
        own_pair: (S, D, 25, 2) the raw `PAIR_COLUMNS` of each day's own run.
        own_run: (S, D, 25) the run behind each `own_weather` token, in hours since `EPOCH`.
        own_available: (S, D, 25) the second at which that run was committed, `NO_SECOND` where
            no run was read.
        row1_weather: (S, D, 25, W) the weather of the day before target day `D` under the origin.
        row1_pair: (S, D, 25, 2) the raw `PAIR_COLUMNS` of the same run.
        row1_run: (S, D, 25) the run behind each `row1_weather` token.
        row1_available: (S, D, 25) the second at which that run was committed.
        datetime_columns: The date-time columns, in order.
        datetime: (S, D, 25, T) the date-time columns of each token (without the capacity levels).
        capacity_raw: (S, D, 2) NESO's solar and wind capacity in GW as known at day `D`'s origin.
        top_columns: The target row's other columns (weather, history, mixer), in order.
        top: (S, D, 25, F) the target row's other columns.
        top_present: (S, D, 25) whether a row exists for the token.
        target_mw: (S, D, 25) the target in MW, NaN where unknown.
        top_run: (S, D) the ENS run of the target day's rows, in hours since `EPOCH`.
        cutoff_hour: (D,) the measured cutoff of target day `D`, in hours since `EPOCH`.
        origin_hour: (D,) the origin of target day `D`, in hours since `EPOCH`.
        permitted_run_hour: (D,) the newest ENS run the origin of target day `D` permits.
        commit_hours: The runs' initialisation hours, ascending.
        commit_seconds: The second at which each of those runs was committed.
        max_lead_hours: The largest lead in the hourly ENS table.
    """

    axis: DayAxis
    series_ids: tuple[str, ...]
    token_hour: np.ndarray
    token_exists: np.ndarray
    day_type: np.ndarray
    lockdown: np.ndarray
    vintages: VintageIndex
    demand_complete_second: np.ndarray
    weather_columns: tuple[str, ...]
    own_weather: np.ndarray
    own_pair: np.ndarray
    own_run: np.ndarray
    own_available: np.ndarray
    row1_weather: np.ndarray
    row1_pair: np.ndarray
    row1_run: np.ndarray
    row1_available: np.ndarray
    datetime_columns: tuple[str, ...]
    datetime: np.ndarray
    capacity_raw: np.ndarray
    top_columns: tuple[str, ...]
    top: np.ndarray
    top_present: np.ndarray
    target_mw: np.ndarray
    top_run: np.ndarray
    cutoff_hour: np.ndarray
    origin_hour: np.ndarray
    permitted_run_hour: np.ndarray
    commit_hours: np.ndarray
    commit_seconds: np.ndarray
    max_lead_hours: int

    def own_weather_ok(self) -> np.ndarray:
        """Return (S, D): whether a day's own-run weather covers every column of every token."""
        weather = ~np.isnan(self.own_weather).any(axis=-1) | ~self.token_exists[None]
        return weather.all(axis=-1)

    def placebo_pool_ok(self) -> np.ndarray:
        """Return (S, D): the days a placebo row may be drawn from, before the origin is known.

        Returns:
            Whether the day's own weather is complete and no lockdown window covers the day. A
            sample also needs `demand_complete_second` at or before its own origin
            (`history_ages` applies that).
        """
        return self.own_weather_ok() & ~self.lockdown[None]

    def row1_ok(self) -> np.ndarray:
        """Return (S, D): whether the weather of the day before target day `D` has every column."""
        before = np.zeros_like(self.token_exists)
        before[1:] = self.token_exists[:-1]
        weather = ~np.isnan(self.row1_weather).any(axis=-1) | ~before[None]
        return weather.all(axis=-1)


@dataclass
class Samples:
    """The samples of one row set: one series and one target day each.

    Attributes:
        series: (N,) each sample's series index.
        day: (N,) each sample's target day number.
        weight: (N,) each sample's loss weight.
        token_mask: (N, 25) the tokens the loss or the forecast covers.
        keys: Columns `series_id`, `local_date`, and `sample` (the sample's index).
    """

    series: np.ndarray
    day: np.ndarray
    weight: np.ndarray
    token_mask: np.ndarray
    keys: pl.DataFrame

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.series)


@dataclass
class HistoryIndex:
    """Where each sample's 14 history rows come from, and which of their tokens it may read.

    Attributes:
        ages: (N, 14) each row's age in days before the target day, -1 where the row is absent.
        day: (N, 14) each row's history day number, 0 where the row is absent.
        row1: (N, 14) whether the row is the day before the target day (age 1).
        row_exists: (N, 14) whether the row exists: its age is valid and its weather covers every
            column and was committed by the sample's origin. Its demand tokens may all be hidden.
        visible: (N, 14, 25) whether each token's demand may be read.
        demand_mw: (N, 14, 25) each visible token's value from the newest run published by the
            sample's origin, 0 where not visible.
        published: (N, 14, 25) the publication second of that run, `NO_SECOND` where not visible.
    """

    ages: np.ndarray
    day: np.ndarray
    row1: np.ndarray
    row_exists: np.ndarray
    visible: np.ndarray
    demand_mw: np.ndarray
    published: np.ndarray


# ---------------------------------------------------------------------------------------------
# Tokens, days, and the dense layout
# ---------------------------------------------------------------------------------------------


def hour_stamp(*, times: pl.Expr) -> pl.Expr:
    """Return whole hours since `EPOCH` of a naive UTC `Datetime` expression, as Int64."""
    return (times - pl.lit(EPOCH)).dt.total_hours().cast(pl.Int64)


def second_stamp(*, times: pl.Expr) -> pl.Expr:
    """Return seconds since `EPOCH` of a naive UTC `Datetime` expression, rounded up, as Int64.

    Rounding up means a time up to 1 second after an origin never counts as at or before it.
    """
    microseconds = (times - pl.lit(EPOCH)).dt.total_microseconds()
    return ((microseconds + (MICROSECONDS_PER_SECOND - 1)) // MICROSECONDS_PER_SECOND).cast(
        pl.Int64
    )


def hour_of(*, stamp: int) -> datetime:
    """Return the naive UTC instant of an hour stamp."""
    return EPOCH + timedelta(hours=int(stamp))


def hour_stamp_of(*, instant: datetime) -> int:
    """Return whole hours since `EPOCH` of a naive UTC instant."""
    return int((instant - EPOCH).total_seconds() // SECONDS_PER_HOUR)


def second_stamp_of(*, instant: datetime) -> int:
    """Return seconds since `EPOCH` of a naive UTC instant, rounded up."""
    return math.ceil((instant - EPOCH).total_seconds())


def with_column_index(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add each hourly row's grid column: its local hour, or 24 for a repeated local hour.

    Args:
        frame: Rows with `series_id`, `time` (naive UTC), `local_date`, and `local_hour`.

    Returns:
        The rows sorted by series and time, with `column` (Int64).

    Raises:
        ValueError: If a local hour occurs more than twice on one day.
    """
    repeat = pl.int_range(pl.len()).over("series_id", "local_date", "local_hour")
    out = (
        frame.sort("series_id", "time")
        .with_columns(repeat=repeat)
        .with_columns(
            column=pl.when(pl.col("repeat") > 0)
            .then(pl.lit(EXTRA_COLUMN))
            .otherwise(pl.col("local_hour").cast(pl.Int64))
            .cast(pl.Int64)
        )
    )
    if (out["repeat"] > 1).any():
        msg = "a local hour occurs more than twice on one local day"
        raise ValueError(msg)
    return out.drop("repeat")


def day_axis(*, first_day: date, last_day: date) -> DayAxis:
    """Return the day axis from `first_day` to `last_day` inclusive."""
    return DayAxis(first_day=first_day, n_days=(last_day - first_day).days + 1)


def dense(
    *,
    frame: pl.DataFrame,
    columns: tuple[str, ...],
    axis: DayAxis,
    series_ids: tuple[str, ...],
    fill: float = np.nan,
) -> np.ndarray:
    """Scatter hourly rows into a (S, D, 25, len(columns)) float32 array.

    Args:
        frame: Rows with `series_id`, `local_date`, `column`, and `columns`.
        columns: The value columns.
        axis: The day axis; rows outside it are dropped.
        series_ids: The series in index order; rows of other series are dropped.
        fill: The value of an absent cell.

    Returns:
        The array.
    """
    out = np.full((len(series_ids), axis.n_days, N_COLUMNS, len(columns)), fill, dtype=np.float32)
    index = {series: k for k, series in enumerate(series_ids)}
    rows = frame.filter(pl.col("series_id").is_in(list(series_ids))).with_columns(
        day=axis.numbers(dates=pl.col("local_date"))
    )
    rows = rows.filter((pl.col("day") >= 0) & (pl.col("day") < axis.n_days))
    if rows.is_empty():
        return out
    s = rows["series_id"].replace_strict(index, return_dtype=pl.Int64).to_numpy()
    d = rows["day"].to_numpy()
    c = rows["column"].to_numpy()
    values = np.column_stack(
        [rows[column].cast(pl.Float64).fill_null(np.nan).to_numpy() for column in columns]
    ).astype(np.float32)
    out[s, d, c] = values
    return out


def day_types(
    *,
    axis: DayAxis,
    series_ids: tuple[str, ...],
    holidays: dict[str, set[date]],
    scottish: frozenset[str] = SCOTTISH_GROUPS,
) -> np.ndarray:
    """Return (S, D) the day type of every series' day, with the precedence of `N_DAY_TYPES`.

    Args:
        axis: The day axis.
        series_ids: The series in index order.
        holidays: The bank-holiday dates of `england-and-wales` and `scotland`.
        scottish: The series that read Scotland's bank holidays.

    Returns:
        An Int64 array; the Christmas period (24 December to 1 January) beats a bank holiday, a
        bank holiday beats the day after a bank holiday (Monday to Friday only), and the weekday
        types 0 to 6 take the rest.
    """
    days = [axis.day(number=n) for n in range(axis.n_days)]
    weekday = np.array([day.weekday() for day in days], dtype=np.int64)
    christmas = np.array(
        [
            (day.month, day.day) >= CHRISTMAS_FIRST or (day.month, day.day) <= CHRISTMAS_LAST
            for day in days
        ]
    )
    out = np.zeros((len(series_ids), axis.n_days), dtype=np.int64)
    for k, series in enumerate(series_ids):
        nation = holidays["scotland" if series in scottish else "england-and-wales"]
        holiday = np.array([day in nation for day in days])
        after = np.zeros(axis.n_days, dtype=bool)
        after[1:] = holiday[:-1] & (weekday[1:] < 5)
        kind = np.where(after, DAY_TYPE_AFTER_HOLIDAY, weekday)
        kind = np.where(holiday, DAY_TYPE_BANK_HOLIDAY, kind)
        out[k] = np.where(christmas, DAY_TYPE_CHRISTMAS, kind)
    return out


def token_axis(
    *, grid: pl.DataFrame, axis: DayAxis, national_series_id: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the token hour stamps and the token existence of every day.

    Args:
        grid: The output of `e00799_world.build_grid`, with `column` added.
        axis: The day axis.
        national_series_id: The series whose rows give the calendar (every series shares it).

    Returns:
        `token_hour` (D, 25) and `token_exists` (D, 25).
    """
    rows = grid.filter(pl.col("series_id") == national_series_id).with_columns(
        day=axis.numbers(dates=pl.col("local_date")), stamp=hour_stamp(times=pl.col("time"))
    )
    rows = rows.filter((pl.col("day") >= 0) & (pl.col("day") < axis.n_days))
    token_hour = np.full((axis.n_days, N_COLUMNS), NO_HOUR, dtype=np.int64)
    token_hour[rows["day"].to_numpy(), rows["column"].to_numpy()] = rows["stamp"].to_numpy()
    return token_hour, token_hour != NO_HOUR


def lockdown_days(*, axis: DayAxis, windows: tuple[tuple[date, date], ...]) -> np.ndarray:
    """Return (D,) whether each day lies in a lockdown window (both ends included)."""
    out = np.zeros(axis.n_days, dtype=bool)
    for first, last in windows:
        lo = max(axis.number(day=first), 0)
        hi = min(axis.number(day=last), axis.n_days - 1)
        if hi >= lo:
            out[lo : hi + 1] = True
    return out


# ---------------------------------------------------------------------------------------------
# History weather
# ---------------------------------------------------------------------------------------------


def ens_means_columns() -> tuple[str, ...]:
    """Return the history weather columns: the ENS means of experiment 799's layout."""
    return tuple(ens_mean_columns())


def build_ens_means(*, tables: Path, cache: Path) -> None:
    """Write the cache of every run's hourly ENS means (and the two raw pair columns).

    Args:
        tables: Experiment 793's tables folder, whose `ens_hourly/` holds one file per run.
        cache: The cache file, written through a temporary name and renamed into place.

    Raises:
        FileNotFoundError: If `ens_hourly/` holds no run.
    """
    paths = sorted((tables / "ens_hourly").glob("*.parquet"))
    if not paths:
        msg = f"{tables / 'ens_hourly'} holds no ENS run"
        raise FileNotFoundError(msg)
    means = ens_means_columns()
    frame = (
        scan_ens(paths=paths)
        .select(*dict.fromkeys([*ENS_KEY_COLUMNS, *means, "wind_u_100m_mean", "wind_v_100m_mean"]))
        .with_columns(
            wind_speed_100m_mean=(
                pl.col("wind_u_100m_mean") ** 2 + pl.col("wind_v_100m_mean") ** 2
            ).sqrt()
        )
        .select(*dict.fromkeys([*ENS_KEY_COLUMNS, *means, "wind_speed_100m_mean"]))
        .collect()
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_name(f".{cache.name}.{os.getpid()}.tmp")
    frame.write_parquet(temporary)
    temporary.replace(cache)


def ens_means_cache_is_current(*, tables: Path, cache: Path) -> bool:
    """Return whether the cache exists and holds one run for each file of `ens_hourly/`.

    Args:
        tables: Experiment 793's tables folder.
        cache: The cache file.

    Returns:
        False where the cache is missing or its number of distinct initialisation times differs
        from the number of run files, so a run added to or removed from experiment 793's folder
        rebuilds the cache.
    """
    if not cache.exists():
        return False
    runs = pl.scan_parquet(cache).select(pl.col("init_time").n_unique()).collect().item()
    return runs == len(list((tables / "ens_hourly").glob("*.parquet")))


def read_ens_means(*, tables: Path, cache: Path, first_sealed: datetime | None) -> pl.DataFrame:
    """Read the hourly ENS means, building the cache first if it is missing.

    Args:
        tables: Experiment 793's tables folder.
        cache: The cache file.
        first_sealed: The first sealed instant; runs and valid times at or after it are dropped.
            None keeps every row.

    Returns:
        Columns `init_time`, `valid_time`, `lead_hours`, `series_id`, the ENS means, and
        `wind_speed_100m_mean`.
    """
    if not ens_means_cache_is_current(tables=tables, cache=cache):
        build_ens_means(tables=tables, cache=cache)
    scan = pl.scan_parquet(cache)
    if first_sealed is not None:
        scan = scan.filter(
            (pl.col("valid_time") < first_sealed) & (pl.col("init_time") < first_sealed)
        )
    return scan.collect()


def resolve_runs(*, wanted: pl.DataFrame, ens: pl.DataFrame, max_lead_hours: int) -> pl.DataFrame:
    """Give each token the newest run on disk at or before its wanted run that reaches its hour.

    Args:
        wanted: Rows with `series_id`, `time`, and `wanted_run` (naive UTC, non-null).
        ens: The output of `read_ens_means`.
        max_lead_hours: The largest lead the table holds.

    Returns:
        `wanted` with `run` (null where no run reaches the hour) and the weather columns.
    """
    runs = ens.select(run=pl.col("init_time")).unique().sort("run")
    resolved = (
        wanted.sort("wanted_run")
        .join_asof(runs, left_on="wanted_run", right_on="run", strategy="backward")
        .with_columns(
            run=pl.when((pl.col("time") - pl.col("run")).dt.total_hours() <= max_lead_hours).then(
                pl.col("run")
            )
        )
    )
    return resolved.join(
        ens.drop("lead_hours"),
        left_on=["series_id", "run", "time"],
        right_on=["series_id", "init_time", "valid_time"],
        how="left",
    )


def run_stamps(*, frame: pl.DataFrame, axis: DayAxis, series_ids: tuple[str, ...]) -> np.ndarray:
    """Return (S, D, 25) the run of each token as an Int64 hour stamp, `NO_HOUR` where none.

    Args:
        frame: Rows with `series_id`, `local_date`, `column`, and `run` (null where none).
        axis: The day axis.
        series_ids: The series in index order.

    Returns:
        The stamps.
    """
    out = np.full((len(series_ids), axis.n_days, N_COLUMNS), NO_HOUR, dtype=np.int64)
    index = {series: k for k, series in enumerate(series_ids)}
    rows = frame.filter(
        pl.col("series_id").is_in(list(series_ids)) & pl.col("run").is_not_null()
    ).with_columns(
        day=axis.numbers(dates=pl.col("local_date")), stamp=hour_stamp(times=pl.col("run"))
    )
    rows = rows.filter((pl.col("day") >= 0) & (pl.col("day") < axis.n_days))
    s = rows["series_id"].replace_strict(index, return_dtype=pl.Int64).to_numpy()
    out[s, rows["day"].to_numpy(), rows["column"].to_numpy()] = rows["stamp"].to_numpy()
    return out


def available_seconds(
    *, runs: np.ndarray, commit_hours: np.ndarray, commit_seconds: np.ndarray
) -> np.ndarray:
    """Return the commit second of each run stamp, `NO_SECOND` where no run was read.

    Args:
        runs: Run hour stamps of any shape, `NO_HOUR` where none.
        commit_hours: The runs' initialisation hours, ascending.
        commit_seconds: The commit second of each.

    Returns:
        An Int64 array of the input's shape. A run missing from the commit table reads as
        `NO_SECOND`, which no origin admits.
    """
    if not len(commit_hours):
        return np.full(runs.shape, NO_SECOND, dtype=np.int64)
    position = np.clip(np.searchsorted(commit_hours, runs), 0, len(commit_hours) - 1)
    known = (commit_hours[position] == runs) & (runs != NO_HOUR)
    return np.where(known, commit_seconds[position], NO_SECOND).astype(np.int64)


def history_weather(
    *,
    grid: pl.DataFrame,
    ens: pl.DataFrame,
    axis: DayAxis,
    series_ids: tuple[str, ...],
    columns: tuple[str, ...],
    permitted: pl.DataFrame,
    max_lead_hours: int,
) -> tuple[np.ndarray, ...]:
    """Return the own-run history weather of every day and the row-1 weather of every target day.

    Args:
        grid: The grid with `column`, covering every history day.
        ens: The output of `read_ens_means`.
        axis: The day axis.
        series_ids: The series in index order.
        columns: The weather columns, which `PAIR_COLUMNS` follow in the pair arrays.
        permitted: Columns `target_date` and `permitted_run` (naive UTC): the newest run the
            origin of each target day permits (the run the target row reads).
        max_lead_hours: The largest lead the table holds.

    Returns:
        `own_weather` (S, D, 25, W), `own_pair` (S, D, 25, 2), `own_run` (S, D, 25),
        `row1_weather`, `row1_pair`, and `row1_run`; a run is in hours since `EPOCH`, `NO_HOUR`
        where none was read.
    """
    tokens = grid.select("series_id", "time", "local_date", "column")
    own = resolve_runs(
        wanted=tokens.with_columns(wanted_run=pl.col("time").dt.truncate("1d")),
        ens=ens,
        max_lead_hours=max_lead_hours,
    )
    row1_tokens = (
        tokens.with_columns(target_date=pl.col("local_date") + pl.duration(days=1))
        .join(permitted, on="target_date", how="inner")
        .with_columns(
            wanted_run=pl.min_horizontal(pl.col("time").dt.truncate("1d"), "permitted_run")
        )
    )
    row1 = resolve_runs(wanted=row1_tokens, ens=ens, max_lead_hours=max_lead_hours).with_columns(
        local_date=pl.col("target_date")
    )
    arrays: list[np.ndarray] = []
    for frame in (own, row1):
        weather = dense(
            frame=frame, columns=(*columns, *PAIR_COLUMNS), axis=axis, series_ids=series_ids
        )
        arrays += [
            weather[..., : len(columns)],
            weather[..., len(columns) :],
            run_stamps(frame=frame, axis=axis, series_ids=series_ids),
        ]
    return tuple(arrays)


# ---------------------------------------------------------------------------------------------
# The world of one fold
# ---------------------------------------------------------------------------------------------


def target_columns(*, layout: Layout) -> tuple[str, ...]:
    """Return the target row's columns besides the date-time columns: weather, history, mixer."""
    return (*layout.weather, *layout.history, *layout.mixer)


def per_day_table(*, ens_rows: pl.DataFrame, axis: DayAxis) -> pl.DataFrame:
    """Return one row per target day: the origin, the cutoff, and the ENS run of its rows.

    Args:
        ens_rows: The chain's rows, with `local_date`, `origin_time`, `measured_cutoff`, and
            `ens_init_time`.
        axis: The day axis.

    Returns:
        Columns `day`, `local_date`, `origin`, `cutoff`, and `run` (hour stamps), `permitted_run`
        (the run as a datetime), and `origin_second`, sorted by day.

    Raises:
        ValueError: If a target day's rows carry more than one origin or run.
    """
    days = (
        ens_rows.group_by("local_date")
        .agg(
            origin_time=pl.col("origin_time").first(),
            origins=pl.col("origin_time").n_unique(),
            measured_cutoff=pl.col("measured_cutoff").first(),
            ens_init_time=pl.col("ens_init_time").first(),
            runs=pl.col("ens_init_time").n_unique(),
        )
        .sort("local_date")
    )
    if (days["origins"] > 1).any() or (days["runs"] > 1).any():
        msg = "a target day's rows carry more than one origin or ENS run"
        raise ValueError(msg)
    return days.select(
        "local_date",
        day=axis.numbers(dates=pl.col("local_date")),
        origin=hour_stamp(times=pl.col("origin_time")),
        cutoff=hour_stamp(times=pl.col("measured_cutoff")),
        run=hour_stamp(times=pl.col("ens_init_time")),
        permitted_run=pl.col("ens_init_time"),
        origin_second=second_stamp(times=pl.col("origin_time")),
    )


def build_world(
    *,
    settings: MsaSettings,
    grid: pl.DataFrame,
    ens_rows: pl.DataFrame,
    layout: Layout,
    ens_means: pl.DataFrame,
    vintages: pl.DataFrame,
    commit: pl.DataFrame,
    holidays: dict[str, set[date]],
    series_ids: tuple[str, ...] | None = None,
) -> World:
    """Build every dense array of one fold.

    Args:
        settings: The run settings.
        grid: The output of `e00799_world.build_grid` for every hour of the fold's rows, with
            `column` added.
        ens_rows: The chain's rows (`e00801_chain.frames`), with `column` added.
        layout: The arm's layout (`e00799_world.layout_for`).
        ens_means: The output of `read_ens_means`.
        vintages: Experiment 799's `vintages.parquet`.
        commit: Experiment 793's `ens_commit_times.parquet`: `init_time` and `available_at`.
        holidays: The bank-holiday dates by nation.
        series_ids: The series, in index order; the 15 series of the settings when None.

    Returns:
        The world.

    Raises:
        TypeError: If the grid has no rows.
    """
    country = settings.base.country
    ids = tuple(series_ids or country.series_ids)
    first = grid["local_date"].min()
    last = grid["local_date"].max()
    if not isinstance(first, date) or not isinstance(last, date):
        msg = "the grid has no rows"
        raise TypeError(msg)
    axis = day_axis(first_day=first, last_day=last)
    token_hour, token_exists = token_axis(
        grid=grid,
        axis=axis,
        national_series_id=NATIONAL_SERIES_ID if NATIONAL_SERIES_ID in ids else ids[0],
    )
    weather_columns = ens_means_columns()
    days = per_day_table(ens_rows=ens_rows, axis=axis)
    max_lead = (
        int(ens_means["lead_hours"].cast(pl.Int64).to_numpy().max()) if ens_means.height else 0
    )
    own, own_pair, own_run, row1, row1_pair, row1_run = history_weather(
        grid=grid,
        ens=ens_means,
        axis=axis,
        series_ids=ids,
        columns=weather_columns,
        permitted=days.select(target_date="local_date", permitted_run="permitted_run"),
        max_lead_hours=max_lead,
    )
    commit_sorted = commit.sort("init_time")
    commit_hours = commit_sorted.select(hour_stamp(times=pl.col("init_time")))[
        "init_time"
    ].to_numpy()
    commit_seconds = commit_sorted.select(second_stamp(times=pl.col("available_at")))[
        "available_at"
    ].to_numpy()
    n = axis.n_days
    d = days["day"].to_numpy()
    cutoff = np.full(n, NO_HOUR, dtype=np.int64)
    cutoff[d] = days["cutoff"].to_numpy()
    origin_hour = np.full(n, NO_HOUR, dtype=np.int64)
    origin_hour[d] = days["origin"].to_numpy()
    permitted_run = np.full(n, NO_HOUR, dtype=np.int64)
    permitted_run[d] = days["run"].to_numpy()
    index = {series: k for k, series in enumerate(ids)}
    top_columns = target_columns(layout=layout)
    run_by_series = ens_rows.group_by("series_id", "local_date").agg(
        run=hour_stamp(times=pl.col("ens_init_time").first())
    )
    top_run = np.full((len(ids), n), NO_HOUR, dtype=np.int64)
    rows = run_by_series.filter(pl.col("series_id").is_in(list(ids))).with_columns(
        day=axis.numbers(dates=pl.col("local_date"))
    )
    top_run[
        rows["series_id"].replace_strict(index, return_dtype=pl.Int64).to_numpy(),
        rows["day"].to_numpy(),
    ] = rows["run"].to_numpy()
    capacity = np.full((len(ids), n, len(CAPACITY_LEVEL_COLUMNS)), np.nan, dtype=np.float32)
    per_day = (
        ens_rows.group_by("series_id", "local_date")
        .agg(*[pl.col(column).drop_nulls().first() for column in CAPACITY_LEVEL_COLUMNS])
        .filter(pl.col("series_id").is_in(list(ids)))
        .with_columns(day=axis.numbers(dates=pl.col("local_date")))
    )
    s_cap = per_day["series_id"].replace_strict(index, return_dtype=pl.Int64).to_numpy()
    for j, column in enumerate(CAPACITY_LEVEL_COLUMNS):
        capacity[s_cap, per_day["day"].to_numpy(), j] = (
            per_day[column].cast(pl.Float64).fill_null(np.nan).to_numpy()
        )
    first_hour = int(token_hour[token_exists].min())
    last_hour = int(token_hour[token_exists].max())
    vintage_index = VintageIndex.build(
        vintages=vintages, series_ids=ids, first_hour=first_hour, last_hour=last_hour
    )
    first_published = vintage_index.published[
        np.arange(len(ids))[:, None, None],
        np.where(token_exists, token_hour, first_hour)[None] - first_hour,
        0,
    ]
    demand_complete_second = np.where(token_exists[None], first_published, -NO_SECOND).max(axis=-1)
    datetime_columns = tuple(DATETIME_COLUMNS)
    return World(
        axis=axis,
        series_ids=ids,
        token_hour=token_hour,
        token_exists=token_exists,
        day_type=day_types(axis=axis, series_ids=ids, holidays=holidays),
        lockdown=lockdown_days(axis=axis, windows=country.lockdowns),
        vintages=vintage_index,
        demand_complete_second=demand_complete_second,
        weather_columns=weather_columns,
        own_weather=own,
        own_pair=own_pair,
        own_run=own_run,
        own_available=available_seconds(
            runs=own_run, commit_hours=commit_hours, commit_seconds=commit_seconds
        ),
        row1_weather=row1,
        row1_pair=row1_pair,
        row1_run=row1_run,
        row1_available=available_seconds(
            runs=row1_run, commit_hours=commit_hours, commit_seconds=commit_seconds
        ),
        datetime_columns=datetime_columns,
        datetime=dense(frame=grid, columns=datetime_columns, axis=axis, series_ids=ids),
        capacity_raw=capacity,
        top_columns=top_columns,
        top=dense(frame=ens_rows, columns=top_columns, axis=axis, series_ids=ids),
        top_present=dense(
            frame=ens_rows.with_columns(present=pl.lit(1.0)),
            columns=("present",),
            axis=axis,
            series_ids=ids,
            fill=0.0,
        )[..., 0]
        > 0,
        target_mw=dense(frame=ens_rows, columns=("target_mw",), axis=axis, series_ids=ids)[..., 0],
        top_run=top_run,
        cutoff_hour=cutoff,
        origin_hour=origin_hour,
        permitted_run_hour=permitted_run,
        commit_hours=commit_hours,
        commit_seconds=commit_seconds,
        max_lead_hours=max_lead,
    )


# ---------------------------------------------------------------------------------------------
# Samples, history rows, and the origin check of the history grid
# ---------------------------------------------------------------------------------------------


def samples_from_rows(*, world: World, rows: pl.DataFrame) -> Samples:
    """Group hourly rows into samples: one per series and target day, with a token mask.

    Args:
        world: The world.
        rows: Rows with `series_id`, `local_date`, `column`, and `weight`.

    Returns:
        The samples, sorted by series and day.

    Raises:
        ValueError: If a sample's rows carry more than one weight.
    """
    index = {series: k for k, series in enumerate(world.series_ids)}
    grouped = (
        rows.group_by("series_id", "local_date")
        .agg(
            weight=pl.col("weight").first(),
            weights=pl.col("weight").n_unique(),
            columns=pl.col("column"),
        )
        .sort("series_id", "local_date")
        .with_row_index("sample")
    )
    if (grouped["weights"] > 1).any():
        msg = "a sample's hourly rows carry different weights"
        raise ValueError(msg)
    n = grouped.height
    mask = np.zeros((n, N_COLUMNS), dtype=bool)
    exploded = grouped.select("sample", "columns").explode("columns")
    mask[exploded["sample"].to_numpy(), exploded["columns"].to_numpy()] = True
    return Samples(
        series=grouped["series_id"].replace_strict(index, return_dtype=pl.Int64).to_numpy(),
        day=grouped.select(world.axis.numbers(dates=pl.col("local_date")))["local_date"].to_numpy(),
        weight=grouped["weight"].cast(pl.Float32).to_numpy(),
        token_mask=mask,
        keys=grouped.select("series_id", "local_date", sample=pl.col("sample").cast(pl.Int64)),
    )


def draw_placebo(*, settings: MsaSettings, day: date, pool: np.ndarray, size: int) -> np.ndarray:
    """Return up to `size` placebo ages, ascending, drawn without repeats from `pool`.

    The draw's seed is `(placebo_seed, day's ordinal)`, so the draw is a fixed function of the
    target day: the same in training and in the forecast, for every network seed. Two series share
    a draw only where their pools match, which differs when one series' own days are incomplete.

    Args:
        settings: The run settings.
        day: The target day.
        pool: The ages available to draw from.
        size: How many ages to draw.

    Returns:
        The ages; fewer than `size` where the pool is smaller.
    """
    rng = np.random.default_rng([settings.placebo_seed, day.toordinal()])
    n = min(size, len(pool))
    return np.sort(rng.choice(pool, size=n, replace=False)).astype(np.int64)


def history_ages(
    *,
    settings: MsaSettings,
    world: World,
    draw: HistoryDrawType,
    series: np.ndarray,
    day: np.ndarray,
) -> np.ndarray:
    """Return each sample's 14 history ages (days before the target day), -1 where absent.

    `recent` gives ages 1 to 14. A placebo draws from the ages `placebo_min_age` to
    `placebo_max_age` whose day has a complete row: complete weather, outside the lockdown windows,
    and every token published (`World.demand_complete_second`) by the sample's own origin, so a
    publication after the origin never changes which days a sample may draw.
    `placebo_keep_day_and_week` keeps ages 1 and 7 in rows 1 and 7 and fills the
    other 12 rows with 12 drawn ages, oldest last; `placebo_all` fills all 14 rows with drawn ages.

    Args:
        settings: The run settings.
        world: The world.
        draw: The arm's history rows.
        series: (N,) each sample's series index.
        day: (N,) each sample's target day number.

    Returns:
        (N, 14) Int64 ages.
    """
    n = len(series)
    if draw == "recent":
        return np.tile(np.arange(1, N_HISTORY + 1, dtype=np.int64), (n, 1))
    ok = world.placebo_pool_ok()
    origin_second = world.origin_hour[day] * SECONDS_PER_HOUR
    candidates = np.arange(settings.placebo_min_age, settings.placebo_max_age + 1, dtype=np.int64)
    kept = draw == "placebo_keep_day_and_week"
    size = N_HISTORY - 2 if kept else N_HISTORY
    out = np.full((n, N_HISTORY), -1, dtype=np.int64)
    for k in range(n):
        history_days = day[k] - candidates
        inside = history_days >= 0
        usable = ok[series[k], history_days[inside]] & (
            world.demand_complete_second[series[k], history_days[inside]] <= origin_second[k]
        )
        pool = candidates[inside][usable]
        drawn = draw_placebo(
            settings=settings, day=world.axis.day(number=int(day[k])), pool=pool, size=size
        )
        if kept:
            others = np.full(N_HISTORY - 2, -1, dtype=np.int64)
            others[: len(drawn)] = drawn
            out[k] = np.concatenate([[1], others[:5], [7], others[5:]])
        else:
            out[k, : len(drawn)] = drawn
    return out


def history_index(
    *,
    world: World,
    series: np.ndarray,
    day: np.ndarray,
    ages: np.ndarray,
    chunk: int = 2048,
) -> HistoryIndex:
    """Return the history days, the rows that exist, and the visible tokens of each sample.

    A history row exists where its age is valid and its weather covers every column (and, for a row
    other than row 1, its run was committed by the sample's origin). A row whose demand tokens are
    all hidden still exists, so its weather is read and only its demand tokens are masked. A
    token's demand is visible where its history row exists and its day lies outside every
    lockdown window, its hour ends at or before the target day's measured cutoff, and some
    settlement run had published the hour at or before the target day's origin (equality
    included). The value is that newest run's, so two samples that share a history token but not
    an origin can read different values.

    Args:
        world: The world.
        series: (N,) each sample's series index.
        day: (N,) each sample's target day number.
        ages: (N, 14) the history ages, -1 where absent.
        chunk: How many samples to look up at once.

    Returns:
        The index.
    """
    n = len(series)
    raw_day = day[:, None] - ages
    valid = (ages >= 1) & (raw_day >= 0)
    hist_day = np.where(valid, raw_day, 0)
    row1 = valid & (ages == 1)
    s = series[:, None]
    origin_second = world.origin_hour[day] * SECONDS_PER_HOUR
    own_ok = world.own_weather_ok()[s, hist_day]
    own_committed = (
        (world.own_available[s, hist_day] <= origin_second[:, None, None])
        | ~world.token_exists[hist_day]
    ).all(axis=-1)
    weather_ok = np.where(row1, world.row1_ok()[s, day[:, None]], own_ok & own_committed)
    exists = world.token_exists[hist_day]
    ends = world.token_hour[hist_day] + 1
    by_time = ends <= world.cutoff_hour[day][:, None, None]
    open_row = (valid & weather_ok & ~world.lockdown[hist_day])[:, :, None]
    value = np.zeros((n, ages.shape[1], N_COLUMNS), dtype=np.float32)
    published = np.full((n, ages.shape[1], N_COLUMNS), NO_SECOND, dtype=np.int64)
    candidate = np.zeros((n, ages.shape[1], N_COLUMNS), dtype=bool)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        window = slice(start, stop)
        known = np.broadcast_to(origin_second[window, None, None], exists[window].shape)
        got, second = world.vintages.lookup(
            series=np.broadcast_to(s[window, :, None], exists[window].shape),
            hours=np.where(
                exists[window], world.token_hour[hist_day[window]], world.vintages.first_hour
            ),
            known_by=known,
        )
        ok = exists[window] & by_time[window] & open_row[window] & ~np.isnan(got)
        candidate[window] = ok
        value[window] = np.where(ok, got, 0.0)
        published[window] = np.where(ok, second, NO_SECOND)
    row_exists = valid & weather_ok
    visible = candidate
    return HistoryIndex(
        ages=np.where(valid, ages, -1),
        day=hist_day,
        row1=row1,
        row_exists=row_exists,
        visible=visible,
        demand_mw=np.where(visible, value, 0.0).astype(np.float32),
        published=np.where(visible, published, NO_SECOND),
    )


def first_fully_visible_row(*, world: World, index: HistoryIndex) -> np.ndarray:
    """Return (N,) the first history row (1 to 14) whose existing tokens are all visible.

    Args:
        world: The world.
        index: The samples' history index.

    Returns:
        The 1-based row, 0 where no row of the sample is fully visible. A row that does not exist
        is never fully visible. The distribution of this value, by series, is what the write-up
        reports: for the national series it is 1, and for a GSP group it shows how many of the
        newest rows the publication delay hides.
    """
    token_exists = world.token_exists[index.day]
    full = index.row_exists & ((index.visible | ~token_exists).all(axis=-1))
    first = np.where(full.any(axis=1), full.argmax(axis=1) + 1, 0)
    return first.astype(np.int64)


def history_runs(
    *, world: World, series: np.ndarray, day: np.ndarray, index: HistoryIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Return (N, 14, 25) the ENS run behind each history token's weather and its commit second."""
    s = series[:, None]
    row1 = index.row1[:, :, None]
    runs = np.where(row1, world.row1_run[series, day][:, None, :], world.own_run[s, index.day])
    seconds = np.where(
        row1, world.row1_available[series, day][:, None, :], world.own_available[s, index.day]
    )
    return runs, seconds


def assert_history_known(
    *, world: World, series: np.ndarray, day: np.ndarray, index: HistoryIndex
) -> dict[str, int]:
    """Check that every history token a sample reads was known at the sample's origin.

    The rules, on every token of every existing row: the weather's run is on record, is no newer
    than the run the origin permits, and was committed at or before the origin; the token's lead
    from that run is 0 or more and within the table; every visible demand token ends at or before
    the target day's measured cutoff, which itself lies before the origin; every visible demand
    token's run was published at or before the origin, and the token's history day is outside the
    lockdown windows; and every history day is before the target day.

    Args:
        world: The world.
        series: (N,) each sample's series index.
        day: (N,) each sample's target day number.
        index: The samples' history index.

    Returns:
        The number of history tokens and of visible demand tokens checked.

    Raises:
        OriginError: If a token fails a rule.
    """
    runs, committed = history_runs(world=world, series=series, day=day, index=index)
    exists = index.row_exists[:, :, None] & world.token_exists[index.day]
    token = world.token_hour[index.day]
    permitted = world.permitted_run_hour[day][:, None, None]
    origin = world.origin_hour[day][:, None, None]
    origin_second = origin * SECONDS_PER_HOUR
    cutoff = world.cutoff_hour[day][:, None, None]
    lead = token - runs
    read = exists & (runs != NO_HOUR)
    rules = {
        "history weather read with no run": exists & (runs == NO_HOUR),
        "history weather from a run newer than permitted": read & (runs > permitted),
        "history weather from a run committed after the origin": read & (committed > origin_second),
        "history weather from a run with no commit time": read & (committed == NO_SECOND),
        "history weather lead outside the table": read
        & ((lead < 0) | (lead > world.max_lead_hours)),
        "history demand ends after the cutoff": index.visible & (token + 1 > cutoff),
        "history demand read where the cutoff is unknown": index.visible & (cutoff == NO_HOUR),
        "cutoff not before the origin": index.visible & (cutoff >= origin),
        "history demand published after the origin": index.visible
        & (index.published > origin_second),
        "history demand read with no publication time": index.visible
        & (index.published == NO_SECOND),
        "history demand read inside a lockdown window": index.visible
        & world.lockdown[index.day][:, :, None],
        "history day not before the target day": index.row_exists & (index.day >= day[:, None]),
    }
    failed = {label: int(mask.sum()) for label, mask in rules.items() if mask.any()}
    if failed:
        msg = f"history tokens read values not known at their origin: {failed}"
        raise OriginError(msg)
    return {"history_tokens": int(exists.sum()), "visible_demand_tokens": int(index.visible.sum())}


def history_inputs(
    *, world: World, series: np.ndarray, day: np.ndarray, index: HistoryIndex
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the raw history weather, raw weather pairs, and demand a sample reads, with numpy.

    Args:
        world: The world.
        series: (N,) each sample's series index.
        day: (N,) each sample's target day number.
        index: The samples' history index.

    Returns:
        The weather (N, 14, 25, W) and the raw weather pairs (N, 14, 25, 2), each zero in absent
        rows, and the demand in MW (N, 14, 25), zero where not visible.
    """
    s = series[:, None]
    row1 = index.row1[:, :, None, None]
    weather = np.where(
        row1, world.row1_weather[series, day][:, None], world.own_weather[s, index.day]
    )
    pair = np.where(row1, world.row1_pair[series, day][:, None], world.own_pair[s, index.day])
    present = index.row_exists[:, :, None, None]
    return (
        np.where(present, np.nan_to_num(weather), 0.0).astype(np.float32),
        np.where(present, np.nan_to_num(pair), 0.0).astype(np.float32),
        index.demand_mw,
    )


# ---------------------------------------------------------------------------------------------
# Standardised arrays
# ---------------------------------------------------------------------------------------------


def standardised(
    *, values: np.ndarray, columns: tuple[str, ...], standardiser: Standardiser
) -> np.ndarray:
    """Standardise and clip the last axis of a dense array as 799's `standardise` does, NaN kept.

    Args:
        values: An array (..., len(columns)).
        columns: The columns of the last axis.
        standardiser: The means and standard deviations.

    Returns:
        A float32 array of the same shape.
    """
    if not columns:
        return values.astype(np.float32)
    mean = np.array([standardiser[column][0] for column in columns], dtype=np.float64)
    std = np.array([standardiser[column][1] for column in columns], dtype=np.float64)
    return np.clip((values - mean) / std, -STANDARD_CLIP, STANDARD_CLIP).astype(np.float32)


def pick(*, values: np.ndarray, columns: tuple[str, ...], wanted: tuple[str, ...]) -> np.ndarray:
    """Return the last-axis slices of `wanted`, in order, of an array with columns `columns`."""
    position = {column: k for k, column in enumerate(columns)}
    return values[..., [position[column] for column in wanted]]


def product_statistics(*, layout: Layout, standardiser: Standardiser) -> np.ndarray:
    """Return (2, 2) the mean and standard deviation of the layout's two product columns.

    Args:
        layout: The arm's layout, whose weather block ends with `PRODUCT_COLUMNS`.
        standardiser: The standardiser.

    Returns:
        Row `k` holds the mean and the standard deviation of `PRODUCT_COLUMNS[k]`.

    Raises:
        ValueError: If the layout's weather block does not end with the two product columns.
    """
    if tuple(layout.weather[-len(PRODUCT_COLUMNS) :]) != PRODUCT_COLUMNS:
        msg = f"the layout's weather columns {layout.weather} do not end with {PRODUCT_COLUMNS}"
        raise ValueError(msg)
    return np.array([standardiser[column] for column in PRODUCT_COLUMNS], dtype=np.float64)


@dataclass
class StandardArrays:
    """The standardised dense arrays one chain moves to its device.

    Attributes:
        top_weather: (S, D, 25, W) the target row's weather encoder columns.
        top_history: (S, D, 25, H) the target row's temperature-history columns.
        top_mixer: (S, D, 25, X) the target row's spreads, lead, and fallback flag.
        datetime: (S, D, 25, T) the date-time columns (without the capacity levels).
        capacity_z: (S, D, 2) the standardised capacity levels.
        capacity_raw: (S, D, 2) the capacity levels in GW, NaN replaced by 0.
        own_weather: (S, D, 25, W - 2) each day's own-run history weather (the ENS means).
        row1_weather: (S, D, 25, W - 2) row 1's weather per target day.
        own_pair: (S, D, 25, 2) each day's own-run raw weather pairs.
        row1_pair: (S, D, 25, 2) row 1's raw weather pairs per target day.
        product_stats: (2, 2) the mean and standard deviation of the two product columns.
        target_z: (S, D, 25) the standardised target, NaN where unknown.
        imputed_tokens: Target tokens with a row whose input had a null set to 0.
    """

    top_weather: np.ndarray
    top_history: np.ndarray
    top_mixer: np.ndarray
    datetime: np.ndarray
    capacity_z: np.ndarray
    capacity_raw: np.ndarray
    own_weather: np.ndarray
    row1_weather: np.ndarray
    own_pair: np.ndarray
    row1_pair: np.ndarray
    product_stats: np.ndarray
    target_z: np.ndarray
    imputed_tokens: int


def standard_arrays(
    *, world: World, layout: Layout, standardiser: Standardiser, scale: TargetScale
) -> StandardArrays:
    """Standardise every dense array with the step's standardiser and the target scale.

    The history weather columns are the target row's weather encoder columns without the two
    products, so they take the same statistics; the products are formed on the device from the raw
    pairs and the capacity levels. A null input is set to 0, the training mean.

    Args:
        world: The world.
        layout: The arm's layout.
        standardiser: The standardiser of the layout's columns.
        scale: The target scale.

    Returns:
        The arrays.

    Raises:
        ValueError: If the world's history weather columns differ from the layout's.
    """
    means = tuple(layout.weather[: -len(PRODUCT_COLUMNS)])
    if tuple(world.weather_columns) != means:
        msg = f"history weather {world.weather_columns} differs from the layout's {means}"
        raise ValueError(msg)

    def part(names: tuple[str, ...]) -> np.ndarray:
        return standardised(
            values=pick(values=world.top, columns=world.top_columns, wanted=names),
            columns=names,
            standardiser=standardiser,
        )

    top_weather = part(tuple(layout.weather))
    top_history = part(tuple(layout.history))
    top_mixer = part(tuple(layout.mixer))
    datetime_columns = tuple(column for column in layout.datetime if column in DATETIME_COLUMNS)
    datetime_values = standardised(
        values=pick(values=world.datetime, columns=world.datetime_columns, wanted=datetime_columns),
        columns=datetime_columns,
        standardiser=standardiser,
    )
    capacity_z = standardised(
        values=world.capacity_raw, columns=CAPACITY_LEVEL_COLUMNS, standardiser=standardiser
    )
    nulls = np.concatenate([top_weather, top_history, top_mixer, datetime_values], axis=-1)
    capacity_null = np.isnan(capacity_z).any(axis=-1)[..., None]
    imputed = int(((np.isnan(nulls).any(axis=-1) | capacity_null) & world.top_present).sum())
    mean = scale.mean_mw[:, None, None]
    std = scale.std_mw[:, None, None]
    return StandardArrays(
        top_weather=np.nan_to_num(top_weather),
        top_history=np.nan_to_num(top_history),
        top_mixer=np.nan_to_num(top_mixer),
        datetime=np.nan_to_num(datetime_values),
        capacity_z=np.nan_to_num(capacity_z),
        capacity_raw=np.nan_to_num(world.capacity_raw),
        own_weather=np.nan_to_num(
            standardised(values=world.own_weather, columns=means, standardiser=standardiser)
        ),
        row1_weather=np.nan_to_num(
            standardised(values=world.row1_weather, columns=means, standardiser=standardiser)
        ),
        own_pair=np.nan_to_num(world.own_pair),
        row1_pair=np.nan_to_num(world.row1_pair),
        product_stats=product_statistics(layout=layout, standardiser=standardiser),
        target_z=((world.target_mw - mean) / std).astype(np.float32),
        imputed_tokens=imputed,
    )


# ---------------------------------------------------------------------------------------------
# The tables of one fold
# ---------------------------------------------------------------------------------------------


@dataclass
class Frames:
    """The tables of one chain's fold, read once.

    Attributes:
        grid: The date-time grid of every series and hour, with `column`.
        ens: The rows, with `column`, the date-time columns, and each training target as of the
            fold's training cutoff.
        vintages: Experiment 799's vintages table.
        ens_means: The hourly ENS means that the history weather reads.
        commit: Experiment 793's ENS commit times.
        holidays: The bank-holiday dates by nation.
    """

    grid: pl.DataFrame
    ens: pl.DataFrame
    vintages: pl.DataFrame
    ens_means: pl.DataFrame
    commit: pl.DataFrame
    holidays: dict[str, set[date]]


def build_frames(
    *, settings: MsaSettings, arm: MsaArm, month: str, root: Path, sealed: bool
) -> Frames:
    """Read the rows of the arm's origin up to the end of the test month, with the fold's targets.

    Args:
        settings: The run settings.
        arm: The arm.
        month: The test month.
        root: The output root, whose `tables/` holds the ENS-means cache.
        sealed: Whether `--sealed` was given; otherwise no sealed row is read.

    Returns:
        The tables. Experiment 799's origin and training-target checks have passed on the rows.
    """
    base = settings.base
    origin = settings.origin
    tables = input_tables(settings=settings)
    reference = reference_root()
    last_day = month_bounds(month=month)[1]
    rows = read_rows(settings=base, root=reference, origin=origin, sealed=sealed).filter(
        pl.col("local_date") <= last_day
    )
    assert_known_at_origin(settings=base, origin=origin, frame=rows)
    grid = build_grid(
        settings=base,
        tables=tables,
        source=source_dir(settings=base),
        first=rows.select(pl.col("time").min()).item(),
        last=rows.select(pl.col("time").max()).item(),
    )
    rows = with_calendar(rows=rows, grid=grid)
    cutoff = training_cutoff_time(month=month)
    vintages = read_vintages(root=reference)
    rows = apply_training_targets(frame=rows, vintages=vintages, cutoff=cutoff)
    assert_targets_known_at_cutoff(frame=rows, cutoff=cutoff)
    grid = with_column_index(frame=grid)
    columns = grid.select("series_id", "time", "column")
    return Frames(
        grid=grid,
        ens=rows.join(columns, on=["series_id", "time"], how="left"),
        vintages=vintages,
        ens_means=read_ens_means(
            tables=tables,
            cache=root / "tables" / ENS_MEANS_FILE,
            first_sealed=None if sealed else sealed_start(settings=base),
        ),
        commit=pl.read_parquet(tables / "ens_commit_times.parquet"),
        holidays=bank_holiday_sets(
            path=source_dir(settings=base) / INPUT_ARCHIVES["bank_holidays"]
        ),
    )
