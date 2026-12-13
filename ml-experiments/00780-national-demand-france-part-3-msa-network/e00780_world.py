"""Experiment 780: build the 15-by-25 grid samples of France and its 12 regions.

This module reads no torch, so its tests run on any CPU. One sample is one series and one target
day (a French calendar day). Its grid has 15 rows of 25 columns: row 0 is the target day, rows 1 to
14 are history rows, and column `j` is local hour `j`, with column 24 holding the second of the two
local hours that share a clock reading on the day the clocks go back. On the day the clocks go
forward the missing local hour's column does not exist (`World.token_exists` is False there).

The arrays come from experiment 778's tables, through experiment 779's builders:

- **The target row** reads experiment 779's ENS rows (`e00779_world.ens_frame`): the
  population-weighted ENS mean of the 8 variables and the inversion from the 00:00 UTC run that
  the origin allows (two days before the target day at 08:00 UTC), 779's temperature-history
  columns, the member spreads, and the lead. 779's `assert_known_at_origin` checks those rows.
- **The date-time columns** of every row are experiment 779's (`e00779_world.build_grid`).
- **The history weather** of a token at UTC hour `t` is the ENS mean of the run `min(day(t),
  newest permitted run)`, where `day(t)` is 00:00 UTC of `t`'s UTC date, so it comes from the first
  24 hours of the token's own day's run (leads 0 to 23). The newest permitted run binds only on row
  1, the day before the target day: at the 08:00 UTC origin, row 1's hours on its own UTC date read
  the run of two days before the target day (leads 24 to 47), because the day before's own run is
  published at 09:00 UTC. A run missing on disk falls back to the newest older run on disk whose
  lead reaches the token. Row 1's weather is therefore stored per target day (`row1_weather`) and
  every other row's per history day (`own_weather`).
- **The history demand** is experiment 778's raw hourly value of the series (null where ENTSO-E's
  download filled it), multiplied by the target day's regional rescaling factor, as 779 scales its
  lags, and standardised by the series' training mean and standard deviation. A token's demand is
  visible only where its hour ends at or before the measured cutoff of the target day (06:00 UTC on
  the day before at the 08:00 UTC origin), so row 1 is visible only up to the cutoff.

`history_ages` gives each sample's 14 history rows: ages 1 to 14 (days before the target day) for
`recent`, and the placebo draws of arms `q` and `p` (`draw_placebo`). `history_index` turns ages
into the history days, the rows that exist, and the visible tokens; `assert_history_known` checks
every history token against the origin; `history_inputs` assembles the raw history inputs with
numpy, which the look-ahead test's poison check and the torch assembly's equivalence test use.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from e00778_settings import CountrySettings, Origin
from e00778_tables import read_ens_hourly
from e00779_world import (
    STANDARD_CLIP,
    Layout,
    OriginError,
    Standardiser,
    TargetScale,
    hourly_values,
    sealed_start,
    series_index,
)
from e00780_settings import EXTRA_COLUMN, N_COLUMNS, N_HISTORY, HistoryDrawType, MsaSettings

NO_HOUR: Final[int] = -(2**62)
"""The hour stamp of a token or run that does not exist (far before every real hour)."""
EPOCH: Final[datetime] = datetime(1970, 1, 1)  # noqa: DTZ001 - 778's times are naive UTC
"""Hour stamps count whole hours from this naive UTC instant."""
HOURS_PER_DAY: Final[int] = 24
DAY_TYPE_HOLIDAY: Final[int] = 7
"""The day type of a French public holiday; Monday to Sunday are 0 to 6."""
DAY_TYPE_BRIDGE: Final[int] = 8
"""The day type of a bridge day that is not a public holiday."""
N_DAY_TYPES: Final[int] = 9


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
class World:
    """Every dense array of one arm and fold, before standardisation (S series, D days).

    Attributes:
        axis: The day axis.
        series_ids: The series, in index order (the national series first).
        token_hour: (D, 25) the UTC hour start of each token, in hours since `EPOCH`, `NO_HOUR`
            where the column does not exist that day.
        token_exists: (D, 25) whether the column exists that day.
        day_type: (D,) Monday to Sunday 0 to 6, a public holiday 7, a bridge day 8.
        demand_mw: (S, D, 25) the raw hourly demand, NaN where missing or filled.
        weather_columns: The history weather columns, in order.
        own_weather: (S, D, 25, W) the history weather of each day from its own run.
        own_run: (S, D, 25) the run behind each `own_weather` token, in hours since `EPOCH`.
        row1_weather: (S, D, 25, W) the weather of the day before target day `D` under the origin.
        row1_run: (S, D, 25) the run behind each `row1_weather` token.
        datetime_columns: The date-time columns, in order.
        datetime: (S, D, 25, T) the date-time columns of each token.
        top_columns: The target row's other columns (weather, history, mixer), in order.
        top: (S, D, 25, F) the target row's other columns.
        top_present: (S, D, 25) whether an ENS target row exists for the token.
        target_mw: (S, D, 25) the target in MW (rescaled for a region), NaN where unknown.
        factor: (S, D) the target day's regional rescaling factor (1 for the nation), NaN where the
            day has no ENS target row.
        top_run: (S, D) the ENS run of the target day's rows, in hours since `EPOCH`.
        cutoff_hour: (D,) the measured cutoff of target day `D`, in hours since `EPOCH`.
        origin_hour: (D,) the origin of target day `D`, in hours since `EPOCH`.
        permitted_run_hour: (D,) the newest ENS run the origin of target day `D` permits.
        publication_delay_hours: An ENS run counts as published this many hours after its start.
        max_lead_hours: The largest lead in experiment 778's hourly ENS table.
    """

    axis: DayAxis
    series_ids: tuple[str, ...]
    token_hour: np.ndarray
    token_exists: np.ndarray
    day_type: np.ndarray
    demand_mw: np.ndarray
    weather_columns: tuple[str, ...]
    own_weather: np.ndarray
    own_run: np.ndarray
    row1_weather: np.ndarray
    row1_run: np.ndarray
    datetime_columns: tuple[str, ...]
    datetime: np.ndarray
    top_columns: tuple[str, ...]
    top: np.ndarray
    top_present: np.ndarray
    target_mw: np.ndarray
    factor: np.ndarray
    top_run: np.ndarray
    cutoff_hour: np.ndarray
    origin_hour: np.ndarray
    permitted_run_hour: np.ndarray
    publication_delay_hours: int
    max_lead_hours: int

    def own_row_ok(self) -> np.ndarray:
        """Return (S, D): whether a day's own weather covers every column it has, and it has demand.

        Returns:
            The flags; a placebo row is drawn only from days where this holds.
        """
        weather = ~np.isnan(self.own_weather).any(axis=-1) | ~self.token_exists[None]
        demand = (~np.isnan(self.demand_mw) & self.token_exists[None]).any(axis=-1)
        return weather.all(axis=-1) & demand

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
        row_exists: (N, 14) whether the row exists: its age is valid, its weather covers every
            column, and at least one token's demand is visible.
        visible: (N, 14, 25) whether each token's demand may be read.
    """

    ages: np.ndarray
    day: np.ndarray
    row1: np.ndarray
    row_exists: np.ndarray
    visible: np.ndarray


# ---------------------------------------------------------------------------------------------
# Tokens, days, and the dense layout
# ---------------------------------------------------------------------------------------------


def hour_stamp(*, times: pl.Expr) -> pl.Expr:
    """Return whole hours since `EPOCH` of a naive UTC `Datetime` expression, as Int64."""
    return (times - pl.lit(EPOCH)).dt.total_hours().cast(pl.Int64)


def hour_of(*, stamp: int) -> datetime:
    """Return the naive UTC instant of an hour stamp."""
    return EPOCH + timedelta(hours=int(stamp))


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


def token_axis(
    *, grid: pl.DataFrame, axis: DayAxis, national_series_id: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the token hour stamps, the token existence, and the day types of every day.

    Args:
        grid: The output of `e00779_world.build_grid`, with `column` added.
        axis: The day axis.
        national_series_id: The series whose rows give the calendar (every series shares it).

    Returns:
        `token_hour` (D, 25), `token_exists` (D, 25), and `day_type` (D,).
    """
    rows = grid.filter(pl.col("series_id") == national_series_id).with_columns(
        day=axis.numbers(dates=pl.col("local_date")), stamp=hour_stamp(times=pl.col("time"))
    )
    rows = rows.filter((pl.col("day") >= 0) & (pl.col("day") < axis.n_days))
    token_hour = np.full((axis.n_days, N_COLUMNS), NO_HOUR, dtype=np.int64)
    token_hour[rows["day"].to_numpy(), rows["column"].to_numpy()] = rows["stamp"].to_numpy()
    days = rows.group_by("day").agg(
        weekday=pl.col("local_date").first().dt.weekday() - 1,
        holiday=pl.col("public_holiday_flag").max(),
        bridge=pl.col("bridge_day_flag").max(),
    )
    day_type = np.zeros(axis.n_days, dtype=np.int64)
    kind = days.select(
        "day",
        kind=pl.when(pl.col("holiday") > 0)
        .then(DAY_TYPE_HOLIDAY)
        .when(pl.col("bridge") > 0)
        .then(DAY_TYPE_BRIDGE)
        .otherwise(pl.col("weekday"))
        .cast(pl.Int64),
    )
    day_type[kind["day"].to_numpy()] = kind["kind"].to_numpy()
    return token_hour, token_hour != NO_HOUR, day_type


def demand_array(
    *,
    tables: Path,
    country: CountrySettings,
    grid: pl.DataFrame,
    axis: DayAxis,
    series_ids: tuple[str, ...],
    sealed: bool,
) -> np.ndarray:
    """Return (S, D, 25) the raw hourly demand of every series, NaN where missing or filled.

    Args:
        tables: Experiment 778's tables folder.
        country: The country settings.
        grid: The grid with `column`.
        axis: The day axis.
        series_ids: The series in index order.
        sealed: Whether to read the sealed months too.

    Returns:
        The array.
    """
    values = hourly_values(tables=tables, country=country, sealed=sealed)
    rows = grid.select("series_id", "time", "local_date", "column").join(
        values, on=["series_id", "time"], how="inner"
    )
    return dense(frame=rows, columns=("value_mw",), axis=axis, series_ids=series_ids)[..., 0]


# ---------------------------------------------------------------------------------------------
# History weather
# ---------------------------------------------------------------------------------------------


def read_ens(
    *, tables: Path, columns: tuple[str, ...], country: CountrySettings, sealed: bool
) -> pl.DataFrame:
    """Read experiment 778's hourly ENS table: keys, lead, and the weather columns.

    Args:
        tables: Experiment 778's tables folder.
        columns: The weather columns.
        country: The country settings.
        sealed: Whether to read the sealed months too.

    Returns:
        Columns `init_time`, `valid_time`, `lead_hours`, `series_id`, and `columns`, without any
        run or valid time in the sealed months unless `sealed`.
    """
    scan = read_ens_hourly(
        folder=tables / "ens_hourly",
        columns=["init_time", "valid_time", "lead_hours", "series_id", *columns],
    )
    if not sealed:
        first_sealed = sealed_start(country=country)
        scan = scan.filter(
            (pl.col("valid_time") < first_sealed) & (pl.col("init_time") < first_sealed)
        )
    return scan.collect()


def resolve_runs(*, wanted: pl.DataFrame, ens: pl.DataFrame, max_lead_hours: int) -> pl.DataFrame:
    """Give each token the newest run on disk at or before its wanted run that reaches its hour.

    Args:
        wanted: Rows with `series_id`, `time`, and `wanted_run` (naive UTC).
        ens: The output of `read_ens`.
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


def history_weather(
    *,
    grid: pl.DataFrame,
    ens: pl.DataFrame,
    axis: DayAxis,
    series_ids: tuple[str, ...],
    columns: tuple[str, ...],
    origin: Origin,
    max_lead_hours: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the own-run history weather of every day and the row-1 weather of every target day.

    Args:
        grid: The grid with `column`, covering every history day.
        ens: The output of `read_ens`.
        axis: The day axis.
        series_ids: The series in index order.
        columns: The weather columns.
        origin: The origin, which sets the newest run row 1 may read.
        max_lead_hours: The largest lead the table holds.

    Returns:
        `own_weather` (S, D, 25, W), `own_run` (S, D, 25), `row1_weather` (S, D, 25, W), and
        `row1_run` (S, D, 25); a run is in hours since `EPOCH`, `NO_HOUR` where none was read.
    """
    tokens = grid.select("series_id", "time", "local_date", "column")
    own = resolve_runs(
        wanted=tokens.with_columns(wanted_run=pl.col("time").dt.truncate("1d")),
        ens=ens,
        max_lead_hours=max_lead_hours,
    )
    permitted = (pl.col("local_date") + pl.duration(days=1 - origin.ens_run_days_before)).cast(
        pl.Datetime("us")
    )
    row1 = resolve_runs(
        wanted=tokens.with_columns(
            wanted_run=pl.min_horizontal(pl.col("time").dt.truncate("1d"), permitted)
        ),
        ens=ens,
        max_lead_hours=max_lead_hours,
    ).with_columns(local_date=pl.col("local_date") + pl.duration(days=1))
    arrays = []
    for frame in (own, row1):
        arrays += [
            dense(frame=frame, columns=columns, axis=axis, series_ids=series_ids),
            run_stamps(frame=frame, axis=axis, series_ids=series_ids),
        ]
    return arrays[0], arrays[1], arrays[2], arrays[3]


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


# ---------------------------------------------------------------------------------------------
# The world of one arm and fold
# ---------------------------------------------------------------------------------------------


def target_columns(*, layout: Layout) -> tuple[str, ...]:
    """Return the target row's columns besides the date-time columns: weather, history, mixer."""
    return (*layout.weather, *layout.history, *layout.mixer)


def build_world(
    *,
    settings: MsaSettings,
    tables: Path,
    origin: Origin,
    grid: pl.DataFrame,
    ens_rows: pl.DataFrame,
    layout: Layout,
    sealed: bool = False,
) -> World:
    """Build every dense array of one arm and fold.

    Args:
        settings: The run settings.
        tables: Experiment 778's tables folder.
        origin: The arm's origin.
        grid: The output of `e00779_world.build_grid` from `history_margin_days` before the first
            ENS day to the end of the test month, with `column` added.
        ens_rows: The output of `e00779_world.ens_frame` for the same days, with `column` added.
        layout: The arm's layout (`e00779_world.layout_for`).
        sealed: Whether to read the sealed months too.

    Returns:
        The world.
    """
    country = settings.country
    series_ids = tuple(country.series_ids)
    first = grid["local_date"].min()
    last = grid["local_date"].max()
    if not isinstance(first, date) or not isinstance(last, date):
        msg = "the grid has no rows"
        raise TypeError(msg)
    axis = day_axis(first_day=first, last_day=last)
    token_hour, token_exists, day_type = token_axis(
        grid=grid, axis=axis, national_series_id=country.national_series_id
    )
    weather_columns = tuple(layout.weather)
    ens = read_ens(tables=tables, columns=weather_columns, country=country, sealed=sealed)
    max_lead = int(ens["lead_hours"].cast(pl.Int64).to_numpy().max(initial=0))
    own, own_run, row1, row1_run = history_weather(
        grid=grid,
        ens=ens,
        axis=axis,
        series_ids=series_ids,
        columns=weather_columns,
        origin=origin,
        max_lead_hours=max_lead,
    )
    datetime_columns = tuple(layout.datetime)
    top_columns = target_columns(layout=layout)
    days = (
        ens_rows.group_by("series_id", "local_date")
        .agg(
            factor=pl.col("rescale_factor").first(),
            factor_values=pl.col("rescale_factor").n_unique(),
            run=hour_stamp(times=pl.col("ens_init_time").first()),
            cutoff=hour_stamp(times=pl.col("measured_cutoff").first()),
            origin=hour_stamp(times=pl.col("origin_time").first()),
        )
        .with_columns(day=axis.numbers(dates=pl.col("local_date")))
    )
    if (days["factor_values"] > 1).any():
        msg = "a target day's regional rescaling factor differs between its hours"
        raise ValueError(msg)
    index = series_index(country=country)
    s = days["series_id"].replace_strict(index, return_dtype=pl.Int64).to_numpy()
    d = days["day"].to_numpy()
    factor = np.full((len(series_ids), axis.n_days), np.nan, dtype=np.float32)
    factor[s, d] = days["factor"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    national = days["series_id"].to_numpy() == country.national_series_id
    factor[s[national], d[national]] = 1.0
    top_run = np.full((len(series_ids), axis.n_days), NO_HOUR, dtype=np.int64)
    top_run[s, d] = days["run"].fill_null(NO_HOUR).to_numpy()
    cutoff = np.full(axis.n_days, NO_HOUR, dtype=np.int64)
    cutoff[d] = days["cutoff"].fill_null(NO_HOUR).to_numpy()
    origin_hour = np.full(axis.n_days, NO_HOUR, dtype=np.int64)
    origin_hour[d] = days["origin"].fill_null(NO_HOUR).to_numpy()
    permitted = np.array(
        [
            hour_stamp_of(
                instant=datetime.combine(
                    axis.day(number=n) - timedelta(days=origin.ens_run_days_before),
                    datetime.min.time(),
                )
            )
            for n in range(axis.n_days)
        ],
        dtype=np.int64,
    )
    present = dense(
        frame=ens_rows.with_columns(present=pl.lit(1.0)),
        columns=("present",),
        axis=axis,
        series_ids=series_ids,
        fill=0.0,
    )[..., 0]
    return World(
        axis=axis,
        series_ids=series_ids,
        token_hour=token_hour,
        token_exists=token_exists,
        day_type=day_type,
        demand_mw=demand_array(
            tables=tables,
            country=country,
            grid=grid,
            axis=axis,
            series_ids=series_ids,
            sealed=sealed,
        ),
        weather_columns=weather_columns,
        own_weather=own,
        own_run=own_run,
        row1_weather=row1,
        row1_run=row1_run,
        datetime_columns=datetime_columns,
        datetime=dense(frame=grid, columns=datetime_columns, axis=axis, series_ids=series_ids),
        top_columns=top_columns,
        top=dense(frame=ens_rows, columns=top_columns, axis=axis, series_ids=series_ids),
        top_present=present > 0,
        target_mw=dense(frame=ens_rows, columns=("target_mw",), axis=axis, series_ids=series_ids)[
            ..., 0
        ],
        factor=factor,
        top_run=top_run,
        cutoff_hour=cutoff,
        origin_hour=origin_hour,
        permitted_run_hour=permitted,
        publication_delay_hours=country.ens_publication_delay_hours,
        max_lead_hours=max_lead,
    )


def hour_stamp_of(*, instant: datetime) -> int:
    """Return whole hours since `EPOCH` of a naive UTC instant."""
    return int((instant - EPOCH).total_seconds() // 3600)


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
    origin: the same in training and in the forecast, for every network seed and every arm.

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
    `placebo_max_age` whose day has a complete row (`World.own_row_ok`):
    `placebo_keep_day_and_week` keeps ages 1 and 7 in rows 1 and 7 and fills the other 12 rows
    with 12 drawn ages, oldest last; `placebo_all` fills all 14 rows with drawn ages.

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
    ok = world.own_row_ok()
    candidates = np.arange(settings.placebo_min_age, settings.placebo_max_age + 1, dtype=np.int64)
    kept = draw == "placebo_keep_day_and_week"
    size = N_HISTORY - 2 if kept else N_HISTORY
    out = np.full((n, N_HISTORY), -1, dtype=np.int64)
    for k in range(n):
        history_days = day[k] - candidates
        inside = history_days >= 0
        pool = candidates[inside][ok[series[k], history_days[inside]]]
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
    *, world: World, series: np.ndarray, day: np.ndarray, ages: np.ndarray
) -> HistoryIndex:
    """Return the history days, the rows that exist, and the visible tokens of each sample.

    Args:
        world: The world.
        series: (N,) each sample's series index.
        day: (N,) each sample's target day number.
        ages: (N, 14) the history ages, -1 where absent.

    Returns:
        The index.
    """
    raw_day = day[:, None] - ages
    valid = (ages >= 1) & (raw_day >= 0)
    hist_day = np.where(valid, raw_day, 0)
    row1 = valid & (ages == 1)
    s = series[:, None]
    weather_ok = np.where(row1, world.row1_ok()[s, day[:, None]], world.own_row_ok()[s, hist_day])
    exists = world.token_exists[hist_day]
    finite = ~np.isnan(world.demand_mw[s, hist_day])
    ends = world.token_hour[hist_day] + 1
    by_time = ends <= world.cutoff_hour[day][:, None, None]
    candidate = exists & finite & by_time & (valid & weather_ok)[:, :, None]
    row_exists = valid & weather_ok & candidate.any(axis=-1)
    return HistoryIndex(
        ages=np.where(valid, ages, -1),
        day=hist_day,
        row1=row1,
        row_exists=row_exists,
        visible=candidate & row_exists[:, :, None],
    )


def history_runs(
    *, world: World, series: np.ndarray, day: np.ndarray, index: HistoryIndex
) -> np.ndarray:
    """Return (N, 14, 25) the ENS run behind each history token's weather, as an hour stamp."""
    s = series[:, None]
    own = world.own_run[s, index.day]
    row1 = world.row1_run[series, day][:, None, :]
    return np.where(index.row1[:, :, None], row1, own)


def assert_history_known(
    *, world: World, series: np.ndarray, day: np.ndarray, index: HistoryIndex
) -> dict[str, int]:
    """Check that every history token a sample reads was known at the sample's origin.

    The rules, on every token of every existing row: the weather's run is on record, is no newer
    than the run the origin permits, and was published by the origin; the token's lead from that
    run is 0 or more and within the table; every visible demand token ends at or before the
    target day's measured cutoff, which itself lies before the origin; and every history day is
    before the target day.

    Args:
        world: The world.
        series: (N,) each sample's series index.
        day: (N,) each sample's target day number.
        index: The samples' history index.

    Returns:
        The number of tokens and of visible demand tokens checked.

    Raises:
        OriginError: If a token fails a rule.
    """
    runs = history_runs(world=world, series=series, day=day, index=index)
    exists = index.row_exists[:, :, None] & world.token_exists[index.day]
    token = world.token_hour[index.day]
    permitted = world.permitted_run_hour[day][:, None, None]
    origin = world.origin_hour[day][:, None, None]
    cutoff = world.cutoff_hour[day][:, None, None]
    lead = token - runs
    rules = {
        "history weather read with no run": exists & (runs == NO_HOUR),
        "history weather from a run newer than permitted": exists
        & (runs != NO_HOUR)
        & (runs > permitted),
        "history weather from a run published after the origin": exists
        & (runs != NO_HOUR)
        & (runs + world.publication_delay_hours > origin),
        "history weather lead outside the table": exists
        & (runs != NO_HOUR)
        & ((lead < 0) | (lead > world.max_lead_hours)),
        "history demand ends after the cutoff": index.visible & (token + 1 > cutoff),
        "history demand read where the cutoff is unknown": index.visible & (cutoff == NO_HOUR),
        "cutoff not before the origin": index.visible & (cutoff >= origin),
        "history day not before the target day": index.row_exists & (index.day >= day[:, None]),
    }
    failed = {label: int(mask.sum()) for label, mask in rules.items() if mask.any()}
    if failed:
        msg = f"history tokens read values not known at their origin: {failed}"
        raise OriginError(msg)
    return {"history_tokens": int(exists.sum()), "visible_demand_tokens": int(index.visible.sum())}


def history_inputs(
    *, world: World, series: np.ndarray, day: np.ndarray, index: HistoryIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Return the raw history weather and the rescaled history demand a sample reads, with numpy.

    Args:
        world: The world.
        series: (N,) each sample's series index.
        day: (N,) each sample's target day number.
        index: The samples' history index.

    Returns:
        The weather (N, 14, 25, W), zero in absent rows, and the demand in MW times the target
        day's factor (N, 14, 25), zero where not visible.
    """
    s = series[:, None]
    own = world.own_weather[s, index.day]
    row1 = world.row1_weather[series, day][:, None]
    weather = np.where(index.row1[:, :, None, None], row1, own)
    weather = np.where(index.row_exists[:, :, None, None], np.nan_to_num(weather), 0.0)
    demand = world.demand_mw[s, index.day] * world.factor[series, day][:, None, None]
    return weather.astype(np.float32), np.where(index.visible, demand, 0.0).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Standardised arrays
# ---------------------------------------------------------------------------------------------


def standardised(
    *, values: np.ndarray, columns: tuple[str, ...], standardiser: Standardiser
) -> np.ndarray:
    """Standardise and clip the last axis of a dense array as 779's `standardise` does, NaN kept.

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


@dataclass
class StandardArrays:
    """The standardised dense arrays one chain moves to its device.

    Attributes:
        top_weather: (S, D, 25, W) the target row's weather encoder columns.
        top_history: (S, D, 25, H) the target row's temperature-history columns.
        top_mixer: (S, D, 25, X) the target row's spreads and lead.
        datetime: (S, D, 25, T) the date-time columns.
        own_weather: (S, D, 25, W) each day's own-run history weather.
        row1_weather: (S, D, 25, W) row 1's weather per target day.
        target_z: (S, D, 25) the standardised target, NaN where unknown.
        imputed_tokens: Target tokens with an ENS row whose input had a null set to 0.
    """

    top_weather: np.ndarray
    top_history: np.ndarray
    top_mixer: np.ndarray
    datetime: np.ndarray
    own_weather: np.ndarray
    row1_weather: np.ndarray
    target_z: np.ndarray
    imputed_tokens: int


def standard_arrays(
    *, world: World, layout: Layout, standardiser: Standardiser, scale: TargetScale
) -> StandardArrays:
    """Standardise every dense array with the step's standardiser and the target scale.

    The history weather columns are the target row's weather encoder columns, so they take the
    same statistics. A null input is set to 0, the training mean.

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
    if tuple(world.weather_columns) != tuple(layout.weather):
        msg = f"history weather {world.weather_columns} differs from the layout {layout.weather}"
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
    datetime_values = standardised(
        values=pick(values=world.datetime, columns=world.datetime_columns, wanted=layout.datetime),
        columns=tuple(layout.datetime),
        standardiser=standardiser,
    )
    nulls = np.concatenate([top_weather, top_history, top_mixer, datetime_values], axis=-1)
    imputed = int((np.isnan(nulls).any(axis=-1) & world.top_present).sum())
    weather_names = tuple(layout.weather)
    mean = scale.mean_mw[:, None, None]
    std = scale.std_mw[:, None, None]
    return StandardArrays(
        top_weather=np.nan_to_num(top_weather),
        top_history=np.nan_to_num(top_history),
        top_mixer=np.nan_to_num(top_mixer),
        datetime=np.nan_to_num(datetime_values),
        own_weather=np.nan_to_num(
            standardised(values=world.own_weather, columns=weather_names, standardiser=standardiser)
        ),
        row1_weather=np.nan_to_num(
            standardised(
                values=world.row1_weather, columns=weather_names, standardiser=standardiser
            )
        ),
        target_z=((world.target_mw - mean) / std).astype(np.float32),
        imputed_tokens=imputed,
    )
