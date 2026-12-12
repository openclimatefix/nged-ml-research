"""Experiment 779: build the pooled rows of France and its 12 regions from experiment 778's tables.

This module reads no torch, so its tests run on any CPU. It turns experiment 778's built tables
into the arrays one chain trains and forecasts on:

- **An hourly grid per series** (`build_grid`): the local calendar, experiment 778's daily calendar
  (holidays, bridge days, the school-holiday share, the clock change, and the tariff columns known
  at the origin), and the date-time columns K1's date-time encoder reads, including the height of
  the sun at each series' population-weighted centre.
- **The ENS rows of one origin** (`ens_frame`): the grid joined to experiment 778's
  `weather_<origin>` table, with 779's own day lag and the target day's forecast mean temperature.
  The day lag of a target hour `t` is the demand of the hour `t - k` days, for the smallest whole
  `k` of at least 1 whose hour ends at or before the measured cutoff (06:00 UTC on the day before
  at the 08:00 UTC origin), so the 24 lag values of a target day are the 24 hours of demand ending
  at the cutoff. The week lag is experiment 778's: the same local hour 7 local days earlier. Both
  lags of a regional series are multiplied by the target day's rescaling factor, as the target is.
- **The station rows** (`station_frame`) of the station pre-training control: the measured
  population-weighted temperature and dew point at the target hour, from 2015, with the same lags.
- **The input layout of an arm and step** (`layout_for`), the standardiser, the target scale, the
  rows of each step with their weights (`select_rows`), and the expected-input table that K1's lag
  encoder reads at each lag's own time (`expected_table`).

Every input with a valid time is checked against the origin by `assert_known_at_origin`, which the
chain runs on every frame it builds; `e00779_lookahead.py` runs experiment 778's row-by-row
`check_frame` on the same frames.
"""

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from e00778_gate import by_local_hour_days_later, local_columns
from e00778_settings import CountrySettings, Origin
from e00778_tables import history_column_names, series_values
from e00779_settings import (
    HELD_WEEK_ANCHOR,
    HELD_WEEK_PERIOD,
    HISTORY_DAY_MEAN,
    NO_HISTORY_ARM,
    Arm,
    RunSettings,
    Step,
)
from studies.solar import zenith

DAYS_PER_WEEK: Final[int] = 7
HOURS_PER_DAY: Final[int] = 24
CHRISTMAS_WINDOW_DAYS: Final[int] = 30
"""Days from Christmas are clipped to this many days either side and divided by it."""
LEAD_SCALE_HOURS: Final[float] = 72.0
"""The lead column is the ENS lead in hours over this."""
STANDARD_CLIP: Final[float] = 5.0
"""Every standardised input column is clipped to this many standard deviations."""
DATETIME_COLUMNS: Final[tuple[str, ...]] = (
    "hour_sin",
    "hour_cos",
    *(f"weekday_{day}" for day in range(1, 8)),
    "public_holiday_flag",
    "bridge_day_flag",
    "school_holiday_share",
    "days_from_christmas",
    "summer_time_flag",
    "clock_change_flag",
    "sun_height",
    "doy_sin",
    "doy_cos",
    "tariff_blue",
    "tariff_white",
    "tariff_red",
    "tariff_red_days_left_scaled",
)
"""K1's date-time encoder inputs for a French day (22 columns)."""
LEAD_COLUMN: Final[str] = "lead_scaled"
LAG_BLOCK: Final[tuple[str, ...]] = (
    "day_lag_value",
    "day_lag_missing",
    "day_lag_age",
    "week_lag_value",
    "week_lag_missing",
    "week_lag_age",
    "day_lag_index",
    "week_lag_index",
    "knot_position",
)
"""The trailing columns of every input row: K1's two lags (value, missing flag, age in weeks), the
grid index of each lag's own hour in the expected-input table (-1 where it has no weather), and
the knot position of the offset."""
STATION_WEATHER: Final[dict[str, str]] = {
    "temperature_2m_mean": "station_temperature_c",
    "dew_point_temperature_2m_mean": "station_dew_point_c",
}
"""The ENS columns of the station control's weather encoder, and the station columns that fill
the same slots in pre-training."""


@dataclass(frozen=True)
class Layout:
    """Which columns fill each block of an input row, in order.

    Attributes:
        weather: The weather encoder's weather columns.
        history: The weather encoder's temperature-history columns (K1's B1 block).
        datetime: The date-time encoder's columns.
        mixer: The extra columns only the mixer reads (spreads and lead; for the station control
            also the six other ENS means and the history).
    """

    weather: tuple[str, ...]
    history: tuple[str, ...]
    datetime: tuple[str, ...]
    mixer: tuple[str, ...]

    @property
    def features(self) -> tuple[str, ...]:
        """Return every standardised column, in row order."""
        return (*self.weather, *self.history, *self.datetime, *self.mixer)

    @property
    def n_features(self) -> int:
        """Return how many standardised columns precede the lag block."""
        return len(self.features)

    @property
    def expected(self) -> tuple[str, ...]:
        """Return the columns of the expected-input table: weather, then date-time."""
        return (*self.weather, *self.datetime)


@dataclass(frozen=True)
class TargetScale:
    """Each series' training mean and standard deviation of the target, in MW.

    Attributes:
        series_ids: The series, in index order.
        mean_mw: The mean of each series over the fold's ENS training rows.
        std_mw: The standard deviation of each series over the same rows.
    """

    series_ids: tuple[str, ...]
    mean_mw: np.ndarray
    std_mw: np.ndarray


Standardiser = dict[str, tuple[float, float]]
"""Column name mapped to its training mean and standard deviation."""


@dataclass
class Arrays:
    """The arrays of one row set, ready to move to a device.

    Attributes:
        x: The input rows, float32, `layout.n_features + len(LAG_BLOCK)` columns.
        z: The standardised target, float32 (NaN where the target is unknown).
        series: Each row's series index.
        weight: Each row's loss weight, float32.
        keys: Columns `series_id`, `time`, and `local_date` of each row.
        imputed: How many rows had a null feature set to the training mean.
    """

    x: np.ndarray
    z: np.ndarray
    series: np.ndarray
    weight: np.ndarray
    keys: pl.DataFrame
    imputed: int


# ---------------------------------------------------------------------------------------------
# Inputs and the hourly grid
# ---------------------------------------------------------------------------------------------


def series_index(*, country: CountrySettings) -> dict[str, int]:
    """Return each series id's index, the national series first."""
    return {series: index for index, series in enumerate(country.series_ids)}


def centres(*, tables: Path) -> pl.DataFrame:
    """Return each series' population-weighted centre from experiment 778's ENS cell weights.

    Args:
        tables: Experiment 778's tables folder.

    Returns:
        Columns `series_id`, `latitude`, and `longitude`.
    """
    return (
        pl.read_parquet(tables / "cell_weights.parquet")
        .group_by("series_id")
        .agg(
            latitude=(pl.col("latitude") * pl.col("weight")).sum() / pl.col("weight").sum(),
            longitude=(pl.col("longitude") * pl.col("weight")).sum() / pl.col("weight").sum(),
        )
        .sort("series_id")
    )


def _sun_height(*, times: pl.Series, latitude: float, longitude: float) -> np.ndarray:
    """Return the sine of the sun's elevation at the middle of each hour.

    Args:
        times: Naive UTC hour starts.
        latitude: Degrees north.
        longitude: Degrees east.

    Returns:
        One value per hour; negative below the horizon.
    """
    middles = (times + timedelta(minutes=30)).dt.replace_time_zone("UTC")
    angles = zenith(stamps=middles, latitude=latitude, longitude=longitude)
    return np.cos(np.radians(angles))


def build_grid(
    *, settings: RunSettings, tables: Path, first: datetime, last: datetime
) -> pl.DataFrame:
    """Return one row per series and UTC hour from `first` to `last`, with the date-time columns.

    Args:
        settings: The run settings.
        tables: Experiment 778's tables folder.
        first: The first hour.
        last: The last hour.

    Returns:
        Columns `series_id`, `time`, the local columns, experiment 778's calendar columns, and
        every column of `DATETIME_COLUMNS`, sorted by series and time.
    """
    country = settings.country
    hours = pl.DataFrame({"time": pl.datetime_range(first, last, interval="1h", eager=True)}).cast(
        {"time": pl.Datetime("us")}
    )
    hours = hours.with_columns(**local_columns(settings=country, time=pl.col("time")))
    calendar = pl.read_parquet(tables / "calendar_daily.parquet")
    places = centres(tables=tables)
    pieces = []
    for series_id in country.series_ids:
        place = places.filter(pl.col("series_id") == series_id)
        sun = _sun_height(
            times=hours["time"],
            latitude=float(place["latitude"].item()),
            longitude=float(place["longitude"].item()),
        )
        pieces.append(hours.with_columns(series_id=pl.lit(series_id), sun_height=pl.Series(sun)))
    grid = pl.concat(pieces).join(calendar, on=["series_id", "local_date"], how="left")
    christmas = pl.date(pl.col("local_date").dt.year(), 12, 25)
    to_this = (pl.col("local_date") - christmas).dt.total_days()
    to_last = (
        pl.col("local_date") - pl.date(pl.col("local_date").dt.year() - 1, 12, 25)
    ).dt.total_days()
    signed = pl.when(to_this.abs() <= to_last.abs()).then(to_this).otherwise(to_last)
    hour_angle = 2 * np.pi * pl.col("local_hour").cast(pl.Float64) / HOURS_PER_DAY
    year_angle = 2 * np.pi * (pl.col("local_date").dt.ordinal_day().cast(pl.Float64) - 1) / 365.25
    colour = pl.col("tariff_colour_previous_day")
    red_days = float(country.tariff_red_days_per_season or 1)
    return grid.with_columns(
        hour_sin=hour_angle.sin(),
        hour_cos=hour_angle.cos(),
        **{
            f"weekday_{day}": (pl.col("local_date").dt.weekday() == day).cast(pl.Float64)
            for day in range(1, 8)
        },
        public_holiday_flag=pl.col("public_holiday").fill_null(value=False).cast(pl.Float64),
        bridge_day_flag=pl.col("bridge_day").fill_null(value=False).cast(pl.Float64),
        school_holiday_share=pl.col("school_holiday_share").fill_null(0.0),
        days_from_christmas=signed.clip(-CHRISTMAS_WINDOW_DAYS, CHRISTMAS_WINDOW_DAYS).cast(
            pl.Float64
        )
        / CHRISTMAS_WINDOW_DAYS,
        summer_time_flag=pl.col("summer_time").cast(pl.Float64),
        clock_change_flag=pl.col("clock_change_day").fill_null(value=False).cast(pl.Float64),
        doy_sin=year_angle.sin(),
        doy_cos=year_angle.cos(),
        tariff_blue=(colour == 0).fill_null(value=False).cast(pl.Float64),
        tariff_white=(colour == 1).fill_null(value=False).cast(pl.Float64),
        tariff_red=(colour == 2).fill_null(value=False).cast(pl.Float64),
        tariff_red_days_left_scaled=pl.col("tariff_red_days_left").cast(pl.Float64).fill_null(0.0)
        / red_days,
    ).sort("series_id", "time")


def sealed_start(*, country: CountrySettings) -> datetime:
    """Return the first sealed instant: local midnight starting `sealed_from_month`, as naive UTC.

    Args:
        country: The country settings.

    Returns:
        The instant; no row at or after it is read unless a script is given `--sealed`.
    """
    year, month = (int(part) for part in country.sealed_from_month.split("-"))
    local = datetime(year, month, 1, tzinfo=ZoneInfo(country.time_zone))
    return local.astimezone(UTC).replace(tzinfo=None)


def before_sealed(*, country: CountrySettings, sealed: bool) -> pl.Expr:
    """Return the filter that keeps only valid times before the sealed months, unless `sealed`.

    Args:
        country: The country settings.
        sealed: Whether `--sealed` was given, which keeps every row.

    Returns:
        A Boolean expression on the naive UTC `time` column.
    """
    if sealed:
        return pl.lit(value=True)
    return pl.col("time") < sealed_start(country=country)


def read_weather(
    *,
    tables: Path,
    origin: Origin,
    columns: list[str] | None,
    country: CountrySettings,
    sealed: bool = False,
) -> pl.DataFrame:
    """Read experiment 778's `weather_<origin>` table, every year, before the sealed months.

    Args:
        tables: Experiment 778's tables folder.
        origin: The origin.
        columns: The columns to read, or None for every column.
        country: The country settings.
        sealed: Whether to read the sealed months too.

    Returns:
        The rows.
    """
    paths = sorted((tables / f"weather_{origin.name}").glob("*.parquet"))
    frame = pl.scan_parquet(paths).filter(before_sealed(country=country, sealed=sealed))
    if columns is not None:
        frame = frame.select(columns)
    return frame.collect()


def chain_weather_columns(*, settings: RunSettings) -> list[str]:
    """Return the weather-table columns a chain reads: keys, inputs, target, and provenance.

    Args:
        settings: The run settings.

    Returns:
        The column names.
    """
    country = settings.country
    return [
        "series_id",
        "time",
        "origin_time",
        "measured_cutoff",
        "ens_init_time",
        "ens_lead_hours",
        *ens_mean_columns(country=country),
        *[f"{variable}_spread" for variable in country.ens_variables],
        *history_column_names(settings=country),
        "history_first_time",
        "history_newest_init",
        "history_last_earlier_time",
        "rescale_factor",
        "rescale_window_end",
        "week_lag_raw_mw",
        "week_lag_mw",
        "week_lag_end",
        "target_raw_mw",
        "target_mw",
        "actual_filled",
        "national_scored",
    ]


def ens_mean_columns(*, country: CountrySettings) -> list[str]:
    """Return the ENS mean columns of the weather encoder: every variable, then the inversion."""
    return [*[f"{variable}_mean" for variable in country.ens_variables], "t925_minus_t2m_mean"]


def hourly_values(*, tables: Path, country: CountrySettings, sealed: bool = False) -> pl.DataFrame:
    """Return experiment 778's raw hourly value of every series (null where filled).

    Args:
        tables: Experiment 778's tables folder.
        country: The country settings.
        sealed: Whether to read the sealed months too.

    Returns:
        Columns `series_id`, `time`, and `value_mw`, before the sealed months unless `sealed`.
    """
    keep = before_sealed(country=country, sealed=sealed)
    national = pl.scan_parquet(tables / "national_hourly.parquet").filter(keep).collect()
    regional = pl.scan_parquet(tables / "regional_hourly.parquet").filter(keep).collect()
    return series_values(settings=country, national=national, regional=regional)


def _cutoff_expr(*, country: CountrySettings, origin: Origin) -> pl.Expr:
    """Return the measured cutoff of each row's local date: the origin minus the measured lag."""
    return (pl.col("local_date") - pl.duration(days=1)).cast(pl.Datetime("us")) + pl.duration(
        hours=origin.hour_utc - country.measured_lag_hours
    )


def add_day_lag(*, frame: pl.DataFrame, values: pl.DataFrame) -> pl.DataFrame:
    """Add 779's day lag: the newest same-hour value whose hour ends by the cutoff.

    Args:
        frame: Rows with `series_id`, `time`, `measured_cutoff`, and `rescale_factor`.
        values: Columns `series_id`, `time`, and `value_mw`.

    Returns:
        The rows with `day_lag_time`, `day_lag_raw_mw`, `day_lag_mw`, and `day_lag_end` (null
        where no value was read), replacing experiment 778's day-lag columns of the same names.
    """
    hours_past = (
        pl.col("time") + pl.duration(hours=1) - pl.col("measured_cutoff")
    ).dt.total_hours()
    days_back = ((hours_past + HOURS_PER_DAY - 1) // HOURS_PER_DAY).clip(lower_bound=1)
    lagged = frame.drop(
        "day_lag_time", "day_lag_raw_mw", "day_lag_mw", "day_lag_end", strict=False
    ).with_columns(day_lag_time=pl.col("time") - pl.duration(days=days_back))
    return lagged.join(
        values.select("series_id", day_lag_time="time", day_lag_raw_mw="value_mw"),
        on=["series_id", "day_lag_time"],
        how="left",
    ).with_columns(
        day_lag_mw=pl.col("day_lag_raw_mw") * pl.col("rescale_factor"),
        day_lag_end=pl.when(pl.col("day_lag_raw_mw").is_not_null()).then(
            pl.col("day_lag_time") + pl.duration(hours=1)
        ),
    )


def add_day_mean_temperature(*, frame: pl.DataFrame, country: CountrySettings) -> pl.DataFrame:
    """Add the target day's forecast mean temperature, from the same run as the day's rows.

    Experiment 778's `day_min_temperature` and `day_max_temperature` are the extremes of the
    hourly ENS mean over the target local day, read from the target day's own run; the mean is
    taken over the same hours.

    Args:
        frame: Rows with `series_id`, `local_date`, `hours_in_day`, and
            `<history_variable>_mean`.
        country: The country settings.

    Returns:
        The rows with `day_mean_temperature`, null where a day's run misses an hour or the rows
        hold only part of the day.
    """
    temperature = f"{country.history_variable}_mean"
    return frame.with_columns(
        pl.col(temperature)
        .mean()
        .over("series_id", "local_date")
        .cast(pl.Float64)
        .alias(HISTORY_DAY_MEAN)
    ).with_columns(
        pl.when(
            pl.col(temperature).is_null().any().over("series_id", "local_date")
            | (pl.len().over("series_id", "local_date") != pl.col("hours_in_day"))
        )
        .then(None)
        .otherwise(pl.col(HISTORY_DAY_MEAN))
        .alias(HISTORY_DAY_MEAN)
    )


def ens_frame(
    *,
    settings: RunSettings,
    tables: Path,
    origin: Origin,
    grid: pl.DataFrame,
    all_columns: bool = False,
    sealed: bool = False,
) -> pl.DataFrame:
    """Return every ENS target row of one origin, with 779's lags, history, and date-time columns.

    Args:
        settings: The run settings.
        tables: Experiment 778's tables folder.
        origin: The origin.
        grid: The output of `build_grid`, covering every target hour and every lag hour.
        all_columns: Whether to keep every weather-table column (for the look-ahead test).
        sealed: Whether to read the sealed months too.

    Returns:
        One row per series and target hour with an ENS run; the grid's columns, the weather
        table's columns, the lag columns, `day_mean_temperature`, `lead_scaled`, and the ENS run
        of each lag's own hour (`day_lag_weather_init`, `week_lag_weather_init`).
    """
    country = settings.country
    columns = None if all_columns else chain_weather_columns(settings=settings)
    weather = read_weather(
        tables=tables, origin=origin, columns=columns, country=country, sealed=sealed
    )
    weather = weather.drop(
        [
            column
            for column in weather.columns
            if column in grid.columns and column not in ("series_id", "time")
        ]
    )
    frame = grid.join(weather, on=["series_id", "time"], how="inner")
    frame = add_day_lag(
        frame=frame, values=hourly_values(tables=tables, country=country, sealed=sealed)
    )
    frame = add_day_mean_temperature(frame=frame, country=country).with_columns(
        week_lag_time=pl.col("week_lag_end") - pl.duration(hours=1),
        lead_scaled=pl.col("ens_lead_hours").cast(pl.Float64) / LEAD_SCALE_HOURS,
    )
    runs = frame.select("series_id", "time", lag_run="ens_init_time")
    for lag in ("day", "week"):
        frame = frame.join(
            runs.rename({"time": f"{lag}_lag_time", "lag_run": f"{lag}_lag_weather_init"}),
            on=["series_id", f"{lag}_lag_time"],
            how="left",
        )
    return frame.sort("series_id", "time")


def station_frame(
    *, settings: RunSettings, tables: Path, origin: Origin, grid: pl.DataFrame, sealed: bool = False
) -> pl.DataFrame:
    """Return the station pre-training rows: measured weather at the target hour, and the lags.

    Args:
        settings: The run settings.
        tables: Experiment 778's tables folder.
        origin: The origin whose cutoff the lags respect.
        grid: The output of `build_grid` from before `station_first_day` minus a week.
        sealed: Whether to read the sealed months too.

    Returns:
        One row per series and hour from `station_first_day`, with `station_temperature_c`,
        `station_dew_point_c`, `target_mw`, the lag columns, and `measured_cutoff`.
    """
    country = settings.country
    values = hourly_values(tables=tables, country=country, sealed=sealed)
    stations = (
        pl.scan_parquet(tables / "stations_hourly.parquet")
        .filter(before_sealed(country=country, sealed=sealed))
        .collect()
    ).select(
        "series_id",
        "time",
        *[pl.col(column).alias(f"station_{column}") for column in settings.station_columns],
    )
    first_sealed = date.fromisoformat(f"{country.sealed_from_month}-01")
    scale = pl.read_parquet(tables / "regional_scale.parquet").filter(
        (pl.col("origin") == origin.name)
        & (pl.lit(value=sealed) | (pl.col("local_date") < first_sealed))
    )
    frame = (
        grid.filter(pl.col("local_date") >= settings.station_first_day)
        .join(stations, on=["series_id", "time"], how="left")
        .join(
            scale.select("local_date", rescale_factor="scale", rescale_window_end="window_end"),
            on="local_date",
            how="left",
        )
        .with_columns(
            rescale_factor=pl.when(pl.col("series_id") == country.national_series_id)
            .then(1.0)
            .otherwise(pl.col("rescale_factor")),
            rescale_window_end=pl.when(pl.col("series_id") != country.national_series_id).then(
                pl.col("rescale_window_end")
            ),
            measured_cutoff=_cutoff_expr(country=country, origin=origin),
            origin_time=(pl.col("local_date") - pl.duration(days=1)).cast(pl.Datetime("us"))
            + pl.duration(hours=origin.hour_utc),
        )
        .join(values.rename({"value_mw": "target_raw_mw"}), on=["series_id", "time"], how="left")
        .with_columns(target_mw=pl.col("target_raw_mw") * pl.col("rescale_factor"))
    )
    week = by_local_hour_days_later(
        settings=country, source=values, days=DAYS_PER_WEEK, by=["series_id"]
    ).select(
        "series_id",
        "local_date",
        "local_hour",
        week_lag_raw_mw="value_mw",
        week_lag_end=pl.col("lag_time") + pl.duration(hours=1),
    )
    frame = (
        add_day_lag(frame=frame, values=values)
        .join(week, on=["series_id", "local_date", "local_hour"], how="left")
        .with_columns(
            week_lag_mw=pl.col("week_lag_raw_mw") * pl.col("rescale_factor"),
            week_lag_end=pl.when(pl.col("week_lag_raw_mw").is_not_null()).then(
                pl.col("week_lag_end")
            ),
            week_lag_time=pl.col("week_lag_end") - pl.duration(hours=1),
            actual_filled=pl.lit(value=False),
        )
    )
    return frame.sort("series_id", "time")


# ---------------------------------------------------------------------------------------------
# The origin check on 779's own rows
# ---------------------------------------------------------------------------------------------


class OriginError(AssertionError):
    """A 779 input row reads a value that was not known at its origin."""


def assert_known_at_origin(
    *, settings: RunSettings, origin: Origin, frame: pl.DataFrame, ens: bool
) -> None:
    """Check, vectorised, that every lag, ENS, history, and calendar input was known at the origin.

    A value read with a null provenance column fails, as in experiment 778's `provenance_pairs`.

    Args:
        settings: The run settings.
        origin: The origin.
        frame: The output of `ens_frame` (`ens=True`) or `station_frame` (`ens=False`).
        ens: Whether the rows carry ENS and history columns.

    Raises:
        OriginError: If a row fails a rule.
    """
    country = settings.country
    delay = pl.duration(hours=country.ens_publication_delay_hours)
    permitted = (pl.col("local_date") - pl.duration(days=origin.ens_run_days_before)).cast(
        pl.Datetime("us")
    )
    cutoff = _cutoff_expr(country=country, origin=origin)
    origin_time = cutoff + pl.duration(hours=country.measured_lag_hours)
    rules: dict[str, pl.Expr] = {
        "measured cutoff differs from the origin rule": pl.col("measured_cutoff") != cutoff,
        "day lag read with a null end": pl.col("day_lag_raw_mw").is_not_null()
        & pl.col("day_lag_end").is_null(),
        "day lag ends after the cutoff": pl.col("day_lag_end") > cutoff,
        "week lag read with a null end": pl.col("week_lag_raw_mw").is_not_null()
        & pl.col("week_lag_end").is_null(),
        "week lag ends after the cutoff": pl.col("week_lag_end") > cutoff,
        "regional rescaling ends after the cutoff": pl.col("rescale_window_end") > cutoff,
        "regional rescaling read with a null window end": (
            pl.col("series_id") != country.national_series_id
        )
        & pl.col("rescale_factor").is_not_null()
        & pl.col("rescale_window_end").is_null(),
        "tariff colour fixed after the origin": pl.col("tariff_known_at") > origin_time,
        "tariff colour read with a null time": pl.col("tariff_colour_previous_day").is_not_null()
        & pl.col("tariff_known_at").is_null(),
        "target hour before its local day's origin": pl.col("time") <= origin_time,
    }
    if ens:
        history = history_column_names(settings=country)
        rules |= {
            "ENS run newer than permitted": pl.col("ens_init_time") > permitted,
            "ENS run published after the origin": pl.col("ens_init_time") + delay > origin_time,
            "ENS values read with a null run": pl.col("temperature_2m_mean").is_not_null()
            & pl.col("ens_init_time").is_null(),
            "lead differs from valid time minus run": pl.col("ens_lead_hours").cast(pl.Int64)
            != (pl.col("time") - pl.col("ens_init_time")).dt.total_hours(),
            "history read a newer run": pl.col("history_newest_init") > pl.col("ens_init_time"),
            "history read with a null run": pl.any_horizontal(
                pl.col(column).is_not_null() for column in history
            )
            & pl.col("history_newest_init").is_null(),
            "day lag's weather published after the origin": pl.col("day_lag_weather_init") + delay
            > origin_time,
            "week lag's weather published after the origin": pl.col("week_lag_weather_init") + delay
            > origin_time,
            "day mean read another run": pl.col("ens_init_time")
            .n_unique()
            .over("series_id", "local_date")
            > 1,
        }
    failures = frame.select(
        **{label: rule.fill_null(value=False).sum() for label, rule in rules.items()}
    ).row(0, named=True)
    failed = {label: count for label, count in failures.items() if count}
    if failed:
        msg = f"rows at {origin.name} read values not known at the origin: {failed}"
        raise OriginError(msg)


# ---------------------------------------------------------------------------------------------
# Layouts, scales, and rows
# ---------------------------------------------------------------------------------------------


def layout_for(*, settings: RunSettings, arm: Arm, step: Step) -> Layout:
    """Return the input layout of one arm at one step.

    Args:
        settings: The run settings.
        arm: The arm.
        step: The step.

    Returns:
        The layout.
    """
    country = settings.country
    means = ens_mean_columns(country=country)
    spreads = [f"{variable}_spread" for variable in country.ens_variables]
    history = [*history_column_names(settings=country), *arm.add_history]
    if arm.name == NO_HISTORY_ARM:
        history = []
    keep = [column for column in history if column not in arm.drop]
    datetime_columns = tuple(column for column in DATETIME_COLUMNS if column not in arm.drop)
    if arm.station_pretraining:
        encoder = tuple(STATION_WEATHER)
        if step.rows == "station":
            return Layout(
                weather=tuple(STATION_WEATHER.values()),
                history=(),
                datetime=datetime_columns,
                mixer=(),
            )
        others = [column for column in means if column not in encoder]
        return Layout(
            weather=encoder,
            history=(),
            datetime=datetime_columns,
            mixer=(*others, *keep, *spreads, LEAD_COLUMN),
        )
    return Layout(
        weather=tuple(column for column in means if column not in arm.drop),
        history=tuple(keep),
        datetime=datetime_columns,
        mixer=(*[column for column in spreads if column not in arm.drop], LEAD_COLUMN),
    )


def fit_standardiser(*, frame: pl.DataFrame, columns: tuple[str, ...]) -> Standardiser:
    """Return the mean and standard deviation of each column over the rows (std at least 1e-6).

    Args:
        frame: The training rows.
        columns: The columns.

    Returns:
        The standardiser.
    """
    stats = frame.select(
        *[pl.col(column).cast(pl.Float64).mean().alias(f"{column}__mean") for column in columns],
        *[pl.col(column).cast(pl.Float64).std().alias(f"{column}__std") for column in columns],
    ).row(0, named=True)
    return {
        column: (
            float(stats[f"{column}__mean"] or 0.0),
            max(float(stats[f"{column}__std"] or 0.0), 1e-6),
        )
        for column in columns
    }


def step_standardiser(
    *,
    arm: Arm,
    step: Step,
    layout: Layout,
    train: pl.DataFrame,
    previous: Standardiser | None,
) -> Standardiser:
    """Return a step's standardiser: every column already scaled keeps its earlier statistics.

    A column first met at this step is fitted on the step's training rows. Every column that an
    earlier step already standardised keeps that step's mean and standard deviation, so a frozen
    encoder sees its inputs on the scale it was trained on. The station control's ENS steps also
    read the two weather-encoder columns (the ENS temperature and dew point) with the station
    statistics of pre-training.

    Args:
        arm: The arm.
        step: The step.
        layout: The step's layout.
        train: The step's training rows.
        previous: The previous step's standardiser, or None at the first step.

    Returns:
        The standardiser of every column of the layout and of every earlier step.
    """
    earlier = dict(previous or {})
    new = tuple(column for column in layout.features if column not in earlier)
    fitted = fit_standardiser(frame=train, columns=new) if new else {}
    if arm.station_pretraining and previous is not None and step.rows != "station":
        for ens_column, station_column in STATION_WEATHER.items():
            fitted[ens_column] = previous[station_column]
    return earlier | fitted


def fit_target_scale(*, frame: pl.DataFrame, country: CountrySettings) -> TargetScale:
    """Return each series' mean and standard deviation of `target_mw` over the training rows.

    Args:
        frame: The training rows of every series.
        country: The country settings.

    Returns:
        The scale, in `country.series_ids` order.

    Raises:
        ValueError: If a series has no training row.
    """
    stats = frame.group_by("series_id").agg(
        mean=pl.col("target_mw").mean(), std=pl.col("target_mw").std()
    )
    lookup = {row["series_id"]: (row["mean"], row["std"]) for row in stats.iter_rows(named=True)}
    missing = [series for series in country.series_ids if series not in lookup]
    if missing:
        msg = f"series without training rows: {missing}"
        raise ValueError(msg)
    return TargetScale(
        series_ids=country.series_ids,
        mean_mw=np.array([lookup[series][0] for series in country.series_ids]),
        std_mw=np.array([lookup[series][1] for series in country.series_ids]),
    )


def month_start(*, month: str) -> date:
    """Return the first day of a `YYYY-MM` month."""
    year, number = (int(part) for part in month.split("-"))
    return date(year, number, 1)


def knot_count(*, settings: RunSettings, month: str) -> int:
    """Return the number of monthly knots of a fold: one per month from `knot_start` to the fold.

    Args:
        settings: The run settings.
        month: The fold's test month.

    Returns:
        The number of knots; the last sits on the fold's first day.
    """
    first = settings.knot_start
    start = month_start(month=month)
    return (start.year - first.year) * 12 + (start.month - first.month) + 1


def knot_position(*, settings: RunSettings, times: pl.Expr) -> pl.Expr:
    """Return the fractional months from `knot_start` to each naive UTC time.

    Args:
        settings: The run settings.
        times: A naive UTC `Datetime` expression.

    Returns:
        The knot position, which the network clamps to its knots.
    """
    first = settings.knot_start
    start = times.dt.month_start()
    end = times.dt.offset_by("1mo").dt.month_start()
    whole = (times.dt.year() - first.year) * 12 + (times.dt.month() - first.month)
    fraction = (times - start).dt.total_seconds() / (end - start).dt.total_seconds()
    return whole.cast(pl.Float64) + fraction


def held_week(*, dates: pl.Expr) -> pl.Expr:
    """Return whether each local date lies in a held-out week (one in `HELD_WEEK_PERIOD`).

    Args:
        dates: A `Date` expression.

    Returns:
        A Boolean expression; every series of one week is held together.
    """
    week = (dates - pl.lit(HELD_WEEK_ANCHOR)).dt.total_days() // DAYS_PER_WEEK
    return week % HELD_WEEK_PERIOD == HELD_WEEK_PERIOD - 1


def select_rows(
    *, settings: RunSettings, frame: pl.DataFrame, step: Step, month: str, layout: Layout
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return a step's training rows (with `weight`) and its early-stopping rows.

    A row qualifies where its target, every layout column, and its date are usable: the target is
    known and not filled, the date is outside every lockdown and on or after the first day of the
    step's rows, and the target day ends at least `step.embargo_days` before the fold's first day
    (and at most `step.window_days` before it). One week in `HELD_WEEK_PERIOD` is held out.

    Args:
        settings: The run settings.
        frame: The output of `ens_frame` or `station_frame`.
        step: The step.
        month: The fold's test month.
        layout: The step's layout.

    Returns:
        The training rows and the held-out rows, each with `weight` and `age_days`.
    """
    country = settings.country
    first_day = settings.station_first_day if step.rows == "station" else settings.ens_first_day
    start = month_start(month=month)
    age = (pl.lit(start) - pl.col("local_date")).dt.total_days()
    lockdown = pl.lit(value=False)
    for first, last in country.lockdowns:
        lockdown = lockdown | pl.col("local_date").is_between(first, last)
    usable = (
        pl.col("target_mw").is_not_null()
        & ~pl.col("actual_filled").fill_null(value=False)
        & ~lockdown
        & (pl.col("local_date") >= first_day)
        & (age >= step.embargo_days)
        & pl.all_horizontal(pl.col(column).is_not_null() for column in layout.features)
    )
    if step.window_days is not None:
        usable = usable & (age <= step.window_days)
    weight = pl.lit(1.0)
    if step.half_life_days is not None:
        weight = pl.lit(0.5).pow(age.cast(pl.Float64) / step.half_life_days)
    if step.down_weight_days:
        weight = (
            pl.when(age < step.embargo_days + step.down_weight_days)
            .then(weight * step.down_weight)
            .otherwise(weight)
        )
    rows = frame.filter(usable).with_columns(
        weight=weight.cast(pl.Float32), age_days=age, held=held_week(dates=pl.col("local_date"))
    )
    return rows.filter(~pl.col("held")), rows.filter(pl.col("held"))


def test_rows(*, frame: pl.DataFrame, month: str) -> pl.DataFrame:
    """Return every row whose target day falls in the fold's test month.

    Args:
        frame: The output of `ens_frame`.
        month: The test month.

    Returns:
        The rows, with `weight` 1.
    """
    return frame.filter(pl.col("local_date").dt.strftime("%Y-%m") == month).with_columns(
        weight=pl.lit(1.0, dtype=pl.Float32)
    )


def expected_table(
    *, rows: pl.DataFrame, layout: Layout, standardiser: Standardiser, country: CountrySettings
) -> tuple[np.ndarray, datetime]:
    """Return the expected-input table: each series' standardised weather and date-time per hour.

    Args:
        rows: Every row the lags may point at (one per series and hour), with the layout's
            weather and date-time columns.
        layout: The layout.
        standardiser: The standardiser.
        country: The country settings.

    Returns:
        A float16 array (series, hours, weather + date-time columns), NaN where an hour has no
        weather row, and the first hour of the table.
    """
    first = rows["time"].min()
    last = rows["time"].max()
    if not isinstance(first, datetime) or not isinstance(last, datetime):
        msg = "the expected-input table has no rows"
        raise TypeError(msg)
    n_hours = int((last - first).total_seconds() // 3600) + 1
    index = series_index(country=country)
    table = np.full((len(index), n_hours, len(layout.expected)), np.nan, dtype=np.float32)
    position = ((rows["time"] - first).dt.total_hours()).to_numpy()
    series = rows["series_id"].replace_strict(index, return_dtype=pl.Int64).to_numpy()
    values = standardise(frame=rows, columns=layout.expected, standardiser=standardiser)
    complete = ~np.isnan(values).any(axis=1)
    table[series[complete], position[complete]] = values[complete]
    return table.astype(np.float16), first


def standardise(
    *, frame: pl.DataFrame, columns: tuple[str, ...], standardiser: Standardiser
) -> np.ndarray:
    """Return the columns standardised and clipped, float32, NaN where null.

    Args:
        frame: The rows.
        columns: The columns, in order.
        standardiser: The means and standard deviations.

    Returns:
        An array (rows, columns).
    """
    out = np.empty((frame.height, len(columns)), dtype=np.float32)
    for j, column in enumerate(columns):
        mean, std = standardiser[column]
        values = frame[column].cast(pl.Float64).fill_null(np.nan).to_numpy()
        out[:, j] = np.clip((values - mean) / std, -STANDARD_CLIP, STANDARD_CLIP)
    return out


def lag_index(
    *,
    frame: pl.DataFrame,
    lag: str,
    table: np.ndarray,
    table_start: datetime,
    country: CountrySettings,
) -> np.ndarray:
    """Return each row's index of its lag's own hour in the expected table, -1 where it has none.

    Args:
        frame: Rows with `series_id` and `<lag>_lag_time`.
        lag: `day` or `week`.
        table: The expected-input table.
        table_start: The table's first hour.
        country: The country settings.

    Returns:
        A float32 array of indices.
    """
    hours = (frame[f"{lag}_lag_time"] - table_start).dt.total_hours().fill_null(-1).to_numpy()
    series = (
        frame["series_id"]
        .replace_strict(series_index(country=country), return_dtype=pl.Int64)
        .to_numpy()
    )
    inside = (hours >= 0) & (hours < table.shape[1])
    index = np.where(inside, hours, -1).astype(np.int64)
    present = np.zeros(len(index), dtype=bool)
    present[inside] = ~np.isnan(table[series[inside], index[inside], 0].astype(np.float32))
    return np.where(present, index, -1).astype(np.float32)


def build_arrays(
    *,
    settings: RunSettings,
    rows: pl.DataFrame,
    layout: Layout,
    standardiser: Standardiser,
    scale: TargetScale,
    table: np.ndarray,
    table_start: datetime,
) -> Arrays:
    """Turn rows into K1's input matrix, the standardised target, and the weights.

    Args:
        settings: The run settings.
        rows: The rows, with every layout column, the lag columns, and `weight`.
        layout: The layout.
        standardiser: The standardiser of the layout's columns.
        scale: The target scale.
        table: The expected-input table the lag indices address.
        table_start: The table's first hour.

    Returns:
        The arrays. A null feature is set to 0 (the training mean) and counted in `imputed`.
    """
    country = settings.country
    series = (
        rows["series_id"]
        .replace_strict(series_index(country=country), return_dtype=pl.Int64)
        .to_numpy()
    )
    mean, std = scale.mean_mw[series], scale.std_mw[series]
    features = standardise(frame=rows, columns=layout.features, standardiser=standardiser)
    imputed = int(np.isnan(features).any(axis=1).sum())
    features = np.nan_to_num(features, nan=0.0)
    block = np.zeros((rows.height, len(LAG_BLOCK)), dtype=np.float32)
    for offset, lag, age_column in ((0, "day", "day_lag_time"), (3, "week", "week_lag_time")):
        value = rows[f"{lag}_lag_mw"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        missing = np.isnan(value)
        block[:, offset] = np.where(missing, 0.0, (value - mean) / std)
        block[:, offset + 1] = missing.astype(np.float32)
        age_hours = (rows["time"] - rows[age_column]).dt.total_hours().fill_null(0).to_numpy()
        block[:, offset + 2] = age_hours / (HOURS_PER_DAY * DAYS_PER_WEEK)
    block[:, 6] = lag_index(
        frame=rows, lag="day", table=table, table_start=table_start, country=country
    )
    block[:, 7] = lag_index(
        frame=rows, lag="week", table=table, table_start=table_start, country=country
    )
    block[:, 8] = rows.select(knot_position(settings=settings, times=pl.col("time")))[
        "time"
    ].to_numpy()
    target = rows["target_mw"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    return Arrays(
        x=np.concatenate([features, block], axis=1).astype(np.float32),
        z=((target - mean) / std).astype(np.float32),
        series=series,
        weight=rows["weight"].cast(pl.Float32).to_numpy(),
        keys=rows.select("series_id", "time", "local_date"),
        imputed=imputed,
    )
