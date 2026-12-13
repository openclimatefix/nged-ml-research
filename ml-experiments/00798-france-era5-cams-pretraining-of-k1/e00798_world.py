"""Experiment 798: build step 0's rows from experiment 789's ERA5 and CAMS tables.

This module reads no torch. Step 0 of arms `p` and `placebo` trains on one row per series and hour
from `FIRST_DEMAND_DAY` to the day before the fold's step-0 cut-off
(`e00798_settings.step0_cutoff`).
Each row holds the demand rows of experiment 779's `station_frame` (target, lags, calendar and
date-time columns) with the weather and the 11 history columns of ERA5 and CAMS in place of the
station columns:

- **The column map** (`ENS_COLUMN_MAP`) renames each ERA5 or CAMS column to the ENS column of K1's
  weather encoder and converts its unit, so that `e00779_world.step_standardiser` carries step 0's
  statistics into the later steps by column name.
- **The 11 history columns** come from experiment 778's `_history_values` on the continuous hourly
  path of ERA5 temperature and CAMS short-wave irradiance. Each target day's window starts
  `history_warm_up_days` before the day's first UTC midnight, so the smoothing has 14 days of
  warm-up, and ends at the end of the day.
- **The placebo** replaces the weather and the history of each demand day with those of the same ISO
  week and weekday of a donor ISO year. The history columns are computed once on the donor year's
  own continuous path and then moved to the demand date, hour by hour from local midnight. The
  calendar columns and the demand lags stay those of the demand date.
  The first, partial ISO year is a recipient only and never donates weather, because it has no full
  warm-up.
- **Equal rows:** a demand day on which either arm has a null feature is flagged unusable in both
  arms, so `select_rows_798` gives the two arms the same rows.
"""

import random
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, Literal
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from e00778_gate import local_columns
from e00778_settings import CountrySettings
from e00778_tables import _history_values, history_column_names
from e00779_gate import input_tables
from e00779_settings import Arm, RunSettings, Step
from e00779_world import (
    Layout,
    assert_known_at_origin,
    before_sealed,
    build_grid,
    ens_mean_columns,
    held_week,
    layout_for,
    month_start,
    select_rows,
    station_frame,
)
from e00798_settings import (
    FIRST_DEMAND_DAY,
    FIRST_WEATHER_DAY,
    STEP_ERA5_PRETRAIN,
    step0_cutoff,
)
from studies.sources import ML_EXPERIMENTS_DATA_DIR

ERA5_PATH: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00789-france-era5-cams-for-pretraining"
    / "tables"
    / "era5_population_weighted.parquet"
)
CAMS_PATH: Final[Path] = ERA5_PATH.with_name("cams15_population_weighted.parquet")
GRID_MARGIN_DAYS: Final[int] = 9
"""The grid starts this many days before the first demand day, as in `e00779_chain`."""
CAMS_STEPS_PER_HOUR: Final[int] = 4
"""A CAMS hour is the mean of four 15-minute values, stamped at the ends of the steps."""
KELVIN: Final[float] = 273.15
ERA5T_FIRST: Final[datetime] = datetime(2026, 10, 1)  # noqa: DTZ001 - naive UTC, as in 779
"""The first naive UTC hour of ERA5T in experiment 789's table (its `expver_instant` is `0005`
from here on and `0001` before), which no fold's cut-off reaches."""
ERA5_FINAL_EXPVER: Final[str] = "0001"
"""Experiment 789's `expver_instant` of the final ERA5 release."""
READ_MARGIN_HOURS: Final[int] = 3
"""A table is read this many hours past the cut-off, so a shifted label is not lost at the edge."""
STATION_COLUMNS: Final[tuple[str, ...]] = ("station_temperature_c", "station_dew_point_c")
"""The station columns that `station_frame` adds, which step 0 drops."""
USABLE_DAY: Final[str] = "usable_day"
"""False on a series and local date where either arm has a null feature."""
WEATHER_TIME: Final[str] = "weather_time"
"""The UTC hour of the weather in a row: its own hour for P, the donor's hour for the placebo."""
FRAME_KINDS: Final[tuple[str, ...]] = ("era5", "placebo")


@dataclass(frozen=True)
class ColumnSource:
    """Where one of K1's weather columns comes from in experiment 789's tables.

    Attributes:
        table: `era5` (`era5_population_weighted.parquet`) or `cams` (the hourly mean of
            `cams15_population_weighted.parquet`).
        column: The column of that table.
        scale: Multiplied into the value first.
        offset: Added to the scaled value.
        label_shift_hours: Added to the table's stamp to give the row's label. Experiment 778
            labels an hourly row by the start of its hour. ERA5 accumulations and the CAMS hourly
            mean cover the hour ending at their stamp, so their label is the stamp minus one hour.
            An instantaneous ERA5 value keeps its stamp as the label.
        clip_at_zero: Whether a negative value is set to zero, as experiment 778 does to
            precipitation.
        mean_of_bounding_stamps: Whether the hour labelled `t` takes the mean of the instantaneous
            stamps `t` and `t + 1 h`, which matches experiment 778's mean of the half-hour
            midpoints `t + 15 min` and `t + 45 min`. The stamp at the cut-off instant itself is
            never used, so the last hour before the cut-off is null.
    """

    table: Literal["era5", "cams"]
    column: str
    scale: float = 1.0
    offset: float = 0.0
    label_shift_hours: int = 0
    clip_at_zero: bool = False
    mean_of_bounding_stamps: bool = False


# The label shifts follow experiment 789's docstring (accumulated fields cover the hour ending at
# the stamp) and experiment 778's start-of-hour labels. An ENS hourly row is the mean of two
# half-hour values, so each instantaneous ERA5 variable takes the mean of its stamps at `t` and
# `t + 1 h` (gate 4: the 2 m temperature misfit to the ENS 08:00 UTC values on the overlap is
# 0.581 K with the mean, against 0.685 K with the stamp alone). To regenerate the comparison, run
# `e00798_score.py --mode hour_profile` once as coded and once with `mean_of_bounding_stamps=False`
# on the six instantaneous entries below, and compare the 2 m temperature rows of the two
# `era5_minus_ens.parquet` files (the review's figures came from a scratch script on the 2020-10-15
# to 2024-06-30 overlap).
ENS_COLUMN_MAP: Final[dict[str, ColumnSource]] = {
    "temperature_2m_mean": ColumnSource(
        table="era5", column="t2m_k", offset=-KELVIN, mean_of_bounding_stamps=True
    ),
    "dew_point_temperature_2m_mean": ColumnSource(
        table="era5", column="d2m_k", offset=-KELVIN, mean_of_bounding_stamps=True
    ),
    "downward_short_wave_radiation_flux_surface_mean": ColumnSource(
        table="cams", column="ghi_w_m2", label_shift_hours=-1
    ),
    "downward_long_wave_radiation_flux_surface_mean": ColumnSource(
        table="era5", column="strd_w_m2", label_shift_hours=-1
    ),
    "wind_u_10m_mean": ColumnSource(table="era5", column="u10_m_s", mean_of_bounding_stamps=True),
    "wind_v_10m_mean": ColumnSource(table="era5", column="v10_m_s", mean_of_bounding_stamps=True),
    "precipitation_surface_mean": ColumnSource(
        table="era5", column="tp_mm", label_shift_hours=-1, clip_at_zero=True
    ),
    "temperature_925hpa_mean": ColumnSource(
        table="era5", column="t925_k", offset=-KELVIN, mean_of_bounding_stamps=True
    ),
    "t925_minus_t2m_mean": ColumnSource(
        table="era5", column="inversion_k", mean_of_bounding_stamps=True
    ),
}
"""K1's 9 weather means, each with its source and unit conversion. The ENS units are `°C` for the
temperatures, `m/s` for the wind, `W/m²` for the radiation, and `mm/h` for precipitation
(`e00778_fetch_ens.VARIABLE_NOTES` and `e00778_ens_interpolation.regional_stamps`, which
multiplies the rate in mm/s by 3,600). ERA5's `tp_mm` is the hour's accumulation in mm, which is
the same number in mm/h. ERA5's `inversion_k` is a difference, so it needs no offset."""

PLAUSIBLE_RANGES: Final[dict[str, tuple[float, float]]] = {
    "temperature_2m_mean": (-45.0, 50.0),
    "dew_point_temperature_2m_mean": (-50.0, 40.0),
    "downward_short_wave_radiation_flux_surface_mean": (0.0, 1400.0),
    "downward_long_wave_radiation_flux_surface_mean": (50.0, 500.0),
    "wind_u_10m_mean": (-40.0, 40.0),
    "wind_v_10m_mean": (-40.0, 40.0),
    "precipitation_surface_mean": (0.0, 100.0),
    "temperature_925hpa_mean": (-50.0, 45.0),
    "t925_minus_t2m_mean": (-30.0, 30.0),
}
"""The range in which every hourly value must lie, which catches a kelvin value read as °C or a
rate read as an accumulation."""


# ---------------------------------------------------------------------------------------------
# ERA5 and CAMS read as K1's weather columns
# ---------------------------------------------------------------------------------------------


def naive_utc(*, column: str = "time") -> pl.Expr:
    """Return a timezone-aware UTC column as a naive UTC `Datetime("us")`, which is 779's form.

    Args:
        column: The column.

    Returns:
        The expression.
    """
    return pl.col(column).dt.replace_time_zone(None).cast(pl.Datetime("us"))


def local_midnight_utc(*, country: CountrySettings, day: date) -> datetime:
    """Return the start of a local day as naive UTC.

    Args:
        country: The country settings, which give the time zone.
        day: The local date.

    Returns:
        The instant.
    """
    local = datetime(day.year, day.month, day.day, tzinfo=ZoneInfo(country.time_zone))
    return local.astimezone(UTC).replace(tzinfo=None)


def hour_end() -> pl.Expr:
    """Return the end of the hour that holds each 15-minute step, as its stamp rounded up."""
    return (
        (pl.col("time") - pl.duration(microseconds=1)).dt.truncate("1h") + pl.duration(hours=1)
    ).alias("hour_end")


def read_cams_hourly(
    *, path: Path, end: datetime, country: CountrySettings, sealed: bool
) -> pl.DataFrame:
    """Return the hourly irradiance of CAMS: the mean of the four 15-minute values of each hour.

    Each 15-minute row is stamped at the end of its step, so the hour ending at `t` holds the four
    stamps `t - 45 min` to `t`. No value is rescaled, because the table is in W/m². An hour that
    lacks one of its four stamps is null.

    Args:
        path: `cams15_population_weighted.parquet`.
        end: Stamps at or after this naive UTC instant plus `READ_MARGIN_HOURS` are not read.
        country: The country settings.
        sealed: Whether to read the sealed months too.

    Returns:
        Columns `series_id`, `time` (the hour's end stamp, naive UTC), and `ghi_w_m2`.
    """
    return (
        pl.scan_parquet(path)
        .select("series_id", naive_utc().alias("time"), "ghi_w_m2")
        .filter(
            before_sealed(country=country, sealed=sealed)
            & (pl.col("time") < end + timedelta(hours=READ_MARGIN_HOURS))
        )
        .group_by("series_id", hour_end())
        .agg(mean=pl.col("ghi_w_m2").mean(), count=pl.len())
        .select(
            "series_id",
            time="hour_end",
            ghi_w_m2=pl.when(pl.col("count") == CAMS_STEPS_PER_HOUR).then(pl.col("mean")),
        )
        .collect()
    )


def read_hourly_weather(
    *,
    country: CountrySettings,
    end: datetime,
    sealed: bool,
    era5_path: Path = ERA5_PATH,
    cams_path: Path = CAMS_PATH,
) -> pl.DataFrame:
    """Return K1's 9 weather means from ERA5 and CAMS, hourly, in the ENS units.

    The timezone-aware UTC stamps of experiment 789 are cast to naive UTC once, here. Experiment
    778's `before_sealed` filter then drops every hour at or after the first sealed month.

    Args:
        country: The country settings.
        end: Only labels before this naive UTC instant are kept.
        sealed: Whether to read the sealed months too.
        era5_path: `era5_population_weighted.parquet`.
        cams_path: `cams15_population_weighted.parquet`.

    Returns:
        Columns `series_id`, `time` (naive UTC, the start of the hour), and the 9 columns of
        `ENS_COLUMN_MAP`, sorted by series and time.
    """
    limit = end + timedelta(hours=READ_MARGIN_HOURS)
    era5 = (
        pl.scan_parquet(era5_path)
        .with_columns(naive_utc().alias("time"))
        .filter(
            before_sealed(country=country, sealed=sealed)
            & (pl.col("time") < limit)
            & (pl.col("expver_instant") == ERA5_FINAL_EXPVER)
        )
        .collect()
    )
    tables = {
        "era5": era5,
        "cams": read_cams_hourly(path=cams_path, end=end, country=country, sealed=sealed),
    }
    merged: pl.DataFrame | None = None
    for name, source in ENS_COLUMN_MAP.items():
        table = tables[source.table].sort("series_id", "time")
        raw = pl.col(source.column)
        if source.mean_of_bounding_stamps:
            following = pl.col("time").shift(-1).over("series_id")
            raw = (
                pl.when((following == pl.col("time") + pl.duration(hours=1)) & (following < end))
                .then((raw + raw.shift(-1).over("series_id")) / 2)
                .otherwise(None)
            )
        value = raw * source.scale + source.offset
        if source.clip_at_zero:
            value = value.clip(lower_bound=0.0)
        piece = table.select(
            "series_id",
            time=pl.col("time") + pl.duration(hours=source.label_shift_hours),
            **{name: value},
        )
        merged = (
            piece
            if merged is None
            else merged.join(piece, on=["series_id", "time"], how="full", coalesce=True)
        )
    if merged is None:
        msg = "the column map is empty"
        raise RuntimeError(msg)
    out = merged.filter(pl.col("time") < end).sort("series_id", "time")
    assert_plausible(weather=out)
    return out


def assert_plausible(*, weather: pl.DataFrame) -> None:
    """Check that every hourly value lies in its plausible range in the ENS unit.

    Args:
        weather: The output of `read_hourly_weather`.

    Raises:
        ValueError: If a column has a value outside `PLAUSIBLE_RANGES`.
    """
    bad = {
        column: int(weather.select(((pl.col(column) < low) | (pl.col(column) > high)).sum()).item())
        for column, (low, high) in PLAUSIBLE_RANGES.items()
    }
    bad = {column: count for column, count in bad.items() if count}
    if bad:
        msg = f"hourly values outside their plausible ENS-unit range: {bad}"
        raise ValueError(msg)


# ---------------------------------------------------------------------------------------------
# The history columns
# ---------------------------------------------------------------------------------------------


def history_frame(
    *, country: CountrySettings, weather: pl.DataFrame, first_day: date, last_day: date
) -> pl.DataFrame:
    """Return experiment 778's 11 history columns, built on the continuous ERA5 and CAMS path.

    A target local day `d` is built from the window that starts at UTC midnight
    `history_warm_up_days` before `d` and ends with `d`. The day gets no row if the window misses
    an hour of temperature or irradiance.

    Args:
        country: The country settings.
        weather: The output of `read_hourly_weather`.
        first_day: The first target local day.
        last_day: The last target local day, inclusive.

    Returns:
        Columns `series_id`, `time` (every hour of each built day), and the 11 history columns.
    """
    series = list(country.series_ids)
    temperature = f"{country.history_variable}_mean"
    short_wave = f"{country.history_short_wave_variable}_mean"
    start = weather["time"].min()
    end = weather["time"].max()
    if not isinstance(start, datetime) or not isinstance(end, datetime):
        msg = "no weather rows to build a history from"
        raise TypeError(msg)
    n_hours = int((end - start).total_seconds() // 3600) + 1
    paths = {name: np.full((n_hours, len(series)), np.nan) for name in (temperature, short_wave)}
    position = (weather["time"] - start).dt.total_hours().to_numpy()
    column = weather["series_id"].replace_strict(series, range(len(series))).to_numpy()
    for name, array in paths.items():
        array[position, column] = weather[name].to_numpy()
    axis = pl.DataFrame({"time": pl.datetime_range(start, end, interval="1h", eager=True)})
    axis = axis.with_columns(**local_columns(settings=country, time=pl.col("time")))
    times = axis["time"].to_numpy()
    local_dates = axis["local_date"].to_numpy()
    warm_up = timedelta(days=country.history_warm_up_days)
    names = history_column_names(settings=country)
    pieces: dict[str, list[np.ndarray]] = {name: [] for name in names}
    stamps: list[np.ndarray] = []
    for offset in range((last_day - first_day).days + 1):
        day = first_day + timedelta(days=offset)
        window_start = int(
            (datetime.combine(day, datetime.min.time()) - warm_up - start).total_seconds() // 3600
        )
        low, high = np.searchsorted(
            local_dates, [np.datetime64(day), np.datetime64(day + timedelta(days=1))]
        )
        if window_start < 0 or high <= low:
            continue
        temp = paths[temperature][window_start:high]
        sun = paths[short_wave][window_start:high]
        if np.isnan(temp).any() or np.isnan(sun).any():
            continue
        window_dates = local_dates[window_start:high]
        in_day = window_dates == np.datetime64(day)
        before = window_dates == np.datetime64(day - timedelta(days=1))
        values = _history_values(settings=country, temp=temp, sun=sun, in_day=in_day, before=before)
        for name in names:
            pieces[name].append(values[name][in_day].ravel())
        stamps.append(np.repeat(times[window_start:high][in_day], len(series)))
    if not stamps:
        return pl.DataFrame(schema={"series_id": pl.String, "time": pl.Datetime("us")})
    n_rows = sum(len(stamp) for stamp in stamps)
    return pl.DataFrame(
        {
            "series_id": np.tile(np.array(series), n_rows // len(series)),
            "time": np.concatenate(stamps),
            **{name: np.concatenate(pieces[name]) for name in names},
        }
    ).with_columns(pl.col("time").cast(pl.Datetime("us")))


# ---------------------------------------------------------------------------------------------
# The placebo's donor years
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DonorYears:
    """The ISO year whose weather each demand ISO year of a fold borrows in the placebo.

    Attributes:
        full: The ISO years that lie wholly inside the weather, from the first day that has a full
            warm-up to the day before the cut-off.
        permutation: Each full year mapped to another full year; no year maps to itself.
        partial: Each other ISO year that has demand days (the first, partial year and the
            cut-off year) mapped to a full year.
    """

    full: tuple[int, ...]
    permutation: dict[int, int]
    partial: dict[int, int]

    def donor(self, *, year: int) -> int:
        """Return the donor ISO year of a demand ISO year."""
        return self.permutation[year] if year in self.permutation else self.partial[year]

    def as_json(self) -> dict[str, dict[str, int] | list[int]]:
        """Return the permutation in a form `summary.json` can hold."""
        return {
            "full_iso_years": list(self.full),
            "permutation": {str(year): donor for year, donor in self.permutation.items()},
            "partial_iso_years": {str(year): donor for year, donor in self.partial.items()},
        }


def weeks_in_iso_year(*, year: int) -> int:
    """Return how many ISO weeks an ISO year has: 52 or 53."""
    return date(year, 12, 28).isocalendar().week


def full_iso_years(*, weather_first: date, cutoff: date, warm_up_days: int) -> list[int]:
    """Return the ISO years that the weather covers whole, with a full warm-up before the first.

    Args:
        weather_first: The first day of the weather tables.
        cutoff: The step-0 cut-off; a full year ends before it.
        warm_up_days: The days of warm-up that a history column needs before a day.

    Returns:
        The years, ascending.
    """
    years = []
    for year in range(weather_first.year, cutoff.year + 2):
        first = date.fromisocalendar(year, 1, 1)
        last = date.fromisocalendar(year, weeks_in_iso_year(year=year), 7)
        if first - timedelta(days=warm_up_days) >= weather_first and last < cutoff:
            years.append(year)
    return years


def derange(*, years: list[int], rng: random.Random) -> dict[int, int]:
    """Return a random derangement of the years: a permutation with no fixed point.

    Args:
        years: At least two distinct years.
        rng: The random generator.

    Returns:
        Each year mapped to another year, every year used once.

    Raises:
        ValueError: If fewer than two years are given.
    """
    if len(years) < 2:
        msg = f"a derangement needs at least 2 years, not {len(years)}"
        raise ValueError(msg)
    while True:
        shuffled = years.copy()
        rng.shuffle(shuffled)
        if all(year != donor for year, donor in zip(years, shuffled, strict=True)):
            return dict(zip(years, shuffled, strict=True))


def draw_donor_years(
    *, month: str, demand_first: date, cutoff: date, weather_first: date, warm_up_days: int
) -> DonorYears:
    """Draw a fold's donor years, deterministically from its month.

    The derangement of the full years is the same for every seed, and the generator is seeded with
    the month as the integer `YYYYMM`. A recipient year that is not a full year (the first year,
    and the year of the cut-off) gets a donor drawn from the full years.

    Args:
        month: The fold's test month.
        demand_first: The first demand day.
        cutoff: The step-0 cut-off.
        weather_first: The first day of the weather.
        warm_up_days: The history warm-up.

    Returns:
        The donor years.
    """
    rng = random.Random(int(month.replace("-", "")))
    full = full_iso_years(weather_first=weather_first, cutoff=cutoff, warm_up_days=warm_up_days)
    permutation = derange(years=full, rng=rng)
    recipients = sorted(
        {
            (demand_first + timedelta(days=offset)).isocalendar().year
            for offset in range((cutoff - demand_first).days)
        }
        - set(full)
    )
    partial = {year: rng.choice(full) for year in recipients}
    return DonorYears(full=tuple(full), permutation=permutation, partial=partial)


def donor_date(*, day: date, donors: DonorYears) -> date:
    """Return the date with the same ISO week and weekday in the day's donor ISO year.

    A day of week 53 takes week 52 where the donor year has no week 53.

    Args:
        day: The demand date.
        donors: The fold's donor years.

    Returns:
        The donor date.
    """
    iso = day.isocalendar()
    year = donors.donor(year=iso.year)
    week = min(iso.week, weeks_in_iso_year(year=year))
    return date.fromisocalendar(year, week, iso.weekday)


# ---------------------------------------------------------------------------------------------
# Step 0's rows
# ---------------------------------------------------------------------------------------------


def weather_columns(*, country: CountrySettings) -> list[str]:
    """Return the 9 weather means and the 11 history columns that step 0 reads."""
    return [*ens_mean_columns(country=country), *history_column_names(settings=country)]


def hours_since_local_midnight(*, country: CountrySettings) -> pl.Expr:
    """Return each row's hour index within its local day: 0 at local midnight, 24 on a long day."""
    midnight = (
        pl.col("local_date")
        .cast(pl.Datetime("us"))
        .dt.replace_time_zone(country.time_zone)
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
    )
    return (pl.col("time") - midnight).dt.total_hours().cast(pl.Int64)


def add_weather_p(*, base: pl.DataFrame, weather: pl.DataFrame) -> pl.DataFrame:
    """Join the weather and history of each row's own hour onto the demand rows (arm `p`).

    Args:
        base: The demand rows, with `series_id` and `time`.
        weather: Columns `series_id`, `time`, and `weather_columns`.

    Returns:
        The rows with the weather columns and `WEATHER_TIME`.
    """
    return base.join(
        weather.with_columns(pl.col("time").alias(WEATHER_TIME)),
        on=["series_id", "time"],
        how="left",
    )


def add_weather_placebo(
    *, base: pl.DataFrame, weather: pl.DataFrame, donors: DonorYears, country: CountrySettings
) -> pl.DataFrame:
    """Join the weather and history of the donor date onto the demand rows (arm `placebo`).

    A demand row at local hour index `k` of its local date takes the weather row at hour index `k`
    of the donor date. The history columns were computed on the donor year's own path, so they
    move with the weather. A row whose donor day is shorter has null weather.

    Args:
        base: The demand rows, with `series_id`, `time`, and `local_date`.
        weather: Columns `series_id`, `time`, and `weather_columns`.
        donors: The fold's donor years.
        country: The country settings.

    Returns:
        The rows with the donor's weather columns and `WEATHER_TIME` (the donor's hour).
    """
    days = base["local_date"].unique().sort().to_list()
    mapping = pl.DataFrame(
        {"local_date": days, "donor_date": [donor_date(day=day, donors=donors) for day in days]},
        schema={"local_date": pl.Date, "donor_date": pl.Date},
    )
    keyed = weather.with_columns(**local_columns(settings=country, time=pl.col("time"))).select(
        "series_id",
        donor_date="local_date",
        hour_index=hours_since_local_midnight(country=country),
        **{WEATHER_TIME: pl.col("time")},
        **{name: pl.col(name) for name in weather_columns(country=country)},
    )
    return (
        base.join(mapping, on="local_date", how="left")
        .with_columns(hour_index=hours_since_local_midnight(country=country))
        .join(keyed, on=["series_id", "donor_date", "hour_index"], how="left")
        .drop("donor_date", "hour_index")
    )


def step0_layout(*, settings: RunSettings, arm: Arm, step: Step) -> Layout:
    """Return an arm's layout at a step: K1's, without the mixer columns in a pre-training step.

    Args:
        settings: The run settings.
        arm: The arm.
        step: The step.

    Returns:
        K1's layout from experiment 779's `layout_for`, with `mixer=()` where the step's rows are
        ERA5 rows, because ERA5 has no spread and no lead.
    """
    layout = layout_for(settings=settings, arm=arm, step=step)
    if step.rows == "era5":
        return replace(layout, mixer=())
    return layout


def flag_usable_days(
    *, frames: dict[str, pl.DataFrame], columns: tuple[str, ...]
) -> dict[str, pl.DataFrame]:
    """Add `USABLE_DAY`, False on a series' local date where any arm has a null feature.

    Only rows with a target count, because a row without a target never trains.

    Args:
        frames: The step-0 frame of each arm.
        columns: The features that must be non-null.

    Returns:
        The same frames, each with `USABLE_DAY`.
    """
    bad = pl.concat(
        [
            frame.filter(
                pl.col("target_mw").is_not_null()
                & pl.any_horizontal(pl.col(column).is_null() for column in columns)
            ).select("series_id", "local_date")
            for frame in frames.values()
        ]
    ).unique()
    flag = bad.with_columns(bad=pl.lit(value=True))
    return {
        kind: frame.join(flag, on=["series_id", "local_date"], how="left")
        .with_columns(**{USABLE_DAY: pl.col("bad").is_null()})
        .drop("bad")
        for kind, frame in frames.items()
    }


@dataclass
class Step0Rows:
    """Step 0's frames for one fold.

    Attributes:
        frames: The frame of `p` (key `era5`) and of the placebo (key `placebo`).
        donors: The fold's donor years.
        cutoff: The step-0 cut-off date; every row's local date is before it.
    """

    frames: dict[str, pl.DataFrame]
    donors: DonorYears
    cutoff: date


def assemble_step0(
    *,
    settings: RunSettings,
    base: pl.DataFrame,
    weather: pl.DataFrame,
    history: pl.DataFrame,
    month: str,
    layout: Layout,
) -> Step0Rows:
    """Join the weather onto the demand rows for both arms and flag the days they share.

    Args:
        settings: The run settings.
        base: The demand rows of experiment 779's `station_frame`, before the cut-off.
        weather: The output of `read_hourly_weather`.
        history: The output of `history_frame`.
        month: The fold's test month.
        layout: Step 0's layout.

    Returns:
        The two arms' frames and the donor years.
    """
    country = settings.country
    cutoff = step0_cutoff(month=month)
    donors = draw_donor_years(
        month=month,
        demand_first=FIRST_DEMAND_DAY,
        cutoff=cutoff,
        weather_first=FIRST_WEATHER_DAY,
        warm_up_days=country.history_warm_up_days,
    )
    joined = weather.join(history, on=["series_id", "time"], how="left")
    frames = {
        "era5": add_weather_p(base=base, weather=joined),
        "placebo": add_weather_placebo(base=base, weather=joined, donors=donors, country=country),
    }
    return Step0Rows(
        frames=flag_usable_days(frames=frames, columns=layout.features),
        donors=donors,
        cutoff=cutoff,
    )


def build_step0(*, settings: RunSettings, month: str, sealed: bool) -> Step0Rows:
    """Read experiment 778's demand tables and experiment 789's weather tables, and build step 0.

    Args:
        settings: The run settings.
        month: The fold's test month.
        sealed: Whether `--sealed` was given.

    Returns:
        The two arms' frames, whose rows all end before the step-0 cut-off.
    """
    country = settings.country
    tables = input_tables(settings=settings)
    origin = country.origin(name="08utc")
    cutoff = step0_cutoff(month=month)
    end = local_midnight_utc(country=country, day=cutoff)
    first = datetime.combine(
        FIRST_DEMAND_DAY - timedelta(days=GRID_MARGIN_DAYS), datetime.min.time()
    )
    grid = build_grid(settings=settings, tables=tables, first=first, last=end)
    base = (
        station_frame(settings=settings, tables=tables, origin=origin, grid=grid, sealed=sealed)
        .filter(pl.col("local_date") < cutoff)
        .drop(*STATION_COLUMNS)
    )
    assert_known_at_origin(settings=settings, origin=origin, frame=base, ens=False)
    weather = read_hourly_weather(country=country, end=end, sealed=sealed)
    history = history_frame(
        country=country,
        weather=weather,
        first_day=FIRST_WEATHER_DAY,
        last_day=cutoff - timedelta(days=1),
    )
    return assemble_step0(
        settings=settings,
        base=base,
        weather=weather,
        history=history,
        month=month,
        layout=step0_layout(settings=settings, arm=settings.arm(name="p"), step=STEP_ERA5_PRETRAIN),
    )


def select_rows_798(
    *, settings: RunSettings, frame: pl.DataFrame, step: Step, month: str, layout: Layout
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return a step's training rows and early-stopping rows; step 0 has its own rule.

    A step on ENS rows is experiment 779's `select_rows`. Step 0's rows are those whose target is
    known and not filled, whose date lies outside every lockdown, from `FIRST_DEMAND_DAY` to the
    day before the step-0 cut-off, on a `USABLE_DAY`, and whose every layout column is non-null.
    Row weights are 1, and one week in `HELD_WEEK_PERIOD` is held out, as in experiment 779.

    Args:
        settings: The run settings.
        frame: A step-0 frame or an ENS frame.
        step: The step.
        month: The fold's test month.
        layout: The step's layout.

    Returns:
        The training rows and the held-out rows, each with `weight`, `age_days`, and `held`.
    """
    if step.rows != "era5":
        return select_rows(settings=settings, frame=frame, step=step, month=month, layout=layout)
    cutoff = step0_cutoff(month=month)
    start = month_start(month=month)
    lockdown = pl.lit(value=False)
    for first, last in settings.country.lockdowns:
        lockdown = lockdown | pl.col("local_date").is_between(first, last)
    usable = (
        pl.col("target_mw").is_not_null()
        & ~pl.col("actual_filled").fill_null(value=False)
        & ~lockdown
        & (pl.col("local_date") >= FIRST_DEMAND_DAY)
        & (pl.col("local_date") < cutoff)
        & pl.col(USABLE_DAY)
        & pl.all_horizontal(pl.col(column).is_not_null() for column in layout.features)
    )
    rows = frame.filter(usable).with_columns(
        weight=pl.lit(1.0, dtype=pl.Float32),
        age_days=(pl.lit(start) - pl.col("local_date")).dt.total_days(),
        held=held_week(dates=pl.col("local_date")),
    )
    return rows.filter(~pl.col("held")), rows.filter(pl.col("held"))


def latest_times(*, rows: pl.DataFrame) -> tuple[datetime, datetime]:
    """Return the latest weather time and the latest demand time among step-0 rows.

    Args:
        rows: The rows of `select_rows_798`, with `WEATHER_TIME` and `time` (the demand hour).

    Returns:
        The latest weather hour and the latest demand hour.

    Raises:
        ValueError: If there are no rows.
    """
    weather = rows[WEATHER_TIME].max()
    demand = rows["time"].max()
    if not isinstance(weather, datetime) or not isinstance(demand, datetime):
        msg = "no step-0 rows"
        raise ValueError(msg)  # noqa: TRY004 - an empty frame, not a wrong type
    return weather, demand
