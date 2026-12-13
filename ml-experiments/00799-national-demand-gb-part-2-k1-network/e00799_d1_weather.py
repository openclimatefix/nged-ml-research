"""Experiment 799, stage D1: ERA5 and 15-minute CAMS read as K1's weather columns, and the placebo.

This module reads no torch. It reads the GB tables of experiment 789's extension (ERA5 and CAMS,
population-weighted onto the 15 series, from 2015-01-01) in the schema the plan names, which is the
schema of the French tables (`series_id`, a timezone-aware UTC `time`, and one column per variable
with its unit in the name) with two more ERA5 columns, `u100_m_s` and `v100_m_s`. The tables do not
exist yet, so `weather_tables_problem` says what is missing and the launcher refuses to start a
stage that needs them.

- **The column map** (`ENS_COLUMN_MAP`) renames each ERA5 or CAMS column to the ENS column of K1's
  weather encoder and converts its unit, so that `e00799_world.step_standardiser` carries step 0's
  statistics into the later steps by column name.
- **The cut-off**: a read keeps table stamps before the instant it is given (the step-0 cut-off),
  and drops every stamp at or after the first sealed month (`e00799_world.before_sealed`). A label
  is never later than its stamp, so no value that the cut-off excludes reaches a row.
- **The 11 history columns** come from experiment 778's `_history_values` on the continuous hourly
  path of ERA5 temperature and CAMS short-wave irradiance, with 14 days of warm-up.
- **The placebo** replaces the weather and the history of each demand day with those of the same
  ISO week and weekday of a donor ISO year (shuffled-year rule S4 of experiment 798).
"""

import random
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, Literal
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from e00778_gate import local_columns
from e00778_settings import CountrySettings
from e00778_tables import _history_values, history_column_names
from e00799_settings import RunSettings
from e00799_world import before_sealed, ens_mean_columns
from studies.sources import ML_EXPERIMENTS_DATA_DIR

GB_WEATHER_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00789-france-era5-cams-for-pretraining" / "gb" / "tables"
)
"""The folder of the GB ERA5 and CAMS tables."""
ERA5_PATH: Final[Path] = GB_WEATHER_DIR / "era5_population_weighted.parquet"
CAMS_PATH: Final[Path] = GB_WEATHER_DIR / "cams15_population_weighted.parquet"
FIRST_WEATHER_DAY: Final[date] = date(2015, 1, 1)
"""The first day of the ERA5 and CAMS tables."""
FIRST_DEMAND_DAY: Final[date] = date(2015, 1, 15)
"""Step 0's first demand day: 14 days of warm-up after the first weather day."""
CAMS_STEPS_PER_HOUR: Final[int] = 4
"""A CAMS hour is the mean of four 15-minute values, stamped at the ends of the steps."""
KELVIN: Final[float] = 273.15
MIN_YEAR_FOR_UNIT_CHECK: Final[int] = 300
"""The unit check of the irradiance needs at least this many days of weather."""
MIN_PEAK_GHI_W_M2: Final[float] = 500.0
"""The largest hourly irradiance of a year of the population-weighted tables must reach this. A
table in Wh/m^2 per 15 minutes (a quarter of the W/m^2 value) peaks near 250."""
WEATHER_TIME: Final[str] = "weather_time"
"""The UTC hour of the weather in a row: its own hour for `K1-P`, the donor hour for the placebo."""
USABLE_DAY: Final[str] = "usable_day"
"""False on a series and local date where either arm has a null feature."""
ERA5_REQUIRED: Final[tuple[str, ...]] = (
    "series_id",
    "time",
    "t2m_k",
    "d2m_k",
    "u10_m_s",
    "v10_m_s",
    "u100_m_s",
    "v100_m_s",
    "strd_w_m2",
    "tp_mm",
    "t925_k",
    "inversion_k",
)
CAMS_REQUIRED: Final[tuple[str, ...]] = ("series_id", "time", "ghi_w_m2")
FIRST_WEATHER_STAMP: Final[datetime] = datetime(2015, 1, 1, 1, tzinfo=UTC).replace(tzinfo=None)
"""A table's first stamp must be at or before this instant (the first hour of 2015-01-01)."""
LAST_WEATHER_STAMP: Final[datetime] = datetime(2026, 5, 1, tzinfo=UTC).replace(tzinfo=None)
"""A table's last stamp must be at or after the first day of the last development fold."""
MIN_TABLE_ROWS: Final[int] = 1_000_000
"""The fewest rows a real table holds: 15 series over 11 years of hourly stamps is 1.4 million."""
SourceTableType = Literal["era5", "cams"]


@dataclass(frozen=True)
class ColumnSource:
    """Where one of K1's weather columns comes from in the GB tables.

    Attributes:
        table: `era5` or `cams` (the hourly mean of the 15-minute table).
        column: The column of that table.
        scale: Multiplied into the value first.
        offset: Added to the scaled value.
        label_shift_hours: Added to the table's stamp to give the row's label. Experiment 778
            labels an hourly row by the start of its hour. ERA5 accumulations and the CAMS hourly
            mean cover the hour ending at their stamp, so their label is the stamp minus one hour.
        clip_at_zero: Whether a negative value is set to zero, as experiment 778 does to
            precipitation.
        mean_of_bounding_stamps: Whether the hour labelled `t` takes the mean of the instantaneous
            stamps `t` and `t + 1 h`, which matches experiment 778's mean of the half-hour
            midpoints. The stamp at the cut-off instant itself is never used.
    """

    table: SourceTableType
    column: str
    scale: float = 1.0
    offset: float = 0.0
    label_shift_hours: int = 0
    clip_at_zero: bool = False
    mean_of_bounding_stamps: bool = False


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
    "wind_u_100m_mean": ColumnSource(table="era5", column="u100_m_s", mean_of_bounding_stamps=True),
    "wind_v_100m_mean": ColumnSource(table="era5", column="v100_m_s", mean_of_bounding_stamps=True),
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
"""The 11 ENS means that come straight from a table. The other two weather columns of K1,
`solar_times_capacity` and `wind_times_capacity`, are products of these and the capacity levels."""
PLAUSIBLE_RANGES: Final[dict[str, tuple[float, float]]] = {
    "temperature_2m_mean": (-45.0, 50.0),
    "dew_point_temperature_2m_mean": (-50.0, 40.0),
    "downward_short_wave_radiation_flux_surface_mean": (0.0, 1400.0),
    "downward_long_wave_radiation_flux_surface_mean": (50.0, 500.0),
    "wind_u_10m_mean": (-40.0, 40.0),
    "wind_v_10m_mean": (-40.0, 40.0),
    "wind_u_100m_mean": (-60.0, 60.0),
    "wind_v_100m_mean": (-60.0, 60.0),
    "precipitation_surface_mean": (0.0, 100.0),
    "temperature_925hpa_mean": (-50.0, 45.0),
    "t925_minus_t2m_mean": (-30.0, 30.0),
}
"""The range in which every hourly value must lie in the ENS unit, which catches a kelvin value
read as degrees Celsius or a rate read as an accumulation."""


def weather_tables_problem(
    *,
    era5_path: Path = ERA5_PATH,
    cams_path: Path = CAMS_PATH,
    first_needed: datetime | None = FIRST_WEATHER_STAMP,
    last_needed: datetime | None = LAST_WEATHER_STAMP,
    min_rows: int = MIN_TABLE_ROWS,
) -> str | None:
    """Return why the GB ERA5 and CAMS tables cannot be read, or None when both can.

    A table passes when it exists, holds the planned columns, has at least `min_rows` rows, and
    its first and last stamps reach `first_needed` and `last_needed`.

    Args:
        era5_path: `era5_population_weighted.parquet` of the GB extension.
        cams_path: `cams15_population_weighted.parquet` of the GB extension.
        first_needed: The table's first stamp must be at or before this naive UTC instant, or None
            to skip the check.
        last_needed: The table's last stamp must be at or after this naive UTC instant, or None to
            skip the check.
        min_rows: The fewest rows a table may hold.

    Returns:
        A message naming each missing file or failed check, or None.
    """
    missing = [path for path in (era5_path, cams_path) if not path.exists()]
    if missing:
        names = ", ".join(str(path) for path in missing)
        return (
            f"the GB ERA5 and CAMS tables of experiment 789's extension are missing: {names}; "
            "stage D1 waits for them to be built and validated"
        )
    problems: list[str] = []
    for path, required in ((era5_path, ERA5_REQUIRED), (cams_path, CAMS_REQUIRED)):
        absent = [name for name in required if name not in pl.read_parquet_schema(path)]
        if absent:
            problems.append(f"{path} lacks the columns {absent}")
            continue
        span = (
            pl.scan_parquet(path)
            .select(
                rows=pl.len(),
                first=naive_utc().min(),
                last=naive_utc().max(),
            )
            .collect()
            .row(0, named=True)
        )
        if span["rows"] < min_rows:
            problems.append(f"{path} holds {span['rows']} rows, fewer than {min_rows}")
        if first_needed is not None and (span["first"] is None or span["first"] > first_needed):
            problems.append(f"{path} starts at {span['first']}, after {first_needed}")
        if last_needed is not None and (span["last"] is None or span["last"] < last_needed):
            problems.append(f"{path} ends at {span['last']}, before {last_needed}")
    if not problems:
        return None
    return "the GB ERA5 and CAMS tables fail their checks: " + "; ".join(problems)


def naive_utc(*, column: str = "time") -> pl.Expr:
    """Return a timezone-aware UTC column as a naive UTC `Datetime("us")`."""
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


def check_columns(*, path: Path, required: tuple[str, ...]) -> None:
    """Raise unless the table at `path` has every required column.

    Args:
        path: A parquet table.
        required: The column names.

    Raises:
        ValueError: If a column is missing.
    """
    present = set(pl.read_parquet_schema(path))
    missing = [name for name in required if name not in present]
    if missing:
        msg = f"{path} lacks the columns {missing}; the plan's schema is {list(required)}"
        raise ValueError(msg)


def hour_end() -> pl.Expr:
    """Return the end of the hour that holds each 15-minute step, as its stamp rounded up."""
    return (
        (pl.col("time") - pl.duration(microseconds=1)).dt.truncate("1h") + pl.duration(hours=1)
    ).alias("hour_end")


def read_cams_hourly(
    *, path: Path, end: datetime, settings: RunSettings, sealed: bool
) -> pl.DataFrame:
    """Return the hourly irradiance of CAMS: the mean of the four 15-minute values of each hour.

    Each 15-minute row is stamped at the end of its step, so the hour ending at `t` holds the four
    stamps `t - 45 min` to `t`. An hour that lacks one of its four stamps is null.

    Args:
        path: `cams15_population_weighted.parquet`.
        end: Stamps at or after this naive UTC instant are not read.
        settings: The run settings (for the sealed months).
        sealed: Whether to read the sealed months too.

    Returns:
        Columns `series_id`, `time` (the hour's end stamp, naive UTC), and `ghi_w_m2`.
    """
    check_columns(path=path, required=CAMS_REQUIRED)
    return (
        pl.scan_parquet(path)
        .select("series_id", naive_utc().alias("time"), "ghi_w_m2")
        .filter(before_sealed(settings=settings, sealed=sealed) & (pl.col("time") < end))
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
    settings: RunSettings,
    end: datetime,
    sealed: bool,
    era5_path: Path = ERA5_PATH,
    cams_path: Path = CAMS_PATH,
) -> pl.DataFrame:
    """Return K1's 11 weather means from ERA5 and CAMS, hourly, in the ENS units.

    The timezone-aware UTC stamps of the tables are cast to naive UTC once, here. Only labels
    before `end` are kept, and `before_sealed` drops every hour at or after the first sealed month.
    A NaN becomes null, and an infinite value raises later in the standardiser.

    Args:
        settings: The run settings.
        end: Only labels before this naive UTC instant are kept (the step-0 cut-off).
        sealed: Whether to read the sealed months too.
        era5_path: `era5_population_weighted.parquet`.
        cams_path: `cams15_population_weighted.parquet`.

    Returns:
        Columns `series_id`, `time` (naive UTC, the start of the hour), and the 11 columns of
        `ENS_COLUMN_MAP`, sorted by series and time.
    """
    check_columns(path=era5_path, required=ERA5_REQUIRED)
    era5 = (
        pl.scan_parquet(era5_path)
        .with_columns(naive_utc().alias("time"))
        .filter(before_sealed(settings=settings, sealed=sealed) & (pl.col("time") < end))
        .collect()
    )
    tables = {
        "era5": era5,
        "cams": read_cams_hourly(path=cams_path, end=end, settings=settings, sealed=sealed),
    }
    merged: pl.DataFrame | None = None
    for name, source in ENS_COLUMN_MAP.items():
        table = tables[source.table].sort("series_id", "time")
        raw = pl.col(source.column).fill_nan(None)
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
    """Check that every hourly value lies in its plausible range, and the irradiance unit is W/m^2.

    Args:
        weather: The output of `read_hourly_weather`.

    Raises:
        ValueError: If a column has a value outside `PLAUSIBLE_RANGES`, or a year or more of weather
            never reaches `MIN_PEAK_GHI_W_M2` of irradiance.
    """
    bad = {
        column: int(weather.select(((pl.col(column) < low) | (pl.col(column) > high)).sum()).item())
        for column, (low, high) in PLAUSIBLE_RANGES.items()
    }
    bad = {column: count for column, count in bad.items() if count}
    if bad:
        msg = f"hourly values outside their plausible ENS-unit range: {bad}"
        raise ValueError(msg)
    first, last = weather["time"].min(), weather["time"].max()
    if isinstance(first, datetime) and isinstance(last, datetime):
        spans_a_year = (last - first).days >= MIN_YEAR_FOR_UNIT_CHECK
        peak = weather["downward_short_wave_radiation_flux_surface_mean"].max()
        if spans_a_year and isinstance(peak, float) and peak < MIN_PEAK_GHI_W_M2:
            msg = (
                f"the largest hourly irradiance is {peak:.0f}, below {MIN_PEAK_GHI_W_M2:.0f}: the "
                "CAMS table may hold Wh/m^2 per 15 minutes, which is a quarter of the W/m^2 value"
            )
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
        return pl.DataFrame(
            schema={
                "series_id": pl.String,
                "time": pl.Datetime("us"),
                **dict.fromkeys(names, pl.Float64),
            }
        )
    n_rows = sum(len(stamp) for stamp in stamps)
    return pl.DataFrame(
        {
            "series_id": np.tile(np.array(series), n_rows // len(series)),
            "time": np.concatenate(stamps),
            **{name: np.concatenate(pieces[name]) for name in names},
        }
    ).with_columns(pl.col("time").cast(pl.Datetime("us")), pl.col(names).fill_nan(None))


def weather_columns(*, country: CountrySettings) -> list[str]:
    """Return the 11 weather means and the 11 history columns that step 0 reads from the tables."""
    return [*ENS_COLUMN_MAP, *history_column_names(settings=country)]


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
            cut-off year) mapped to a full year, which is never the year itself.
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
        cutoff: The step-0 cut-off date.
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


def add_weather_own(*, base: pl.DataFrame, weather: pl.DataFrame) -> pl.DataFrame:
    """Join the weather and history of each row's own hour onto the demand rows (`K1-P`).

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


def add_weather_donor(
    *, base: pl.DataFrame, weather: pl.DataFrame, donors: DonorYears, country: CountrySettings
) -> pl.DataFrame:
    """Join the weather and history of the donor date onto the demand rows (the placebo).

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


def ens_columns_of_weather() -> list[str]:
    """Return the ENS mean columns of K1's weather block that the column map and products cover."""
    return ens_mean_columns()
