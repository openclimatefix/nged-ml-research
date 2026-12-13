"""Experiment 799: build the pooled rows of Great Britain and its 14 GSP groups for K1.

This module reads no torch, so its tests run on any CPU. It turns experiment 793's built tables
(`tables/`, `inputs/`) into the rows one chain trains and forecasts on. There are two steps.

**The build step** (`python e00799_world.py build --origin 09utc`) writes, under the output root's
`tables/`:

- `vintages.parquet`: every value of every series with the time it was published. The national
  series (`GB`) is INDO with the later publish time of its two half-hours. A GSP group is Elexon's
  AGV, netted (import minus export), averaged to hours where both half-hours of one settlement
  run exist, with each run published at 00:00 UTC two days after its `flow_run_date`
  (`AGV_PUBLICATION_DELAY_DAYS`, experiment 793's rule). One row per series, hour, and publish
  time; where two runs share a publish time, the higher `cdca_run_number` wins.
- `embedded_issues.parquet`: each issue of NESO's embedded forecast archive
  (`inputs/neso_embedded/neso_embedded.parquet`) with the largest solar and wind capacity the
  issue states. An issue's time is its `Forecast_Datetime` text, which carries a literal `Z`, read
  as UTC. This departs from the plan's wording ("converted from London time to UTC"). If the text
  is London local time, which experiment 793 found before `2025`, the reading is up to one hour
  later than the true publication in summer, so no origin reads an issue before it was published
  and the inputs are at most one hour staler. Wind capacity is the newest issue
  at or before the origin (`wind_capacity_mw`). Solar capacity is experiment 793's
  `origins_<origin>.parquet` column `solar_capacity_mw`, which applies its own, stricter reading.
- `embedded_<origin>.parquet`: for each target hour, NESO's embedded solar and wind forecasts from
  the newest issue at or before the origin that covers both half-hours of the hour.
- `rows_<origin>/<year>.parquet`: one row per series and target hour of each target day with an ENS
  run, holding the ENS means and spreads, the temperature-history columns, the embedded-capacity
  columns, the day and week demand lags, and the target.

**The chain step** (`read_rows`, `build_grid`, `select_rows`, `build_arrays`) joins the date-time
columns, the layout of an arm, and the training targets as of a fold's cutoff.

The day lag of a target hour `t` is the demand of the hour `t - k` days, for the smallest whole `k`
of at least 1 whose hour ends at or before the measured cutoff (one hour before the origin) and
whose value some settlement run had published by the origin. The 24 lag values of a target day
are, for the national series, the 24 hours of INDO ending at the cutoff. A GSP group's lags are
older, because its first settlement run is published about a week after the settlement day. The
week lag is the same local hour 7 local days earlier, else 14 days earlier with
`week_lag_fallback` set. Each lag reads the newest settlement run published by the origin
(`vintage_lookup`). The counterfactual arm `live-gsp-lags` reads `*_live` columns, which read the
newest run ever published and need no publish time.

Every input with a time is checked against the origin by `assert_known_at_origin`, which the chain
runs on every frame it builds; `e00799_lookahead.py` runs the same rules on every row.
"""

import argparse
import json
import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import polars.selectors as cs
from e00778_gate import local_columns
from e00778_tables import history_column_names, history_columns, hourly_grid
from e00799_gate import add_common_arguments, gate_or_smoke, input_tables
from e00799_settings import (
    GB,
    HELD_WEEK_ANCHOR,
    HELD_WEEK_PERIOD,
    LAYOUT_ENS_VARIABLES,
    NATIONAL_SERIES_ID,
    NO_HISTORY_ARM,
    SCOTLAND_POPULATION_SHARE,
    SCOTTISH_GROUPS,
    SETTINGS_BY_NAME,
    UPPER_AIR_VARIABLE,
    Arm,
    GbOrigin,
    LagSourceType,
    RunSettings,
    Step,
    fold_first_day,
    training_cutoff,
)
from studies.solar import zenith
from studies.sources import ML_EXPERIMENTS_DATA_DIR

DAYS_PER_WEEK: Final[int] = 7
HOURS_PER_DAY: Final[int] = 24
CHRISTMAS_WINDOW_DAYS: Final[int] = 30
LEAD_SCALE_HOURS: Final[float] = 72.0
STANDARD_CLIP: Final[float] = 5.0
MIN_EXPECTED_FINITE_SHARE: Final[float] = 0.9
"""The share of the expected-input table's rows that must have every input finite."""
AGV_PUBLICATION_DELAY_DAYS: Final[int] = 2
"""A settlement run is published at 00:00 UTC this many days after its `flow_run_date`."""
DAY_LAG_SEARCH_DAYS: Final[int] = 14
"""A day lag reads the smallest whole `k` of at least the cutoff's own, at most this many days
further back, whose value was published by the origin."""
WEEK_LAG_DAYS: Final[tuple[int, int]] = (7, 14)
"""The week lag reads 7 local days back, else 14, with `week_lag_fallback` set."""
FAR_FUTURE: Final[datetime] = datetime.combine(date(2100, 1, 1), datetime.min.time())
"""The `known_by` of a counterfactual `live` lookup: every published run counts."""
LONDON: Final[str] = "Europe/London"
INDO_RUN: Final[str] = "INDO"
INPUT_ARCHIVES: Final[dict[str, str]] = {
    "embedded": "inputs/neso_embedded/neso_embedded.parquet",
    "agv": "inputs/elexon_agv_all_runs/elexon_agv_all_runs.parquet",
    "bank_holidays": "inputs/calendar/bank_holidays.json",
}
"""The files of experiment 793's data folder that the build step reads, relative to the folder."""

DATETIME_COLUMNS: Final[tuple[str, ...]] = (
    "hour_sin",
    "hour_cos",
    *(f"weekday_{day}" for day in range(1, 8)),
    "public_holiday_flag",
    "school_holiday_share",
    "days_from_christmas",
    "summer_time_flag",
    "clock_change_flag",
    "sun_height",
    "doy_sin",
    "doy_cos",
)
"""K1's date-time encoder inputs for a British day (16 columns); the capacity levels join them."""
CAPACITY_LEVEL_COLUMNS: Final[tuple[str, ...]] = ("solar_capacity_gw", "wind_capacity_gw")
CAPACITY_PRODUCT_COLUMNS: Final[tuple[str, ...]] = ("solar_times_capacity", "wind_times_capacity")
LAG_WEATHER_COLUMNS: Final[tuple[str, ...]] = ("day_lag_weather_init", "week_lag_weather_init")
LEAD_COLUMN: Final[str] = "lead_scaled"
FALLBACK_COLUMN: Final[str] = "week_lag_fallback_flag"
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
VINTAGE_COLUMNS: Final[tuple[str, ...]] = (
    "series_id",
    "time",
    "published_at",
    "cdca_run_number",
    "settlement_run",
    "value_mw",
)

# The columns of a rows table that the checks and the layouts read; the others are provenance.
LAG_KINDS: Final[tuple[str, ...]] = ("day", "week")


@dataclass(frozen=True)
class Layout:
    """Which columns fill each block of an input row, in order.

    Attributes:
        weather: The weather encoder's weather columns.
        history: The weather encoder's temperature-history columns (K1's B1 block).
        datetime: The date-time encoder's columns.
        mixer: The extra columns only the mixer reads (spreads, lead, and the week-lag fallback).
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
# Paths
# ---------------------------------------------------------------------------------------------


def source_dir(*, settings: RunSettings) -> Path:
    """Return experiment 793's data folder, which this experiment only reads."""
    return ML_EXPERIMENTS_DATA_DIR / settings.input_slug


def tables_dir(*, root: Path) -> Path:
    """Return the folder of the tables the build step writes under an output root."""
    return root / "tables"


def ens_files(*, tables: Path, runs: list[datetime]) -> list[Path]:
    """Return the hourly ENS files of the given runs, in order.

    Args:
        tables: Experiment 793's tables folder.
        runs: The runs' initialisation times.

    Returns:
        One file per run, named `<YYYYMMDDTHH>.parquet`.
    """
    return [tables / "ens_hourly" / f"{run:%Y%m%dT%H}.parquet" for run in runs]


# ---------------------------------------------------------------------------------------------
# The British calendar
# ---------------------------------------------------------------------------------------------


def easter_sunday(*, year: int) -> date:
    """Return Easter Sunday of a Gregorian year (the anonymous Gregorian algorithm).

    Args:
        year: The year.

    Returns:
        The date.
    """
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _monday_on_or_after(*, day: date) -> date:
    """Return the first Monday on or after a date."""
    return day + timedelta(days=(7 - day.weekday()) % 7)


def school_holiday_windows(*, year: int, nation: str) -> list[tuple[date, date]]:
    """Return the school-holiday windows (inclusive) that start in a year, by a fixed rule.

    British school terms are set by each local authority, and there is no national calendar. This
    rule is an approximation: England and Wales share one set of windows, and Scotland has its
    own, with a summer break that starts in late June.

    Args:
        year: The calendar year.
        nation: `england-and-wales` or `scotland`.

    Returns:
        The windows that start in the year; a Christmas window that crosses new year is split.
    """
    easter = easter_sunday(year=year)
    if nation == "scotland":
        half_term = _monday_on_or_after(day=date(year, 2, 10))
        autumn = _monday_on_or_after(day=date(year, 10, 10))
        return [
            (date(year, 1, 1), date(year, 1, 5)),
            (half_term - timedelta(days=3), half_term + timedelta(days=1)),
            (easter - timedelta(days=9), easter + timedelta(days=6)),
            (date(year, 6, 28), date(year, 8, 14)),
            (autumn - timedelta(days=2), autumn + timedelta(days=11)),
            (date(year, 12, 23), date(year, 12, 31)),
        ]
    feb = _monday_on_or_after(day=date(year, 2, 14))
    may = date(year, 5, 31) - timedelta(days=(date(year, 5, 31).weekday() % 7))
    october = _monday_on_or_after(day=date(year, 10, 25))
    return [
        (date(year, 1, 1), date(year, 1, 3)),
        (feb - timedelta(days=2), feb + timedelta(days=6)),
        (easter - timedelta(days=7), easter + timedelta(days=7)),
        (may - timedelta(days=2), may + timedelta(days=6)),
        (date(year, 7, 22), date(year, 8, 31)),
        (october - timedelta(days=2), october + timedelta(days=6)),
        (date(year, 12, 20), date(year, 12, 31)),
    ]


def school_holiday_share(*, days: list[date], series_id: str) -> list[float]:
    """Return the share of pupils on holiday on each date, by the fixed rule.

    A GSP group reads its own nation's windows (the Scottish groups read Scotland's, the others
    England and Wales's), and the national series weights the two by population.

    Args:
        days: The local dates.
        series_id: A series id.

    Returns:
        One share per date, between 0 and 1.
    """
    years = sorted({day.year for day in days})

    def on_holiday(*, nation: str) -> set[date]:
        covered: set[date] = set()
        for year in years:
            for first, last in school_holiday_windows(year=year, nation=nation):
                covered |= {first + timedelta(days=n) for n in range((last - first).days + 1)}
        return covered

    england = on_holiday(nation="england-and-wales")
    scotland = on_holiday(nation="scotland")
    if series_id == NATIONAL_SERIES_ID:
        weight = SCOTLAND_POPULATION_SHARE
        return [(1 - weight) * (day in england) + weight * (day in scotland) for day in days]
    chosen = scotland if series_id in SCOTTISH_GROUPS else england
    return [float(day in chosen) for day in days]


def bank_holiday_sets(*, path: Path) -> dict[str, set[date]]:
    """Read GOV.UK's bank-holiday file.

    Args:
        path: `bank_holidays.json`.

    Returns:
        The dates of `england-and-wales` and `scotland`.
    """
    data = json.loads(path.read_text())
    return {
        nation: {date.fromisoformat(event["date"]) for event in data[nation]["events"]}
        for nation in ("england-and-wales", "scotland")
    }


def series_ids(*, settings: RunSettings) -> tuple[str, ...]:
    """Return the 15 series, the national series first."""
    return settings.country.series_ids


def series_index(*, settings: RunSettings) -> dict[str, int]:
    """Return each series id's index, the national series first."""
    return {series: index for index, series in enumerate(series_ids(settings=settings))}


def centres(*, tables: Path) -> pl.DataFrame:
    """Return each series' population-weighted centre from experiment 793's ERA5 cell weights.

    Args:
        tables: Experiment 793's tables folder.

    Returns:
        Columns `series_id`, `latitude`, and `longitude`.
    """
    return (
        pl.read_parquet(tables / "population_era5.parquet")
        .group_by("group")
        .agg(
            latitude=(pl.col("latitude") * pl.col("weight")).sum() / pl.col("weight").sum(),
            longitude=(pl.col("longitude") * pl.col("weight")).sum() / pl.col("weight").sum(),
        )
        .rename({"group": "series_id"})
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


def local_day_hours(*, days: list[date]) -> dict[date, int]:
    """Return the number of hours in each local day (23, 24, or 25 in Great Britain).

    Args:
        days: The local dates.

    Returns:
        Each date mapped to its length in hours.
    """
    zone = ZoneInfo(LONDON)

    def midnight(day: date) -> datetime:
        return datetime(day.year, day.month, day.day, tzinfo=zone).astimezone(UTC)

    return {
        day: round((midnight(day + timedelta(days=1)) - midnight(day)).total_seconds() / 3600)
        for day in days
    }


def build_grid(
    *, settings: RunSettings, tables: Path, source: Path, first: datetime, last: datetime
) -> pl.DataFrame:
    """Return one row per series and UTC hour from `first` to `last`, with the date-time columns.

    Args:
        settings: The run settings.
        tables: Experiment 793's tables folder (for the population centres).
        source: Experiment 793's data folder (for the bank-holiday file).
        first: The first hour.
        last: The last hour.

    Returns:
        Columns `series_id`, `time`, `local_date`, `local_hour`, and every column of
        `DATETIME_COLUMNS`, sorted by series and time.
    """
    country = settings.country
    hours = hourly_grid(first=first, last=last).with_columns(
        **local_columns(settings=country, time=pl.col("time"))
    )
    days = sorted(hours["local_date"].unique().to_list())
    lengths = local_day_hours(days=days)
    holidays = bank_holiday_sets(path=source / INPUT_ARCHIVES["bank_holidays"])
    places = centres(tables=tables)
    pieces = []
    for series_id in series_ids(settings=settings):
        place = places.filter(pl.col("series_id") == series_id)
        sun = _sun_height(
            times=hours["time"],
            latitude=float(place["latitude"].item()),
            longitude=float(place["longitude"].item()),
        )
        nation = "scotland" if series_id in SCOTTISH_GROUPS else "england-and-wales"
        daily = pl.DataFrame(
            {
                "local_date": days,
                "public_holiday_flag": [float(day in holidays[nation]) for day in days],
                "school_holiday_share": school_holiday_share(days=days, series_id=series_id),
                "clock_change_flag": [float(lengths[day] != HOURS_PER_DAY) for day in days],
            }
        )
        pieces.append(
            hours.with_columns(series_id=pl.lit(series_id), sun_height=pl.Series(sun)).join(
                daily, on="local_date", how="left"
            )
        )
    christmas = pl.date(pl.col("local_date").dt.year(), 12, 25)
    to_this = (pl.col("local_date") - christmas).dt.total_days()
    to_last = (
        pl.col("local_date") - pl.date(pl.col("local_date").dt.year() - 1, 12, 25)
    ).dt.total_days()
    signed = pl.when(to_this.abs() <= to_last.abs()).then(to_this).otherwise(to_last)
    hour_angle = 2 * np.pi * pl.col("local_hour").cast(pl.Float64) / HOURS_PER_DAY
    year_angle = 2 * np.pi * (pl.col("local_date").dt.ordinal_day().cast(pl.Float64) - 1) / 365.25
    return (
        pl.concat(pieces)
        .with_columns(
            hour_sin=hour_angle.sin(),
            hour_cos=hour_angle.cos(),
            **{
                f"weekday_{day}": (pl.col("local_date").dt.weekday() == day).cast(pl.Float64)
                for day in range(1, 8)
            },
            days_from_christmas=signed.clip(-CHRISTMAS_WINDOW_DAYS, CHRISTMAS_WINDOW_DAYS).cast(
                pl.Float64
            )
            / CHRISTMAS_WINDOW_DAYS,
            summer_time_flag=pl.col("summer_time").cast(pl.Float64),
            doy_sin=year_angle.sin(),
            doy_cos=year_angle.cos(),
        )
        .select("series_id", "time", "local_date", "local_hour", *DATETIME_COLUMNS)
        .sort("series_id", "time")
    )


# ---------------------------------------------------------------------------------------------
# Sealed months
# ---------------------------------------------------------------------------------------------


def sealed_start(*, settings: RunSettings) -> datetime:
    """Return the first sealed instant: local midnight starting `sealed_from_month`, as naive UTC.

    Args:
        settings: The run settings.

    Returns:
        The instant; no row at or after it is read unless a script is given `--sealed`.
    """
    year, month = (int(part) for part in settings.country.sealed_from_month.split("-"))
    local = datetime(year, month, 1, tzinfo=ZoneInfo(settings.country.time_zone))
    return local.astimezone(UTC).replace(tzinfo=None)


def before_sealed(*, settings: RunSettings, sealed: bool) -> pl.Expr:
    """Return the filter that keeps only valid times before the sealed months, unless `sealed`.

    Args:
        settings: The run settings.
        sealed: Whether `--sealed` was given, which keeps every row.

    Returns:
        A Boolean expression on the naive UTC `time` column.
    """
    if sealed:
        return pl.lit(value=True)
    return pl.col("time") < sealed_start(settings=settings)


# ---------------------------------------------------------------------------------------------
# Vintages: every value with the time it was published
# ---------------------------------------------------------------------------------------------


def national_vintages(*, national: pl.DataFrame) -> pl.DataFrame:
    """Return INDO as vintages: one publication per hour, at the later of its two half-hours'.

    Args:
        national: Experiment 793's `national_hourly.parquet`: `time`, `target`, and
            `target_publish_time`.

    Returns:
        The `VINTAGE_COLUMNS` frame of the national series.
    """
    return national.select(
        series_id=pl.lit(NATIONAL_SERIES_ID),
        time="time",
        published_at=pl.col("target_publish_time"),
        cdca_run_number=pl.lit(0, dtype=pl.Int16),
        settlement_run=pl.lit(INDO_RUN),
        value_mw=pl.col("target"),
    ).drop_nulls(["published_at", "value_mw"])


def regional_vintages(*, agv: pl.DataFrame, publication_delay_days: int) -> pl.DataFrame:
    """Return every settlement run of every GSP group as hourly vintages.

    Each half-hour's net take is import minus export, in MWh, and twice that is MW. An hour of one
    run exists where both of its half-hours do. Where several runs share a publish time, the run
    with the highest `cdca_run_number` stays.

    Args:
        agv: Elexon's AGV, every run, as experiment 793 stored it: `time`, `gsp_group`,
            `settlement_run`, `cdca_run_number`, `import_export`, `take_mwh`, and `flow_run_date`.
        publication_delay_days: A run is published at 00:00 UTC this many days after its
            `flow_run_date`.

    Returns:
        The `VINTAGE_COLUMNS` frame of the 14 groups.

    Raises:
        ValueError: If a take is negative or an indicator is neither `I` nor `E`.
    """
    if agv.filter(pl.col("take_mwh") < 0).height:
        msg = "an AGV take is negative; the import/export indicator carries the sign"
        raise ValueError(msg)
    unknown = set(agv["import_export"].unique().to_list()) - {"I", "E"}
    if unknown:
        msg = f"unknown AGV import/export indicators {sorted(unknown)}"
        raise ValueError(msg)
    half_hours = agv.group_by(
        "gsp_group", "time", "settlement_run", "cdca_run_number", "flow_run_date"
    ).agg(
        net_mw=2.0
        * (
            pl.col("take_mwh").filter(pl.col("import_export") == "I").sum()
            - pl.col("take_mwh").filter(pl.col("import_export") == "E").sum()
        )
    )
    hourly = (
        half_hours.with_columns(hour=pl.col("time").dt.truncate("1h"))
        .group_by("gsp_group", "hour", "settlement_run", "cdca_run_number", "flow_run_date")
        .agg(value_mw=pl.col("net_mw").mean(), half_hours=pl.len())
        .filter(pl.col("half_hours") == 2)
    )
    return (
        hourly.with_columns(
            published_at=(pl.col("flow_run_date") + pl.duration(days=publication_delay_days)).cast(
                pl.Datetime("us")
            )
        )
        .sort("gsp_group", "hour", "published_at", "cdca_run_number")
        .group_by("gsp_group", "hour", "published_at", maintain_order=True)
        .last()
        .select(
            series_id="gsp_group",
            time="hour",
            published_at="published_at",
            cdca_run_number="cdca_run_number",
            settlement_run="settlement_run",
            value_mw="value_mw",
        )
        .sort("series_id", "time", "published_at")
    )


def vintage_lookup(*, wanted: pl.DataFrame, vintages: pl.DataFrame) -> pl.DataFrame:
    """Return, for each wanted hour, the newest run published at or before the row's `known_by`.

    Args:
        wanted: Columns `series_id`, `lag_time`, and `known_by`.
        vintages: The `VINTAGE_COLUMNS` frame, one row per series, hour, and publish time.

    Returns:
        The wanted rows with `value_mw`, `lag_published_at` (the run's publish time), and
        `lag_run` (the run's name), null where no run had published the hour by `known_by`.
    """
    right = vintages.select(
        "series_id",
        lag_time="time",
        lag_published_at="published_at",
        value_mw="value_mw",
        lag_run="settlement_run",
    ).sort("lag_published_at")
    return wanted.sort("known_by").join_asof(
        right,
        left_on="known_by",
        right_on="lag_published_at",
        by=["series_id", "lag_time"],
        strategy="backward",
    )


def newest_by_cutoff(*, vintages: pl.DataFrame, cutoff: datetime) -> pl.DataFrame:
    """Return each series' value of each hour from the newest run published at or before a cutoff.

    Args:
        vintages: The `VINTAGE_COLUMNS` frame.
        cutoff: A naive UTC time.

    Returns:
        Columns `series_id`, `time`, `cutoff_value_mw`, and `cutoff_published_at`.
    """
    return (
        vintages.filter(pl.col("published_at") <= cutoff)
        .sort("series_id", "time", "published_at", "cdca_run_number")
        .group_by("series_id", "time", maintain_order=True)
        .last()
        .select(
            "series_id",
            "time",
            cutoff_value_mw="value_mw",
            cutoff_published_at="published_at",
        )
    )


def apply_training_targets(
    *, frame: pl.DataFrame, vintages: pl.DataFrame, cutoff: datetime
) -> pl.DataFrame:
    """Replace the target of every hour that ends by the cutoff with its value as of the cutoff.

    A training target is the newest run published by the fold's training cutoff, so no revision
    published later reaches the fit. A row that ends after the cutoff keeps its stored target
    (Elexon's SF run for a GSP group), which only a scored test row uses.

    Args:
        frame: Rows with `series_id`, `time`, and `target_mw`.
        vintages: The `VINTAGE_COLUMNS` frame.
        cutoff: The fold's training cutoff, naive UTC.

    Returns:
        The rows with `target_mw` replaced where the hour ends by the cutoff, and
        `target_published_at` (null for a row that kept its stored target).
    """
    newest = newest_by_cutoff(vintages=vintages, cutoff=cutoff)
    joined = frame.join(newest, on=["series_id", "time"], how="left")
    ends_by_cutoff = pl.col("time") + pl.duration(hours=1) <= cutoff
    return joined.with_columns(
        target_mw=pl.when(ends_by_cutoff)
        .then(pl.col("cutoff_value_mw"))
        .otherwise(pl.col("target_mw")),
        target_published_at=pl.when(ends_by_cutoff).then(pl.col("cutoff_published_at")),
    ).drop("cutoff_value_mw", "cutoff_published_at")


# ---------------------------------------------------------------------------------------------
# Lags
# ---------------------------------------------------------------------------------------------


def day_lag_minimum(*, time: pl.Expr, cutoff: pl.Expr) -> pl.Expr:
    """Return the smallest whole number of days back whose hour ends at or before the cutoff.

    Args:
        time: The target hour's start (naive UTC).
        cutoff: The measured cutoff of the target hour.

    Returns:
        An integer expression of at least 1.
    """
    seconds_past = (time + pl.duration(hours=1) - cutoff).dt.total_seconds()
    seconds_per_day = HOURS_PER_DAY * 3600
    return ((seconds_past + seconds_per_day - 1) // seconds_per_day).clip(lower_bound=1)


def add_day_lag(
    *, frame: pl.DataFrame, vintages: pl.DataFrame, source: LagSourceType = "vintage"
) -> pl.DataFrame:
    """Add the day lag: the newest same-hour value that ends by the cutoff and was published.

    For each row, the candidates are the hours `k` days back for `k` from the cutoff's minimum
    (`day_lag_minimum`) to `DAY_LAG_SEARCH_DAYS` days further. The lag is the smallest `k` whose
    hour has a run published by the row's origin. A `live` lag has no publish condition: it reads
    the newest run ever published, which is not issuable at the origin.

    Args:
        frame: Rows with `series_id`, `time`, `origin_time`, and `measured_cutoff`.
        vintages: The `VINTAGE_COLUMNS` frame.
        source: `vintage` or `live`.

    Returns:
        The rows with `day_lag_time`, `day_lag_mw`, `day_lag_end`, `day_lag_published_at`, and
        `day_lag_run`, null where no candidate had a value. A `live` lag's columns end `_live`.
    """
    suffix = "_live" if source == "live" else ""
    known_by = pl.lit(FAR_FUTURE) if source == "live" else pl.col("origin_time")
    keyed = frame.with_row_index("row_id").with_columns(
        k_min=day_lag_minimum(time=pl.col("time"), cutoff=pl.col("measured_cutoff"))
    )
    candidates = (
        keyed.select("row_id", "series_id", "time", "k_min", "origin_time")
        .join(pl.DataFrame({"extra": range(DAY_LAG_SEARCH_DAYS + 1)}), how="cross")
        .with_columns(k=pl.col("k_min") + pl.col("extra"))
        .with_columns(lag_time=pl.col("time") - pl.duration(days=pl.col("k")), known_by=known_by)
        .select("row_id", "series_id", "k", "lag_time", "known_by")
    )
    found = (
        vintage_lookup(wanted=candidates, vintages=vintages)
        .filter(pl.col("value_mw").is_not_null())
        .sort("row_id", "k")
        .group_by("row_id", maintain_order=True)
        .first()
        .select(
            "row_id",
            **{
                f"day_lag_time{suffix}": "lag_time",
                f"day_lag_mw{suffix}": "value_mw",
                f"day_lag_end{suffix}": pl.col("lag_time") + pl.duration(hours=1),
                f"day_lag_published_at{suffix}": "lag_published_at",
                f"day_lag_run{suffix}": "lag_run",
            },
        )
    )
    return (
        keyed.join(found, on="row_id", how="left").drop("row_id", "k_min").sort("series_id", "time")
    )


def local_hours_earlier(*, local_date: pl.Expr, local_hour: pl.Expr, days: int) -> pl.Expr:
    """Return the UTC time of the same local hour `days` local days earlier.

    Where the hour occurs twice (the autumn clock change) the earlier instance is read; where it
    does not occur (the spring clock change) the result is null.

    Args:
        local_date: The row's local date.
        local_hour: The row's local hour.
        days: How many local days back.

    Returns:
        A naive UTC `Datetime` expression.
    """
    local = (local_date - pl.duration(days=days)).cast(pl.Datetime("us")) + pl.duration(
        hours=local_hour
    )
    return (
        local.dt.replace_time_zone(LONDON, ambiguous="earliest", non_existent="null")
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
    )


def add_week_lag(
    *, frame: pl.DataFrame, vintages: pl.DataFrame, source: LagSourceType = "vintage"
) -> pl.DataFrame:
    """Add the week lag: 7 local days earlier, else 14, from the newest run published by the origin.

    Args:
        frame: Rows with `series_id`, `time`, `local_date`, `local_hour`, and `origin_time`.
        vintages: The `VINTAGE_COLUMNS` frame.
        source: `vintage` or `live` (see `add_day_lag`).

    Returns:
        The rows with `week_lag_time`, `week_lag_mw`, `week_lag_end`, `week_lag_published_at`,
        `week_lag_run`, and `week_lag_fallback` (true where the 14-day value was read). A `live`
        lag's columns end `_live`.
    """
    suffix = "_live" if source == "live" else ""
    keyed = frame.with_row_index("row_id")
    pieces = []
    for back in WEEK_LAG_DAYS:
        wanted = keyed.select(
            "row_id",
            "series_id",
            lag_time=local_hours_earlier(
                local_date=pl.col("local_date"), local_hour=pl.col("local_hour"), days=back
            ),
            known_by=pl.lit(FAR_FUTURE) if source == "live" else pl.col("origin_time"),
        ).filter(pl.col("lag_time").is_not_null())
        pieces.append(
            vintage_lookup(wanted=wanted, vintages=vintages)
            .filter(pl.col("value_mw").is_not_null())
            .with_columns(back=pl.lit(back))
        )
    chosen = (
        pl.concat(pieces)
        .sort("row_id", "back")
        .group_by("row_id", maintain_order=True)
        .first()
        .select(
            "row_id",
            **{
                f"week_lag_time{suffix}": "lag_time",
                f"week_lag_mw{suffix}": "value_mw",
                f"week_lag_end{suffix}": pl.col("lag_time") + pl.duration(hours=1),
                f"week_lag_published_at{suffix}": "lag_published_at",
                f"week_lag_run{suffix}": "lag_run",
                f"week_lag_fallback{suffix}": pl.col("back") == WEEK_LAG_DAYS[1],
            },
        )
    )
    return keyed.join(chosen, on="row_id", how="left").drop("row_id").sort("series_id", "time")


def use_lag_source(*, frame: pl.DataFrame, arm: Arm) -> pl.DataFrame:
    """Return the rows with the arm's lag columns under the plain names.

    The `live-gsp-lags` arm swaps each `*_live` lag column in for the vintage column of the same
    name; every other arm keeps the vintage columns.

    Args:
        frame: A rows table with both sets of lag columns.
        arm: The arm.

    Returns:
        The rows.
    """
    if arm.lag_source == "vintage":
        return frame
    names = [
        f"{kind}_lag_{field}"
        for kind in LAG_KINDS
        for field in ("time", "mw", "end", "published_at", "run")
    ] + ["week_lag_fallback"]
    return frame.drop(names).rename({f"{name}_live": name for name in names})


# ---------------------------------------------------------------------------------------------
# NESO's embedded capacity and forecasts
# ---------------------------------------------------------------------------------------------


def settlement_period_start(*, settlement_date: pl.Expr, settlement_period: pl.Expr) -> pl.Expr:
    """Return the naive UTC start of a settlement period from its local date and period number.

    A settlement day starts at local midnight, which is never ambiguous in Great Britain because
    the clocks change at 01:00 UTC.

    Args:
        settlement_date: The settlement date (`Date`).
        settlement_period: The period number, 1 to 46, 48, or 50.

    Returns:
        The period's start.
    """
    midnight = (
        settlement_date.cast(pl.Datetime("us"))
        .dt.replace_time_zone(LONDON)
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
    )
    return midnight + pl.duration(minutes=30 * (settlement_period.cast(pl.Int64) - 1))


def issue_time_expr(*, column: str = "Forecast_Datetime") -> pl.Expr:
    """Return an issue's time: its `Forecast_Datetime` text without the `Z`, read as UTC.

    The text carries a literal `Z`. Whichever of London local time and UTC the text is in, this
    reading is never earlier than the true publication time, so no origin reads an issue before
    it was published; at worst the issue looks up to one hour later than it was.

    Args:
        column: The text column.

    Returns:
        A naive `Datetime` expression, null where the text does not parse.
    """
    text = pl.col(column).str.strip_chars().str.replace(r"Z$", "")
    return pl.coalesce(
        text.str.to_datetime(format="%Y-%m-%dT%H:%M:%S", strict=False, time_unit="us"),
        text.str.to_datetime(format="%Y-%m-%d %H:%M:%S", strict=False, time_unit="us"),
        text.str.to_datetime(format="%Y-%m-%dT%H:%M", strict=False, time_unit="us"),
    )


def read_embedded_issues(*, path: Path) -> pl.DataFrame:
    """Return each issue of NESO's embedded forecast archive with its largest stated capacities.

    Args:
        path: `inputs/neso_embedded/neso_embedded.parquet`, every column a string.

    Returns:
        Columns `issue_time`, `solar_capacity_mw`, and `wind_capacity_mw`, one row per issue.

    Raises:
        ValueError: If an issue time fails to parse.
    """
    frame = (
        pl.scan_parquet(path)
        .group_by("Forecast_Datetime")
        .agg(
            solar_capacity_mw=pl.col("EMBEDDED_SOLAR_CAPACITY").cast(pl.Float64).max(),
            wind_capacity_mw=pl.col("EMBEDDED_WIND_CAPACITY").cast(pl.Float64).max(),
        )
        .collect()
        .with_columns(issue_time=issue_time_expr())
    )
    bad = frame.filter(pl.col("issue_time").is_null())
    if bad.height:
        examples = bad["Forecast_Datetime"].head(3).to_list()
        msg = f"{bad.height} unparsed Forecast_Datetime values, e.g. {examples}"
        raise ValueError(msg)
    return (
        frame.group_by("issue_time")
        .agg(pl.col("solar_capacity_mw").max(), pl.col("wind_capacity_mw").max())
        .sort("issue_time")
    )


def capacity_as_of(*, issues: pl.DataFrame, origins: pl.DataFrame) -> pl.DataFrame:
    """Return the wind capacity the newest issue at or before each day's origin states.

    Args:
        issues: The output of `read_embedded_issues`.
        origins: Experiment 793's `origins_<origin>.parquet`: `local_date`, `origin_time`.

    Returns:
        Columns `local_date`, `wind_capacity_mw`, and `wind_capacity_issue_time`, null for a day
        before the archive's first issue.
    """
    return (
        origins.select("local_date", "origin_time")
        .sort("origin_time")
        .join_asof(
            issues.select(
                wind_capacity_issue_time="issue_time", wind_capacity_mw="wind_capacity_mw"
            ).sort("wind_capacity_issue_time"),
            left_on="origin_time",
            right_on="wind_capacity_issue_time",
            strategy="backward",
        )
        .select("local_date", "wind_capacity_mw", "wind_capacity_issue_time")
        .sort("local_date")
    )


def embedded_forecasts_as_of(
    *, path: Path, origin: GbOrigin, first_day: date, last_day: date
) -> pl.DataFrame:
    """Return NESO's embedded solar and wind forecast of each target hour, as of the origin.

    For each hour, the newest issue at or before the origin of the hour's local day that covers
    both of the hour's half-hours; the hour's value is the mean of the two half-hours.

    Args:
        path: `inputs/neso_embedded/neso_embedded.parquet`.
        origin: The origin.
        first_day: The first target local date.
        last_day: The last target local date.

    Returns:
        Columns `time`, `embedded_solar_forecast_mw`, `embedded_wind_forecast_mw`, and
        `embedded_issue_time`, one row per hour.
    """
    scan = pl.scan_parquet(path).filter(
        pl.col("SETTLEMENT_DATE")
        .str.slice(0, 10)
        .is_between(pl.lit(first_day.isoformat()), pl.lit(last_day.isoformat()))
    )
    issues = (
        scan.select("Forecast_Datetime")
        .unique()
        .collect()
        .with_columns(issue_time=issue_time_expr())
        .drop_nulls("issue_time")
        .lazy()
    )
    start = settlement_period_start(
        settlement_date=pl.col("SETTLEMENT_DATE").str.slice(0, 10).str.to_date(format="%Y-%m-%d"),
        settlement_period=pl.col("SETTLEMENT_PERIOD"),
    )
    local = local_columns(settings=GB, time=pl.col("hour"))
    origin_time = (local["local_date"] - pl.duration(days=1)).cast(pl.Datetime("us")) + pl.duration(
        hours=origin.hour_utc
    )
    per_issue = (
        scan.join(issues, on="Forecast_Datetime")
        .with_columns(hour=start.dt.truncate("1h"))
        .with_columns(origin_time=origin_time)
        .filter(pl.col("issue_time") <= pl.col("origin_time"))
        .group_by("hour", "issue_time")
        .agg(
            embedded_solar_forecast_mw=pl.col("EMBEDDED_SOLAR_FORECAST").cast(pl.Float64).mean(),
            embedded_wind_forecast_mw=pl.col("EMBEDDED_WIND_FORECAST").cast(pl.Float64).mean(),
            half_hours=pl.len(),
        )
        .filter(pl.col("half_hours") == 2)
    )
    return (
        per_issue.sort("hour", "issue_time")
        .group_by("hour")
        .last()
        .select(
            time="hour",
            embedded_solar_forecast_mw="embedded_solar_forecast_mw",
            embedded_wind_forecast_mw="embedded_wind_forecast_mw",
            embedded_issue_time="issue_time",
        )
        .sort("time")
        .collect()
    )


# ---------------------------------------------------------------------------------------------
# The rows table of one origin
# ---------------------------------------------------------------------------------------------


def ens_mean_columns() -> list[str]:
    """Return the ENS mean columns: every variable, the 925 hPa temperature, then the inversion."""
    return [
        *[f"{variable}_mean" for variable in (*LAYOUT_ENS_VARIABLES, UPPER_AIR_VARIABLE)],
        "t925_minus_t2m_mean",
    ]


def ens_spread_columns() -> list[str]:
    """Return the ENS spread columns of the mixer: every variable and the 925 hPa temperature."""
    return [f"{variable}_spread" for variable in (*LAYOUT_ENS_VARIABLES, UPPER_AIR_VARIABLE)]


def target_hours(*, settings: RunSettings, origin: GbOrigin, per_day: pl.DataFrame) -> pl.DataFrame:
    """Return one row per series and hour of each target day, with the origin and the ENS run.

    Args:
        settings: The run settings.
        origin: The origin.
        per_day: Experiment 793's `origins_<origin>.parquet` restricted to the days to build:
            `local_date`, `origin_time`, `ens_init_time`, and `ens_available_at`.

    Returns:
        Columns `series_id`, `time`, `local_date`, `local_hour`, `origin_time`,
        `measured_cutoff`, `ens_init_time`, and `ens_available_at`, for each day with an ENS run.
    """
    country = settings.country
    days = per_day.drop_nulls("ens_init_time").sort("local_date")
    first = days["local_date"].min()
    last = days["local_date"].max()
    if not isinstance(first, date) or not isinstance(last, date):
        msg = "no target day has an ENS run"
        raise TypeError(msg)
    zone = ZoneInfo(LONDON)
    start = datetime(first.year, first.month, first.day, tzinfo=zone).astimezone(UTC)
    end = datetime(last.year, last.month, last.day, tzinfo=zone) + timedelta(days=1)
    hours = (
        hourly_grid(
            first=start.replace(tzinfo=None),
            last=end.astimezone(UTC).replace(tzinfo=None) - timedelta(hours=1),
        )
        .with_columns(**local_columns(settings=country, time=pl.col("time")))
        .select("time", "local_date", "local_hour")
        .join(
            days.select("local_date", "origin_time", "ens_init_time", "ens_available_at"),
            on="local_date",
        )
        .with_columns(
            measured_cutoff=pl.col("origin_time") - pl.duration(hours=country.measured_lag_hours)
        )
    )
    return hours.join(pl.DataFrame({"series_id": list(series_ids(settings=settings))}), how="cross")


def scan_ens(*, paths: list[Path]) -> pl.LazyFrame:
    """Scan experiment 793's hourly ENS run files with the union of their columns.

    The files have three schemas: the runs before 1 April 2024 lack `missing_tcc` and
    `dropped_members`, and the runs before 5 September 2024 lack `dropped_members`. A column a
    file lacks reads as null. A NaN reads as null, so a missing value is missing everywhere
    (Polars counts a NaN as a value).

    Args:
        paths: The run files.

    Returns:
        The runs' rows.
    """
    schema: dict[str, pl.DataType] = {}
    for path in paths:
        for name, dtype in pl.read_parquet_schema(path).items():
            schema.setdefault(name, dtype)
    return pl.scan_parquet(paths, schema=schema, missing_columns="insert").with_columns(
        cs.float().fill_nan(None)
    )


def join_ens(*, rows: pl.DataFrame, tables: Path) -> pl.DataFrame:
    """Join each row to its ENS run's hourly means and spreads.

    Args:
        rows: The output of `target_hours`.
        tables: Experiment 793's tables folder.

    Returns:
        The rows with `ens_lead_hours`, every ENS mean and spread column, and `lead_scaled`;
        a row whose run has no value at its hour keeps null columns.
    """
    runs = sorted(rows["ens_init_time"].unique().to_list())
    columns = [*ens_mean_columns(), *ens_spread_columns()]
    ens = (
        scan_ens(paths=ens_files(tables=tables, runs=runs))
        .select("init_time", "valid_time", "series_id", "lead_hours", *columns)
        .rename(
            {"init_time": "ens_init_time", "valid_time": "time", "lead_hours": "ens_lead_hours"}
        )
        .collect()
    )
    joined = rows.join(ens, on=["ens_init_time", "time", "series_id"], how="left")
    return joined.with_columns(
        lead_scaled=pl.col("ens_lead_hours").cast(pl.Float64) / LEAD_SCALE_HOURS,
        wind_speed_100m_mean=(
            pl.col("wind_u_100m_mean") ** 2 + pl.col("wind_v_100m_mean") ** 2
        ).sqrt(),
    )


def add_capacity_columns(
    *, rows: pl.DataFrame, origins: pl.DataFrame, wind: pl.DataFrame
) -> pl.DataFrame:
    """Add NESO's capacity as known at the origin, and the weather columns times it.

    Solar capacity is experiment 793's `solar_capacity_mw`; wind capacity is `capacity_as_of`.
    Both are in GW. `solar_times_capacity` is the ENS short-wave radiation (W/m^2) times the solar
    capacity, and `wind_times_capacity` is the 100 m wind speed (m/s) times the wind capacity.

    Args:
        rows: Rows with `local_date` and the ENS means.
        origins: Experiment 793's `origins_<origin>.parquet`, with `solar_capacity_mw`,
            `capacity_issue_time`, and `capacity_from_archive`.
        wind: The output of `capacity_as_of`.

    Returns:
        The rows with `solar_capacity_gw`, `wind_capacity_gw`, `solar_capacity_issue_time`,
        `solar_capacity_from_archive`, `wind_capacity_issue_time`, and the two product columns.
    """
    capacity = origins.select(
        "local_date",
        solar_capacity_gw=pl.col("solar_capacity_mw") / 1000.0,
        solar_capacity_issue_time="capacity_issue_time",
        solar_capacity_from_archive="capacity_from_archive",
    ).join(
        wind.select(
            "local_date",
            wind_capacity_gw=pl.col("wind_capacity_mw") / 1000.0,
            wind_capacity_issue_time="wind_capacity_issue_time",
        ),
        on="local_date",
        how="left",
    )
    short_wave = "downward_short_wave_radiation_flux_surface_mean"
    return rows.join(capacity, on="local_date", how="left").with_columns(
        solar_times_capacity=pl.col(short_wave) * pl.col("solar_capacity_gw"),
        wind_times_capacity=pl.col("wind_speed_100m_mean") * pl.col("wind_capacity_gw"),
    )


def add_embedded_forecasts(*, rows: pl.DataFrame, embedded: pl.DataFrame) -> pl.DataFrame:
    """Add NESO's embedded forecasts for each target hour, in GW (the same for every series).

    Args:
        rows: Rows with `time`.
        embedded: The output of `embedded_forecasts_as_of`.

    Returns:
        The rows with `embedded_solar_forecast_gw`, `embedded_wind_forecast_gw`, and
        `embedded_issue_time`.
    """
    return rows.join(
        embedded.select(
            "time",
            embedded_solar_forecast_gw=pl.col("embedded_solar_forecast_mw") / 1000.0,
            embedded_wind_forecast_gw=pl.col("embedded_wind_forecast_mw") / 1000.0,
            embedded_issue_time="embedded_issue_time",
        ),
        on="time",
        how="left",
    )


def build_origin_rows(
    *,
    settings: RunSettings,
    origin: GbOrigin,
    tables: Path,
    per_day: pl.DataFrame,
    vintages: pl.DataFrame,
    wind: pl.DataFrame,
    embedded: pl.DataFrame,
    targets: pl.DataFrame,
) -> pl.DataFrame:
    """Build the rows table of one origin for the given target days.

    Args:
        settings: The run settings.
        origin: The origin.
        tables: Experiment 793's tables folder.
        per_day: Experiment 793's `origins_<origin>.parquet` for the days to build.
        vintages: The `VINTAGE_COLUMNS` frame of every series.
        wind: The output of `capacity_as_of`.
        embedded: The output of `embedded_forecasts_as_of`.
        targets: Columns `series_id`, `time`, and `target_mw`: INDO for the national series and
            Elexon's SF run for a GSP group.

    Returns:
        One row per series and target hour of each target day with an ENS run.
    """
    country = settings.country
    rows = join_ens(
        rows=target_hours(settings=settings, origin=origin, per_day=per_day), tables=tables
    )
    ens = scan_ens(paths=sorted((tables / "ens_hourly").glob("*.parquet"))).select(
        "init_time",
        "valid_time",
        "series_id",
        "temperature_2m_mean",
        "downward_short_wave_radiation_flux_surface_mean",
    )
    history = history_columns(
        settings=country,
        ens=ens,
        per_day=per_day.select("local_date", "ens_init_time"),
    )
    rows = rows.join(history, on=["series_id", "time"], how="left")
    rows = add_capacity_columns(rows=rows, origins=per_day, wind=wind)
    rows = add_embedded_forecasts(rows=rows, embedded=embedded)
    rows = rows.join(targets, on=["series_id", "time"], how="left")
    rows = add_day_lag(frame=rows, vintages=vintages)
    rows = add_week_lag(frame=rows, vintages=vintages)
    rows = add_day_lag(frame=rows, vintages=vintages, source="live")
    rows = add_week_lag(frame=rows, vintages=vintages, source="live")
    return rows.sort("series_id", "time")


def read_rows(
    *, settings: RunSettings, root: Path, origin: GbOrigin, sealed: bool = False
) -> pl.DataFrame:
    """Read the rows table of one origin, every year, before the sealed months.

    Args:
        settings: The run settings.
        root: The output root whose `tables/rows_<origin>/` the build step wrote.
        origin: The origin.
        sealed: Whether to read the sealed months too.

    Returns:
        The rows, sorted by series and time.

    Raises:
        FileNotFoundError: If the build step has not written the table.
    """
    folder = tables_dir(root=root) / f"rows_{origin.name}"
    paths = sorted(folder.glob("*.parquet"))
    if not paths:
        msg = f"{folder} holds no rows; run `e00799_world.py build --origin {origin.name}` first"
        raise FileNotFoundError(msg)
    return (
        pl.scan_parquet(paths)
        .filter(before_sealed(settings=settings, sealed=sealed))
        .collect()
        .sort("series_id", "time")
    )


def read_vintages(*, root: Path) -> pl.DataFrame:
    """Read the vintages table the build step wrote.

    Args:
        root: The output root.

    Returns:
        The `VINTAGE_COLUMNS` frame.
    """
    return pl.read_parquet(tables_dir(root=root) / "vintages.parquet")


# ---------------------------------------------------------------------------------------------
# The origin check on the rows
# ---------------------------------------------------------------------------------------------


class OriginError(AssertionError):
    """A row reads a value that was not known at its origin."""


def known_at_origin_rules(*, settings: RunSettings, origin: GbOrigin) -> dict[str, pl.Expr]:
    """Return each rule as an expression that is true on a violating row.

    Args:
        settings: The run settings.
        origin: The origin.

    Returns:
        Rule label mapped to its violation expression. A null provenance beside a value is a
        violation, because a rule on a null time would otherwise pass.
    """
    country = settings.country
    delay = pl.duration(hours=country.ens_publication_delay_hours)
    cutoff = pl.col("origin_time") - pl.duration(hours=country.measured_lag_hours)
    permitted = (pl.col("local_date") - pl.duration(days=origin.ens_run_days_before)).cast(
        pl.Datetime("us")
    )
    rules: dict[str, pl.Expr] = {
        "origin differs from the origin rule": pl.col("origin_time")
        != (pl.col("local_date") - pl.duration(days=1)).cast(pl.Datetime("us"))
        + pl.duration(hours=origin.hour_utc),
        "measured cutoff differs from the origin rule": pl.col("measured_cutoff") != cutoff,
        "target hour before its origin": pl.col("time") <= pl.col("origin_time"),
        "ENS run newer than permitted": pl.col("ens_init_time") > permitted,
        "ENS run published after the origin": pl.col("ens_available_at") > pl.col("origin_time"),
        "ENS run read without a commit time": pl.col("ens_init_time").is_not_null()
        & pl.col("ens_available_at").is_null(),
        "lead differs from valid time minus run": pl.col("ens_lead_hours").is_not_null()
        & (
            pl.col("ens_lead_hours").cast(pl.Int64)
            != (pl.col("time") - pl.col("ens_init_time")).dt.total_hours()
        ),
        "history read a newer run": pl.col("history_newest_init") > pl.col("ens_init_time"),
        "history read with a null run": pl.col(history_column_names(settings=GB)[0]).is_not_null()
        & pl.col("history_newest_init").is_null(),
        "solar capacity issued after the origin": pl.col("solar_capacity_issue_time")
        > pl.col("origin_time"),
        "wind capacity issued after the origin": pl.col("wind_capacity_issue_time")
        > pl.col("origin_time"),
        "wind capacity read with a null issue time": pl.col("wind_capacity_gw").is_not_null()
        & pl.col("wind_capacity_issue_time").is_null(),
        "embedded forecast issued after the origin": pl.col("embedded_issue_time")
        > pl.col("origin_time"),
        "embedded forecast read with a null issue time": pl.col(
            "embedded_solar_forecast_gw"
        ).is_not_null()
        & pl.col("embedded_issue_time").is_null(),
    }
    for kind in LAG_KINDS:
        rules |= {
            f"{kind} lag read with a null end": pl.col(f"{kind}_lag_mw").is_not_null()
            & pl.col(f"{kind}_lag_end").is_null(),
            f"{kind} lag ends after the cutoff": pl.col(f"{kind}_lag_end") > cutoff,
            f"{kind} lag read with a null publish time": pl.col(f"{kind}_lag_mw").is_not_null()
            & pl.col(f"{kind}_lag_published_at").is_null(),
            f"{kind} lag published after the origin": pl.col(f"{kind}_lag_published_at")
            > pl.col("origin_time"),
            f"{kind} lag read with a null weather run": pl.col(f"{kind}_lag_mw").is_not_null()
            & (pl.col(f"{kind}_lag_time") >= pl.col("time").min())
            & pl.col(f"{kind}_lag_weather_init").is_null(),
            f"{kind} lag's weather published after the origin": pl.col(f"{kind}_lag_weather_init")
            + delay
            > pl.col("origin_time"),
        }
    return rules


def violation_counts(*, rows: pl.DataFrame, rules: dict[str, pl.Expr]) -> dict[str, int]:
    """Return how many rows violate each rule, for the rules that any row violates.

    Args:
        rows: The rows to check.
        rules: The output of `known_at_origin_rules`.

    Returns:
        Rule label mapped to its violating row count, without the rules nobody violates.
    """
    counts = rows.select(
        **{label: rule.fill_null(value=False).sum() for label, rule in rules.items()}
    ).row(0, named=True)
    return {label: int(count) for label, count in counts.items() if count}


def add_lag_weather_init(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Add the ENS run behind each lag's own hour, which the expected-input table reads.

    The rows must not hold the two columns already, or Polars names the new ones `*_right`.

    Args:
        rows: Rows with `series_id`, `time`, `ens_init_time`, and the lag times.

    Returns:
        The rows with `day_lag_weather_init` and `week_lag_weather_init`.
    """
    runs = rows.select("series_id", "time", lag_run="ens_init_time")
    for lag in LAG_KINDS:
        rows = rows.join(
            runs.rename({"time": f"{lag}_lag_time", "lag_run": f"{lag}_lag_weather_init"}),
            on=["series_id", f"{lag}_lag_time"],
            how="left",
        )
    return rows


def assert_known_at_origin(*, settings: RunSettings, origin: GbOrigin, frame: pl.DataFrame) -> None:
    """Check, vectorised, that every input of every row was known at the origin.

    Args:
        settings: The run settings.
        origin: The origin.
        frame: The rows table, with the vintage lag columns and `*_lag_weather_init`.

    Raises:
        OriginError: If a row fails a rule.
    """
    framed = frame if "day_lag_weather_init" in frame.columns else add_lag_weather_init(rows=frame)
    failed = violation_counts(
        rows=framed, rules=known_at_origin_rules(settings=settings, origin=origin)
    )
    if failed:
        msg = f"rows at {origin.name} read values not known at the origin: {failed}"
        raise OriginError(msg)


def assert_targets_known_at_cutoff(*, frame: pl.DataFrame, cutoff: datetime) -> None:
    """Check that every training target ending by the cutoff was published by the cutoff.

    Args:
        frame: The output of `apply_training_targets`.
        cutoff: The fold's training cutoff.

    Raises:
        OriginError: If a target was published after the cutoff or has no publish time.
    """
    ends_by_cutoff = pl.col("time") + pl.duration(hours=1) <= cutoff
    late = frame.filter(
        ends_by_cutoff
        & (
            (pl.col("target_published_at") > cutoff)
            | (pl.col("target_mw").is_not_null() & pl.col("target_published_at").is_null())
        )
    )
    if late.height:
        msg = f"{late.height} training targets were published after the cutoff {cutoff}"
        raise OriginError(msg)


# ---------------------------------------------------------------------------------------------
# Layouts, scales, and rows
# ---------------------------------------------------------------------------------------------


def layout_for(*, settings: RunSettings, arm: Arm, step: Step) -> Layout:
    """Return the input layout of one arm at one step.

    The weather block holds the ENS means (the 925 hPa columns among them, and no total cloud
    cover, because experiment 793's table lacks it for 27% of its hourly rows), the two columns that
    multiply the weather by capacity, and the arm's added columns. The date-time block holds the
    calendar columns and the two capacity levels. The mixer block holds the spreads, the lead, and
    the week-lag fallback flag. An arm removes its `drop` columns from every block, and the
    temperature-history control removes the whole history block.

    Args:
        settings: The run settings.
        arm: The arm.
        step: The step (unused: every step of an arm reads one layout).

    Returns:
        The layout.
    """
    del settings, step
    history = () if arm.name == NO_HISTORY_ARM else tuple(history_names())
    kept = set(arm.drop)
    return Layout(
        weather=tuple(
            column
            for column in (*ens_mean_columns(), *CAPACITY_PRODUCT_COLUMNS, *arm.add_weather)
            if column not in kept
        ),
        history=tuple(column for column in history if column not in kept),
        datetime=tuple(
            column for column in (*DATETIME_COLUMNS, *CAPACITY_LEVEL_COLUMNS) if column not in kept
        ),
        mixer=tuple(
            column
            for column in (*ens_spread_columns(), LEAD_COLUMN, FALLBACK_COLUMN)
            if column not in kept
        ),
    )


def history_names() -> list[str]:
    """Return the temperature-history column names of Great Britain's settings."""
    return history_column_names(settings=GB)


def assert_finite_or_null(*, frame: pl.DataFrame, columns: tuple[str, ...]) -> None:
    """Raise if any of the columns holds a NaN or an infinite value (a null is allowed).

    Args:
        frame: The rows.
        columns: The columns to check.

    Raises:
        ValueError: If a column holds a NaN or an infinite value.
    """
    flags = frame.select(
        pl.col(column).cast(pl.Float64).is_finite().not_().any().alias(column) for column in columns
    ).row(0, named=True)
    bad = [column for column, flag in flags.items() if flag]
    if bad:
        msg = f"columns {bad} hold a NaN or an infinite value; a missing value must be null"
        raise ValueError(msg)


def fit_standardiser(*, frame: pl.DataFrame, columns: tuple[str, ...]) -> Standardiser:
    """Return the mean and standard deviation of each column over the rows (std at least 1e-6).

    Args:
        frame: The training rows.
        columns: The columns.

    Returns:
        The standardiser.

    Raises:
        ValueError: If a column holds a NaN or an infinite value, or its mean or standard
            deviation is not finite.
    """
    assert_finite_or_null(frame=frame, columns=columns)
    stats = frame.select(
        *[pl.col(column).cast(pl.Float64).mean().alias(f"{column}__mean") for column in columns],
        *[pl.col(column).cast(pl.Float64).std().alias(f"{column}__std") for column in columns],
    ).row(0, named=True)
    standardiser: Standardiser = {}
    for column in columns:
        mean, std = stats[f"{column}__mean"], stats[f"{column}__std"]
        if mean is None or std is None or not (math.isfinite(mean) and math.isfinite(std)):
            msg = f"column {column} has a non-finite mean {mean} or standard deviation {std}"
            raise ValueError(msg)
        standardiser[column] = (float(mean), max(float(std), 1e-6))
    return standardiser


def step_standardiser(
    *, layout: Layout, train: pl.DataFrame, previous: Standardiser | None
) -> Standardiser:
    """Return a step's standardiser: every column already scaled keeps its earlier statistics.

    Args:
        layout: The step's layout.
        train: The step's training rows.
        previous: The previous step's standardiser, or None at the first step.

    Returns:
        The standardiser of every column of the layout and of every earlier step.
    """
    earlier = dict(previous or {})
    new = tuple(column for column in layout.features if column not in earlier)
    return earlier | (fit_standardiser(frame=train, columns=new) if new else {})


def fit_target_scale(*, frame: pl.DataFrame, settings: RunSettings) -> TargetScale:
    """Return each series' mean and standard deviation of `target_mw` over the training rows.

    Args:
        frame: The training rows of every series.
        settings: The run settings.

    Returns:
        The scale, in `series_ids` order.

    Raises:
        ValueError: If a series has no training row.
    """
    stats = frame.group_by("series_id").agg(
        mean=pl.col("target_mw").mean(), std=pl.col("target_mw").std()
    )
    lookup = {row["series_id"]: (row["mean"], row["std"]) for row in stats.iter_rows(named=True)}
    ids = series_ids(settings=settings)
    missing = [series for series in ids if series not in lookup]
    if missing:
        msg = f"series without training rows: {missing}"
        raise ValueError(msg)
    return TargetScale(
        series_ids=ids,
        mean_mw=np.array([lookup[series][0] for series in ids]),
        std_mw=np.array([lookup[series][1] for series in ids]),
    )


def month_start(*, month: str) -> date:
    """Return the first day of a `YYYY-MM` month."""
    return fold_first_day(month=month)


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


def training_cutoff_time(*, month: str) -> datetime:
    """Return the fold's training cutoff, naive UTC: 00:00 `TARGET_CUTOFF_DAYS` days before.

    Args:
        month: The fold's test month.

    Returns:
        The cutoff.
    """
    day = training_cutoff(month=month)
    return datetime.combine(day, datetime.min.time())


def select_rows(
    *, settings: RunSettings, frame: pl.DataFrame, step: Step, month: str, layout: Layout
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return a step's training rows (with `weight`) and its early-stopping rows.

    A row qualifies where its target, every layout column, and its date are usable: the target is
    known, the date is outside every lockdown and on or after the first ENS day, the hour ends at
    or before the fold's training cutoff (`TARGET_CUTOFF_DAYS` days before the first day), and the
    target day ends at least `step.embargo_days` before the fold's first day (and at most
    `step.window_days` before it). One week in `HELD_WEEK_PERIOD` is held out.

    Args:
        settings: The run settings.
        frame: The rows, with `target_mw` as of the fold's cutoff.
        step: The step.
        month: The fold's test month.
        layout: The step's layout.

    Returns:
        The training rows and the held-out rows, each with `weight` and `age_days`.
    """
    start = month_start(month=month)
    cutoff = training_cutoff_time(month=month)
    age = (pl.lit(start) - pl.col("local_date")).dt.total_days()
    lockdown = pl.lit(value=False)
    for first, last in settings.country.lockdowns:
        lockdown = lockdown | pl.col("local_date").is_between(first, last)
    usable = (
        pl.col("target_mw").is_not_null()
        & ~lockdown
        & (pl.col("local_date") >= settings.ens_first_day)
        & (age >= step.embargo_days)
        & (pl.col("time") + pl.duration(hours=1) <= cutoff)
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
        frame: The rows.
        month: The test month.

    Returns:
        The rows, with `weight` 1.
    """
    return frame.filter(pl.col("local_date").dt.strftime("%Y-%m") == month).with_columns(
        weight=pl.lit(1.0, dtype=pl.Float32)
    )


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


def expected_table(
    *, rows: pl.DataFrame, layout: Layout, standardiser: Standardiser, settings: RunSettings
) -> tuple[np.ndarray, datetime]:
    """Return the expected-input table: each series' standardised weather and date-time per hour.

    Args:
        rows: Every row the lags may point at (one per series and hour), with the layout's
            weather and date-time columns.
        layout: The layout.
        standardiser: The standardiser.
        settings: The run settings.

    Returns:
        A float16 array (series, hours, weather + date-time columns), NaN where an hour has no
        weather row, and the first hour of the table.

    Raises:
        TypeError: If the rows are empty.
        ValueError: If an input holds a NaN or an infinite value, or fewer than
            `MIN_EXPECTED_FINITE_SHARE` of the rows have every input finite.
    """
    assert_finite_or_null(frame=rows, columns=layout.expected)
    first, last = rows["time"].min(), rows["time"].max()
    if not isinstance(first, datetime) or not isinstance(last, datetime):
        msg = "the expected-input table has no rows"
        raise TypeError(msg)
    n_hours = int((last - first).total_seconds() // 3600) + 1
    index = series_index(settings=settings)
    table = np.full((len(index), n_hours, len(layout.expected)), np.nan, dtype=np.float32)
    position = ((rows["time"] - first).dt.total_hours()).to_numpy()
    series = rows["series_id"].replace_strict(index, return_dtype=pl.Int64).to_numpy()
    values = standardise(frame=rows, columns=layout.expected, standardiser=standardiser)
    complete = ~np.isnan(values).any(axis=1)
    if complete.mean() < MIN_EXPECTED_FINITE_SHARE:
        msg = (
            f"only {complete.mean():.1%} of the expected-input rows have every input finite; "
            f"at least {MIN_EXPECTED_FINITE_SHARE:.0%} are needed"
        )
        raise ValueError(msg)
    table[series[complete], position[complete]] = values[complete]
    return table.astype(np.float16), first


def lag_index(
    *,
    frame: pl.DataFrame,
    lag: str,
    table: np.ndarray,
    table_start: datetime,
    settings: RunSettings,
) -> np.ndarray:
    """Return each row's index of its lag's own hour in the expected table, -1 where it has none.

    Args:
        frame: Rows with `series_id` and `<lag>_lag_time`.
        lag: `day` or `week`.
        table: The expected-input table.
        table_start: The table's first hour.
        settings: The run settings.

    Returns:
        A float32 array of indices.
    """
    hours = (frame[f"{lag}_lag_time"] - table_start).dt.total_hours().fill_null(-1).to_numpy()
    series = (
        frame["series_id"]
        .replace_strict(series_index(settings=settings), return_dtype=pl.Int64)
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
    series = (
        rows["series_id"]
        .replace_strict(series_index(settings=settings), return_dtype=pl.Int64)
        .to_numpy()
    )
    mean, std = scale.mean_mw[series], scale.std_mw[series]
    features = standardise(frame=rows, columns=layout.features, standardiser=standardiser)
    imputed = int(np.isnan(features).any(axis=1).sum())
    features = np.nan_to_num(features, nan=0.0)
    block = np.zeros((rows.height, len(LAG_BLOCK)), dtype=np.float32)
    for offset, lag in ((0, "day"), (3, "week")):
        value = rows[f"{lag}_lag_mw"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        missing = np.isnan(value)
        block[:, offset] = np.where(missing, 0.0, (value - mean) / std)
        block[:, offset + 1] = missing.astype(np.float32)
        age_hours = (
            (rows["time"] - rows[f"{lag}_lag_time"]).dt.total_hours().fill_null(0).to_numpy()
        )
        block[:, offset + 2] = age_hours / (HOURS_PER_DAY * DAYS_PER_WEEK)
    block[:, 6] = lag_index(
        frame=rows, lag="day", table=table, table_start=table_start, settings=settings
    )
    block[:, 7] = lag_index(
        frame=rows, lag="week", table=table, table_start=table_start, settings=settings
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


def with_calendar(*, rows: pl.DataFrame, grid: pl.DataFrame) -> pl.DataFrame:
    """Join the date-time columns of the grid onto the rows, and derive the fallback flag.

    Args:
        rows: The rows table.
        grid: The output of `build_grid`.

    Returns:
        The rows with every `DATETIME_COLUMNS` entry and `FALLBACK_COLUMN`.
    """
    joined = rows.join(grid.drop("local_date", "local_hour"), on=["series_id", "time"], how="left")
    return joined.with_columns(
        **{FALLBACK_COLUMN: pl.col("week_lag_fallback").fill_null(value=False).cast(pl.Float64)}
    )


# ---------------------------------------------------------------------------------------------
# The build driver
# ---------------------------------------------------------------------------------------------


def build_vintage_table(*, settings: RunSettings, tables: Path, source: Path, out: Path) -> None:
    """Write `vintages.parquet`: INDO and every GSP group's settlement runs, with publish times.

    Args:
        settings: The run settings.
        tables: Experiment 793's tables folder.
        source: Experiment 793's data folder.
        out: The output tables folder.
    """
    del settings
    national = pl.read_parquet(tables / "national_hourly.parquet")
    agv = pl.read_parquet(
        source / INPUT_ARCHIVES["agv"],
        columns=[
            "time",
            "gsp_group",
            "settlement_run",
            "cdca_run_number",
            "import_export",
            "take_mwh",
            "flow_run_date",
        ],
    )
    vintages = pl.concat(
        [
            national_vintages(national=national),
            regional_vintages(agv=agv, publication_delay_days=AGV_PUBLICATION_DELAY_DAYS),
        ]
    ).sort("series_id", "time", "published_at")
    write_parquet(frame=vintages, path=out / "vintages.parquet")


def write_parquet(*, frame: pl.DataFrame, path: Path) -> None:
    """Write a parquet file through a temporary name, then rename it into place.

    Args:
        frame: The frame.
        path: The destination.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.partial")
    frame.write_parquet(temporary)
    temporary.replace(path)


def rewrite_with_lag_weather_init(*, paths: list[Path]) -> None:
    """Add the lag-weather provenance columns across all the year files, then rewrite each file.

    A lag in the previous year finds its row only when the year files are joined, so the columns
    are computed once on the whole table and not on each year alone.

    Args:
        paths: The year files of one origin, in order.
    """
    rows = pl.concat([pl.read_parquet(path) for path in paths])
    rows = add_lag_weather_init(rows=rows.drop(*LAG_WEATHER_COLUMNS, strict=False))
    for path in paths:
        year = int(path.stem)
        write_parquet(frame=rows.filter(pl.col("local_date").dt.year() == year), path=path)


def build_origin(
    *,
    settings: RunSettings,
    origin: GbOrigin,
    out: Path,
    first_day: date | None,
    last_day: date | None,
    sealed: bool,
) -> None:
    """Build the embedded tables and the rows of one origin, one year file at a time.

    Args:
        settings: The run settings.
        origin: The origin.
        out: The output tables folder.
        first_day: The first target day, or None for the first ENS day.
        last_day: The last target day, or None for the last day before the sealed months.
        sealed: Whether the sealed months may be built.
    """
    tables = input_tables(settings=settings)
    source = source_dir(settings=settings)
    first = max(first_day or settings.ens_first_day, settings.ens_first_day)
    last = last_day or (
        date.fromisoformat(f"{settings.country.sealed_from_month}-01") - timedelta(days=1)
    )
    if sealed and last_day is None:
        last = date(2100, 1, 1)
    per_day = (
        pl.read_parquet(tables / f"origins_{origin.name}.parquet")
        .filter(pl.col("local_date").is_between(first, last))
        .drop_nulls("ens_init_time")
    )
    vintages = pl.read_parquet(out / "vintages.parquet")
    issues = read_embedded_issues(path=source / INPUT_ARCHIVES["embedded"])
    write_parquet(frame=issues, path=out / "embedded_issues.parquet")
    wind = capacity_as_of(issues=issues, origins=per_day)
    embedded = embedded_forecasts_as_of(
        path=source / INPUT_ARCHIVES["embedded"],
        origin=origin,
        first_day=first - timedelta(days=DAY_LAG_SEARCH_DAYS),
        last_day=last,
    )
    write_parquet(frame=embedded, path=out / f"embedded_{origin.name}.parquet")
    national = pl.read_parquet(tables / "national_hourly.parquet").select(
        series_id=pl.lit(NATIONAL_SERIES_ID), time="time", target_mw="target"
    )
    regional = pl.read_parquet(tables / "regional_hourly.parquet").select(
        series_id="gsp_group", time="time", target_mw="sf_mw"
    )
    targets = pl.concat([national, regional]).drop_nulls("target_mw")
    built: list[Path] = []
    for year in sorted({day.year for day in per_day["local_date"].to_list()}):
        part = per_day.filter(pl.col("local_date").dt.year() == year)
        rows = build_origin_rows(
            settings=settings,
            origin=origin,
            tables=tables,
            per_day=part,
            vintages=vintages,
            wind=wind,
            embedded=embedded,
            targets=targets,
        )
        write_parquet(frame=rows, path=out / f"rows_{origin.name}" / f"{year}.parquet")
        print(f"Built {origin.name} {year}: {rows.height} rows.", flush=True)
        built.append(out / f"rows_{origin.name}" / f"{year}.parquet")
    rewrite_with_lag_weather_init(paths=built)


def main() -> None:
    """Build the vintage table, or the rows of one origin."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("command", choices=["vintages", "build"])
    parser.add_argument("--origin", default="09utc")
    parser.add_argument("--first-day", type=date.fromisoformat, default=None)
    parser.add_argument("--last-day", type=date.fromisoformat, default=None)
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    out = tables_dir(root=root)
    if args.command == "vintages":
        build_vintage_table(
            settings=settings,
            tables=input_tables(settings=settings),
            source=source_dir(settings=settings),
            out=out,
        )
        return
    build_origin(
        settings=settings,
        origin=settings.origin(name=args.origin),
        out=out,
        first_day=args.first_day,
        last_day=args.last_day,
        sealed=args.sealed,
    )


if __name__ == "__main__":
    main()
