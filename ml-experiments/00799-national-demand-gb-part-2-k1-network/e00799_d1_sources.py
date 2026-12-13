"""Experiment 799, stage D1: step 0's demand and capacity, read from NESO's raw historic files.

Step 0 trains from 2015-01-15, and experiment 793's `national_hourly.parquet` starts on 2016-03-01
and lacks hours where INDO is missing. Step 0 therefore reads the national demand (ND) and both
capacities from the raw files only: NESO's 2001-to-2015 file (`neso_historic_demand_2001_2015`) for
2015, and experiment 793's raw yearly files (`neso_historic_demand/_year_cache/<year>.parquet`)
from 2016-01-01 onwards. No hour is interpolated: a missing half-hour makes its hour missing, and a
missing hour is a missing-lag case.

- **ND** of an hour is the mean of its two half-hours, on the hour-start stamp of
  `national_hourly.parquet`. Its vintages carry `published_at` equal to the end of the hour, which
  is the declared exception of the plan: ND reaches the public about 21 days late and is read as
  stated in December 2026.
- **Capacity** of a day is the larger of the day's half-hourly embedded capacities as NESO's
  historic files state them today (the restated series) before the first issue of NESO's embedded
  archive, and the archive's capacity known at the start of the day from that first issue on.
  `capacity_series` scales the restated series to meet the archive on the first archive day when
  the step there exceeds `CAPACITY_STEP_LIMIT`.
"""

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo

import polars as pl
from e00799_settings import NATIONAL_SERIES_ID
from e00799_world import LONDON, settlement_period_start

HISTORIC_2001_2015: Final[str] = (
    "inputs/neso_historic_demand_2001_2015/neso_historic_demand_2001_2015.parquet"
)
"""NESO's 2001-to-2015 yearly files in one table, relative to experiment 793's data folder."""
YEAR_CACHE: Final[str] = "inputs/neso_historic_demand/_year_cache"
"""Experiment 793's raw yearly files from 2016, one `<year>.parquet` each."""
LAST_YEAR_OF_FIRST_FILE: Final[int] = 2015
"""The last year the 2001-to-2015 file covers; later years come from the yearly files."""
ND_RUN: Final[str] = "ND"
"""The `settlement_run` of the national demand vintages."""
CAPACITY_STEP_LIMIT: Final[float] = 0.05
"""The step between the restated and the archive's capacity, as a share, above which the restated
series is scaled."""
DATE_FORMATS: Final[tuple[str, ...]] = ("%d-%b-%y", "%d-%b-%Y", "%Y-%m-%d", "%d/%m/%y", "%d/%m/%Y")
"""The date formats of NESO's yearly files, two-digit years first (a four-digit year read by `%y`
gives null, and a two-digit year read by `%Y` gives year 23)."""
EARLIEST_YEAR: Final[int] = 2001


def parse_dates(*, column: str) -> pl.Expr:
    """Parse a text date column written in any of the formats of NESO's yearly files.

    Args:
        column: The column.

    Returns:
        A `Date` expression, null where no format matched.
    """
    text = pl.col(column).str.strip_chars().str.to_titlecase()
    return pl.coalesce([text.str.to_date(format=fmt, strict=False) for fmt in DATE_FORMATS])


def local_midnight(*, day: date) -> datetime:
    """Return the start of a London local day as naive UTC."""
    local = datetime(day.year, day.month, day.day, tzinfo=ZoneInfo(LONDON))
    return local.astimezone(UTC).replace(tzinfo=None)


def read_yearly_file(*, path: Path) -> pl.DataFrame:
    """Read one raw yearly file (all columns text) as typed half-hours.

    Args:
        path: `_year_cache/<year>.parquet`.

    Returns:
        Columns `settlement_date`, `time` (the half-hour's naive UTC start), `nd_mw`,
        `wind_capacity_mw`, and `solar_capacity_mw`.

    Raises:
        ValueError: If a date does not parse, or parses before 2001.
    """
    raw = pl.read_parquet(
        path,
        columns=[
            "SETTLEMENT_DATE",
            "SETTLEMENT_PERIOD",
            "ND",
            "EMBEDDED_WIND_CAPACITY",
            "EMBEDDED_SOLAR_CAPACITY",
        ],
    ).with_columns(settlement_date=parse_dates(column="SETTLEMENT_DATE"))
    if raw["settlement_date"].null_count():
        bad = raw.filter(pl.col("settlement_date").is_null())["SETTLEMENT_DATE"].head(3).to_list()
        msg = f"{path}: {raw['settlement_date'].null_count()} unparsed dates, e.g. {bad}"
        raise ValueError(msg)
    if raw.select((pl.col("settlement_date").dt.year() < EARLIEST_YEAR).any()).item():
        msg = f"{path}: a date parses before {EARLIEST_YEAR}; a format was misread"
        raise ValueError(msg)
    return raw.select(
        "settlement_date",
        time=settlement_period_start(
            settlement_date=pl.col("settlement_date"),
            settlement_period=pl.col("SETTLEMENT_PERIOD").cast(pl.Int64),
        ),
        nd_mw=pl.col("ND").cast(pl.Float64, strict=False),
        wind_capacity_mw=pl.col("EMBEDDED_WIND_CAPACITY").cast(pl.Float64, strict=False),
        solar_capacity_mw=pl.col("EMBEDDED_SOLAR_CAPACITY").cast(pl.Float64, strict=False),
    )


def read_first_file(*, path: Path, first_day: date) -> pl.DataFrame:
    """Read NESO's 2001-to-2015 file as typed half-hours from `first_day` on.

    Args:
        path: The file.
        first_day: The first settlement date to keep.

    Returns:
        The columns of `read_yearly_file`.
    """
    return (
        pl.read_parquet(path)
        .filter(pl.col("settlement_date") >= first_day)
        .select(
            "settlement_date",
            time=settlement_period_start(
                settlement_date=pl.col("settlement_date"),
                settlement_period=pl.col("settlement_period").cast(pl.Int64),
            ),
            nd_mw=pl.col("nd").cast(pl.Float64),
            wind_capacity_mw=pl.col("embedded_wind_capacity").cast(pl.Float64),
            solar_capacity_mw=pl.col("embedded_solar_capacity").cast(pl.Float64),
        )
    )


def read_half_hours(*, source: Path, first_day: date, last_day: date) -> pl.DataFrame:
    """Read the raw half-hours of every day from `first_day` to `last_day`, from raw files only.

    Args:
        source: Experiment 793's data folder.
        first_day: The first settlement date.
        last_day: The last settlement date, inclusive.

    Returns:
        The columns of `read_yearly_file`, sorted by time.

    Raises:
        ValueError: If a half-hour appears twice, which means two files overlap.
    """
    pieces = []
    if first_day.year <= LAST_YEAR_OF_FIRST_FILE:
        pieces.append(read_first_file(path=source / HISTORIC_2001_2015, first_day=first_day))
    pieces.extend(
        read_yearly_file(path=source / YEAR_CACHE / f"{year}.parquet")
        for year in range(max(first_day.year, LAST_YEAR_OF_FIRST_FILE + 1), last_day.year + 1)
    )
    frame = (
        pl.concat(pieces)
        .filter(pl.col("settlement_date").is_between(first_day, last_day))
        .sort("time")
    )
    if frame["time"].is_duplicated().any():
        msg = f"{int(frame['time'].is_duplicated().sum())} half-hours appear in two raw files"
        raise ValueError(msg)
    return frame


def hourly_nd(*, half_hours: pl.DataFrame) -> pl.DataFrame:
    """Average the half-hours to hours; an hour needs both of its half-hours.

    Args:
        half_hours: The output of `read_half_hours`.

    Returns:
        Columns `time` (the hour's naive UTC start) and `nd_mw`.
    """
    return (
        half_hours.filter(pl.col("nd_mw").is_not_null() & pl.col("nd_mw").is_not_nan())
        .with_columns(hour=pl.col("time").dt.truncate("1h"))
        .group_by("hour")
        .agg(nd_mw=pl.col("nd_mw").mean(), half_hours=pl.len())
        .filter(pl.col("half_hours") == 2)
        .select(time="hour", nd_mw="nd_mw")
        .sort("time")
    )


def missing_hours(*, hourly: pl.DataFrame, first: datetime, last: datetime) -> list[datetime]:
    """Return the UTC hours from `first` to `last` that the hourly series lacks.

    Args:
        hourly: The output of `hourly_nd`.
        first: The first hour.
        last: The last hour, inclusive.

    Returns:
        The missing hours, in order.
    """
    expected = pl.datetime_range(first, last, interval="1h", eager=True).cast(pl.Datetime("us"))
    present = set(hourly["time"].to_list())
    return [hour for hour in expected.to_list() if hour not in present]


def nd_vintages(*, hourly: pl.DataFrame) -> pl.DataFrame:
    """Return ND as vintages of the national series: one publication per hour, at the hour's end.

    Args:
        hourly: The output of `hourly_nd`.

    Returns:
        The `e00799_world.VINTAGE_COLUMNS` frame of the national series.
    """
    return hourly.select(
        series_id=pl.lit(NATIONAL_SERIES_ID),
        time="time",
        published_at=pl.col("time") + pl.duration(hours=1),
        cdca_run_number=pl.lit(0, dtype=pl.Int16),
        settlement_run=pl.lit(ND_RUN),
        value_mw="nd_mw",
    )


def restated_capacity(*, half_hours: pl.DataFrame) -> pl.DataFrame:
    """Return each day's larger embedded capacity as NESO's historic files state it today.

    Args:
        half_hours: The output of `read_half_hours`.

    Returns:
        Columns `local_date`, `solar_capacity_mw`, and `wind_capacity_mw`.
    """
    return (
        half_hours.group_by("settlement_date")
        .agg(pl.col("solar_capacity_mw").max(), pl.col("wind_capacity_mw").max())
        .rename({"settlement_date": "local_date"})
        .sort("local_date")
    )


def archive_capacity_as_known(*, issues: pl.DataFrame, days: list[date]) -> pl.DataFrame:
    """Return the newest archive issue's capacities at the start of each local day.

    Args:
        issues: `embedded_issues.parquet`: `issue_time`, `solar_capacity_mw`, `wind_capacity_mw`.
        days: The local dates.

    Returns:
        Columns `local_date`, `solar_capacity_mw`, and `wind_capacity_mw`, null for a day before
        the archive's first issue.
    """
    wanted = pl.DataFrame(
        {"local_date": days, "decision_time": [local_midnight(day=day) for day in days]},
        schema={"local_date": pl.Date, "decision_time": pl.Datetime("us")},
    ).sort("decision_time")
    return (
        wanted.join_asof(
            issues.select("issue_time", "solar_capacity_mw", "wind_capacity_mw").sort("issue_time"),
            left_on="decision_time",
            right_on="issue_time",
            strategy="backward",
        )
        .select("local_date", "solar_capacity_mw", "wind_capacity_mw")
        .sort("local_date")
    )


def overlap_comparison(*, joined: pl.DataFrame, first_archive_day: date) -> dict[str, Any]:
    """Compare the restated capacity with the archive's as-known value on every overlap day.

    The overlap is every day from the first archive day to the last day of `joined` whose archive
    value exists. The comparison is printed by month and returned with every day.

    Args:
        joined: `restated_capacity` joined to `archive_capacity_as_known` on `local_date`, with the
            archive's columns suffixed `_archive`.
        first_archive_day: The first local day with an archive value.

    Returns:
        The days compared, for each of solar and wind the mean absolute difference and the largest
        absolute difference in MW with its date, and every day's restated and archive values.
    """
    days = (
        joined.filter(
            (pl.col("local_date") >= first_archive_day)
            & pl.col("solar_capacity_mw_archive").is_not_null()
            & pl.col("wind_capacity_mw_archive").is_not_null()
        )
        .select(
            "local_date",
            *[
                pl.col(f"{kind}_capacity_mw{suffix}").alias(f"{kind}_{name}_mw")
                for kind in ("solar", "wind")
                for suffix, name in (("", "restated"), ("_archive", "archive"))
            ],
        )
        .sort("local_date")
    )
    summary: dict[str, Any] = {"days": days.height}
    for kind in ("solar", "wind"):
        gap = (pl.col(f"{kind}_archive_mw") - pl.col(f"{kind}_restated_mw")).alias("gap")
        worst = days.with_columns(gap).sort(pl.col("gap").abs(), descending=True).row(0, named=True)
        summary[kind] = {
            "mean_abs_difference_mw": days.select(gap.abs().mean()).item(),
            "largest_abs_difference_mw": abs(worst["gap"]),
            "largest_on": str(worst["local_date"]),
        }
    monthly = (
        days.group_by(pl.col("local_date").dt.strftime("%Y-%m").alias("month"))
        .agg(pl.exclude("local_date").mean())
        .sort("month")
    )
    for row in monthly.iter_rows(named=True):
        print(
            f"capacity overlap {row['month']}: solar restated {row['solar_restated_mw']:.0f} MW, "
            f"archive {row['solar_archive_mw']:.0f} MW; wind restated "
            f"{row['wind_restated_mw']:.0f} MW, archive {row['wind_archive_mw']:.0f} MW",
            flush=True,
        )
    summary["every_day"] = [
        {**row, "local_date": str(row["local_date"])} for row in days.iter_rows(named=True)
    ]
    return summary


def capacity_series(
    *, restated: pl.DataFrame, issues: pl.DataFrame
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Return the daily capacity of step 0 in GW: restated before the archive, as known after.

    The archive starts on the first local day whose start is at or after the first issue with a
    capacity. For each of solar and wind, the step on that day is the archive's value over the
    restated value, minus one. A step above `CAPACITY_STEP_LIMIT` in size scales every restated
    value before that day by the archive's value over the restated value of that day.

    Args:
        restated: The output of `restated_capacity`, for every day of step 0.
        issues: `embedded_issues.parquet`.

    Returns:
        Columns `local_date`, `solar_capacity_gw`, `wind_capacity_gw`, and `capacity_source`
        (`restated` or `archive`), and a report of the first archive day, each step, and each
        scale factor.

    Raises:
        ValueError: If the archive has no issue that starts a day inside `restated`.
    """
    days = restated["local_date"].to_list()
    known = archive_capacity_as_known(issues=issues, days=days)
    from_archive = known.filter(
        pl.col("solar_capacity_mw").is_not_null() & pl.col("wind_capacity_mw").is_not_null()
    )
    if from_archive.is_empty():
        msg = "the embedded archive has no issue at the start of any day of step 0"
        raise ValueError(msg)
    first_archive_day = from_archive["local_date"].min()
    if not isinstance(first_archive_day, date):
        msg = "no first archive day"
        raise TypeError(msg)
    joined = restated.join(known, on="local_date", suffix="_archive")
    first = joined.filter(pl.col("local_date") == first_archive_day).row(0, named=True)
    report: dict[str, Any] = {"first_archive_day": str(first_archive_day)}
    exprs = {}
    for kind in ("solar", "wind"):
        old = first[f"{kind}_capacity_mw"]
        new = first[f"{kind}_capacity_mw_archive"]
        step = new / old - 1.0 if old else float("nan")
        scale = new / old if old and abs(step) > CAPACITY_STEP_LIMIT else 1.0
        report[kind] = {
            "restated_mw": old,
            "archive_mw": new,
            "step": step,
            "scale_applied": scale,
        }
        exprs[f"{kind}_capacity_gw"] = (
            pl.when(pl.col("local_date") >= first_archive_day)
            .then(pl.col(f"{kind}_capacity_mw_archive"))
            .otherwise(pl.col(f"{kind}_capacity_mw") * scale)
            / 1000.0
        )
    report["overlap"] = overlap_comparison(joined=joined, first_archive_day=first_archive_day)
    series = joined.with_columns(**exprs).select(
        "local_date",
        "solar_capacity_gw",
        "wind_capacity_gw",
        capacity_source=pl.when(pl.col("local_date") >= first_archive_day)
        .then(pl.lit("archive"))
        .otherwise(pl.lit("restated")),
    )
    return series, report
