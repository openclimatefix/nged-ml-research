"""Experiment 793: read the British inputs into tidy frames, with no look-ahead decisions.

Every reader returns timezone-naive UTC `Datetime("us")` columns. A half-hour is labelled by its
start, and `hourly_mean` labels an hour by its start too. The look-ahead decisions (which issue or
which settlement run a forecaster at an origin could have read) live in the `*_as_of` and
`agv_vintage` functions, which take the decision time as an argument and are tested in
`test_e00793_rules.py`.

Elexon's Aggregated GSP Group Take (AGV) is signed here: a group's net take is its import minus its
export, so a group that exports more than it imports has a negative take. `net_mw` is twice the
half-hour's net take in MWh.
"""

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, Literal

import polars as pl

NationType = Literal["england-and-wales"]
"""The bank-holiday calendars this experiment reads; the national day types use England and
Wales's."""

LONDON: Final[str] = "Europe/London"
HALF_HOUR: Final[timedelta] = timedelta(minutes=30)
UTC_US: Final[pl.Datetime] = pl.Datetime("us")
FIRST_ARCHIVE_YEAR: Final[int] = 2019
"""The first year of NESO's embedded forecast archive; capacity before its first issue comes from
NESO's historic demand data (a declared exception to the look-ahead rules)."""

SPECIAL_BANK_HOLIDAYS: Final[dict[date, date | None]] = {
    date(2002, 6, 3): None,
    date(2002, 6, 4): date(2002, 5, 27),
    date(2011, 4, 29): None,
    date(2012, 6, 4): date(2012, 5, 28),
    date(2012, 6, 5): None,
    date(2020, 5, 8): date(2020, 5, 4),
    date(2022, 6, 2): date(2022, 5, 30),
    date(2022, 6, 3): None,
    date(2022, 9, 19): None,
    date(2023, 5, 8): None,
}
"""Bank holidays of England and Wales set by proclamation, mapped to the rule-based holiday each
replaced (None where the day was an extra holiday)."""


# ---------------------------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------------------------


def easter_sunday(*, year: int) -> date:
    """Return Western Easter Sunday by the anonymous Gregorian algorithm.

    Args:
        year: The year.

    Returns:
        Easter Sunday.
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


def _first_monday(*, year: int, month: int) -> date:
    """Return the first Monday of a month."""
    first = date(year, month, 1)
    return first + timedelta(days=(7 - first.weekday()) % 7)


def _last_monday(*, year: int, month: int) -> date:
    """Return the last Monday of a month."""
    following = date(year + month // 12, month % 12 + 1, 1)
    last = following - timedelta(days=1)
    return last - timedelta(days=last.weekday())


def _new_year(*, year: int) -> date:
    """Return New Year's Day, or the Monday after it when it falls at a weekend."""
    day = date(year, 1, 1)
    return day + timedelta(days=(7 - day.weekday()) % 7) if day.weekday() >= 5 else day


def _christmas_pair(*, year: int) -> tuple[date, date]:
    """Return Christmas Day and Boxing Day as holidays, moved off a weekend in the usual way."""
    christmas = date(year, 12, 25)
    if christmas.weekday() == 5:
        return date(year, 12, 27), date(year, 12, 28)
    if christmas.weekday() == 6:
        return date(year, 12, 27), date(year, 12, 26)
    boxing = date(year, 12, 26)
    return christmas, boxing if boxing.weekday() < 5 else date(year, 12, 28)


def bank_holidays_by_rule(*, years: range) -> set[date]:
    """Return the bank holidays of England and Wales, by rule plus the proclaimed changes.

    Args:
        years: The calendar years.

    Returns:
        Every bank holiday in those years.
    """
    holidays: set[date] = set()
    for year in years:
        easter = easter_sunday(year=year)
        holidays |= {
            _new_year(year=year),
            easter - timedelta(days=2),
            easter + timedelta(days=1),
            _first_monday(year=year, month=5),
            _last_monday(year=year, month=5),
            _last_monday(year=year, month=8),
            *_christmas_pair(year=year),
        }
    for special, replaced in SPECIAL_BANK_HOLIDAYS.items():
        if special.year in years:
            holidays.add(special)
            if replaced is not None:
                holidays.discard(replaced)
    return holidays


def bank_holidays(*, path: Path, nation: NationType) -> set[date]:
    """Return the bank holidays from 2001 to 2030, checked against GOV.UK's file where it exists.

    Args:
        path: GOV.UK's `bank-holidays.json`.
        nation: The calendar.

    Returns:
        The bank holidays.

    Raises:
        ValueError: If the rules and GOV.UK's file disagree in a year the file covers.
    """
    holidays = bank_holidays_by_rule(years=range(2001, 2031))
    if path.exists():
        events = json.loads(path.read_text())[nation]["events"]
        published = {date.fromisoformat(event["date"]) for event in events}
        years = {day.year for day in published}
        ruled = {day for day in holidays if day.year in years}
        if ruled != published:
            msg = (
                f"the bank-holiday rules and GOV.UK disagree: only in the rules "
                f"{sorted(ruled - published)}, only in GOV.UK {sorted(published - ruled)}"
            )
            raise ValueError(msg)
    return holidays


# ---------------------------------------------------------------------------------------------
# Half-hours and hours
# ---------------------------------------------------------------------------------------------


def naive_utc(*, column: str) -> pl.Expr:
    """Return a timezone-aware column as naive UTC microseconds; a naive column is unchanged."""
    return pl.col(column).dt.convert_time_zone("UTC").dt.replace_time_zone(None).cast(UTC_US)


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
        settlement_date.cast(UTC_US)
        .dt.replace_time_zone(LONDON)
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
    )
    return midnight + pl.duration(minutes=30 * (settlement_period.cast(pl.Int64) - 1))


def hourly_mean(*, frame: pl.DataFrame, value: str, by: tuple[str, ...] = ()) -> pl.DataFrame:
    """Average half-hours to hours, keeping only hours whose two half-hours both have a value.

    Args:
        frame: Columns `time` (half-hour start), `value`, and the `by` columns.
        value: The value column.
        by: Further keys.

    Returns:
        Columns `by`, `time` (hour start), and `value`.
    """
    return (
        frame.filter(pl.col(value).is_not_null() & pl.col(value).is_not_nan())
        .with_columns(hour=pl.col("time").dt.truncate("1h"))
        .group_by(*by, "hour")
        .agg(pl.col(value).mean(), pl.len().alias("half_hours"))
        .filter(pl.col("half_hours") == 2)
        .select(*by, time="hour", **{value: value})
        .sort(*by, "time")
    )


# ---------------------------------------------------------------------------------------------
# Elexon
# ---------------------------------------------------------------------------------------------


def read_indo(*, path: Path) -> pl.DataFrame:
    """Read Elexon's initial national demand outturn, one row per half-hour.

    Args:
        path: The parquet written by `e00793_fetch.py elexon`.

    Returns:
        Columns `time`, `publish_time`, and `indo_mw`.

    Raises:
        ValueError: If a half-hour appears twice.
    """
    frame = (
        pl.read_parquet(path, columns=["time", "publish_time", "indo_mw"])
        .with_columns(time=naive_utc(column="time"), publish_time=naive_utc(column="publish_time"))
        .sort("time")
    )
    if frame["time"].is_duplicated().any():
        msg = f"{path}: {int(frame['time'].is_duplicated().sum())} duplicated INDO half-hours"
        raise ValueError(msg)
    return frame


def read_ndf(*, path: Path) -> pl.DataFrame:
    """Read every issue of NESO's National Demand Forecast at the national boundary.

    Args:
        path: The parquet written by `e00793_fetch.py elexon`.

    Returns:
        Columns `publish_time`, `time`, and `demand_mw`, sorted by both times.
    """
    return (
        pl.read_parquet(path, columns=["publish_time", "time", "boundary", "demand_mw"])
        .filter(pl.col("boundary") == "N")
        .select(
            publish_time=naive_utc(column="publish_time"),
            time=naive_utc(column="time"),
            demand_mw="demand_mw",
        )
        .unique(subset=["publish_time", "time"], keep="last", maintain_order=True)
        .sort("publish_time", "time")
    )


def ndf_as_of(*, ndf: pl.DataFrame, decision_times: pl.DataFrame) -> pl.DataFrame:
    """Return, for each target half-hour, the newest NDF issue published by the decision time.

    NESO issues the National Demand Forecast many times a day, and each issue covers a
    different stretch of half-hours: the 08:45 local issue covers 05:00 on day D to 05:00 on day
    D+1, while a rolling issue published later covers only the next few hours. The newest issue
    alone therefore never covers a whole target day. The rule here is per half-hour: among the
    issues published at or before the decision time that contain the half-hour, keep the newest.

    Args:
        ndf: The output of `read_ndf`.
        decision_times: Columns `local_date` and `decision_time`, one row per target day.

    Returns:
        Columns `local_date`, `time`, `demand_mw`, and `publish_time`, one row per half-hour of
        each target local date that some issue published by the decision time covers.
    """
    return (
        ndf.with_columns(local_date=local_date_of(time=pl.col("time")))
        .join(decision_times, on="local_date", how="inner")
        .filter(pl.col("publish_time") <= pl.col("decision_time"))
        .sort("publish_time")
        .group_by("local_date", "time")
        .agg(pl.col("demand_mw").last(), pl.col("publish_time").last())
        .select("local_date", "time", "demand_mw", "publish_time")
        .sort("local_date", "time")
    )


AGV_KEYS: Final[tuple[str, ...]] = ("gsp_group", "time", "settlement_run", "cdca_run_number")


def signed_agv(*, raw: pl.DataFrame) -> pl.DataFrame:
    """Net each AGV half-hour's import and export into one signed take.

    Args:
        raw: Typed AGV rows: `gsp_group`, `time`, `settlement_date`, `settlement_period`,
            `settlement_run`, `cdca_run_number`, `import_export` (`I` or `E`), `take_mwh` (never
            negative), `estimate_indicator`, and `flow_run_date`.

    Returns:
        One row per group, half-hour, and run: the keys, `settlement_date`, `flow_run_date`,
        `import_mwh`, `export_mwh`, `net_mwh` (import minus export), and `net_mw` (twice
        `net_mwh`).

    Raises:
        ValueError: If a take is negative, an indicator is neither `I` nor `E`, or a key repeats.
    """
    if (raw["take_mwh"] < 0).any():
        msg = "an AGV take is negative; the import/export indicator carries the sign"
        raise ValueError(msg)
    unknown = set(raw["import_export"].unique().to_list()) - {"I", "E"}
    if unknown:
        msg = f"unknown AGV import/export indicators {sorted(unknown)}"
        raise ValueError(msg)
    keys = [*AGV_KEYS, "settlement_date", "flow_run_date"]
    if raw.select([*AGV_KEYS, "import_export"]).is_duplicated().any():
        msg = "an AGV group, half-hour, run, and indicator appear twice"
        raise ValueError(msg)
    netted = raw.group_by(keys).agg(
        import_mwh=pl.col("take_mwh").filter(pl.col("import_export") == "I").sum(),
        export_mwh=pl.col("take_mwh").filter(pl.col("import_export") == "E").sum(),
    )
    return netted.with_columns(net_mwh=pl.col("import_mwh") - pl.col("export_mwh")).with_columns(
        net_mw=2.0 * pl.col("net_mwh")
    )


def read_agv(*, path: Path, publication_delay_days: int) -> pl.DataFrame:
    """Read every AGV settlement run, signed, with the time each run was published.

    Args:
        path: The parquet of every run written by `e00793_fetch.py agv`.
        publication_delay_days: A run is published at 00:00 UTC this many days after its
            `flow_run_date`.

    Returns:
        The output of `signed_agv` with `published_at`.
    """
    raw = pl.read_parquet(path)
    return signed_agv(raw=raw).with_columns(
        published_at=(pl.col("flow_run_date") + pl.duration(days=publication_delay_days)).cast(
            UTC_US
        )
    )


def agv_vintage(*, agv: pl.DataFrame, decision_time: datetime) -> pl.DataFrame:
    """Return each group's half-hours as a forecaster at `decision_time` would have read them.

    For each group and half-hour, the newest run published at or before the decision time: the
    latest `published_at`, then the highest `cdca_run_number`.

    Args:
        agv: The output of `read_agv`.
        decision_time: The decision time, naive UTC.

    Returns:
        One row per group and half-hour that some run had published by then.
    """
    return (
        agv.filter(pl.col("published_at") <= decision_time)
        .sort("published_at", "cdca_run_number")
        .group_by("gsp_group", "time")
        .last()
        .sort("gsp_group", "time")
    )


def agv_run(*, agv: pl.DataFrame, run: str) -> pl.DataFrame:
    """Return one settlement run's half-hours, the latest run number where a run was repeated.

    Args:
        agv: The output of `read_agv`.
        run: The settlement run, such as `SF`.

    Returns:
        One row per group and half-hour.
    """
    return (
        agv.filter(pl.col("settlement_run") == run)
        .sort("cdca_run_number")
        .group_by("gsp_group", "time")
        .last()
        .sort("gsp_group", "time")
    )


# ---------------------------------------------------------------------------------------------
# NESO
# ---------------------------------------------------------------------------------------------

_DATE_FORMATS: Final[tuple[str, ...]] = (
    "%Y-%m-%d",
    "%d-%b-%y",
    "%d-%b-%Y",
    "%d/%m/%y",
    "%d/%m/%Y",
    "%Y-%m-%dT%H:%M:%S",
)
"""The date formats NESO's yearly files use, two-digit years before four-digit years.

A non-strict `%Y` reads the two-digit year of "29-Oct-23" as year 23, while `%y` returns null
on a four-digit year, so each two-digit format has to be tried first.
"""

EARLIEST_NESO_YEAR: Final[int] = 2001
"""The earliest year a NESO date may parse to; an earlier year means a format was misread."""


def latest_neso_year() -> int:
    """Return the latest year a NESO date may parse to: the year after the current year.

    A later year means a format was misread (a day read as a year, for example).
    """
    return datetime.now(tz=UTC).year + 1


def check_years(*, frame: pl.DataFrame, parsed: str, raw: str) -> None:
    """Refuse a parsed date or time whose year falls outside the plausible NESO years.

    Args:
        frame: The frame holding both columns.
        parsed: The parsed `Date` or `Datetime` column.
        raw: The text column it was parsed from, quoted in the error.

    Raises:
        ValueError: If a year is before `EARLIEST_NESO_YEAR` or after `latest_neso_year()`.
    """
    latest = latest_neso_year()
    year = pl.col(parsed).dt.year()
    early = frame.filter(year < EARLIEST_NESO_YEAR)
    if early.height:
        bad = early[raw].head(5).to_list()
        msg = f"{early.height} {raw} values parse before {EARLIEST_NESO_YEAR}, e.g. {bad}"
        raise ValueError(msg)
    late = frame.filter(year > latest)
    if late.height:
        bad = late[raw].head(5).to_list()
        msg = f"{late.height} {raw} values parse after {latest}, e.g. {bad}"
        raise ValueError(msg)


def parse_dates(*, column: str) -> pl.Expr:
    """Parse a date column written in any of the formats NESO's yearly files use.

    Args:
        column: The column.

    Returns:
        A `Date` expression, null where no format matched.
    """
    text = pl.col(column).str.strip_chars().str.to_titlecase()
    return pl.coalesce(
        [text.str.to_date(format=fmt, strict=False) for fmt in _DATE_FORMATS[:-1]]
        + [text.str.to_datetime(format=_DATE_FORMATS[-1], strict=False).dt.date()]
    )


def read_historic_demand(*, path: Path) -> pl.DataFrame:
    """Read NESO's historic demand data: settlement national demand and embedded capacities.

    Args:
        path: The parquet of every yearly file written by `e00793_fetch.py neso`.

    Returns:
        Columns `time`, `nd_mw`, `tsd_mw`, `embedded_solar_mw`, and `embedded_solar_capacity_mw`.

    Raises:
        ValueError: If a date fails to parse, parses outside the plausible years (`check_years`),
            or a half-hour repeats.
    """
    raw = pl.read_parquet(path)
    frame = raw.with_columns(local_date=parse_dates(column="SETTLEMENT_DATE"))
    if frame["local_date"].null_count():
        bad = frame.filter(pl.col("local_date").is_null())["SETTLEMENT_DATE"].head(5).to_list()
        msg = f"{frame['local_date'].null_count()} unparsed SETTLEMENT_DATE values, e.g. {bad}"
        raise ValueError(msg)
    check_years(frame=frame, parsed="local_date", raw="SETTLEMENT_DATE")
    frame = frame.select(
        time=settlement_period_start(
            settlement_date=pl.col("local_date"),
            settlement_period=pl.col("SETTLEMENT_PERIOD").cast(pl.Int64),
        ),
        nd_mw=pl.col("ND").cast(pl.Float64),
        tsd_mw=pl.col("TSD").cast(pl.Float64),
        embedded_solar_mw=pl.col("EMBEDDED_SOLAR_GENERATION").cast(pl.Float64),
        embedded_solar_capacity_mw=pl.col("EMBEDDED_SOLAR_CAPACITY").cast(pl.Float64),
    ).sort("time")
    if frame["time"].is_duplicated().any():
        msg = f"{int(frame['time'].is_duplicated().sum())} repeated half-hours in historic demand"
        raise ValueError(msg)
    return frame


CLOCK_TOLERANCE: Final[timedelta] = timedelta(minutes=15)

ARCHIVE_CHANGE_FROM: Final[datetime] = datetime(2026, 6, 1, tzinfo=UTC).replace(tzinfo=None)
"""The UTC start of the sealed block, from which the embedded archive's clock is not checked.

In mid-June 2026 NESO changed the embedded forecast archive. Issues moved from about 12 minutes
past the hour to about 55 minutes past, each issue carries about 646 half-hours instead of 624, and
the gap from an issue (read as London local time) to the end of its first half-hour became 95
minutes from June to October 2026 and 30 minutes from November 2026, against a steady 17 minutes
from 2019 to May 2026. The development window's decision times end on 31 May 2026, so its issues
all precede the change; the sealed block's convention needs a check of its own.
"""


def check_issue_clock(*, issues: pl.DataFrame) -> timedelta:
    """Check that converting `Forecast_Datetime` from London local time to UTC is right.

    NESO writes `Forecast_Datetime` in London local time but `DATE_GMT` and `TIME_GMT` (each
    half-hour's end) in UTC. In a sample of 2025, the 12:12 issue's first half-hour ended at 11:30
    UTC in July and at 12:30 UTC in January, and 30 March 2025 had no 01:12 issue. Once the issue
    times are converted to UTC, the gap from an issue to the end of its first half-hour must be
    the same in summer time and in winter; if NESO's convention changed, the two gaps differ by an
    hour. The check runs per calendar year, so a minority of years written in another convention
    still fails it. A year with issues in only one season is skipped.

    Args:
        issues: Columns `issue_time` (UTC), `summer_time` (of the issue), and `first_end` (the end
            of the issue's first half-hour, UTC), one row per issue.

    Returns:
        The median gap over every issue.

    Raises:
        ValueError: If, in any year, the median gaps of summer-time and winter issues differ by
            more than `CLOCK_TOLERANCE`, or no year has issues in both seasons.
    """
    gaps = issues.with_columns(
        gap_minutes=(pl.col("first_end") - pl.col("issue_time")).dt.total_seconds() / 60.0
    )
    by_year = (
        gaps.group_by(year=pl.col("issue_time").dt.year())
        .agg(
            summer=pl.col("gap_minutes").filter(pl.col("summer_time")).median(),
            winter=pl.col("gap_minutes").filter(~pl.col("summer_time")).median(),
        )
        .drop_nulls()
        .sort("year")
    )
    if by_year.is_empty():
        msg = "the embedded archive needs issues in both summer time and winter to check its clock"
        raise ValueError(msg)
    tolerance = CLOCK_TOLERANCE.total_seconds() / 60.0
    failed = by_year.filter((pl.col("summer") - pl.col("winter")).abs() > tolerance)
    if not failed.is_empty():
        msg = (
            "Forecast_Datetime does not read as London local time in every year; median gap to "
            f"the first half-hour, minutes, per year and season: {failed.rows()}"
        )
        raise ValueError(msg)
    return timedelta(minutes=gaps.select(pl.col("gap_minutes").median()).item())


def london_time(*, local: pl.Expr) -> pl.Expr:
    """Attach `Europe/London` to naive local times, including the two clock-change days.

    On the October clock-change day the repeated hour is read as its later instance. On the March
    clock-change day an hour from 01:00 to 01:59 does not exist on London's clock; a time in that
    hour is read as one hour later (01:12 becomes 02:12 BST, which is 01:12 UTC).

    Args:
        local: Naive London local times.

    Returns:
        The times with the `Europe/London` zone attached.
    """
    return pl.coalesce(
        local.dt.replace_time_zone(LONDON, ambiguous="latest", non_existent="null"),
        (local + pl.duration(hours=1)).dt.replace_time_zone(
            LONDON, ambiguous="latest", non_existent="null"
        ),
    )


def read_embedded_capacity(*, path: Path) -> pl.DataFrame:
    """Read the embedded solar capacity that each issue of NESO's embedded forecast states.

    Before `ARCHIVE_CHANGE_FROM`, `Forecast_Datetime` is London local time (`check_issue_clock`)
    and is converted to UTC here. On the October clock-change day the repeated hour is read as its
    later, summer-time-free instance, so an ambiguous issue counts as published at the later of its
    two possible times. A time in the hour that the March clock change skips is read as one hour
    later (`london_time`).

    From `ARCHIVE_CHANGE_FROM` onward the clock check does not run, and an issue's time is the
    later of two readings of `Forecast_Datetime`: London local time converted to UTC, and the text
    read as UTC. Whichever convention NESO uses, that issue time is never earlier than the true
    one, so no forecaster reads an issue before its publication.

    Args:
        path: The parquet of the archive written by `e00793_fetch.py neso`.

    Returns:
        Columns `issue_time` (the issue's `Forecast_Datetime`, converted to naive UTC) and
        `embedded_solar_capacity_mw` (the largest capacity the issue states), one row per issue.

    Raises:
        ValueError: If an issue time fails to parse, parses outside the plausible years
            (`check_years`), or the clock check fails on the issues before `ARCHIVE_CHANGE_FROM`.
    """
    text = pl.col("Forecast_Datetime").str.strip_chars().str.replace(r"Z$", "")
    local = pl.coalesce(
        text.str.to_datetime(format="%Y-%m-%dT%H:%M:%S", strict=False, time_unit="us"),
        text.str.to_datetime(format="%Y-%m-%d %H:%M:%S", strict=False, time_unit="us"),
        text.str.to_datetime(format="%Y-%m-%dT%H:%M", strict=False, time_unit="us"),
    )
    period_end = pl.col("DATE_GMT").str.slice(0, 10).str.to_date(format="%Y-%m-%d").cast(
        pl.Datetime("us")
    ) + pl.col("TIME_GMT").str.slice(0, 5).str.to_time(format="%H:%M").cast(pl.Duration("us"))
    # The archive has about 40 million rows but only about 65,000 issues, so each issue's text is
    # reduced to one row (its first half-hour's end and its largest capacity) before any parsing.
    frame = (
        pl.scan_parquet(path)
        .group_by("Forecast_Datetime")
        .agg(
            first_end=period_end.min(),
            capacity=pl.col("EMBEDDED_SOLAR_CAPACITY").cast(pl.Float64).max(),
        )
        .collect()
        .with_columns(issue_local=local)
    )
    if frame["issue_local"].null_count():
        bad = frame.filter(pl.col("issue_local").is_null())["Forecast_Datetime"].head(5).to_list()
        msg = f"{frame['issue_local'].null_count()} unparsed Forecast_Datetime values, e.g. {bad}"
        raise ValueError(msg)
    check_years(frame=frame, parsed="issue_local", raw="Forecast_Datetime")
    frame = (
        frame.with_columns(
            issue_london=london_time(local=pl.col("issue_local")),
        )
        .with_columns(
            local_reading=pl.col("issue_london")
            .dt.convert_time_zone("UTC")
            .dt.replace_time_zone(None),
        )
        .with_columns(
            changed_convention=pl.col("local_reading") >= ARCHIVE_CHANGE_FROM,
        )
        .with_columns(
            issue_time=pl.when(pl.col("changed_convention"))
            .then(pl.max_horizontal("local_reading", "issue_local"))
            .otherwise(pl.col("local_reading")),
            summer_time=pl.col("issue_london").dt.dst_offset() != pl.duration(hours=0),
        )
    )
    check_issue_clock(
        issues=frame.filter(~pl.col("changed_convention"))
        .group_by("issue_time")
        .agg(pl.col("summer_time").first(), first_end=pl.col("first_end").min())
    )
    return (
        frame.group_by("issue_time")
        .agg(embedded_solar_capacity_mw=pl.col("capacity").max())
        .sort("issue_time")
    )


def capacity_as_of(
    *, issues: pl.DataFrame, historic: pl.DataFrame, decision_times: pl.DataFrame
) -> pl.DataFrame:
    """Return the embedded solar capacity a forecaster could read at each day's decision time.

    The capacity is the newest archive issue at or before the decision time. Days before the
    archive's first issue read the largest capacity NESO's historic demand data states for the day
    (the declared exception).

    Args:
        issues: The output of `read_embedded_capacity`.
        historic: The output of `read_historic_demand`.
        decision_times: Columns `local_date` and `decision_time`.

    Returns:
        Columns `local_date`, `solar_capacity_mw`, `capacity_issue_time` (null for the exception),
        and `capacity_from_archive`.
    """
    first_issue = issues["issue_time"].min()
    daily_historic = (
        historic.with_columns(
            local_date=pl.col("time")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone(LONDON)
            .dt.date()
        )
        .group_by("local_date")
        .agg(historic_capacity_mw=pl.col("embedded_solar_capacity_mw").max())
    )
    chosen = (
        decision_times.sort("decision_time")
        .join_asof(
            issues.rename({"issue_time": "capacity_issue_time"}),
            left_on="decision_time",
            right_on="capacity_issue_time",
            strategy="backward",
        )
        .join(daily_historic, on="local_date", how="left")
    )
    from_archive = pl.col("capacity_issue_time").is_not_null() & (
        pl.col("decision_time") >= first_issue
    )
    return chosen.select(
        "local_date",
        solar_capacity_mw=pl.when(from_archive)
        .then(pl.col("embedded_solar_capacity_mw"))
        .otherwise(pl.col("historic_capacity_mw")),
        capacity_issue_time=pl.when(from_archive).then(pl.col("capacity_issue_time")),
        capacity_from_archive=from_archive,
    ).sort("local_date")


# ---------------------------------------------------------------------------------------------
# Census output areas
# ---------------------------------------------------------------------------------------------


def read_output_areas(*, england_wales: Path, scotland: Path) -> pl.DataFrame:
    """Read the output areas of Great Britain: code, population, and centroid in EPSG:27700.

    England and Wales's output areas carry their Census 2021 usual residents and
    population-weighted centroid; Scotland's carry their Census 2022 usual residents and
    population-weighted centroid from National Records of Scotland.

    Args:
        england_wales: The parquet with `code`, `population`, `easting`, and `northing`.
        scotland: The parquet with `code`, `population`, `easting`, and `northing`.

    Returns:
        Columns `code`, `nation`, `population`, `easting`, and `northing`.
    """
    columns = ["code", "population", "easting", "northing"]
    return pl.concat(
        [
            pl.read_parquet(england_wales, columns=columns).with_columns(
                nation=pl.lit("england_wales")
            ),
            pl.read_parquet(scotland, columns=columns).with_columns(nation=pl.lit("scotland")),
        ]
    ).select("code", "nation", pl.col("population").cast(pl.Float64), "easting", "northing")


def local_date_of(*, time: pl.Expr) -> pl.Expr:
    """Return the local date in Great Britain of a naive UTC time."""
    return time.dt.replace_time_zone("UTC").dt.convert_time_zone(LONDON).dt.date()


def local_midnight_utc(*, local_date: pl.Expr) -> pl.Expr:
    """Return the naive UTC time of a British local date's midnight."""
    return (
        local_date.cast(pl.Datetime("us"))
        .dt.replace_time_zone(LONDON)
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
    )
