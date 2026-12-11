r"""Analyse what tightened Great Britain's electricity margin on 7 and 8 December 2026.

Run after `fetch_elexon.py` and `validate_raw.py`:

    uv run python studies/neso_dec_2026_alerts/analyse.py

The script follows `PLAN.md` (version 3.2). It reads `data/studies/neso_dec_2026_alerts/raw/`
without changing it, saves every intermediate table as parquet under
`data/studies/neso_dec_2026_alerts/results/`, and writes `report.md` there. Every number the page
quotes comes from `report.md`.

Every timestamp is UTC. A "day" is a UTC date, which equals the UK local date from 1 November to
the end of February, because the clocks change in March and October. A band is a set of comparison
days. The rank of a notice day inside a band is reported as "larger than N of M days", never as a
percentile.

Planned and exploratory: the plan names the contrasts (a) to (f) before any result existed. Every
table heading in the report says whether its rows are planned or exploratory. Nothing is corrected
for multiple comparisons.
"""

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from statistics import median
from typing import Final

import polars as pl
from fetch_elexon import WINTER_WINDOWS
from studies.sources import STUDIES_DATA_DIR
from validate_raw import (
    INTERCONNECTOR_CODES,
    INTERCONNECTOR_RATING_MW,
    RATING_TOLERANCE,
    load,
    parse_warnings,
)

RESULTS_DIR: Final[Path] = STUDIES_DATA_DIR / "neso_dec_2026_alerts" / "results"
REPORT_PATH: Final[Path] = RESULTS_DIR / "report.md"
TEMPERATURE_PATH: Final[Path] = (
    STUDIES_DATA_DIR
    / "neso_dec_2026_alerts"
    / "raw"
    / "temperature"
    / "gb_daily_temperature.parquet"
)

UTC_DATETIME: Final[pl.Datetime] = pl.Datetime(time_unit="us", time_zone="UTC")
HALF_HOUR: Final[timedelta] = timedelta(minutes=30)
HOUR: Final[timedelta] = timedelta(hours=1)
CUTOFF_CLOCK_HOUR: Final[int] = 12
"""The hour (UTC) on the day before day D at which a day-ahead forecast is read."""
LOLP_CUTOFF_CLOCK_HOUR: Final[int] = 13
"""The hour (UTC) on D-1 at which `LOLPDRM` is read for the bands. Its first issue that covers all
of day D appears at about 12:04 UTC on D-1; the plan names no `LOLPDRM` cutoff for the bands."""
NEAR_DAYS: Final[int] = 40
"""How many comparison days nearest in temperature form a temperature-matched band."""
LAST_BAND_DAY: Final[date] = date(2026, 12, 4)
LEVELS_FIRST_DAY: Final[date] = date(2025, 11, 1)
CHRISTMAS_FIRST: Final[date] = date(2025, 12, 24)
"""Only the month and day of this date are used: 24 December to 1 January are excluded."""
HOLIDAYS: Final[frozenset[date]] = frozenset(
    {
        date(2023, 11, 30),  # St Andrew's Day (Scotland)
        date(2024, 1, 2),  # 2 January (Scotland)
        date(2024, 12, 2),  # St Andrew's Day, substitute day (Scotland)
        date(2025, 1, 2),
        date(2025, 12, 1),  # St Andrew's Day, substitute day (Scotland)
        date(2026, 1, 2),
        date(2026, 11, 30),  # St Andrew's Day (Scotland)
    }
)
"""Public holidays in England, Wales, or Scotland on a weekday from November to February, apart
from 24 December to 1 January, which are excluded as a block."""

SCAN_RANGE: Final[range] = range(-4, 5)
"""The WINDFOR label offsets scanned, in half-hours."""
SCAN_LEAD: Final[timedelta] = timedelta(hours=3)
EMERGENCY_MW: Final[float] = 500.0
EMERGENCY_TOLERANCE_MW: Final[float] = 100.0
MAX_TABLE_ROWS: Final[int] = 100_000

DEC_DAYS: Final[tuple[date, date]] = (date(2026, 12, 7), date(2026, 12, 8))
NOV_NOTICE_DAYS: Final[tuple[date, ...]] = (
    date(2026, 11, 9),
    date(2026, 11, 24),
    date(2026, 11, 25),
    date(2026, 11, 26),
    date(2026, 11, 27),
)

OPERATOR_OF: Final[dict[str, str]] = {
    "INTFR": "RTE (IFA)",
    "INTIFA2": "RTE (IFA2)",
    "INTELEC": "RTE (ElecLink)",
    "INTNEM": "Elia (Nemo)",
    "INTNED": "TenneT (BritNed)",
    "INTNSL": "Statnett (NSL)",
    "INTVKL": "Energinet (Viking)",
    "INTEW": "EirGrid (East-West)",
    "INTGRNL": "EirGrid (Greenlink)",
    "INTIRL": "SONI (Moyle)",
}
"""The neighbouring system operator of each interconnector."""
GROUP_OF: Final[dict[str, str]] = {
    "INTFR": "RTE",
    "INTIFA2": "RTE",
    "INTELEC": "RTE",
    "INTNEM": "Elia",
    "INTNED": "TenneT",
    "INTNSL": "Statnett",
    "INTVKL": "Energinet",
    "INTEW": "EirGrid",
    "INTGRNL": "EirGrid",
    "INTIRL": "SONI",
}
"""The operator group of each interconnector, as in `PLAN.md` Part D."""

# Aggregation specs: (output name, source column, how).
HALF_HOURLY_SPECS: Final[tuple[tuple[str, str, str], ...]] = (
    ("ndf_mean", "ndf", "mean"),
    ("tsdf_mean", "tsdf", "mean"),
    ("melngc_min", "melngc", "min"),
    ("melngc_mean", "melngc", "mean"),
    ("lolp_dm_min", "lolp_dm", "min"),
    ("lolp_dm_mean", "lolp_dm", "mean"),
    ("lolp_max", "lolp", "max"),
    ("indo_mean", "indo", "mean"),
    ("itsdo_mean", "itsdo", "mean"),
    ("ndf_err_mean", "ndf_err", "mean"),
    ("ndf_abs_err_mean", "ndf_abs_err", "mean"),
    ("tsdf_err_mean", "tsdf_err", "mean"),
    ("tsdf_abs_err_mean", "tsdf_abs_err", "mean"),
)
HOURLY_SPECS: Final[tuple[tuple[str, str, str], ...]] = (
    ("windfor_mean", "windfor", "mean"),
    ("wind_outturn_mean", "wind_outturn", "mean"),
    ("wind_err_mean", "wind_err", "mean"),
    ("wind_abs_err_mean", "wind_abs_err", "mean"),
)
ERROR_METRICS: Final[frozenset[str]] = frozenset(
    {
        "ndf_err_mean",
        "ndf_abs_err_mean",
        "tsdf_err_mean",
        "tsdf_abs_err_mean",
        "wind_err_mean",
        "wind_abs_err_mean",
    }
)
"""The metrics ranked against the forecast-error band, which uses `previous_day2` temperature."""
FORECAST_LEVEL_METRICS: Final[tuple[str, ...]] = (
    "ndf_mean",
    "tsdf_mean",
    "windfor_mean",
    "melngc_min",
    "melngc_mean",
    "lolp_dm_min",
    "lolp_dm_mean",
    "lolp_max",
)
OUTTURN_LEVEL_METRICS: Final[tuple[str, ...]] = ("wind_outturn_mean", "indo_mean", "itsdo_mean")
CHANGE_METRICS: Final[tuple[str, ...]] = (
    "ndf_mean",
    "tsdf_mean",
    "windfor_mean",
    "melngc_min",
    "melngc_mean",
    "lolp_dm_min",
    "lolp_max",
)


@dataclass(frozen=True)
class Window:
    """A clock window within one UTC day, in minutes after 00:00."""

    start_min: int
    end_min: int

    @property
    def key(self) -> str:
        """Return the window as `HH:MM-HH:MM`."""
        return f"{clock_text(minutes=self.start_min)}-{clock_text(minutes=self.end_min)}"

    @property
    def half_hours(self) -> int:
        """Return the number of half-hours in the window."""
        return (self.end_min - self.start_min) // 30

    @property
    def hours(self) -> int:
        """Return the number of hours in the window."""
        return (self.end_min - self.start_min) // 60


def clock_text(*, minutes: int) -> str:
    """Format minutes after midnight as `HH:MM`."""
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def window_of(*, start: datetime, end: datetime) -> Window:
    """Return the clock window of a period that lies within one UTC day."""
    if start.date() != (end - timedelta(minutes=1)).date():
        raise ValueError(f"period crosses midnight: {start} to {end}")
    start_min = start.hour * 60 + start.minute
    end_min = start_min + int((end - start).total_seconds() // 60)
    if start_min % 60 or end_min % 60:
        raise ValueError(f"period is not hour-aligned: {start} to {end}")
    return Window(start_min=start_min, end_min=end_min)


def clock_minutes(*, column: str = "start_time") -> pl.Expr:
    """Return the minutes after 00:00 UTC of a timestamp column."""
    return pl.col(column).dt.hour().cast(pl.Int64) * 60 + pl.col(column).dt.minute().cast(pl.Int64)


def utc(*, day: date, hour: int = 0, minute: int = 0) -> datetime:
    """Return a UTC datetime on `day`."""
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=UTC)


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------


def format_float(*, value: float) -> str:
    """Format a float cell: thousands separators from 100, one decimal from 1, else 4 digits."""
    if math.isnan(value):
        return "nan"
    if abs(value) >= 100:
        return f"{value:,.0f}"
    if abs(value) >= 1:
        return f"{value:.1f}"
    return f"{value:.4g}"


def format_cell(*, value: object) -> str:
    """Format one table cell."""
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.astimezone(UTC).strftime("%Y-%m-%d %H:%M")
    if isinstance(value, float):
        return format_float(value=value)
    return str(value).replace("|", "/").replace("\n", " ")


def md_table(*, frame: pl.DataFrame) -> str:
    """Render a frame as a markdown table."""
    if frame.is_empty():
        return "(no rows)"
    header = "| " + " | ".join(frame.columns) + " |"
    separator = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = [
        "| " + " | ".join(format_cell(value=value) for value in row) + " |"
        for row in frame.head(MAX_TABLE_ROWS).iter_rows()
    ]
    return "\n".join([header, separator, *rows])


class Report:
    """Collects the markdown of the report and the data problems met on the way."""

    def __init__(self) -> None:
        """Start an empty report."""
        self.lines: list[str] = []
        self.problems: list[str] = []

    def add(self, *paragraphs: str) -> None:
        """Append paragraphs, each followed by a blank line."""
        for paragraph in paragraphs:
            self.lines.append(paragraph)
            self.lines.append("")

    def heading(self, *, text: str, level: int = 2) -> None:
        """Append a heading."""
        self.add("#" * level + " " + text)

    def table(self, *, title: str, frame: pl.DataFrame, name: str | None = None) -> None:
        """Append a bold title and a table, and save the frame as parquet if `name` is given."""
        self.add(f"**{title}**", md_table(frame=frame))
        if name is not None:
            save(frame=frame, name=name)

    def problem(self, *, text: str) -> None:
        """Record a data problem and how it was handled."""
        self.problems.append(text)


def save(*, frame: pl.DataFrame, name: str) -> None:
    """Save a frame under the results folder."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(RESULTS_DIR / f"{name}.parquet")


# ---------------------------------------------------------------------------------------------
# Notices (Part A)
# ---------------------------------------------------------------------------------------------


def build_notices(*, report: Report) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Parse the notices and cancellations, and attach each notice's cutoff and end.

    The cutoff is the earlier of the stated issue time and the publish time. A notice ends at the
    cancellation with the same period; failing that, at the first later notice for a shorter
    period inside it (a replacement that no message announces); failing that, at the first later
    cancellation whose period overlaps. The method is recorded in `end_method`.

    Returns:
        The notices with one row per notice, and the cancellations.
    """
    warnings, _ = load(name="SYSWARN")
    notices, cancellations, failures = parse_warnings(df=warnings)
    if failures:
        raise ValueError(f"unparsed notices: {failures}")
    notices = notices.sort("publish_time", "period_start").with_row_index("n", offset=1)
    notices = notices.with_columns(
        notice_id=pl.format("N{}", pl.col("n").cast(pl.String).str.zfill(2)),
        cutoff=pl.min_horizontal("publish_time", "stated_issue"),
        published_minus_stated_min=(
            (pl.col("publish_time") - pl.col("stated_issue")).dt.total_minutes()
        ),
        day=pl.col("period_start").dt.date(),
    ).drop("n")
    cancel_rows = cancellations.with_columns(
        cancel_cutoff=pl.min_horizontal("publish_time", "stated_issue")
    ).iter_rows(named=True)
    cancel_list = list(cancel_rows)
    ends: list[dict[str, object]] = []
    notice_rows = list(notices.iter_rows(named=True))
    for row in notice_rows:
        exact = [
            c
            for c in cancel_list
            if c["period_start"] == row["period_start"]
            and c["period_end"] == row["period_end"]
            and c["publish_time"] >= row["publish_time"]
        ]
        replacements = [
            other
            for other in notice_rows
            if other["publish_time"] > row["publish_time"]
            and other["period_start"] >= row["period_start"]
            and other["period_end"] <= row["period_end"]
            and (other["period_start"], other["period_end"])
            != (row["period_start"], row["period_end"])
        ]
        overlapping = [
            c
            for c in cancel_list
            if c["publish_time"] > row["publish_time"]
            and c["period_start"] < row["period_end"]
            and c["period_end"] > row["period_start"]
        ]
        end: dict[str, object] = {
            "end_time": None,
            "end_method": "none",
            "cancel_published": None,
            "cancel_stated": None,
        }
        if exact:
            first = min(exact, key=lambda c: c["cancel_cutoff"])
            end = {
                "end_time": first["cancel_cutoff"],
                "end_method": "cancellation of the same period",
                "cancel_published": first["publish_time"],
                "cancel_stated": first["stated_issue"],
            }
        elif replacements:
            first = min(replacements, key=lambda o: o["cutoff"])
            end = {
                "end_time": first["cutoff"],
                "end_method": "replaced by a notice for a shorter period (inferred)",
                "cancel_published": None,
                "cancel_stated": None,
            }
        elif overlapping:
            first = min(overlapping, key=lambda c: c["cancel_cutoff"])
            end = {
                "end_time": first["cancel_cutoff"],
                "end_method": "overlapping cancellation (inferred)",
                "cancel_published": first["publish_time"],
                "cancel_stated": first["stated_issue"],
            }
        ends.append(end)
    schema = {
        "end_time": UTC_DATETIME,
        "end_method": pl.String,
        "cancel_published": UTC_DATETIME,
        "cancel_stated": UTC_DATETIME,
    }
    notices = pl.concat([notices, pl.DataFrame(ends, schema=schema)], how="horizontal")
    inferred = notices.filter(pl.col("end_method").str.contains("inferred")).height
    none = notices.filter(pl.col("end_method") == "none").height
    report.problem(
        text=(
            f"`SYSWARN`: {inferred + none} of {notices.height} notices have no cancellation "
            f"message for exactly their period ({none} have no end at all). A later notice for a "
            f"shorter period replaces such a notice without a message. The end time of {inferred} "
            "of them is inferred from the first later shorter notice or the first overlapping "
            "cancellation (column `end_method`). Part C's changes until the end are exploratory "
            "for these notices."
        )
    )
    lag = notices["published_minus_stated_min"]
    report.problem(
        text=(
            f"`SYSWARN`: `publish_time` minus the stated issue time ranges from {lag.min()} to "
            f"{lag.max()} minutes for notices (and up to 88 minutes for cancellations). Every "
            "cutoff is the earlier of the two, so no forecast issued after the notice was "
            "written is used."
        )
    )
    return notices, cancellations


def part_a(*, report: Report, notices: pl.DataFrame) -> None:
    """Write Part A: the table of every notice."""
    report.heading(text="Part A: every Electricity Margin Notice, 1 November to 11 December 2026")
    report.add(
        "Times are UTC (equal to UK local time on these dates). `cutoff` is the earlier of the "
        "stated issue time and the publish time. `end_time` is the earlier of the stated and the "
        "published time of the cancellation, or the inferred end named in `end_method`. "
        "Descriptive; no contrast."
    )
    frame = notices.select(
        "notice_id",
        "publish_time",
        "stated_issue",
        "published_minus_stated_min",
        "cutoff",
        "period_start",
        "period_end",
        "shortfall_mw",
        "contingency_mw",
        "excluded_mw",
        "cancel_published",
        "cancel_stated",
        "end_time",
        "end_method",
    )
    report.table(title="Part A, descriptive: the notices", frame=frame, name="notices")


# ---------------------------------------------------------------------------------------------
# Comparison days
# ---------------------------------------------------------------------------------------------


def load_temperature() -> pl.DataFrame:
    """Load the daily GB temperature table."""
    return pl.read_parquet(TEMPERATURE_PATH)


@dataclass(frozen=True)
class DaySets:
    """The day sets of the study.

    Attributes:
        error_days: Weekdays of the three winters and 1 November to 4 December 2026, without
            holidays, 24 December to 1 January, or notice days.
        levels_days: The part of `error_days` from 1 November 2025.
        notice_days: Every day that a notice covers.
        all_days: The union of the three.
    """

    error_days: tuple[date, ...]
    levels_days: tuple[date, ...]
    notice_days: tuple[date, ...]
    all_days: tuple[date, ...]


def build_day_sets(*, notices: pl.DataFrame, report: Report) -> DaySets:
    """Build the comparison-day sets and report how many days each excludes."""
    notice_days = tuple(sorted(set(notices["day"].to_list())))
    candidates: list[date] = []
    for first, last in WINTER_WINDOWS:
        cursor = first
        while cursor <= min(last, LAST_BAND_DAY):
            candidates.append(cursor)
            cursor += timedelta(days=1)
    counts = {"weekdays": 0, "holiday": 0, "christmas": 0, "notice": 0}
    kept: list[date] = []
    for day in candidates:
        if day.weekday() >= 5:
            continue
        counts["weekdays"] += 1
        in_christmas = (day.month == 12 and day.day >= CHRISTMAS_FIRST.day) or (
            day.month == 1 and day.day == 1
        )
        if day in HOLIDAYS:
            counts["holiday"] += 1
        elif in_christmas:
            counts["christmas"] += 1
        elif day in notice_days:
            counts["notice"] += 1
        else:
            kept.append(day)
    levels = [day for day in kept if day >= LEVELS_FIRST_DAY]
    report.add(
        f"Weekdays from November to February in the three winters and 1 November to "
        f"{LAST_BAND_DAY} 2026: {counts['weekdays']}. Excluded: {counts['holiday']} public "
        f"holidays (England, Wales, or Scotland), {counts['christmas']} days from 24 December "
        f"to 1 January, {counts['notice']} notice days. Forecast-error band: {len(kept)} days. "
        f"Levels band (from {LEVELS_FIRST_DAY}): {len(levels)} days. The holidays excluded: "
        + ", ".join(str(day) for day in sorted(HOLIDAYS))
        + "."
    )
    all_days = tuple(sorted(set(kept) | set(notice_days)))
    return DaySets(
        error_days=tuple(kept),
        levels_days=tuple(levels),
        notice_days=notice_days,
        all_days=all_days,
    )


def temperature_maps(
    *, temperature: pl.DataFrame
) -> tuple[dict[date, float], dict[date, float], dict[date, float]]:
    """Return the `era5`, `previous_day1`, and `previous_day2` daily means as dicts."""
    out: list[dict[date, float]] = []
    for column in ("era5_mean_c", "previous_day1_mean_c", "previous_day2_mean_c"):
        rows = temperature.filter(pl.col(column).is_not_null()).select("date", column)
        out.append(dict(rows.iter_rows()))
    return out[0], out[1], out[2]


# ---------------------------------------------------------------------------------------------
# Raw series
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Series:
    """The raw series used by the analysis, deduplicated and typed.

    Attributes:
        ndf: Columns `publish_time`, `start_time`, `ndf` (MW).
        tsdf: The same with `tsdf`.
        melngc: The same with `melngc` (MW).
        lolp: The same with `lolp_dm` (MW) and `lolp` (probability).
        windfor: Hourly, with `windfor` (MW).
        indo: `start_time`, `indo` (MW).
        itsdo: `start_time`, `itsdo` (MW).
        wind_half_hourly: `start_time`, `wind_mw`: `AGWS` onshore plus offshore.
    """

    ndf: pl.DataFrame
    tsdf: pl.DataFrame
    melngc: pl.DataFrame
    lolp: pl.DataFrame
    windfor: pl.DataFrame
    indo: pl.DataFrame
    itsdo: pl.DataFrame
    wind_half_hourly: pl.DataFrame


def load_forecast(*, name: str, column: str, rename: str) -> pl.DataFrame:
    """Load a forecast folder as unique (publish_time, start_time) rows sorted by publish time."""
    frame, _ = load(name=name)
    frame = frame.select(
        "publish_time", "start_time", pl.col(column).cast(pl.Float64).alias(rename)
    ).unique()
    return frame.sort("publish_time", "start_time")


def load_outturn(*, name: str, rename: str) -> pl.DataFrame:
    """Load an outturn folder as one row per start time, latest publication."""
    frame, _ = load(name=name)
    return (
        frame.sort("publish_time")
        .group_by("start_time")
        .agg(pl.col("demand").last().cast(pl.Float64).alias(rename))
        .sort("start_time")
    )


def load_series(*, report: Report) -> Series:
    """Load every raw series the analysis needs."""
    ndf = load_forecast(name="NDF", column="demand", rename="ndf")
    tsdf = load_forecast(name="TSDF", column="demand", rename="tsdf")
    melngc = load_forecast(name="MELNGC", column="margin", rename="melngc")
    windfor = load_forecast(name="WINDFOR", column="generation", rename="windfor")
    lolp_raw, _ = load(name="LOLPDRM")
    lolp = (
        lolp_raw.sort("publish_time", "publishing_period_commencing_time")
        .group_by("publish_time", "start_time")
        .agg(
            pl.col("derated_margin").last().alias("lolp_dm"),
            pl.col("loss_of_load_probability").last().alias("lolp"),
        )
        .sort("publish_time", "start_time")
    )
    report.problem(
        text=(
            "`NDF`, `TSDF`, and `MELNGC`: 1,485 rows each are exact copies of another row on "
            "(`publish_time`, `start_time`). They are dropped with `unique()`. `LOLPDRM`: a "
            "start time can appear once per publishing period in one issue; the row of the "
            "latest publishing period is kept."
        )
    )
    indo = load_outturn(name="INDO", rename="indo")
    itsdo = load_outturn(name="ITSDO", rename="itsdo")
    agws_raw, _ = load(name="AGWS")
    wind = (
        agws_raw.filter(pl.col("psr_type").is_in(["Wind Onshore", "Wind Offshore"]))
        .sort("publish_time", "document_revision_number")
        .group_by("start_time", "psr_type")
        .agg(pl.col("quantity").last())
        .group_by("start_time")
        .agg(pl.col("quantity").sum().alias("wind_mw"), pl.len().alias("n_types"))
        .filter(pl.col("n_types") == 2)
        .select("start_time", "wind_mw")
        .sort("start_time")
    )
    report.problem(
        text=(
            "`AGWS`: no data from 2026-11-27 13:30 to 2026-12-04 08:30 (327 half-hours) and "
            "single missing half-hours elsewhere. A half-hour counts only if onshore and offshore "
            "wind are both present. The hours of wind outturn that are missing make every wind "
            "outturn and wind error metric of a day null if its window touches the gap; such "
            "days are dropped from that metric's band, and the notice windows of 27 November "
            "from 13:30 have no wind outturn."
        )
    )
    return Series(
        ndf=ndf,
        tsdf=tsdf,
        melngc=melngc,
        lolp=lolp,
        windfor=windfor,
        indo=indo,
        itsdo=itsdo,
        wind_half_hourly=wind,
    )


# ---------------------------------------------------------------------------------------------
# Wind label offset
# ---------------------------------------------------------------------------------------------


def hourly_outturn(*, half_hourly: pl.DataFrame, offset: int) -> pl.DataFrame:
    """Return the outturn mean over the hour that starts `offset` half-hours after each label.

    Args:
        half_hourly: Columns `start_time` and `wind_mw`.
        offset: The label offset, in half-hours. A negative offset reads the hour before the
            label.

    Returns:
        Columns `start_time` (the on-the-hour label) and `wind_outturn`.
    """
    first = half_hourly.select(
        (pl.col("start_time") - HALF_HOUR * offset).alias("start_time"),
        pl.col("wind_mw").alias("a"),
    )
    second = half_hourly.select(
        (pl.col("start_time") - HALF_HOUR * (offset + 1)).alias("start_time"),
        pl.col("wind_mw").alias("b"),
    )
    return (
        first.join(second, on="start_time", how="inner")
        .filter(pl.col("start_time").dt.minute() == 0)
        .select("start_time", wind_outturn=(pl.col("a") + pl.col("b")) / 2)
        .sort("start_time")
    )


def asof_forecast(
    *, forecast: pl.DataFrame, targets: pl.DataFrame, issue_name: str | None = None
) -> pl.DataFrame:
    """Attach to each target the latest issue published at or before the target's cutoff.

    Args:
        forecast: Unique (`publish_time`, `start_time`) rows with value columns.
        targets: Rows with `start_time` and `cutoff`.
        issue_name: If given, the publish time of the chosen issue is kept under this name.

    Returns:
        The targets with the forecast's value columns (null where no issue exists).
    """
    joined = targets.sort("cutoff").join_asof(
        forecast.sort("publish_time"),
        left_on="cutoff",
        right_on="publish_time",
        by="start_time",
        strategy="backward",
    )
    if issue_name is None:
        return joined.drop("publish_time")
    return joined.rename({"publish_time": issue_name})


def scan_wind_offset(*, series: Series, days: Sequence[date], report: Report) -> int:
    """Scan the label offset of `WINDFOR` against `AGWS` and return the best offset.

    The forecast of each hour is the latest issue published at least three hours before the
    hour. The best offset has the highest correlation of hour-to-hour changes, as in the
    validation of the raw data.
    """
    hours = pl.DataFrame(
        {"start_time": [utc(day=day) + HOUR * i for day in days for i in range(24)]},
        schema={"start_time": UTC_DATETIME},
    ).with_columns(cutoff=pl.col("start_time") - SCAN_LEAD)
    forecast = asof_forecast(forecast=series.windfor, targets=hours).sort("start_time")
    rows: list[dict[str, object]] = []
    for offset in SCAN_RANGE:
        outturn = hourly_outturn(half_hourly=series.wind_half_hourly, offset=offset)
        joined = (
            forecast.join(outturn, on="start_time", how="inner").drop_nulls().sort("start_time")
        )
        stepped = joined.with_columns(
            gap=pl.col("start_time").diff(),
            d_forecast=pl.col("windfor").diff(),
            d_outturn=pl.col("wind_outturn").diff(),
        ).filter(pl.col("gap") == HOUR)
        rows.append(
            {
                "offset_half_hours": offset,
                "hours": joined.height,
                "corr_of_changes": stepped.select(pl.corr("d_forecast", "d_outturn")).item(),
                "corr_of_levels": joined.select(pl.corr("windfor", "wind_outturn")).item(),
                "mean_abs_difference_mw": (
                    joined.select((pl.col("windfor") - pl.col("wind_outturn")).abs().mean()).item()
                ),
                "mean_difference_mw": (
                    joined.select((pl.col("wind_outturn") - pl.col("windfor")).mean()).item()
                ),
            }
        )
    scan = pl.DataFrame(rows)
    best = scan.sort("corr_of_changes", descending=True)["offset_half_hours"][0]
    report.heading(text="Wind label offset of WINDFOR against AGWS", level=3)
    report.add(
        "Each `WINDFOR` hour (latest issue at least 3 hours before the hour, on the days of the "
        "forecast-error band and the notice days) is compared with the `AGWS` onshore plus "
        "offshore mean over the two half-hours starting `offset` half-hours after the label. "
        f"The offset with the highest correlation of hour-to-hour changes is used everywhere "
        f"below: **{best} half-hours**."
    )
    report.table(
        title="Wind label scan (exploratory, a check)", frame=scan, name="wind_offset_scan"
    )
    report.problem(
        text=(
            f"`WINDFOR`'s hourly label matches `AGWS` read {best} half-hours after the label "
            "(scan above), so wind errors use that offset. `WINDFOR` covers the wind farms "
            "metered in the Balancing Mechanism; `AGWS` includes embedded wind, so the wind "
            "error carries a level difference (the mean difference column above) and any miss "
            "of embedded wind appears as a wind forecast miss."
        )
    )
    return int(best)


# ---------------------------------------------------------------------------------------------
# Tables of forecasts at a cutoff
# ---------------------------------------------------------------------------------------------


def day_targets(*, days: Sequence[date], step: timedelta) -> pl.DataFrame:
    """Return the targets of the forecasts of each day as read at 12:00 UTC on the day before."""
    per_day = timedelta(days=1) // step
    rows = [
        (
            day,
            utc(day=day) + step * i,
            utc(day=day - timedelta(days=1), hour=CUTOFF_CLOCK_HOUR),
            utc(day=day - timedelta(days=1), hour=LOLP_CUTOFF_CLOCK_HOUR),
        )
        for day in days
        for i in range(per_day)
    ]
    return pl.DataFrame(
        rows,
        schema={
            "key": pl.Date,
            "start_time": UTC_DATETIME,
            "cutoff": UTC_DATETIME,
            "lolp_cutoff": UTC_DATETIME,
        },
        orient="row",
    )


def notice_targets(*, notices: pl.DataFrame, step: timedelta, at: str = "cutoff") -> pl.DataFrame:
    """Return the targets over each notice's period, read at the notice's cutoff or end time.

    Args:
        notices: The notices table.
        step: `HALF_HOUR` or `HOUR`.
        at: `cutoff` for the notice's cutoff, or `end_time` for its end.

    Returns:
        Rows with `key` (the notice id), `start_time`, and `cutoff`. A notice with a null time is
        left out.
    """
    rows: list[tuple[str, datetime, datetime, datetime]] = []
    for row in notices.iter_rows(named=True):
        read_at = row[at]
        if read_at is None:
            continue
        cursor = row["period_start"]
        while cursor < row["period_end"]:
            rows.append((row["notice_id"], cursor, read_at, read_at))
            cursor += step
    return pl.DataFrame(
        rows,
        schema={
            "key": pl.String,
            "start_time": UTC_DATETIME,
            "cutoff": UTC_DATETIME,
            "lolp_cutoff": UTC_DATETIME,
        },
        orient="row",
    )


def build_tables(
    *, series: Series, half_hourly_targets: pl.DataFrame, hourly_targets: pl.DataFrame, offset: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read every forecast at each target's cutoff and attach the outturn and the errors.

    Returns:
        The half-hourly table (columns `key`, `start_time`, `cutoff`, the five forecast columns
        with the publish time of the issue each came from, `indo`, `itsdo`, and the errors) and
        the hourly table (`windfor`, `wind_outturn`, `wind_err`, `wind_abs_err`).
    """
    half = half_hourly_targets
    for forecast, issue in (
        (series.ndf, "ndf_issue"),
        (series.tsdf, "tsdf_issue"),
        (series.melngc, "melngc_issue"),
    ):
        half = asof_forecast(forecast=forecast, targets=half, issue_name=issue)
    lolp = asof_forecast(
        forecast=series.lolp,
        targets=half.select("key", "start_time", pl.col("lolp_cutoff").alias("cutoff")),
        issue_name="lolp_issue",
    ).drop("cutoff")
    half = half.join(lolp, on=["key", "start_time"], how="left")
    half = (
        half.join(series.indo, on="start_time", how="left")
        .join(series.itsdo, on="start_time", how="left")
        .with_columns(
            ndf_err=pl.col("indo") - pl.col("ndf"),
            tsdf_err=pl.col("itsdo") - pl.col("tsdf"),
        )
        .with_columns(ndf_abs_err=pl.col("ndf_err").abs(), tsdf_abs_err=pl.col("tsdf_err").abs())
    )
    hourly = asof_forecast(
        forecast=series.windfor, targets=hourly_targets, issue_name="windfor_issue"
    )
    outturn = hourly_outturn(half_hourly=series.wind_half_hourly, offset=offset)
    hourly = (
        hourly.join(outturn, on="start_time", how="left")
        .with_columns(wind_err=pl.col("wind_outturn") - pl.col("windfor"))
        .with_columns(wind_abs_err=pl.col("wind_err").abs())
    )
    return half.sort("key", "start_time"), hourly.sort("key", "start_time")


def aggregate(
    *, table: pl.DataFrame, specs: Sequence[tuple[str, str, str]], expected: int
) -> pl.DataFrame:
    """Aggregate a table per `key`, giving null unless every one of `expected` rows is present."""
    exprs: list[pl.Expr] = []
    for name, column, how in specs:
        source = pl.col(column)
        if how == "mean":
            value = source.mean()
        elif how == "min":
            value = source.min()
        elif how == "max":
            value = source.max()
        else:
            raise ValueError(how)
        exprs.append(pl.when(source.count() == expected).then(value).otherwise(None).alias(name))
    return table.group_by("key").agg(exprs)


def window_stats(
    *, half: pl.DataFrame, hourly: pl.DataFrame, window: Window, restrict: bool
) -> pl.DataFrame:
    """Aggregate the half-hourly and hourly tables over one clock window, per key.

    Args:
        half: The half-hourly table from `build_tables`.
        hourly: The hourly table.
        window: The window.
        restrict: Whether to cut the tables to the window's clock times (for day tables); a
            notice's table already covers only its period.

    Returns:
        One row per key with every spec of `HALF_HOURLY_SPECS` and `HOURLY_SPECS`.
    """
    if restrict:
        half = half.filter(
            (clock_minutes() >= window.start_min) & (clock_minutes() < window.end_min)
        )
        hourly = hourly.filter(
            (clock_minutes() >= window.start_min) & (clock_minutes() < window.end_min)
        )
    first = aggregate(table=half, specs=HALF_HOURLY_SPECS, expected=window.half_hours)
    second = aggregate(table=hourly, specs=HOURLY_SPECS, expected=window.hours)
    return first.join(second, on="key", how="full", coalesce=True).with_columns(
        window=pl.lit(window.key)
    )


def long_stats(*, wide: pl.DataFrame) -> pl.DataFrame:
    """Turn a wide stats frame (`key`, `window`, metrics) into long (`key`, `window`, `metric`)."""
    return wide.unpivot(index=["key", "window"], variable_name="metric", value_name="value")


# ---------------------------------------------------------------------------------------------
# REMIT and FOU2T14D
# ---------------------------------------------------------------------------------------------


def load_remit(*, report: Report) -> pl.DataFrame:
    """Load the REMIT production unavailability messages with a per-asset key."""
    frame, _ = load(name="REMIT")
    frame = frame.filter(pl.col("event_type") == "Production unavailability")
    frame = frame.with_columns(
        asset_key=pl.concat_str(
            "mrid",
            pl.col("participant_id").fill_null(""),
            pl.col("asset_id").fill_null(""),
            pl.col("affected_unit").fill_null(""),
            separator="|",
        ),
        fuel=pl.col("fuel_type").fill_null("no fuel stated"),
    )
    report.problem(
        text=(
            "`REMIT`: 34 message identifiers (`mrid`) are shared by unrelated messages about "
            "different assets, so a message is keyed on (`mrid`, participant, asset, unit). The "
            "latest revision is the highest `revision_number` among those published at or before "
            "the cutoff. Only `Active` revisions of `Production unavailability` events count. "
            "Unavailable MW is the `unavailable_capacity` field as published (1,946 rows have "
            "normal minus available differing from it by more than 1 MW; 38 rows have available "
            "above normal; 3 have negative capacities), and the outage profile is not used. "
            "Revisions whose event lies outside the listing window are missing for 49 messages, "
            "so the latest revision at a cutoff can be an older one."
        )
    )
    return frame


def remit_state(*, remit: pl.DataFrame, cutoff: datetime) -> pl.DataFrame:
    """Return the latest revision of each message as known at `cutoff`, active messages only."""
    return (
        remit.filter(pl.col("publish_time") <= cutoff)
        .sort("revision_number", "publish_time")
        .group_by("asset_key")
        .last()
        .filter(pl.col("event_status") == "Active")
    )


def remit_by_fuel(*, state: pl.DataFrame, start: datetime, end: datetime) -> dict[str, float]:
    """Sum the unavailable MW of the events that overlap [start, end), by fuel and in total."""
    overlapping = state.filter(
        (pl.col("event_start_time") < end)
        & (pl.col("event_end_time").is_null() | (pl.col("event_end_time") > start))
    )
    by_fuel = overlapping.group_by("fuel").agg(pl.col("unavailable_capacity").sum())
    values = {f"remit:{row[0]}": float(row[1]) for row in by_fuel.iter_rows()}
    values["remit:TOTAL"] = float(overlapping["unavailable_capacity"].sum())
    return values


def remit_long(
    *, remit: pl.DataFrame, subjects: Sequence[tuple[str, datetime, datetime, datetime, str]]
) -> pl.DataFrame:
    """Return REMIT unavailable MW as long rows for subjects.

    Args:
        remit: The REMIT frame from `load_remit`.
        subjects: Tuples of `key`, `cutoff`, `start`, `end`, and `window` key.

    Returns:
        Columns `key`, `window`, `metric`, `value`. Fuels absent at a subject count as 0.
    """
    cache: dict[datetime, pl.DataFrame] = {}
    results: list[dict[str, object]] = []
    all_metrics: set[str] = set()
    per_subject: list[tuple[str, str, dict[str, float]]] = []
    for key, cutoff, start, end, window in subjects:
        if cutoff not in cache:
            cache[cutoff] = remit_state(remit=remit, cutoff=cutoff)
        values = remit_by_fuel(state=cache[cutoff], start=start, end=end)
        all_metrics |= set(values)
        per_subject.append((key, window, values))
    for key, window, values in per_subject:
        results.extend(
            {"key": key, "window": window, "metric": metric, "value": values.get(metric, 0.0)}
            for metric in sorted(all_metrics)
        )
    return pl.DataFrame(
        results,
        schema={"key": pl.String, "window": pl.String, "metric": pl.String, "value": pl.Float64},
    )


def load_fou() -> pl.DataFrame:
    """Load `FOU2T14D` with the columns the analysis needs."""
    frame, _ = load(name="FOU2T14D")
    return frame.select("publish_time", "forecast_date", "fuel_type", "output_usable")


def fou_long(*, fou: pl.DataFrame, targets: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return usable output by fuel for each key's day, from the latest issue at its cutoff.

    Args:
        fou: The frame from `load_fou`.
        targets: Rows `key`, `day`, `cutoff`.

    Returns:
        Long rows (`key`, `window`=`daily`, `metric`, `value`), and the issue table (`key`,
        `fou_issue`).
    """
    joined = fou.join(targets, left_on="forecast_date", right_on="day").filter(
        pl.col("publish_time") <= pl.col("cutoff")
    )
    latest = joined.group_by("key").agg(pl.col("publish_time").max().alias("fou_issue"))
    selected = joined.join(latest, on="key").filter(pl.col("publish_time") == pl.col("fou_issue"))
    by_fuel = selected.group_by("key", "fuel_type").agg(pl.col("output_usable").sum().alias("v"))
    by_fuel = by_fuel.with_columns(
        metric=pl.format("fou:{}", pl.col("fuel_type")), value=pl.col("v").cast(pl.Float64)
    ).select("key", "metric", "value", is_interconnector=pl.col("fuel_type").str.starts_with("INT"))
    totals = (
        by_fuel.group_by("key", "is_interconnector")
        .agg(pl.col("value").sum())
        .with_columns(
            metric=pl.when(pl.col("is_interconnector"))
            .then(pl.lit("fou:TOTAL_INTERCONNECTORS"))
            .otherwise(pl.lit("fou:TOTAL_GENERATION"))
        )
    )
    combined = pl.concat(
        [by_fuel.select("key", "metric", "value"), totals.select("key", "metric", "value")]
    ).with_columns(window=pl.lit("daily"))
    return combined.select("key", "window", "metric", "value"), latest


# ---------------------------------------------------------------------------------------------
# Ranking against a band
# ---------------------------------------------------------------------------------------------


def rank_rows(
    *,
    subjects: pl.DataFrame,
    band: pl.DataFrame,
    band_days: Sequence[date],
    band_temperature: Mapping[date, float],
    subject_temperature: Mapping[str, float],
) -> pl.DataFrame:
    """Rank each subject value against the band of comparison days.

    Args:
        subjects: Rows `subject`, `window`, `metric`, `value`.
        band: Rows `key` (a `date`), `window`, `metric`, `value` for the comparison days.
        band_days: The days allowed in the band.
        band_temperature: The temperature of each day that may enter a temperature-matched band.
        subject_temperature: The temperature of each subject, by subject (null if unknown).

    Returns:
        One row per subject and metric, with the rank among all band days and among the
        `NEAR_DAYS` days nearest in temperature. A band day enters a metric's band only if it
        has the metric and (for the nearest set) a temperature, so a metric can have fewer than
        `NEAR_DAYS` days.
    """
    allowed = set(band_days)
    values: dict[tuple[str, str], list[tuple[date, float]]] = {}
    for key, window, metric, value in band.filter(pl.col("value").is_not_null()).iter_rows():
        if key in allowed:
            values.setdefault((window, metric), []).append((key, float(value)))
    rows: list[dict[str, object]] = []
    for subject, window, metric, value in subjects.iter_rows():
        row: dict[str, object] = {
            "subject": subject,
            "window": window,
            "metric": metric,
            "value": value,
            "subject_temp_c": subject_temperature.get(subject),
        }
        band_values = values.get((window, metric), [])
        everyone = [v for _, v in band_values]
        if value is None or not everyone:
            rows.append(row)
            continue
        row |= summarise(value=float(value), band=everyone, suffix="all")
        temp = subject_temperature.get(subject)
        if temp is not None:
            with_temp = [(d, v) for d, v in band_values if d in band_temperature]
            nearest = sorted(
                with_temp, key=lambda item: (abs(band_temperature[item[0]] - temp), item[0])
            )[:NEAR_DAYS]
            if nearest:
                row |= summarise(value=float(value), band=[v for _, v in nearest], suffix="near")
                row["max_gap_c"] = max(abs(band_temperature[d] - temp) for d, _ in nearest)
        rows.append(row)
    schema = {
        "subject": pl.String,
        "window": pl.String,
        "metric": pl.String,
        "value": pl.Float64,
        "subject_temp_c": pl.Float64,
        "n_below_all": pl.Int64,
        "n_above_all": pl.Int64,
        "M_all": pl.Int64,
        "band_min_all": pl.Float64,
        "band_median_all": pl.Float64,
        "band_max_all": pl.Float64,
        "n_below_near": pl.Int64,
        "n_above_near": pl.Int64,
        "M_near": pl.Int64,
        "band_median_near": pl.Float64,
        "max_gap_c": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema)


def summarise(*, value: float, band: Sequence[float], suffix: str) -> dict[str, object]:
    """Count the band values below and above `value`."""
    out: dict[str, object] = {
        f"n_below_{suffix}": sum(1 for v in band if v < value),
        f"n_above_{suffix}": sum(1 for v in band if v > value),
        f"M_{suffix}": len(band),
        f"band_median_{suffix}": float(median(band)),
    }
    if suffix == "all":
        out["band_min_all"] = min(band)
        out["band_max_all"] = max(band)
    return out


def split_by_status(
    *, report: Report, title: str, rows: pl.DataFrame, status: pl.Expr, name: str, note: str = ""
) -> None:
    """Write a rank table as one planned table and one exploratory table, and save it whole."""
    rows = rows.with_columns(status=status)
    save(frame=rows, name=name)
    if note:
        report.add(note)
    for label in ("planned", "exploratory"):
        part = rows.filter(pl.col("status") == label).drop("status")
        if part.is_empty():
            continue
        report.add(f"**{title} ({label})**", md_table(frame=part))


# ---------------------------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Context:
    """Everything the parts share.

    Attributes:
        report: The report being written.
        series: The raw series.
        notices: The notices, with `window` (the clock window key of the period) and `day`.
        days: The day sets.
        offset: The `WINDFOR` label offset in half-hours.
        era5: ERA5 daily mean temperature by day.
        prev2: `previous_day2` daily mean temperature by day.
        day_long: Rows `key` (a day), `window`, `metric`, `value` for every day of the day sets
            and every window, at the D-1 12:00 UTC vintage. Forecast levels, outturn levels,
            forecast errors, `fou:` availability, `remit:` unavailability, and `ic:` flows.
    """

    report: Report
    series: Series
    notices: pl.DataFrame
    days: DaySets
    offset: int
    era5: dict[date, float]
    prev2: dict[date, float]
    day_long: pl.DataFrame


def subjects_from_day_long(
    *, ctx: Context, metrics: Sequence[str], notices: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Return the D-1 vintage value of each notice's day and window for the given metrics."""
    frame = ctx.notices if notices is None else notices
    keys = frame.select(pl.col("notice_id").alias("subject"), pl.col("day").alias("key"), "window")
    return keys.join(
        ctx.day_long.filter(pl.col("metric").is_in(list(metrics))), on=["key", "window"]
    ).select("subject", "window", "metric", "value")


def notice_temperatures(*, ctx: Context) -> tuple[dict[str, float], dict[str, float]]:
    """Return each notice's temperature for the levels band and for the forecast-error band.

    The levels band uses ERA5, and falls back to `previous_day2` for a day whose ERA5 value is not
    yet published (5 to 12 December). The error band uses `previous_day2`.
    """
    levels: dict[str, float] = {}
    errors: dict[str, float] = {}
    for notice_id, day in ctx.notices.select("notice_id", "day").iter_rows():
        value = ctx.era5.get(day, ctx.prev2.get(day))
        if value is not None:
            levels[notice_id] = value
        if day in ctx.prev2:
            errors[notice_id] = ctx.prev2[day]
    return levels, errors


def band_long(*, ctx: Context, errors: bool) -> pl.DataFrame:
    """Return the band rows of the metrics ranked against the error band, or the levels band."""
    in_errors = pl.col("metric").is_in(sorted(ERROR_METRICS))
    return ctx.day_long.filter(in_errors if errors else ~in_errors)


def rank_with(
    *, ctx: Context, subjects: pl.DataFrame, temperatures: tuple[dict[str, float], dict[str, float]]
) -> pl.DataFrame:
    """Rank subjects against the levels band, or the error band for the error metrics."""
    levels_t, errors_t = temperatures
    is_error = pl.col("metric").is_in(sorted(ERROR_METRICS))
    parts = [
        rank_rows(
            subjects=subjects.filter(~is_error),
            band=band_long(ctx=ctx, errors=False),
            band_days=ctx.days.levels_days,
            band_temperature=ctx.era5,
            subject_temperature=levels_t,
        ),
        rank_rows(
            subjects=subjects.filter(is_error),
            band=band_long(ctx=ctx, errors=True),
            band_days=ctx.days.error_days,
            band_temperature=ctx.prev2,
            subject_temperature=errors_t,
        ),
    ]
    return pl.concat([part for part in parts if not part.is_empty()], how="diagonal_relaxed")


def temperature_table(*, ctx: Context, temperature: pl.DataFrame) -> pl.DataFrame:
    """List the temperature of each notice day, from each product."""
    return (
        ctx.notices.select("day")
        .unique()
        .sort("day")
        .join(temperature, left_on="day", right_on="date", how="left")
        .with_columns(
            levels_band_temperature_c=pl.coalesce("era5_mean_c", "previous_day2_mean_c"),
            levels_band_source=pl.when(pl.col("era5_mean_c").is_not_null())
            .then(pl.lit("ERA5"))
            .otherwise(pl.lit("previous_day2 (ERA5 not yet published)")),
        )
    )


# ---------------------------------------------------------------------------------------------
# Day tables
# ---------------------------------------------------------------------------------------------


def selection_summary(
    *, half: pl.DataFrame, hourly: pl.DataFrame, sets: DaySets, report: Report
) -> None:
    """Report which issue each source supplied for each day, and list the dropped days."""
    parts: list[pl.DataFrame] = []
    for table, name, issue, value, expected in (
        (half, "NDF", "ndf_issue", "ndf", 48),
        (half, "TSDF", "tsdf_issue", "tsdf", 48),
        (half, "MELNGC", "melngc_issue", "melngc", 48),
        (half, "LOLPDRM", "lolp_issue", "lolp_dm", 48),
        (hourly, "WINDFOR", "windfor_issue", "windfor", 24),
    ):
        parts.append(
            table.group_by("key")
            .agg(
                pl.col(issue).max().alias("latest_publish_time"),
                pl.col(issue).min().alias("earliest_publish_time"),
                pl.col(issue).n_unique().alias("n_issues"),
                pl.col(value).count().alias("n_rows_present"),
            )
            .with_columns(source=pl.lit(name), n_rows_expected=pl.lit(expected))
        )
    summary = pl.concat(parts).rename({"key": "day"}).sort("source", "day")
    summary = summary.with_columns(complete=pl.col("n_rows_present") == pl.col("n_rows_expected"))
    save(frame=summary, name="forecast_selection")
    report.heading(text="Forecast selection at 12:00 UTC on the day before (D-1)", level=3)
    report.add(
        "For each day D and source, each half-hour (hour for `WINDFOR`) of D takes the latest "
        "issue published at or before 12:00 UTC on D-1. The table of selected issue times for "
        "every day and source is `forecast_selection.parquet` (`latest_publish_time`, "
        "`earliest_publish_time`, `n_issues`, `n_rows_present`)."
    )
    wanted = list(sets.all_days)
    rows: list[dict[str, object]] = []
    for source in ("NDF", "TSDF", "MELNGC", "LOLPDRM", "WINDFOR"):
        sub = summary.filter((pl.col("source") == source) & pl.col("day").is_in(wanted))
        incomplete = sub.filter(~pl.col("complete"))
        full = sub.filter(pl.col("complete"))
        hours = full.select(
            (
                pl.col("latest_publish_time").dt.hour().cast(pl.Float64)
                + pl.col("latest_publish_time").dt.minute().cast(pl.Float64) / 60
            ).alias("h")
        )["h"]
        rows.append(
            {
                "source": source,
                "days": sub.height,
                "complete_days": full.height,
                "incomplete_days": incomplete.height,
                "median_latest_issue_hour_utc": hours.to_frame().select(pl.col("h").median()).item()
                if full.height
                else None,
                "median_n_issues_used": full.select(pl.col("n_issues").median()).item()
                if full.height
                else None,
            }
        )
        dropped = sorted(incomplete["day"].to_list())
        report.add(
            f"Days dropped for {source} (fewer than {expected_rows(source=source)} rows by the "
            f"cutoff), {len(dropped)} of {sub.height} band and notice days: "
            + (", ".join(str(d) for d in dropped) if dropped else "none")
            + ("." if source != "LOLPDRM" else " (read at 13:00 UTC on D-1).")
        )
    report.table(
        title="Forecast selection summary (descriptive)",
        frame=pl.DataFrame(rows),
        name="forecast_selection_summary",
    )
    report.problem(
        text=(
            "`NDF`, `TSDF`, `MELNGC`: an issue holds only part of the next day (the validation "
            "found a median of 10 of 48 half-hours of day D in the issue at 11:00 UTC on D-1). "
            "Each half-hour therefore takes its own latest issue at or before the cutoff. A day "
            "whose half-hours are not all present by 12:00 UTC on D-1 has null forecast metrics "
            "for any window that contains a missing half-hour, and drops out of the band for "
            "those metrics. Counts and dates are in the forecast-selection section. "
            "`LOLPDRM` issues published up to 11:34 UTC on D-1 reach only 03:30 on day D, so the "
            "bands read `LOLPDRM` at 13:00 UTC on D-1 (the plan names no `LOLPDRM` cutoff); a "
            "notice reads it at the notice's cutoff."
        )
    )


def expected_rows(*, source: str) -> int:
    """Return the rows a complete day holds: 24 for `WINDFOR`, 48 for the others."""
    return 24 if source == "WINDFOR" else 48


def build_day_long(
    *,
    series: Series,
    notices: pl.DataFrame,
    days: DaySets,
    offset: int,
    remit: pl.DataFrame,
    fou: pl.DataFrame,
    flows: pl.DataFrame,
    report: Report,
) -> pl.DataFrame:
    """Build the long table of every metric for every day and every window at the D-1 vintage."""
    half, hourly = build_tables(
        series=series,
        half_hourly_targets=day_targets(days=days.all_days, step=HALF_HOUR).with_columns(
            pl.col("key")
        ),
        hourly_targets=day_targets(days=days.all_days, step=HOUR),
        offset=offset,
    )
    selection_summary(half=half, hourly=hourly, sets=days, report=report)
    windows = distinct_windows(notices=notices)
    wides: list[pl.DataFrame] = []
    flow_parts: list[pl.DataFrame] = []
    for window in windows:
        wides.append(window_stats(half=half, hourly=hourly, window=window, restrict=True))
        flow_parts.append(flow_window_long(flows=flows, window=window))
    day_wide = pl.concat(wides)
    save(frame=day_wide, name="day_stats_wide")
    parts = [long_stats(wide=day_wide), *flow_parts]
    remit_days = [d for d in days.all_days if d >= date(2026, 11, 1)]
    subjects = [
        (
            str(day),
            utc(day=day - timedelta(days=1), hour=CUTOFF_CLOCK_HOUR),
            utc(day=day) + timedelta(minutes=window.start_min),
            utc(day=day) + timedelta(minutes=window.end_min),
            window.key,
        )
        for day in remit_days
        for window in windows
    ]
    remit_part = remit_long(remit=remit, subjects=subjects).with_columns(
        key=pl.col("key").str.to_date()
    )
    parts.append(remit_part)
    targets = pl.DataFrame(
        [
            (day, day, utc(day=day - timedelta(days=1), hour=CUTOFF_CLOCK_HOUR))
            for day in days.all_days
        ],
        schema={"key": pl.Date, "day": pl.Date, "cutoff": UTC_DATETIME},
        orient="row",
    )
    fou_part, fou_issue = fou_long(fou=fou, targets=targets)
    save(frame=fou_issue, name="fou_issue_by_day")
    parts.append(fou_part)
    day_long = pl.concat(
        [part.select("key", "window", "metric", pl.col("value").cast(pl.Float64)) for part in parts]
    )
    save(frame=day_long, name="day_long")
    return day_long


def dropped_days_section(
    *, day_long: pl.DataFrame, sets: DaySets, prev2: dict[date, float], report: Report
) -> None:
    """List the band days that lack a metric, so that every dropped day is printed."""
    report.heading(text="Days dropped from the bands", level=3)
    missing_prev2 = [d for d in sets.error_days if d not in prev2]
    report.add(
        f"Forecast-error band days without a `previous_day2` temperature (so they cannot enter a "
        f"temperature-matched band, but stay in the all-days band): {len(missing_prev2)}, from "
        f"{min(missing_prev2)} to {max(missing_prev2)}."
        if missing_prev2
        else "Every forecast-error band day has a `previous_day2` temperature."
    )
    checks = (
        ("07:00-12:00", "ndf_err_mean", sets.error_days),
        ("07:00-12:00", "tsdf_err_mean", sets.error_days),
        ("07:00-12:00", "wind_err_mean", sets.error_days),
        ("07:00-12:00", "wind_outturn_mean", sets.levels_days),
        ("07:00-12:00", "melngc_min", sets.levels_days),
        ("07:00-12:00", "lolp_dm_min", sets.levels_days),
        ("07:00-12:00", "ic:ALL", sets.levels_days),
    )
    rows: list[dict[str, object]] = []
    for window, metric, days in checks:
        present = set(
            day_long.filter(
                (pl.col("window") == window)
                & (pl.col("metric") == metric)
                & pl.col("value").is_not_null()
            )["key"].to_list()
        )
        dropped = [d for d in days if d not in present]
        rows.append(
            {
                "window": window,
                "metric": metric,
                "band_days": len(days),
                "dropped": len(dropped),
                "dropped_days": ", ".join(str(d) for d in dropped),
            }
        )
    report.table(
        title="Band days with no value for a metric (descriptive)",
        frame=pl.DataFrame(rows),
        name="dropped_days",
    )


def distinct_windows(*, notices: pl.DataFrame) -> list[Window]:
    """Return the windows of every notice, every notice day's hull, and 07:00-12:00."""
    found: dict[str, Window] = {}
    for row in notices.iter_rows(named=True):
        window = window_of(start=row["period_start"], end=row["period_end"])
        found[window.key] = window
    for hull in hull_windows(notices=notices).values():
        found[hull.key] = hull
    morning = Window(start_min=7 * 60, end_min=12 * 60)
    found[morning.key] = morning
    return sorted(found.values(), key=lambda w: (w.start_min, w.end_min))


def hull_windows(*, notices: pl.DataFrame) -> dict[date, Window]:
    """Return, for each notice day, the window from its earliest period start to its latest end."""
    out: dict[date, Window] = {}
    for day in sorted(set(notices["day"].to_list())):
        sub = notices.filter(pl.col("day") == day)
        starts: list[datetime] = sub["period_start"].to_list()
        ends: list[datetime] = sub["period_end"].to_list()
        out[day] = window_of(start=min(starts), end=max(ends))
    return out


def flow_window_long(*, flows: pl.DataFrame, window: Window) -> pl.DataFrame:
    """Return the mean flow of each operator group over a window, per day, as long rows."""
    sub = flows.filter((clock_minutes() >= window.start_min) & (clock_minutes() < window.end_min))
    return (
        sub.group_by(pl.col("start_time").dt.date().alias("key"), "group")
        .agg(pl.col("flow").count().alias("n"), pl.col("flow").mean().alias("value"))
        .with_columns(
            value=pl.when(pl.col("n") == window.half_hours).then(pl.col("value")).otherwise(None),
            metric=pl.format("ic:{}", pl.col("group")),
            window=pl.lit(window.key),
        )
        .select("key", "window", "metric", "value")
    )


def load_flows(*, report: Report) -> pl.DataFrame:
    """Load the half-hourly net flow (positive = import to GB) by operator group, and in total."""
    raw, _ = load(name="interconnectors")
    raw = raw.with_columns(
        code=pl.col("interconnector_name").replace_strict(INTERCONNECTOR_CODES)
    ).with_columns(
        rating=pl.col("code").replace_strict(INTERCONNECTOR_RATING_MW, return_dtype=pl.Float64),
        group=pl.col("code").replace_strict(GROUP_OF),
    )
    too_big = raw.filter(pl.col("generation").abs() > pl.col("rating") * RATING_TOLERANCE)
    report.problem(
        text=(
            f"`interconnectors`: {too_big.height} half-hour values exceed the interconnector's "
            f"nominal rating by more than {int((RATING_TOLERANCE - 1) * 100)}% (for example "
            "INTVKL 2,480 MW against a 1,400 MW rating). They are set to null, so a group's "
            "flow is null for that half-hour, and any day whose window contains it drops out "
            "of that group's band."
        )
    )
    raw = raw.with_columns(
        flow=pl.when(pl.col("generation").abs() > pl.col("rating") * RATING_TOLERANCE)
        .then(None)
        .otherwise(pl.col("generation").cast(pl.Float64))
    )
    grouped = raw.group_by("start_time", "group").agg(
        pl.col("flow").sum().alias("flow"), pl.col("flow").null_count().alias("nulls")
    )
    grouped = grouped.with_columns(
        flow=pl.when(pl.col("nulls") > 0).then(None).otherwise(pl.col("flow"))
    ).select("start_time", "group", "flow")
    total = (
        grouped.group_by("start_time")
        .agg(pl.col("flow").sum().alias("flow"), pl.col("flow").null_count().alias("nulls"))
        .with_columns(
            flow=pl.when(pl.col("nulls") > 0).then(None).otherwise(pl.col("flow")),
            group=pl.lit("ALL"),
        )
        .select("start_time", "group", "flow")
    )
    return pl.concat([grouped, total]).sort("group", "start_time")


# ---------------------------------------------------------------------------------------------
# Part B
# ---------------------------------------------------------------------------------------------


def notice_stats(*, ctx: Context, at: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Aggregate each notice's period, with forecasts read at the notice's cutoff or end time.

    Returns:
        The wide stats (`key` is the notice id) and the half-hourly table behind them.
    """
    half, hourly = build_tables(
        series=ctx.series,
        half_hourly_targets=notice_targets(notices=ctx.notices, step=HALF_HOUR, at=at),
        hourly_targets=notice_targets(notices=ctx.notices, step=HOUR, at=at),
        offset=ctx.offset,
    )
    wides: list[pl.DataFrame] = []
    for row in ctx.notices.iter_rows(named=True):
        if row[at] is None:
            continue
        window = window_of(start=row["period_start"], end=row["period_end"])
        wides.append(
            window_stats(
                half=half.filter(pl.col("key") == row["notice_id"]),
                hourly=hourly.filter(pl.col("key") == row["notice_id"]),
                window=window,
                restrict=False,
            )
        )
    return pl.concat(wides), half


def part_b(*, ctx: Context, remit: pl.DataFrame, fou: pl.DataFrame) -> pl.DataFrame:
    """Write Part B and contrast (f): the inputs at each notice's cutoff against the levels band.

    Returns:
        The wide stats of each notice at its cutoff.
    """
    report = ctx.report
    report.heading(text="Part B: inputs at each notice's issue cutoff (contrast (f), planned)")
    report.add(
        "Each notice's period is read at the notice's cutoff (the earlier of the stated and "
        "published times). The band is the levels band (weekdays from 1 November 2025 to 4 "
        "December 2026, without holidays or notice days) read at 12:00 UTC on D-1, over the same "
        "clock window. A notice's vintage can therefore differ from the band's: a notice issued "
        "at 04:15 on day D sees newer forecasts than the band's D-1 12:00 vintage. Temperature "
        "matching uses ERA5 (for 7 and 8 December ERA5 is not yet published, so "
        "`previous_day2` stands in)."
    )
    levels_t, errors_t = notice_temperatures(ctx=ctx)
    temperature = load_temperature()
    report.table(
        title="Temperature of each notice day (descriptive)",
        frame=temperature_table(ctx=ctx, temperature=temperature),
        name="notice_day_temperature",
    )
    wide, _ = notice_stats(ctx=ctx, at="cutoff")
    save(frame=wide, name="notice_stats_at_cutoff")
    forecast_long = long_stats(wide=wide).filter(
        pl.col("metric").is_in(list(FORECAST_LEVEL_METRICS))
    )
    forecast_subjects = forecast_long.rename({"key": "subject"}).select(
        "subject", "window", "metric", "value"
    )
    first = ctx.notices.filter(pl.col("cutoff") == pl.col("cutoff").min().over("day"))
    remit_subjects = remit_long(
        remit=remit,
        subjects=[
            (
                row["notice_id"],
                row["cutoff"],
                row["period_start"],
                row["period_end"],
                row["window"],
            )
            for row in ctx.notices.iter_rows(named=True)
        ],
    ).rename({"key": "subject"})
    targets = pl.DataFrame(
        [(f"FOU {r['day']}", r["day"], r["cutoff"]) for r in first.iter_rows(named=True)],
        schema={"key": pl.String, "day": pl.Date, "cutoff": UTC_DATETIME},
        orient="row",
    )
    fou_values, fou_issue = fou_long(fou=fou, targets=targets)
    report.table(
        title="FOU2T14D issue used for each notice day (the latest at the day's first cutoff)",
        frame=fou_issue.sort("key"),
        name="fou_issue_notice_days",
    )
    fou_subjects = fou_values.rename({"key": "subject"})
    fou_temps = {f"FOU {r['day']}": levels_t[r["notice_id"]] for r in first.iter_rows(named=True)}
    combined_t = (levels_t | fou_temps, errors_t)
    subjects = pl.concat([forecast_subjects, remit_subjects, fou_subjects]).select(
        "subject", "window", "metric", "value"
    )
    ranked = rank_with(ctx=ctx, subjects=subjects, temperatures=combined_t)
    ranked = ranked.join(
        ctx.notices.select(pl.col("notice_id").alias("subject"), "day", "shortfall_mw", "cutoff"),
        on="subject",
        how="left",
    )
    save(frame=ranked, name="part_b_ranks")
    for title, mask in (
        ("Part B, contrast (f), forecasts and margins", ~pl.col("metric").str.contains(":")),
        (
            "Part B, contrast (f), REMIT unavailable MW by fuel",
            pl.col("metric").str.starts_with("remit:"),
        ),
        (
            "Part B, contrast (f), FOU2T14D usable output by fuel",
            pl.col("metric").str.starts_with("fou:"),
        ),
    ):
        report.table(title=title + " (planned)", frame=ranked.filter(mask).drop("day", "cutoff"))
    report.add(
        "REMIT bands hold only the days from 1 November 2026, because the REMIT listing covers "
        "events that overlap 1 November to 12 December 2026 (earlier winters would show too "
        "little unavailability). `M_all` shows the count."
    )
    return wide


# ---------------------------------------------------------------------------------------------
# Part C
# ---------------------------------------------------------------------------------------------


def part_c(*, ctx: Context, remit: pl.DataFrame, first_wide: pl.DataFrame) -> None:
    """Write Part C: the changes until the end, and the outturn against the forecasts."""
    report = ctx.report
    report.heading(text="Part C: changes until cancellation, and outturn against forecast")
    end_wide, _ = notice_stats(ctx=ctx, at="end_time")
    save(frame=end_wide, name="notice_stats_at_end")
    keyed = ctx.notices.select("notice_id", "shortfall_mw", "end_method", "cutoff", "end_time")
    rows: list[dict[str, object]] = []
    for notice in keyed.iter_rows(named=True):
        key = notice["notice_id"]
        if notice["end_time"] is None:
            rows.append({"notice_id": key, "end_method": notice["end_method"]})
            continue
        before = first_wide.filter(pl.col("key") == key).row(0, named=True)
        after = end_wide.filter(pl.col("key") == key).row(0, named=True)
        row: dict[str, object] = {
            "notice_id": key,
            "shortfall_mw": notice["shortfall_mw"],
            "end_method": notice["end_method"],
            "hours_to_end": (notice["end_time"] - notice["cutoff"]).total_seconds() / 3600,
        }
        for metric in CHANGE_METRICS:
            first_value, end_value = before[metric], after[metric]
            row[f"{metric}_first"] = first_value
            row[f"{metric}_change"] = (
                None if first_value is None or end_value is None else end_value - first_value
            )
        rows.append(row)
    change = pl.DataFrame(rows, infer_schema_length=None)
    notice_rows = list(ctx.notices.iter_rows(named=True))
    remit_first = remit_long(
        remit=remit,
        subjects=[
            (r["notice_id"], r["cutoff"], r["period_start"], r["period_end"], r["window"])
            for r in notice_rows
        ],
    ).filter(pl.col("metric") == "remit:TOTAL")
    remit_end = remit_long(
        remit=remit,
        subjects=[
            (r["notice_id"], r["end_time"], r["period_start"], r["period_end"], r["window"])
            for r in notice_rows
            if r["end_time"] is not None
        ],
    ).filter(pl.col("metric") == "remit:TOTAL")
    remit_change = (
        remit_first.rename({"value": "first"})
        .join(remit_end.rename({"value": "end"}), on=["key", "window", "metric"])
        .select(
            pl.col("key").alias("notice_id"),
            remit_total_first=pl.col("first"),
            remit_total_change=pl.col("end") - pl.col("first"),
        )
    )
    change = change.join(remit_change, on="notice_id", how="left")
    mw_metrics = [f"{m}_change" for m in CHANGE_METRICS if m != "lolp_max"] + ["remit_total_change"]
    flagged = [
        ", ".join(
            name.removesuffix("_change")
            for name in mw_metrics
            if row.get(name) is not None
            and row.get("shortfall_mw") is not None
            and abs(float(row[name])) >= 0.5 * float(row["shortfall_mw"])
        )
        for row in change.iter_rows(named=True)
    ]
    change = change.with_columns(
        moved_at_least_half_the_shortfall=pl.Series(flagged, dtype=pl.String)
    )
    report.add(
        "Each input of each notice is read over the notice's period at the notice's cutoff "
        "(`_first`) and at the notice's end time; `_change` is the end value minus the first "
        "value. The REMIT columns are total unavailable MW of the events that overlap the "
        "period. `moved_at_least_half_the_shortfall` lists the MW inputs whose absolute change "
        "is at least half the notice's stated shortfall (a rule of thumb, not NESO's "
        "calculation, which is not public)."
    )
    report.table(
        title="Part C, how each input changed between first issue and the end (exploratory)",
        frame=change.sort("notice_id"),
        name="part_c_changes",
    )
    errors_at_cutoff = first_wide.select(
        pl.col("key").alias("notice_id"),
        "window",
        demand_error_mw=pl.col("ndf_err_mean"),
        transmission_demand_error_mw=pl.col("tsdf_err_mean"),
        wind_error_mw=pl.col("wind_err_mean"),
        wind_outturn_mw=pl.col("wind_outturn_mean"),
        windfor_mw=pl.col("windfor_mean"),
        indo_mw=pl.col("indo_mean"),
    )
    report.table(
        title=(
            "Part C, outturn minus forecast over each notice period, forecast read at the "
            "notice's cutoff (exploratory)"
        ),
        frame=errors_at_cutoff.sort("notice_id"),
        name="part_c_outturn_vs_cutoff_forecast",
    )
    temperatures = notice_temperatures(ctx=ctx)
    planned_ids = ctx.notices.filter(pl.col("day").is_in(DEC_DAYS))["notice_id"].to_list()
    error_subjects = subjects_from_day_long(
        ctx=ctx, metrics=sorted(ERROR_METRICS), notices=ctx.notices
    )
    ranked = rank_with(ctx=ctx, subjects=error_subjects, temperatures=temperatures)
    split_by_status(
        report=report,
        title="Part C, contrasts (a) and (b): forecast error over the notice window",
        rows=ranked,
        status=pl.when(
            pl.col("subject").is_in(planned_ids)
            & (pl.col("window") == "07:00-12:00")
            & pl.col("metric").is_in(["ndf_err_mean", "tsdf_err_mean", "wind_err_mean"])
        )
        .then(pl.lit("planned"))
        .otherwise(pl.lit("exploratory")),
        name="part_c_error_ranks",
        note=(
            "Error is outturn minus forecast (MW), the mean over the notice window. The band is "
            "the forecast-error band at 12:00 UTC on D-1; the temperature is `previous_day2`. "
            "Positive demand error: demand above forecast. Negative wind error: wind below "
            "forecast. `n_below_all` counts band days with a smaller (more negative) error."
        ),
    )
    level_subjects = subjects_from_day_long(
        ctx=ctx, metrics=list(OUTTURN_LEVEL_METRICS), notices=ctx.notices
    )
    ranked_levels = rank_with(ctx=ctx, subjects=level_subjects, temperatures=temperatures)
    split_by_status(
        report=report,
        title="Part C, contrast (c): outturn level over the notice window against the levels band",
        rows=ranked_levels,
        status=pl.when(
            pl.col("subject").is_in(planned_ids)
            & (pl.col("window") == "07:00-12:00")
            & (pl.col("metric") == "wind_outturn_mean")
        )
        .then(pl.lit("planned"))
        .otherwise(pl.lit("exploratory")),
        name="part_c_outturn_level_ranks",
        note=(
            "Wind outturn is `AGWS` onshore plus offshore (MW, mean over the window, at the "
            "scanned label offset); demand is `INDO` and `ITSDO`. Contrast (c) compares wind "
            "outturn with the levels band here and with the November notice days in Part E."
        ),
    )


# ---------------------------------------------------------------------------------------------
# Part D
# ---------------------------------------------------------------------------------------------

EMERGENCY_WINDOWS: Final[tuple[tuple[Window, int], ...]] = (
    (Window(start_min=12 * 60 + 30, end_min=14 * 60), 12 * 60),
    (Window(start_min=17 * 60, end_min=18 * 60), 16 * 60 + 30),
)
"""The two emergency-assistance windows of 7 December and the start of the half-hour before each."""


def flow_changes(*, flows: pl.DataFrame, window: Window, base_min: int) -> pl.DataFrame:
    """Return each day's and group's mean flow over the window minus the preceding half-hour."""
    base = flows.filter(clock_minutes() == base_min).select(
        pl.col("start_time").dt.date().alias("key"), "group", pl.col("flow").alias("base")
    )
    inside = (
        flows.filter((clock_minutes() >= window.start_min) & (clock_minutes() < window.end_min))
        .group_by(pl.col("start_time").dt.date().alias("key"), "group")
        .agg(pl.col("flow").count().alias("n"), pl.col("flow").mean().alias("mean"))
        .filter(pl.col("n") == window.half_hours)
    )
    return inside.join(base, on=["key", "group"]).select(
        "key", "group", change_mw=pl.col("mean") - pl.col("base")
    )


def part_d(*, ctx: Context, flows: pl.DataFrame) -> None:
    """Write Part D: interconnector steps in the two emergency-assistance windows."""
    report = ctx.report
    report.heading(text="Part D: interconnector flows by neighbouring system operator")
    report.add(
        "Flows are net import to Great Britain (positive = import). The step of a group over a "
        "window is the mean flow in the window minus the flow in the half-hour before the "
        "window. The emergency-assistance requests of 7 December said GB net flow would "
        "decrease by 500 MW, so a matching step is about -500 MW; both signs are checked. "
        "The band is every comparison day of the forecast-error band, read at the same clock "
        "windows. The rule from the plan: a group is consistent with the request only if it "
        "alone ranks beyond all comparison days in the window and matches 500 MW within 100 MW."
    )
    day = DEC_DAYS[0]
    rows: list[dict[str, object]] = []
    for window, base_min in EMERGENCY_WINDOWS:
        changes = flow_changes(flows=flows, window=window, base_min=base_min)
        band = changes.filter(pl.col("key").is_in(list(ctx.days.error_days)))
        subject = changes.filter(pl.col("key") == day)
        for group, value in subject.select("group", "change_mw").iter_rows():
            if value is None:
                continue
            values = band.filter(pl.col("group") == group)["change_mw"].drop_nulls().to_list()
            if not values:
                continue
            below = sum(1 for v in values if v < value)
            above = sum(1 for v in values if v > value)
            rows.append(
                {
                    "window": window.key,
                    "group": group,
                    "step_mw": value,
                    "n_below": below,
                    "n_above": above,
                    "M": len(values),
                    "band_min": min(values),
                    "band_median": float(median(values)),
                    "band_max": max(values),
                    "within_100_of_minus_500": abs(value + EMERGENCY_MW) <= EMERGENCY_TOLERANCE_MW,
                    "beyond_all_low": value < min(values),
                    "within_100_of_plus_500": abs(value - EMERGENCY_MW) <= EMERGENCY_TOLERANCE_MW,
                    "beyond_all_high": value > max(values),
                }
            )
    table = pl.DataFrame(rows).with_columns(
        satisfies_rule=(
            (pl.col("within_100_of_minus_500") & pl.col("beyond_all_low"))
            | (pl.col("within_100_of_plus_500") & pl.col("beyond_all_high"))
        )
        & (pl.col("group") != "ALL")
    )
    report.table(
        title="Part D, contrast (d): step of each group on 7 December (planned)",
        frame=table,
        name="part_d_steps",
    )
    verdicts: list[str] = []
    satisfied: list[set[str]] = []
    for window, _ in EMERGENCY_WINDOWS:
        groups = set(
            table.filter((pl.col("window") == window.key) & pl.col("satisfies_rule"))[
                "group"
            ].to_list()
        )
        satisfied.append(groups)
        verdicts.append(f"{window.key}: {', '.join(sorted(groups)) if groups else 'no group'}")
    both = satisfied[0] & satisfied[1]
    consistent = len(satisfied[0]) == 1 and satisfied[0] == satisfied[1]
    report.add(
        "Groups that satisfy the rule, by window: "
        + "; ".join(verdicts)
        + ". "
        + (
            f"Exactly one group, {', '.join(sorted(both))}, satisfies the rule in both windows."
            if consistent
            else "No single group satisfies the rule in both windows alone, so the public data "
            "do not identify the requester."
        )
    )
    notice_subjects = subjects_from_day_long(
        ctx=ctx,
        metrics=[f"ic:{g}" for g in sorted({*GROUP_OF.values(), "ALL"})],
        notices=ctx.notices,
    )
    ranked = rank_with(ctx=ctx, subjects=notice_subjects, temperatures=notice_temperatures(ctx=ctx))
    report.table(
        title="Part D, flows over each notice window, levels band (exploratory)",
        frame=ranked,
        name="part_d_flows_at_notice_hours",
    )
    report.add(
        "These flows follow the notice and partly respond to it, so the table is descriptive."
    )


# ---------------------------------------------------------------------------------------------
# Part E
# ---------------------------------------------------------------------------------------------

PART_E_METRICS: Final[tuple[str, ...]] = (
    "ndf_mean",
    "windfor_mean",
    "wind_outturn_mean",
    "indo_mean",
    "melngc_min",
    "lolp_dm_min",
    "lolp_max",
    "ndf_err_mean",
    "wind_err_mean",
    "fou:TOTAL_GENERATION",
    "fou:WIND",
    "fou:CCGT",
    "fou:NUCLEAR",
    "fou:TOTAL_INTERCONNECTORS",
    "remit:TOTAL",
)


def part_e(*, ctx: Context) -> None:
    """Write Part E and contrast (e): the notice days against each other and against the bands."""
    report = ctx.report
    report.heading(text="Part E: the five November notice days against 7 and 8 December")
    hulls = hull_windows(notices=ctx.notices)
    report.add(
        "Each notice day is read over the span from its earliest notice period start to its "
        "latest period end, at 12:00 UTC on D-1 for every day. The windows: "
        + "; ".join(f"{day}: {window.key}" for day, window in hulls.items())
        + ". For each day the other November notice days are read over the same window "
        "(`n_below_nov`, `n_above_nov`, `M_nov`, `nov_min`, `nov_max`; the day itself is "
        "excluded). `_band` columns rank against the comparison days that have no notice (the "
        "levels band, or the forecast-error band for the error metrics). `_both` columns rank "
        "against the band plus the other November notice days. Temperature is not matched here."
    )
    long = ctx.day_long
    out_rows: list[dict[str, object]] = []
    for day, window in hulls.items():
        sub = long.filter(
            pl.col("window").is_in([window.key, "daily"])
            & pl.col("metric").is_in(list(PART_E_METRICS))
        )
        for metric in PART_E_METRICS:
            mine = sub.filter((pl.col("key") == day) & (pl.col("metric") == metric))["value"]
            value = mine[0] if mine.len() else None
            is_error = metric in ERROR_METRICS
            band_days = ctx.days.error_days if is_error else ctx.days.levels_days
            if metric.startswith("remit:"):
                band_days = tuple(d for d in band_days if d >= date(2026, 11, 1))
            others = [d for d in NOV_NOTICE_DAYS if d != day]
            metric_rows = sub.filter(pl.col("metric") == metric)
            band_values = (
                metric_rows.filter(pl.col("key").is_in(list(band_days)))["value"]
                .drop_nulls()
                .to_list()
            )
            nov_values = (
                metric_rows.filter(pl.col("key").is_in(others))["value"].drop_nulls().to_list()
            )
            row: dict[str, object] = {
                "day": day,
                "window": window.key,
                "metric": metric,
                "value": value,
            }
            if value is not None:
                row |= {
                    "n_below_band": sum(1 for v in band_values if v < value),
                    "n_above_band": sum(1 for v in band_values if v > value),
                    "M_band": len(band_values),
                    "n_below_nov": sum(1 for v in nov_values if v < value),
                    "n_above_nov": sum(1 for v in nov_values if v > value),
                    "M_nov": len(nov_values),
                    "nov_min": min(nov_values) if nov_values else None,
                    "nov_max": max(nov_values) if nov_values else None,
                    "n_below_both": sum(1 for v in [*band_values, *nov_values] if v < value),
                    "n_above_both": sum(1 for v in [*band_values, *nov_values] if v > value),
                    "M_both": len(band_values) + len(nov_values),
                }
            out_rows.append(row)
    table = pl.DataFrame(out_rows, infer_schema_length=None)
    split_by_status(
        report=report,
        title="Part E, contrast (e): each driver on each notice day",
        rows=table,
        status=pl.when(pl.col("day").is_in(DEC_DAYS))
        .then(pl.lit("planned"))
        .otherwise(pl.lit("exploratory")),
        name="part_e",
        note=(
            "Rows for 7 and 8 December are the planned contrast (e); rows for the November "
            "days are exploratory context."
        ),
    )


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------


def add_notice_columns(*, notices: pl.DataFrame) -> pl.DataFrame:
    """Add the clock window key of each notice's period."""
    keys = [
        window_of(start=row["period_start"], end=row["period_end"]).key
        for row in notices.iter_rows(named=True)
    ]
    return notices.with_columns(window=pl.Series(keys, dtype=pl.String))


def run() -> None:
    """Run the analysis and write the report."""
    started = time.monotonic()
    report = Report()
    report.add(
        "# NESO December 2026 supply alerts: analysis report",
        "Written by `studies/neso_dec_2026_alerts/analyse.py` (plan version 3.2). Every timestamp "
        "is UTC. Contains BMRS data © Elexon Limited copyright and database right 2026. "
        "Temperature: Open-Meteo (ERA5 reanalysis and Previous Runs), CC BY 4.0. "
        "Tables headed (planned) are the contrasts (a) to (f) written into the plan before any "
        "result existed. Tables headed (exploratory) are everything else. There is no "
        'multiple-comparison correction. A rank reads: "larger than `n_below` of `M` days" and '
        '"smaller than `n_above` of `M` days" (ties count as neither); the band is every '
        "comparison day (`_all`) or the 40 comparison days nearest in daily mean GB temperature "
        "(`_near`, with the largest temperature gap `max_gap_c`). A band day enters a metric's "
        "band only if the day has that metric, so `M` can differ between metrics.",
        "{{PROBLEMS}}",
    )
    notices, _cancellations = build_notices(report=report)
    notices = add_notice_columns(notices=notices)
    part_a(report=report, notices=notices)
    report.heading(text="Comparison days and forecast selection")
    sets = build_day_sets(notices=notices, report=report)
    temperature = load_temperature()
    era5, prev1, prev2 = temperature_maps(temperature=temperature)
    del prev1
    series = load_series(report=report)
    offset = scan_wind_offset(series=series, days=sets.error_days, report=report)
    remit = load_remit(report=report)
    fou = load_fou()
    flows = load_flows(report=report)
    day_long = build_day_long(
        series=series,
        notices=notices,
        days=sets,
        offset=offset,
        remit=remit,
        fou=fou,
        flows=flows,
        report=report,
    )
    report.problem(
        text=(
            "Temperature: `era5_mean_c` is missing for 5 to 12 December 2026 (ERA5 trails real "
            "time by about 5 days), so the levels-band temperature of 7 and 8 December is the "
            "`previous_day2` forecast (rms difference from ERA5 0.69 degC in the validation). "
            "`previous_day2` starts in February 2024, so forecast-error nearest-40 bands lose "
            "the days before then (their count is the difference between `M_all` and the band "
            "size)."
        )
    )
    dropped_days_section(day_long=day_long, sets=sets, prev2=prev2, report=report)
    report.problem(
        text=(
            "`INDO` and `ITSDO` are initial outturn, and national demand excludes embedded wind "
            "and solar, so a miss in embedded generation appears as a demand error. The study "
            "reads no embedded forecast, so it cannot separate the two."
        )
    )
    ctx = Context(
        report=report,
        series=series,
        notices=notices,
        days=sets,
        offset=offset,
        era5=era5,
        prev2=prev2,
        day_long=day_long,
    )
    first_wide = part_b(ctx=ctx, remit=remit, fou=fou)
    part_c(ctx=ctx, remit=remit, first_wide=first_wide)
    part_d(ctx=ctx, flows=flows)
    part_e(ctx=ctx)
    elapsed = time.monotonic() - started
    problems = "\n".join(f"{i}. {text}" for i, text in enumerate(report.problems, start=1))
    text = "\n".join(report.lines).replace(
        "{{PROBLEMS}}", "## Data problems\n\n" + problems + f"\n\nRun time: {elapsed:.0f} s."
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text)
    print(f"Wrote {REPORT_PATH} in {elapsed:.0f} s")


if __name__ == "__main__":
    run()
