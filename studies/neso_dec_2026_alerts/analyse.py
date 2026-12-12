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
import re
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

RESULTS_DIR: Final[Path] = STUDIES_DATA_DIR.joinpath("neso_dec_2026_alerts", "results")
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
LONG_TERM_END: Final[date] = date(2030, 1, 1)
"""A REMIT event that ends on or after this day is a closure or pre-commissioning, not an outage."""

DEC_DAYS: Final[tuple[date, date]] = (date(2026, 12, 7), date(2026, 12, 8))
NOV_NOTICE_DAYS: Final[tuple[date, ...]] = (
    date(2026, 11, 9),
    date(2026, 11, 24),
    date(2026, 11, 25),
    date(2026, 11, 26),
    date(2026, 11, 27),
)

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
    ("tsdf_minus_ndf_mean", "tsdf_minus_ndf", "mean"),
    ("implied_mel_ndf_mean", "implied_mel_ndf", "mean"),
    ("implied_mel_tsdf_mean", "implied_mel_tsdf", "mean"),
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
    "tsdf_minus_ndf_mean",
    "implied_mel_ndf_mean",
    "implied_mel_tsdf_mean",
)
PLANNED_F_METRICS: Final[frozenset[str]] = frozenset(
    {
        "ndf_mean",
        "windfor_mean",
        "melngc_min",
        "melngc_mean",
        "lolp_dm_min",
        "lolp_dm_mean",
        "lolp_max",
    }
)
"""The inputs that `PLAN.md` names for contrast (f), apart from the REMIT and FOU2T14D rows."""
POST_HOC_METRICS: Final[frozenset[str]] = frozenset({"tsdf_minus_ndf_mean"})
METRIC_FIRST_DAY: Final[dict[str, date]] = {"fou:OTHER": date(2026, 11, 1)}
"""Metrics whose band starts later than the levels band, because the data's category changed."""
TSDF_LABEL: Final[str] = "transmission demand including exports, pumping and station load"
WIND_NOTE: Final[str] = (
    "Wind error is outturn after curtailment minus forecast: `AGWS` is metered output and falls "
    "when wind is constrained off, so a negative wind error can be curtailment as well as a "
    "forecast miss. `WINDFOR` is within 2% of `AGWS` onshore plus offshore wind and 12% above "
    "`FUELHH` wind, so it is not limited to the wind farms metered in the Balancing Mechanism. "
    "Wind MW is quoted relative to the band median (`value_minus_median_all`)."
)
TSDF_NOTE: Final[str] = (
    f"`tsdf_*` columns and `ITSDO` are {TSDF_LABEL}. They are not comparable with national "
    "demand (`ndf_*`, `INDO`), so they are exploratory and left out of the demand contrasts."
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


CMN_DATE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:Commencement time of notice\s*:|originally active from)"
    r"\s*\d\d:\d\d on (\d\d)/(\d\d)/(\d{4})"
)
"""The commencement date of a Capacity Market Notice, in its active and cancelled forms."""


def capacity_market_notice_days(*, warnings: pl.DataFrame) -> tuple[date, ...]:
    """Return the days on which a Capacity Market Notice commenced, from the warnings feed."""
    days: set[date] = set()
    rows = warnings.filter(pl.col("warning_type") == "CAPACITY MARKET NOTICE")
    for text in rows["warning_text"].to_list():
        match = CMN_DATE_PATTERN.search(text)
        if match is None:
            raise ValueError(f"unparsed Capacity Market Notice: {text[:120]}")
        days.add(date(int(match.group(3)), int(match.group(2)), int(match.group(1))))
    return tuple(sorted(days))


def build_notices(*, report: Report) -> tuple[pl.DataFrame, pl.DataFrame, tuple[date, ...]]:
    """Parse the notices and cancellations, and attach each notice's cutoff and end.

    The cutoff is the earlier of the stated issue time and the publish time. A notice ends at
    the cutoff of the first later notice for the same period (a reissue); failing that, at the
    cancellation with the same period; failing that, at the first later notice for a shorter
    period inside it (a replacement that no message announces); failing that, at the first later
    cancellation whose period overlaps. The method is recorded in `end_method`.

    Args:
        report: The report that the parsing notes are written to.

    Returns:
        The notices of 1 November to 11 December 2026 with one row per notice, the
        cancellations, and the days of any earlier notice found in the warnings of the winters.
    """
    warnings, _ = load(name="SYSWARN")
    notices, cancellations, failures = parse_warnings(df=warnings)
    if failures:
        raise ValueError(f"unparsed notices: {failures}")
    study_start = utc(day=date(2026, 11, 1))
    earlier_days = tuple(
        sorted(set(notices.filter(pl.col("period_start") < study_start)["period_start"].dt.date()))
    )
    notices = notices.filter(pl.col("period_start") >= study_start)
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
        reissues = [
            other
            for other in notice_rows
            if other["publish_time"] > row["publish_time"]
            and (other["period_start"], other["period_end"])
            == (row["period_start"], row["period_end"])
        ]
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
        if reissues:
            first = min(reissues, key=lambda o: o["cutoff"])
            end = {
                "end_time": first["cutoff"],
                "end_method": "superseded by a reissue for the same period",
                "cancel_published": None,
                "cancel_stated": None,
            }
        elif exact:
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
    superseded = notices.filter(pl.col("end_method").str.starts_with("superseded")).height
    inferred = notices.filter(pl.col("end_method").str.contains("inferred")).height
    none = notices.filter(pl.col("end_method") == "none").height
    report.problem(
        text=(
            f"`SYSWARN`: {superseded} of {notices.height} notices are superseded by a later "
            "notice for the same period, and their end time is that reissue's cutoff. "
            f"{inferred + none} more have no cancellation message for exactly their period "
            f"({none} have no end at all). A later notice for a shorter period replaces such a "
            f"notice without a message. The end time of {inferred} of them is inferred from the "
            "first later shorter notice or the first overlapping cancellation (column "
            "`end_method`). Part C's changes until the end are exploratory."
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
    cmn_days = capacity_market_notice_days(warnings=warnings)
    report.add(
        "Earlier Electricity Margin Notices in the warnings of the three winters (found because "
        "`SYSWARN` is fetched for every winter window): "
        + (", ".join(str(day) for day in earlier_days) if earlier_days else "none")
        + ". Days with a Capacity Market Notice in the same warnings (the commencement date of "
        "each notice): "
        + (", ".join(str(day) for day in cmn_days) if cmn_days else "none")
        + ". Both kinds of day are removed from the comparison days."
    )
    return notices, cancellations, tuple(sorted(set(earlier_days) | set(cmn_days)))


def part_a(*, report: Report, notices: pl.DataFrame) -> None:
    """Write Part A: the table of every notice."""
    report.heading(text="Part A: every Electricity Margin Notice, 1 November to 11 December 2026")
    report.add(
        "Times are UTC (equal to UK local time on these dates). `cutoff` is the earlier of the "
        "stated issue time and the publish time. `end_time` is the earlier of the stated and the "
        "published time of the cancellation, or the inferred end named in `end_method`. "
        "Descriptive; no contrast."
    )
    own = notices.filter(pl.col("end_method") == "cancellation of the same period")
    without = notices.filter(pl.col("end_method") != "cancellation of the same period")
    report.add(
        f"{without.height} of the {notices.height} notices have no cancellation message of "
        "their own for exactly their period: "
        + ", ".join(without["notice_id"].to_list())
        + f". {without.filter(pl.col('end_method').str.starts_with('superseded')).height} of "
        "them end at a reissue for the same period and "
        f"{without.filter(pl.col('end_method').str.contains('inferred')).height} have an "
        f"inferred end. The other {own.height} each have a cancellation message for exactly "
        "their period."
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


def build_day_sets(
    *, notices: pl.DataFrame, earlier_notice_days: Sequence[date], report: Report
) -> DaySets:
    """Build the comparison-day sets and report how many days each excludes."""
    notice_days = tuple(sorted(set(notices["day"].to_list())))
    removed_notice_days = set(notice_days) | set(earlier_notice_days)
    candidates: list[date] = []
    for first, last in WINTER_WINDOWS:
        cursor = first
        while cursor <= min(last, LAST_BAND_DAY):
            candidates.append(cursor)
            cursor += timedelta(days=1)
    counts = {"weekdays": 0, "holiday": 0, "christmas": 0, "notice": 0}
    kept: list[date] = []
    removed: list[date] = []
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
        elif day in removed_notice_days:
            counts["notice"] += 1
            removed.append(day)
        else:
            kept.append(day)
    levels = [day for day in kept if day >= LEVELS_FIRST_DAY]
    report.add(
        f"Weekdays from November to February in the three winters and 1 November to "
        f"{LAST_BAND_DAY}: {counts['weekdays']}. Excluded: {counts['holiday']} public "
        f"holidays (England, Wales, or Scotland), {counts['christmas']} days from 24 December "
        f"to 1 January, {counts['notice']} notice days. Forecast-error band: {len(kept)} days. "
        f"Levels band (from {LEVELS_FIRST_DAY}): {len(levels)} days. The holidays excluded: "
        + ", ".join(str(day) for day in sorted(HOLIDAYS))
        + ". The notice days removed from both bands (7 and 8 December 2026, the five November "
        "days, any earlier Electricity Margin Notice day, and any Capacity Market Notice day): "
        + ", ".join(str(day) for day in removed)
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
            "(scan above), so wind errors use that offset. `WINDFOR` is within 2% of `AGWS` "
            "onshore plus offshore wind and 12% above `FUELHH` wind, so it does not cover only "
            "the wind farms metered in the Balancing Mechanism. The wind error carries the "
            "remaining level difference (the mean difference column above)."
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

    Args:
        series: The published forecast and outturn series.
        half_hourly_targets: The half-hourly targets, each with its `key` and cutoff.
        hourly_targets: The hourly targets, each with its `key` and cutoff.
        offset: The offset applied to the cutoffs when the forecasts are read.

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
        .with_columns(
            ndf_abs_err=pl.col("ndf_err").abs(),
            tsdf_abs_err=pl.col("tsdf_err").abs(),
            tsdf_minus_ndf=pl.col("tsdf") - pl.col("ndf"),
            implied_mel_ndf=pl.col("melngc") + pl.col("ndf"),
            implied_mel_tsdf=pl.col("melngc") + pl.col("tsdf"),
        )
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
    """Load the REMIT production unavailability messages with a per-message and per-asset key."""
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
        asset=pl.concat_str(
            pl.col("participant_id").fill_null(""),
            pl.col("asset_id").fill_null(""),
            pl.col("affected_unit").fill_null(""),
            separator="|",
        ),
        fuel=pl.col("fuel_type").fill_null("no fuel stated"),
        long_term=(
            (pl.col("event_end_time") >= utc(day=LONG_TERM_END))
            | pl.col("cause").fill_null("").str.to_lowercase().str.contains("station closure")
        ),
    )
    report.problem(
        text=(
            "`REMIT`: 34 message identifiers (`mrid`) are shared by unrelated messages about "
            "different assets, so a message is keyed on (`mrid`, participant, asset, unit). The "
            "latest revision is the highest `revision_number` among those published at or before "
            "the cutoff. Only `Active` revisions of `Production unavailability` events count. "
            "Events that end on or after 1 January 2030, or whose cause names a station closure, "
            "are dropped (permanent closures and pre-commissioning, not outages; the MW dropped "
            "is printed in Part B). Unavailable MW is the `unavailable_capacity` field as "
            "published (1,946 rows have normal minus available differing from it by more than "
            "1 MW; 38 rows have available above normal; 3 have negative capacities). Where several "
            "messages about one asset overlap a half-hour, the largest unavailable MW counts, "
            "and a window's value is the time-weighted mean of its half-hours. The outage "
            "profile is not used. Revisions whose event lies outside the listing window are "
            "missing for 49 messages, so the latest revision at a cutoff can be an older one."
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


def remit_by_fuel(
    *, state: pl.DataFrame, start: datetime, end: datetime, long_term: bool = False
) -> dict[str, float]:
    """Return the unavailable MW over [start, end) by fuel and in total.

    For each half-hour, an asset counts its largest unavailable MW among the messages that
    overlap the half-hour. The value of a window is the mean over its half-hours.

    Args:
        state: The active messages known at a cutoff.
        start: The window start.
        end: The window end.
        long_term: Whether to keep only the long-term events that the study drops (for the
            report of what was dropped) instead of only the other events.

    Returns:
        MW by `remit:<fuel>` and `remit:TOTAL`.
    """
    events = state.filter(pl.col("long_term") == long_term).select(
        "asset", "fuel", "unavailable_capacity", "event_start_time", "event_end_time"
    )
    starts = [start + HALF_HOUR * i for i in range((end - start) // HALF_HOUR)]
    steps = pl.DataFrame({"h_start": starts}, schema={"h_start": UTC_DATETIME})
    crossed = events.join(steps, how="cross").filter(
        (pl.col("event_start_time") < pl.col("h_start") + HALF_HOUR)
        & (pl.col("event_end_time").is_null() | (pl.col("event_end_time") > pl.col("h_start")))
    )
    per_asset = crossed.group_by("h_start", "asset", "fuel").agg(
        pl.col("unavailable_capacity").max()
    )
    by_fuel = per_asset.group_by("fuel").agg(pl.col("unavailable_capacity").sum())
    n_steps = len(starts)
    values = {f"remit:{row[0]}": round(float(row[1]) / n_steps, 6) for row in by_fuel.iter_rows()}
    values["remit:TOTAL"] = round(float(per_asset["unavailable_capacity"].sum()) / n_steps, 6)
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
    ).select(
        "key",
        "metric",
        "value",
        is_interconnector=pl.col("fuel_type").str.starts_with("INT"),
        in_total=~pl.col("fuel_type").is_in(["WIND", "OTHER"]),
    )
    totals = (
        by_fuel.filter(pl.col("in_total"))
        .group_by("key", "is_interconnector")
        .agg(pl.col("value").sum())
        .with_columns(
            metric=pl.when(pl.col("is_interconnector"))
            .then(pl.lit("fou:TOTAL_INTERCONNECTORS"))
            .otherwise(pl.lit("fou:TOTAL_EXCL_WIND_OTHER"))
        )
    )
    combined = pl.concat(
        [by_fuel.select("key", "metric", "value"), totals.select("key", "metric", "value")]
    ).with_columns(window=pl.lit("daily"))
    return combined.select("key", "window", "metric", "value").sort("key", "metric"), latest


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
        if key in allowed and key >= METRIC_FIRST_DAY.get(metric, date.min):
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
        row["value_minus_median_all"] = float(value) - float(median(everyone))
        temp = subject_temperature.get(subject)
        if temp is not None and not metric.startswith("remit:"):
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
        "value_minus_median_all": pl.Float64,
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
    """Write a rank table as one table per status, and save it whole.

    The status is `planned`, `exploratory`, or `post hoc`. The number of rows of each status is
    printed.
    """
    rows = rows.with_columns(status=status)
    save(frame=rows, name=name)
    if note:
        report.add(note)
    counts = rows.group_by("status").len().sort("status")
    report.add(
        f"Rows in {title}: " + ", ".join(f"{row[0]} {row[1]}" for row in counts.iter_rows()) + "."
    )
    for label in ("planned", "exploratory", "post hoc"):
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
        prev1: `previous_day1` daily mean temperature by day.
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
    prev1: dict[date, float]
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
        .sort("key", "metric")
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
            f"nominal rating by more than {round((RATING_TOLERANCE - 1) * 100)}% (for example "
            "INTVKL 2,480 MW against a 1,400 MW rating). They are set to null, so a group's "
            "flow is null for that half-hour, and any day whose window contains it drops out "
            "of that group's band."
        )
    )
    over = too_big.select(
        "start_time",
        "interconnector_name",
        "generation",
        "rating",
        (pl.col("generation").abs() / pl.col("rating")).alias("ratio_to_rating"),
    ).sort("start_time", "interconnector_name")
    if not over.is_empty():
        smallest_excess = (min(over["ratio_to_rating"].to_list()) - 1) * 100
        report.add(
            f"`validate_raw.py`'s `RATING_TOLERANCE` is {RATING_TOLERANCE}, so a value is nulled "
            "when it exceeds the nominal rating in `INTERCONNECTOR_RATING_MW` by more than "
            f"{round((RATING_TOLERANCE - 1) * 100)}%. The smallest excess among the "
            f"{over.height} nulled half-hours is {smallest_excess:.0f}% "
            "(`ratio_to_rating` minus 1)."
        )
        report.table(
            title="Interconnector half-hours above the rating tolerance (nulled)",
            frame=over,
            name="interconnector_over_rating",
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

    Args:
        ctx: The shared context.
        at: The notice column that gives the time to read at, `cutoff` or `end`.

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


def offset_targets(
    *, days: Sequence[date], window: Window, step: timedelta, offset: timedelta
) -> pl.DataFrame:
    """Return targets over a clock window on each day, read `offset` after 00:00 UTC that day."""
    rows: list[tuple[date, datetime, datetime, datetime]] = []
    for day in days:
        cutoff = utc(day=day) + offset
        cursor = utc(day=day) + timedelta(minutes=window.start_min)
        end = utc(day=day) + timedelta(minutes=window.end_min)
        while cursor < end:
            rows.append((day, cursor, cutoff, cutoff))
            cursor += step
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


def band_at_offset(
    *,
    ctx: Context,
    remit: pl.DataFrame,
    fou: pl.DataFrame,
    offset: timedelta,
    window: Window,
    with_fou: bool,
) -> pl.DataFrame:
    """Read the forecasts, REMIT, and FOU2T14D of every levels-band day at one clock offset.

    Each levels-band day D is read at `utc(D) + offset` over `window`, so a notice issued at
    04:15 on its day is compared with the band days as they stood at 04:15 on their own days.

    Args:
        ctx: The shared context.
        remit: The REMIT frame.
        fou: The FOU2T14D frame.
        offset: The notice's cutoff minus 00:00 UTC of the notice's day.
        window: The notice's clock window.
        with_fou: Whether to read FOU2T14D (once per notice day).

    Returns:
        Long rows `key` (a date), `window`, `metric`, `value`.
    """
    days = ctx.days.levels_days
    half, hourly = build_tables(
        series=ctx.series,
        half_hourly_targets=offset_targets(days=days, window=window, step=HALF_HOUR, offset=offset),
        hourly_targets=offset_targets(days=days, window=window, step=HOUR, offset=offset),
        offset=ctx.offset,
    )
    wide = window_stats(half=half, hourly=hourly, window=window, restrict=False)
    parts = [long_stats(wide=wide).filter(pl.col("metric").is_in(list(FORECAST_LEVEL_METRICS)))]
    remit_days = [d for d in days if d >= date(2026, 11, 1)]
    remit_part = remit_long(
        remit=remit,
        subjects=[
            (
                str(d),
                utc(day=d) + offset,
                utc(day=d) + timedelta(minutes=window.start_min),
                utc(day=d) + timedelta(minutes=window.end_min),
                window.key,
            )
            for d in remit_days
        ],
    ).with_columns(key=pl.col("key").str.to_date())
    parts.append(remit_part)
    if with_fou:
        targets = pl.DataFrame(
            [(d, d, utc(day=d) + offset) for d in days],
            schema={"key": pl.Date, "day": pl.Date, "cutoff": UTC_DATETIME},
            orient="row",
        )
        parts.append(fou_long(fou=fou, targets=targets)[0])
    return pl.concat(
        [part.select("key", "window", "metric", pl.col("value").cast(pl.Float64)) for part in parts]
    )


def vintage_rows(
    *, ctx: Context, notice_id: str, day: date, subjects: pl.DataFrame, band: pl.DataFrame
) -> pl.DataFrame:
    """Return each input at 12:00 UTC on D-1 and at the notice's clock offset.

    Args:
        ctx: The shared context.
        notice_id: The notice.
        day: The notice's day.
        subjects: The notice's own values at its cutoff (`subject`, `window`, `metric`, `value`).
        band: The levels-band days read at the notice's clock offset (`key`, `window`, `metric`,
            `value`).

    Returns:
        Rows `notice_id`, `day`, `is_notice_day`, `window`, `metric`, `value_d1_1200`, and
        `value_at_cutoff`, for the notice day and for every comparison day.
    """
    own = subjects.select(
        pl.lit(day).alias("day"), "window", "metric", pl.col("value").alias("value_at_cutoff")
    )
    others = band.select(
        pl.col("key").alias("day"), "window", "metric", pl.col("value").alias("value_at_cutoff")
    )
    cutoff_values = pl.concat([own, others]).with_columns(
        value_at_cutoff=pl.col("value_at_cutoff").cast(pl.Float64)
    )
    d1 = ctx.day_long.select(
        pl.col("key").alias("day"), "window", "metric", pl.col("value").alias("value_d1_1200")
    )
    return cutoff_values.join(d1, on=["day", "window", "metric"], how="left").select(
        pl.lit(notice_id).alias("notice_id"),
        "day",
        (pl.col("day") == day).alias("is_notice_day"),
        "window",
        "metric",
        "value_d1_1200",
        "value_at_cutoff",
    )


VINTAGE_METRICS: Final[tuple[str, ...]] = (
    "ndf_mean",
    "windfor_mean",
    "melngc_min",
    "lolp_dm_min",
    "tsdf_mean",
    "implied_mel_ndf_mean",
    "implied_mel_tsdf_mean",
)


def vintage_change_rows(
    *, ctx: Context, vintage: pl.DataFrame, sets: Mapping[date, set[date]]
) -> pl.DataFrame:
    """Return the change in each input from 12:00 on D-1 to the notice cutoff, with its ranks.

    Args:
        ctx: The shared context.
        vintage: The `vintage_changes` table.
        sets: The nearest-40 set of comparison days for each notice day.

    Returns:
        One row per notice of 7 and 8 December and metric of `VINTAGE_METRICS`.
    """
    notice_rows = ctx.notices.filter(pl.col("day").is_in(list(DEC_DAYS))).sort("notice_id")
    rows: list[dict[str, object]] = []
    for notice in notice_rows.iter_rows(named=True):
        frame = vintage.filter(
            (pl.col("notice_id") == notice["notice_id"])
            & (pl.col("window") == notice["window"])
            & pl.col("metric").is_in(list(VINTAGE_METRICS))
        ).with_columns(change_mw=pl.col("value_at_cutoff") - pl.col("value_d1_1200"))
        for metric in VINTAGE_METRICS:
            mine = frame.filter(pl.col("is_notice_day") & (pl.col("metric") == metric))
            if mine.is_empty() or mine["change_mw"][0] is None:
                continue
            change = float(mine["change_mw"][0])
            band = frame.filter(~pl.col("is_notice_day") & (pl.col("metric") == metric))
            band = band.filter(pl.col("change_mw").is_not_null())
            row: dict[str, object] = {
                "notice_id": notice["notice_id"],
                "window": notice["window"],
                "metric": metric,
                "value_d1_1200": mine["value_d1_1200"][0],
                "value_at_cutoff": mine["value_at_cutoff"][0],
                "change_mw": change,
            }
            near_days = sets[notice["day"]]
            for suffix, values in (
                ("all", band["change_mw"].to_list()),
                (
                    "near",
                    band.filter(pl.col("day").is_in(sorted(near_days)))["change_mw"].to_list(),
                ),
            ):
                if not values:
                    continue
                row |= {
                    f"n_below_{suffix}": sum(1 for v in values if v < change),
                    f"n_above_{suffix}": sum(1 for v in values if v > change),
                    f"n_abs_smaller_{suffix}": sum(1 for v in values if abs(v) < abs(change)),
                    f"M_{suffix}": len(values),
                    f"band_median_{suffix}": float(median(values)),
                    f"p2_5_{suffix}": percentile(values=values, q=0.025),
                    f"p97_5_{suffix}": percentile(values=values, q=0.975),
                }
            rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def vintage_change_section(*, ctx: Context, vintage: pl.DataFrame) -> None:
    """Report how each input changed from its D-1 12:00 version to the notice cutoff.

    Args:
        ctx: The shared context.
        vintage: The `vintage_changes` table.
    """
    report = ctx.report
    report.heading(
        text="Part B (exploratory): change from the D-1 12:00 version to the notice cutoff"
    )
    report.add(
        "For each notice of 7 and 8 December (N14 to N20) and each input, `change_mw` is the "
        "value read at the notice's cutoff minus the value read at 12:00 UTC on D-1, over the "
        "notice's window. Each levels-band day gets the same change, with its cutoff read at the "
        "notice's clock offset. `_all` ranks the change against every levels-band day with both "
        "values, and `_near` against the 40 levels-band days nearest in temperature to the "
        "notice day (`nearest40_sets`; a day without both values drops out, so `M_near` can be "
        "below 40). `n_below` counts band days with a smaller change and `n_above` those with a "
        "larger change. `n_abs_smaller` counts band days with a smaller absolute change. "
        "`p2_5` and `p97_5` are the 2.5th and 97.5th percentiles of the band changes. "
        "TSDF is transmission demand including exports, pumping and station load. "
        "`implied_mel_ndf_mean` is `MELNGC` plus `NDF` and `implied_mel_tsdf_mean` is `MELNGC` "
        "plus `TSDF`, per half-hour, then the mean over the window. Elexon defines `MELNGC` "
        "(the indicated margin) as the sum of the MELs submitted for the period minus the "
        "National Demand forecast made by the System Operator, so `MELNGC` plus `NDF` is the "
        "implied sum of MELs (an approximation, because the demand forecast in the definition "
        "is not necessarily the same issue as `NDF`). The `TSDF` version is the variant the "
        "second review asked for. The plan named no contrast for this change, so every row is "
        "exploratory."
    )
    sets = nearest_sets(ctx=ctx)
    report.table(
        title="Part B (exploratory): change in each input from 12:00 on D-1 to the notice cutoff",
        frame=vintage_change_rows(ctx=ctx, vintage=vintage, sets=sets),
        name="part_b_vintage_change_ranks",
    )
    centres = {day: ctx.prev1[day] for day in DEC_DAYS if day in ctx.prev1}
    sets_prev1 = nearest_sets(ctx=ctx, centres=centres)
    report.add(
        "The same ranks with the nearest-40 set centred on the `previous_day1` temperature of "
        f"the notice day (7 December {centres.get(DEC_DAYS[0], float('nan')):.2f} degC, 8 "
        f"December {centres.get(DEC_DAYS[1], float('nan')):.2f} degC) instead of the "
        "`previous_day2` temperature. The all-days columns do not change."
    )
    report.table(
        title=(
            "Part B (exploratory): change in each input, nearest-40 set centred on `previous_day1`"
        ),
        frame=vintage_change_rows(ctx=ctx, vintage=vintage, sets=sets_prev1),
        name="part_b_vintage_change_ranks_prev1",
    )
    report.table(
        title="Nearest-40 temperature sets centred on `previous_day1` (descriptive)",
        frame=nearest_set_summary(ctx=ctx, sets=sets_prev1, centres=centres),
        name="nearest40_sets_prev1",
    )
    exceeding_days_section(ctx=ctx, vintage=vintage, sets=sets)
    flow_regression_section(ctx=ctx, vintage=vintage)
    fits = issue_to_issue_section(ctx=ctx)
    implied_part_section(ctx=ctx, vintage=vintage, fits=fits)
    cross_rows = cross_day_section(ctx=ctx, vintage=vintage)
    remainder_section(ctx=ctx, vintage=vintage, fits=fits, cross=cross_rows, sets=sets)
    timeline = issue_timeline_section(ctx=ctx)
    timeline_steps_section(ctx=ctx, timeline=timeline)
    published_set_section(ctx=ctx, sets=sets)


def remainder_section(
    *,
    ctx: Context,
    vintage: pl.DataFrame,
    fits: pl.DataFrame,
    cross: pl.DataFrame,
    sets: Mapping[date, set[date]],
) -> None:
    """Print the change in `MELNGC` left after removing the part that exports and demand explain."""
    coef = fits.filter(pl.col("dependent") == "d_melngc").row(0, named=True)
    rows: list[dict[str, object]] = []
    metrics = ["melngc_mean", "ndf_mean", "tsdf_minus_ndf_mean"]
    panel_e = vintage_change_rows(ctx=ctx, vintage=vintage, sets=sets).filter(
        pl.col("metric") == "implied_mel_tsdf_mean"
    )
    for notice in ctx.notices.filter(pl.col("day").is_in(list(DEC_DAYS))).iter_rows(named=True):
        base = vintage.filter(
            (pl.col("notice_id") == notice["notice_id"])
            & (pl.col("window") == notice["window"])
            & pl.col("metric").is_in(metrics)
        )
        wide = base.pivot(
            on="metric", index=["day", "is_notice_day"], values=["value_d1_1200", "value_at_cutoff"]
        ).drop_nulls()
        for column in metrics:
            wide = wide.with_columns(
                (pl.col(f"value_at_cutoff_{column}") - pl.col(f"value_d1_1200_{column}")).alias(
                    f"d_{column}"
                )
            )
        wide = wide.with_columns(
            remainder=pl.col("d_melngc_mean")
            - coef["coef_d_exports"] * pl.col("d_tsdf_minus_ndf_mean")
            - coef["coef_d_ndf"] * pl.col("d_ndf_mean")
        )
        mine = wide.filter(pl.col("is_notice_day"))
        band = wide.filter(~pl.col("is_notice_day"))
        if mine.is_empty():
            continue
        value = float(mine["remainder"][0])
        values = band["remainder"].to_list()
        edge = panel_e.filter(pl.col("notice_id") == notice["notice_id"])
        cross_row = cross.filter(pl.col("notice_id") == notice["notice_id"])
        rows.append(
            {
                "notice_id": notice["notice_id"],
                "window": notice["window"],
                "change_melngc_mean_mw": float(mine["d_melngc_mean"][0]),
                "change_exports_mw": float(mine["d_tsdf_minus_ndf_mean"][0]),
                "change_ndf_mw": float(mine["d_ndf_mean"][0]),
                "remainder_mw": value,
                "n_below": sum(1 for v in values if v < value),
                "n_above": sum(1 for v in values if v > value),
                "M": len(values),
                "panel_e_change_mw": edge["change_mw"][0] if not edge.is_empty() else None,
                "panel_e_n_above_all": edge["n_above_all"][0] if not edge.is_empty() else None,
                "panel_e_M_all": edge["M_all"][0] if not edge.is_empty() else None,
                "cross_day_slope": cross_row["slope_mw_per_mw"][0]
                if not cross_row.is_empty()
                else None,
                "cross_day_residual_mw": (
                    cross_row["notice_residual_mw"][0] if not cross_row.is_empty() else None
                ),
                "cross_day_n_residual_above": (
                    cross_row["n_residual_above"][0] if not cross_row.is_empty() else None
                ),
                "cross_day_n_days": cross_row["n_days"][0] if not cross_row.is_empty() else None,
            }
        )
    ctx.report.add(
        "Post hoc. The remainder of each notice's change in the window mean of `MELNGC` after "
        f"removing {coef['coef_d_exports']:.3f} times the change in `TSDF` minus `NDF` and "
        f"{coef['coef_d_ndf']:.3f} times the change in `NDF` (the issue-to-issue coefficients), "
        "ranked against the comparison days' remainders. With a slope of about -1 on `NDF` and "
        "-0.926 on exports, the remainder differs from the change in `MELNGC` plus `TSDF` "
        "(panel E, `panel_e_*`) by 0.074 times the change in exports, because panel E uses a "
        "slope of -1. "
        "The `cross_day_*` columns give the residual "
        "from the cross-day slope (a slope steeper than the issue-to-issue one) and its rank."
    )
    ctx.report.table(
        title="Remainder of the change in `melngc_mean` after exports and demand (post hoc)",
        frame=pl.DataFrame(rows, infer_schema_length=None),
        name="melngc_remainder",
    )


def timeline_steps_section(*, ctx: Context, timeline: pl.DataFrame) -> None:
    """Print the steps of the window means at issues published between 15:00 and 15:59 UTC."""
    columns = ["ndf_mean", "tsdf_mean", "melngc_mean", "melngc_min", "lolp_dm_mean", "lolp_dm_min"]
    steps = (
        timeline.sort("notice_id", "publish_time")
        .with_columns(*(pl.col(c).diff().over("notice_id").alias(f"d_{c}") for c in columns))
        .filter(pl.col("publish_time").dt.hour() == 15)
        .select(
            "notice_id",
            "publish_time",
            "arrivals",
            *(f"d_{c}" for c in columns),
            "melngc_mean",
            "melngc_min",
        )
    )
    ctx.report.add(
        "Post hoc and descriptive. The step in each window mean at each issue time between 15:00 "
        "and 15:59 UTC, read from the issue timeline (this issue minus the previous time in the "
        "timeline). The `MELNGC` issues published at about 15:17 and 15:18 on 7 and 8 December "
        "are in these rows."
    )
    ctx.report.table(
        title="Steps in the notice-window means at issues published 15:00 to 15:59 (post hoc)",
        frame=steps,
        name="issue_timeline_steps_15h",
    )


def published_set_section(*, ctx: Context, sets: Mapping[date, set[date]]) -> None:
    """Count the wind outturn comparison days under both nearest-40 rules."""
    rows: list[dict[str, object]] = []
    notices = ctx.notices.filter(pl.col("day").is_in(list(DEC_DAYS)))
    subjects = subjects_from_day_long(ctx=ctx, metrics=["wind_outturn_mean"], notices=notices)
    ranked = rank_with(ctx=ctx, subjects=subjects, temperatures=notice_temperatures(ctx=ctx))
    for notice in notices.iter_rows(named=True):
        mine = subjects.filter(pl.col("subject") == notice["notice_id"])
        if mine.is_empty() or mine["value"][0] is None:
            continue
        value = float(mine["value"][0])
        window_values = ctx.day_long.filter(
            (pl.col("metric") == "wind_outturn_mean")
            & (pl.col("window") == notice["window"])
            & pl.col("value").is_not_null()
        )
        fixed = window_values.filter(pl.col("key").is_in(sorted(sets[notice["day"]])))
        values = fixed["value"].to_list()
        rule = ranked.filter(
            (pl.col("subject") == notice["notice_id"]) & (pl.col("metric") == "wind_outturn_mean")
        )
        rows.append(
            {
                "notice_id": notice["notice_id"],
                "day": notice["day"],
                "window": notice["window"],
                "fixed_set_days": len(sets[notice["day"]]),
                "fixed_set_with_metric": len(values),
                "fixed_n_below": sum(1 for v in values if v < value),
                "fixed_n_above": sum(1 for v in values if v > value),
                "reselected_M_near": rule["M_near"][0] if not rule.is_empty() else None,
                "reselected_n_below": rule["n_below_near"][0] if not rule.is_empty() else None,
                "reselected_n_above": rule["n_above_near"][0] if not rule.is_empty() else None,
            }
        )
    ctx.report.add(
        "Two nearest-40 rules are in use. The change tables and `nearest40_sets` fix the 40 "
        "levels-band days nearest in temperature, whether or not a day has the metric, so the "
        "set that a metric ranks against can hold fewer than 40 days. The rank tables "
        "(`rank_rows`) re-select the 40 nearest among the days that have the metric. The wind "
        "outturn counts under each rule are below."
    )
    ctx.report.table(
        title="Wind outturn: comparison days under the fixed and the re-selected nearest-40 rule",
        frame=pl.DataFrame(rows, infer_schema_length=None),
        name="wind_outturn_published_sets",
    )


def solve_linear(*, matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve a small linear system by Gaussian elimination with partial pivoting."""
    n = len(rhs)
    rows = [[*matrix[i], rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for r in range(col + 1, n):
            factor = rows[r][col] / rows[col][col]
            for c in range(col, n + 1):
                rows[r][c] -= factor * rows[col][c]
    solution = [0.0] * n
    for i in range(n - 1, -1, -1):
        total = rows[i][n] - sum(rows[i][j] * solution[j] for j in range(i + 1, n))
        solution[i] = total / rows[i][i]
    return solution


def ols(*, frame: pl.DataFrame, y: str, xs: Sequence[str]) -> dict[str, object]:
    """Fit y on xs with an intercept by least squares, from sums computed in Polars."""
    columns = ["one", *xs]
    data = frame.select(pl.lit(1.0).alias("one"), *xs, y)
    sums = data.select(
        *[
            (pl.col(a) * pl.col(b)).sum().alias(f"{a}|{b}")
            for i, a in enumerate(columns)
            for b in columns[i:]
        ],
        *[(pl.col(a) * pl.col(y)).sum().alias(f"{a}|y") for a in columns],
        (pl.col(y) ** 2).sum().alias("yy"),
        pl.col(y).mean().alias("mean_y"),
    ).row(0, named=True)
    size = len(columns)
    matrix = [
        [sums[f"{columns[min(i, j)]}|{columns[max(i, j)]}"] for j in range(size)]
        for i in range(size)
    ]
    rhs = [sums[f"{a}|y"] for a in columns]
    beta = solve_linear(matrix=matrix, rhs=rhs)
    n = data.height
    sse = sums["yy"] - sum(b * r for b, r in zip(beta, rhs, strict=True))
    sst = sums["yy"] - n * sums["mean_y"] ** 2
    out: dict[str, object] = {"n_pairs": n, "intercept": beta[0]}
    out |= {f"coef_{x}": b for x, b in zip(xs, beta[1:], strict=True)}
    out["r_squared"] = 1 - sse / sst if sst > 0 else None
    return out


def issue_pairs(*, ctx: Context) -> pl.DataFrame:
    """Pair each `MELNGC` issue with the previous issue for the same half-hour.

    At each `MELNGC` issue, the latest `NDF`, `TSDF` and `LOLPDRM` issue at or before it is
    attached, and the change from the previous `MELNGC` issue of the same half-hour is taken
    for each series. Only half-hours from 1 November 2025 are used.
    """
    series = ctx.series
    targets = (
        series.melngc.filter(pl.col("start_time") >= utc(day=LEVELS_FIRST_DAY))
        .select("start_time", pl.col("publish_time").alias("cutoff"), "melngc")
        .with_columns(lolp_cutoff=pl.col("cutoff"))
    )
    joined = asof_forecast(forecast=series.ndf, targets=targets)
    joined = asof_forecast(
        forecast=series.tsdf,
        targets=joined.select("start_time", "cutoff", "lolp_cutoff", "melngc", "ndf"),
    )
    joined = asof_forecast(
        forecast=series.lolp.select("publish_time", "start_time", "lolp_dm"),
        targets=joined,
    )
    joined = joined.sort("start_time", "cutoff").with_columns(
        lolp_dm_next=pl.col("lolp_dm").shift(-1).over("start_time")
    )
    joined = joined.drop_nulls(["ndf", "tsdf", "melngc", "lolp_dm"])
    return (
        joined.with_columns(
            d_melngc=pl.col("melngc") - pl.col("melngc").shift(1).over("start_time"),
            d_ndf=pl.col("ndf") - pl.col("ndf").shift(1).over("start_time"),
            d_tsdf=pl.col("tsdf") - pl.col("tsdf").shift(1).over("start_time"),
            d_lolp_dm=pl.col("lolp_dm") - pl.col("lolp_dm").shift(1).over("start_time"),
            d_lolp_dm_aligned=pl.col("lolp_dm_next") - pl.col("lolp_dm"),
        )
        .with_columns(d_exports=pl.col("d_tsdf") - pl.col("d_ndf"))
        .drop_nulls(["d_melngc", "d_ndf", "d_tsdf", "d_lolp_dm", "d_lolp_dm_aligned"])
    )


def issue_to_issue_section(*, ctx: Context) -> pl.DataFrame:
    """Report how MELNGC and LOLPDRM move with NDF and with the TSDF minus NDF difference.

    Args:
        ctx: The shared context.

    Returns:
        The fitted coefficients, one row per dependent change.
    """
    report = ctx.report
    pairs = issue_pairs(ctx=ctx)
    dependents = ("d_melngc", "d_lolp_dm", "d_lolp_dm_aligned")
    rows = [
        {"dependent": target, **ols(frame=pairs, y=target, xs=["d_exports", "d_ndf"])}
        for target in dependents
    ]
    moved = pairs.filter((pl.col("d_ndf") == 0) & (pl.col("d_tsdf").abs() > 500))
    ratios = {target: (moved[target] / moved["d_tsdf"]).median() for target in dependents}
    report.heading(text="Part B (post hoc): the indicated margin against scheduled exports")
    report.add(
        "Post hoc and descriptive. For each half-hour from 1 November 2025, every `MELNGC` issue "
        "is paired with the previous `MELNGC` issue for the same half-hour, and the latest "
        "`NDF`, `TSDF` and `LOLPDRM` issues at or before each of the two are attached. "
        "`d_exports` is the change in `TSDF` minus the change in `NDF`. `MELNGC`, `NDF` and "
        "`TSDF` publish at about :17 and :47 past the hour and `LOLPDRM` at about :05 and :35, "
        "so the de-rated margin that responds to a change in `NDF` and `TSDF` published in one "
        "pair appears only in the next pair. `d_lolp_dm` is the change in the de-rated margin "
        "within the same pair (the latest `LOLPDRM` issue at or before each `MELNGC` issue), and "
        "`d_lolp_dm_aligned` is the change from the latest `LOLPDRM` issue at or before this "
        "pair's later `MELNGC` issue to the latest at or before the next `MELNGC` issue, which "
        "is where the response appears. The first table regresses each change on `d_exports` "
        "and the change in `NDF`, with an intercept, by least squares over all pairs. The pairs "
        "are not independent (the same issue enters several pairs), so the coefficients "
        "describe the published data and carry no standard errors."
    )
    table = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        median_ratio_to_d_tsdf=pl.col("dependent").replace_strict(ratios, return_dtype=pl.Float64)
    )
    report.table(
        title="Issue-to-issue regression of the change in `MELNGC` and `LOLPDRM` (post hoc)",
        frame=table,
        name="issue_to_issue_regression",
    )
    report.add(
        f"`median_ratio_to_d_tsdf` is the median of each change divided by the change in `TSDF`, "
        f"over the {moved.height} pairs where `NDF` did not change and `TSDF` moved by more than "
        "500 MW."
    )
    definition = pl.DataFrame(
        [
            {"dependent": "d_melngc", **ols(frame=pairs, y="d_melngc", xs=["d_tsdf", "d_ndf"])},
        ],
        infer_schema_length=None,
    )
    report.add(
        "Evidence on the definition of `MELNGC` from the data alone, with no claim about how NESO "
        "calculates it: a margin equal to a sum of maximum export limits minus the transmission "
        "demand forecast would give coefficients of -1 on `TSDF` and 0 on `NDF`; minus the "
        "national demand forecast would give 0 on `TSDF` and -1 on `NDF`. The regression of "
        "the change in `MELNGC` on the changes in `TSDF` and `NDF` is below."
    )
    report.table(
        title="Issue-to-issue regression of the change in `MELNGC` on `TSDF` and `NDF` (post hoc)",
        frame=definition,
        name="issue_to_issue_definition_check",
    )
    save(frame=pairs.head(1_000_000), name="issue_pairs")
    return table


def implied_part_section(*, ctx: Context, vintage: pl.DataFrame, fits: pl.DataFrame) -> None:
    """Print the part of each notice's de-rated margin fall that exports and demand account for."""
    coef = fits.filter(pl.col("dependent") == "d_lolp_dm_aligned").row(0, named=True)
    rows: list[dict[str, object]] = []
    for notice in ctx.notices.filter(pl.col("day").is_in(list(DEC_DAYS))).iter_rows(named=True):
        base = vintage.filter(
            (pl.col("notice_id") == notice["notice_id"])
            & (pl.col("window") == notice["window"])
            & pl.col("is_notice_day")
            & pl.col("metric").is_in(
                ["ndf_mean", "tsdf_minus_ndf_mean", "lolp_dm_mean", "lolp_dm_min"]
            )
        ).with_columns(change=pl.col("value_at_cutoff") - pl.col("value_d1_1200"))
        changes = dict(base.select("metric", "change").iter_rows())
        if len(changes) < 4 or any(v is None for v in changes.values()):
            continue
        implied = (
            coef["coef_d_exports"] * changes["tsdf_minus_ndf_mean"]
            + coef["coef_d_ndf"] * changes["ndf_mean"]
        )
        rows.append(
            {
                "notice_id": notice["notice_id"],
                "window": notice["window"],
                "change_exports_mw": changes["tsdf_minus_ndf_mean"],
                "change_ndf_mw": changes["ndf_mean"],
                "implied_by_aligned_fit_mw": implied,
                "change_lolp_dm_mean_mw": changes["lolp_dm_mean"],
                "change_lolp_dm_min_mw": changes["lolp_dm_min"],
                "implied_share_of_min_change": implied / changes["lolp_dm_min"],
            }
        )
    ctx.report.add(
        "Post hoc. The part of each notice's fall in the de-rated margin that the aligned "
        "issue-to-issue coefficients (on `d_exports` and the change in `NDF`) account for, "
        "applying them to the notice's own change in `TSDF` minus `NDF` and in `NDF` (window "
        "means, cutoff version minus 12:00 version). The coefficients come from half-hourly "
        "changes between consecutive issues, so applying them to a window mean over several "
        "issues is an extrapolation."
    )
    ctx.report.table(
        title="Part of the de-rated margin fall implied by the aligned fit (post hoc)",
        frame=pl.DataFrame(rows, infer_schema_length=None),
        name="implied_lolp_fall",
    )


def cross_day_section(*, ctx: Context, vintage: pl.DataFrame) -> pl.DataFrame:
    """Regress the change in `melngc_mean` on the change in TSDF minus NDF across days."""
    report = ctx.report
    rows: list[dict[str, object]] = []
    levels: list[dict[str, object]] = []
    for notice in ctx.notices.filter(pl.col("day").is_in(list(DEC_DAYS))).iter_rows(named=True):
        base = vintage.filter(
            (pl.col("notice_id") == notice["notice_id"])
            & (pl.col("window") == notice["window"])
            & pl.col("metric").is_in(["melngc_mean", "tsdf_minus_ndf_mean"])
        )
        wide = base.pivot(
            on="metric",
            index=["day", "is_notice_day"],
            values=["value_d1_1200", "value_at_cutoff"],
        )
        wide = (
            wide.rename(
                {
                    "value_d1_1200_melngc_mean": "mel_d1",
                    "value_at_cutoff_melngc_mean": "mel_cut",
                    "value_d1_1200_tsdf_minus_ndf_mean": "exp_d1",
                    "value_at_cutoff_tsdf_minus_ndf_mean": "exp_cut",
                }
            )
            .drop_nulls()
            .with_columns(
                d_mel=pl.col("mel_cut") - pl.col("mel_d1"),
                d_exp=pl.col("exp_cut") - pl.col("exp_d1"),
            )
        )
        mine = wide.filter(pl.col("is_notice_day"))
        band = wide.filter(~pl.col("is_notice_day"))
        if mine.is_empty() or band.height < 3:
            continue
        fit = regression_row(
            xs=band["d_exp"].to_list(),
            ys=band["d_mel"].to_list(),
            x0=float(mine["d_exp"][0]),
            y0=float(mine["d_mel"][0]),
        )
        rows.append(
            {
                "notice_id": notice["notice_id"],
                "window": notice["window"],
                "n_days": fit["n_days"],
                "r": fit["r"],
                "slope_mw_per_mw": fit["slope_mw_per_mw"],
                "intercept_mw": fit["intercept_mw"],
                "notice_change_exports_mw": fit["notice_flow_mw"],
                "notice_change_melngc_mean_mw": fit["notice_change_mw"],
                "notice_residual_mw": fit["notice_residual_mw"],
                "n_residual_below": fit["n_residual_below"],
                "n_residual_above": fit["n_residual_above"],
            }
        )
        for label, x_col, y_col in (
            ("12:00 on D-1", "exp_d1", "mel_d1"),
            ("notice cutoff", "exp_cut", "mel_cut"),
        ):
            xs = band[x_col].to_list()
            ys = band[y_col].to_list()
            n = len(xs)
            mx, my = sum(xs) / n, sum(ys) / n
            sxx = sum((x - mx) ** 2 for x in xs)
            syy = sum((y - my) ** 2 for y in ys)
            sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
            levels.append(
                {
                    "notice_id": notice["notice_id"],
                    "version": label,
                    "n_days": n,
                    "r_levels": sxy / math.sqrt(sxx * syy),
                    "slope_levels": sxy / sxx,
                }
            )
    report.add(
        "Post hoc and descriptive. Across the levels-band comparison days, for each notice of "
        "7 and 8 December, the change in the window mean of `MELNGC` (cutoff version minus 12:00 "
        "version) regressed on the change in the window mean of `TSDF` minus `NDF`. "
        "`notice_residual_mw` is the notice day's change in `MELNGC` minus the fit at its own "
        "change in `TSDF` minus `NDF`; `n_residual_below` and `n_residual_above` count "
        "comparison days with a smaller and a larger residual. The second table gives the "
        "correlation and slope between the levels of the two window means across comparison days, "
        "read at 12:00 on D-1 and at the notice cutoff."
    )
    report.table(
        title=(
            "Cross-day regression: change in `melngc_mean` on change in "
            "`tsdf_minus_ndf_mean` (post hoc)"
        ),
        frame=pl.DataFrame(rows, infer_schema_length=None),
        name="cross_day_melngc_on_exports",
    )
    report.table(
        title="Levels of `melngc_mean` and `tsdf_minus_ndf_mean` across comparison days (post hoc)",
        frame=pl.DataFrame(levels, infer_schema_length=None),
        name="cross_day_levels_correlation",
    )
    return pl.DataFrame(rows, infer_schema_length=None)


def issue_timeline_section(*, ctx: Context) -> pl.DataFrame:
    """Report the notice-window means of each input at every issue time before the cutoff."""
    report = ctx.report
    series = ctx.series
    parts: list[pl.DataFrame] = []
    first = ctx.notices.filter(pl.col("notice_id").is_in(["N14", "N16"]))
    for notice in first.iter_rows(named=True):
        start = utc(day=notice["day"] - timedelta(days=1), hour=CUTOFF_CLOCK_HOUR)
        window = window_of(start=notice["period_start"], end=notice["period_end"])
        sources = {
            "NDF": series.ndf,
            "TSDF": series.tsdf,
            "MELNGC": series.melngc,
            "LOLPDRM": series.lolp,
        }
        times = {start: ["start"]}
        for name, frame in sources.items():
            inside = frame.filter(
                (pl.col("publish_time") > start) & (pl.col("publish_time") <= notice["cutoff"])
            )["publish_time"].unique()
            for t in inside.to_list():
                times.setdefault(t, []).append(name)
        times.setdefault(notice["cutoff"], []).append("cutoff")
        ordered = sorted(times)
        rows = [
            (str(i), cursor, t, t)
            for i, t in enumerate(ordered)
            for cursor in [notice["period_start"] + HALF_HOUR * k for k in range(window.half_hours)]
        ]
        targets = pl.DataFrame(
            rows,
            schema={
                "key": pl.String,
                "start_time": UTC_DATETIME,
                "cutoff": UTC_DATETIME,
                "lolp_cutoff": UTC_DATETIME,
            },
            orient="row",
        )
        half, hourly = build_tables(
            series=series,
            half_hourly_targets=targets,
            hourly_targets=targets.head(0),
            offset=ctx.offset,
        )
        wide = window_stats(half=half, hourly=hourly, window=window, restrict=False)
        meta = pl.DataFrame(
            {
                "key": [str(i) for i in range(len(ordered))],
                "publish_time": ordered,
                "arrivals": [" + ".join(times[t]) for t in ordered],
            },
            schema={"key": pl.String, "publish_time": UTC_DATETIME, "arrivals": pl.String},
        )
        parts.append(
            meta.join(wide, on="key").select(
                pl.lit(notice["notice_id"]).alias("notice_id"),
                "publish_time",
                "arrivals",
                ((notice["cutoff"] - pl.col("publish_time")).dt.total_minutes() / 60).alias(
                    "hours_before_cutoff"
                ),
                "ndf_mean",
                "tsdf_mean",
                "tsdf_minus_ndf_mean",
                "melngc_mean",
                "melngc_min",
                "lolp_dm_mean",
                "lolp_dm_min",
            )
        )
    timeline = pl.concat(parts).sort("notice_id", "publish_time")
    report.add(
        "Descriptive. For N14 and N16, the window means of each input as read at every issue "
        "time from 12:00 on D-1 to the notice cutoff: at each time, each half-hour of the "
        "notice window takes the latest issue of each series at or before that time. "
        "`arrivals` names the series that published at that time (`start` is 12:00 on D-1). "
        "A window mean is null until every half-hour of the window is present."
    )
    report.table(
        title="Issue timeline of the notice-window means for N14 and N16 (descriptive)",
        frame=timeline,
        name="issue_timeline",
    )
    return timeline


def exceeding_days_section(
    *, ctx: Context, vintage: pl.DataFrame, sets: Mapping[date, set[date]]
) -> None:
    """List the comparison days whose change exceeds the notice day's, with flow and temperature."""
    rows: list[dict[str, object]] = []
    flow = ctx.day_long.filter(pl.col("metric") == "ic:ALL")
    for notice in ctx.notices.filter(pl.col("day").is_in(list(DEC_DAYS))).iter_rows(named=True):
        for metric in ("tsdf_mean", "lolp_dm_min", "melngc_min"):
            frame = vintage.filter(
                (pl.col("notice_id") == notice["notice_id"])
                & (pl.col("window") == notice["window"])
                & (pl.col("metric") == metric)
            ).with_columns(change_mw=pl.col("value_at_cutoff") - pl.col("value_d1_1200"))
            mine = frame.filter(pl.col("is_notice_day"))["change_mw"].to_list()
            if not mine or mine[0] is None:
                continue
            change = float(mine[0])
            band = frame.filter(~pl.col("is_notice_day") & pl.col("change_mw").is_not_null())
            same_sign_larger = band.filter(
                (pl.col("change_mw") * change > 0) & (pl.col("change_mw").abs() > abs(change))
            )
            for day, value in same_sign_larger.select("day", "change_mw").iter_rows():
                mean_flow = flow.filter(
                    (pl.col("key") == day) & (pl.col("window") == notice["window"])
                )["value"].to_list()
                rows.append(
                    {
                        "notice_id": notice["notice_id"],
                        "metric": metric,
                        "notice_change_mw": change,
                        "comparison_day": day,
                        "comparison_change_mw": value,
                        "in_nearest_40": day in sets[notice["day"]],
                        "net_flow_all_mw": mean_flow[0] if mean_flow else None,
                        "era5_c": ctx.era5.get(day),
                    }
                )
    ctx.report.add(
        "The comparison days whose change in the same direction is larger in absolute size than "
        "the notice day's change, with their mean net interconnector flow over the notice window "
        "(positive is import) and their ERA5 daily mean temperature. `in_nearest_40` says whether "
        "the day is in the notice day's nearest-40 set."
    )
    ctx.report.table(
        title="Part B (exploratory): comparison days with a larger change than the notice day",
        frame=pl.DataFrame(rows, infer_schema_length=None),
        name="part_b_larger_change_days",
    )


def regression_row(*, xs: Sequence[float], ys: Sequence[float], x0: float, y0: float) -> dict:
    """Fit y = a + b x by least squares and rank the notice day's residual among the others."""
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    syy = sum((y - mean_y) ** 2 for y in ys)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    residuals = [y - (intercept + slope * x) for x, y in zip(xs, ys, strict=True)]
    notice_residual = y0 - (intercept + slope * x0)
    return {
        "n_days": n,
        "r": sxy / math.sqrt(sxx * syy) if syy > 0 else None,
        "slope_mw_per_mw": slope,
        "intercept_mw": intercept,
        "notice_flow_mw": x0,
        "notice_change_mw": y0,
        "notice_residual_mw": notice_residual,
        "n_residual_below": sum(1 for r in residuals if r < notice_residual),
        "n_residual_above": sum(1 for r in residuals if r > notice_residual),
    }


def flow_regression_section(*, ctx: Context, vintage: pl.DataFrame) -> None:
    """Regress each change on measured net flow over the comparison days (post hoc)."""
    rows: list[dict[str, object]] = []
    flow = ctx.day_long.filter(pl.col("metric") == "ic:ALL").select(
        pl.col("key").alias("day"), "window", pl.col("value").alias("flow")
    )
    for notice in ctx.notices.filter(pl.col("day").is_in(list(DEC_DAYS))).iter_rows(named=True):
        for metric in ("tsdf_mean", "lolp_dm_min", "melngc_min"):
            frame = (
                vintage.filter(
                    (pl.col("notice_id") == notice["notice_id"])
                    & (pl.col("window") == notice["window"])
                    & (pl.col("metric") == metric)
                )
                .with_columns(change_mw=pl.col("value_at_cutoff") - pl.col("value_d1_1200"))
                .join(flow, on=["day", "window"], how="left")
                .filter(pl.col("change_mw").is_not_null() & pl.col("flow").is_not_null())
            )
            mine = frame.filter(pl.col("is_notice_day"))
            band = frame.filter(~pl.col("is_notice_day"))
            if mine.is_empty() or band.height < 3:
                continue
            rows.append(
                {
                    "notice_id": notice["notice_id"],
                    "window": notice["window"],
                    "metric": metric,
                    **regression_row(
                        xs=band["flow"].to_list(),
                        ys=band["change_mw"].to_list(),
                        x0=float(mine["flow"][0]),
                        y0=float(mine["change_mw"][0]),
                    ),
                }
            )
    ctx.report.add(
        "Post hoc: over the levels-band comparison days, the change in each input from 12:00 on "
        "D-1 to the notice cutoff regressed on the mean measured net flow over all "
        "interconnectors (MW, positive is import) in the notice window of the same day. `r` is "
        "the correlation, `slope_mw_per_mw` the least-squares slope, and "
        "`notice_residual_mw` the notice day's change minus the fitted change at its own flow. "
        "`n_residual_below` and `n_residual_above` count comparison days whose residual is "
        "smaller and larger than the notice day's residual."
    )
    ctx.report.table(
        title="Part B (post hoc): change in each input regressed on measured net flow",
        frame=pl.DataFrame(rows, infer_schema_length=None),
        name="part_b_change_on_flow",
    )


def report_remit_drops(*, ctx: Context, remit: pl.DataFrame, first: pl.DataFrame) -> None:
    """Print the unavailable MW that the REMIT filter drops, by fuel, at each day's first cutoff."""
    rows: list[dict[str, object]] = []
    for notice in first.iter_rows(named=True):
        state = remit_state(remit=remit, cutoff=notice["cutoff"])
        for long_term, label in ((True, "dropped"), (False, "kept")):
            values = remit_by_fuel(
                state=state,
                start=notice["period_start"],
                end=notice["period_end"],
                long_term=long_term,
            )
            rows.extend(
                {
                    "notice_id": notice["notice_id"],
                    "window": notice["window"],
                    "kind": label,
                    "fuel": metric.removeprefix("remit:"),
                    "mean_unavailable_mw": value,
                }
                for metric, value in sorted(values.items())
            )
    report = ctx.report
    report.table(
        title=(
            "REMIT unavailable MW over each notice day's first notice window, kept and dropped "
            "(closures and events ending on or after 2030-01-01) (descriptive)"
        ),
        frame=pl.DataFrame(rows),
        name="remit_dropped_mw",
    )


def fou_other_by_month(*, ctx: Context) -> None:
    """Print the monthly size of the FOU2T14D `OTHER` category, which changed in November 2026."""
    other = (
        ctx.day_long.filter((pl.col("metric") == "fou:OTHER") & pl.col("value").is_not_null())
        .with_columns(month=pl.col("key").dt.strftime("%Y-%m"))
        .group_by("month")
        .agg(
            pl.col("value").len().alias("days"),
            pl.col("value").mean().alias("mean_mw"),
            pl.col("value").min().alias("min_mw"),
            pl.col("value").max().alias("max_mw"),
        )
        .sort("month")
    )
    ctx.report.table(
        title="FOU2T14D usable output of the OTHER category by month, band and notice days "
        "(descriptive)",
        frame=other,
        name="fou_other_by_month",
    )
    ctx.report.add(
        "`OTHER` rises from about 2,000 MW in the winter of 2025/26 to about 5,000 MW in "
        "November 2026, which looks like a change in the category's contents. "
        "The report therefore ranks `fou:OTHER` only against days from 1 November 2026, and "
        "`fou:TOTAL_EXCL_WIND_OTHER` is the sum of every non-interconnector "
        "fuel except `WIND` and `OTHER`."
    )


def report_post_hoc(
    *,
    ctx: Context,
    post_hoc_notice: pl.DataFrame,
    temperatures: tuple[dict[str, float], dict[str, float]],
) -> None:
    """Report the post hoc TSDF minus NDF ranks at the notice-time and the D-1 12:00 vintages."""
    report = ctx.report
    d1 = rank_with(
        ctx=ctx,
        subjects=subjects_from_day_long(ctx=ctx, metrics=sorted(POST_HOC_METRICS)),
        temperatures=temperatures,
    )
    post_hoc = pl.concat(
        [
            post_hoc_notice.select(
                "subject",
                "window",
                "metric",
                "value",
                "n_below_all",
                "n_above_all",
                "M_all",
                "band_median_all",
                "n_below_near",
                "n_above_near",
                "M_near",
                "band_offset_h",
            ).with_columns(
                vintage=pl.lit("notice-time issue; band read at the notice's clock offset")
            ),
            d1.select(
                "subject",
                "window",
                "metric",
                "value",
                "n_below_all",
                "n_above_all",
                "M_all",
                "band_median_all",
                "n_below_near",
                "n_above_near",
                "M_near",
            ).with_columns(vintage=pl.lit("12:00 UTC on D-1 issue; band read at 12:00 UTC on D-1")),
        ],
        how="diagonal_relaxed",
    ).sort("subject", "vintage")
    report.table(
        title=(
            "Part B, post hoc: TSDF minus NDF over each notice window (transmission demand "
            "including exports, pumping and station load, minus national demand), two vintages"
        ),
        frame=post_hoc,
        name="part_b_tsdf_minus_ndf_post_hoc",
    )
    report.add(
        f"Rows in Part B post hoc: {post_hoc.height}. The difference of the two forecasts was "
        "looked at after the first results, so no plan named it."
    )


def report_prev1_ranks(
    *, ctx: Context, prev1_parts: Sequence[pl.DataFrame], ranked: pl.DataFrame
) -> None:
    """Report the at-cutoff nearest-40 ranks with the set centred on `previous_day1`."""
    report = ctx.report
    near_columns = ["subject_temp_c", "n_below_near", "n_above_near", "M_near", "max_gap_c"]
    prev1_ranks = (
        pl.concat(prev1_parts)
        .select("subject", "window", "metric", "value", *near_columns)
        .rename({c: f"{c}_prev1" for c in near_columns})
        .join(
            ranked.select("subject", "window", "metric", *near_columns).rename(
                {c: f"{c}_default" for c in near_columns}
            ),
            on=["subject", "window", "metric"],
            how="left",
        )
    )
    report.add(
        "The nearest-40 ranks of the 7 and 8 December notices at their cutoffs, with the set "
        "centred on the `previous_day1` temperature of the notice day (`_prev1`) and on the "
        "default temperature (`_default`: ERA5, or `previous_day2` where ERA5 is missing)."
    )
    report.table(
        title="Part B (exploratory): nearest-40 ranks at the cutoff, previous_day1 temperature",
        frame=prev1_ranks,
        name="part_b_ranks_prev1",
    )


def part_b(*, ctx: Context, remit: pl.DataFrame, fou: pl.DataFrame) -> pl.DataFrame:
    """Write Part B and contrast (f): the inputs at each notice's cutoff against the levels band.

    Args:
        ctx: The shared context.
        remit: The REMIT messages.
        fou: The fuel outturn data.

    Returns:
        The wide stats of each notice at its cutoff.
    """
    report = ctx.report
    report.heading(text="Part B: inputs at each notice's issue cutoff (contrast (f))")
    report.add(
        "Each notice's period is read at the notice's cutoff (the earlier of the stated and "
        "published times). The band is the levels band (weekdays from 1 November 2025 to 4 "
        "December 2026, without holidays or notice days) over the same clock window, and every "
        "band day is read at the same clock offset from 00:00 UTC on its own day as the notice "
        "(for a notice issued at 04:15 on day D, a band day is read at 04:15 on that band day). "
        "The band therefore sees the same vintage of forecast as the notice. The column "
        "`band_offset_h` gives the offset in hours. Temperature matching uses ERA5 (for 7 and 8 "
        "December ERA5 is not yet published, so `previous_day2` stands in).",
        TSDF_NOTE,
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
    report_remit_drops(ctx=ctx, remit=remit, first=first)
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
    first_ids = set(first["notice_id"].to_list())
    all_subjects = pl.concat([forecast_subjects, remit_subjects, fou_subjects]).select(
        "subject", "window", "metric", "value"
    )
    temps = levels_t | fou_temps
    parts: list[pl.DataFrame] = []
    vintage_parts: list[pl.DataFrame] = []
    prev1_parts: list[pl.DataFrame] = []
    for notice in ctx.notices.iter_rows(named=True):
        offset = notice["cutoff"] - utc(day=notice["day"])
        window = window_of(start=notice["period_start"], end=notice["period_end"])
        with_fou = notice["notice_id"] in first_ids
        band = band_at_offset(
            ctx=ctx, remit=remit, fou=fou, offset=offset, window=window, with_fou=with_fou
        )
        names = [notice["notice_id"]] + ([f"FOU {notice['day']}"] if with_fou else [])
        if notice["day"] in DEC_DAYS:
            vintage_parts.append(
                vintage_rows(
                    ctx=ctx,
                    notice_id=notice["notice_id"],
                    day=notice["day"],
                    subjects=all_subjects.filter(pl.col("subject").is_in(names)),
                    band=band,
                )
            )
        if notice["day"] in DEC_DAYS and notice["day"] in ctx.prev1:
            prev1_parts.append(
                rank_rows(
                    subjects=all_subjects.filter(
                        pl.col("subject").is_in(names) & ~pl.col("metric").str.contains(":")
                    ),
                    band=band,
                    band_days=ctx.days.levels_days,
                    band_temperature=ctx.era5,
                    subject_temperature=dict.fromkeys(names, ctx.prev1[notice["day"]]),
                )
            )
        parts.append(
            rank_rows(
                subjects=all_subjects.filter(pl.col("subject").is_in(names)),
                band=band,
                band_days=ctx.days.levels_days,
                band_temperature=ctx.era5,
                subject_temperature=temps,
            ).with_columns(band_offset_h=pl.lit(offset.total_seconds() / 3600))
        )
    vintage = pl.concat(vintage_parts)
    save(frame=vintage, name="vintage_changes")
    ranked = pl.concat(parts, how="diagonal_relaxed")
    ranked = ranked.join(
        ctx.notices.select(pl.col("notice_id").alias("subject"), "day", "shortfall_mw", "cutoff"),
        on="subject",
        how="left",
    ).with_columns(
        day=pl.coalesce(
            "day",
            pl.when(pl.col("subject").str.starts_with("FOU "))
            .then(pl.col("subject").str.slice(4).str.to_date(strict=False))
            .otherwise(None),
        )
    )
    save(frame=ranked, name="part_b_ranks")
    named_in_plan = (
        pl.col("metric").is_in(sorted(PLANNED_F_METRICS))
        | pl.col("metric").str.starts_with("remit:")
        | pl.col("metric").str.starts_with("fou:")
    )
    status = (
        pl.when(pl.col("metric").is_in(sorted(POST_HOC_METRICS)))
        .then(pl.lit("post hoc"))
        .when(pl.col("day").is_in(list(DEC_DAYS)) & named_in_plan)
        .then(pl.lit("planned"))
        .otherwise(pl.lit("exploratory"))
    )
    labelled = ranked.with_columns(status=status)
    post_hoc_notice = labelled.filter(pl.col("status") == "post hoc").drop("status")
    for title, mask in (
        ("forecasts and margins", ~pl.col("metric").str.contains(":")),
        ("REMIT unavailable MW by fuel", pl.col("metric").str.starts_with("remit:")),
        ("FOU2T14D usable output by fuel", pl.col("metric").str.starts_with("fou:")),
    ):
        split_by_status(
            report=report,
            title=f"Part B, contrast (f), {title}",
            rows=ranked.filter(mask & ~pl.col("metric").is_in(sorted(POST_HOC_METRICS)))
            .drop("cutoff")
            .with_columns(status=status),
            status=pl.col("status"),
            name=f"part_b_ranks_{title.split()[0].lower()}",
        )
    report.add(
        "Planned rows are the 7 and 8 December notices (N14 to N20) and the inputs that the plan "
        "names for contrast (f) (the forecasts of national demand and wind, the margins, the "
        "loss-of-load probability, REMIT, and FOU2T14D). Every other row is exploratory, and "
        "`tsdf_minus_ndf_mean` is post hoc (below). REMIT bands hold only the days from 1 "
        "November 2026, because the REMIT listing covers events that overlap 1 November to 12 "
        "December 2026 (earlier winters would show too little unavailability). REMIT ranks have "
        "no temperature-matched columns. `M_all` shows the count."
    )
    report_post_hoc(ctx=ctx, post_hoc_notice=post_hoc_notice, temperatures=(levels_t, errors_t))
    report_prev1_ranks(ctx=ctx, prev1_parts=prev1_parts, ranked=ranked)
    fou_other_by_month(ctx=ctx)
    vintage_change_section(ctx=ctx, vintage=vintage)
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
        moved_at_least_half_the_shortfall=pl.Series(flagged, dtype=pl.String).str.replace_all(
            "tsdf_mean", "tsdf_incl_exports_mean"
        )
    ).rename(
        {
            name: name.replace("tsdf_mean", "tsdf_incl_exports_mean")
            for name in change.columns
            if name.startswith("tsdf_mean")
        }
    )
    report.add(
        "Each input of each notice is read over the notice's period at the notice's cutoff "
        "(`_first`) and at the notice's end time; `_change` is the end value minus the first "
        "value. The REMIT columns are total unavailable MW of the events that overlap the "
        "period. `moved_at_least_half_the_shortfall` lists the MW inputs whose absolute change "
        "is at least half the notice's stated shortfall (a rule of thumb, not NESO's "
        "calculation, which is not public). The forecast read at the end time includes half-hours "
        "of the period that have already started, so a change can reflect observed conditions "
        "as well as a new forecast. The TSDF columns (`tsdf_incl_exports_*`) are "
        f"{TSDF_LABEL}, and their changes are exploratory."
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
        tsdf_incl_exports_error_mw=pl.col("tsdf_err_mean"),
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
            & pl.col("metric").is_in(["ndf_err_mean", "wind_err_mean"])
        )
        .then(pl.lit("planned"))
        .otherwise(pl.lit("exploratory")),
        name="part_c_error_ranks",
        note=(
            "Error is outturn minus forecast (MW), the mean over the notice window. The band is "
            "the forecast-error band at 12:00 UTC on D-1; the temperature is `previous_day2`. "
            "Positive demand error: demand above forecast. Negative wind error: wind below "
            "forecast. `n_below_all` counts band days with a smaller (more negative) error. "
            f"{WIND_NOTE} {TSDF_NOTE} Planned rows are `ndf_err_mean` and `wind_err_mean` "
            "over 07:00-12:00 on 7 and 8 December; `tsdf_err_*` rows are exploratory."
        ),
    )
    signed_and_abs = ranked.filter(
        pl.col("subject").is_in(planned_ids)
        & (pl.col("window") == "07:00-12:00")
        & pl.col("metric").is_in(
            ["ndf_err_mean", "ndf_abs_err_mean", "wind_err_mean", "wind_abs_err_mean"]
        )
    ).sort("subject", "metric")
    report.add(
        "Signed and absolute errors side by side for the 7 and 8 December notices over "
        "07:00-12:00. The absolute error is the mean over the window of the absolute half-hourly "
        "(demand) or hourly (wind) error, so it measures the size of the miss and not its "
        "direction. `n_below` counts band days with a smaller value, and for a signed error "
        "that means a more negative error."
    )
    report.table(
        title="Part C (exploratory for the absolute rows): signed and absolute error ranks",
        frame=signed_and_abs,
        name="part_c_signed_and_absolute_error_ranks",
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
            "scanned label offset); demand is `INDO` and `ITSDO` (the latter is "
            f"{TSDF_LABEL}). Contrast (c) compares wind outturn with the levels band here and "
            "with the November notice days in Part E. Wind MW is quoted relative to the band "
            "median (`value_minus_median_all`)."
        ),
    )
    wind_ratio_table(ctx=ctx)


# ---------------------------------------------------------------------------------------------
# Part D
# ---------------------------------------------------------------------------------------------

EMERGENCY_WINDOWS: Final[tuple[tuple[Window, int], ...]] = (
    (Window(start_min=12 * 60 + 30, end_min=14 * 60), 12 * 60),
    (Window(start_min=17 * 60, end_min=18 * 60), 16 * 60 + 30),
)
"""The two emergency-assistance windows of 7 December and the start of the half-hour before each."""


def percentile(*, values: Sequence[float], q: float) -> float:
    """Return the `q` quantile of `values` by linear interpolation."""
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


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
                    "band_p2_5": percentile(values=values, q=0.025),
                    "band_median": float(median(values)),
                    "band_p97_5": percentile(values=values, q=0.975),
                    "band_max": max(values),
                    "within_100_of_minus_500": abs(value + EMERGENCY_MW) <= EMERGENCY_TOLERANCE_MW,
                    "beyond_all_low": value < min(values),
                    "within_100_of_plus_500": abs(value - EMERGENCY_MW) <= EMERGENCY_TOLERANCE_MW,
                    "beyond_all_high": value > max(values),
                }
            )
    low_limit = EMERGENCY_MW + EMERGENCY_TOLERANCE_MW
    table = pl.DataFrame(rows).with_columns(
        rule_could_pass=pl.when(
            (pl.col("group") != "ALL")
            & ((pl.col("band_min") > -low_limit) | (pl.col("band_max") < low_limit))
        )
        .then(pl.lit("yes"))
        .otherwise(pl.lit("no")),
        satisfies_rule=(
            (pl.col("within_100_of_minus_500") & pl.col("beyond_all_low"))
            | (pl.col("within_100_of_plus_500") & pl.col("beyond_all_high"))
        )
        & (pl.col("group") != "ALL"),
    )
    report.table(
        title="Part D, contrast (d): step of each group on 7 December (planned)",
        frame=table,
        name="part_d_steps",
    )
    report.add(
        "`rule_could_pass` is `yes` when the rule can be met at all: a step within 100 MW of "
        "-500 MW can lie below every comparison day only if the smallest comparison step is "
        "above -600 MW, and a step within 100 MW of +500 MW can lie above every comparison day "
        "only if the largest comparison step is below +600 MW. `band_p2_5` and `band_p97_5` are "
        "the 2.5th and 97.5th percentiles of the comparison steps."
    )
    near = table.filter(pl.col("within_100_of_minus_500") | pl.col("within_100_of_plus_500")).sort(
        "window", "group"
    )
    if near.is_empty():
        report.add("No group has a step within 100 MW of 500 MW in either direction.")
    for row in near.iter_rows(named=True):
        report.add(
            f"In {row['window']}, the {row['group']} step on 7 December was {row['step_mw']:+,.0f} "
            f"MW. It was larger than {row['n_below']} of {row['M']} comparison days and smaller "
            f"than {row['n_above']} (comparison range {row['band_min']:+,.0f} to "
            f"{row['band_max']:+,.0f} MW; rule could pass: {row['rule_could_pass']})."
        )
    report.add(
        "Rows (group and window, including `ALL`) with a comparison-day drop above 600 MW "
        f"(`band_min` below -600): {table.filter(pl.col('band_min') < -600).height} of "
        f"{table.height}."
    )
    report.add(
        "Rows where an exact 500 MW drop could not rank beyond every comparison day "
        f"(`band_min` at or below -500): "
        f"{table.filter(pl.col('band_min') <= -EMERGENCY_MW).height} of {table.height}."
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
    "fou:TOTAL_EXCL_WIND_OTHER",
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
                if band_values:
                    row["value_minus_median_band"] = float(value) - float(median(band_values))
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
    near_subjects = pl.concat(
        [
            long.filter(
                (pl.col("key") == day)
                & pl.col("metric").is_in(list(PART_E_METRICS))
                & pl.col("window").is_in([window.key, "daily"])
            ).select(pl.col("key").cast(pl.String).alias("subject"), "window", "metric", "value")
            for day, window in hulls.items()
        ]
    )
    day_levels = {
        str(d): ctx.era5.get(d, ctx.prev2[d]) for d in hulls if d in ctx.prev2 or d in ctx.era5
    }
    day_errors = {str(d): ctx.prev2[d] for d in hulls if d in ctx.prev2}
    save(
        frame=rank_with(ctx=ctx, subjects=near_subjects, temperatures=(day_levels, day_errors)),
        name="part_e_ranks_with_near",
    )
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
            "days are exploratory context. Every day is read at 12:00 UTC on D-1, so these ranks "
            "are like-for-like across days but not with Part B, which reads each notice at its own "
            "clock offset. `value_minus_median_band` is the value minus the band median, the way "
            f"to read wind MW. {WIND_NOTE} {TSDF_NOTE}"
        ),
    )


# ---------------------------------------------------------------------------------------------
# Sensitivities
# ---------------------------------------------------------------------------------------------


def hourly_d1(*, ctx: Context, offset: int) -> pl.DataFrame:
    """Return the hourly D-1 12:00 table (WINDFOR, outturn, wind error) for every day."""
    _, hourly = build_tables(
        series=ctx.series,
        half_hourly_targets=day_targets(days=[DEC_DAYS[0]], step=HALF_HOUR),
        hourly_targets=day_targets(days=ctx.days.all_days, step=HOUR),
        offset=offset,
    )
    return hourly


def wind_ratio_table(*, ctx: Context) -> None:
    """Print the ratio of metered wind outturn to the WINDFOR forecast by forecast level."""
    hourly = hourly_d1(ctx=ctx, offset=ctx.offset).filter(
        pl.col("key").is_in(list(ctx.days.error_days))
        & pl.col("windfor").is_not_null()
        & pl.col("wind_outturn").is_not_null()
        & (pl.col("windfor") > 0)
    )
    edges = (2000.0, 5000.0, 10000.0, 15000.0, 20000.0)
    labels = ("<2,000", "2,000-5,000", "5,000-10,000", "10,000-15,000", "15,000-20,000", ">=20,000")
    index = pl.lit(len(edges))
    for position in range(len(edges) - 1, -1, -1):
        index = pl.when(pl.col("windfor") < edges[position]).then(pl.lit(position)).otherwise(index)
    table = (
        hourly.with_columns(bin_index=index)
        .group_by("bin_index")
        .agg(
            pl.len().alias("hours"),
            (100 * pl.col("wind_outturn").sum() / pl.col("windfor").sum()).alias(
                "outturn_over_forecast_pct"
            ),
            (100 * pl.col("wind_outturn") / pl.col("windfor"))
            .median()
            .alias("median_hourly_ratio_pct"),
            pl.col("wind_err").mean().alias("mean_error_mw"),
        )
        .sort("bin_index")
        .with_columns(windfor_bin_mw=pl.col("bin_index").replace_strict(dict(enumerate(labels))))
        .select(
            "windfor_bin_mw",
            "hours",
            "outturn_over_forecast_pct",
            "median_hourly_ratio_pct",
            "mean_error_mw",
        )
    )
    ctx.report.table(
        title=(
            "Metered wind outturn (`AGWS`) divided by the `WINDFOR` forecast, by forecast level, "
            "forecast-error band days, 12:00 UTC on D-1 (descriptive)"
        ),
        frame=table,
        name="wind_ratio_by_forecast_level",
    )
    ctx.report.add(WIND_NOTE)


def temperature_bias(*, ctx: Context) -> None:
    """Print how far the two Previous Runs temperatures sit from ERA5, over the band days."""
    rows: list[dict[str, object]] = []
    days = sorted(set(ctx.days.levels_days) | set(ctx.days.error_days))
    for label, forecast in (
        ("previous_day2 minus ERA5", ctx.prev2),
        ("previous_day1 minus ERA5", ctx.prev1),
    ):
        diffs = [forecast[d] - ctx.era5[d] for d in days if d in forecast and d in ctx.era5]
        rows.append(
            {
                "difference": label,
                "days": len(diffs),
                "mean_c": sum(diffs) / len(diffs),
                "rms_c": math.sqrt(sum(v * v for v in diffs) / len(diffs)),
            }
        )
    ctx.report.table(
        title="Previous Runs temperature minus ERA5 over band days (descriptive)",
        frame=pl.DataFrame(rows),
        name="temperature_bias",
    )


def prev1_sensitivity(*, ctx: Context) -> None:
    """Rank the 7 and 8 December notices with temperature from `previous_day1` instead."""
    dec = ctx.notices.filter(pl.col("day").is_in(list(DEC_DAYS)))
    metrics = (
        "ndf_mean",
        "windfor_mean",
        "wind_outturn_mean",
        "melngc_min",
        "lolp_dm_min",
        "ndf_err_mean",
        "wind_err_mean",
    )
    subjects = subjects_from_day_long(ctx=ctx, metrics=metrics, notices=dec)
    default = notice_temperatures(ctx=ctx)
    swapped = {
        notice_id: ctx.prev1[day]
        for notice_id, day in dec.select("notice_id", "day").iter_rows()
        if day in ctx.prev1
    }
    outs: list[pl.DataFrame] = []
    for label, temps in (
        ("ERA5 or previous_day2 (levels); previous_day2 (errors)", default),
        ("previous_day1", (swapped, swapped)),
    ):
        outs.append(
            rank_with(ctx=ctx, subjects=subjects, temperatures=temps).select(
                pl.lit(label).alias("subject_temperature_source"),
                "subject",
                "window",
                "metric",
                "value",
                "subject_temp_c",
                "n_below_near",
                "n_above_near",
                "M_near",
                "band_median_near",
                "max_gap_c",
            )
        )
    ctx.report.table(
        title=(
            "Sensitivity: nearest-40 ranks of the 7 and 8 December notices with the notice day's "
            "temperature from `previous_day1` (exploratory)"
        ),
        frame=pl.concat(outs).sort("subject", "metric", "subject_temperature_source"),
        name="sensitivity_previous_day1",
    )


def offset_sensitivity(*, ctx: Context) -> None:
    """Rank the wind inputs of 7 and 8 December at the scanned label offset and at offset 0."""
    morning = Window(start_min=7 * 60, end_min=12 * 60)
    outs: list[pl.DataFrame] = []
    for offset in (ctx.offset, 0):
        hourly = hourly_d1(ctx=ctx, offset=offset)
        half, _ = build_tables(
            series=ctx.series,
            half_hourly_targets=day_targets(days=[DEC_DAYS[0]], step=HALF_HOUR),
            hourly_targets=day_targets(days=[DEC_DAYS[0]], step=HOUR),
            offset=offset,
        )
        wide = window_stats(half=half, hourly=hourly, window=morning, restrict=True)
        long = long_stats(wide=wide)
        for metric, days, band_t in (
            ("wind_err_mean", ctx.days.error_days, ctx.prev2),
            ("wind_outturn_mean", ctx.days.levels_days, ctx.era5),
        ):
            subjects = long.filter(
                pl.col("key").is_in(list(DEC_DAYS)) & (pl.col("metric") == metric)
            )
            subjects = subjects.select(
                pl.col("key").cast(pl.String).alias("subject"), "window", "metric", "value"
            )
            temps = {
                str(day): value
                for day in DEC_DAYS
                if (
                    value := ctx.era5.get(day, ctx.prev2.get(day))
                    if metric != "wind_err_mean"
                    else ctx.prev2.get(day)
                )
                is not None
            }
            outs.append(
                rank_rows(
                    subjects=subjects,
                    band=long.filter(pl.col("metric") == metric),
                    band_days=days,
                    band_temperature=band_t,
                    subject_temperature=temps,
                ).with_columns(label_offset_half_hours=pl.lit(offset))
            )
    ctx.report.table(
        title=(
            "Sensitivity: wind label offset, 7 and 8 December 07:00-12:00, 12:00 UTC on D-1 "
            "(exploratory)"
        ),
        frame=pl.concat(outs, how="diagonal_relaxed"),
        name="sensitivity_wind_offset",
    )
    ctx.report.add(
        f"The study keeps the offset of {ctx.offset} half-hours on physical grounds; offset 0 is "
        "shown for comparison. " + WIND_NOTE
    )


def sensitivities(*, ctx: Context) -> None:
    """Write the sensitivity checks."""
    ctx.report.heading(text="Sensitivity checks")
    temperature_bias(ctx=ctx)
    prev1_sensitivity(ctx=ctx)
    offset_sensitivity(ctx=ctx)


# ---------------------------------------------------------------------------------------------
# Tables for the figures
# ---------------------------------------------------------------------------------------------

TIMELINE_DAYS: Final[tuple[date, ...]] = tuple(date(2026, 12, d) for d in range(6, 10))
COVERAGE_DAYS: Final[tuple[date, ...]] = tuple(date(2026, 12, d) for d in range(5, 9))


def timeline_table(*, ctx: Context) -> None:
    """Save the hourly wind and demand series of 6 to 9 December, forecasts read at D-1 12:00."""
    half, hourly = build_tables(
        series=ctx.series,
        half_hourly_targets=day_targets(days=TIMELINE_DAYS, step=HALF_HOUR),
        hourly_targets=day_targets(days=TIMELINE_DAYS, step=HOUR),
        offset=ctx.offset,
    )
    save(
        frame=half.select(
            "start_time", pl.col("indo").alias("indo_mw"), pl.col("ndf").alias("ndf_mw")
        ).sort("start_time"),
        name="timeline_demand_halfhourly",
    )
    demand = (
        half.with_columns(hour=pl.col("start_time").dt.truncate("1h"))
        .group_by("hour")
        .agg(
            pl.col("indo").mean().alias("indo_mw"),
            pl.col("ndf").mean().alias("ndf_mw"),
            pl.col("indo").count().alias("n_indo"),
            pl.col("ndf").count().alias("n_ndf"),
        )
        .with_columns(
            indo_mw=pl.when(pl.col("n_indo") == 2).then(pl.col("indo_mw")),
            ndf_mw=pl.when(pl.col("n_ndf") == 2).then(pl.col("ndf_mw")),
        )
        .select("hour", "indo_mw", "ndf_mw")
    )
    table = (
        hourly.select(
            "start_time",
            pl.col("wind_outturn").alias("wind_outturn_mw"),
            pl.col("windfor").alias("windfor_mw"),
        )
        .join(demand, left_on="start_time", right_on="hour", how="left")
        .sort("start_time")
    )
    save(frame=table, name="timeline_hourly")


def ndf_coverage_table(*, ctx: Context) -> pl.DataFrame:
    """Save how many half-hours of day D each NDF issue holds, for 5 to 8 December and all days."""
    ndf = ctx.series.ndf.select("publish_time", "start_time")
    parts: list[pl.DataFrame] = []
    for day in ctx.days.all_days:
        midnight = utc(day=day)
        held = (
            ndf.filter(
                (pl.col("start_time") >= midnight)
                & (pl.col("start_time") < midnight + timedelta(days=1))
                & (pl.col("publish_time") >= midnight - timedelta(days=3))
            )
            .group_by("publish_time")
            .agg(
                pl.col("start_time").min().alias("first_start_time"),
                pl.col("start_time").max().alias("last_start_time"),
                pl.len().alias("half_hours_of_day"),
            )
            .with_columns(
                day=pl.lit(day),
                hours_from_day_start=(pl.col("publish_time") - midnight).dt.total_seconds() / 3600,
            )
        )
        parts.append(held)
    for day in COVERAGE_DAYS:
        if day in ctx.days.all_days:
            continue
        midnight = utc(day=day)
        parts.append(
            ndf.filter(
                (pl.col("start_time") >= midnight)
                & (pl.col("start_time") < midnight + timedelta(days=1))
                & (pl.col("publish_time") >= midnight - timedelta(days=3))
            )
            .group_by("publish_time")
            .agg(
                pl.col("start_time").min().alias("first_start_time"),
                pl.col("start_time").max().alias("last_start_time"),
                pl.len().alias("half_hours_of_day"),
            )
            .with_columns(
                day=pl.lit(day),
                hours_from_day_start=(pl.col("publish_time") - midnight).dt.total_seconds() / 3600,
            )
        )
    every = pl.concat(parts)
    sample = every.filter(pl.col("day").is_in(list(COVERAGE_DAYS))).with_columns(
        scope=pl.lit("sample day")
    )
    all_days = list(ctx.days.all_days)
    per_bin = (
        every.filter(pl.col("day").is_in(all_days))
        .with_columns(hour_bin=pl.col("hours_from_day_start").floor())
        .group_by("day", "hour_bin")
        .agg(pl.col("half_hours_of_day").sum())
        .group_by("hour_bin")
        .agg(
            pl.col("half_hours_of_day").median().alias("median_half_hours_of_day"),
            pl.len().alias("days_with_issue"),
        )
        .sort("hour_bin")
        .with_columns(scope=pl.lit("median over comparison and notice days"))
    )
    notice_days = set(ctx.notices["day"].to_list())
    comparison = sorted(set(ctx.days.error_days) | set(ctx.days.levels_days))
    at_eleven_days = sorted(set(comparison) | notice_days)
    issues = ndf.select("publish_time").unique().sort("publish_time")
    per_issue_day = ndf.group_by("publish_time", pl.col("start_time").dt.date().alias("day")).agg(
        pl.len().alias("half_hours_of_day")
    )
    cutoffs = pl.DataFrame(
        {
            "day": at_eleven_days,
            "cutoff": [utc(day=d - timedelta(days=1), hour=11) for d in at_eleven_days],
        },
        schema={"day": pl.Date, "cutoff": UTC_DATETIME},
    ).sort("cutoff")
    at_eleven = (
        cutoffs.join_asof(
            issues.rename({"publish_time": "latest_issue"}).with_columns(
                publish_time=pl.col("latest_issue")
            ),
            left_on="cutoff",
            right_on="publish_time",
            strategy="backward",
        )
        .join(
            per_issue_day.rename({"publish_time": "latest_issue"}),
            on=["latest_issue", "day"],
            how="left",
        )
        .select(
            "day",
            pl.col("latest_issue").alias("publish_time"),
            pl.col("half_hours_of_day").fill_null(0),
            pl.col("day").is_in(sorted(notice_days)).alias("is_notice_day"),
            pl.lit("comparison day at 11:00").alias("scope"),
        )
        .sort("day")
    )
    at_eleven_median = pl.DataFrame(
        {
            "scope": ["median over comparison days at 11:00"],
            "median_half_hours_of_day": [
                float(
                    median(
                        at_eleven.filter(pl.col("day").is_in(comparison))[
                            "half_hours_of_day"
                        ].to_list()
                    )
                )
            ],
            "days_with_issue": [len(comparison)],
        },
        schema={
            "scope": pl.String,
            "median_half_hours_of_day": pl.Float64,
            "days_with_issue": pl.UInt32,
        },
    )
    save(
        frame=pl.concat(
            [sample, per_bin, at_eleven, at_eleven_median], how="diagonal_relaxed"
        ).sort("scope", "day", "publish_time", "hour_bin"),
        name="ndf_issue_coverage",
    )
    return pl.concat([at_eleven, at_eleven_median], how="diagonal_relaxed")


def nearest_sets(
    *, ctx: Context, centres: Mapping[date, float] | None = None
) -> dict[date, set[date]]:
    """Return the 40 levels-band days nearest in ERA5 temperature to each of 7 and 8 December.

    Args:
        ctx: The shared context.
        centres: The temperature to centre each set on; the default is the ERA5 temperature of
            the day or, where ERA5 is missing, its `previous_day2` forecast.

    Returns:
        The set of nearest levels-band days, keyed by each of 7 and 8 December.
    """
    nearest: dict[date, set[date]] = {}
    for target in DEC_DAYS:
        temp = (
            ctx.era5.get(target, ctx.prev2.get(target)) if centres is None else centres.get(target)
        )
        candidates = [d for d in ctx.days.levels_days if d in ctx.era5]
        if temp is None:
            nearest[target] = set()
            continue
        centre: float = temp
        ranked = sorted(candidates, key=lambda d: (abs(ctx.era5[d] - centre), d))[:NEAR_DAYS]
        nearest[target] = set(ranked)
    return nearest


def nearest_set_summary(
    *, ctx: Context, sets: Mapping[date, set[date]], centres: Mapping[date, float]
) -> pl.DataFrame:
    """Summarise nearest-40 sets: the centre, the largest gap, and the temperature span."""
    rows: list[dict[str, object]] = []
    for target in DEC_DAYS:
        members = sorted(sets[target])
        temps = [ctx.era5[d] for d in members]
        centre = centres.get(target)
        rows.append(
            {
                "target_day": target,
                "target_temperature_c": centre,
                "n_days": len(members),
                "max_gap_c": max(abs(t - centre) for t in temps) if temps and centre else None,
                "t_min_c": min(temps) if temps else None,
                "t_max_c": max(temps) if temps else None,
            }
        )
    return pl.DataFrame(rows)


def band_temperature_table(*, ctx: Context) -> pl.DataFrame:
    """Save the daily mean temperature of every comparison day and notice day, with its source."""
    notice_days = sorted(set(ctx.notices["day"].to_list()))
    levels = set(ctx.days.levels_days)
    errors = set(ctx.days.error_days)
    days = sorted(levels | errors | set(notice_days))
    nearest = nearest_sets(ctx=ctx)
    rows = []
    for day in days:
        if day in ctx.era5:
            temp, source = ctx.era5[day], "ERA5"
        elif day in ctx.prev2:
            temp, source = ctx.prev2[day], "previous_day2"
        else:
            temp, source = None, None
        rows.append(
            {
                "day": day,
                "temperature_c": temp,
                "temperature_source": source,
                "era5_c": ctx.era5.get(day),
                "previous_day2_c": ctx.prev2.get(day),
                "in_levels_band": day in levels,
                "in_error_band": day in errors,
                "is_notice_day": day in notice_days,
                "is_nearest_40_to_dec7": day in nearest[DEC_DAYS[0]],
                "is_nearest_40_to_dec8": day in nearest[DEC_DAYS[1]],
            }
        )
    save(frame=pl.DataFrame(rows), name="band_day_temperature")
    sets: list[dict[str, object]] = []
    for target, label in zip(DEC_DAYS, ("dec7", "dec8"), strict=True):
        target_t = ctx.era5.get(target, ctx.prev2.get(target))
        members = sorted(nearest[target])
        temps = [ctx.era5[d] for d in members]
        sets.append(
            {
                "set": f"nearest_40_to_{label}",
                "target_day": target,
                "target_temperature_c": target_t,
                "n_days": len(members),
                "max_gap_c": max(abs(t - target_t) for t in temps)
                if temps and target_t is not None
                else None,
                "t_min_c": min(temps) if temps else None,
                "t_max_c": max(temps) if temps else None,
            }
        )
    sets_frame = pl.DataFrame(sets)
    save(frame=sets_frame, name="nearest40_sets")
    return sets_frame


def figure_tables(*, ctx: Context) -> None:
    """Save the tables that the charts read and that no report table already holds."""
    timeline_table(ctx=ctx)
    coverage = ndf_coverage_table(ctx=ctx)
    sets = band_temperature_table(ctx=ctx)
    report = ctx.report
    report.heading(text="Inputs to the figures (descriptive)")
    report.add(
        "The issue of the day-ahead national demand forecast (`NDF`) that was the latest at 11:00 "
        "UTC on D-1 holds only some of the 48 half-hours of day D. `half_hours_of_day` counts "
        "the half-hours of day D in that issue (0 if it holds none). The median over the "
        "comparison days is in the last row."
    )
    report.table(
        title="NDF half-hours of day D held by the latest issue at 11:00 UTC on D-1 (descriptive)",
        frame=coverage.filter(
            pl.col("day").is_in([*DEC_DAYS, date(2026, 12, 4)]) | pl.col("day").is_null()
        ).select("scope", "day", "publish_time", "half_hours_of_day", "median_half_hours_of_day"),
    )
    report.add(
        "`nearest40_sets` holds, for each of 7 and 8 December, the 40 levels-band days nearest in "
        "ERA5 daily mean temperature (the temperature of the notice day is the `previous_day2` "
        "forecast, because ERA5 is not yet published). `max_gap_c` is the largest temperature "
        "gap, and `t_min_c` and `t_max_c` bound the set."
    )
    report.table(title="Nearest-40 temperature sets (descriptive)", frame=sets)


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
        "result existed. Tables headed (exploratory) are everything else, and tables headed "
        "(post hoc) hold a comparison chosen after seeing results. There is no "
        'multiple-comparison correction. "TSDF" and "`ITSDO`" mean '
        f"{TSDF_LABEL}; they are not national demand and are exploratory throughout. "
        'A rank reads: "larger than `n_below` of `M` days" and '
        '"smaller than `n_above` of `M` days" (ties count as neither); the band is every '
        "comparison day (`_all`) or the 40 comparison days nearest in daily mean GB temperature "
        "(`_near`, with the largest temperature gap `max_gap_c`). A band day enters a metric's "
        "band only if the day has that metric, so `M` can differ between metrics.",
        "{{PROBLEMS}}",
    )
    notices, _cancellations, earlier_days = build_notices(report=report)
    notices = add_notice_columns(notices=notices)
    part_a(report=report, notices=notices)
    report.heading(text="Comparison days and forecast selection")
    sets = build_day_sets(notices=notices, earlier_notice_days=earlier_days, report=report)
    temperature = load_temperature()
    era5, prev1, prev2 = temperature_maps(temperature=temperature)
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
    both_days = sorted(set(sets.levels_days) | set(sets.error_days))
    diffs = [prev2[d] - era5[d] for d in both_days if d in prev2 and d in era5]
    prev2_rms = math.sqrt(sum(v * v for v in diffs) / len(diffs))
    report.problem(
        text=(
            "Temperature: `era5_mean_c` is missing for 5 to 12 December 2026 (ERA5 trails real "
            "time by about 5 days), so the levels-band temperature of 7 and 8 December is the "
            f"`previous_day2` forecast (rms difference from ERA5 {prev2_rms:.2f} degC over the "
            "band days). "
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
        prev1=prev1,
        prev2=prev2,
        day_long=day_long,
    )
    first_wide = part_b(ctx=ctx, remit=remit, fou=fou)
    part_c(ctx=ctx, remit=remit, first_wide=first_wide)
    part_d(ctx=ctx, flows=flows)
    part_e(ctx=ctx)
    sensitivities(ctx=ctx)
    figure_tables(ctx=ctx)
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
