r"""Validate the raw Elexon and Open-Meteo data of the December 2026 supply-alerts study.

Run after `fetch_elexon.py` has finished, and again after a re-run of it:

    uv run python studies/neso_dec_2026_alerts/validate_raw.py

The script runs the `data-validation` checklist on every source under
`data/studies/neso_dec_2026_alerts/raw/` and writes `report_validation.md` beside that folder. The
report starts with a numbered list of every data problem found, each with how it was detected, then
gives one section per source. A source with no problem says so explicitly. The script changes no
raw file.

Every timestamp is UTC. The settlement date and period are UK local time, so the script converts
them before comparing them with `start_time`.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final
from zoneinfo import ZoneInfo

import polars as pl
from fetch_elexon import (
    CITIES,
    RAW_DIR,
    RECENT_LAG,
    REMIT_DIR_NAME,
    SOURCES,
    TEMPERATURE_DIR_NAME,
    TEMPERATURE_WINDOWS,
    WINTER_WINDOWS,
    Chunk,
    Source,
    source_chunks,
)

REPORT_PATH: Final[Path] = RAW_DIR.parent / "report_validation.md"
LONDON: Final[ZoneInfo] = ZoneInfo("Europe/London")
UTC_DATETIME: Final[pl.Datetime] = pl.Datetime(time_unit="us", time_zone="UTC")
HALF_HOUR: Final[timedelta] = timedelta(minutes=30)
HOUR: Final[timedelta] = timedelta(hours=1)
CHUNK_TIME_FORMAT: Final[str] = "%Y-%m-%dT%H:%M:%SZ"
MAX_ROWS_SHOWN: Final[int] = 25

FIRST_NOTICE_DAY: Final[date] = date(2026, 11, 1)
LAST_NOTICE_DAY: Final[date] = date(2026, 12, 11)
EXAMPLE_REMIT_CUTOFF: Final[datetime] = datetime(2026, 12, 6, 23, 20, tzinfo=UTC)
"""The stated issue time of the first notice for 7 December, used as the example cutoff."""
AGWS_TAIL: Final[timedelta] = timedelta(hours=2)
"""How long after its start time `AGWS` publishes a value, with a margin."""
AGWS_GAP_DAYS: Final[tuple[date, date]] = (date(2026, 12, 1), date(2026, 12, 3))
"""The days for which Elexon published no `AGWS` data, inclusive."""

DEMAND_BOUNDS_MW: Final[tuple[float, float]] = (8_000.0, 60_000.0)
"""Plausible national demand in a winter half-hour. GB winter peaks are about 45 GW."""
WIND_MAX_MW: Final[float] = 25_000.0
SHIFT_RANGE: Final[range] = range(-4, 5)
"""The shifts, in half-hours, tried by the label-shift check."""

FUEL_BOUNDS_MW: Final[dict[str, tuple[float, float]]] = {
    "BIOMASS": (0.0, 5_000.0),
    "CCGT": (0.0, 35_000.0),
    "COAL": (0.0, 5_000.0),
    "NPSHYD": (0.0, 2_500.0),
    "NUCLEAR": (0.0, 8_000.0),
    "OCGT": (0.0, 3_000.0),
    "OIL": (0.0, 500.0),
    "OTHER": (0.0, 6_000.0),
    "PS": (-3_500.0, 3_500.0),
    "WIND": (0.0, WIND_MAX_MW),
}
"""Plausible half-hourly output by fuel type in `FUELHH`, with negative values only for pumping."""

INTERCONNECTOR_CODES: Final[dict[str, str]] = {
    "Eleclink (INTELEC)": "INTELEC",
    "Ireland(East-West)": "INTEW",
    "France(IFA)": "INTFR",
    "Ireland (Greenlink)": "INTGRNL",
    "IFA2 (INTIFA2)": "INTIFA2",
    "Northern Ireland(Moyle)": "INTIRL",
    "Netherlands(BritNed)": "INTNED",
    "Belgium (Nemolink)": "INTNEM",
    "North Sea Link (INTNSL)": "INTNSL",
    "Denmark (Viking link)": "INTVKL",
}
"""The `FUELHH` fuel type of each interconnector name in `/generation/outturn/interconnectors`."""
INTERCONNECTOR_RATING_MW: Final[dict[str, float]] = {
    "INTELEC": 1_000.0,
    "INTEW": 500.0,
    "INTFR": 2_000.0,
    "INTGRNL": 500.0,
    "INTIFA2": 1_000.0,
    "INTIRL": 500.0,
    "INTNED": 1_000.0,
    "INTNEM": 1_000.0,
    "INTNSL": 1_400.0,
    "INTVKL": 1_400.0,
}
"""Nominal rating of each interconnector, from the operators' public descriptions."""
RATING_TOLERANCE: Final[float] = 1.15
"""A flow up to 15% above the nominal rating is not flagged."""

TEMPERATURE_BOUNDS_C: Final[tuple[float, float]] = (-15.0, 25.0)
TEMPERATURE_PRODUCTS: Final[tuple[str, ...]] = ("era5", "previous_day1", "previous_day2")


@dataclass(frozen=True)
class Problem:
    """One data problem and how it was detected."""

    source: str
    text: str
    how: str


@dataclass
class Section:
    """The report text of one source, with the problems found in it."""

    name: str
    lines: list[str] = field(default_factory=list)
    problems: list[Problem] = field(default_factory=list)

    def add(self, *lines: str) -> None:
        """Append lines, each followed by a blank line."""
        for line in lines:
            self.lines.append(line)
            self.lines.append("")

    def add_table(self, *, title: str, frame: pl.DataFrame, max_rows: int = MAX_ROWS_SHOWN) -> None:
        """Append a bold title and the frame as a markdown table."""
        self.add(f"**{title}**", table(frame=frame, max_rows=max_rows))

    def problem(self, *, text: str, how: str) -> None:
        """Record a data problem."""
        self.problems.append(Problem(source=self.name, text=text, how=how))


def number(*, value: object) -> float:
    """Return a number taken from a polars aggregate as a float, treating null as 0."""
    if value is None:
        return 0.0
    if isinstance(value, int | float):
        return float(value)
    raise TypeError(f"not a number: {value!r}")


def format_cell(*, value: object) -> str:
    """Format one table cell."""
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.astimezone(UTC).strftime("%Y-%m-%d %H:%M")
    if isinstance(value, float):
        return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3f}"
    return str(value).replace("|", "/").replace("\n", " ")


def table(*, frame: pl.DataFrame, max_rows: int = MAX_ROWS_SHOWN) -> str:
    """Render a frame as a markdown table, with a note if rows were left out."""
    if frame.is_empty():
        return "(no rows)"
    header = "| " + " | ".join(frame.columns) + " |"
    separator = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = [
        "| " + " | ".join(format_cell(value=value) for value in row) + " |"
        for row in frame.head(max_rows).iter_rows()
    ]
    text = "\n".join([header, separator, *rows])
    if frame.height > max_rows:
        text += f"\n\n({frame.height - max_rows} more rows not shown)"
    return text


def load(*, name: str) -> tuple[pl.DataFrame, int]:
    """Load every parquet file of a raw folder.

    Args:
        name: The name of the folder under the raw data directory.

    Returns:
        The combined frame (empty chunk files have no columns) and the number of files.
    """
    paths = sorted((RAW_DIR / name).glob("*.parquet"))
    if not paths:
        return pl.DataFrame(), 0
    frames = [pl.read_parquet(path) for path in paths]
    return pl.concat(frames, how="diagonal_relaxed"), len(paths)


def london_midnight_utc(*, day: date) -> datetime:
    """Return the instant of 00:00 UK local time on `day`, in UTC."""
    return datetime(day.year, day.month, day.day, tzinfo=LONDON).astimezone(UTC)


def local_day_expr(*, column: str = "start_time") -> pl.Expr:
    """Return the UK local date of a UTC timestamp column."""
    return pl.col(column).dt.convert_time_zone("Europe/London").dt.date()


def expected_half_hours(*, days: Sequence[date]) -> pl.Series:
    """Return every half-hour start time of the given UK local days, in UTC."""
    values: list[datetime] = []
    for day in days:
        cursor = london_midnight_utc(day=day)
        stop = london_midnight_utc(day=day + timedelta(days=1))
        while cursor < stop:
            values.append(cursor)
            cursor += HALF_HOUR
    return pl.Series("start_time", values, dtype=UTC_DATETIME)


def chunk_start(*, source: Source, chunk: Chunk) -> datetime:
    """Return the first instant a chunk's request covers."""
    if source.by_settlement_date:
        return london_midnight_utc(day=date.fromisoformat(chunk.key.split("_")[0]))
    return datetime.strptime(chunk.params["publishDateTimeFrom"], CHUNK_TIME_FORMAT).replace(
        tzinfo=UTC
    )


def due_chunks(*, source: Source, now: datetime) -> tuple[list[Chunk], list[Chunk]]:
    """Split a source's planned chunks into the due ones and the ones too recent to fetch."""
    chunks = source_chunks(source=source)
    due = [chunk for chunk in chunks if chunk.ends_at <= now - RECENT_LAG]
    return due, [chunk for chunk in chunks if chunk.ends_at > now - RECENT_LAG]


def expected_days(*, source: Source, chunks: Sequence[Chunk]) -> list[date]:
    """Return the UK local days whose data the fetched chunks should hold completely.

    A settlement-date chunk holds the days in its key. A publish-time chunk holds a day only if
    the day lies inside a run of contiguous chunks, because an outturn value is published after
    its start time.
    """
    if source.by_settlement_date:
        days: set[date] = set()
        for chunk in chunks:
            first, last = (date.fromisoformat(part) for part in chunk.key.split("_"))
            days |= {first + timedelta(days=offset) for offset in range((last - first).days + 1)}
        return sorted(days)
    segments: list[tuple[datetime, datetime]] = []
    for chunk in sorted(chunks, key=lambda item: chunk_start(source=source, chunk=item)):
        start = chunk_start(source=source, chunk=chunk)
        if segments and segments[-1][1] == start:
            segments[-1] = (segments[-1][0], chunk.ends_at)
        else:
            segments.append((start, chunk.ends_at))
    days = set()
    for start, end in segments:
        day = start.date() - timedelta(days=1)
        while london_midnight_utc(day=day) < end:
            if (
                london_midnight_utc(day=day) >= start
                and london_midnight_utc(day=day + timedelta(days=1)) <= end
            ):
                days.add(day)
            day += timedelta(days=1)
    return sorted(days)


def collapse_ranges(
    *, frame: pl.DataFrame, time_col: str, step: timedelta, extra: Sequence[pl.Expr] = ()
) -> pl.DataFrame:
    """Merge consecutive timestamps (`step` apart) into first, last, and count rows."""
    return (
        frame.sort(time_col)
        .with_columns(
            run=(pl.col(time_col).diff() != step).fill_null(value=True).cum_sum(),
        )
        .group_by("run", maintain_order=True)
        .agg(
            pl.col(time_col).first().alias("first"),
            pl.col(time_col).last().alias("last"),
            pl.len().alias("n"),
            *extra,
        )
        .drop("run")
    )


def source_overview(*, section: Section, df: pl.DataFrame, files: int, name: str) -> None:
    """Add the row count, file count, and nulls of a source."""
    section.add(f"Rows: {df.height:,} in {files} files.")
    if df.is_empty():
        return
    nulls = {column: count for column, count in df.null_count().row(0, named=True).items() if count}
    nans = {
        column: int(df[column].is_nan().sum())
        for column in df.columns
        if df.schema[column] in (pl.Float32, pl.Float64) and df[column].is_nan().sum()
    }
    section.add(
        "Null counts by column: "
        + (", ".join(f"`{c}` {n:,}" for c, n in nulls.items()) if nulls else "none")
        + ". NaN counts: "
        + (", ".join(f"`{c}` {n:,}" for c, n in nans.items()) if nans else "none")
        + "."
    )
    if nans:
        section.problem(text=f"{name} holds float NaN values: {nans}.", how="NaN count per column.")


def check_missing_chunks(*, section: Section, source: Source, now: datetime) -> list[Chunk]:
    """Check that every chunk the fetch script should have written exists, and return those."""
    due, not_due = due_chunks(source=source, now=now)
    missing = [
        chunk.key for chunk in due if not (RAW_DIR / source.name / f"{chunk.key}.parquet").exists()
    ]
    section.add(
        f"Chunks: {len(due)} due, {len(not_due)} not yet fetchable "
        f"(they end within {RECENT_LAG} of the run)"
        + (f"; the first is `{not_due[0].key}`." if not_due else ".")
    )
    if missing:
        section.problem(
            text=f"{source.name}: {len(missing)} chunk files are missing, e.g. {missing[:3]}.",
            how="Each planned chunk file name was looked up in the folder.",
        )
    return due


def check_period_convention(*, section: Section, df: pl.DataFrame, name: str) -> None:
    """Check `settlement_date` and `settlement_period` against the UTC `start_time`."""
    if not {"settlement_date", "settlement_period", "start_time"} <= set(df.columns):
        return
    checked = df.select(
        "start_time",
        "settlement_date",
        "settlement_period",
        date_ok=pl.col("settlement_date") == local_day_expr(),
        period_expected=(
            (
                pl.col("start_time")
                - pl.col("settlement_date")
                .cast(pl.Datetime("us"))
                .dt.replace_time_zone("Europe/London")
                .dt.convert_time_zone("UTC")
            ).dt.total_minutes()
            // 30
            + 1
        ),
    )
    bad_dates = checked.filter(~pl.col("date_ok"))
    bad_periods = checked.filter(pl.col("period_expected") != pl.col("settlement_period"))
    section.add(
        f"Settlement convention: `settlement_date` differs from the UK local date of "
        f"`start_time` on {bad_dates.height:,} rows; `settlement_period` differs from "
        f"`(start_time - local midnight) / 30 min + 1` on {bad_periods.height:,} rows."
    )
    if bad_dates.height:
        section.problem(
            text=f"{name}: settlement_date disagrees with start_time on {bad_dates.height:,} rows.",
            how="Compared settlement_date with start_time converted to Europe/London.",
        )
        section.add_table(title="Examples", frame=bad_dates.head(5))
    if bad_periods.height:
        section.problem(
            text=f"{name}: settlement_period disagrees with start_time on "
            f"{bad_periods.height:,} rows.",
            how="Recomputed the period from start_time and the local midnight of settlement_date.",
        )
        section.add_table(title="Examples", frame=bad_periods.head(5))


def check_duplicates(
    *, section: Section, df: pl.DataFrame, key: Sequence[str], name: str, what: str
) -> None:
    """Report the rows that share a key."""
    duplicated = df.filter(pl.struct(key).is_duplicated())
    identical = df.filter(df.is_duplicated()).height
    section.add(
        f"Duplicate keys {tuple(key)} ({what}): {duplicated.height:,} rows, of which "
        f"{min(identical, duplicated.height):,} are copies of an entire row."
    )
    if duplicated.height:
        section.problem(
            text=f"{name}: {duplicated.height:,} rows share a key {tuple(key)}, "
            f"{min(identical, duplicated.height):,} of them copies of an entire row.",
            how=f"Counted rows with a duplicated {tuple(key)}.",
        )
        section.add_table(title="Examples", frame=duplicated.sort(key).head(6))


def check_range(
    *,
    section: Section,
    df: pl.DataFrame,
    value_col: str,
    bounds: Mapping[str, tuple[float, float]],
    series_col: str,
    name: str,
) -> None:
    """Report the values outside a per-series plausible range, and each series' observed range."""
    bounds_frame = pl.DataFrame(
        {
            series_col: list(bounds),
            "low": [low for low, _ in bounds.values()],
            "high": [high for _, high in bounds.values()],
        }
    )
    joined = df.join(bounds_frame, on=series_col, how="left")
    outside = joined.filter(
        (pl.col(value_col) < pl.col("low")) | (pl.col(value_col) > pl.col("high"))
    )
    observed = (
        df.group_by(series_col)
        .agg(
            min=pl.col(value_col).min(),
            p01=pl.col(value_col).quantile(0.01),
            median=pl.col(value_col).median(),
            p99=pl.col(value_col).quantile(0.99),
            max=pl.col(value_col).max(),
        )
        .join(bounds_frame, on=series_col, how="left")
        .sort(series_col)
    )
    section.add_table(
        title=f"Observed `{value_col}` range against plausible bounds", frame=observed
    )
    if outside.height:
        by_series = outside.group_by(series_col).agg(
            n=pl.len(), min=pl.col(value_col).min(), max=pl.col(value_col).max()
        )
        section.problem(
            text=f"{name}: {outside.height:,} values of `{value_col}` lie outside the plausible "
            f"range, by {series_col}: "
            + "; ".join(
                f"{row[series_col]} {row['n']:,} (min {row['min']:,.0f}, max {row['max']:,.0f})"
                for row in by_series.sort(series_col).iter_rows(named=True)
            )
            + ".",
            how="Compared each value with a plausible per-series range (see the table).",
        )
        keep = [
            column
            for column in ("start_time", "publish_time", series_col, value_col)
            if column in df.columns
        ]
        section.add_table(
            title="Largest departures",
            frame=outside.sort(
                pl.max_horizontal(
                    pl.col("low") - pl.col(value_col), pl.col(value_col) - pl.col("high")
                ),
                descending=True,
            )
            .select(keep)
            .head(8),
        )


def stuck_runs(
    *,
    df: pl.DataFrame,
    series_col: str,
    value_col: str,
    step: timedelta,
    min_len: int,
    ignore_zero: bool,
) -> pl.DataFrame:
    """Return the runs of an unchanging value at least `min_len` long, longest first."""
    runs = (
        df.sort(series_col, "start_time")
        .with_columns(
            changed=(
                (pl.col(value_col) != pl.col(value_col).shift(1))
                | (pl.col("start_time").diff() != step)
            )
            .fill_null(value=True)
            .over(series_col)
        )
        .with_columns(run=pl.col("changed").cum_sum().over(series_col))
        .group_by(series_col, "run")
        .agg(
            length=pl.len(),
            value=pl.col(value_col).first(),
            first=pl.col("start_time").first(),
            last=pl.col("start_time").last(),
        )
        .filter(pl.col("length") >= min_len)
    )
    if ignore_zero:
        runs = runs.filter(pl.col("value") != 0)
    return runs.drop("run").sort("length", descending=True)


def check_stuck(
    *,
    section: Section,
    df: pl.DataFrame,
    series_col: str,
    value_col: str,
    step: timedelta,
    min_len: int,
    flag: bool,
    ignore_zero: bool,
    name: str,
) -> None:
    """Report stuck runs; record a problem only where `flag` says a long run is implausible."""
    runs = stuck_runs(
        df=df,
        series_col=series_col,
        value_col=value_col,
        step=step,
        min_len=min_len,
        ignore_zero=ignore_zero,
    )
    section.add(
        f"Stuck runs: {runs.height} runs of at least {min_len} identical consecutive values"
        + (" (zeros ignored)" if ignore_zero else "")
        + "."
    )
    if runs.height:
        section.add_table(title="Longest stuck runs", frame=runs.head(8))
        if flag:
            section.problem(
                text=f"{name}: {runs.height} stuck runs of at least {min_len} identical values, "
                f"the longest {runs['length'][0]} long at value {runs['value'][0]:,.0f} from "
                f"{format_cell(value=runs['first'][0])}.",
                how="Run-length encoding of consecutive identical values per series.",
            )


def tail_times(*, days: Sequence[date], tail: timedelta) -> pl.Series:
    """Return the last `tail` before each run of fetched days.

    An outturn value is published after its start time, so the final start times of a run of
    publish-time chunks cannot be in the data and are exempt from the missing-value check.
    """
    day_set = set(days)
    values: list[datetime] = []
    for day in days:
        if day + timedelta(days=1) not in day_set:
            end = london_midnight_utc(day=day + timedelta(days=1))
            cursor = end - tail
            while cursor < end:
                values.append(cursor)
                cursor += HALF_HOUR
    return pl.Series("start_time", values, dtype=UTC_DATETIME)


def check_grid(
    *,
    section: Section,
    df: pl.DataFrame,
    expected: pl.Series,
    name: str,
    exempt: pl.Series | None = None,
) -> None:
    """Compare the distinct `(series, start_time)` pairs with the full half-hour grid.

    Each series is expected on every grid time from its own first appearance, so a late start
    (a commissioning date) is shown but not counted as missing.
    """
    present = df.select("series", "start_time").unique()
    firsts = present.group_by("series").agg(
        first=pl.col("start_time").min(), last=pl.col("start_time").max(), present=pl.len()
    )
    expected_frame = pl.DataFrame({"start_time": expected})
    grid = firsts.select("series", "first").join(expected_frame, how="cross")
    grid = grid.filter(pl.col("start_time") >= pl.col("first"))
    missing = grid.join(present, on=["series", "start_time"], how="anti")
    if exempt is not None:
        missing = missing.join(pl.DataFrame({"start_time": exempt}), on="start_time", how="anti")
    extra = present.join(expected_frame, on="start_time", how="anti")
    expected_local_days = expected.dt.convert_time_zone("Europe/London").dt.date().unique()
    inside = extra.filter(local_day_expr().is_in(expected_local_days.implode()))
    outside = extra.height - inside.height
    summary = (
        firsts.join(
            grid.group_by("series").agg(expected_after_first=pl.len()), on="series", how="left"
        )
        .join(missing.group_by("series").agg(missing=pl.len()), on="series", how="left")
        .join(extra.group_by("series").agg(outside_grid=pl.len()), on="series", how="left")
        .with_columns(pl.col("missing", "outside_grid").fill_null(0))
        .sort("series")
    )
    section.add_table(
        title=f"Half-hour grid of {expected.len():,} expected start times "
        f"({expected.min():%Y-%m-%d} to {expected.max():%Y-%m-%d} UTC)",
        frame=summary,
    )
    if missing.height:
        ranges = collapse_ranges(
            frame=missing.group_by("start_time").agg(series_affected=pl.len()),
            time_col="start_time",
            step=HALF_HOUR,
            extra=[pl.col("series_affected").max().alias("max_series_affected")],
        )
        section.add_table(title="Missing half-hours, merged into ranges", frame=ranges)
        long_ranges = ranges.filter(pl.col("n") >= 12).sort("n", descending=True)
        long_text = "; ".join(
            f"{format_cell(value=row['first'])} to {format_cell(value=row['last'])} ({row['n']} "
            "half-hours)"
            for row in long_ranges.head(4).iter_rows(named=True)
        )
        section.problem(
            text=f"{name}: {missing.height:,} expected (series, half-hour) pairs are absent, in "
            f"{ranges.height} ranges, the first from {format_cell(value=ranges['first'][0])} "
            f"to {format_cell(value=ranges['last'][0])}."
            + (f" Ranges of 6 hours or longer: {long_text}." if long_text else ""),
            how="Anti-joined the half-hour grid of the fetched days with the rows, per series.",
        )
    section.add(
        f"Rows whose start time lies outside the fetched days (the edge day of a window, or a "
        f"late revision of an old start time): {outside:,}. Rows inside the span but off the "
        f"grid: {inside.height:,}."
    )
    if inside.height:
        section.problem(
            text=f"{name}: {inside.height:,} (series, start time) pairs fall off the expected "
            "grid inside the fetched span.",
            how="Anti-joined the rows with the half-hour grid of the fetched days.",
        )
        section.add_table(title="Rows off the grid", frame=inside.sort("start_time").head(6))


def latest_per_key(*, df: pl.DataFrame, key: Sequence[str]) -> pl.DataFrame:
    """Keep the row with the latest `publish_time` for each key."""
    return df.sort("publish_time").group_by(key, maintain_order=True).last()


def check_revisions(
    *, section: Section, df: pl.DataFrame, key: Sequence[str], value_col: str
) -> pl.DataFrame:
    """Report keys published more than once and whether their values differ; return the latest."""
    multi = df.group_by(key).agg(
        n=pl.len(), distinct_values=pl.col(value_col).n_unique(), first=pl.col("publish_time").min()
    )
    revised = multi.filter(pl.col("n") > 1)
    changed = revised.filter(pl.col("distinct_values") > 1)
    section.add(
        f"Revisions: {revised.height:,} of {multi.height:,} keys {tuple(key)} were published more "
        f"than once, and {changed.height:,} of those changed value. The checks below use the "
        f"latest publication."
    )
    if changed.height:
        section.add_table(title="Examples of revised values", frame=changed.sort("first").head(5))
    return latest_per_key(df=df, key=key)


def issue_cadence(
    *,
    section: Section,
    df: pl.DataFrame,
    days: Sequence[date],
    max_gap: timedelta,
    name: str,
    expect_issues_per_day: int | None = None,
) -> None:
    """Report issues per day, rows per issue, the publish-time horizon, and gaps between issues."""
    issues = df.select("publish_time").unique().sort("publish_time")
    per_day = (
        issues.group_by(local_day_expr(column="publish_time").alias("day"))
        .agg(issues=pl.len())
        .sort("day")
    )
    expected_set = set(days)
    per_day = per_day.filter(pl.col("day").is_in(list(expected_set)))
    seen_days = set(per_day["day"].to_list())
    absent = sorted(expected_set - seen_days)
    mode = per_day["issues"].mode().sort()[0] if per_day.height else 0
    expected_issues = expect_issues_per_day or mode
    deviating = per_day.filter(pl.col("issues") != expected_issues)
    rows_per_issue = df.group_by("publish_time").len()
    section.add(
        f"Issues: {issues.height:,} distinct `publish_time` values from "
        f"{format_cell(value=issues['publish_time'].min())} to "
        f"{format_cell(value=issues['publish_time'].max())}. Issues per UK day: most common "
        f"{expected_issues}; {deviating.height} of {per_day.height} days differ. "
        f"{len(absent)} expected days have no issue."
    )
    section.add_table(
        title="Distribution of rows per issue",
        frame=rows_per_issue["len"].value_counts().sort("count", descending=True),
        max_rows=8,
    )
    if "start_time" in df.columns:
        horizon = (df["start_time"] - df["publish_time"]).dt.total_hours()
        section.add(
            f"Start time minus publish time ranges from {horizon.min()} h to {horizon.max()} h."
        )
    if absent:
        section.problem(
            text=f"{name}: no issue was published on {len(absent)} days, e.g. {absent[:5]}.",
            how="Compared the days of the fetched chunks with the days that hold an issue.",
        )
    if deviating.height:
        section.add_table(
            title=f"Days whose issue count differs from {expected_issues}", frame=deviating
        )
        short = deviating.filter(pl.col("issues") < expected_issues)
        if short.height:
            section.problem(
                text=f"{name}: {short.height} days have fewer than {expected_issues} issues "
                f"(fewest {short['issues'].min()} on "
                f"{short.sort('issues')['day'][0]}).",
                how="Counted distinct publish_time values per UK day.",
            )
    gaps = (
        issues.with_columns(previous=pl.col("publish_time").shift(1))
        .with_columns(gap=pl.col("publish_time") - pl.col("previous"))
        .filter(pl.col("gap") > max_gap)
        .select(after=pl.col("previous"), before=pl.col("publish_time"), gap=pl.col("gap"))
        .sort("gap", descending=True)
    )
    breaks = gaps.filter(pl.col("gap") > timedelta(days=10))
    gaps = gaps.filter(pl.col("gap") <= timedelta(days=10))
    section.add(
        f"Gaps between consecutive issues longer than {max_gap}: {gaps.height} (not counting "
        f"{breaks.height} breaks of more than 10 days between the winter windows)."
    )
    if gaps.height:
        section.add_table(title="Longest gaps between issues", frame=gaps, max_rows=10)
        section.problem(
            text=f"{name}: {gaps.height} gaps between consecutive issues exceed {max_gap}; the "
            f"longest is {gaps['gap'][0]} after {format_cell(value=gaps['after'][0])}.",
            how="Differenced the sorted distinct publish_time values.",
        )


def cutoff_coverage(
    *,
    section: Section,
    df: pl.DataFrame,
    days: Sequence[date],
    cutoff_hour: int,
    per_sp_divisor: int,
    name: str,
    max_age: timedelta,
) -> None:
    """For each day D, select the latest issue at or before `cutoff_hour` UTC on D-1.

    The check counts the rows of day D in that issue. A day passes if the selected issue covers
    every expected row of D and is not older than `max_age` at the cutoff.
    """
    cutoffs = pl.DataFrame({"day": list(days)}).with_columns(
        cutoff=(
            pl.col("day").cast(pl.Datetime("us"))
            - pl.duration(days=1)
            + pl.duration(hours=cutoff_hour)
        ).dt.replace_time_zone("UTC")
    )
    issues = df.select("publish_time").unique().sort("publish_time")
    selected = cutoffs.sort("cutoff").join_asof(
        issues, left_on="cutoff", right_on="publish_time", strategy="backward"
    )
    covered = (
        df.join(selected.select("day", "publish_time"), on="publish_time")
        .filter(local_day_expr() == pl.col("day"))
        .group_by("day")
        .agg(rows=pl.col("start_time").n_unique())
    )
    expected_sp = pl.DataFrame(
        {
            "day": list(days),
            "expected_rows": [
                int(
                    (
                        london_midnight_utc(day=day + timedelta(days=1))
                        - london_midnight_utc(day=day)
                    )
                    / HALF_HOUR
                )
                // per_sp_divisor
                for day in days
            ],
        }
    )
    result = (
        selected.join(covered, on="day", how="left")
        .join(expected_sp, on="day")
        .with_columns(
            pl.col("rows").fill_null(0),
            age=pl.col("cutoff") - pl.col("publish_time"),
        )
        .sort("day")
    )
    complete = (
        df.group_by("publish_time", local_day_expr().alias("day"))
        .agg(rows=pl.col("start_time").n_unique())
        .join(expected_sp, on="day")
        .filter(pl.col("rows") == pl.col("expected_rows"))
        .group_by("day")
        .agg(first_complete=pl.col("publish_time").min())
        .with_columns(
            hours_after_midnight_utc_of_previous_day=(
                pl.col("first_complete")
                - (
                    pl.col("day").cast(pl.Datetime("us")) - pl.duration(days=1)
                ).dt.replace_time_zone("UTC")
            ).dt.total_minutes()
            / 60
        )
    )
    hours_column = complete["hours_after_midnight_utc_of_previous_day"]
    first_complete_text = (
        "the first issue that holds every row of day D appears "
        f"{number(value=hours_column.min()):.2f} "
        f"to {number(value=hours_column.max()):.2f} hours after 00:00 UTC on D-1 (median "
        f"{number(value=hours_column.median()):.2f}); {len(days) - complete.height} of "
        f"{len(days)} days have no complete issue at all"
    )
    section.add(f"First complete issue: {first_complete_text}.")
    incomplete = result.filter(pl.col("rows") != pl.col("expected_rows"))
    stale = result.filter(pl.col("age").is_null() | (pl.col("age") > max_age))
    section.add(
        f"Issue at the D-1 {cutoff_hour:02d}:00 UTC cutoff, for {len(days)} days: "
        f"{incomplete.height} days where the selected issue does not hold every expected row of "
        f"day D; {stale.height} days where it is more than {max_age} old (or absent). Median age "
        f"{result['age'].median()}."
    )
    if incomplete.height:
        section.add_table(
            title="Days with an incomplete issue at the cutoff", frame=incomplete.drop("cutoff")
        )
        section.problem(
            text=f"{name}: on {incomplete.height} days the issue selected at the D-1 "
            f"{cutoff_hour:02d}:00 UTC cutoff holds a median of "
            f"{number(value=incomplete['rows'].median()):.0f} of "
            f"{number(value=incomplete['expected_rows'].median()):.0f} rows of day D; "
            f"{first_complete_text}.",
            how="Selected the latest issue at the cutoff by as-of join and counted day D's rows.",
        )
    if stale.height:
        section.add_table(title="Days with a stale issue at the cutoff", frame=stale.drop("cutoff"))
        section.problem(
            text=f"{name}: on {stale.height} days the issue at the D-1 {cutoff_hour:02d}:00 UTC "
            f"cutoff is more than {max_age} old.",
            how="Subtracted the selected publish_time from the cutoff.",
        )


def shift_table(
    *,
    a: pl.DataFrame,
    b: pl.DataFrame,
    shifts: Sequence[int],
    shift_step: timedelta,
    diff_step: timedelta,
) -> pl.DataFrame:
    """Compare series `a` with series `b` read `k` steps later, for each shift `k`.

    Both frames hold `start_time` and `value`. For each shift, `b` is re-labelled so that its value
    at `t + k * shift_step` meets `a` at `t`. Returns the number of matched times, the correlation
    of the first differences, and the mean absolute difference of the levels.
    """
    rows: list[dict[str, float | int]] = []
    for shift in shifts:
        moved = b.select(
            (pl.col("start_time") - shift * shift_step).alias("start_time"),
            pl.col("value").alias("other"),
        )
        joined = (
            a.join(moved, on="start_time", how="inner")
            .sort("start_time")
            .with_columns(
                da=pl.col("value").diff(),
                db=pl.col("other").diff(),
                contiguous=pl.col("start_time").diff() == diff_step,
            )
        )
        steady = joined.filter(pl.col("contiguous"))
        rows.append(
            {
                "shift_steps": shift,
                "n": joined.height,
                "corr_of_differences": float(steady.select(pl.corr("da", "db")).item() or 0.0),
                "mean_abs_difference": float(
                    joined.select((pl.col("value") - pl.col("other")).abs().mean()).item()
                ),
            }
        )
    return pl.DataFrame(rows)


def check_shift(
    *,
    section: Section,
    title: str,
    a: pl.DataFrame,
    b: pl.DataFrame,
    shift_step: timedelta,
    diff_step: timedelta,
    shifts: Sequence[int] = SHIFT_RANGE,
    name: str,
    record: bool = True,
) -> None:
    """Add a shift table and record a problem if the best shift is not zero."""
    result = shift_table(a=a, b=b, shifts=shifts, shift_step=shift_step, diff_step=diff_step)
    best = int(result.sort("corr_of_differences", descending=True)["shift_steps"][0])
    section.add_table(title=title, frame=result)
    section.add(f"Best shift by correlation of differences: {best} steps of {shift_step}.")
    if best != 0 and record:
        section.problem(
            text=f"{name}: the label-shift check peaks at {best} steps of {shift_step}, not 0.",
            how=f"{title}: correlation of first differences at shifts {min(shifts)} to "
            f"{max(shifts)}.",
        )


def hour_profile(*, frames: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
    """Return the mean `value` of each frame by UTC hour of the start time."""
    result: pl.DataFrame | None = None
    for label, frame in frames.items():
        profile = (
            frame.group_by(pl.col("start_time").dt.hour().alias("hour"))
            .agg(pl.col("value").mean().alias(label))
            .sort("hour")
        )
        result = (
            profile
            if result is None
            else result.join(profile, on="hour", how="full", coalesce=True)
        )
    return pl.DataFrame() if result is None else result.sort("hour")


def short_lead(*, forecast: pl.DataFrame, lead: timedelta, value_col: str) -> pl.DataFrame:
    """Return, per `start_time`, the latest forecast issued at least `lead` earlier."""
    return (
        forecast.filter(pl.col("publish_time") <= pl.col("start_time") - lead)
        .sort("publish_time")
        .group_by("start_time")
        .last()
        .select("start_time", value=pl.col(value_col))
        .sort("start_time")
    )


# ---------------------------------------------------------------------------------------------
# Notices
# ---------------------------------------------------------------------------------------------

PERIOD_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"from\s+(\d\d):(\d\d)\s*hrs\s+to\s+(\d\d):(\d\d)\s*hrs\s+on\s+\w+\s+(\d\d)/(\d\d)/(\d{4})"
)
ISSUED_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"Issued at\s+(\d\d):(\d\d)\s*hrs\s+on\s+(\d\d)/(\d\d)/(\d{4})"
)
SHORTFALL_PATTERN: Final[re.Pattern[str]] = re.compile(r"shortfall\s+(\d+)\s*MW")
CONTINGENCY_PATTERN: Final[re.Pattern[str]] = re.compile(r"contingency requirement is\s+(\d+)\s*MW")
EXCLUDED_PATTERN: Final[re.Pattern[str]] = re.compile(r"(\d+)\s*MW of generation is excluded")
REMAIN_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"remain in force\s*(.*?)\s*Notification Issued", flags=re.DOTALL
)


def clean_warning_text(*, text: str) -> str:
    r"""Turn the feed's literal `\\n` sequences and carriage returns into single spaces."""
    return re.sub(r"\s+", " ", text.replace("\\n", " ").replace("\r", " ")).strip()


def local_to_utc(*, year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    """Convert a UK local wall-clock time to UTC."""
    return datetime(year, month, day, hour, minute, tzinfo=LONDON).astimezone(UTC)


def parse_warnings(*, df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """Parse the Electricity Margin Notices and their cancellations.

    Args:
        df: The system warnings, with `publish_time`, `warning_type`, and `warning_text` columns.

    Returns:
        The notices, the cancellations, and a list of rows that failed to parse.
    """
    notices: list[dict[str, object]] = []
    cancellations: list[dict[str, object]] = []
    failures: list[str] = []
    margin = df.filter(pl.col("warning_text").str.contains("ELECTRICITY MARGIN NOTICE"))
    for row in margin.sort("publish_time").iter_rows(named=True):
        text = clean_warning_text(text=row["warning_text"])
        period = PERIOD_PATTERN.search(text)
        issued = ISSUED_PATTERN.search(text)
        if period is None or issued is None:
            failures.append(f"{row['publish_time']}: period or issue time not found")
            continue
        sh, sm, eh, em, day, month, year = (int(group) for group in period.groups())
        start = local_to_utc(year=year, month=month, day=day, hour=sh, minute=sm)
        end = local_to_utc(year=year, month=month, day=day, hour=eh % 24, minute=em)
        if end <= start:
            end += timedelta(days=1)
        ih, im, iday, imonth, iyear = (int(group) for group in issued.groups())
        stated = local_to_utc(year=iyear, month=imonth, day=iday, hour=ih, minute=im)
        common = {
            "publish_time": row["publish_time"],
            "warning_type": row["warning_type"],
            "stated_issue": stated,
            "period_start": start,
            "period_end": end,
        }
        if "NOTIFICATION CANCELLATION" in text:
            remain = REMAIN_PATTERN.search(text)
            cancellations.append({**common, "remaining": remain.group(1) if remain else None})
            continue
        shortfall = SHORTFALL_PATTERN.search(text)
        contingency = CONTINGENCY_PATTERN.search(text)
        excluded = EXCLUDED_PATTERN.search(text)
        if shortfall is None or contingency is None or excluded is None:
            failures.append(
                f"{row['publish_time']}: shortfall, contingency, or excluded MW missing"
            )
            continue
        notices.append(
            {
                **common,
                "shortfall_mw": int(shortfall.group(1)),
                "contingency_mw": int(contingency.group(1)),
                "excluded_mw": int(excluded.group(1)),
            }
        )
    notice_schema = {
        "publish_time": UTC_DATETIME,
        "warning_type": pl.String,
        "stated_issue": UTC_DATETIME,
        "period_start": UTC_DATETIME,
        "period_end": UTC_DATETIME,
        "shortfall_mw": pl.Int64,
        "contingency_mw": pl.Int64,
        "excluded_mw": pl.Int64,
    }
    cancel_schema = {
        key: value for key, value in notice_schema.items() if not key.endswith("_mw")
    } | {"remaining": pl.String}
    return (
        pl.DataFrame(notices, schema=notice_schema),
        pl.DataFrame(cancellations, schema=cancel_schema),
        failures,
    )


def validate_syswarn(*, now: datetime) -> tuple[Section, pl.DataFrame]:
    """Validate `SYSWARN` and return the parsed notices."""
    section = Section(name="SYSWARN")
    df, files = load(name="SYSWARN")
    source = next(item for item in SOURCES if item.name == "SYSWARN")
    check_missing_chunks(section=section, source=source, now=now)
    source_overview(section=section, df=df, files=files, name="SYSWARN")
    check_duplicates(
        section=section,
        df=df,
        key=["publish_time", "warning_type", "warning_text"],
        name="SYSWARN",
        what="the same message twice",
    )
    section.add_table(
        title="Messages by type", frame=df.group_by("warning_type").len().sort("warning_type")
    )
    out_of_window = df.filter(
        (pl.col("publish_time") < london_midnight_utc(day=FIRST_NOTICE_DAY))
        | (pl.col("publish_time") >= london_midnight_utc(day=date(2026, 12, 13)))
    )
    if out_of_window.height:
        section.problem(
            text=f"SYSWARN: {out_of_window.height} messages lie outside 1 Nov to 12 Dec 2026.",
            how="Compared publish_time with the fetch window.",
        )
    notices, cancellations, failures = parse_warnings(df=df)
    if failures:
        section.problem(
            text=f"SYSWARN: {len(failures)} margin messages could not be parsed: {failures[:3]}.",
            how="Regular expressions for period, issue time, shortfall, contingency, excluded MW.",
        )
    other_mentions = df.filter(
        pl.col("warning_text").str.contains("ELECTRICITY MARGIN NOTICE")
        & (pl.col("warning_type") != "ELECTRICITY MARGIN NOTICE")
    )
    section.add(
        f"Parsed {notices.height} notices and {cancellations.height} cancellations from "
        f"{df.filter(pl.col('warning_type') == 'ELECTRICITY MARGIN NOTICE').height} messages of "
        f"type ELECTRICITY MARGIN NOTICE. {other_mentions.height} messages of another type "
        f"mention the notice."
    )
    # Match each notice to the first cancellation of the same period published after it.
    matched = notices.join(
        cancellations.select(
            "period_start",
            "period_end",
            cancel_published=pl.col("publish_time"),
            cancel_stated=pl.col("stated_issue"),
        ),
        on=["period_start", "period_end"],
        how="left",
    ).filter(
        pl.col("cancel_published").is_null() | (pl.col("cancel_published") > pl.col("publish_time"))
    )
    matched = (
        matched.sort("cancel_published")
        .group_by("publish_time", maintain_order=True)
        .first()
        .sort("publish_time")
    )
    shown = matched.with_columns(
        published_minus_stated_min=(
            pl.col("publish_time") - pl.col("stated_issue")
        ).dt.total_minutes(),
        cancel_published_minus_stated_min=(
            pl.col("cancel_published") - pl.col("cancel_stated")
        ).dt.total_minutes(),
    ).select(
        "publish_time",
        "stated_issue",
        "published_minus_stated_min",
        "period_start",
        "period_end",
        "shortfall_mw",
        "contingency_mw",
        "excluded_mw",
        "cancel_published",
        "cancel_stated",
        "cancel_published_minus_stated_min",
    )
    section.add_table(
        title="Every Electricity Margin Notice, 1 November to 11 December 2026 (times UTC)",
        frame=shown,
        max_rows=60,
    )
    section.add_table(
        title="Every cancellation, with the notices the cancellation says remain in force",
        frame=cancellations.select(
            "publish_time", "stated_issue", "period_start", "period_end", "remaining"
        ),
        max_rows=60,
    )
    uncancelled = matched.filter(pl.col("cancel_published").is_null())
    section.add(
        f"{uncancelled.height} notices have no cancellation message for exactly their period: "
        + ", ".join(
            f"{format_cell(value=row['publish_time'])} for "
            f"{format_cell(value=row['period_start'])} to "
            f"{format_cell(value=row['period_end'])}"
            for row in uncancelled.iter_rows(named=True)
        )
        + "."
    )
    if uncancelled.height:
        section.problem(
            text=f"SYSWARN: {uncancelled.height} notices have no cancellation message with the "
            "same period (a later notice for a shorter period replaces them, and no message "
            "says so).",
            how="Joined notices and cancellations on the stated period.",
        )
    deltas = shown["published_minus_stated_min"].drop_nulls()
    cancel_deltas = cancellations.select(
        d=(pl.col("publish_time") - pl.col("stated_issue")).dt.total_minutes()
    )["d"]
    low = int(min(number(value=deltas.min()), number(value=cancel_deltas.min())))
    high = int(max(number(value=deltas.max()), number(value=cancel_deltas.max())))
    section.add(
        f"`publish_time` minus the stated issue time: from {number(value=deltas.min()):.0f} to "
        f"{number(value=deltas.max()):.0f} minutes for notices, and from "
        f"{number(value=cancel_deltas.min()):.0f} to {number(value=cancel_deltas.max()):.0f} "
        "minutes for cancellations."
    )
    if high > 37 or low < 0:
        section.problem(
            text=f"SYSWARN: `publish_time` minus the stated issue time ranges from {low} to {high} "
            "minutes; the plan assumed a lag of 0 to 37 minutes. A negative value means the feed "
            "published a message before its stated issue time, and a larger lag is a cancellation "
            "published long after it was written.",
            how="Parsed 'Issued at HH:MM hrs on DD/MM/YYYY' and subtracted it from publish_time.",
        )
    in_range = notices.filter(
        pl.col("period_start").is_between(
            london_midnight_utc(day=FIRST_NOTICE_DAY),
            london_midnight_utc(day=LAST_NOTICE_DAY + timedelta(days=1)),
        )
    )
    december_notices = in_range.filter(
        pl.col("period_start").dt.date().is_in([date(2026, 12, 7), date(2026, 12, 8)])
    ).height
    section.add(
        f"Notices with a period between 1 November and 11 December: {in_range.height}. Of "
        f"those, {december_notices} are for 7 and 8 December."
    )
    other = df.filter(pl.col("warning_type") == "OTHER").sort("publish_time")
    for row in other.iter_rows(named=True):
        section.add(
            f"`OTHER` message published {format_cell(value=row['publish_time'])}: "
            + clean_warning_text(text=row["warning_text"])[:700]
        )
    so_so_days = (
        df.filter(pl.col("warning_type") == "SO-SO TRADES")
        .select(local_day_expr(column="publish_time").alias("day"))
        .unique()
    )
    section.add(
        f"`SO-SO TRADES` messages appear on {so_so_days.height} distinct days of the 42-day window."
    )
    return section, notices.join(
        matched.select("publish_time", "cancel_published"), on="publish_time", how="left"
    )


# ---------------------------------------------------------------------------------------------
# Outturn and half-hourly sources
# ---------------------------------------------------------------------------------------------


def source_by_name(*, name: str) -> Source:
    """Return the fetch script's `Source` of this name."""
    return next(item for item in SOURCES if item.name == name)


def validate_demand_outturn(*, name: str, now: datetime) -> tuple[Section, pl.DataFrame]:
    """Validate `INDO` or `ITSDO`, and return the latest value of each half-hour."""
    section = Section(name=name)
    df, files = load(name=name)
    source = source_by_name(name=name)
    due = check_missing_chunks(section=section, source=source, now=now)
    source_overview(section=section, df=df, files=files, name=name)
    check_period_convention(section=section, df=df, name=name)
    latest = check_revisions(section=section, df=df, key=["start_time"], value_col="demand")
    days = expected_days(source=source, chunks=due)
    section.add(
        f"Expected days: {len(days)}; expected half-hours per day: "
        + ", ".join(
            f"{count} on {n} days"
            for count, n in sorted(
                pl.Series(
                    [
                        int(
                            (
                                london_midnight_utc(day=d + timedelta(days=1))
                                - london_midnight_utc(day=d)
                            )
                            / HALF_HOUR
                        )
                        for d in days
                    ]
                )
                .value_counts()
                .iter_rows()
            )
        )
        + "."
    )
    series = latest.with_columns(series=pl.lit("demand"))
    check_grid(
        section=section,
        df=series,
        expected=expected_half_hours(days=days),
        name=name,
        exempt=tail_times(days=days, tail=HALF_HOUR),
    )
    check_range(
        section=section,
        df=series,
        value_col="demand",
        bounds={"demand": DEMAND_BOUNDS_MW},
        series_col="series",
        name=name,
    )
    check_stuck(
        section=section,
        df=series,
        series_col="series",
        value_col="demand",
        step=HALF_HOUR,
        min_len=4,
        flag=True,
        ignore_zero=False,
        name=name,
    )
    return section, latest.select("start_time", value=pl.col("demand")).sort("start_time")


def validate_forecast_demand(
    *, name: str, now: datetime, days_for_cutoff: Sequence[date]
) -> tuple[Section, pl.DataFrame]:
    """Validate `NDF` or `TSDF`, and return the frame."""
    section = Section(name=name)
    df, files = load(name=name)
    source = source_by_name(name=name)
    due = check_missing_chunks(section=section, source=source, now=now)
    source_overview(section=section, df=df, files=files, name=name)
    boundaries = df["boundary"].unique().to_list()
    section.add(f"Boundary values: {boundaries}.")
    if boundaries != ["N"]:
        section.problem(
            text=f"{name}: boundary values {boundaries}, not only N.", how="Unique `boundary`."
        )
    check_period_convention(section=section, df=df, name=name)
    check_duplicates(
        section=section,
        df=df,
        key=["publish_time", "start_time"],
        name=name,
        what="one value per issue and half-hour",
    )
    issue_cadence(
        section=section,
        df=df,
        days=expected_days(source=source, chunks=due),
        max_gap=timedelta(minutes=90),
        name=name,
    )
    check_range(
        section=section,
        df=df.with_columns(series=pl.lit("demand")),
        value_col="demand",
        bounds={"demand": DEMAND_BOUNDS_MW},
        series_col="series",
        name=name,
    )
    cutoff_coverage(
        section=section,
        df=df,
        days=days_for_cutoff,
        cutoff_hour=11,
        per_sp_divisor=1,
        name=name,
        max_age=timedelta(hours=2),
    )
    return section, df


def validate_fuelhh(*, now: datetime) -> tuple[Section, pl.DataFrame]:
    """Validate `FUELHH`."""
    section = Section(name="FUELHH")
    df, files = load(name="FUELHH")
    source = source_by_name(name="FUELHH")
    due = check_missing_chunks(section=section, source=source, now=now)
    source_overview(section=section, df=df, files=files, name="FUELHH")
    check_period_convention(section=section, df=df, name="FUELHH")
    check_duplicates(
        section=section,
        df=df,
        key=["start_time", "fuel_type"],
        name="FUELHH",
        what="one value per fuel and half-hour",
    )
    days = expected_days(source=source, chunks=due)
    series = df.with_columns(series=pl.col("fuel_type"))
    check_grid(section=section, df=series, expected=expected_half_hours(days=days), name="FUELHH")
    bounds = dict(FUEL_BOUNDS_MW)
    for code, rating in INTERCONNECTOR_RATING_MW.items():
        bounds[code] = (-rating * RATING_TOLERANCE, rating * RATING_TOLERANCE)
    check_range(
        section=section,
        df=series,
        value_col="generation",
        bounds=bounds,
        series_col="series",
        name="FUELHH",
    )
    check_stuck(
        section=section,
        df=series.filter(pl.col("fuel_type") == "WIND"),
        series_col="series",
        value_col="generation",
        step=HALF_HOUR,
        min_len=4,
        flag=True,
        ignore_zero=False,
        name="FUELHH WIND",
    )
    check_stuck(
        section=section,
        df=series.filter(pl.col("fuel_type").is_in(["CCGT", "PS", "NPSHYD"])),
        series_col="series",
        value_col="generation",
        step=HALF_HOUR,
        min_len=8,
        flag=False,
        ignore_zero=False,
        name="FUELHH CCGT, PS, NPSHYD",
    )
    check_stuck(
        section=section,
        df=series.filter(~pl.col("fuel_type").is_in(["WIND", "CCGT", "PS", "NPSHYD"])),
        series_col="series",
        value_col="generation",
        step=HALF_HOUR,
        min_len=48,
        flag=False,
        ignore_zero=True,
        name="FUELHH other fuels",
    )
    return section, df


def validate_interconnectors(*, now: datetime, fuelhh: pl.DataFrame) -> Section:
    """Validate the interconnector endpoint and compare it with the `FUELHH` interconnector rows."""
    section = Section(name="interconnectors")
    df, files = load(name="interconnectors")
    source = source_by_name(name="interconnectors")
    due = check_missing_chunks(section=section, source=source, now=now)
    source_overview(section=section, df=df, files=files, name="interconnectors")
    check_period_convention(section=section, df=df, name="interconnectors")
    check_duplicates(
        section=section,
        df=df,
        key=["start_time", "interconnector_name"],
        name="interconnectors",
        what="one value per interconnector and half-hour",
    )
    unknown = set(df["interconnector_name"].unique()) - set(INTERCONNECTOR_CODES)
    if unknown:
        section.problem(
            text=f"interconnectors: names {sorted(unknown)} are not in the script's mapping.",
            how="Compared interconnector_name with the known names.",
        )
    coded = df.with_columns(
        series=pl.col("interconnector_name").replace_strict(
            INTERCONNECTOR_CODES, default=pl.col("interconnector_name")
        )
    )
    check_grid(
        section=section,
        df=coded,
        expected=expected_half_hours(days=expected_days(source=source, chunks=due)),
        name="interconnectors",
    )
    bounds = {
        code: (-rating * RATING_TOLERANCE, rating * RATING_TOLERANCE)
        for code, rating in INTERCONNECTOR_RATING_MW.items()
    }
    check_range(
        section=section,
        df=coded,
        value_col="generation",
        bounds=bounds,
        series_col="series",
        name="interconnectors",
    )
    check_stuck(
        section=section,
        df=coded,
        series_col="series",
        value_col="generation",
        step=HALF_HOUR,
        min_len=48,
        flag=False,
        ignore_zero=True,
        name="interconnectors",
    )
    codes = set(INTERCONNECTOR_CODES.values())
    left = coded.select("start_time", code=pl.col("series"), endpoint=pl.col("generation"))
    right = fuelhh.filter(pl.col("fuel_type").is_in(codes)).select(
        "start_time", code=pl.col("fuel_type"), fuelhh=pl.col("generation")
    )
    joined = left.join(right, on=["start_time", "code"], how="full", coalesce=True)
    only_endpoint = joined.filter(pl.col("fuelhh").is_null())
    only_fuelhh = joined.filter(pl.col("endpoint").is_null())
    both = joined.drop_nulls(["endpoint", "fuelhh"])
    different = both.filter(pl.col("endpoint") != pl.col("fuelhh"))
    section.add(
        f"Comparison with the `FUELHH` interconnector rows: {both.height:,} half-hours in both, "
        f"{only_endpoint.height:,} only in the interconnector endpoint, "
        f"{only_fuelhh.height:,} only "
        f"in `FUELHH`, and {different.height:,} with different values."
    )
    if only_endpoint.height or only_fuelhh.height or different.height:
        section.problem(
            text=f"interconnectors: the endpoint and FUELHH disagree: {only_endpoint.height:,} "
            f"half-hours only in the endpoint, {only_fuelhh.height:,} only in FUELHH, "
            f"{different.height:,} different values.",
            how="Full outer join on (start_time, interconnector) and value comparison.",
        )
        section.add_table(title="Examples of differences", frame=different.head(6))
    return section


def validate_agws(*, now: datetime) -> tuple[Section, pl.DataFrame]:
    """Validate `AGWS` and return the latest wind total per half-hour."""
    section = Section(name="AGWS")
    df, files = load(name="AGWS")
    source = source_by_name(name="AGWS")
    due = check_missing_chunks(section=section, source=source, now=now)
    source_overview(section=section, df=df, files=files, name="AGWS")
    check_period_convention(section=section, df=df, name="AGWS")
    check_duplicates(
        section=section,
        df=df,
        key=["start_time", "psr_type", "document_id", "document_revision_number"],
        name="AGWS",
        what="one value per document revision",
    )
    latest = check_revisions(
        section=section, df=df, key=["start_time", "psr_type"], value_col="quantity"
    )
    days = expected_days(source=source, chunks=due)
    series = latest.with_columns(series=pl.col("psr_type"))
    expected = expected_half_hours(days=days)
    gap_start = london_midnight_utc(day=AGWS_GAP_DAYS[0])
    gap_end = london_midnight_utc(day=AGWS_GAP_DAYS[1] + timedelta(days=1)) - HALF_HOUR
    in_gap = series.filter(pl.col("start_time").is_between(gap_start, gap_end)).height
    section.add(
        f"Rows with a start time on 1 to 3 December 2026 (the days Elexon is said to have no data "
        f"for): {in_gap}."
    )
    if in_gap:
        section.problem(
            text=f"AGWS: {in_gap} rows exist for 1 to 3 December 2026, which the README says "
            "Elexon did not publish.",
            how="Counted rows with start_time on those dates.",
        )
    check_grid(
        section=section,
        df=series,
        expected=expected,
        name="AGWS",
        exempt=tail_times(days=days, tail=AGWS_TAIL),
    )
    check_range(
        section=section,
        df=series,
        value_col="quantity",
        bounds={
            "Wind Onshore": (0.0, WIND_MAX_MW),
            "Wind Offshore": (0.0, WIND_MAX_MW),
            "Solar": (0.0, 12_000.0),
        },
        series_col="series",
        name="AGWS",
    )
    check_stuck(
        section=section,
        df=series.filter(pl.col("series") != "Solar"),
        series_col="series",
        value_col="quantity",
        step=HALF_HOUR,
        min_len=4,
        flag=True,
        ignore_zero=False,
        name="AGWS wind",
    )
    solar = series.filter(pl.col("series") == "Solar")
    night = solar.filter(
        pl.col("start_time").dt.hour().is_in([21, 22, 23, 0, 1, 2, 3, 4]) & (pl.col("quantity") > 0)
    )
    midday = solar.filter(
        (pl.col("start_time").dt.hour() == 12)
        & (pl.col("quantity") == 0)
        & (pl.col("start_time").dt.month().is_in([11, 12, 1, 2]))
    )
    section.add(
        f"Solar above zero between 21:00 and 05:00 UTC: {night.height} rows. Solar exactly zero at "
        f"12:00 to 12:30 UTC: {midday.height} rows."
    )
    if night.height:
        section.problem(
            text=f"AGWS: {night.height} night-time solar rows are above zero (largest "
            f"{night['quantity'].max():,.0f} MW).",
            how="Hour-of-day filter on the Solar series.",
        )
        section.add_table(
            title="Night-time solar examples",
            frame=night.sort("quantity", descending=True).head(5).select("start_time", "quantity"),
        )
    if midday.height:
        section.problem(
            text=f"AGWS: solar is exactly zero at midday on {midday.height} half-hours.",
            how="Hour-of-day filter on the Solar series.",
        )
        section.add_table(
            title="Midday zero examples", frame=midday.head(5).select("start_time", "quantity")
        )
    wind = (
        latest.filter(pl.col("psr_type").str.starts_with("Wind"))
        .group_by("start_time")
        .agg(value=pl.col("quantity").sum(), n=pl.len())
        .filter(pl.col("n") == 2)
        .select("start_time", "value")
        .sort("start_time")
    )
    solar_value = solar.select("start_time", value=pl.col("quantity")).sort("start_time")
    section.add_table(
        title="Solar by month: maximum half-hourly value (MW)",
        frame=solar.group_by(pl.col("start_time").dt.truncate("1mo").alias("month"))
        .agg(max_mw=pl.col("quantity").max(), mean_mw=pl.col("quantity").mean())
        .sort("month"),
        max_rows=50,
    )
    return section, wind.join(solar_value.rename({"value": "solar"}), on="start_time", how="left")


# ---------------------------------------------------------------------------------------------
# Forecast sources
# ---------------------------------------------------------------------------------------------


def validate_melngc(*, now: datetime) -> tuple[Section, pl.DataFrame]:
    """Validate `MELNGC`."""
    section = Section(name="MELNGC")
    df, files = load(name="MELNGC")
    source = source_by_name(name="MELNGC")
    due = check_missing_chunks(section=section, source=source, now=now)
    source_overview(section=section, df=df, files=files, name="MELNGC")
    boundaries = df["boundary"].unique().to_list()
    section.add(f"Boundary values: {boundaries}.")
    if boundaries != ["N"]:
        section.problem(text=f"MELNGC: boundary values {boundaries}.", how="Unique `boundary`.")
    check_period_convention(section=section, df=df, name="MELNGC")
    check_duplicates(
        section=section,
        df=df,
        key=["publish_time", "start_time"],
        name="MELNGC",
        what="one value per issue and half-hour",
    )
    issue_cadence(
        section=section,
        df=df,
        days=expected_days(source=source, chunks=due),
        max_gap=timedelta(minutes=90),
        name="MELNGC",
    )
    check_range(
        section=section,
        df=df.with_columns(series=pl.lit("margin")),
        value_col="margin",
        bounds={"margin": (0.0, 70_000.0)},
        series_col="series",
        name="MELNGC",
    )
    return section, df


def validate_windfor(
    *, now: datetime, days_for_cutoff: Sequence[date]
) -> tuple[Section, pl.DataFrame]:
    """Validate `WINDFOR`."""
    section = Section(name="WINDFOR")
    df, files = load(name="WINDFOR")
    source = source_by_name(name="WINDFOR")
    due = check_missing_chunks(section=section, source=source, now=now)
    source_overview(section=section, df=df, files=files, name="WINDFOR")
    check_duplicates(
        section=section,
        df=df,
        key=["publish_time", "start_time"],
        name="WINDFOR",
        what="one value per issue and hour",
    )
    on_hour = df.filter(pl.col("start_time").dt.minute() != 0).height
    section.add(f"Start times not on the hour: {on_hour}.")
    if on_hour:
        section.problem(
            text=f"WINDFOR: {on_hour} start times are not on the hour.", how="Minute of start_time."
        )
    issue_hours = (
        df.select("publish_time")
        .unique()
        .select(pl.col("publish_time").dt.hour().alias("hour"))
        .unique()
        .sort("hour")
    )
    section.add(f"UTC hours of the issue times: {issue_hours['hour'].to_list()}.")
    issue_cadence(
        section=section,
        df=df,
        days=expected_days(source=source, chunks=due),
        max_gap=timedelta(hours=4),
        name="WINDFOR",
    )
    check_range(
        section=section,
        df=df.with_columns(series=pl.lit("wind forecast")),
        value_col="generation",
        bounds={"wind forecast": (0.0, WIND_MAX_MW)},
        series_col="series",
        name="WINDFOR",
    )
    cutoff_coverage(
        section=section,
        df=df,
        days=days_for_cutoff,
        cutoff_hour=9,
        per_sp_divisor=2,
        name="WINDFOR",
        max_age=timedelta(hours=4),
    )
    return section, df


def validate_lolpdrm(*, now: datetime) -> tuple[Section, pl.DataFrame]:
    """Validate `LOLPDRM`."""
    section = Section(name="LOLPDRM")
    df, files = load(name="LOLPDRM")
    source = source_by_name(name="LOLPDRM")
    due = check_missing_chunks(section=section, source=source, now=now)
    source_overview(section=section, df=df, files=files, name="LOLPDRM")
    check_period_convention(section=section, df=df, name="LOLPDRM")
    check_duplicates(
        section=section,
        df=df,
        key=["publish_time", "publishing_period_commencing_time", "start_time"],
        name="LOLPDRM",
        what="one value per issue, publishing period, and half-hour",
    )
    section.add(f"`dataset` values: {df['dataset'].unique().to_list()}.")
    issue_cadence(
        section=section,
        df=df,
        days=expected_days(source=source, chunks=due),
        max_gap=timedelta(minutes=90),
        name="LOLPDRM",
    )
    check_range(
        section=section,
        df=df.with_columns(series=pl.lit("lolp")),
        value_col="loss_of_load_probability",
        bounds={"lolp": (0.0, 1.0)},
        series_col="series",
        name="LOLPDRM",
    )
    check_range(
        section=section,
        df=df.with_columns(series=pl.lit("derated margin")),
        value_col="derated_margin",
        bounds={"derated margin": (-5_000.0, 45_000.0)},
        series_col="series",
        name="LOLPDRM",
    )
    late = df.filter(pl.col("publishing_period_commencing_time") > pl.col("publish_time")).height
    periods = df.group_by("publish_time").agg(
        n=pl.col("publishing_period_commencing_time").n_unique()
    )
    section.add(
        f"Rows whose publishing period starts after `publish_time`: {late:,}. Issues that hold "
        f"more than one publishing period: {periods.filter(pl.col('n') > 1).height:,} of "
        f"{periods.height:,}. A start time can appear once per publishing period in one issue, "
        "so a reader must key on the publishing period as well."
    )
    return section, df


def validate_fou2t14d(*, now: datetime, fuelhh: pl.DataFrame) -> Section:
    """Validate `FOU2T14D`."""
    section = Section(name="FOU2T14D")
    df, files = load(name="FOU2T14D")
    source = source_by_name(name="FOU2T14D")
    due = check_missing_chunks(section=section, source=source, now=now)
    source_overview(section=section, df=df, files=files, name="FOU2T14D")
    check_duplicates(
        section=section,
        df=df,
        key=["publish_time", "forecast_date", "fuel_type"],
        name="FOU2T14D",
        what="one value per issue, forecast date, and fuel",
    )
    issue_cadence(
        section=section,
        df=df,
        days=expected_days(source=source, chunks=due),
        max_gap=timedelta(hours=3),
        name="FOU2T14D",
    )
    leads = df.with_columns(
        lead_days=(pl.col("forecast_date") - local_day_expr(column="publish_time")).dt.total_days()
    )
    lead_table = leads.group_by("lead_days").len().sort("lead_days")
    section.add_table(title="Lead in days (forecast date minus UK publish date)", frame=lead_table)
    outside = leads.filter(~pl.col("lead_days").is_between(2, 14))
    if outside.height:
        section.problem(
            text=f"FOU2T14D: {outside.height:,} rows have a lead outside 2 to 14 days "
            f"(range {lead_table['lead_days'].min()} to {lead_table['lead_days'].max()}).",
            how="Forecast date minus the UK local date of publish_time.",
        )
    per_issue_dates = df.group_by("publish_time").agg(dates=pl.col("forecast_date").n_unique())
    section.add_table(
        title="Distinct forecast dates per issue",
        frame=per_issue_dates["dates"].value_counts().sort("dates"),
        max_rows=8,
    )
    fuel_first = (
        df.group_by("fuel_type")
        .agg(first_publish=pl.col("publish_time").min(), rows=pl.len())
        .join(
            fuelhh.group_by("fuel_type").agg(first_fuelhh=pl.col("start_time").min()),
            on="fuel_type",
            how="full",
            coalesce=True,
        )
        .sort("fuel_type")
    )
    section.add_table(title="Fuel types in FOU2T14D and in FUELHH", frame=fuel_first)
    only_one = fuel_first.filter(
        pl.col("first_publish").is_null() | pl.col("first_fuelhh").is_null()
    )
    section.add(
        "Fuel types present in only one of FOU2T14D and FUELHH: "
        + (", ".join(only_one["fuel_type"].to_list()) if only_one.height else "none")
        + "."
    )
    per_issue_fuels = df.group_by("publish_time").agg(fuels=pl.col("fuel_type").n_unique())
    section.add_table(
        title="Distinct fuel types per issue",
        frame=per_issue_fuels["fuels"].value_counts().sort("fuels"),
        max_rows=8,
    )
    nulls_wrong = df.filter(
        (pl.col("interconnector") & pl.col("interconnector_name").is_null())
        | (~pl.col("interconnector") & pl.col("interconnector_name").is_not_null())
    ).height
    section.add(
        f"Rows whose `interconnector` flag disagrees with a null `interconnector_name`: "
        f"{nulls_wrong}."
    )
    if nulls_wrong:
        section.problem(
            text=f"FOU2T14D: {nulls_wrong} rows have an interconnector flag that disagrees with "
            "interconnector_name.",
            how="Compared the flag with the null pattern.",
        )
    section.add_table(
        title="Observed `output_usable` (MW) by fuel",
        frame=df.group_by("fuel_type")
        .agg(
            min=pl.col("output_usable").min(),
            median=pl.col("output_usable").median(),
            max=pl.col("output_usable").max(),
        )
        .sort("fuel_type"),
        max_rows=30,
    )
    negative = df.filter(pl.col("output_usable") < 0).height
    if negative:
        section.problem(
            text=f"FOU2T14D: {negative:,} rows have negative output_usable.",
            how="Counted values below zero.",
        )
    daily_totals = (
        df.filter(~pl.col("interconnector"))
        .group_by("publish_time", "forecast_date")
        .agg(total=pl.col("output_usable").sum())
    )
    section.add(
        f"Total usable output (non-interconnector fuels) per issue and date: from "
        f"{daily_totals['total'].min():,} to {daily_totals['total'].max():,} MW."
    )
    return section


def validate_ocnmfd(*, now: datetime) -> Section:
    """Validate `OCNMFD`."""
    section = Section(name="OCNMFD")
    df, files = load(name="OCNMFD")
    source = source_by_name(name="OCNMFD")
    due = check_missing_chunks(section=section, source=source, now=now)
    source_overview(section=section, df=df, files=files, name="OCNMFD")
    check_duplicates(
        section=section,
        df=df,
        key=["publish_time", "forecast_date"],
        name="OCNMFD",
        what="one value per issue and forecast date",
    )
    issue_cadence(
        section=section,
        df=df,
        days=expected_days(source=source, chunks=due),
        max_gap=timedelta(hours=3),
        name="OCNMFD",
    )
    leads = df.with_columns(
        lead_days=(pl.col("forecast_date") - local_day_expr(column="publish_time")).dt.total_days()
    )
    section.add_table(
        title="Lead in days", frame=leads.group_by("lead_days").len().sort("lead_days")
    )
    check_range(
        section=section,
        df=df.with_columns(series=pl.lit("surplus")),
        value_col="surplus",
        bounds={"surplus": (-5_000.0, 50_000.0)},
        series_col="series",
        name="OCNMFD",
    )
    return section


# ---------------------------------------------------------------------------------------------
# REMIT
# ---------------------------------------------------------------------------------------------


def validate_remit() -> Section:  # noqa: PLR0912, PLR0915
    """Validate the REMIT messages."""
    section = Section(name="REMIT")
    df, files = load(name=REMIT_DIR_NAME)
    section.add(
        "The README says the files hold every revision of the messages whose event overlaps 1 "
        "November to 12 December 2026."
    )
    source_overview(section=section, df=df, files=files, name="REMIT")
    check_duplicates(section=section, df=df, key=["id"], name="REMIT", what="the message `id`")
    check_duplicates(
        section=section,
        df=df,
        key=["mrid", "revision_number"],
        name="REMIT",
        what="one row per revision of a message",
    )
    section.add_table(
        title="Message types and event types",
        frame=df.group_by("message_type", "event_type").len().sort("len", descending=True),
    )
    section.add_table(
        title="Event status and unavailability type",
        frame=df.group_by("event_status", "unavailability_type").len().sort("len", descending=True),
    )
    section.add_table(
        title="Fuel types",
        frame=df.group_by("fuel_type")
        .agg(rows=pl.len(), mrids=pl.col("mrid").n_unique())
        .sort("rows", descending=True),
        max_rows=30,
    )
    shared = (
        df.group_by("mrid")
        .agg(
            rows=pl.len(),
            assets=pl.struct("participant_id", "asset_id", "affected_unit").n_unique(),
            events=pl.col("event_start_time").n_unique(),
        )
        .filter(pl.col("assets") > 1)
        .sort("rows", descending=True)
    )
    section.add(
        f"Message identifiers (`mrid`) shared by messages about more than one asset: "
        f"{shared.height:,}, holding {int(shared['rows'].sum() or 0):,} rows."
    )
    if shared.height:
        section.add_table(title="Identifiers shared by several assets", frame=shared, max_rows=8)
        section.problem(
            text=f"REMIT: {shared.height} `mrid` values are shared by unrelated messages about "
            f"different assets ({int(shared['rows'].sum() or 0):,} rows, e.g. "
            f"`{shared['mrid'][0]}` on {shared['rows'][0]} rows for {shared['assets'][0]} assets), "
            "so `mrid` alone cannot identify a message and 'latest revision per mrid' mixes "
            "events.",
            how="Counted distinct (participant, asset, unit) per mrid.",
        )
    clean = df.filter(~pl.col("mrid").is_in(shared["mrid"].to_list()))
    check_duplicates(
        section=section,
        df=clean,
        key=["mrid", "revision_number"],
        name="REMIT (identifiers that name one asset)",
        what="one row per revision of a message",
    )
    repeated = clean.filter(pl.struct("mrid", "revision_number").is_duplicated())
    same_content = (
        repeated.group_by("mrid", "revision_number")
        .agg(
            versions=pl.struct(
                "event_start_time", "event_end_time", "event_status", "message_heading"
            ).n_unique(),
            publish_span=pl.col("publish_time").max() - pl.col("publish_time").min(),
        )
        .select(
            groups=pl.len(),
            groups_with_one_content=(pl.col("versions") == 1).sum(),
            longest_publish_span=pl.col("publish_span").max(),
        )
    )
    section.add_table(
        title="Rows that share (mrid, revision_number) differ in `id` and `publish_time`; do "
        "they differ in content?",
        frame=same_content,
    )
    clean = (
        clean.sort("publish_time").group_by("mrid", "revision_number", maintain_order=True).last()
    )
    per_mrid = clean.group_by("mrid").agg(
        revisions=pl.len(),
        distinct_revisions=pl.col("revision_number").n_unique(),
        first_revision=pl.col("revision_number").min(),
        last_revision=pl.col("revision_number").max(),
    )
    section.add_table(
        title="Revisions held per message identifier (`mrid`), identifiers naming one asset",
        frame=per_mrid["revisions"].value_counts().sort("revisions"),
        max_rows=15,
    )
    section.add(f"Distinct `mrid` values: {per_mrid.height:,}; rows: {df.height:,}.")
    gaps = per_mrid.filter(
        pl.col("distinct_revisions") != (pl.col("last_revision") - pl.col("first_revision") + 1)
    )
    starts_late = per_mrid.filter(pl.col("first_revision") > 1)
    section.add(
        f"Messages whose held revisions are not consecutive: {gaps.height:,}. Messages whose first "
        f"held revision is above 1: {starts_late.height:,}. A revision is absent when its event "
        f"times lie outside the listing window."
    )
    if gaps.height:
        section.problem(
            text=f"REMIT: {gaps.height:,} messages have non-consecutive held revisions (a revision "
            "whose event lies outside the listing window is missing, so 'latest revision before "
            "the cutoff' can pick an older revision that no longer reflects the message).",
            how="Compared the number of distinct revisions held with last minus first revision "
            "number, for identifiers that name one asset.",
        )
        section.add_table(title="Examples", frame=gaps.sort("revisions", descending=True).head(5))
    order = clean.sort("mrid", "revision_number").with_columns(
        previous_publish=pl.col("publish_time").shift(1).over("mrid")
    )
    backwards = order.filter(pl.col("publish_time") < pl.col("previous_publish")).height
    section.add(f"Revisions published before the previous revision: {backwards}.")
    if backwards:
        section.problem(
            text=f"REMIT: {backwards} revisions are published before the previous revision.",
            how="Sorted by mrid and revision_number and compared publish times.",
        )
    ended_before = df.filter(pl.col("event_end_time") < pl.col("event_start_time")).height
    over_normal = df.filter(pl.col("available_capacity") > pl.col("normal_capacity") + 1e-6).height
    mismatch = df.filter(
        (
            pl.col("normal_capacity")
            - pl.col("available_capacity")
            - pl.col("unavailable_capacity")
        ).abs()
        > 1.0
    ).height
    negative = df.filter(
        (pl.col("available_capacity") < 0) | (pl.col("unavailable_capacity") < 0)
    ).height
    section.add(
        f"Implausible values: event end before start {ended_before}; available above normal "
        f"capacity {over_normal}; normal minus available differs from unavailable by more than "
        f"1 MW {mismatch}; negative capacities {negative}."
    )
    capacity_columns = [
        "id",
        "mrid",
        "revision_number",
        "fuel_type",
        "normal_capacity",
        "available_capacity",
        "unavailable_capacity",
    ]
    if over_normal:
        section.add_table(
            title="Examples: available capacity above normal capacity",
            frame=df.filter(pl.col("available_capacity") > pl.col("normal_capacity") + 1e-6)
            .select(capacity_columns)
            .head(5),
        )
    if mismatch:
        section.add_table(
            title="Examples: normal minus available differs from unavailable",
            frame=df.filter(
                (
                    pl.col("normal_capacity")
                    - pl.col("available_capacity")
                    - pl.col("unavailable_capacity")
                ).abs()
                > 1.0
            )
            .select(capacity_columns)
            .head(5),
        )
    for count, text, how in (
        (ended_before, "event_end_time before event_start_time", "Compared the two times."),
        (over_normal, "available_capacity above normal_capacity", "Compared the two columns."),
        (
            mismatch,
            "normal - available differs from unavailable by more than 1 MW",
            "Arithmetic check.",
        ),
        (negative, "negative capacities", "Counted values below zero."),
    ):
        if count:
            section.problem(text=f"REMIT: {count:,} rows with {text}.", how=how)
    window_start = london_midnight_utc(day=date(2026, 11, 1))
    window_end = london_midnight_utc(day=date(2026, 12, 13))
    outside = df.filter(
        (pl.col("event_end_time") < window_start) | (pl.col("event_start_time") >= window_end)
    ).height
    section.add(f"Rows whose event lies entirely outside 1 Nov to 12 Dec 2026: {outside}.")
    if outside:
        section.problem(
            text=f"REMIT: {outside:,} rows have events entirely outside the listing window.",
            how="Compared event_start_time and event_end_time with the window.",
        )
    unparsable = 0
    bad_profile = 0
    for row in df.select("outage_profile", "normal_capacity").iter_rows():
        if row[0] is None:
            continue
        try:
            profile = json.loads(row[0])
        except json.JSONDecodeError:
            unparsable += 1
            continue
        if any(not 0 <= step["capacity"] <= (row[1] or 0) + 1e-6 for step in profile):
            bad_profile += 1
    section.add(
        f"`outage_profile` JSON strings that fail to parse: {unparsable}; profiles with a step "
        f"outside 0 to normal capacity: {bad_profile}."
    )
    if unparsable:
        section.problem(
            text=f"REMIT: {unparsable} outage_profile strings are not valid JSON.",
            how="json.loads on every non-null outage_profile.",
        )
    if bad_profile:
        section.problem(
            text=f"REMIT: {bad_profile} outage profiles have a step outside 0 to normal capacity.",
            how="Compared each step of the parsed profile with normal_capacity.",
        )
    cutoff = EXAMPLE_REMIT_CUTOFF
    visible = clean.filter(pl.col("publish_time") <= cutoff)
    latest_before = visible.sort("revision_number").group_by("mrid").last()
    after = clean.filter(pl.col("publish_time") > cutoff)
    revised_after = (
        after.group_by("mrid")
        .agg(later_revisions=pl.len())
        .join(latest_before, on="mrid", how="inner")
    )
    new_after = per_mrid.join(latest_before.select("mrid"), on="mrid", how="anti")
    section.add(
        f"At the example cutoff {cutoff:%Y-%m-%d %H:%M} UTC (the first notice for 7 December): "
        f"{latest_before.height:,} messages have a revision published at or before the cutoff, "
        f"{new_after.height:,} messages first appear later, and {revised_after.height:,} of the "
        f"visible messages are revised again after the cutoff."
    )
    example = (
        df.join(revised_after.select("mrid", "later_revisions"), on="mrid")
        .filter(pl.col("later_revisions") >= 2)
        .sort("later_revisions", descending=True)
    )
    if example.height:
        mrid = example["mrid"][0]
        section.add_table(
            title=f"Revision history of one message ({mrid}) revised after the cutoff",
            frame=df.filter(pl.col("mrid") == mrid)
            .sort("revision_number")
            .select(
                "revision_number",
                "publish_time",
                "event_status",
                "available_capacity",
                "unavailable_capacity",
                "event_start_time",
                "event_end_time",
            ),
        )
    future = df.filter(pl.col("publish_time") > pl.lit(datetime.now(tz=UTC))).height
    if future:
        section.problem(
            text=f"REMIT: {future} messages are published in the future.",
            how="publish_time vs now.",
        )
    lag = (df["publish_time"] - df["created_time"]).dt.total_hours()
    section.add(f"Publish time minus created time ranges from {lag.min()} h to {lag.max()} h.")
    return section


# ---------------------------------------------------------------------------------------------
# Cross-source checks
# ---------------------------------------------------------------------------------------------


def hourly_from_half_hourly(*, half_hourly: pl.DataFrame) -> pl.DataFrame:
    """Average each half-hour with the next one: the mean over the hour starting at `start_time`."""
    following = half_hourly.select(
        (pl.col("start_time") - HALF_HOUR).alias("start_time"), pl.col("value").alias("next")
    )
    return (
        half_hourly.join(following, on="start_time", how="inner")
        .select("start_time", value=(pl.col("value") + pl.col("next")) / 2)
        .sort("start_time")
    )


def validate_cross_source(  # noqa: PLR0915
    *,
    indo: pl.DataFrame,
    itsdo: pl.DataFrame,
    ndf: pl.DataFrame,
    tsdf: pl.DataFrame,
    fuelhh: pl.DataFrame,
    agws_wind: pl.DataFrame,
    windfor: pl.DataFrame,
) -> Section:
    """Run the label-shift and scope checks between sibling series."""
    section = Section(name="Cross-source checks")
    ndf_short = short_lead(forecast=ndf, lead=timedelta(hours=2), value_col="demand")
    tsdf_short = short_lead(forecast=tsdf, lead=timedelta(hours=2), value_col="demand")
    section.add(
        "The forecast sibling of each outturn series is the latest forecast issued at least "
        "2 hours "
        "before the half-hour. Each shift table moves the sibling by `k` half-hours and reports "
        "the correlation of the half-hour-to-half-hour changes and the mean absolute difference. A "
        "correct label convention peaks at shift 0."
    )
    check_shift(
        section=section,
        title="INDO against NDF (national demand, outturn against forecast)",
        a=indo,
        b=ndf_short,
        shift_step=HALF_HOUR,
        diff_step=HALF_HOUR,
        name="INDO/NDF",
    )
    check_shift(
        section=section,
        title="ITSDO against TSDF (transmission demand, outturn against forecast)",
        a=itsdo,
        b=tsdf_short,
        shift_step=HALF_HOUR,
        diff_step=HALF_HOUR,
        name="ITSDO/TSDF",
    )
    section.add_table(
        title="Hour-of-day profile (UTC hour, mean MW): INDO against the 2-hour-lead NDF",
        frame=hour_profile(frames={"INDO": indo, "NDF": ndf_short}),
        max_rows=24,
    )
    wind_fuelhh = (
        fuelhh.filter(pl.col("fuel_type") == "WIND")
        .select("start_time", value=pl.col("generation").cast(pl.Float64))
        .sort("start_time")
    )
    agws_total = agws_wind.select("start_time", "value")
    check_shift(
        section=section,
        title="FUELHH WIND against AGWS onshore plus offshore (half-hourly)",
        a=wind_fuelhh,
        b=agws_total,
        shift_step=HALF_HOUR,
        diff_step=HALF_HOUR,
        name="FUELHH WIND/AGWS wind",
    )
    wind_hourly = hourly_from_half_hourly(half_hourly=wind_fuelhh)
    windfor_short = short_lead(
        forecast=windfor, lead=timedelta(hours=3), value_col="generation"
    ).with_columns(pl.col("value").cast(pl.Float64))
    check_shift(
        section=section,
        title="WINDFOR (3-hour-lead forecast, hourly) against the FUELHH WIND hourly mean read "
        "k half-hours later",
        a=windfor_short,
        b=wind_hourly,
        shift_step=HALF_HOUR,
        diff_step=HOUR,
        name="WINDFOR/FUELHH WIND",
        record=False,
    )
    lead_rows: list[dict[str, float | int]] = []
    for lead_hours in (3, 6, 12, 24):
        forecast = short_lead(
            forecast=windfor, lead=timedelta(hours=lead_hours), value_col="generation"
        ).with_columns(pl.col("value").cast(pl.Float64))
        result = shift_table(
            a=forecast, b=wind_hourly, shifts=SHIFT_RANGE, shift_step=HALF_HOUR, diff_step=HOUR
        )
        lead_rows.append(
            {
                "lead_hours": lead_hours,
                "best_shift_by_correlation": int(
                    result.sort("corr_of_differences", descending=True)["shift_steps"][0]
                ),
                "best_shift_by_mean_abs_difference": int(
                    result.sort("mean_abs_difference")["shift_steps"][0]
                ),
                "corr_at_shift_0": float(
                    result.filter(pl.col("shift_steps") == 0)["corr_of_differences"][0]
                ),
                "corr_at_shift_minus_2": float(
                    result.filter(pl.col("shift_steps") == -2)["corr_of_differences"][0]
                ),
            }
        )
    section.add_table(
        title="WINDFOR label shift at several forecast leads (a label error would not change "
        "with the lead)",
        frame=pl.DataFrame(lead_rows),
    )
    section.add_table(
        title="Hour-of-day profile (UTC hour, mean MW) of the three wind series",
        frame=hour_profile(
            frames={
                "FUELHH_WIND": wind_fuelhh,
                "AGWS_wind": agws_total,
                "WINDFOR": windfor_short,
            }
        ),
        max_rows=24,
    )
    scope = (
        windfor_short.join(wind_hourly.rename({"value": "fuelhh_hourly"}), on="start_time")
        .join(
            hourly_from_half_hourly(half_hourly=agws_total).rename({"value": "agws_hourly"}),
            on="start_time",
            how="inner",
        )
        .select(
            hours=pl.len(),
            mean_windfor=pl.col("value").mean(),
            mean_fuelhh=pl.col("fuelhh_hourly").mean(),
            mean_agws=pl.col("agws_hourly").mean(),
            windfor_over_fuelhh=pl.col("value").sum() / pl.col("fuelhh_hourly").sum(),
            fuelhh_over_agws=pl.col("fuelhh_hourly").sum() / pl.col("agws_hourly").sum(),
            corr_windfor_fuelhh=pl.corr("value", "fuelhh_hourly"),
            mean_abs_error_windfor_vs_fuelhh=(pl.col("value") - pl.col("fuelhh_hourly"))
            .abs()
            .mean(),
        )
    )
    section.add_table(title="WINDFOR scope against FUELHH WIND and AGWS", frame=scope)
    by_month = (
        windfor_short.join(wind_hourly.rename({"value": "fuelhh_hourly"}), on="start_time")
        .join(
            hourly_from_half_hourly(half_hourly=agws_total).rename({"value": "agws_hourly"}),
            on="start_time",
            how="inner",
        )
        .group_by(pl.col("start_time").dt.truncate("1mo").alias("month"))
        .agg(
            windfor_over_fuelhh=pl.col("value").sum() / pl.col("fuelhh_hourly").sum(),
            windfor_over_agws=pl.col("value").sum() / pl.col("agws_hourly").sum(),
            fuelhh_over_agws=pl.col("fuelhh_hourly").sum() / pl.col("agws_hourly").sum(),
        )
        .sort("month")
    )
    section.add_table(title="Ratio of wind series by month", frame=by_month, max_rows=40)
    ratio = float(scope["windfor_over_fuelhh"][0])
    section.add(
        f"WINDFOR over FUELHH WIND (ratio of sums): {ratio:.3f}; FUELHH WIND over AGWS wind "
        f"{float(scope['fuelhh_over_agws'][0]):.3f}. FUELHH WIND covers the wind farms metered in "
        "the Balancing Mechanism; AGWS includes embedded wind."
    )
    windfor_over_agws = float(scope["mean_windfor"][0]) / float(scope["mean_agws"][0])
    section.add(f"WINDFOR over AGWS wind (ratio of means): {windfor_over_agws:.3f}.")
    if not 0.9 < ratio < 1.1:
        section.problem(
            text=f"WINDFOR is not on the scope of FUELHH WIND: the ratio of sums is {ratio:.3f}, "
            f"where the ratio to AGWS onshore plus offshore is {windfor_over_agws:.3f}. The plan "
            "pairs WINDFOR with FUELHH WIND as 'the same scope'.",
            how="Compared the 3-hour-lead forecast with the matching outturn hourly mean, and "
            "the ratio by month.",
        )
    lead_table = pl.DataFrame(lead_rows)
    if lead_table.filter(pl.col("best_shift_by_correlation") != 0).height >= 3:
        section.problem(
            text="WINDFOR against FUELHH WIND: the correlation of hourly changes peaks at a "
            "negative shift (30 to 60 minutes) at every lead (see the table), so the hour "
            "that WINDFOR labels `t` agrees best with FUELHH wind averaged over the 30 to 60 "
            "minutes before `t`, not over the hour from `t`.",
            how="Shift table at forecast leads of 3, 6, 12, and 24 hours.",
        )
    nd = ndf.select("publish_time", "start_time", ndf=pl.col("demand")).join(
        tsdf.select("publish_time", "start_time", tsdf=pl.col("demand")),
        on=["publish_time", "start_time"],
        how="full",
        coalesce=True,
    )
    both = nd.drop_nulls()
    only_ndf = nd.filter(pl.col("tsdf").is_null()).height
    only_tsdf = nd.filter(pl.col("ndf").is_null()).height
    diff = both.select(
        n=pl.len(),
        min=(pl.col("tsdf") - pl.col("ndf")).min(),
        median=(pl.col("tsdf") - pl.col("ndf")).median(),
        max=(pl.col("tsdf") - pl.col("ndf")).max(),
        negative=((pl.col("tsdf") - pl.col("ndf")) < 0).sum(),
    )
    section.add_table(
        title="NDF against TSDF on the same (issue, half-hour): TSDF minus NDF (MW)", frame=diff
    )
    section.add(
        f"Keys only in NDF: {only_ndf:,}; only in TSDF: {only_tsdf:,}. Both are boundary N only."
    )
    if only_ndf or only_tsdf:
        issues_ndf = ndf.select("publish_time").unique()
        issues_tsdf = tsdf.select("publish_time").unique()
        only_tsdf_issues = issues_tsdf.join(issues_ndf, on="publish_time", how="anti")
        only_ndf_issues = issues_ndf.join(issues_tsdf, on="publish_time", how="anti")
        section.problem(
            text=f"NDF and TSDF (boundary N) do not cover the same keys: {only_ndf:,} only in NDF, "
            f"{only_tsdf:,} only in TSDF; {only_ndf_issues.height} issues only in NDF, "
            f"{only_tsdf_issues.height} only in TSDF"
            + (
                f" (e.g. {format_cell(value=only_tsdf_issues['publish_time'].min())})."
                if only_tsdf_issues.height
                else "."
            ),
            how="Full outer join on (publish_time, start_time).",
        )
    if diff["negative"][0]:
        section.problem(
            text=f"TSDF is below NDF on {diff['negative'][0]:,} matched rows, though transmission "
            "demand should exceed national demand.",
            how="Differenced the matched forecasts.",
        )
    outturn_gap = indo.join(itsdo.rename({"value": "itsdo"}), on="start_time").select(
        n=pl.len(),
        min=(pl.col("itsdo") - pl.col("value")).min(),
        median=(pl.col("itsdo") - pl.col("value")).median(),
        negative=((pl.col("itsdo") - pl.col("value")) < 0).sum(),
    )
    section.add_table(title="ITSDO minus INDO (MW)", frame=outturn_gap)
    if outturn_gap["negative"][0]:
        section.problem(
            text=f"ITSDO is below INDO on {outturn_gap['negative'][0]:,} half-hours.",
            how="Differenced the two outturn series.",
        )
    return section


def validate_notice_cutoffs(
    *,
    notices: pl.DataFrame,
    ndf: pl.DataFrame,
    tsdf: pl.DataFrame,
    windfor: pl.DataFrame,
    melngc: pl.DataFrame,
    lolpdrm: pl.DataFrame,
) -> Section:
    """Check that each notice cutoff has a recent issue of each forecast covering the period."""
    section = Section(name="Notice cutoffs")
    cutoffs = notices.with_columns(cutoff=pl.min_horizontal("publish_time", "stated_issue")).select(
        "cutoff", "period_start", "period_end"
    )
    rows: list[dict[str, object]] = []
    for row in cutoffs.iter_rows(named=True):
        entry: dict[str, object] = {"cutoff": row["cutoff"], "period_start": row["period_start"]}
        for label, frame in (
            ("NDF", ndf),
            ("TSDF", tsdf),
            ("WINDFOR", windfor),
            ("MELNGC", melngc),
            ("LOLPDRM", lolpdrm),
        ):
            available = frame.filter(pl.col("publish_time") <= row["cutoff"])
            latest = available["publish_time"].max() if available.height else None
            entry[f"{label}_age_min"] = (
                None if latest is None else (row["cutoff"] - latest).total_seconds() / 60
            )
            if latest is not None:
                covers = (
                    available.filter(pl.col("publish_time") == latest)
                    .filter(
                        (pl.col("start_time") >= row["period_start"])
                        & (pl.col("start_time") < row["period_end"])
                    )
                    .select("start_time")
                    .n_unique()
                )
                entry[f"{label}_rows_in_period"] = covers
        rows.append(entry)
    result = pl.DataFrame(rows, infer_schema_length=None)
    section.add_table(
        title="Age (minutes) of the latest issue at each notice's cutoff, and how many of the "
        "notice's half-hours (or hours, for WINDFOR) it covers",
        frame=result,
        max_rows=40,
    )
    stale = result.filter(
        (pl.col("NDF_age_min") > 120)
        | (pl.col("TSDF_age_min") > 120)
        | (pl.col("WINDFOR_age_min") > 240)
        | (pl.col("MELNGC_age_min") > 120)
        | (pl.col("LOLPDRM_age_min") > 120)
        | pl.col("NDF_age_min").is_null()
    )
    short = result.filter(
        (pl.col("NDF_rows_in_period") == 0) | (pl.col("WINDFOR_rows_in_period") == 0)
    )
    if stale.height:
        section.problem(
            text=f"{stale.height} notice cutoffs have a forecast issue older than 2 hours "
            "(4 hours for WINDFOR) or none.",
            how="Subtracted the latest publish_time at or before each cutoff from the cutoff.",
        )
    if short.height:
        section.problem(
            text=f"{short.height} notice cutoffs have an NDF or WINDFOR issue that does not cover "
            "the notice period at all.",
            how="Counted rows of the selected issue inside the notice period.",
        )
    return section


# ---------------------------------------------------------------------------------------------
# Temperature
# ---------------------------------------------------------------------------------------------


def validate_temperature() -> Section:  # noqa: PLR0912, PLR0915
    """Validate the daily GB temperature file and the per-city hourly cache."""
    section = Section(name="temperature")
    folder = RAW_DIR / TEMPERATURE_DIR_NAME
    daily = pl.read_parquet(folder / "gb_daily_temperature.parquet")
    lineage = json.loads((folder / "lineage.json").read_text())
    section.add(f"Days in `gb_daily_temperature.parquet`: {daily.height}.")
    expected = sorted(
        {
            start + timedelta(days=offset)
            for start, end in TEMPERATURE_WINDOWS
            for offset in range((end - start).days + 1)
        }
    )
    section.add(
        f"Days in the fetch script's temperature windows: {len(expected)} (from "
        f"{expected[0]} to {expected[-1]})."
    )
    duplicates = daily.height - daily["date"].n_unique()
    if duplicates:
        section.problem(text=f"temperature: {duplicates} duplicate dates.", how="Counted dates.")
    unexpected = sorted(set(daily["date"].to_list()) - set(expected))
    if unexpected:
        section.problem(
            text=f"temperature: dates outside the fetch windows: {unexpected[:5]}.",
            how="Compared the daily file with the windows.",
        )
    coverage_rows = []
    for product in TEMPERATURE_PRODUCTS:
        column = f"{product}_mean_c"
        present = set(daily.filter(pl.col(column).is_not_null())["date"].to_list())
        missing = sorted(set(expected) - present)
        coverage_rows.append(
            {
                "product": product,
                "days_present": len(present),
                "days_missing": len(missing),
                "first_missing": missing[0] if missing else None,
                "last_missing": missing[-1] if missing else None,
                "mean_c": number(value=daily[column].mean()),
                "min_c": number(value=daily[column].min()),
                "max_c": number(value=daily[column].max()),
            }
        )
    section.add_table(
        title="Coverage and range of each product's daily mean", frame=pl.DataFrame(coverage_rows)
    )
    section.add(
        "Open-Meteo's previous-day products start in February 2024, so null days before then are "
        "expected (the plan says so)."
    )
    for product in TEMPERATURE_PRODUCTS:
        column = f"{product}_mean_c"
        present = set(daily.filter(pl.col(column).is_not_null())["date"].to_list())
        missing = sorted(set(expected) - present)
        if product == "era5" and missing:
            section.problem(
                text=f"temperature: era5_mean_c is missing for {len(missing)} days, "
                f"{missing[0]} to {missing[-1]}. The plan needs ERA5 for 7 and 8 December in "
                "its final form; the fetch script skips ERA5 windows that end within 5 days of "
                "the run, so a re-run on or after 14 December is needed for 5 to 8 December.",
                how="Compared the days of the fetch windows with the non-null days of era5_mean_c.",
            )
        elif missing:
            first_valid, last_valid = min(present), max(present)
            before = [day for day in missing if day < first_valid]
            interior = [day for day in missing if first_valid < day < last_valid]
            tail = [day for day in missing if day > last_valid]
            section.add(
                f"`{column}`: first non-null day {first_valid}; {len(before)} missing days "
                f"before it (the product starts later), {len(interior)} missing days inside the "
                f"series, and {len(tail)} missing days after {last_valid} (not yet fetchable at "
                "the time of the run)."
            )
            if interior:
                section.problem(
                    text=f"temperature: {column} is missing for {len(interior)} days inside its "
                    f"series, e.g. {interior[:5]}.",
                    how="Compared the days of the fetch windows with the non-null days.",
                )
    outside = daily.unpivot(index="date", on=[f"{p}_mean_c" for p in TEMPERATURE_PRODUCTS]).filter(
        (pl.col("value") < TEMPERATURE_BOUNDS_C[0]) | (pl.col("value") > TEMPERATURE_BOUNDS_C[1])
    )
    if outside.height:
        section.problem(
            text=f"temperature: {outside.height} daily means lie outside {TEMPERATURE_BOUNDS_C}.",
            how="Range check of the daily means.",
        )
    both = daily.drop_nulls(["era5_mean_c", "previous_day1_mean_c", "previous_day2_mean_c"])
    differences = both.select(
        days=pl.len(),
        mean_prev1_minus_era5=(pl.col("previous_day1_mean_c") - pl.col("era5_mean_c")).mean(),
        rms_prev1_minus_era5=((pl.col("previous_day1_mean_c") - pl.col("era5_mean_c")) ** 2)
        .mean()
        .sqrt(),
        mean_prev2_minus_era5=(pl.col("previous_day2_mean_c") - pl.col("era5_mean_c")).mean(),
        rms_prev2_minus_era5=((pl.col("previous_day2_mean_c") - pl.col("era5_mean_c")) ** 2)
        .mean()
        .sqrt(),
        max_abs_prev2_minus_era5=(pl.col("previous_day2_mean_c") - pl.col("era5_mean_c"))
        .abs()
        .max(),
    )
    section.add_table(title="Previous-day forecasts against ERA5 (degC)", frame=differences)
    if (
        abs(float(differences["mean_prev2_minus_era5"][0])) > 1.0
        or float(differences["rms_prev2_minus_era5"][0]) > 3.0
    ):
        section.problem(
            text="temperature: the previous-day forecasts differ from ERA5 by more than 1 degC "
            "on average or more than 3 degC rms.",
            how="Mean and rms of the daily differences.",
        )
    section.add_table(
        title="The daily means on 6 to 8 December 2026",
        frame=daily.filter(pl.col("date").is_between(date(2026, 12, 6), date(2026, 12, 8))),
    )
    weights = [city.population_millions for city in CITIES]
    normalised = [w / sum(weights) for w in weights]
    lineage_weights = [c["population_millions"] for c in lineage["cities"]]
    section.add(
        f"Weights: {len(weights)} points, raw sum {sum(weights):.2f} million, normalised sum "
        f"{sum(normalised):.12f}. The lineage file lists {len(lineage_weights)} points with the "
        f"same weights: {lineage_weights == weights}."
    )
    if abs(sum(normalised) - 1) > 1e-9 or lineage_weights != weights:
        section.problem(
            text="temperature: the weights do not sum to 1 once normalised, or the lineage file "
            "differs from the script.",
            how="Summed the normalised weights and compared with lineage.json.",
        )
    city_rows: list[pl.DataFrame] = []
    hour_rows: list[dict[str, object]] = []
    for product in TEMPERATURE_PRODUCTS:
        for path in sorted((folder / "_city_cache" / product).glob("*.parquet")):
            frame = pl.read_parquet(path)
            stem = path.stem
            city_name, start_text, end_text = stem.rsplit("_", 2)
            window_days = (date.fromisoformat(end_text) - date.fromisoformat(start_text)).days + 1
            city = next(c for c in CITIES if c.name == city_name)
            hour_rows.append(
                {
                    "product": product,
                    "city": city_name,
                    "window": start_text,
                    "hours": frame.height,
                    "expected_hours": 24 * window_days,
                    "nulls": frame["temperature_c"].null_count(),
                    "duplicate_hours": frame.height - frame["time"].n_unique(),
                    "displacement_deg": max(
                        abs(float(frame["grid_latitude"][0]) - city.latitude),
                        abs(float(frame["grid_longitude"][0]) - city.longitude),
                    ),
                }
            )
            city_rows.append(frame.with_columns(product=pl.lit(product)))
    hours = pl.DataFrame(hour_rows)
    wrong_hours = hours.filter(pl.col("hours") != pl.col("expected_hours"))
    section.add_table(
        title="Hours per city and product, summed over windows",
        frame=hours.group_by("product", "city")
        .agg(
            files=pl.len(),
            hours=pl.col("hours").sum(),
            expected_hours=pl.col("expected_hours").sum(),
            nulls=pl.col("nulls").sum(),
            max_displacement_deg=pl.col("displacement_deg").max(),
        )
        .sort("product", "city"),
        max_rows=40,
    )
    section.add(
        f"City files whose hour count differs from 24 times the window length: "
        f"{wrong_hours.height} "
        f"of {hours.height}."
    )
    if wrong_hours.height:
        section.problem(
            text=f"temperature: {wrong_hours.height} city files do not hold 24 hours per day.",
            how="Compared each file's row count with 24 times its window length.",
        )
        section.add_table(title="Files with a wrong hour count", frame=wrong_hours)
    if hours["duplicate_hours"].sum():
        section.problem(
            text="temperature: some city files hold duplicate hours.", how="Counted distinct times."
        )
    if hours["nulls"].sum():
        section.add(
            f"Null hours in the city caches: {hours['nulls'].sum():,}. The daily mean drops a "
            "city-day with a missing hour."
        )
    if number(value=hours["displacement_deg"].max()) > 0.3:
        section.problem(
            text=f"temperature: Open-Meteo's grid point is up to "
            f"{hours['displacement_deg'].max():.2f} "
            "degrees from the requested point.",
            how="Compared grid_latitude and grid_longitude with the requested point.",
        )
    all_hours = pl.concat(city_rows)
    spread = (
        all_hours.filter(pl.col("product") == "era5")
        .group_by("city")
        .agg(
            mean_c=pl.col("temperature_c").mean(),
            min_c=pl.col("temperature_c").min(),
            max_c=pl.col("temperature_c").max(),
        )
        .sort("city")
    )
    section.add_table(title="ERA5 hourly temperature by city (degC)", frame=spread)
    # Recompute the daily means independently, from the hourly caches.
    weight_frame = pl.DataFrame(
        {"city": [c.name for c in CITIES], "weight": [w / sum(weights) for w in weights]}
    )
    recomputed_parts = [
        all_hours.filter(pl.col("product") == product)
        .group_by(pl.col("time").dt.date().alias("date"), "city")
        .agg(mean=pl.col("temperature_c").mean(), hours=pl.col("temperature_c").count())
        .filter(pl.col("hours") == 24)
        .join(weight_frame, on="city")
        .group_by("date")
        .agg(n=pl.len(), value=(pl.col("mean") * pl.col("weight")).sum())
        .filter(pl.col("n") == len(CITIES))
        .select("date", pl.col("value").alias(f"{product}_recomputed"))
        for product in TEMPERATURE_PRODUCTS
    ]
    compare = daily
    for part in recomputed_parts:
        compare = compare.join(part, on="date", how="left")
    max_diffs = {
        product: compare.select(
            (pl.col(f"{product}_mean_c") - pl.col(f"{product}_recomputed")).abs().max()
        ).item()
        for product in TEMPERATURE_PRODUCTS
    }
    unmatched = {
        product: compare.filter(
            pl.col(f"{product}_mean_c").is_not_null()
            != pl.col(f"{product}_recomputed").is_not_null()
        ).height
        for product in TEMPERATURE_PRODUCTS
    }
    section.add(
        f"Daily means recomputed from the hourly city caches with normalised weights: largest "
        f"absolute difference from the file {max_diffs}; days present in only one of the two "
        f"{unmatched}."
    )
    if any((v or 0) > 1e-6 for v in max_diffs.values()) or any(unmatched.values()):
        section.problem(
            text=f"temperature: the daily file disagrees with a recomputation from the city caches "
            f"(max differences {max_diffs}, unmatched days {unmatched}).",
            how="Recomputed the weighted daily mean from the hourly files.",
        )
    return section


# ---------------------------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------------------------


def comparison_days(*, last_day: date) -> list[date]:
    """Return every day of the winter windows up to `last_day`."""
    days: list[date] = []
    for start, end in WINTER_WINDOWS:
        stop = min(end, last_day)
        days += [start + timedelta(days=offset) for offset in range((stop - start).days + 1)]
    return days


def render(*, sections: Sequence[Section], now: datetime) -> str:
    """Assemble the report from the sections."""
    problems = [problem for section in sections for problem in section.problems]
    lines = [
        "# Validation of the raw data for the December 2026 supply-alerts study",
        "",
        f"Written by `validate_raw.py` at {now:%Y-%m-%d %H:%M} UTC. Every timestamp is UTC.",
        "",
        "## Data problems found",
        "",
    ]
    if problems:
        for index, problem in enumerate(problems, start=1):
            lines.append(
                f"{index}. **{problem.source}**: {problem.text} *Detected by:* {problem.how}"
            )
    else:
        lines.append("No data problem was found in any source.")
    lines += ["", "Per source:", ""]
    for section in sections:
        count = len(section.problems)
        lines.append(
            f"- {section.name}: "
            + (
                f"{count} problem{'s' if count != 1 else ''} found."
                if count
                else "no data problem found."
            )
        )
    lines.append("")
    for section in sections:
        lines += [f"## {section.name}", "", *section.lines]
        if not section.problems:
            lines += [f"No data problem found in {section.name}.", ""]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run every check and write the report."""
    now = datetime.now(tz=UTC)
    sections: list[Section] = []
    syswarn, notices = validate_syswarn(now=now)
    last_data_day = date(2026, 12, 9)
    cutoff_days = comparison_days(last_day=last_data_day)
    indo_section, indo = validate_demand_outturn(name="INDO", now=now)
    itsdo_section, itsdo = validate_demand_outturn(name="ITSDO", now=now)
    ndf_section, ndf = validate_forecast_demand(name="NDF", now=now, days_for_cutoff=cutoff_days)
    tsdf_section, tsdf = validate_forecast_demand(name="TSDF", now=now, days_for_cutoff=cutoff_days)
    windfor_section, windfor = validate_windfor(now=now, days_for_cutoff=cutoff_days)
    fuelhh_section, fuelhh = validate_fuelhh(now=now)
    interconnector_section = validate_interconnectors(now=now, fuelhh=fuelhh)
    agws_section, agws_wind = validate_agws(now=now)
    melngc_section, melngc = validate_melngc(now=now)
    lolpdrm_section, lolpdrm = validate_lolpdrm(now=now)
    fou_section = validate_fou2t14d(now=now, fuelhh=fuelhh)
    ocnmfd_section = validate_ocnmfd(now=now)
    remit_section = validate_remit()
    cross_section = validate_cross_source(
        indo=indo,
        itsdo=itsdo,
        ndf=ndf,
        tsdf=tsdf,
        fuelhh=fuelhh,
        agws_wind=agws_wind,
        windfor=windfor,
    )
    cutoff_section = validate_notice_cutoffs(
        notices=notices, ndf=ndf, tsdf=tsdf, windfor=windfor, melngc=melngc, lolpdrm=lolpdrm
    )
    temperature_section = validate_temperature()
    sections = [
        syswarn,
        ndf_section,
        tsdf_section,
        indo_section,
        itsdo_section,
        windfor_section,
        fuelhh_section,
        agws_section,
        interconnector_section,
        melngc_section,
        lolpdrm_section,
        fou_section,
        ocnmfd_section,
        remit_section,
        temperature_section,
        cross_section,
        cutoff_section,
    ]
    report = render(sections=sections, now=now)
    REPORT_PATH.write_text(report)
    print(report)
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
