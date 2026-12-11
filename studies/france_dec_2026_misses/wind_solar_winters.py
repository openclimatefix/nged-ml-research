"""Compare the wind-and-solar shortfall of 7 and 8 December 2026 with every other winter day.

Run: `uv run python studies/france_dec_2026_misses/wind_solar_winters.py --data-dir $S
--output-dir <folder>`, where `$S` is the study's data folder. The script reads RTE's day-ahead
forecasts and settled output of solar, onshore wind, and offshore wind from the ENTSO-E
Transparency Platform files under `<data-dir>/inputs/entsoe/`.

The shortfall of an hour is the sum over the three sources of settled output minus day-ahead
forecast, in gigawatts, so a negative value means less arrived than the forecast promised. An hour
counts only if all three sources have both values. A winter day is a day in December, January, or
February. Winter 2022-23 is left out, because the offshore files hold no usable data before the
summer of 2023.

The hourly series come from `entsoe_check.corrected_generation`, which moves each series back one
hour inside the windows where ENTSO-E stamps it late. The windows come from that function, never
from this script. `entsoe_check` reads the folder `<data-dir>/inputs/entsoe/` through its own
constant, so `--data-dir` must name the same study folder; the script stops if it does not.

Writes `table_wind_solar_winters.csv`, `report_wind_solar_winters.md`, and the figure
`wind_solar_winters.svg` with a PNG preview into the output folder.
"""

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final

import altair as alt
import entsoe_check
import plotting.ocf_theme as ocf
import polars as pl
from studies.charts import CONTENT_WIDTH_PX
from studies.sources import INPUTS_FOLDER

SOURCES: Final[tuple[str, ...]] = ("solar", "onshore", "offshore")
SOURCE_FILE_KEYS: Final[dict[str, str]] = {
    "solar": "SOLAR",
    "onshore": "ONSHORE",
    "offshore": "OFFSHORE",
}
SOURCE_LABELS: Final[dict[str, str]] = {
    "solar": "Solar",
    "onshore": "Onshore wind",
    "offshore": "Offshore wind",
}
SOURCE_COLOURS: Final[dict[str, str]] = {
    "Solar": ocf.BRAND_ORANGE,
    "Onshore wind": ocf.DATA_BLUE,
    "Offshore wind": ocf.DATA_SKY,
}
POOLED: Final[str] = "all winters"
BIASED_WINTER: Final[str] = "2023-24"
"""The winter in which RTE's onshore wind forecast ran about 1 GW high."""
WINTER_MONTHS: Final[tuple[int, ...]] = (12, 1, 2)
FIRST_WINTER_DAY: Final[date] = date(2023, 12, 1)
EVENT_DAYS: Final[dict[date, str]] = {
    date(2026, 12, 7): "Monday 7 December 2026",
    date(2026, 12, 8): "Tuesday 8 December 2026",
}
MONDAY: Final[date] = date(2026, 12, 7)
MIN_HOURS_PER_DAY: Final[int] = 20
"""A day counts only if at least this many of its 24 hours have all six values."""
MIN_DAYTIME_HOURS: Final[int] = 6
"""The daytime mean needs at least this many of the 8 hours from 08:00 to 16:00 UTC."""
DAYTIME_START_HOUR: Final[int] = 8
DAYTIME_END_HOUR: Final[int] = 16
OTHER_DAYS: Final[str] = "Other winter days"
MEDIAN_DAY: Final[str] = "Median winter day"
MONDAY_NAME: Final[str] = "Monday 7 December 2026"
GREY: Final[str] = "#B0B0B0"
EVENT_COLOURS: Final[dict[str, str]] = {
    OTHER_DAYS: GREY,
    "Monday 7 December 2026": ocf.BRAND_ORANGE,
    "Tuesday 8 December 2026": ocf.DATA_BLUE,
}
EVENT_SHAPES: Final[dict[str, str]] = {
    OTHER_DAYS: "circle",
    "Monday 7 December 2026": "diamond",
    "Tuesday 8 December 2026": "square",
}
TITLE_LINE: Final[int] = 85
"""Characters that fit one line of the 15 px title at the plot's width."""
SUBTITLE_LINE: Final[int] = 115
"""Characters that fit one line of the 11 px subtitle at the plot's width."""
ZERO_NAME: Final[str] = "Measured equals forecast"
LEFT_MARGIN_PX: Final[int] = 110
WIDTH: Final[int] = CONTENT_WIDTH_PX - LEFT_MARGIN_PX - 20


def read_source(*, source: str) -> pl.DataFrame:
    """Read one source as hourly gigawatts, each series moved back inside its shifted windows.

    Args:
        source: One of `SOURCES`.

    Returns:
        Columns `time` (UTC hour start), `<source>_da`, and `<source>_actual`, in gigawatts, null
        where the file holds a missing marker.
    """
    frame = entsoe_check.corrected_generation(kind=SOURCE_FILE_KEYS[source])
    return frame.select(
        "time",
        pl.col("da_gw").alias(f"{source}_da"),
        pl.col("actual_gw").alias(f"{source}_actual"),
    )


def winter_hours() -> pl.DataFrame:
    """Join the three sources and keep winter hours with each source's error and the total.

    Every winter hour from December 2023 to the last hour in the files has a row, so an hour that
    the files lack shows as `in_files` false rather than disappearing.

    Returns:
        One row per winter hour with `time`, `date`, `winter`, `in_files`, `valid` (all six values
        present), `<source>_error` (settled minus day-ahead, GW), and `shortfall` (their sum, null
        where `valid` is false).
    """
    joined = read_source(source=SOURCES[0])
    for source in SOURCES[1:]:
        joined = joined.join(read_source(source=source), on="time", how="full", coalesce=True)
    joined = joined.with_columns(in_files=pl.lit(value=True))
    last_time = joined.select(pl.col("time").max()).item()
    grid = pl.select(
        time=pl.datetime_range(
            datetime.combine(FIRST_WINTER_DAY, datetime.min.time()),
            last_time,
            interval="1h",
            eager=True,
        )
    )
    joined = grid.join(joined, on="time", how="left").with_columns(
        pl.col("in_files").fill_null(value=False)
    )
    value_columns = [f"{s}_{kind}" for s in SOURCES for kind in ("da", "actual")]
    return (
        joined.sort("time")
        .with_columns(
            date=pl.col("time").dt.date(),
            valid=pl.all_horizontal(pl.col(value_columns).is_not_null()),
            **{f"{s}_error": pl.col(f"{s}_actual") - pl.col(f"{s}_da") for s in SOURCES},
        )
        .filter(pl.col("time").dt.month().is_in(WINTER_MONTHS))
        .with_columns(
            shortfall=pl.when(pl.col("valid"))
            .then(pl.sum_horizontal(*[pl.col(f"{s}_error") for s in SOURCES]))
            .otherwise(None),
            start_year=pl.when(pl.col("time").dt.month() == WINTER_MONTHS[0])
            .then(pl.col("time").dt.year())
            .otherwise(pl.col("time").dt.year() - 1),
        )
        .with_columns(
            winter=pl.format("{}-{}", pl.col("start_year"), (pl.col("start_year") + 1) % 100)
        )
        .drop("start_year")
    )


def daily_table(*, hourly: pl.DataFrame) -> pl.DataFrame:
    """Summarise each winter day by its worst hour and its daytime mean.

    Args:
        hourly: Output of `winter_hours`.

    Returns:
        One row per day with at least `MIN_HOURS_PER_DAY` valid hours: `date`, `winter`,
        `valid_hours`, `worst_gw`, and `daytime_gw`.
    """
    valid = hourly.filter(pl.col("valid"))
    daytime = pl.col("time").dt.hour().is_between(DAYTIME_START_HOUR, DAYTIME_END_HOUR - 1)
    return (
        valid.group_by("date", "winter")
        .agg(
            pl.len().alias("valid_hours"),
            pl.col("shortfall").min().alias("worst_gw"),
            pl.col("shortfall").filter(daytime).mean().alias("daytime_gw"),
            pl.col("shortfall").filter(daytime).len().alias("daytime_hours"),
        )
        .filter(
            pl.col("valid_hours") >= MIN_HOURS_PER_DAY,
            pl.col("daytime_hours") >= MIN_DAYTIME_HOURS,
        )
        .drop("daytime_hours")
        .sort("date")
    )


def rank_of(*, daily: pl.DataFrame, day: date, column: str) -> tuple[int, int, float]:
    """Rank one day among all winter days, most negative first.

    Args:
        daily: Output of `daily_table`.
        day: The day to rank.
        column: `worst_gw` or `daytime_gw`.

    Returns:
        The rank (1 is the largest shortfall), the number of days ranked, and the percentage of
        the other days whose shortfall was smaller than this day's.
    """
    value = daily.filter(pl.col("date") == day)[column].item()
    n_days = daily.height
    smaller = daily.filter(pl.col(column) > value).height
    return (
        daily.filter(pl.col(column) < value).height + 1,
        n_days,
        100.0 * smaller / (n_days - 1),
    )


def strip_data(*, daily: pl.DataFrame) -> pl.DataFrame:
    """Add a deterministic vertical jitter and the group name to each day for the strip chart."""
    return daily.with_columns(
        group=pl.when(pl.col("date").is_in(list(EVENT_DAYS)))
        .then(pl.col("date").replace_strict(EVENT_DAYS, return_dtype=pl.String))
        .otherwise(pl.lit(OTHER_DAYS)),
        jitter=((pl.col("date").hash(seed=7) % 1000) / 1000.0 - 0.5) * 0.8,
    )


def strip_chart(*, daily: pl.DataFrame) -> alt.LayerChart:
    """Draw every winter day's worst-hour shortfall as one dot per day, one row per winter."""
    data = strip_data(daily=daily)
    winters = sorted(daily["winter"].unique().to_list())
    winter_index = {name: i for i, name in enumerate(winters)}
    data = data.with_columns(
        y=pl.col("winter").replace_strict(winter_index, return_dtype=pl.Float64) + pl.col("jitter")
    )
    colour = alt.Color(
        "group:N",
        title=None,
        scale=alt.Scale(domain=list(EVENT_COLOURS), range=list(EVENT_COLOURS.values())),
        legend=alt.Legend(orient="top", direction="horizontal", symbolSize=90),
    )
    shape = alt.Shape(
        "group:N",
        title=None,
        scale=alt.Scale(domain=list(EVENT_SHAPES), range=list(EVENT_SHAPES.values())),
    )
    y = alt.Y(
        "y:Q",
        title=None,
        scale=alt.Scale(domain=[len(winters) - 0.5, -0.5]),
        axis=alt.Axis(
            values=list(range(len(winters))),
            labelExpr=f"{winters!r}[round(datum.value)]".replace("'", '"'),
            ticks=False,
            domain=False,
        ),
    )
    x = alt.X(
        "worst_gw:Q",
        title="Measured minus forecast output in the day's worst hour (GW; negative: shortfall)",
        scale=alt.Scale(zero=False),
    )
    base = alt.Chart(data)
    others = (
        base.transform_filter(alt.datum.group == OTHER_DAYS)
        .mark_point(filled=True, size=40, opacity=0.6, aria=False)
        .encode(x=x, y=y, color=colour, shape=shape)  # ty: ignore[missing-attribute]
    )
    events = (
        base.transform_filter(alt.datum.group != OTHER_DAYS)
        .mark_point(filled=True, size=170, stroke="white", strokeWidth=1, aria=False)
        .encode(x=x, y=y, color=colour, shape=shape)  # ty: ignore[missing-attribute]
    )
    labels = [
        base.transform_filter(alt.datum.group == name)
        .mark_text(align=align, dx=dx, dy=dy, fontSize=11, aria=False)
        .encode(x=x, y=y, text="group:N", color=alt.value("#222222"))  # ty: ignore[missing-attribute]
        for name, align, dx, dy in (
            (MONDAY_NAME, "right", -12, -10),
            ("Tuesday 8 December 2026", "left", 10, 14),
        )
    ]
    return alt.layer(others, events, *labels).properties(width=WIDTH, height=130)  # ty: ignore[invalid-explicit-return]


def hourly_profile(*, hourly: pl.DataFrame) -> pl.DataFrame:
    """Return Monday's error by source and hour, and the median winter day's, in long form."""
    long = hourly.filter(pl.col("valid")).unpivot(
        on=[f"{s}_error" for s in SOURCES],
        index=["time", "date"],
        variable_name="source",
        value_name="error_gw",
    )
    long = long.with_columns(
        source=pl.col("source")
        .str.replace("_error", "")
        .replace_strict(SOURCE_LABELS, return_dtype=pl.String),
        hour=pl.col("time").dt.hour(),
    )
    median = (
        long.filter(~pl.col("date").is_in(list(EVENT_DAYS)))
        .group_by("source", "hour")
        .agg(pl.col("error_gw").median())
        .with_columns(series=pl.lit(MEDIAN_DAY))
    )
    monday = (
        long.filter(pl.col("date") == MONDAY)
        .select("source", "hour", "error_gw")
        .with_columns(series=pl.lit(MONDAY_NAME))
    )
    return pl.concat([monday, median.select(monday.columns)]).sort("series", "source", "hour")


def profile_chart(*, profile: pl.DataFrame) -> alt.LayerChart:
    """Draw Monday's error of each source by hour against the median winter day's."""
    x = alt.X(
        "hour:Q",
        title="Hour starting (UTC; French local time is 1 hour later in winter)",
        scale=alt.Scale(domain=[0, 24], nice=False),
        axis=alt.Axis(values=[0, 6, 12, 18, 24]),
    )
    y = alt.Y(
        "error_gw:Q", title="Measured minus day-ahead forecast (GW)", scale=alt.Scale(zero=True)
    )
    colour = alt.Color(
        "source:N",
        title=None,
        scale=alt.Scale(domain=list(SOURCE_COLOURS), range=list(SOURCE_COLOURS.values())),
        legend=alt.Legend(
            orient="top", direction="horizontal", symbolType="stroke", symbolStrokeWidth=3
        ),
    )
    dash = alt.StrokeDash(
        "series:N",
        title=None,
        scale=alt.Scale(
            domain=[MONDAY_NAME, MEDIAN_DAY, ZERO_NAME], range=[[1, 0], [5, 4], [1, 3]]
        ),
        legend=alt.Legend(
            orient="top",
            direction="horizontal",
            symbolType="stroke",
            symbolStrokeColor="#555555",
            symbolStrokeWidth=2,
            columns=2,
        ),
    )
    base = alt.Chart(profile)
    monday = (
        base.transform_filter(alt.datum.series == MONDAY_NAME)
        .mark_line(strokeWidth=2.5, aria=False)
        .encode(x=x, y=y, color=colour, strokeDash=dash, order="hour:Q")  # ty: ignore[missing-attribute]
    )
    median = (
        base.transform_filter(alt.datum.series == MEDIAN_DAY)
        .mark_line(strokeWidth=2, aria=False)
        .encode(x=x, y=y, color=colour, strokeDash=dash, order="hour:Q")  # ty: ignore[missing-attribute]
    )
    zero = (
        alt.Chart(pl.DataFrame({"series": [ZERO_NAME], "error_gw": [0.0]}))
        .mark_rule(color="#888888", strokeWidth=1.5, aria=False)
        .encode(y=y, strokeDash=dash)  # ty: ignore[missing-attribute]
    )
    zero_label = (
        alt.Chart(pl.DataFrame({"hour": [24.0], "error_gw": [0.0], "text": [ZERO_NAME]}))
        .mark_text(align="right", dy=-7, fontSize=11, color="#555555", aria=False)
        .encode(x=x, y=y, text="text:N")  # ty: ignore[missing-attribute]
    )
    return alt.layer(zero, zero_label, median, monday).properties(width=WIDTH, height=190)  # ty: ignore[invalid-explicit-return]


def _ordinal(number: int) -> str:
    """Return 29 as `29th`."""
    suffix = (
        "th" if 10 <= number % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    )
    return f"{number}{suffix}"


def wrap(*, text: str, width: int) -> list[str]:
    """Split text into lines of at most `width` characters, at spaces."""
    lines: list[str] = []
    current = ""
    for word in text.split():
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    return [*lines, current]


def figure(
    *, daily: pl.DataFrame, profile: pl.DataFrame, title: str, subtitle: str
) -> alt.VConcatChart:
    """Stack the two panels under a title that states the finding."""
    return (
        alt.vconcat(strip_chart(daily=daily), profile_chart(profile=profile), spacing=30)
        .properties(
            title=alt.Title(
                wrap(text=title, width=TITLE_LINE),
                subtitle=wrap(text=subtitle, width=SUBTITLE_LINE),
                fontSize=15,
                anchor="start",
            )
        )
        .resolve_scale(color="independent", shape="independent", strokeDash="independent")  # ty: ignore[missing-attribute]
        .configure_view(stroke=None)  # ty: ignore[missing-attribute]
        .configure_axis(labelFontSize=11, titleFontSize=11)  # ty: ignore[missing-attribute]
        .configure_legend(labelFontSize=11)
    )


Ranks = dict[str, dict[date, dict[str, tuple[int, int, float]]]]


def rank_pools(*, daily: pl.DataFrame) -> Ranks:
    """Rank each event day among all winter days and among those without the biased winter."""
    pools = {
        POOLED: daily,
        f"all winters except {BIASED_WINTER}": daily.filter(pl.col("winter") != BIASED_WINTER),
    }
    return {
        name: {
            day: {c: rank_of(daily=pool, day=day, column=c) for c in ("worst_gw", "daytime_gw")}
            for day in EVENT_DAYS
        }
        for name, pool in pools.items()
    }


def _rank_lines(*, daily: pl.DataFrame, ranks: Ranks) -> list[str]:
    """Write one bullet per pool, day, and measure."""
    lines = []
    for pool, by_day in ranks.items():
        lines += [f"### Ranked among {pool}", ""]
        for day, by_metric in by_day.items():
            for column, label in (("worst_gw", "worst hour"), ("daytime_gw", "daytime mean")):
                rank, n_days, percentile = by_metric[column]
                value = daily.filter(pl.col("date") == day)[column].item()
                lines.append(
                    f"- {EVENT_DAYS[day]}, {label}: {value:.2f} GW, rank {rank} of {n_days} days; "
                    f"{percentile:.1f}% of the other days had a smaller shortfall."
                )
        lines.append("")
    return lines


def _bias_lines(*, hourly: pl.DataFrame) -> list[str]:
    """Tabulate each winter's mean daytime error per source, which shows the 2023-24 wind bias."""
    daytime = hourly.filter(
        pl.col("valid"),
        pl.col("time").dt.hour().is_between(DAYTIME_START_HOUR, DAYTIME_END_HOUR - 1),
        ~pl.col("date").is_in(list(EVENT_DAYS)),
    )
    table = (
        daytime.group_by("winter")
        .agg(*[pl.col(f"{s}_error").mean().alias(s) for s in SOURCES])
        .sort("winter")
    )
    lines = [
        "## Why winter 2023-24 differs",
        "",
        (
            "RTE's onshore wind forecast ran about 1 GW high in winter 2023-24. Mean settled minus "
            "day-ahead error in the hours starting 08:00 to 15:00 UTC, in GW, excluding 7 and 8 "
            "December 2026:"
        ),
        "",
        "| Winter | Solar | Onshore wind | Offshore wind |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {row['winter']} | " + " | ".join(f"{row[s]:.2f}" for s in SOURCES) + " |"
        for row in table.iter_rows(named=True)
    ]
    return [*lines, ""]


def _count_lines(*, hourly: pl.DataFrame, daily: pl.DataFrame) -> list[str]:
    """Count hours per winter, separating hours not yet published from hours missing."""
    last_valid = hourly.filter(pl.col("valid"))["time"].max()
    counted = hourly.filter(pl.col("time") <= last_valid)
    unpublished = hourly.filter(pl.col("time") > last_valid)
    counts = (
        counted.group_by("winter")
        .agg(
            pl.len().alias("hours"),
            (~pl.col("in_files")).sum().alias("absent"),
            (pl.col("in_files") & ~pl.col("valid")).sum().alias("gaps"),
        )
        .join(daily.group_by("winter").agg(pl.len().alias("days")), on="winter", how="left")
        .sort("winter")
    )
    last_text = f"{last_valid:%Y-%m-%d %H:%M} UTC"
    lines = [
        "## Rows per winter",
        "",
        f"Hours are counted up to the last hour with all six values, {last_text}.",
        "",
        "| Winter | Hours | Absent from the files | In the files, a value missing | Days kept |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {row['winter']} | {row['hours']} | {row['absent']} | {row['gaps']} | "
        f"{row['days'] or 0} |"
        for row in counts.iter_rows(named=True)
    ]
    absent_times = counted.filter(~pl.col("in_files"))["time"].to_list()
    absent_text = ", ".join(f"{t:%Y-%m-%d %H:%M} UTC" for t in absent_times) or "none"
    lines += [
        "",
        (
            f"{unpublished.height} hours after {last_text} are not counted, because the settled "
            "values are not yet published."
        ),
        "",
        (
            f"Hours absent from the files: {absent_text}. The hour starting 23:00 UTC on 31 "
            "December 2025 falls between the 2025 file, which ends at local midnight, and the "
            "2026 file, which starts at 00:00 UTC. It changes no rank, because its day keeps 23 "
            "valid hours."
        ),
        "",
    ]
    return lines


def _outlier_lines(*, hourly: pl.DataFrame) -> list[str]:
    """Describe the single hour with the largest shortfall of all, which is a data outlier."""
    valid = hourly.filter(pl.col("valid"))
    worst = valid.sort("shortfall").row(0, named=True)
    neighbours = hourly.filter(
        pl.col("time").is_in(
            [worst["time"] - timedelta(hours=1), worst["time"] + timedelta(hours=1)]
        )
    ).sort("time")
    around = " and ".join(f"{v:.2f}" for v in neighbours["onshore_actual"].to_list())
    return [
        "## The largest single-hour shortfall is probably a data outlier",
        "",
        (
            f"The hour starting {worst['time']:%Y-%m-%d %H:%M} UTC has a shortfall of "
            f"{worst['shortfall']:.1f} GW. Its settled onshore wind is "
            f"{worst['onshore_actual']:.2f} GW, between {around} GW in the hours either side. "
            "A review against eCO2mix measured wind found a real storm dip on 12 February 2026 "
            "at 13:00 UTC, but a shallower one, about 13.6 GW for that hour. The hour does not "
            "change the rank of 7 or 8 December 2026."
        ),
        "",
        "## Spurious night-time solar values",
        "",
        (
            "In winter, ENTSO-E's settled solar output shows about 0.2 to 0.25 GW at the hours "
            "starting 06:00, 07:00, 17:00, and 18:00 UTC, when the day-ahead forecast and eCO2mix "
            "are both near zero (found in a review against eCO2mix). These values add a small "
            "positive error outside the daytime window and raise the median-day solar line at "
            "07:00 UTC. They do not affect the worst hour."
        ),
        "",
    ]


def _correction_lines() -> list[str]:
    """List the windows in which `entsoe_check` moved a series back one hour, and what stays."""
    windows = entsoe_check.applied_windows()
    lines = [
        "## Timing corrections applied",
        "",
        (
            "`entsoe_check.corrected_generation` moved each series below back one hour in the "
            "windows shown (UTC dates, inclusive). A negative lag means ENTSO-E stamped the series "
            "one hour late. The solar and onshore wind actuals are late from autumn 2023 to 1 "
            "April "
            "2024, and RTE's solar forecasts are late by a whole hour from 4 July 2025 to 8 "
            "January "
            "2026."
        ),
        "",
        "| Series | Lag (hours) | First day | Last day | How found |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {row['series']} | {row['lag']} | {row['first_day']} | {row['last_day']} | "
        f"{row['note']} |"
        for row in windows.sort("series", "first_day").iter_rows(named=True)
    ]
    return [
        *lines,
        "",
        (
            "Two offsets remain in RTE's forecasts as ENTSO-E archives them, and they matter for a "
            "comparison across winters. Its solar forecast is about 30 minutes late from 2023 to "
            "June 2025, and about 60 minutes late until 8 January 2026 before the correction "
            "above. "
            "Its wind forecasts are 30 to 60 minutes late before 2026 and are not corrected, "
            "because a "
            "one-hour shift is not supported. Only winter 2026 (from 9 January) is on time, so "
            "earlier winters' shortfalls carry a timing error of up to half an hour in the "
            "forecast."
        ),
        "",
    ]


def write_report(*, path: Path, hourly: pl.DataFrame, daily: pl.DataFrame, ranks: Ranks) -> None:
    """Write the ranks, percentiles, and row counts behind the figure as markdown."""
    lines = [
        "# Wind and solar shortfall on 7 and 8 December 2026 against other winter days",
        "",
        (
            "Shortfall of an hour: settled output minus day-ahead forecast, summed over solar, "
            "onshore wind, and offshore wind, in gigawatts (negative: less arrived than forecast). "
            "An hour counts only if all three sources have both values. A day counts if at least "
            f"{MIN_HOURS_PER_DAY} of its hours count and at least {MIN_DAYTIME_HOURS} of the 8 "
            "hours from 08:00 to 16:00 UTC count. Winter days are December, January, and "
            "February from December 2023. Winter 2022-23 is excluded because the offshore files "
            "hold no usable data before the summer of 2023."
        ),
        "",
        "## Ranks (1 is the largest shortfall)",
        "",
        (
            f"Both rankings are given because RTE's onshore wind forecast ran about 1 GW high in "
            f"winter {BIASED_WINTER}, which pushes that winter's days towards larger shortfalls."
        ),
        "",
        *_rank_lines(daily=daily, ranks=ranks),
        *_bias_lines(hourly=hourly),
        *_count_lines(hourly=hourly, daily=daily),
        *_outlier_lines(hourly=hourly),
        *_correction_lines(),
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    """Build the table, the report, and the figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="The study's data folder.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.data_dir / INPUTS_FOLDER / "entsoe").resolve() != entsoe_check.ENTSOE_DIR.resolve():
        raise ValueError(
            f"--data-dir names {args.data_dir}, but entsoe_check reads {entsoe_check.ENTSOE_DIR}; "
            "set DATA_PATH_INTERNAL to match."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    hourly = winter_hours()
    daily = daily_table(hourly=hourly)
    missing = [day for day in EVENT_DAYS if day not in set(daily["date"].to_list())]
    if missing:
        raise ValueError(f"Event days without enough valid hours: {missing}")
    ranks = rank_pools(daily=daily)
    daily.write_csv(args.output_dir / "table_wind_solar_winters.csv")
    write_report(
        path=args.output_dir / "report_wind_solar_winters.md",
        hourly=hourly,
        daily=daily,
        ranks=ranks,
    )

    pooled = ranks[POOLED][MONDAY]["worst_gw"]
    trimmed = ranks[f"all winters except {BIASED_WINTER}"][MONDAY]["worst_gw"]
    chart = figure(
        daily=daily,
        profile=hourly_profile(hourly=hourly),
        title=(
            f"Monday 7 December 2026 had the {_ordinal(pooled[0])}-largest wind-and-solar "
            f"shortfall of {pooled[1]} winter days, and the {_ordinal(trimmed[0])}-largest of "
            f"{trimmed[1]} days outside winter {BIASED_WINTER}"
        ),
        subtitle=(
            "France. Top panel: for each winter day (December to February) from 1 December 2023 "
            "to 9 December 2026, measured output of solar, onshore wind, and offshore wind added "
            "together, minus the day-ahead forecast of RTE (Réseau de Transport d'Électricité, "
            "France's transmission system operator), in the hour in which that difference was "
            "lowest. A negative value is a shortfall. The second rank leaves out winter 2023-24, "
            "because "
            "RTE's onshore wind forecast ran about 1 GW high on average that winter, deepening "
            "that winter's shortfalls. Bottom panel: measured minus forecast output of each source "
            "by hour on Monday 7 December only, against the median over all the other winter "
            "days. Tuesday 8 December appears in the top panel only. Source: the ENTSO-E "
            "(European Network of Transmission System Operators for Electricity) Transparency "
            "Platform."
        ),
    )
    chart.save(str(args.output_dir / "wind_solar_winters.svg"))
    chart.save(str(args.output_dir / "wind_solar_winters.png"), scale_factor=2)


if __name__ == "__main__":
    main()
