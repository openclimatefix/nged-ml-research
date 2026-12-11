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

Writes `table_wind_solar_winters.csv`, `report_wind_solar_winters.md`, and the figure
`wind_solar_winters.svg` with a PNG preview into the output folder.
"""

import argparse
from datetime import date
from pathlib import Path
from typing import Final

import altair as alt
import plotting.ocf_theme as ocf
import polars as pl
from entsoe_check import utc_times
from studies.charts import CONTENT_WIDTH_PX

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
GW: Final[float] = 1000.0
WINTER_MONTHS: Final[tuple[int, ...]] = (12, 1, 2)
FIRST_WINTER_DAY: Final[date] = date(2023, 12, 1)
EVENT_DAYS: Final[dict[date, str]] = {
    date(2026, 12, 7): "Monday 7 December 2026",
    date(2026, 12, 8): "Tuesday 8 December 2026",
}
HOURS_PER_DAY: Final[int] = 24
MAX_LAG: Final[int] = 3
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
TEXT_LINE: Final[int] = 85
"""Characters that fit one line of a title or subtitle at the plot's width."""
LEFT_MARGIN_PX: Final[int] = 110
WIDTH: Final[int] = CONTENT_WIDTH_PX - LEFT_MARGIN_PX - 20


def read_source(*, entsoe_dir: Path, source: str) -> pl.DataFrame:
    """Read every file of one source as hourly gigawatts with UTC start times.

    Args:
        entsoe_dir: Folder holding the ENTSO-E CSV files.
        source: One of `SOURCES`.

    Returns:
        Columns `time` (UTC hour start), `<source>_da`, and `<source>_actual`, in gigawatts, null
        where the file holds a missing marker.
    """
    key = SOURCE_FILE_KEYS[source]
    pieces = []
    for path in sorted(entsoe_dir.glob(f"GUI_WIND_SOLAR_GENERATION_FORECAST_{key}_*.csv")):
        frame = pl.read_csv(path, infer_schema_length=0)
        times, _ = utc_times(frame=frame, path=path)
        pieces.append(
            frame.select(
                times.alias("time"),
                # Non-numeric markers (`n/e`, `N/A`, `-`, empty) become null.
                (pl.col("Day-ahead (MW)").cast(pl.Float64, strict=False) / GW).alias(
                    f"{source}_da"
                ),
                (pl.col("Actual (MW)").cast(pl.Float64, strict=False) / GW).alias(
                    f"{source}_actual"
                ),
            )
        )
    if not pieces:
        raise FileNotFoundError(f"No {key} file in {entsoe_dir}")
    return (
        pl.concat(pieces)
        .group_by(pl.col("time").dt.truncate("1h").alias("time"))
        .agg(pl.all().exclude("time").mean())
        .sort("time")
    )


def correct_solar_forecast_timing(*, joined: pl.DataFrame) -> pl.DataFrame:
    """Return the joined hourly table with a shifted solar forecast moved back to its true hour.

    This is the single place where the correction from `entsoe_check.py` is applied to the
    `solar_da` column. It currently returns the table unchanged.

    Args:
        joined: Hourly table with `time` and the `<source>_da` and `<source>_actual` columns.

    Returns:
        The table with `solar_da` corrected.
    """
    # TODO: replace this body with a call to the `entsoe_check.py` correction function.
    return joined


def winter_hours(*, entsoe_dir: Path) -> pl.DataFrame:
    """Join the three sources and keep winter hours with each source's error and the total.

    Args:
        entsoe_dir: Folder holding the ENTSO-E CSV files.

    Returns:
        One row per winter hour with `time`, `date`, `winter`, `valid` (all six values present),
        `<source>_error` (settled minus day-ahead, GW), and `shortfall` (their sum).
    """
    joined = read_source(entsoe_dir=entsoe_dir, source=SOURCES[0])
    for source in SOURCES[1:]:
        joined = joined.join(
            read_source(entsoe_dir=entsoe_dir, source=source), on="time", how="full", coalesce=True
        )
    # TODO: apply the day-ahead timing correction from `entsoe_check.py` (name to be confirmed).
    # ENTSO-E stamps the day-ahead and intraday solar forecast 1 hour late from about July 2025 to
    # 8 January 2026, so the correction moves the solar forecast back 1 hour here, before any
    # shortfall is computed.
    joined = correct_solar_forecast_timing(joined=joined)
    value_columns = [f"{s}_{kind}" for s in SOURCES for kind in ("da", "actual")]
    return (
        joined.sort("time")
        .with_columns(
            date=pl.col("time").dt.date(),
            valid=pl.all_horizontal(pl.col(value_columns).is_not_null()),
            **{f"{s}_error": pl.col(f"{s}_actual") - pl.col(f"{s}_da") for s in SOURCES},
        )
        .filter(pl.col("date") >= FIRST_WINTER_DAY, pl.col("time").dt.month().is_in(WINTER_MONTHS))
        .with_columns(
            shortfall=pl.sum_horizontal(*[pl.col(f"{s}_error") for s in SOURCES]),
            start_year=pl.when(pl.col("time").dt.month() == WINTER_MONTHS[0])
            .then(pl.col("time").dt.year())
            .otherwise(pl.col("time").dt.year() - 1),
        )
        .with_columns(
            winter=pl.format("{}-{}", pl.col("start_year"), (pl.col("start_year") + 1) % 100)
        )
        .drop("start_year")
    )


def profile_lags(*, hourly: pl.DataFrame) -> pl.DataFrame:
    """Find, per winter and source, the shift that best aligns the day-ahead and actual profiles.

    The mean output by hour of day is computed for the day-ahead forecast and the settled output
    over the valid hours. The lag is the number of hours, from -3 to 3, by which the day-ahead
    profile must be moved later to match the settled profile best (least squared difference, in
    gigawatts). A lag of 0 is expected. A source whose profile is flat, such as offshore wind,
    gives an uninformative lag.

    Args:
        hourly: Output of `winter_hours`.

    Returns:
        Columns `winter`, `source`, and `lag_hours`.
    """
    rows = []
    valid = hourly.filter(pl.col("valid")).with_columns(hour=pl.col("time").dt.hour())
    for winter in sorted(valid["winter"].unique().to_list()):
        for source in SOURCES:
            profile = (
                valid.filter(pl.col("winter") == winter)
                .group_by("hour")
                .agg(
                    pl.col(f"{source}_da").mean().alias("da"),
                    pl.col(f"{source}_actual").mean().alias("actual"),
                )
                .sort("hour")
            )
            if profile.height != HOURS_PER_DAY:
                continue
            da = profile["da"].to_list()
            actual = profile["actual"].to_list()
            errors = {
                lag: sum(
                    (da[(h - lag) % HOURS_PER_DAY] - actual[h]) ** 2 for h in range(HOURS_PER_DAY)
                )
                for lag in range(-MAX_LAG, MAX_LAG + 1)
            }
            rows.append(
                {"winter": winter, "source": source, "lag_hours": min(errors, key=errors.get)}
            )
    return pl.DataFrame(
        rows, schema={"winter": pl.String, "source": pl.String, "lag_hours": pl.Int64}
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
        title="Largest hourly shortfall of the day (GW; closer to zero is better)",
        scale=alt.Scale(zero=False),
    )
    base = alt.Chart(data)
    others = (
        base.transform_filter(alt.datum.group == OTHER_DAYS)
        .mark_point(filled=True, size=40, opacity=0.6, aria=False)
        .encode(x=x, y=y, color=colour, shape=shape)
    )
    events = (
        base.transform_filter(alt.datum.group != OTHER_DAYS)
        .mark_point(filled=True, size=170, stroke="white", strokeWidth=1, aria=False)
        .encode(x=x, y=y, color=colour, shape=shape)
    )
    labels = [
        base.transform_filter(alt.datum.group == name)
        .mark_text(align=align, dx=dx, dy=dy, fontSize=11, aria=False)
        .encode(x=x, y=y, text="group:N", color=alt.value("#222222"))
        for name, align, dx, dy in (
            (MONDAY_NAME, "right", -12, -10),
            ("Tuesday 8 December 2026", "left", 12, 4),
        )
    ]
    return alt.layer(others, events, *labels).properties(width=WIDTH, height=130)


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
        title="Hour of the day (UTC; French local time is one hour later in winter)",
        scale=alt.Scale(domain=[0, 23]),
        axis=alt.Axis(values=[0, 6, 12, 18, 23]),
    )
    y = alt.Y(
        "error_gw:Q",
        title="Settled minus day-ahead (GW)",
        scale=alt.Scale(zero=True),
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
        scale=alt.Scale(domain=[MONDAY_NAME, MEDIAN_DAY], range=[[1, 0], [5, 4]]),
        legend=alt.Legend(
            orient="top",
            direction="horizontal",
            symbolType="stroke",
            symbolStrokeColor="#555555",
            symbolStrokeWidth=2,
            symbolDash=[5, 4],
            symbolDashOffset=0,
        ),
    )
    base = alt.Chart(profile)
    monday = (
        base.transform_filter(alt.datum.series == MONDAY_NAME)
        .mark_line(strokeWidth=2.5, aria=False)
        .encode(x=x, y=y, color=colour, strokeDash=dash, order="hour:Q")
    )
    median = (
        base.transform_filter(alt.datum.series == MEDIAN_DAY)
        .mark_line(strokeWidth=2, aria=False)
        .encode(
            x=x,
            y=y,
            color=colour.legend(None),
            strokeDash=dash.legend(None),
            order="hour:Q",
        )
    )
    zero = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(color="#888888", strokeWidth=1, aria=False)
        .encode(y="y:Q")
    )
    return (
        alt.layer(zero, median, monday)
        .resolve_scale(color="independent", strokeDash="independent")
        .properties(width=WIDTH, height=190)
    )


def _ordinal(number: int) -> str:
    """Return 29 as `29th`."""
    suffix = (
        "th" if 10 <= number % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    )
    return f"{number}{suffix}"


def wrap(*, text: str) -> list[str]:
    """Split text into lines of at most `TEXT_LINE` characters, at spaces."""
    lines: list[str] = []
    current = ""
    for word in text.split():
        if current and len(current) + 1 + len(word) > TEXT_LINE:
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
                wrap(text=title), subtitle=wrap(text=subtitle), fontSize=15, anchor="start"
            )
        )
        .configure_view(stroke=None)
        .configure_axis(labelFontSize=11, titleFontSize=11)
        .configure_legend(labelFontSize=11)
    )


def write_report(
    *,
    path: Path,
    hourly: pl.DataFrame,
    daily: pl.DataFrame,
    ranks: dict[date, dict[str, tuple[int, int, float]]],
    lags: pl.DataFrame,
) -> None:
    """Write the ranks, percentiles, and row counts behind the figure as markdown."""
    lines = [
        "# Wind and solar shortfall on 7 and 8 December 2026 against other winter days",
        "",
        (
            "Shortfall of an hour: settled output minus day-ahead forecast, summed over solar, "
            "onshore wind, and offshore wind, in gigawatts (negative: less arrived than forecast). "
            "An hour counts only if all three sources have both values. A day counts if at least "
            f"{MIN_HOURS_PER_DAY} of its hours count and at least {MIN_DAYTIME_HOURS} of the 8 "
            "hours "
            "from 08:00 to 16:00 UTC count. Winter days are December, January, and February from "
            "December 2023. Winter 2022-23 is excluded because the offshore files hold no usable "
            "data before the summer of 2023."
        ),
        "",
        "## Ranks (1 is the largest shortfall)",
        "",
    ]
    for day, by_metric in ranks.items():
        for column, label in (("worst_gw", "worst hour"), ("daytime_gw", "daytime mean")):
            rank, n_days, percentile = by_metric[column]
            value = daily.filter(pl.col("date") == day)[column].item()
            lines.append(
                f"- {EVENT_DAYS[day]}, {label}: {value:.2f} GW, rank {rank} of {n_days} winter "
                f"days; {percentile:.1f}% of the other days had a smaller shortfall."
            )
    lines += [
        "",
        "## Rows per winter",
        "",
        "| Winter | Hours | Hours dropped | Days kept |",
        "|---|---|---|---|",
    ]
    counts = (
        hourly.group_by("winter")
        .agg(pl.len().alias("hours"), (~pl.col("valid")).sum().alias("dropped"))
        .join(daily.group_by("winter").agg(pl.len().alias("days")), on="winter", how="left")
        .sort("winter")
    )
    for row in counts.iter_rows(named=True):
        lines.append(
            f"| {row['winter']} | {row['hours']} | {row['dropped']} | {row['days'] or 0} |"
        )
    lines += [
        "",
        (
            "Hours in the table are those present in the three files (hourly steps, UTC). Hours "
            "dropped are those where any of the six values is missing. Days with too few valid "
            "hours, such as the last days of the 2026 files whose settled output is not yet "
            "published, are not ranked."
        ),
        "",
    ]
    lines += [
        "## Timing check: lag of the day-ahead profile against the settled profile",
        "",
        (
            "Hours by which the mean day-ahead profile must move later to match the mean settled "
            "profile best. Expected 0; a non-zero solar lag flags a shifted forecast window. Wind "
            "profiles are flat, so their lags are weak evidence."
        ),
        "",
        "| Winter | Solar | Onshore wind | Offshore wind |",
        "|---|---|---|---|",
    ]
    wide = lags.pivot(on="source", index="winter", values="lag_hours").sort("winter")
    for row in wide.iter_rows(named=True):
        lines.append(
            f"| {row['winter']} | " + " | ".join(str(row.get(s, "n/a")) for s in SOURCES) + " |"
        )
    lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    """Build the table, the report, and the figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="The study's data folder.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    hourly = winter_hours(entsoe_dir=args.data_dir / "inputs" / "entsoe")
    daily = daily_table(hourly=hourly)
    missing = [day for day in EVENT_DAYS if day not in set(daily["date"].to_list())]
    if missing:
        raise ValueError(f"Event days without enough valid hours: {missing}")
    ranks = {
        day: {c: rank_of(daily=daily, day=day, column=c) for c in ("worst_gw", "daytime_gw")}
        for day in EVENT_DAYS
    }
    lags = profile_lags(hourly=hourly)
    print(lags)
    daily.write_csv(args.output_dir / "table_wind_solar_winters.csv")
    write_report(
        path=args.output_dir / "report_wind_solar_winters.md",
        hourly=hourly,
        daily=daily,
        ranks=ranks,
        lags=lags,
    )

    monday_rank, n_days, _ = ranks[MONDAY]["worst_gw"]
    chart = figure(
        daily=daily,
        profile=hourly_profile(hourly=hourly),
        title=(
            f"Monday 7 December 2026 had the {_ordinal(monday_rank)}-largest wind-and-solar "
            f"shortfall of the {n_days} winter days"
        ),
        subtitle=(
            "Top panel: for each winter day since December 2023, the hour in which settled "
            "output of solar, onshore wind, and offshore wind fell furthest below RTE's "
            "day-ahead forecast (GW, three sources added). Bottom panel: each source's "
            "shortfall by hour on Monday 7 December, against the median of the other winter days. "
            "Source: ENTSO-E Transparency Platform."
        ),
    )
    svg = args.output_dir / "wind_solar_winters.svg"
    chart.save(str(svg))
    chart.save(str(args.output_dir / "wind_solar_winters.png"), scale_factor=2)


if __name__ == "__main__":
    main()
