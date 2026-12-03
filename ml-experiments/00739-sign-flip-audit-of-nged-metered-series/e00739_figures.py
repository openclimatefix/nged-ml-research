"""Experiment 739: draw the write-up's figures from the audit's tables and the raw power table.

Substations are named. NGED's metered generators appear only under their anonymised labels, with
power divided by each generator's own 99th percentile of absolute value, and with time counted from
the generator's first reading or from a flagged day, never on calendar dates. Every mark is drawn
with `aria=False`, so the SVG carries no per-point dates or values.
"""

import datetime as dt
from pathlib import Path
from typing import Final

import altair as alt
import polars as pl
from e00739_audit import (
    GENERATORS_WITH_DATA,
    KNOWN_FLIP_INSTANT,
    METADATA_PATH,
    MVA_PRIMARIES,
    MVA_SERIES,
    MW_SERIES,
    SUBSTATIONS_MW,
    add_references,
    col,
    first_full_day,
    load_wide,
)
from e00739_report import read
from plotting.ocf_theme import BRAND_ORANGE, DATA_BLUE, DATA_BLUE_LIGHT, GREY_2, GREY_3
from studies.charts import CONTENT_WIDTH_PX
from studies.sources import PROJECT_ROOT

FIGURE_DIR: Final[Path] = (
    PROJECT_ROOT / "docs" / "ml-experiments" / "00739-sign-flip-audit-of-nged-metered-series"
)
FIRST_DAYS: Final[int] = 14
EVENT_HALF_WIDTH_DAYS: Final[int] = 10
CUT_OVER_FROM: Final[dt.datetime] = dt.datetime(2026, 11, 18, tzinfo=dt.UTC)
FOUND_TARGET: Final[int] = 6


def _labels() -> dict[int, str]:
    """Return the printable name of every series: a short substation name or a generator label."""
    generator_labels = dict(read("generator_labels").iter_rows())
    metadata = pl.read_parquet(METADATA_PATH).select("time_series_id", "time_series_name")
    names: dict[int, str] = {}
    for series, full_name in metadata.iter_rows():
        if series in generator_labels:
            names[series] = generator_labels[series]
        else:
            short = (
                full_name.replace(" S STN", "").replace(" 33 11kV", "").replace(" 33kV", "")
            ).title()
            names[series] = f"{series} {short}".replace("132Kv", "132kV")
    return names


def display_order(*, series: tuple[int, ...], names: dict[int, str]) -> list[str]:
    """Order series for a chart: substations as given, then generators by label number.

    Sorting the generators by label keeps the code's order of series ids out of the published
    charts, so the chart cannot be used to match a label to a series id.

    Args:
        series: The series to show.
        names: The printable names.

    Returns:
        The printable names in display order.
    """
    substations = [names[s] for s in series if s not in GENERATORS_WITH_DATA]
    generators = sorted(
        (names[s] for s in series if s in GENERATORS_WITH_DATA), key=lambda label: int(label[1:])
    )
    return substations + generators


def _save(*, chart: alt.TopLevelMixin, name: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    chart.save(str(FIGURE_DIR / f"{name}.svg"))


def cut_over_figure(*, frame: pl.DataFrame, names: dict[int, str]) -> alt.VConcatChart:
    """Draw the four MW bulk and grid supply points from 2026-11-18 to the last stamp.

    Args:
        frame: The wide frame.
        names: The printable names.

    Returns:
        The chart.
    """
    order = [28, 2, 27, 1]
    long = (
        frame.filter(pl.col("time") >= CUT_OVER_FROM)
        .select("time", *(col(s) for s in order))
        .unpivot(index="time", variable_name="column", value_name="mw")
        .with_columns(series=pl.col("column").replace_strict({col(s): names[s] for s in order}))
    )
    rule = (
        alt.Chart(pl.DataFrame({"time": [KNOWN_FLIP_INSTANT]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(color=BRAND_ORANGE, strokeDash=[4, 3], aria=False)
        .encode(x="time:T")
    )
    panels = []
    for series in order:
        line = (
            alt.Chart(long.filter(pl.col("series") == names[series]))  # ty: ignore[unresolved-attribute]
            .mark_line(color=DATA_BLUE, strokeWidth=1, aria=False)
            .encode(
                x=alt.X("time:T", title=None, axis=alt.Axis(format="%d %b")),
                y=alt.Y("mw:Q", title="MW"),
            )
        )
        zero = (
            alt.Chart(pl.DataFrame({"mw": [0.0]}))  # ty: ignore[unresolved-attribute]
            .mark_rule(color=GREY_3, aria=False)
            .encode(y="mw:Q")
        )
        panels.append(
            alt.layer(zero, line, rule).properties(
                width=CONTENT_WIDTH_PX - 80, height=90, title=names[series]
            )
        )
    return alt.vconcat(*panels).properties(
        title=alt.TitleParams(
            text="Only series 28 changes sign at NGED's cut-over (dashed, 2026-11-25 08:30 UTC)",
            subtitle=[
                "Stored power, MW, half-hourly. Positive means power flowing towards end-users.",
                "Series 27 also swings through zero, but smoothly, with no step at the cut-over.",
            ],
            anchor="start",
        )
    )


def _month_grid_rows(*, monthly: pl.DataFrame, names: dict[int, str]) -> pl.DataFrame:
    """Sum the votes per series and month, and label each cell."""
    net = (
        monthly.group_by("series_id", "month")
        .agg(net=pl.col("vote").sum(), voted=(pl.col("vote") != 0).any())
        .with_columns(
            cell=pl.when(~pl.col("voted"))
            .then(pl.lit("no test voted"))
            .when(pl.col("net") > 0)
            .then(pl.lit("expected sign"))
            .when(pl.col("net") < 0)
            .then(pl.lit("wrong sign"))
            .otherwise(pl.lit("tests disagree")),
            name=pl.col("series_id").replace_strict(names, return_dtype=pl.String),
        )
    )
    first = monthly.group_by("series_id").agg(first=pl.col("month").min())
    return net.join(first, on="series_id").with_columns(
        months_since_start=(
            (pl.col("month").dt.year() - pl.col("first").dt.year()) * 12
            + pl.col("month").dt.month()
            - pl.col("first").dt.month()
            + 1
        )
    )


def monthly_grid_figure(*, monthly: pl.DataFrame, names: dict[int, str]) -> alt.VConcatChart:
    """Draw the series-by-month grid of the summed votes of the reference tests.

    Args:
        monthly: The `monthly_tests` table.
        names: The printable names.

    Returns:
        The chart.
    """
    rows = _month_grid_rows(monthly=monthly, names=names)
    colour = alt.Color(
        "cell:N",
        title=None,
        scale=alt.Scale(
            domain=["expected sign", "wrong sign", "tests disagree", "no test voted"],
            range=[DATA_BLUE, BRAND_ORANGE, GREY_3, GREY_2],
        ),
        legend=alt.Legend(orient="top", direction="horizontal"),
    )
    substation_order = [names[s] for s in SUBSTATIONS_MW]
    substations = (
        alt.Chart(rows.filter(pl.col("series_id").is_in(list(SUBSTATIONS_MW))))  # ty: ignore[unresolved-attribute]
        .mark_rect(aria=False)
        .encode(
            x=alt.X("yearmonth(month):T", title=None, axis=alt.Axis(format="%Y")),
            y=alt.Y("name:N", title=None, sort=substation_order),
            color=colour,
        )
        .properties(width=CONTENT_WIDTH_PX - 200, height=15 * len(substation_order))
        .properties(title="Substations metered in MW, by calendar month")
    )
    generator_rows = rows.filter(pl.col("series_id").is_in(list(GENERATORS_WITH_DATA)))
    generator_order = sorted(generator_rows["name"].unique().to_list(), key=lambda s: int(s[1:]))
    generators = (
        alt.Chart(generator_rows)  # ty: ignore[unresolved-attribute]
        .mark_rect(aria=False)
        .encode(
            x=alt.X(
                "months_since_start:O",
                title="Months since the first reading",
                axis=alt.Axis(values=[1, 12, 24, 36, 48, 60, 72, 84]),
            ),
            y=alt.Y("name:N", title=None, sort=generator_order),
            color=colour,
        )
        .properties(width=CONTENT_WIDTH_PX - 200, height=15 * len(generator_order))
        .properties(title="Generators metered in MW (anonymised), by month since the first reading")
    )
    return alt.vconcat(substations, generators).properties(
        title=alt.TitleParams(
            text="The reference tests give series 28 the wrong sign in every month a test voted",
            subtitle=[
                (
                    "Each cell sums the votes of the tests that fix the sign from other data "
                    "(a test "
                    "votes only when clear of zero)."
                ),
                (
                    "Blank: no reading, or fewer than 10 days. Series 28 is wrong to its last "
                    "full month "
                    "before the cut-over."
                ),
            ],
            anchor="start",
        )
    )


def power_check_figure(*, injections: pl.DataFrame, names: dict[int, str]) -> alt.LayerChart:
    """Draw, per MW series, how many of the eight injected flips were flagged and found.

    Args:
        injections: The `injections` table.
        names: The printable names.

    Returns:
        The chart.
    """
    per_series = (
        injections.group_by("series_id")
        .agg(flagged=pl.col("flagged").sum(), found=pl.col("found").sum())
        .with_columns(name=pl.col("series_id").replace_strict(names, return_dtype=pl.String))
        .unpivot(index=["series_id", "name"], variable_name="stage", value_name="count")
        .with_columns(
            stage=pl.col("stage").replace_strict(
                {"flagged": "flagged by the step detector", "found": "flagged and confirmed"}
            )
        )
    )
    order = display_order(series=MW_SERIES, names=names)
    dots = (
        alt.Chart(per_series)  # ty: ignore[unresolved-attribute]
        .mark_point(filled=True, size=70, aria=False)
        .encode(
            x=alt.X(
                "count:Q",
                title="Injected flips, of 8 per series",
                scale=alt.Scale(domain=[0, 8]),
                axis=alt.Axis(values=list(range(9)), format="d"),
            ),
            y=alt.Y("name:N", title=None, sort=order),
            color=alt.Color(
                "stage:N",
                title=None,
                scale=alt.Scale(
                    domain=["flagged by the step detector", "flagged and confirmed"],
                    range=[DATA_BLUE_LIGHT, DATA_BLUE],
                ),
                legend=alt.Legend(orient="top", direction="horizontal", labelLimit=300),
            ),
            shape=alt.Shape(
                "stage:N",
                scale=alt.Scale(
                    domain=["flagged by the step detector", "flagged and confirmed"],
                    range=["circle", "diamond"],
                ),
                legend=None,
            ),
        )
    )
    target = (
        alt.Chart(pl.DataFrame({"count": [FOUND_TARGET]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(color=GREY_3, strokeDash=[4, 3], aria=False)
        .encode(x="count:Q")
    )
    return alt.layer(target, dots).properties(  # ty: ignore[invalid-return-type]
        width=CONTENT_WIDTH_PX - 200,
        height=16 * len(order),
        title=alt.TitleParams(
            text="The whole rule finds most injected flips at substations and solar farms",
            subtitle=[
                "Each series was copied 8 times with every reading before one instant negated.",
                (
                    "Dashed line: the 6 of 8 the plan predicted at each substation and solar farm. "
                    "More is better."
                ),
            ],
            anchor="start",
        ),
    )


def first_days_figure(*, frame: pl.DataFrame, names: dict[int, str]) -> alt.FacetChart:
    """Draw the first 14 days of every series, divided by its own 99th percentile.

    Args:
        frame: The wide frame.
        names: The printable names.

    Returns:
        The chart.
    """
    parts = []
    for series in (*MW_SERIES, *MVA_SERIES):
        values = frame.select("time", x=pl.col(col(series))).filter(pl.col("x").is_not_null())
        first = first_full_day(frame=frame, series_id=series)
        scale = float(values["x"].abs().quantile(0.99) or 1.0)  # ty: ignore[invalid-argument-type]
        window = values.filter(
            pl.col("time").is_between(first, first + dt.timedelta(days=FIRST_DAYS), closed="left")
        )
        hourly = window.group_by_dynamic("time", every="1h").agg(pl.col("x").mean())
        parts.append(
            hourly.select(
                days=((pl.col("time") - first).dt.total_minutes() / (24 * 60)).round(2),
                share=(pl.col("x") / (scale if scale > 0 else 1.0)).round(2),
                name=pl.lit(names[series]),
            )
        )
    long = pl.concat(parts)
    order = display_order(series=(*MW_SERIES, *MVA_SERIES), names=names)
    line = (
        alt.Chart()  # ty: ignore[unresolved-attribute]
        .mark_line(color=DATA_BLUE, strokeWidth=0.8, aria=False)
        .encode(
            x=alt.X(
                "days:Q", title="Days since the first reading", axis=alt.Axis(values=[0, 7, 14])
            ),
            y=alt.Y(
                "share:Q",
                title="Share",
                scale=alt.Scale(domain=[-1.2, 1.2], clamp=True),
            ),
        )
    )
    return (
        alt.layer(line)
        .properties(width=130, height=60)
        .facet(facet=alt.Facet("name:N", title=None, sort=order), columns=4, data=long)
        .properties(
            title=alt.TitleParams(
                text="The first 14 days of every series show no reversal within them",
                subtitle=[
                    (
                        "Hourly mean power over each series' own 99th percentile of absolute value,"
                        " clamped "
                        "to ±1.2. Substations first, then generators in label order."
                    ),
                    "Day 0: first day with 40 or more readings. Series 28 is negative throughout.",
                ],
                anchor="start",
            )
        )
    )


def generator_event_figure(
    *, frame: pl.DataFrame, events: pl.DataFrame, names: dict[int, str]
) -> alt.LayerChart:
    """Draw the one confirmed event outside series 28, around its flagged day, anonymised.

    Args:
        frame: The wide frame.
        events: The `step_events` table.
        names: The printable names.

    Returns:
        The chart.
    """
    event = events.filter((pl.col("outcome") == "confirmed") & (pl.col("series_id") != 28)).row(
        0, named=True
    )
    series = event["series_id"]
    peak: dt.datetime = event["peak_day"]
    values = frame.select("time", x=pl.col(col(series)))
    scale = float(values["x"].abs().quantile(0.99))  # ty: ignore[invalid-argument-type]
    half = dt.timedelta(days=EVENT_HALF_WIDTH_DAYS)
    window = values.filter(pl.col("time").is_between(peak - half, peak + half)).select(
        days=(pl.col("time") - peak).dt.total_minutes() / (24 * 60),
        share=pl.col("x") / scale,
    )
    line = (
        alt.Chart(window)  # ty: ignore[unresolved-attribute]
        .mark_line(color=DATA_BLUE, strokeWidth=1, aria=False)
        .encode(
            x=alt.X(
                "days:Q",
                title="Days from the flagged day",
                axis=alt.Axis(values=list(range(-10, 11, 2))),
            ),
            y=alt.Y("share:Q", title="Power, share of own 99th percentile"),
        )
    )
    zero = (
        alt.Chart(pl.DataFrame({"share": [0.0]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(color=GREY_3, aria=False)
        .encode(y="share:Q")
    )
    flagged = (
        alt.Chart(pl.DataFrame({"days": [0.0]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(color=BRAND_ORANGE, strokeDash=[4, 3], aria=False)
        .encode(x="days:Q")
    )
    return alt.layer(zero, line, flagged).properties(  # ty: ignore[invalid-return-type]
        width=CONTENT_WIDTH_PX - 80,
        height=160,
        title=alt.TitleParams(
            text=f"Generator {names[series]}: the flagged 'flip' is the generator starting a run",
            subtitle=[
                (
                    "A small import while idle, then several days of export near full output, then "
                    "idle again."
                ),
                (
                    "A reversed meter would mirror the readings; here the idle import is far "
                    "smaller than the export."
                ),
            ],
            anchor="start",
        ),
    )


def mva_figure(*, shifts: pl.DataFrame, names: dict[int, str]) -> alt.VConcatChart:
    """Draw each MVA Primary's 28-day ratio to the other MVA Primaries, with persistent shifts.

    Args:
        shifts: The `mva_shifts` table.
        names: The printable names.

    Returns:
        The chart.
    """
    panels = []
    for series in MVA_PRIMARIES:
        own = shifts.filter(pl.col("series_id") == series)
        line = (
            alt.Chart(own)  # ty: ignore[unresolved-attribute]
            .mark_line(color=DATA_BLUE, strokeWidth=1, aria=False)
            .encode(
                x=alt.X(
                    "day:T", title=None, axis=alt.Axis(format="%Y", tickCount={"interval": "year"})
                ),
                y=alt.Y("ratio_after:Q", title="Ratio"),
            )
        )
        marks = (
            alt.Chart(own.filter("persistent"))  # ty: ignore[unresolved-attribute]
            .mark_tick(color=BRAND_ORANGE, thickness=1, aria=False)
            .encode(x="day:T", y="ratio_after:Q")
        )
        panels.append(
            alt.layer(line, marks).properties(
                width=CONTENT_WIDTH_PX - 80, height=55, title=names[series]
            )
        )
    return alt.vconcat(*panels, spacing=6).properties(
        title=alt.TitleParams(
            text="The MVA Primaries' level relative to their neighbours moves with the seasons",
            subtitle=[
                "Each series' 28-day sum over the other seven MVA Primaries' 28-day sum.",
                "Orange: days the check flags as a persistent level shift.",
            ],
            anchor="start",
        )
    )


def main() -> None:
    """Draw and save every figure."""
    alt.data_transformers.disable_max_rows()
    names = _labels()
    frame = add_references(wide=load_wide())
    _save(chart=cut_over_figure(frame=frame, names=names), name="cut_over")
    _save(
        chart=monthly_grid_figure(monthly=read("monthly_tests"), names=names), name="monthly_grid"
    )
    _save(chart=power_check_figure(injections=read("injections"), names=names), name="power_check")
    _save(chart=first_days_figure(frame=frame, names=names), name="first_days")
    _save(
        chart=generator_event_figure(frame=frame, events=read("step_events"), names=names),
        name="generator_event",
    )
    _save(chart=mva_figure(shifts=read("mva_shifts"), names=names), name="mva_ratio")


if __name__ == "__main__":
    main()
