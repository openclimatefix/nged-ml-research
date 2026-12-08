"""Experiment 773: draw the three figures of the survey.

Reads the tables under `tables/` in the experiment's data folder (written by `e00773_survey.py`
and `e00773_patterns.py`) and writes `estimate_map.svg`, `estimate_share.svg`, and
`roughness.svg` under the experiment's docs folder. Run with `DATA_PATH_INTERNAL` set, then run
every SVG through `npx svgo@4 --multipass --precision=1 --final-newline`.
"""

from datetime import timedelta
from pathlib import Path
from typing import Final

import altair as alt
import e00773_survey as survey
import plotting.ocf_theme as ocf
import polars as pl
from studies.charts import CONTENT_WIDTH_PX

DOCS: Final = (
    Path(__file__).resolve().parents[2] / "docs/ml-experiments/00773-gsp-elexon-estimate-survey"
)
GROUP_NAMES: Final = {
    "_A": "Eastern",
    "_B": "East Midlands",
    "_C": "London",
    "_D": "North Wales, Merseyside, Cheshire",
    "_E": "West Midlands",
    "_F": "North East",
    "_G": "North West",
    "_H": "Southern",
    "_J": "South Eastern",
    "_K": "South Wales",
    "_L": "South Western",
    "_M": "Yorkshire",
    "_N": "South Scotland",
    "_P": "North Scotland",
}
"""Elexon's GSP group ids with the region that BSC documents name for each."""
LABEL_PX: Final = 150
PLOT_PX: Final = CONTENT_WIDTH_PX - LABEL_PX - 10
ROW_PX: Final = 1.8
TEXT_CHARACTERS: Final = 112
LO: Final = 0.1
HI: Final = 40.0
"""Axis limits of the roughness scatter, in MW."""


def title(*, text: str, subtitle: str) -> alt.Title:
    """Return a title and subtitle wrapped to the plot area's width."""
    import textwrap

    return alt.Title(
        textwrap.wrap(text, TEXT_CHARACTERS),
        subtitle=textwrap.wrap(subtitle, TEXT_CHARACTERS),
        anchor="start",
        fontSize=12,
        subtitleFontSize=11,
    )


def estimate_map() -> alt.TopLevelMixin:
    """Return Figure 1: one row per id, weeks along x, colour the share of half-hours estimated."""
    weekly = pl.read_parquet(survey.TABLES / "weekly.parquet")
    order = (
        weekly.group_by("gsp", "group")
        .agg(total=pl.col("share").mean())
        .sort("group", "total", "gsp", descending=[False, True, False])
        .with_row_index("row")
    )
    cells = (
        weekly.filter(pl.col("share") > 0)
        .join(order, on=["gsp", "group"])
        .with_columns(week_end=pl.col("week") + timedelta(days=7), row_end=pl.col("row") + 1)
    )
    n_rows = order.height
    x = alt.X(
        "week:T",
        scale=alt.Scale(type="utc", domain=[survey.WINDOW_START, survey.WINDOW_END]),
        axis=alt.Axis(
            title="Week (UTC; the first day of each week is a Monday)",
            format="%Y",
            tickCount="year",
        ),
    )
    y_scale = alt.Scale(domain=[n_rows, 0])
    marks = (
        alt.Chart(cells)  # ty: ignore[missing-attribute]
        .mark_rect(aria=False)
        .encode(
            x=x,
            x2="week_end:T",
            y=alt.Y("row:Q", scale=y_scale, axis=None),
            y2="row_end:Q",
            color=alt.Color(
                "share:Q",
                scale=alt.Scale(
                    domain=[0, 1], range=[ocf.BRAND_ORANGE_LIGHT, ocf.BRAND_ORANGE], type="sqrt"
                ),
                legend=alt.Legend(
                    title="Share of week estimated",
                    orient="top",
                    direction="horizontal",
                    gradientLength=250,
                    values=[0.01, 0.1, 0.25, 0.5, 1],
                    format=".0%",
                ),
            ),
        )
        .properties(width=PLOT_PX, height=n_rows * ROW_PX)
    )
    spans = (
        order.group_by("group")
        .agg(first=pl.col("row").min(), last=pl.col("row").max() + 1)
        .with_columns(
            label=pl.col("group").replace(GROUP_NAMES)
            + pl.lit(" (")
            + (pl.col("last") - pl.col("first")).cast(pl.String)
            + pl.lit(")"),
            mid=(pl.col("first") + pl.col("last")) / 2,
        )
        .sort("first")
    )
    labels = (
        alt.Chart(spans)  # ty: ignore[missing-attribute]
        .mark_text(align="right", baseline="middle", fontSize=9, color=ocf.TEXT, aria=False)
        .encode(y=alt.Y("mid:Q", scale=y_scale, axis=None), text="label:N", x=alt.value(-4))
    )
    bands = (
        alt.Chart(spans.filter(pl.col("first") > 0))  # ty: ignore[missing-attribute]
        .mark_rule(color=ocf.GREY_2, strokeWidth=0.6, aria=False)
        .encode(y=alt.Y("first:Q", scale=y_scale, axis=None))
    )
    return (
        (marks + bands + labels)
        .properties(
            title=title(
                text=(
                    "Elexon's estimate flag is spread unevenly: a few ids are estimated for "
                    "months, most hardly ever"
                ),
                subtitle=(
                    "One row per Elexon GSP id, 2021-12-02 to 2026-12-01, in the latest "
                    "settlement run available for each half-hour. Rows are grouped by GSP "
                    "group (name, then number of ids) and ordered within a group by the "
                    "id's mean weekly share, highest first. A blank cell means no estimate "
                    "that week."
                ),
            )
        )
        .configure_view(stroke=None)
    )


def estimate_share() -> alt.VConcatChart:
    """Return Figure 2: the daily share of ids estimated, and the share by year and run."""
    daily = (
        pl.read_parquet(survey.TABLES / "daily.parquet")
        .sort("day")
        .with_columns(
            latest=pl.col("share_ids").rolling_mean(window_size=7, min_samples=4),
            final=pl.col("share_ids_df").rolling_mean(window_size=7, min_samples=4),
        )
        .unpivot(["latest", "final"], index="day", variable_name="series", value_name="share")
        .drop_nulls("share")
        .with_columns(
            series=pl.col("series").replace(
                {"latest": "Latest run available", "final": "Final run (DF) only"}
            )
        )
    )
    colours = alt.Scale(
        domain=["Latest run available", "Final run (DF) only"],
        range=[ocf.BRAND_ORANGE, ocf.DATA_BLUE],
    )
    line = (
        alt.Chart(daily)  # ty: ignore[missing-attribute]
        .mark_line(strokeWidth=1.5, aria=False)
        .encode(
            x=alt.X(
                "day:T",
                scale=alt.Scale(type="utc", domain=[survey.WINDOW_START, survey.WINDOW_END]),
                axis=alt.Axis(title="Day (UTC)", format="%Y", tickCount="year"),
            ),
            y=alt.Y(
                "share:Q",
                axis=alt.Axis(title="Share of id half-hours estimated (7-day mean)", format=".0%"),
            ),
            color=alt.Color("series:N", scale=colours, legend=alt.Legend(title=None, orient="top")),
        )
        .properties(width=PLOT_PX + LABEL_PX, height=150)
    )
    years = (
        pl.read_csv(survey.TABLES / "by_year.csv")
        .select("year", "share_first", "share_latest")
        .unpivot(index="year", variable_name="series", value_name="share")
        .with_columns(
            series=pl.col("series").replace(
                {"share_first": "First run (II)", "share_latest": "Latest run available"}
            ),
            year=pl.col("year").cast(pl.String),
        )
    )
    bars = (
        alt.Chart(years)  # ty: ignore[missing-attribute]
        .mark_bar(aria=False)
        .encode(
            x=alt.X(
                "year:N",
                axis=alt.Axis(
                    title="Calendar year (2021 is December only; 2026 ends on 1 December)",
                    labelAngle=0,
                ),
            ),
            xOffset="series:N",
            y=alt.Y("share:Q", axis=alt.Axis(title="Share of half-hours estimated", format=".1%")),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(
                    domain=["First run (II)", "Latest run available"],
                    range=[ocf.DATA_SKY, ocf.BRAND_ORANGE],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
        )
        .properties(width=PLOT_PX + LABEL_PX, height=130)
    )
    return (
        alt.vconcat(line, bars, spacing=30)
        .resolve_scale(color="independent")
        .properties(  # ty: ignore[missing-attribute]
            title=title(
                text=(
                    "About 2% of half-hours are estimated; "
                    "the first run flags more than the latest run"
                ),
                subtitle=(
                    "Top: the share of the ids reporting each day that Elexon flags as "
                    "estimated, half-hours pooled. The latest run reflects replacement by "
                    "later runs, so recent weeks, which only early runs cover, look worse. "
                    "Bottom: the share of all id half-hours, by year."
                ),
            )
        )
    )


def roughness() -> alt.LayerChart:
    """Return Figure 3: mean absolute half-hour change, estimated against metered, per id."""
    table = (
        pl.read_csv(survey.TABLES / "roughness.csv")
        .filter(pl.col("median_daily_range") >= 5.0)
        .filter(pl.col("mean_abs_est") > 0, pl.col("mean_abs_met") > 0)
    )
    points = (
        alt.Chart(table)  # ty: ignore[missing-attribute]
        .mark_circle(size=28, color=ocf.BRAND_ORANGE, opacity=0.8)
        .encode(
            x=alt.X(
                "mean_abs_met:Q",
                scale=alt.Scale(type="log", domain=[LO, HI]),
                axis=alt.Axis(title="Mean absolute half-hour change in metered half-hours (MW)"),
            ),
            y=alt.Y(
                "mean_abs_est:Q",
                scale=alt.Scale(type="log", domain=[LO, HI]),
                axis=alt.Axis(title="Same, estimated half-hours (MW)"),
            ),
            tooltip=["gsp:N"],
        )
    )
    diag = (
        alt.Chart(pl.DataFrame({"a": [LO, HI], "b": [LO, HI]}))  # ty: ignore[missing-attribute]
        .mark_line(color="#555555", strokeDash=[4, 3], strokeWidth=1.2, aria=False)
        .encode(
            x=alt.X("a:Q", scale=alt.Scale(type="log", domain=[LO, HI])),
            y=alt.Y("b:Q", scale=alt.Scale(type="log", domain=[LO, HI])),
        )
    )
    return (diag + points).properties(
        width=PLOT_PX + LABEL_PX - 60,
        height=PLOT_PX - 100,
        title=title(
            text=(
                "Estimated half-hours change about as much from one half-hour to the next "
                "as metered ones"
            ),
            subtitle=(
                "One dot per Elexon GSP id with a median daily range of at least 5 MW, "
                "in the weeks where the id has at least 48 changes of each kind. Dots "
                "below the dashed line (equal roughness) mean estimates are smoother "
                "than meter readings."
            ),
        ),
    )


def main() -> None:
    """Write the three figures."""
    DOCS.mkdir(parents=True, exist_ok=True)
    estimate_map().save(DOCS / "estimate_map.svg")
    estimate_share().save(DOCS / "estimate_share.svg")
    roughness().save(DOCS / "roughness.svg")


if __name__ == "__main__":
    main()
