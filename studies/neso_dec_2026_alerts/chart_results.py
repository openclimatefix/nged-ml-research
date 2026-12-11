"""Draw the nine figures of the NESO December 2026 supply-alerts study from its saved tables.

The text of every figure is in `figure_text.md`; the constants and functions below repeat it, with
each number read from `results/*.parquet`. No number is typed here. Every claim in a finding title
is tested against the tables, and a title falls back to a descriptive one when its claim fails.

Besides the tables `analyse.py` already wrote (`notices`, `part_b_ranks`, `part_c_error_ranks`,
`part_c_outturn_level_ranks`, `part_d_steps`, `part_e`, `day_long`, `notice_day_temperature`), the
script reads these tables, which `analyse.py` writes for it:

- `timeline_hourly`: `start_time`, `wind_outturn_mw`, `windfor_mw`.
- `timeline_demand_halfhourly`: `start_time`, `indo_mw`, `ndf_mw`.
- `ndf_issue_coverage`: `scope`, `day`, `publish_time`, `n_half_hours`.
- `vintage_changes`: `day`, `metric`, `change_mw`, for the notice days and the comparison days.
- `band_day_temperature`: `day`, `temperature_c`, `is_nearest_40_to_dec7`,
  `is_nearest_40_to_dec8`.

Run, with the study's environment variables set:

```bash
uv run python studies/neso_dec_2026_alerts/chart_results.py \
    --output-dir "$DATA_PATH_INTERNAL/studies/neso_dec_2026_alerts/figures" \
    --docs-dir docs/studies/assets/neso-supply-alerts-dec-2026
```
"""

import argparse
import shutil
import subprocess
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, Literal, NamedTuple

import altair as alt
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from studies.charts import CONTENT_WIDTH_PX, wrapped
from studies.sources import STUDIES_DATA_DIR

RESULTS_DIR: Final[Path] = STUDIES_DATA_DIR / "neso_dec_2026_alerts" / "results"
SVGO: Final[tuple[str, ...]] = (
    "npx",
    "svgo@4",
    "--multipass",
    "--precision=1",
    "--final-newline",
)

DEC7: Final[date] = date(2026, 12, 7)
DEC8: Final[date] = date(2026, 12, 8)
NOVEMBER_DAYS: Final[tuple[date, ...]] = (
    date(2026, 11, 9),
    date(2026, 11, 24),
    date(2026, 11, 25),
    date(2026, 11, 26),
    date(2026, 11, 27),
)
HALF_HOURS_PER_DAY: Final[int] = 48
MORNING_WINDOW: Final[str] = "07:00-12:00"
MORNING_NOTICES: Final[dict[date, str]] = {DEC7: "N14", DEC8: "N16"}
"""The first notice for each morning, which Figure 4 reads at its cutoff."""
REISSUED_MORNING_NOTICES: Final[dict[date, str]] = {DEC7: "N15", DEC8: "N18"}
"""The re-issued notice for each morning, which Part C ranks the outturn against."""
FIRST_ISSUE_NOTICES: Final[tuple[str, ...]] = ("N14", "N16", "N17")
EVENING_NOTICES: Final[tuple[str, ...]] = ("N17", "N19", "N20")
DECEMBER_NOTICES: Final[tuple[str, ...]] = ("N14", "N15", "N16", "N17", "N18", "N19", "N20")

LOWEST_QUARTER_PERCENT: Final[float] = 25.0
SIGNIFICANT_RANK_PERCENT: Final[float] = 10.0
"""A dot below this share of the comparison days counts as low in a Figure 5 title."""
MIDDLE_LOW_PERCENT: Final[float] = 10.0
MIDDLE_HIGH_PERCENT: Final[float] = 90.0
NEAREST_DAYS: Final[int] = 40
MIN_SHORTFALL_TITLE_MW: Final[float] = 1000.0
"""Figure 1's title says wind came in more than this far below its forecast."""

# Colours: the OCF main data colours only. Orange and blue mean 7 and 8 December in every figure
# except Figure 1, whose forecast and outturn lines are green and purple.
COLOUR_DEC7: Final[str] = ocf.BRAND_ORANGE
COLOUR_DEC8: Final[str] = ocf.DATA_BLUE
COLOUR_NOVEMBER: Final[str] = "#6B6B6B"
COLOUR_FORECAST: Final[str] = ocf.DATA_GREEN
COLOUR_OUTTURN: Final[str] = ocf.DATA_PURPLE
COLOUR_COMPARISON: Final[str] = "#A8A8A8"
COLOUR_BAND: Final[str] = "#CFCFCF"
COLOUR_TEXT: Final[str] = ocf.TEXT
BAND_OPACITY: Final[float] = 0.5
NOTICE_BAND_OPACITY: Final[float] = 0.3
COMPARISON_DOT_SIZE: Final[int] = 28
SUBJECT_DOT_SIZE: Final[int] = 150
DASH: Final[tuple[int, int]] = (5, 4)

WIDTH: Final[int] = CONTENT_WIDTH_PX - 150
TITLE_LINE: Final[int] = 90
SUBTITLE_LINE: Final[int] = 118
TITLE_PX: Final[int] = 14
SUBTITLE_PX: Final[int] = 11
KEY_ROW_PX: Final[int] = 20
KEY_CHARACTER_PX: Final[float] = 6.0
STRIP_ROW_PX: Final[int] = 66
JITTER_HEIGHT: Final[float] = 0.55
GLYPH_WIDTH_PX: Final[int] = 36

KeyKind = Literal["dot", "ring", "bigdot", "line", "dashed", "band", "capbar"]


class Entry(NamedTuple):
    """One legend entry: a glyph of the mark, and the words that explain it."""

    kind: KeyKind
    colour: str
    label: str
    outline: str | None = None


class Figure(NamedTuple):
    """One finished figure and its text."""

    name: str
    chart: alt.TopLevelMixin
    title: str
    subtitle: str


class Subject(NamedTuple):
    """A notice day drawn as a large dot against its own set of comparison days."""

    label: str
    colour: str
    value: float
    comparison: Sequence[float]
    note: str


# ---------------------------------------------------------------------------------------------
# Reading the tables.
# ---------------------------------------------------------------------------------------------


def read(*, name: str, results_dir: Path) -> pl.DataFrame:
    """Read one saved table."""
    return pl.read_parquet(results_dir / f"{name}.parquet")


def number(*, value: float) -> str:
    """Format a magnitude with a thousands separator."""
    return f"{abs(value):,.0f}"


def rank_row(*, ranks: pl.DataFrame, subject: str, metric: str, window: str | None) -> dict:
    """Return the one row of a rank table for a subject, a metric, and optionally a window."""
    rows = ranks.filter((pl.col("subject") == subject) & (pl.col("metric") == metric))
    if window is not None:
        rows = rows.filter(pl.col("window") == window)
    if rows.height != 1:
        message = f"Expected one row for {subject} {metric} {window}, found {rows.height}."
        raise ValueError(message)
    return rows.row(0, named=True)


def nearest_sets(*, temperature: pl.DataFrame) -> dict[date, set[date]]:
    """Return, for 7 and 8 December, the set of comparison days nearest in temperature."""
    return {
        DEC7: set(temperature.filter(pl.col("is_nearest_40_to_dec7"))["day"].to_list()),
        DEC8: set(temperature.filter(pl.col("is_nearest_40_to_dec8"))["day"].to_list()),
    }


def nearest_with_values(
    *,
    frame: pl.DataFrame,
    temperature: pl.DataFrame,
    metric: str,
    window: str,
    temperature_column: str,
    subject_temperature: float,
) -> list[float]:
    """Return the values on the 40 comparison days nearest in temperature that have the metric."""
    return (
        frame.filter((pl.col("metric") == metric) & (pl.col("window") == window))
        .drop_nulls("value")
        .join(temperature.select("day", temperature_column), left_on="key", right_on="day")
        .drop_nulls(temperature_column)
        .with_columns(gap=(pl.col(temperature_column) - subject_temperature).abs())
        .sort("gap")
        .head(NEAREST_DAYS)["value"]
        .to_list()
    )


def band_values(*, frame: pl.DataFrame, metric: str, window: str, days: set[date]) -> list[float]:
    """Return a metric's values on the given comparison days, from `day_long`."""
    return (
        frame.filter(
            (pl.col("metric") == metric) & (pl.col("window") == window) & pl.col("key").is_in(days)
        )
        .drop_nulls("value")["value"]
        .to_list()
    )


# ---------------------------------------------------------------------------------------------
# Text, keys, and assembly.
# ---------------------------------------------------------------------------------------------


def claim_or(*, holds: bool, finding: str, descriptive: str) -> str:
    """Return the finding title where the tables support it, otherwise the descriptive title."""
    return finding if holds else descriptive


def title_params(*, title: str, subtitle: str) -> alt.TitleParams:
    """Wrap a title and a subtitle to the plot's width."""
    return alt.TitleParams(
        wrapped(text=title, width=TITLE_LINE),
        subtitle=wrapped(text=subtitle, width=SUBTITLE_LINE),
        anchor="start",
        fontSize=TITLE_PX,
        subtitleFontSize=SUBTITLE_PX,
        subtitleColor="#444444",
    )


def key(*, entries: Sequence[Entry]) -> alt.LayerChart:
    """Draw a legend as a short chart whose glyphs repeat the marks they explain."""
    height = KEY_ROW_PX * len(entries)
    longest = max(len(entry.label) for entry in entries)
    width = GLYPH_WIDTH_PX + int(longest * KEY_CHARACTER_PX)
    layers: list[alt.Chart] = []
    scale_x = alt.Scale(domain=[0, width])
    scale_y = alt.Scale(domain=[len(entries), 0])
    for row, entry in enumerate(entries):
        centre = row + 0.5
        mid = GLYPH_WIDTH_PX / 2 - 4
        frame = pl.DataFrame(
            {"x": [mid], "x0": [2.0], "x1": [GLYPH_WIDTH_PX - 10.0], "y": [centre]}
        )
        encode_point = {
            "x": alt.X("x:Q", scale=scale_x, axis=None),
            "y": alt.Y("y:Q", scale=scale_y, axis=None),
        }
        if entry.kind in {"dot", "ring", "bigdot"}:
            size = COMPARISON_DOT_SIZE if entry.kind == "dot" else SUBJECT_DOT_SIZE
            layers.append(
                alt.Chart(frame)
                .mark_point(
                    filled=entry.outline is None or entry.kind != "ring",
                    shape="circle",
                    size=size,
                    color=entry.colour,
                    stroke=entry.outline,
                    strokeWidth=2 if entry.outline else 0,
                    opacity=1.0,
                )
                .encode(**encode_point)  # ty: ignore[missing-attribute]
            )
        elif entry.kind in {"line", "dashed"}:
            layers.append(
                alt.Chart(frame)
                .mark_rule(
                    color=entry.colour,
                    strokeWidth=2,
                    strokeDash=list(DASH) if entry.kind == "dashed" else [1, 0],
                )
                .encode(  # ty: ignore[missing-attribute]
                    x=alt.X("x0:Q", scale=scale_x, axis=None),
                    x2="x1:Q",
                    y=alt.Y("y:Q", scale=scale_y, axis=None),
                )
            )
        elif entry.kind == "band":
            layers.append(
                alt.Chart(frame.with_columns(y0=pl.col("y") - 0.3, y1=pl.col("y") + 0.3))
                .mark_rect(color=entry.colour, opacity=BAND_OPACITY)
                .encode(  # ty: ignore[missing-attribute]
                    x=alt.X("x0:Q", scale=scale_x, axis=None),
                    x2="x1:Q",
                    y=alt.Y("y0:Q", scale=scale_y, axis=None),
                    y2="y1:Q",
                )
            )
        else:
            layers.append(
                alt.Chart(frame)
                .mark_rule(color=entry.colour, strokeWidth=3)
                .encode(  # ty: ignore[missing-attribute]
                    x=alt.X("x0:Q", scale=scale_x, axis=None),
                    x2="x1:Q",
                    y=alt.Y("y:Q", scale=scale_y, axis=None),
                )
            )
            layers.append(
                alt.Chart(
                    frame.select("x0", "x1", "y").unpivot(
                        on=["x0", "x1"], index=["y"], value_name="x"
                    )
                )
                .mark_tick(color=entry.colour, thickness=2, size=10, orient="vertical")
                .encode(**encode_point)  # ty: ignore[missing-attribute]
            )
        layers.append(
            alt.Chart(pl.DataFrame({"x": [float(GLYPH_WIDTH_PX)], "y": [centre]}))
            .mark_text(align="left", baseline="middle", fontSize=11, color=COLOUR_TEXT)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("x:Q", scale=scale_x, axis=None),
                y=alt.Y("y:Q", scale=scale_y, axis=None),
                text=alt.value(entry.label),
            )
        )
    return alt.layer(*layers).properties(width=width, height=height)  # ty: ignore[invalid-explicit-return]


def assemble(
    *, panels: Sequence[alt.TopLevelMixin], title: str, subtitle: str, entries: Sequence[Entry]
) -> alt.TopLevelMixin:
    """Stack the key above the panels under the title and subtitle."""
    stacked = alt.vconcat(key(entries=entries), *panels, spacing=20)  # ty: ignore[invalid-argument-type]
    return (
        stacked.properties(title=title_params(title=title, subtitle=subtitle))  # ty: ignore[missing-attribute]
        .configure_view(strokeWidth=0)
        .configure_axis(labelFontSize=11, titleFontSize=12)
    )


def panel_title(*, text: str) -> alt.TitleParams:
    """Return a left-aligned panel title."""
    return alt.TitleParams(
        wrapped(text=text, width=TITLE_LINE), anchor="start", fontSize=12, fontWeight="bold"
    )


# ---------------------------------------------------------------------------------------------
# Generic panels.
# ---------------------------------------------------------------------------------------------


def jitter(*, count: int) -> np.ndarray:
    """Return a fixed, evenly spread vertical offset for each of `count` dots."""
    golden = (np.arange(count) * 0.6180339887) % 1.0
    return (golden - 0.5) * JITTER_HEIGHT


def strip_panel(
    *,
    title: str,
    x_title: str,
    rows: Sequence[Subject],
    zero_rule: bool = False,
    x_domain: tuple[float, float] | None = None,
) -> alt.LayerChart:
    """Draw one strip per subject: its comparison dots, middle 95%, median, and the subject."""
    comparison = pl.concat(
        [
            pl.DataFrame(
                {
                    "x": list(row.comparison),
                    "y": index + jitter(count=len(row.comparison)),
                    "row": [index] * len(row.comparison),
                }
            )
            for index, row in enumerate(rows)
        ]
    )
    bands = pl.DataFrame(
        {
            "y0": [index - 0.4 for index in range(len(rows))],
            "y1": [index + 0.4 for index in range(len(rows))],
            "lo": [float(np.percentile(row.comparison, 2.5)) for row in rows],
            "hi": [float(np.percentile(row.comparison, 97.5)) for row in rows],
            "median": [float(np.median(row.comparison)) for row in rows],
        }
    )
    subjects = pl.DataFrame(
        {
            "x": [row.value for row in rows],
            "y": [float(index) for index in range(len(rows))],
            "colour": [row.colour for row in rows],
            "note": [row.note for row in rows],
        }
    )
    scale_x = alt.Scale(domain=list(x_domain), nice=True) if x_domain else alt.Scale(zero=False)
    scale_y = alt.Scale(domain=[len(rows) - 0.5, -0.5])
    labels = " : ".join(f"datum.value == {index} ? '{row.label}'" for index, row in enumerate(rows))
    y_axis = alt.Axis(
        values=list(range(len(rows))),
        title=None,
        labelExpr=f"{labels} : ''",
        labelLimit=150,
        ticks=False,
        domain=False,
        minExtent=150,
    )
    x_axis = alt.Axis(title=x_title, grid=True)
    layers: list[alt.Chart] = [
        alt.Chart(bands)
        .mark_rect(color=COLOUR_BAND, opacity=BAND_OPACITY)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("lo:Q", scale=scale_x, axis=x_axis),
            x2="hi:Q",
            y=alt.Y("y0:Q", scale=scale_y, axis=y_axis),
            y2="y1:Q",
        ),
        alt.Chart(bands)
        .mark_rule(color="#444444", strokeDash=list(DASH), strokeWidth=1.5)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("median:Q", scale=scale_x, axis=x_axis),
            y=alt.Y("y0:Q", scale=scale_y, axis=y_axis),
            y2="y1:Q",
        ),
        alt.Chart(comparison)
        .mark_point(filled=True, color=COLOUR_COMPARISON, size=COMPARISON_DOT_SIZE, opacity=0.8)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("x:Q", scale=scale_x, axis=x_axis), y=alt.Y("y:Q", scale=scale_y, axis=y_axis)
        ),
        alt.Chart(subjects)
        .mark_point(filled=True, size=SUBJECT_DOT_SIZE, stroke="white", strokeWidth=1)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("x:Q", scale=scale_x, axis=x_axis),
            y=alt.Y("y:Q", scale=scale_y, axis=y_axis),
            color=alt.Color("colour:N", scale=None),
        ),
    ]
    everything = [value for row in rows for value in (row.value, *row.comparison)]
    midpoint = (min(everything) + max(everything)) / 2
    for side, align, dx in (("left", "left", 10), ("right", "right", -10)):
        chosen = subjects.filter(
            (pl.col("x") <= midpoint) if side == "left" else (pl.col("x") > midpoint)
        )
        if chosen.is_empty():
            continue
        layers.append(
            alt.Chart(chosen)
            .mark_text(dy=-22, dx=dx, fontSize=11, color=COLOUR_TEXT, align=align)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("x:Q", scale=scale_x, axis=x_axis),
                y=alt.Y("y:Q", scale=scale_y, axis=y_axis),
                text="note:N",
            )
        )
    if zero_rule:
        layers.append(
            alt.Chart(pl.DataFrame({"x": [0.0]}))
            .mark_rule(color="#222222", strokeWidth=1)
            .encode(x=alt.X("x:Q", scale=scale_x, axis=x_axis))  # ty: ignore[missing-attribute]
        )
    return alt.layer(*layers).properties(  # ty: ignore[invalid-explicit-return]
        width=WIDTH, height=STRIP_ROW_PX * len(rows), title=panel_title(text=title)
    )


def rank_percent(*, row: dict, below: str, size: str) -> float:
    """Return the share, in percent, of the band days that a value exceeds."""
    return 100.0 * row[below] / row[size]


def rank_panel(
    *,
    labels: Sequence[str],
    dots: pl.DataFrame,
    notes: Sequence[str],
    band: tuple[float, float] | None,
    x_title: str,
    height_per_row: int = 44,
    tiers: int = 2,
) -> alt.LayerChart:
    """Draw ranks as dots on a 0 to 100 percent axis, one row per input.

    Args:
        labels: The row labels, top to bottom.
        dots: Columns `row` (index into `labels`), `percent`, `colour`, and `text`.
        notes: A direction note at the right of each row.
        band: The percent range of the shaded band, or None for no band.
        x_title: The axis title.
        height_per_row: Pixels per row.
        tiers: The number of heights at which labels alternate.
    """
    count = len(labels)
    scale_x = alt.Scale(domain=[0, 100])
    scale_y = alt.Scale(domain=[count - 0.5, -0.5])
    expression = (
        " : ".join(f"datum.value == {i} ? '{label}'" for i, label in enumerate(labels)) + " : ''"
    )
    y_axis = alt.Axis(
        values=list(range(count)),
        title=None,
        labelExpr=expression,
        labelLimit=190,
        ticks=False,
        domain=False,
        minExtent=190,
    )
    x_axis = alt.Axis(title=x_title, values=[0, 25, 50, 75, 100], grid=True)
    layers: list[alt.Chart] = []
    if band is not None:
        band_frame = pl.DataFrame(
            {
                "lo": [band[0]],
                "hi": [band[1]],
                "y0": [-0.5],
                "y1": [count - 0.5],
            }
        )
        layers.append(
            alt.Chart(band_frame)
            .mark_rect(color=COLOUR_BAND, opacity=BAND_OPACITY)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("lo:Q", scale=scale_x, axis=x_axis),
                x2="hi:Q",
                y=alt.Y("y0:Q", scale=scale_y, axis=y_axis),
                y2="y1:Q",
            )
        )
    layers.append(
        alt.Chart(pl.DataFrame({"x": [50.0]}))
        .mark_rule(color="#444444", strokeDash=list(DASH), strokeWidth=1.5)
        .encode(x=alt.X("x:Q", scale=scale_x, axis=x_axis))  # ty: ignore[missing-attribute]
    )
    layers.append(
        alt.Chart(dots)
        .mark_point(filled=True, size=SUBJECT_DOT_SIZE, stroke="white", strokeWidth=1)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("percent:Q", scale=scale_x, axis=x_axis),
            y=alt.Y("row:Q", scale=scale_y, axis=y_axis),
            color=alt.Color("colour:N", scale=None),
        )
    )
    tiered = dots.sort("row", "percent").with_columns(
        tier=(pl.int_range(pl.len()).over("row") % tiers).cast(pl.Int64)
    )
    for tier in range(tiers):
        dy = -13 * (tier + 1)
        chosen = tiered.filter(pl.col("tier") == tier)
        layers.append(
            alt.Chart(chosen.filter(pl.col("text") != ""))
            .mark_rule(color="#8C8C8C", strokeWidth=0.8, yOffset=-6, y2Offset=dy + 5)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("percent:Q", scale=scale_x, axis=x_axis),
                y=alt.Y("row:Q", scale=scale_y, axis=y_axis),
                y2=alt.Y2("row:Q"),
            )
        )
        layers.append(
            alt.Chart(chosen)
            .mark_text(dy=dy, fontSize=10, color=COLOUR_TEXT)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("percent:Q", scale=scale_x, axis=x_axis),
                y=alt.Y("row:Q", scale=scale_y, axis=y_axis),
                text="text:N",
            )
        )
    note_frame = pl.DataFrame(
        {"row": list(range(count)), "x": [100.0] * count, "text": list(notes)}
    )
    layers.append(
        alt.Chart(note_frame)
        .mark_text(align="left", dx=8, fontSize=10, color="#444444")
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("x:Q", scale=scale_x, axis=x_axis),
            y=alt.Y("row:Q", scale=scale_y, axis=y_axis),
            text="text:N",
        )
    )
    return alt.layer(*layers).properties(width=WIDTH, height=height_per_row * count)  # ty: ignore[invalid-explicit-return]


# ---------------------------------------------------------------------------------------------
# The eight figures.
# ---------------------------------------------------------------------------------------------


def figure_1(*, results_dir: Path) -> Figure:
    """Figure 1: the timeline of the notices, wind, and demand, 6 to 9 December."""
    notices = read(name="notices", results_dir=results_dir).filter(
        pl.col("notice_id").is_in(DECEMBER_NOTICES)
    )
    wind = read(name="timeline_hourly", results_dir=results_dir)
    demand = read(name="timeline_demand_halfhourly", results_dir=results_dir)
    error_ranks = read(name="part_c_error_ranks", results_dir=results_dir)
    wind_rows = {
        day: rank_row(
            ranks=error_ranks, subject=notice, metric="wind_err_mean", window=MORNING_WINDOW
        )
        for day, notice in REISSUED_MORNING_NOTICES.items()
    }
    demand_rows = {
        day: rank_row(
            ranks=error_ranks, subject=notice, metric="ndf_err_mean", window=MORNING_WINDOW
        )
        for day, notice in REISSUED_MORNING_NOTICES.items()
    }
    shortfalls = {day: -row["value"] for day, row in wind_rows.items()}
    holds = all(value > MIN_SHORTFALL_TITLE_MW for value in shortfalls.values())
    title = claim_or(
        holds=holds,
        finding=("Wind came in more than 1,000 MW below its forecast on both notice mornings"),
        descriptive="Wind and demand against their day-ahead forecasts, 6 to 9 December 2026",
    )
    subtitle = (
        "Great Britain, 6 to 9 December 2026, times in UTC. The day-ahead forecasts are the "
        "versions published by 12:00 on the day before each day. Panels B and C show the "
        "day-ahead forecast (green line) and the measured outturn (purple line). Wind error is "
        "outturn minus forecast, so a negative number means less wind than forecast. From 07:00 to "
        f"12:00 on 7 and 8 December, wind was on average {number(value=shortfalls[DEC7])} and "
        f"{number(value=shortfalls[DEC8])} megawatts below its forecast. The wind error was more "
        f"negative than on {wind_rows[DEC7]['n_above_near']} of the "
        f"{wind_rows[DEC7]['M_near']} days "
        f"nearest in temperature to 7 December and on {wind_rows[DEC8]['n_above_near']} of the "
        f"{wind_rows[DEC8]['M_near']} nearest to 8 December. Demand came in "
        f"{number(value=demand_rows[DEC7]['value'])} megawatts "
        f"{'above' if demand_rows[DEC7]['value'] > 0 else 'below'} its forecast on 7 December and "
        f"{number(value=demand_rows[DEC8]['value'])} "
        f"{'above' if demand_rows[DEC8]['value'] > 0 else 'below'} on 8 December. Demand "
        "outturn is the first published outturn. Planned contrasts (a) and (b). "
        "Contains BMRS data © Elexon Limited copyright and database right 2026."
    )
    start = datetime(2026, 12, 6, tzinfo=UTC)
    end = datetime(2026, 12, 10, tzinfo=UTC)
    scale_x = alt.Scale(domain=[start.isoformat(), end.isoformat()])
    ticks = [start + timedelta(hours=12 * step) for step in range(8)]
    x_axis = alt.Axis(
        title="Time (UTC), 6 to 9 December 2026",
        values=[int(tick.timestamp() * 1000) for tick in ticks[::2]],
        format="%a %-d %b",
        labelAngle=0,
        labelFontSize=10,
        labelAlign="left",
    )

    # Panel A: one row per notice; each bar runs from the issue time to the end time.
    bars = notices.with_columns(
        row=pl.format(
            "{}: {} to {} on {}",
            pl.col("notice_id"),
            pl.col("period_start").dt.strftime("%H:%M"),
            pl.col("period_end").dt.strftime("%H:%M"),
            pl.col("period_start").dt.strftime("%-d %b"),
        ),
        first=pl.col("notice_id").is_in(FIRST_ISSUE_NOTICES),
        start=pl.col("cutoff"),
        stop=pl.col("end_time"),
        label=pl.format(
            "{} MW short, {} {}",
            pl.col("shortfall_mw").map_elements(lambda value: f"{value:,}", return_dtype=pl.String),
            pl.when(pl.col("end_method").str.contains("cancellation"))
            .then(pl.lit("cancelled"))
            .otherwise(pl.lit("replaced")),
            pl.col("end_time").dt.strftime("%H:%M"),
        ),
    ).sort("cutoff")
    row_order = bars["row"].to_list()
    y_a = alt.Y(
        "row:N",
        sort=row_order,
        axis=alt.Axis(title=None, labelLimit=190, labelFontSize=10, minExtent=190),
    )
    x_a = alt.X("start:T", scale=scale_x, axis=x_axis)
    thick = (
        alt.Chart(bars.filter(pl.col("first")))
        .mark_bar(color=ocf.DATA_SKY, height=12)
        .encode(x=x_a, x2="stop:T", y=y_a)  # ty: ignore[missing-attribute]
    )
    thin = (
        alt.Chart(bars.filter(~pl.col("first")))
        .mark_bar(color=ocf.DATA_BLUE_LIGHT, height=6)
        .encode(x=x_a, x2="stop:T", y=y_a)  # ty: ignore[missing-attribute]
    )
    right_text = (
        alt.Chart(bars)
        .mark_text(align="left", dx=5, fontSize=9, color=COLOUR_TEXT)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("stop:T", scale=scale_x, axis=x_axis), y=y_a, text="label:N"
        )
    )
    panel_a = alt.layer(thick, thin, right_text).properties(
        width=WIDTH,
        height=18 * len(row_order),
        title=panel_title(text="A: Notice periods, from issue to cancellation or replacement"),
    )

    notice_bands = (
        pl.DataFrame({"start": [DEC7, DEC8]})
        .select(
            start=pl.col("start").cast(pl.Datetime("us", "UTC")) + pl.duration(hours=7),
            stop=pl.col("start").cast(pl.Datetime("us", "UTC")) + pl.duration(hours=12),
        )
        .with_columns(y0=pl.lit(0.0), y1=pl.lit(1.0))
    )

    def band_layer(*, y_title: str) -> alt.Chart:
        return (
            alt.Chart(notice_bands)
            .mark_rect(color=COLOUR_BAND, opacity=NOTICE_BAND_OPACITY)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("start:T", scale=scale_x, axis=x_axis),
                x2="stop:T",
                y=alt.value(0),
                y2=alt.value(130),
            )
        )

    def line_panel(
        *, frame: pl.DataFrame, forecast: str, outturn: str, title: str, y_title: str
    ) -> alt.LayerChart:
        long = frame.unpivot(
            on=[forecast, outturn], index=["start"], variable_name="series", value_name="mw"
        ).with_columns(
            series=pl.col("series").replace_strict(
                {forecast: "Day-ahead forecast", outturn: "Measured outturn"}
            )
        )
        lines = (
            alt.Chart(long)
            .mark_line(strokeWidth=2)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("start:T", scale=scale_x, axis=x_axis),
                y=alt.Y(
                    "mw:Q", scale=alt.Scale(zero=False), axis=alt.Axis(title=y_title, minExtent=190)
                ),
                color=alt.Color(
                    "series:N",
                    scale=alt.Scale(
                        domain=["Day-ahead forecast", "Measured outturn"],
                        range=[COLOUR_FORECAST, COLOUR_OUTTURN],
                    ),
                    legend=None,
                ),
            )
        )
        return alt.layer(band_layer(y_title=y_title), lines).properties(  # ty: ignore[invalid-explicit-return]
            width=WIDTH, height=130, title=panel_title(text=title)
        )

    panel_b = line_panel(
        frame=wind.rename({"start_time": "start"}),
        forecast="windfor_mw",
        outturn="wind_outturn_mw",
        title="B: Wind generation (megawatts)",
        y_title="Wind generation (MW)",
    )
    panel_c = line_panel(
        frame=demand.rename({"start_time": "start"}),
        forecast="ndf_mw",
        outturn="indo_mw",
        title="C: National demand (megawatts)",
        y_title="National demand (MW)",
    )
    entries = [
        Entry(
            "capbar",
            ocf.DATA_SKY,
            "First notice for a period, from issue to cancellation or replacement, "
            "with its shortfall",
        ),
        Entry(
            "capbar",
            ocf.DATA_BLUE_LIGHT,
            "Later notice for the same or a narrower period, with its new shortfall",
        ),
        Entry(
            "line", COLOUR_FORECAST, "Day-ahead forecast, as published by 12:00 on the day before"
        ),
        Entry("line", COLOUR_OUTTURN, "Measured outturn"),
        Entry("band", COLOUR_BAND, "Notice period, 07:00 to 12:00 (panels B and C)"),
    ]
    chart = assemble(
        panels=[panel_a, panel_b, panel_c], title=title, subtitle=subtitle, entries=entries
    )
    return Figure("fig-01-timeline", chart, title, subtitle)


def figure_2(*, results_dir: Path) -> Figure:
    """Figure 2: how many half-hours of the next day each demand-forecast issue holds."""
    coverage = read(name="ndf_issue_coverage", results_dir=results_dir)
    notice = coverage.filter(
        (pl.col("scope") == "sample day") & pl.col("day").is_in([DEC7, DEC8])
    ).with_columns(hours=pl.col("hours_from_day_start") + 24.0)
    notice = notice.filter((pl.col("hours") >= 0) & (pl.col("hours") <= 24))
    comparison = coverage.filter(
        (pl.col("scope") == "comparison day at 11:00") & ~pl.col("is_notice_day")
    )
    median_at_11 = float(comparison["half_hours_of_day"].median())  # ty: ignore[invalid-argument-type]
    full = (
        notice.filter(pl.col("half_hours_of_day") >= HALF_HOURS_PER_DAY)
        .group_by("day")
        .agg(pl.col("hours").min())
    )
    first_full = float(full["hours"].max())  # ty: ignore[invalid-argument-type]
    first_full_clock = f"{int(first_full):02d}:{int((first_full % 1) * 60):02d}"
    title = (
        "An early issue of the demand forecast holds only part of the next day, and the whole "
        "of the next day is first available a little before 12:00"
    )
    subtitle = (
        "Each dot is one issue of NESO's day-ahead national demand forecast (the NDF series on "
        "Elexon's data portal) for 7 and 8 December 2026, times in UTC. The height of the dot is "
        "how many of the 48 half-hours of the next day that issue covers. Because an early issue "
        "covers only part of the next day, the study reads each half-hour from the latest issue "
        "published by 12:00 on the day before. The dashed line marks that cutoff. The same rule "
        "applies to the day-ahead wind forecast and the transmission demand forecast in Figures 1, "
        "3, and 5, and to every comparison day. Figure 4 reads its inputs at the notice cutoff "
        "instead. Data check, no contrast."
    )
    panels: list[alt.Chart | alt.LayerChart] = []
    for day, colour in ((DEC7, COLOUR_DEC7), (DEC8, COLOUR_DEC8)):
        frame = notice.filter(pl.col("day") == day)
        dots = (
            alt.Chart(frame)
            .mark_point(filled=True, size=60, color=colour)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X(
                    "hours:Q",
                    scale=alt.Scale(domain=[0, 24]),
                    axis=alt.Axis(
                        values=[0, 6, 12, 18, 24],
                        title=(
                            "Hours after 00:00 on the day before the forecast day, when the issue "
                            "was published (UTC)"
                        ),
                    ),
                ),
                y=alt.Y(
                    "half_hours_of_day:Q",
                    scale=alt.Scale(domain=[0, 48]),
                    axis=alt.Axis(title="Half-hours held (of 48)", values=[0, 12, 24, 36, 48]),
                ),
            )
        )
        cutoff = (
            alt.Chart(pl.DataFrame({"hours": [12.0]}))
            .mark_rule(color="#444444", strokeDash=list(DASH), strokeWidth=1.5)
            .encode(x="hours:Q")  # ty: ignore[missing-attribute]
        )
        note = (
            alt.Chart(
                pl.DataFrame(
                    {
                        "hours": [12.3],
                        "n": [28.0],
                        "text": [
                            (
                                f"first issue holding all 48 half-hours: {first_full_clock}"
                                "|an 11:00 cutoff would have read a median of "
                                f"{median_at_11:.0f} of 48"
                            )
                        ],
                    }
                )
            )
            .mark_text(align="left", dx=4, fontSize=10, color=COLOUR_TEXT, lineBreak="|")
            .encode(x="hours:Q", y="n:Q", text="text:N")  # ty: ignore[missing-attribute]
        )
        panels.append(
            alt.layer(dots, cutoff, note).properties(  # ty: ignore[invalid-argument-type]
                width=WIDTH,
                height=150,
                title=panel_title(text=f"Forecast for {day:%-d} December {day.year}"),
            )
        )
    entries = [
        Entry("dot", COLOUR_DEC7, "One issue of the demand forecast for 7 December"),
        Entry("dot", COLOUR_DEC8, "One issue of the demand forecast for 8 December"),
        Entry(
            "dashed",
            "#444444",
            "12:00 cutoff for the day-ahead error comparisons (Figures 1 and 3)",
        ),
    ]
    return Figure(
        "fig-02-forecast-coverage",
        assemble(panels=panels, title=title, subtitle=subtitle, entries=entries),
        title,
        subtitle,
    )


def subject_rows(
    *,
    values: dict[date, float],
    comparisons: dict[date, list[float]],
    notes: dict[date, str],
) -> list[Subject]:
    """Return the 7 and 8 December strips for one quantity."""
    return [
        Subject(
            label=f"40 nearest {label}",
            colour=colour,
            value=values[day],
            comparison=comparisons[day],
            note=notes[day],
        )
        for day, label, colour in ((DEC7, "7 Dec", COLOUR_DEC7), (DEC8, "8 Dec", COLOUR_DEC8))
    ]


STRIP_ENTRIES: Final[tuple[Entry, ...]] = (
    Entry("dot", COLOUR_COMPARISON, "One of the 40 nearest-temperature comparison days"),
    Entry("band", COLOUR_BAND, "Middle 95% of the 40 nearest-temperature days"),
    Entry("dashed", "#444444", "Median of the 40 nearest-temperature days"),
    Entry("bigdot", COLOUR_DEC7, "7 December 2026"),
    Entry("bigdot", COLOUR_DEC8, "8 December 2026"),
)


VINTAGE_ENTRIES: Final[tuple[Entry, ...]] = (
    Entry("dot", COLOUR_COMPARISON, "One of the 39 or 40 nearest-temperature comparison days"),
    *STRIP_ENTRIES[1:],
)
VINTAGE_SPEC: Final[tuple[tuple[str, str], ...]] = (
    (
        "ndf_mean",
        "A: National demand forecast (day-ahead, megawatts; higher means a tighter margin)",
    ),
    ("windfor_mean", "B: Wind forecast (megawatts; higher means a looser margin)"),
    (
        "lolp_dm_min",
        (
            "C: De-rated margin, lowest half-hour; the version on the day before is read at 13:00 "
            "for every day (megawatts; higher means more spare capacity)"
        ),
    ),
    (
        "tsdf_mean",
        (
            "D: Transmission demand forecast, which includes exports scheduled after noon, "
            "pumping, "
            "and station load (megawatts; higher means a tighter margin)"
        ),
    ),
    (
        "implied_mel_tsdf_mean",
        (
            "E: Indicated margin plus the transmission demand forecast, an approximate sum of "
            "maximum export limits that counts scheduled exports as exports, not as lost "
            "capacity (megawatts; higher means more declared capacity)"
        ),
    ),
)
VINTAGE_NAMES: Final[dict[str, str]] = {
    "ndf_mean": "the demand forecast",
    "windfor_mean": "the wind forecast",
    "lolp_dm_min": "the de-rated margin",
    "tsdf_mean": "the transmission demand forecast",
    "implied_mel_tsdf_mean": "the indicated margin plus the transmission demand forecast",
}


def _exports_change(*, changes: pl.DataFrame) -> dict[date, float]:
    """Return the change in the transmission demand forecast minus the demand forecast."""
    result: dict[date, float] = {}
    for day, notice in MORNING_NOTICES.items():
        sel = changes.filter(
            (pl.col("notice_id") == notice)
            & (pl.col("metric") == "tsdf_minus_ndf_mean")
            & (pl.col("window") == MORNING_WINDOW)
            & (pl.col("day") == day)
        )
        result[day] = sel["value_at_cutoff"][0] - sel["value_d1_1200"][0]
    return result


def _regression_rows(*, results_dir: Path) -> tuple[dict, dict]:
    """Return the issue-to-issue regression rows for the two margins."""
    regression = read(name="issue_to_issue_regression", results_dir=results_dir)
    return (
        regression.filter(pl.col("dependent") == "d_melngc").row(0, named=True),
        regression.filter(pl.col("dependent") == "d_lolp_dm_aligned").row(0, named=True),
    )


def figure_5(*, results_dir: Path) -> Figure:
    """Figure 5: the change in each input from 12:00 on the day before to the notice cutoff."""
    changes = read(name="vintage_changes", results_dir=results_dir)
    ranks = read(name="part_b_vintage_change_ranks", results_dir=results_dir)
    temperature = read(name="band_day_temperature", results_dir=results_dir).filter(
        ~pl.col("is_notice_day")
    )
    sets = nearest_sets(temperature=temperature)
    panels: list[alt.LayerChart] = []
    larger_than: dict[str, list[tuple[int, int]]] = {}
    table_rows: dict[tuple[str, date], dict] = {}
    for metric, panel in VINTAGE_SPEC:
        values: dict[date, float] = {}
        comparisons: dict[date, list[float]] = {}
        notes: dict[date, str] = {}
        for day, notice in MORNING_NOTICES.items():
            row = rank_row(
                ranks=ranks.rename({"notice_id": "subject"}),
                subject=notice,
                metric=metric,
                window=MORNING_WINDOW,
            )
            table_rows[(metric, day)] = row
            values[day] = row["change_mw"]
            frame = changes.filter(
                (pl.col("notice_id") == notice)
                & (pl.col("metric") == metric)
                & (pl.col("window") == MORNING_WINDOW)
                & pl.col("day").is_in(sets[day])
            ).with_columns(change_mw=pl.col("value_at_cutoff") - pl.col("value_d1_1200"))
            comparisons[day] = frame["change_mw"].drop_nulls().to_list()
            if len(comparisons[day]) != row["M_near"]:
                print(
                    f"warning: {metric} {day}: {len(comparisons[day])} comparison days drawn, "
                    f"the table ranks against {row['M_near']}"
                )
            if metric == "implied_mel_tsdf_mean":
                count = row["n_above_near"] if row["change_mw"] < 0 else row["n_below_near"]
                direction = "lower" if row["change_mw"] < 0 else "higher"
                notes[day] = f"a {direction} change than on {count} of {row['M_near']} days"
            else:
                notes[day] = (
                    f"a larger change, up or down, than on {row['n_abs_smaller_near']} of "
                    f"{row['M_near']} comparison days"
                )
            larger_than.setdefault(metric, []).append((row["n_abs_smaller_near"], row["M_near"]))
        panels.append(
            strip_panel(
                title=panel,
                x_title="Change from the 12:00 version to the version at the notice cutoff (MW)",
                rows=subject_rows(values=values, comparisons=comparisons, notes=notes),
                zero_rule=True,
            )
        )
    headline = ("lolp_dm_min", "tsdf_mean")
    headline_counts = {metric: larger_than[metric] for metric in headline}
    largest = [
        VINTAGE_NAMES[metric]
        for metric, counts in headline_counts.items()
        if all(larger == size for larger, size in counts)
    ]
    sizes = [size for counts in headline_counts.values() for _, size in counts]
    size_text = str(min(sizes)) if min(sizes) == max(sizes) else f"{min(sizes)} or {max(sizes)}"
    most = max(larger for counts in headline_counts.values() for larger, _ in counts)
    all_ordinary = all(
        larger <= 0.95 * size for counts in headline_counts.values() for larger, size in counts
    )
    signs = {
        table_rows[(metric, day)]["change_mw"] > 0 for metric in headline for day in (DEC7, DEC8)
    }
    if len(largest) == len(headline) and signs == {True, False}:
        finding = (
            "Between 12:00 on the day before and the notice cutoff, the de-rated margin fell and "
            "the transmission demand forecast rose by more than on any of the "
            f"{size_text} comparison days nearest in temperature, on both notice days"
        )
    elif all_ordinary:
        finding = (
            "Between 12:00 on the day before and the notice cutoff, the de-rated margin and the "
            f"transmission demand forecast changed by no more than on {most} of the {size_text} "
            "comparison days nearest in temperature"
        )
    else:
        finding = ""
    title = claim_or(
        holds=bool(finding),
        finding=finding,
        descriptive=(
            "How much each input changed between 12:00 on the day before and the notice, against "
            "comparison days"
        ),
    )
    tsdf = {day: table_rows[("tsdf_mean", day)] for day in (DEC7, DEC8)}
    mel = {day: table_rows[("implied_mel_tsdf_mean", day)] for day in (DEC7, DEC8)}
    ndf = {day: table_rows[("ndf_mean", day)] for day in (DEC7, DEC8)}
    margin_fit, derated_fit = _regression_rows(results_dir=results_dir)
    exports_change = _exports_change(changes=changes)

    def beyond_all(row: dict) -> str:
        """Count the all-day comparison days with a larger signed change in the same direction."""
        count = row["n_above_all"] if row["change_mw"] > 0 else row["n_below_all"]
        return f"{count} of {row['M_all']}"

    subtitle = (
        "Change in each input between its version at 12:00 on the day before and its version at "
        "the notice cutoff, in megawatts, averaged over the notice period (for the margins, the "
        "lowest half-hour). The notice cutoff is the earlier of the notice's stated issue time "
        "and its publication time: 23:20 on 6 December for 7 December, and 21:15 on 7 December "
        "for 8 December. A positive change means a higher value. The fall in the de-rated margin "
        "is what a notice signals, so it is not an independent finding. In panel D the "
        "transmission demand forecast includes scheduled exports, pumping, and station load; "
        "the transmission demand forecast minus the demand forecast rose by "
        f"{exports_change[DEC7]:,.0f} and {exports_change[DEC8]:,.0f} megawatts while the demand "
        f"forecast changed by {ndf[DEC7]['change_mw']:+,.0f} and {ndf[DEC8]['change_mw']:+,.0f}. "
        "The median change in panel D on the nearest comparison days is "
        f"{tsdf[DEC7]['band_median_near']:+,.0f} and {tsdf[DEC8]['band_median_near']:+,.0f} "
        "megawatts. Counting every comparison day, the rise in panel D was larger on "
        f"{beyond_all(tsdf[DEC7])} days for 7 December and {beyond_all(tsdf[DEC8])} for 8 "
        "December. Panel E fell on both days while the comparison days rose "
        f"(median {mel[DEC7]['band_median_near']:+,.0f} and {mel[DEC8]['band_median_near']:+,.0f} "
        "megawatts on the nearest days). The indicated margin moves one-for-one with scheduled "
        f"exports in the published data: across {margin_fit['n_pairs']:,} pairs of consecutive "
        "issues, the slope of its change on the change in the transmission demand forecast minus "
        f"the demand forecast is {margin_fit['coef_d_exports']:.2f}. The public data therefore "
        "cannot separate lower declared generation from exports scheduled after noon, and "
        "panel E does not show that declared generation fell. The de-rated margin is "
        "published about 13 minutes before the indicated margin, so its response to a change "
        "appears one issue later. Aligned that way, its change has coefficients "
        f"{derated_fit['coef_d_exports']:.2f} on the change in exports and "
        f"{derated_fit['coef_d_ndf']:.2f} on the change in the demand forecast (r² "
        f"{derated_fit['r_squared']:.3f}). The de-rated margin is a published "
        "margin used for scarcity pricing, and the study does not know whether NESO's notice "
        "calculation uses the same inputs. Each notice day is compared with its own set of "
        "about 40 comparison days nearest in temperature, so each panel has two sets. "
        "Exploratory: no contrast was planned for these changes, and panel E is approximate and "
        "was added after seeing the data. Contains BMRS data © Elexon Limited copyright and "
        "database right 2026."
    )
    return Figure(
        "fig-05-forecast-vintage",
        assemble(panels=panels, title=title, subtitle=subtitle, entries=VINTAGE_ENTRIES),
        title,
        subtitle,
    )


def _join_names(names: Sequence[str]) -> str:
    """Join names with commas and a final "and"."""
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + ", and " + names[-1]


def figure_3(*, results_dir: Path) -> Figure:
    """Figure 3: demand error, wind error, and wind outturn on the notice mornings."""
    day_long = read(name="day_long", results_dir=results_dir)
    errors = read(name="part_c_error_ranks", results_dir=results_dir)
    both_ranks = read(name="part_c_signed_and_absolute_error_ranks", results_dir=results_dir)
    levels = read(name="part_c_outturn_level_ranks", results_dir=results_dir)
    temperature = read(name="band_day_temperature", results_dir=results_dir).filter(
        ~pl.col("is_notice_day")
    )
    spec = (
        (
            "ndf_err_mean",
            errors,
            "A: Demand forecast error (megawatts; negative means demand below forecast)",
            "demand",
        ),
        (
            "wind_err_mean",
            errors,
            "B: Wind forecast error (megawatts; negative means wind below forecast)",
            "wind",
        ),
        (
            "wind_outturn_mean",
            levels,
            "C: Wind outturn (megawatts; lower means less wind generation)",
            "level",
        ),
    )
    panels: list[alt.LayerChart] = []
    wind_above: dict[date, int] = {}
    demand_inside = True
    for metric, table, panel, kind in spec:
        values: dict[date, float] = {}
        comparisons: dict[date, list[float]] = {}
        notes: dict[date, str] = {}
        for day, notice in REISSUED_MORNING_NOTICES.items():
            row = rank_row(ranks=table, subject=notice, metric=metric, window=MORNING_WINDOW)
            values[day] = row["value"]
            comparisons[day] = nearest_with_values(
                frame=day_long,
                temperature=temperature,
                metric=metric,
                window=MORNING_WINDOW,
                temperature_column="previous_day2_c" if table is errors else "temperature_c",
                subject_temperature=row["subject_temp_c"],
            )
            if len(comparisons[day]) != row["M_near"]:
                print(
                    f"warning: {metric} {day}: {len(comparisons[day])} band days drawn, "
                    f"the table ranks against {row['M_near']}"
                )
            if kind == "wind":
                wind_above[day] = row["n_above_near"]
                notes[day] = (
                    f"a larger shortfall than on {row['n_above_near']} of {row['M_near']} days"
                )
            elif kind == "demand":
                inside = row["n_below_near"] >= 0.025 * row["M_near"] and (
                    row["n_above_near"] >= 0.025 * row["M_near"]
                )
                demand_inside = demand_inside and inside
                notes[day] = f"larger than {row['n_below_near']} of {row['M_near']} days"
            else:
                notes[day] = f"smaller than {row['n_above_near']} of {row['M_near']} days"
        panels.append(
            strip_panel(
                title=panel,
                x_title=panel.split(" (")[0].split(": ")[1] + " (MW)",
                rows=subject_rows(values=values, comparisons=comparisons, notes=notes),
                zero_rule=kind != "level",
            )
        )
    absolute = {
        (kind, day): rank_row(
            ranks=both_ranks, subject=notice, metric=f"{kind}_abs_err_mean", window=MORNING_WINDOW
        )
        for kind in ("ndf", "wind")
        for day, notice in REISSUED_MORNING_NOTICES.items()
    }
    signed = {
        (kind, day): rank_row(
            ranks=both_ranks, subject=notice, metric=f"{kind}_err_mean", window=MORNING_WINDOW
        )
        for kind in ("ndf", "wind")
        for day, notice in REISSUED_MORNING_NOTICES.items()
    }
    size_ordinary = all(
        0.1 * row["M_near"] <= row["n_below_near"] <= 0.9 * row["M_near"]
        for (kind, _), row in absolute.items()
        if kind == "wind"
    )
    holds = size_ordinary and all(count >= 0.75 * NEAREST_DAYS for count in wind_above.values())
    title = claim_or(
        holds=holds,
        finding=(
            "On both notice mornings the wind forecast was too high by more than on most of the "
            f"40 comparison days nearest in temperature ({wind_above[DEC7]} and "
            f"{wind_above[DEC8]} of 40), although the size of the wind miss was ordinary "
            f"({absolute[('wind', DEC7)]['n_below_near']} and "
            f"{absolute[('wind', DEC8)]['n_below_near']} of 40)"
        ),
        descriptive="Demand error, wind error, and wind outturn on the notice mornings",
    )

    def both_text(kind: str, day: date) -> str:
        sign, size = signed[(kind, day)], absolute[(kind, day)]
        return (
            f"{sign['value']:+,.0f} MW, higher than {sign['n_below_near']} and lower than "
            f"{sign['n_above_near']} of {sign['M_near']} days, and larger in size than "
            f"{size['n_below_near']}"
        )

    subtitle = (
        "Mean from 07:00 to 12:00 UTC on 7 and 8 December 2026, against the 40 comparison days "
        "nearest in daily mean temperature to each notice day (two sets of 40). Forecast error is "
        "outturn minus the forecast read at 12:00 on the day before, so a negative wind error "
        "means less wind than forecast. Signed and absolute ranks differ: demand error on 7 "
        f"December was {both_text('ndf', DEC7)}; on 8 December {both_text('ndf', DEC8)}. Wind "
        f"error on 7 December was {both_text('wind', DEC7)}; on 8 December "
        f"{both_text('wind', DEC8)}. What was unusual was the direction of the wind miss, not its "
        "size. Wind outturn is what the wind farms delivered, after any instruction to reduce "
        "output. The study cannot separate wind that was not blowing from wind that was held "
        "back, so a low outturn is not proof of a weak wind. Planned contrasts (a), (b), and "
        "(c). Contains BMRS data © Elexon Limited copyright and database right 2026."
    )
    return Figure(
        "fig-03-demand-wind-errors",
        assemble(panels=panels, title=title, subtitle=subtitle, entries=STRIP_ENTRIES),
        title,
        subtitle,
    )


FIGURE_5_ROWS: Final[tuple[tuple[str, str, str, str], ...]] = (
    ("ndf_mean", "Demand forecast", "higher is a tighter margin", "ranks"),
    ("windfor_mean", "Wind forecast", "lower is a tighter margin", "ranks"),
    ("melngc_min", "Indicated margin", "lower is a tighter margin", "ranks"),
    ("lolp_dm_min", "De-rated margin", "lower is a tighter margin", "ranks"),
    (
        "fou:TOTAL_EXCL_WIND_OTHER",
        "Non-wind availability",
        "lower is a tighter margin",
        "fou",
    ),
)


def figure_4(*, results_dir: Path) -> Figure:
    """Figure 4: the inputs at the notice cutoff, ranked against the nearest comparison days."""
    ranks = read(name="part_b_ranks", results_dir=results_dir)
    records: list[dict] = []
    below: dict[tuple[str, date], float] = {}
    for index, (metric, _label, _note, source) in enumerate(FIGURE_5_ROWS):
        for day, colour in ((DEC7, COLOUR_DEC7), (DEC8, COLOUR_DEC8)):
            subject = MORNING_NOTICES[day] if source == "ranks" else f"FOU {day.isoformat()}"
            window = MORNING_WINDOW if source == "ranks" else None
            row = rank_row(ranks=ranks, subject=subject, metric=metric, window=window)
            percent = rank_percent(row=row, below="n_below_near", size="M_near")
            below[(metric, day)] = percent
            records.append(
                {
                    "row": index,
                    "percent": percent,
                    "colour": colour,
                    "text": f"{row['n_below_near']} of {row['M_near']}",
                }
            )
    dots = pl.DataFrame(records)
    availability = [
        rank_row(
            ranks=ranks,
            subject=f"FOU {day.isoformat()}",
            metric="fou:TOTAL_EXCL_WIND_OTHER",
            window=None,
        )
        for day in (DEC7, DEC8)
    ]
    evening_outside = []
    for notice in EVENING_NOTICES:
        for metric, name in (("windfor_mean", "wind forecast"), ("lolp_dm_min", "de-rated margin")):
            matches = ranks.filter(
                (pl.col("subject") == notice) & (pl.col("metric") == metric)
            ).row(0, named=True)
            if (
                rank_percent(row=matches, below="n_below_near", size="M_near")
                > LOWEST_QUARTER_PERCENT
            ):
                evening_outside.append(f"{notice} {name}")
    lowest_quarter = LOWEST_QUARTER_PERCENT
    low_both = all(
        below[(metric, day)] <= lowest_quarter
        for metric in ("lolp_dm_min", "windfor_mean")
        for day in (DEC7, DEC8)
    )
    demand_upper = all(below[("ndf_mean", day)] > 50.0 for day in (DEC7, DEC8))
    finding = (
        "At the first notice of each morning, the de-rated margin and the wind forecast were each "
        "in the lowest quarter of the 40 comparison days nearest in temperature, and the demand "
        "forecast was above the median"
        if low_both and demand_upper
        else ""
    )
    title = claim_or(
        holds=bool(finding),
        finding=finding,
        descriptive="The inputs at each notice's cutoff, ranked against comparison days",
    )
    quarter_days = [
        f"{day.day} December"
        for day, row in zip((DEC7, DEC8), availability, strict=True)
        if rank_percent(row=row, below="n_below_near", size="M_near") <= LOWEST_QUARTER_PERCENT
    ]
    availability_text = (
        f"Non-wind availability was larger than on {availability[0]['n_below_near']} of "
        f"{availability[0]['M_near']} days on 7 December and {availability[1]['n_below_near']} of "
        f"{availability[1]['M_near']} on 8 December, so it was in the lowest quarter on "
        + (" and ".join(quarter_days) if quarter_days else "neither morning")
        + (" only." if len(quarter_days) == 1 else ".")
    )
    if len(evening_outside) == len(EVENING_NOTICES) * 2:
        evening_text = (
            f"for the evening notices {_join_names(EVENING_NOTICES)}, neither the wind forecast "
            "nor the de-rated margin is in the lowest quarter. "
        )
    elif evening_outside:
        evening_text = (
            f"the evening notices outside the lowest quarter are {', '.join(evening_outside)}. "
        )
    else:
        evening_text = "no evening notice falls outside it. "
    subtitle = (
        "Each input is the latest value published on Elexon's data portal by the notice cutoff, "
        "averaged over the notice period (for the margins, the lowest half-hour), for 7 December "
        "(notice cutoff 23:20 on 6 December) and 8 December (cutoff 21:15 on 7 December). The dot "
        "shows the share of the 40 comparison days nearest in temperature to that notice day (two "
        "sets of 40) that had a smaller value, and the words beside it give the count. A position "
        "near 0 percent means smaller than almost every comparison day. For the margins, smaller "
        "means less spare capacity. The study does not know whether NESO's notice "
        "calculation uses the same inputs. "
        + availability_text
        + " The pattern covers the four morning notices only; "
        + evening_text
        + "Planned contrast (f). Contains BMRS data © Elexon Limited copyright and database "
        "right 2026."
    )
    figure = rank_panel(
        labels=[row[1] for row in FIGURE_5_ROWS],
        dots=dots,
        notes=[row[2] for row in FIGURE_5_ROWS],
        band=(0.0, lowest_quarter) if low_both else None,
        x_title=(
            "Share of the 40 nearest-temperature comparison days that the value exceeds (percent)"
        ),
    )
    entries = [
        Entry("bigdot", COLOUR_DEC7, "7 December 2026, at the cutoff of the first notice"),
        Entry("bigdot", COLOUR_DEC8, "8 December 2026, at the cutoff of the first notice"),
        Entry("dashed", "#444444", "Median (50 percent)"),
    ]
    if low_both:
        entries.append(Entry("band", COLOUR_BAND, "Lowest quarter of the comparison days"))
    return Figure(
        "fig-04-inputs-at-cutoff",
        assemble(panels=[figure], title=title, subtitle=subtitle, entries=entries),
        title,
        subtitle,
    )


FIGURE_6_ROWS: Final[tuple[tuple[str, str, str], ...]] = (
    ("ndf_mean", "Demand forecast", "higher is tighter"),
    ("windfor_mean", "Wind forecast", "lower is tighter"),
    ("lolp_dm_min", "De-rated margin", "lower is tighter"),
    ("melngc_min", "Indicated margin", "lower is tighter"),
    (
        "wind_err_mean",
        "Wind forecast error",
        "more negative (wind below forecast) is tighter",
    ),
)


TIMELINE_SERIES: Final[tuple[tuple[str, str, str], ...]] = (
    ("ndf_mean", "Demand forecast", ocf.DATA_SKY),
    ("tsdf_mean", "Transmission demand forecast (includes scheduled exports)", ocf.DATA_BLUE),
    ("melngc_mean", "Indicated margin", COLOUR_DEC7),
    ("lolp_dm_mean", "De-rated margin", ocf.DATA_PURPLE),
)
BIG_STEP_MW: Final[float] = 1000.0
"""An issue counts as a large step when the transmission demand forecast moves by more than this."""
LATE_STEP_MW: Final[float] = 1500.0
"""A fall in the indicated margin with no change in either demand forecast counts when larger."""
MIRROR_TOLERANCE: Final[float] = 0.1
"""A step mirrors another when the two changes cancel to within this share of the larger."""


def figure_6(*, results_dir: Path) -> Figure:
    """Figure 6: the forecasts and margins at each issue from 12:00 on the day before."""
    timeline = read(name="issue_timeline", results_dir=results_dir).with_columns(
        hour=pl.col("publish_time").dt.hour().cast(pl.Float64)
        + pl.col("publish_time").dt.minute() / 60.0
        + pl.col("publish_time").dt.second() / 3600.0
    )
    panels: list[alt.LayerChart] = []
    mirrored = 0
    large = 0
    late_steps: list[tuple[datetime, float]] = []
    ndf_moves: list[float] = []
    for index, (day, notice) in enumerate(MORNING_NOTICES.items()):
        frame = timeline.filter(pl.col("notice_id") == notice).sort("publish_time")
        steps = frame.with_columns(
            d_tsdf=pl.col("tsdf_mean").diff(), d_margin=pl.col("melngc_mean").diff()
        ).filter(pl.col("d_tsdf").abs() > BIG_STEP_MW)
        mirrored_here = steps.filter(
            (pl.col("d_tsdf") + pl.col("d_margin")).abs()
            < MIRROR_TOLERANCE * pl.col("d_tsdf").abs()
        )
        large += steps.height
        mirrored += mirrored_here.height
        quiet = frame.with_columns(
            d_margin=pl.col("melngc_mean").diff(),
            d_tsdf=pl.col("tsdf_mean").diff(),
            d_ndf=pl.col("ndf_mean").diff(),
        ).filter(
            (pl.col("d_margin") < -LATE_STEP_MW) & (pl.col("d_tsdf") == 0) & (pl.col("d_ndf") == 0)
        )
        late_steps.extend(quiet.select("publish_time", "d_margin").iter_rows())
        ndf_moves.append(frame["ndf_mean"][-1] - frame["ndf_mean"][0])
        long = (
            frame.select(
                "hour",
                *[
                    pl.col(column).alias(label)
                    for column, label, _ in TIMELINE_SERIES
                    if column != "lolp_dm_mean"
                ],
                pl.col("lolp_dm_mean").alias("De-rated margin"),
            )
            .unpivot(index="hour", variable_name="series", value_name="mw")
            .drop_nulls()
        )
        scale_colour = alt.Scale(
            domain=[label for _, label, _ in TIMELINE_SERIES],
            range=[colour for _, _, colour in TIMELINE_SERIES],
        )
        lines = (
            alt.Chart(long)
            .mark_line(interpolate="step-after", strokeWidth=2.5)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X(
                    "hour:Q",
                    scale=alt.Scale(domain=[12, 24]),
                    axis=alt.Axis(
                        values=list(range(12, 25, 2)),
                        title="Publication hour on the day before the notice day (UTC)",
                    ),
                ),
                y=alt.Y(
                    "mw:Q",
                    scale=alt.Scale(domain=[8000, 46000]),
                    axis=alt.Axis(title="Megawatts", format=",.0f"),
                ),
                color=alt.Color("series:N", scale=scale_colour, legend=None),
            )
        )
        step_marks = steps.select("hour", "publish_time").with_columns(
            text=pl.col("publish_time").dt.strftime("%H:%M"),
            top=pl.lit(45000.0),
            order=pl.int_range(pl.len()).clip(upper_bound=1),
        )
        rules = (
            alt.Chart(step_marks)
            .mark_rule(color="#444444", strokeDash=[2, 3], strokeWidth=1)
            .encode(x="hour:Q")  # ty: ignore[missing-attribute]
        )
        labels = alt.layer(
            *[
                alt.Chart(step_marks.filter(pl.col("order") == order))
                .mark_text(align=align, dx=dx, fontSize=10, color=COLOUR_TEXT)
                .encode(x="hour:Q", y="top:Q", text="text:N")  # ty: ignore[missing-attribute]
                for order, align, dx in ((0, "right", -3), (1, "left", 3))
            ]
        )
        cutoff_hour = float(frame.filter(pl.col("arrivals") == "cutoff")["hour"][0])
        cutoff = (
            alt.Chart(pl.DataFrame({"hour": [cutoff_hour]}))
            .mark_rule(color="#444444", strokeDash=list(DASH), strokeWidth=1.5)
            .encode(x="hour:Q")  # ty: ignore[missing-attribute]
        )
        step_text = "; ".join(
            f"at {row['publish_time']:%H:%M} the transmission demand forecast moved "
            f"{row['d_tsdf']:+,.0f} MW and the indicated margin {row['d_margin']:+,.0f} MW"
            for row in steps.iter_rows(named=True)
        )
        panels.append(
            alt.layer(lines, rules, labels, cutoff).properties(  # ty: ignore[invalid-argument-type]
                width=WIDTH,
                height=230,
                title=panel_title(
                    text=f"{'AB'[index]}: Forecast for {day:%-d} December ({notice}); {step_text}"
                ),
            )
        )
    title = claim_or(
        holds=large > 0 and mirrored >= large - 1,
        finding=(
            "In the issues where the transmission demand forecast stepped up by more than 1,000 "
            f"MW, the indicated margin stepped down by about the same amount in {mirrored} of "
            f"{large} cases"
        ),
        descriptive=(
            "The forecasts and margins at each issue between 12:00 on the day before and the notice"
        ),
    )
    late_text = (
        "The indicated margin also stepped down by "
        + " and ".join(
            f"{-step:,.0f} MW at {time:%H:%M} on {time.day} December" for time, step in late_steps
        )
        + " (the afternoons before the notice days), with no step in either demand forecast."
        if late_steps
        else ""
    )
    subtitle = (
        "Each line is the mean over the notice window of 07:00 to 12:00 of the value in the "
        "latest published issue, from 12:00 on the day before to the notice cutoff (dashed "
        "line). The indicated margin and the transmission demand forecast are published "
        "together with the demand forecast; the de-rated margin is published separately, about "
        "5 minutes after each half-hour. The dotted lines mark the issues in which the "
        "transmission "
        f"demand forecast moved by more than {BIG_STEP_MW:,.0f} MW. The national demand forecast "
        f"changed by {ndf_moves[0]:+,.0f} and {ndf_moves[1]:+,.0f} MW over the period, so the "
        "transmission demand forecast minus the national demand forecast carries the rise. A "
        "step up in the transmission demand forecast and an equal step down in the indicated "
        "margin in the same issue is what exports scheduled after noon "
        "would produce, and the published data cannot show whether declared generation also "
        "changed. "
        + late_text
        + " Post hoc and descriptive: this figure was drawn after the main contrasts, and "
        "no contrast was planned for it. Contains BMRS data © Elexon Limited copyright and "
        "database right 2026."
    )
    entries = [Entry("line", colour, label) for _, label, colour in TIMELINE_SERIES] + [
        Entry("dashed", "#444444", "The notice cutoff")
    ]
    return Figure(
        "fig-06-issue-timeline",
        assemble(panels=panels, title=title, subtitle=subtitle, entries=entries),
        title,
        subtitle,
    )


def figure_7(*, results_dir: Path) -> Figure:
    """Figure 7: the five November notice days against 7 and 8 December."""
    part_e = read(name="part_e", results_dir=results_dir)
    days = [*NOVEMBER_DAYS, DEC7, DEC8]
    colours = {
        **dict.fromkeys(NOVEMBER_DAYS, COLOUR_NOVEMBER),
        DEC7: COLOUR_DEC7,
        DEC8: COLOUR_DEC8,
    }
    records: list[dict] = []
    percent_of: dict[tuple[str, date], float] = {}
    sizes: list[int] = []
    error_sizes: list[int] = []
    band_sizes: list[int] = []
    error_band: list[int] = []
    for index, (metric, _label, _note) in enumerate(FIGURE_6_ROWS):
        for day in days:
            rows = part_e.filter((pl.col("day") == day) & (pl.col("metric") == metric))
            if rows.height == 1 and rows["M_both"].item() is None:
                continue
            if rows.height != 1:
                message = f"Expected one part_e row for {day} {metric}, found {rows.height}."
                raise ValueError(message)
            row = rows.row(0, named=True)
            percent = rank_percent(row=row, below="n_below_both", size="M_both")
            percent_of[(metric, day)] = percent
            (error_sizes if metric == "wind_err_mean" else sizes).append(row["M_both"])
            (error_band if metric == "wind_err_mean" else band_sizes).append(row["M_band"])
            records.append(
                {
                    "row": index,
                    "percent": percent,
                    "colour": colours[day],
                    "text": f"{day.day} {day:%b}" if day in NOVEMBER_DAYS else "",
                }
            )
    windows = {
        day: part_e.filter((pl.col("day") == day) & (pl.col("metric") == "windfor_mean"))[
            "window"
        ].item()
        for day in (DEC7, DEC8)
    }
    wind_error_dec8 = float(
        part_e.filter((pl.col("day") == DEC8) & (pl.col("metric") == "wind_err_mean"))[
            "value"
        ].item()
    )
    n_band = f"{min(band_sizes)} to {max(band_sizes)}"
    n_band_all = f"{min(sizes)} to {max(sizes)}"
    n_error_band = f"{min(error_band)} to {max(error_band)}"
    n_error = f"{min(error_sizes)} to {max(error_sizes)}"
    november_low_wind = sum(
        percent_of[("windfor_mean", day)] < SIGNIFICANT_RANK_PERCENT for day in NOVEMBER_DAYS
    )
    december_low = all(
        percent_of[(metric, day)] < SIGNIFICANT_RANK_PERCENT
        for metric in ("windfor_mean", "lolp_dm_min")
        for day in (DEC7, DEC8)
    )
    title = claim_or(
        holds=november_low_wind <= 1 and december_low,
        finding=(
            "The two December notice days differed from the five November notice days: a low wind "
            "forecast accompanied one November notice day only, while both December mornings "
            "combined a low wind forecast with a low de-rated margin"
        ),
        descriptive="Where 7 and 8 December sit among the five November notice days",
    )
    subtitle = (
        f"Each dot is the mean over that day's notice window, ranked against {n_band} comparison "
        f"days since November 2025 for the first four rows and {n_error_band} since November "
        "2023 for the wind forecast error, plus the November notice days other than the one "
        f"ranked ({n_band_all} and {n_error} days in all); read at 12:00 on the day before (the "
        "de-rated margin at 13:00). The count differs a little between inputs, because a day "
        "without a value is "
        "dropped from that input's band (27 November has no wind outturn). Smaller means less "
        "(less wind, less margin, less demand). With only five November notice days and two "
        "December notice days, "
        "a pattern here is a description and not a test. "
        f"Each day is ranked over its own notice window: 7 December {windows[DEC7]} and 8 "
        f"December {windows[DEC8]} (a wind error of {wind_error_dec8:,.0f} MW), so the "
        "November days are not all compared over 07:00 to 12:00. Planned contrast (e) for the "
        "comparison with November, including the wind-forecast-error row. Contains BMRS data © "
        "Elexon Limited copyright and database right 2026."
    )
    panel = rank_panel(
        labels=[row[1] for row in FIGURE_6_ROWS],
        dots=pl.DataFrame(records),
        notes=[row[2] for row in FIGURE_6_ROWS],
        band=(MIDDLE_LOW_PERCENT, MIDDLE_HIGH_PERCENT),
        x_title="Share of comparison days that the value exceeds (percent)",
        height_per_row=56,
        tiers=3,
    )
    entries = [
        Entry("bigdot", COLOUR_NOVEMBER, "A notice day in November 2026, with its date beside it"),
        Entry("bigdot", COLOUR_DEC7, "7 December 2026"),
        Entry("bigdot", COLOUR_DEC8, "8 December 2026"),
        Entry("band", COLOUR_BAND, "Middle 80% of the comparison days (10 to 90 percent)"),
        Entry("dashed", "#444444", "Median (50 percent)"),
    ]
    return Figure(
        "fig-07-november-notices",
        assemble(panels=[panel], title=title, subtitle=subtitle, entries=entries),
        title,
        subtitle,
    )


GROUP_ORDER: Final[tuple[str, ...]] = (
    "ALL",
    "RTE",
    "Elia",
    "TenneT",
    "Statnett",
    "Energinet",
    "EirGrid",
    "SONI",
)
REQUEST_DROP_MW: Final[tuple[float, float]] = (-600.0, -400.0)
WINDOW_PANEL_TITLES: Final[dict[str, str]] = {
    "12:30-14:00": "First request window, 12:30 to 14:00 on 7 December",
    "17:00-18:00": "Second request window, 17:00 to 18:00 on 7 December",
}


def figure_8(*, results_dir: Path) -> Figure:
    """Figure 8: the change in net flow by neighbouring system operator in the two windows."""
    steps = read(name="part_d_steps", results_dir=results_dir)
    matches = steps.filter(pl.col("within_100_of_minus_500"))
    satisfied = steps.filter(pl.col("satisfies_rule"))
    panels: list[alt.LayerChart] = []
    scale_x = alt.Scale(domain=[-1900, 1800])
    for window, panel in WINDOW_PANEL_TITLES.items():
        frame = (
            steps.filter(pl.col("window") == window)
            .with_columns(
                label=pl.col("group").replace({"ALL": "All interconnectors"}),
                n_larger_drop=pl.col("n_above"),
                text=pl.when(pl.col("step_mw") > 0)
                .then(
                    pl.format(
                        "a larger rise than on {} of {} comparison days",
                        pl.col("n_below"),
                        pl.col("M"),
                    )
                )
                .when(pl.col("step_mw") < 0)
                .then(
                    pl.format(
                        "a larger drop than on {} of {} comparison days",
                        pl.col("n_above"),
                        pl.col("M"),
                    )
                )
                .otherwise(pl.lit("no change")),
            )
            .with_columns(
                order=pl.col("group").replace_strict({g: i for i, g in enumerate(GROUP_ORDER)})
            )
        )
        order = frame.sort("order")["label"].to_list()
        y_axis = alt.Axis(title=None, labelLimit=150, labelFontSize=11)
        y = alt.Y("label:N", sort=order, axis=y_axis)
        x_axis = alt.Axis(
            title="Change in net flow into GB over the window (MW; negative means less import)",
            grid=True,
        )
        request = (
            alt.Chart(pl.DataFrame({"lo": [REQUEST_DROP_MW[0]], "hi": [REQUEST_DROP_MW[1]]}))
            .mark_rect(color=ocf.DATA_SKY_LIGHT, opacity=0.6)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("lo:Q", scale=scale_x, axis=x_axis),
                x2="hi:Q",
                y=alt.value(0),
                y2=alt.value(28 * len(order)),
            )
        )
        zero = (
            alt.Chart(pl.DataFrame({"x": [0.0]}))
            .mark_rule(color="#444444", strokeDash=list(DASH), strokeWidth=1.5)
            .encode(x=alt.X("x:Q", scale=scale_x, axis=x_axis))  # ty: ignore[missing-attribute]
        )
        bars = (
            alt.Chart(frame)
            .mark_rule(color="#8C8C8C", strokeWidth=5)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("band_p2_5:Q", scale=scale_x, axis=x_axis), x2="band_p97_5:Q", y=y
            )
        )
        caps = (
            alt.Chart(
                frame.unpivot(on=["band_p2_5", "band_p97_5"], index=["label"], value_name="x")
            )
            .mark_tick(color="#8C8C8C", thickness=2, size=12)
            .encode(x=alt.X("x:Q", scale=scale_x, axis=x_axis), y=y)  # ty: ignore[missing-attribute]
        )
        dots = (
            alt.Chart(frame)
            .mark_point(filled=True, size=SUBJECT_DOT_SIZE, color=COLOUR_DEC7, stroke="white")
            .encode(x=alt.X("step_mw:Q", scale=scale_x, axis=x_axis), y=y)  # ty: ignore[missing-attribute]
        )
        notes = (
            alt.Chart(frame)
            .mark_text(align="left", dx=8, fontSize=9, color=COLOUR_TEXT, dy=-10)
            .encode(x=alt.X("step_mw:Q", scale=scale_x, axis=x_axis), y=y, text="text:N")  # ty: ignore[missing-attribute]
        )
        panels.append(
            alt.layer(request, zero, bars, caps, dots, notes).properties(  # ty: ignore[invalid-argument-type]
                width=WIDTH, height=28 * len(order), title=panel_title(text=panel)
            )
        )
    n_tests = steps.height
    chance = 1 - 0.975**n_tests
    first_total = steps.filter(
        (pl.col("group") == "ALL") & (pl.col("window") == "12:30-14:00")
    ).row(0, named=True)
    big_drops = steps.filter(pl.col("band_min") < REQUEST_DROP_MW[0]).height
    cannot_rank = steps.filter(pl.col("band_min") < -500.0).height
    drop_text = (
        f"In {big_drops} of {steps.height} rows at least one comparison day's drop exceeds 600 MW, "
        "so even an exact 500 MW drop could not rank beyond every comparison day"
        if big_drops == cannot_rank
        else (
            f"In {big_drops} of {steps.height} rows at least one comparison day's drop exceeds "
            f"600 MW, and in {cannot_rank} of {steps.height} an exact 500 MW drop could not rank "
            "beyond every comparison day"
        )
    )
    matched = " ".join(
        f"{row['group']}'s flow in the {row['window']} window changed by {row['step_mw']:,.0f} "
        f"megawatts, within 100 megawatts of a 500 megawatt drop; its drop was larger than on "
        f"{row['n_above']} of {row['M']} comparison days. It is one of {n_tests} group-window "
        f"tests, so results near a 2.5 percent tail are not surprising (the chance of at least "
        f"one is about {chance:.0%})."
        for row in matches.filter(pl.col("group") != "ALL").iter_rows(named=True)
    )
    title = claim_or(
        holds=satisfied.height == 0,
        finding=(
            "No single neighbouring system operator's flow dropped by about 500 MW in both "
            "windows, so the public flow data do not identify who asked"
        ),
        descriptive=(
            "Net flow by neighbouring system operator in the two emergency-assistance windows"
        ),
    )
    subtitle = (
        "On 7 December 2026 a neighbouring system operator asked NESO for emergency assistance, "
        "twice. Both requests were for 500 MW and neither names the operator. The first was "
        "published after its window ended and the second, at 17:49, during its window. A request "
        "should lower GB's net import. Change in net flow over each window, in megawatts, with "
        "interconnectors grouped by the operator at the far end of each. A positive change means "
        "more power flowing into GB. In the first window the total change was "
        f"{first_total['step_mw']:+,.0f} MW, the opposite sign to a request, and within the "
        f"comparison range (a larger rise occurred on {first_total['n_above']} of "
        f"{first_total['M']} days). Flows are "
        "the half-hourly interconnector outturn that BMRS publishes and say what flowed, not "
        "why. Many flows change by hundreds of megawatts in an hour for ordinary "
        "market reasons, and some operators connect to GB through two or more interconnectors "
        "(RTE: IFA, IFA2, and ElecLink). "
        + drop_text
        + " (the rows are 8 groups, all interconnectors together being one, in 2 windows). "
        "The figure does not say which operator made either "
        "request. Each dot is ranked against that window's comparison days (all of them, not "
        "only the nearest in temperature). "
        + matched
        + " Planned contrast (d); the test result is reported in the text. Contains BMRS data "
        "© Elexon Limited copyright and database right 2026."
    )
    entries = [
        Entry("bigdot", COLOUR_DEC7, "7 December 2026"),
        Entry("capbar", "#8C8C8C", "Middle 95% of the same window on the comparison days"),
        Entry(
            "band", ocf.DATA_SKY_LIGHT, "Drop of 400 to 600 MW, the size of the published request"
        ),
        Entry("dashed", "#444444", "No change"),
    ]
    return Figure(
        "fig-08-interconnector-steps",
        assemble(panels=panels, title=title, subtitle=subtitle, entries=entries),
        title,
        subtitle,
    )


def figure_9(*, results_dir: Path) -> Figure:
    """Figure 9: the temperatures of the comparison days and of the notice days."""
    all_days = read(name="band_day_temperature", results_dir=results_dir)
    temperature = all_days.filter(~pl.col("is_notice_day")).with_columns(
        near7=pl.col("is_nearest_40_to_dec7"), near8=pl.col("is_nearest_40_to_dec8")
    )
    notice_temperature = all_days.filter(pl.col("is_notice_day"))
    sets_table = read(name="nearest40_sets", results_dir=results_dir)
    gaps = {
        day: float(sets_table.filter(pl.col("target_day") == day)["max_gap_c"].item())
        for day in (DEC7, DEC8)
    }
    error_ranks = read(name="part_c_error_ranks", results_dir=results_dir)
    error_gaps = {
        day: float(
            rank_row(
                ranks=error_ranks, subject=notice, metric="wind_err_mean", window=MORNING_WINDOW
            )["max_gap_c"]
        )
        for day, notice in REISSUED_MORNING_NOTICES.items()
    }
    bias = read(name="temperature_bias", results_dir=results_dir)
    rms = float(bias["rms_c"][0])
    ranges = {
        day: temperature.filter(pl.col(column))["temperature_c"]
        for day, column in ((DEC7, "near7"), (DEC8, "near8"))
    }
    shade = temperature.with_columns(
        kind=pl.when(pl.col("near7") & pl.col("near8"))
        .then(pl.lit("both"))
        .when(pl.col("near7"))
        .then(pl.lit("dec7"))
        .when(pl.col("near8"))
        .then(pl.lit("dec8"))
        .otherwise(pl.lit("other")),
        y=pl.lit(0.0),
    )
    jittered = np.concatenate([jitter(count=shade.height)])
    shade = shade.with_columns(y=pl.Series(jittered))
    notice_dots = notice_temperature.select(
        x=pl.col("temperature_c"),
        colour=pl.when(pl.col("day") == DEC7)
        .then(pl.lit(COLOUR_DEC7))
        .when(pl.col("day") == DEC8)
        .then(pl.lit(COLOUR_DEC8))
        .otherwise(pl.lit(COLOUR_NOVEMBER)),
        text=pl.when(pl.col("day").is_in([DEC7, DEC8]))
        .then(pl.col("day").dt.strftime("%-d %b") + pl.lit(" (forecast)"))
        .otherwise(pl.col("day").dt.strftime("%-d %b")),
        y=pl.lit(1.0),
    )
    notice_dots = notice_dots.sort("x").with_columns(
        tier=(pl.int_range(pl.len()) % 4).cast(pl.Int64)
    )
    scale_x = alt.Scale(domain=[-2, 15])
    x_axis = alt.Axis(title="Daily mean GB temperature (degrees Celsius)", grid=True)
    scale_y = alt.Scale(domain=[-1.0, 3.2])
    base_colours = {"other": "#D0D0D0", "dec7": "#8C8C8C", "dec8": "#8C8C8C", "both": "#8C8C8C"}
    outlines = {"other": None, "dec7": COLOUR_DEC7, "dec8": COLOUR_DEC8, "both": "#000000"}
    layers: list[alt.Chart] = []
    for kind in ("other", "dec7", "dec8", "both"):
        subset = shade.filter(pl.col("kind") == kind)
        if subset.is_empty():
            continue
        layers.append(
            alt.Chart(subset)
            .mark_point(
                filled=True,
                size=COMPARISON_DOT_SIZE + 10,
                color=base_colours[kind],
                stroke=outlines[kind],
                strokeWidth=2 if outlines[kind] else 0,
            )
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("temperature_c:Q", scale=scale_x, axis=x_axis),
                y=alt.Y("y:Q", scale=scale_y, axis=None),
            )
        )
    layers.append(
        alt.Chart(notice_dots)
        .mark_point(filled=True, size=SUBJECT_DOT_SIZE, stroke="white")
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("x:Q", scale=scale_x, axis=x_axis),
            y=alt.Y("y:Q", scale=scale_y, axis=None),
            color=alt.Color("colour:N", scale=None),
        )
    )
    for tier, dy in enumerate((-14, -27, -40, -53)):
        layers.append(
            alt.Chart(notice_dots.filter(pl.col("tier") == tier))
            .mark_text(dy=dy, fontSize=10, color=COLOUR_TEXT)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("x:Q", scale=scale_x, axis=x_axis),
                y=alt.Y("y:Q", scale=scale_y, axis=None),
                text="text:N",
            )
        )
    strip = alt.layer(*layers).properties(
        width=WIDTH,
        height=130,
        title=panel_title(
            text=(
                f"40 nearest 7 December: {ranges[DEC7].min():.1f} to {ranges[DEC7].max():.1f} "
                f"degrees; 40 nearest 8 December: {ranges[DEC8].min():.1f} to "
                f"{ranges[DEC8].max():.1f} degrees"
            )
        ),
    )
    over_time = (
        alt.Chart(shade)
        .mark_point(filled=True, size=COMPARISON_DOT_SIZE, color="#A8A8A8")
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("day:T", axis=alt.Axis(title="Date", format="%b %Y")),
            y=alt.Y(
                "temperature_c:Q",
                scale=alt.Scale(zero=False),
                axis=alt.Axis(title="Daily mean GB temperature (degrees Celsius)"),
            ),
        )
        .properties(width=WIDTH, height=120, title=panel_title(text="The same days against date"))
    )
    title = (
        f"The 40 comparison days nearest in temperature to 7 and 8 December are within "
        f"{gaps[DEC7]:.1f} and {gaps[DEC8]:.1f} degrees of them, so the comparison is between "
        "days of similar temperature"
    )
    subtitle = (
        "Daily mean temperature in Great Britain, population-weighted over 12 points, one per "
        "region and two in Scotland "
        "(approximate weights from Office for National Statistics mid-2022 estimates), for the "
        "weekdays from November to February in the winters 2023/24 to 2025/26 and from 1 "
        "November to 4 December 2026, without holidays, 24 December to 1 January, or any notice "
        "day. The two December "
        "notice days use the temperature forecast issued two days earlier, because the observed "
        "temperature (ERA5, the European Centre for Medium-Range Weather Forecasts' "
        f"reconstruction of past weather) was not yet published. The forecast differs from ERA5 "
        f"by {rms:.2f} degrees (root mean square) on days with both. The other notice days use "
        "ERA5. The circles mark the sets used for the level comparisons. "
        " The forecast-error comparisons use their own sets of the "
        "40 nearest days among days with a forecast temperature, whose largest gaps are at most "
        f"{error_gaps[DEC7]:.2f} and {error_gaps[DEC8]:.2f} degrees. Method check, no contrast. "
        "Temperature: Open-Meteo (ERA5 reanalysis and Previous Runs), CC BY 4.0."
    )
    entries = [
        Entry("dot", "#D0D0D0", "A comparison day"),
        Entry(
            "ring",
            "#8C8C8C",
            "One of the 40 comparison days nearest in temperature to 7 December",
            COLOUR_DEC7,
        ),
        Entry(
            "ring", "#8C8C8C", "One of the 40 comparison days nearest to 8 December", COLOUR_DEC8
        ),
        Entry("ring", "#8C8C8C", "Among the 40 nearest to both days", "#000000"),
        Entry("bigdot", COLOUR_NOVEMBER, "A notice day in November 2026"),
        Entry("bigdot", COLOUR_DEC7, "7 December 2026"),
        Entry("bigdot", COLOUR_DEC8, "8 December 2026"),
    ]
    return Figure(
        "fig-09-comparison-days",
        assemble(panels=[strip, over_time], title=title, subtitle=subtitle, entries=entries),
        title,
        subtitle,
    )


# ---------------------------------------------------------------------------------------------
# Writing.
# ---------------------------------------------------------------------------------------------


def save(*, figure: Figure, output_dir: Path, docs_dir: Path | None) -> None:
    """Write the figure's SVG, optimise it with svgo, write a PNG preview, and copy the SVG."""
    svg = output_dir / f"{figure.name}.svg"
    figure.chart.save(svg)
    subprocess.run([*SVGO, str(svg)], check=True)
    figure.chart.save(output_dir / f"{figure.name}.png", scale_factor=2)
    print(f"{svg}: {svg.stat().st_size / 1000:.0f} KB")
    if docs_dir is not None:
        docs_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(svg, docs_dir / svg.name)


def write_figtext(*, figures: Sequence[Figure], path: Path) -> None:
    """Write every figure's filled-in title and subtitle to a markdown file for review."""
    lines = ["# Figure text as drawn", ""]
    for figure in figures:
        lines += [f"## {figure.name}", "", f"**Title.** {figure.title}", "", figure.subtitle, ""]
    path.write_text("\n".join(lines))


def main() -> None:
    """Draw every figure."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--docs-dir", type=Path, default=None)
    parser.add_argument("--figtext-path", type=Path, default=None)
    parser.add_argument("--only", type=int, nargs="*", default=None, help="Figure numbers to draw.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    builders = (
        figure_1,
        figure_2,
        figure_3,
        figure_4,
        figure_5,
        figure_6,
        figure_7,
        figure_8,
        figure_9,
    )
    figures = [
        builder(results_dir=args.results_dir)
        for number_, builder in enumerate(builders, start=1)
        if args.only is None or number_ in args.only
    ]
    for figure in figures:
        save(figure=figure, output_dir=args.output_dir, docs_dir=args.docs_dir)
    if args.figtext_path is not None:
        write_figtext(figures=figures, path=args.figtext_path)


if __name__ == "__main__":
    main()
