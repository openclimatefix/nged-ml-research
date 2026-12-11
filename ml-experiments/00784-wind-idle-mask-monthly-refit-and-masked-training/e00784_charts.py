"""Experiment 784: the charts of the development-block scores and of one example refit.

Draws four SVG charts into `docs/ml-experiments/00784-<slug>/`: the contrasts of arms Z and D
against arm R, the contrasts farm by farm, the forecasts of arms R and Z on one 14-day run, and the
training and stopping loss of arms R, Z, and D at one refit.

**The farms carry only an anonymised label.** `E00784_LABEL_SEED` holds the private seed that
shuffles `WIND_SITE_LABELS` over the farms. The script reads the seed from the environment, never
writes it to a file, and never prints it. A chart carries no calendar date and no farm identifier.

    E00784_LABEL_SEED=<private integer> \
        PYTHONPATH=<the three experiment folders, as in `e00784_score.py`> \
        uv run --no-sync python ml-experiments/00784-*/e00784_charts.py
"""

import json
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, NamedTuple

import altair as alt
import e00784_score as score
import plotting.ocf_theme as ocf
import polars as pl
from studies.anonymise import WIND_SITE_LABELS, site_labels_for
from studies.sources import ML_EXPERIMENTS_DATA_DIR

from studies import charts

SLUG: Final[str] = "00784-wind-idle-mask-monthly-refit-and-masked-training"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG
REPORT: Final[Path] = DATA_DIR / "scores" / "report_dev.json"
OUT_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "docs" / "ml-experiments" / SLUG
SEED_ENV: Final[str] = "E00784_LABEL_SEED"

INTERNAL_SITE_NUMBER: Final[dict[int, int]] = {6: 1, 4: 2, 5: 3}
"""The number in each farm's internal site label (`W1`, `W2`, `W3`) from its identifier."""

EXAMPLE_REFIT: Final[str] = "2026-03-01"
EXAMPLE_SEED: Final[int] = 100
EXAMPLE_DAYS: Final[int] = 14
DAY_AHEAD_DAYS: Final[int] = 2
HOURS_PER_DAY: Final[int] = 24

ARMS: Final[tuple[str, ...]] = ("Z", "D")
ARM_NAMES: Final[dict[str, str]] = {
    "R": "Arm R (trains on raw power)",
    "Z": "Arm Z (flagged idle half-hours train as zero)",
    "D": "Arm D (flagged half-hours dropped)",
}
ARM_SHORT: Final[dict[str, str]] = {"R": "Arm R", "Z": "Arm Z", "D": "Arm D"}
ARM_COLOURS: Final[dict[str, str]] = {
    "R": ocf.DATA_BLUE,
    "Z": ocf.BRAND_ORANGE,
    "D": ocf.DATA_GREEN,
}
"""Data Blue, Brand Orange, and Data Green: all main data colours of OCF's brand guidelines.

Under protanopia, deuteranopia, and tritanopia, the closest pair (Brand Orange and Data Green) stays
39 CIELAB units apart in a simulation with Machado's matrices. Data Purple is not used because it
sits 7 units from Data Blue under deuteranopia.
"""
ARM_DASH: Final[dict[str, tuple[int, ...]]] = {"R": (1, 0), "Z": (1, 0), "D": (6, 3)}
"""The dash of each arm's line, a backup to colour that only the loss curves need."""

READING_COLOUR: Final[str] = ocf.BLACK_1
FLAG_COLOUR: Final[str] = ocf.DATA_PURPLE
RULE_COLOUR: Final[str] = ocf.BLACK_1
STRIPE_COLOUR: Final[str] = "#EDEDED"
BAND_OPACITY: Final[float] = 0.2
DOT_SIZE: Final[int] = 60
INTERVAL_WIDTH: Final[int] = 2
LINE_WIDTH: Final[float] = 1.8
LANE_OFFSET: Final[float] = 0.17
ROW_PX: Final[int] = 44
HEADER_ROWS: Final[float] = 0.55
"""Extra height above the first row, in rows, for the label of the zero rule."""
HEADER_PX: Final[float] = ROW_PX * HEADER_ROWS

GATE: Final[float] = -0.03
HARM: Final[float] = 0.02
GUARD: Final[float] = 0.05
GATE_DASH: Final[tuple[int, ...]] = (6, 3)
HARM_DASH: Final[tuple[int, ...]] = (2, 3)
GUARD_DASH: Final[tuple[int, ...]] = (6, 3)

Y_SCALE: Final = alt.Scale(domain=[0, 100], nice=False)
"""The y scale of the forecast panels: percent of capacity."""

KEY_FONT_PX: Final[int] = 11
KEY_CHAR_PX: Final[float] = 5.6
KEY_ROW_PX: Final[int] = 18
KEY_GLYPH_PX: Final[int] = 26
KEY_GAP_PX: Final[int] = 16
KEY_DOT_SIZE: Final[int] = 60

LABEL_PX: Final[int] = 135
SIDE_PLOT_PX: Final[int] = charts.CONTENT_WIDTH_PX - LABEL_PX - 12
"""The plot width of a chart whose y axis carries long row labels."""
TIME_PLOT_PX: Final[int] = charts.CONTENT_WIDTH_PX - 70
"""The plot width of a chart whose y axis carries a number."""

ROW_SET_LABELS: Final[dict[str, list[str]]] = {
    "cleaned_zero": ["Cleaned-zero rows"],
    "unflagged": ["Unflagged rows"],
    "raw": ["Raw rows"],
    "cz_flagged": ["Flagged part of the", "cleaned-zero gain"],
}


ContrastTable = dict[str, dict[str, float]]
"""The report's contrasts: each key's point estimate, interval ends, and number of blocks."""


class Glyph(NamedTuple):
    """One entry of a key: a sample of a mark, drawn as the mark is drawn, and its label."""

    kind: str
    """One of `dotbar`, `dotcap`, `line`, `vline`, `diamond`, `dot`, or `swatch`."""
    label: str
    colour: str = RULE_COLOUR
    dash: tuple[int, ...] = (1, 0)
    opacity: float = 1.0
    stroke: float = LINE_WIDTH


def farm_labels() -> dict[int, str]:
    """Return each wind farm's anonymised label, shuffled by the private seed.

    Returns:
        The label for each of the three time series identifiers.

    Raises:
        RuntimeError: If `E00784_LABEL_SEED` is not set.
    """
    seed = os.environ.get(SEED_ENV)
    if seed is None:
        msg = f"Set {SEED_ENV} to the private integer that shuffles the farm labels."
        raise RuntimeError(msg)
    by_number = site_labels_for(
        eligible_ids=sorted(INTERNAL_SITE_NUMBER.values()),
        labels=WIND_SITE_LABELS,
        seed=int(seed),
    )
    return {ts_id: by_number[number] for ts_id, number in INTERNAL_SITE_NUMBER.items()}


def key_row(*, rows: list[list[Glyph]], width_px: int) -> alt.LayerChart:
    """Return a key of glyphs, each drawn as the mark it explains, one list of glyphs per row.

    Args:
        rows: The glyphs of each row of the key.
        width_px: The width of the key's frame.

    Returns:
        A layered chart that sits above the panels.
    """
    anchor = pl.DataFrame({"x": [0]})
    layers = []
    for row_index, row in enumerate(rows):
        y = KEY_ROW_PX * (row_index + 0.5)
        x = 0.0
        for glyph in row:
            width = KEY_GLYPH_PX if glyph.kind != "vline" else 10
            mid = x + width / 2
            base = alt.Chart(anchor)  # ty: ignore[missing-attribute]
            if glyph.kind in ("dotbar", "dotcap", "line"):
                layers.append(
                    base.mark_rule(
                        color=glyph.colour,
                        strokeWidth=glyph.stroke,
                        strokeDash=list(glyph.dash),
                        aria=False,
                    ).encode(x=alt.value(x), x2=alt.value(x + width), y=alt.value(y))  # ty: ignore[missing-attribute]
                )
            if glyph.kind == "dotcap":
                layers.append(
                    base.mark_rule(color=glyph.colour, strokeWidth=glyph.stroke, aria=False).encode(  # ty: ignore[missing-attribute]
                        x=alt.value(x + width),
                        y=alt.value(y - 4),
                        y2=alt.value(y + 4),
                    )
                )
            if glyph.kind in ("dotbar", "dotcap", "dot", "diamond"):
                layers.append(
                    base.mark_point(  # ty: ignore[missing-attribute]
                        shape="diamond" if glyph.kind == "diamond" else "circle",
                        filled=True,
                        size=KEY_DOT_SIZE,
                        color=glyph.colour,
                        aria=False,
                    ).encode(x=alt.value(mid if glyph.kind != "dotcap" else x), y=alt.value(y))
                )
            if glyph.kind == "vline":
                layers.append(
                    base.mark_rule(
                        color=glyph.colour,
                        strokeWidth=glyph.stroke,
                        strokeDash=list(glyph.dash),
                        aria=False,
                    ).encode(  # ty: ignore[missing-attribute]
                        x=alt.value(mid),
                        y=alt.value(y - KEY_ROW_PX / 2 + 2),
                        y2=alt.value(y + KEY_ROW_PX / 2 - 2),
                    )
                )
            if glyph.kind == "swatch":
                layers.append(
                    base.mark_rect(color=glyph.colour, opacity=glyph.opacity, aria=False).encode(  # ty: ignore[missing-attribute]
                        x=alt.value(x),
                        x2=alt.value(x + width),
                        y=alt.value(y - KEY_ROW_PX / 2 + 4),
                        y2=alt.value(y + KEY_ROW_PX / 2 - 4),
                    )
                )
            label_x = x + width + 6
            layers.append(
                base.mark_text(  # ty: ignore[missing-attribute]
                    align="left",
                    baseline="middle",
                    fontSize=KEY_FONT_PX,
                    color=ocf.BLACK_1,
                    aria=False,
                ).encode(x=alt.value(label_x), y=alt.value(y), text=alt.value(glyph.label))
            )
            x = label_x + KEY_CHAR_PX * len(glyph.label) + KEY_GAP_PX
    return alt.layer(*layers).properties(width=width_px, height=KEY_ROW_PX * len(rows))  # ty: ignore[invalid-explicit-return]


def assemble(
    *,
    key: alt.LayerChart,
    panels: Sequence[alt.LayerChart | alt.FacetChart],
    title: str,
    subtitle: list[str],
) -> alt.VConcatChart:
    """Stack the key and the panels under a title and a subtitle wrapped to the page width.

    Args:
        key: The key of the marks.
        panels: The panels, one above the other.
        title: The finding, which may need two lines.
        subtitle: The paragraphs that say what is plotted, in what unit, and for which rows.

    Returns:
        The finished chart.
    """
    caption = alt.TitleParams(
        charts.wrapped(text=title, width=90),
        subtitle=[line for text in subtitle for line in charts.wrapped(text=text)],
        anchor="start",
        offset=12,
        subtitleColor=ocf.BLACK_1,
        subtitlePadding=6,
    )
    return (
        alt.vconcat(key, *panels, spacing=18).properties(title=caption).configure_view(stroke=None)  # ty: ignore[invalid-explicit-return]
    )


def label_expr(*, labels: list[list[str]]) -> str:
    """Return the Vega expression that writes row `i`'s label, each as a list of lines.

    Args:
        labels: The lines of each row's label.

    Returns:
        The expression.
    """
    entries = ", ".join(f"{i}: {json.dumps(lines)}" for i, lines in enumerate(labels))
    return "{" + entries + "}[datum.value]"


def round_out(*, frame: pl.DataFrame) -> tuple[float, float]:
    """Return the x range that holds every interval of a contrast table, rounded out to 0.1.

    Args:
        frame: The output of `interval_rows`.

    Returns:
        The lowest and the highest end of any interval, each rounded away from zero to 0.1.
    """
    low = min(frame["point"].to_list() + frame["low"].drop_nulls().to_list())
    high = max(frame["high"].to_list())
    return math.floor(low * 10) / 10, math.ceil(high * 10) / 10


def interval_rows(
    *,
    report: ContrastTable,
    cells: list[tuple[str, str, str, str]],
) -> pl.DataFrame:
    """Return the contrast of each cell with its row position and lane.

    Args:
        report: The `contrasts` table of the report.
        cells: One `(arm, farm, row set, metric)` per mark, in row order within an arm.

    Returns:
        One row per mark.
    """
    rows = []
    row_of: dict[tuple[str, str, str], int] = {}
    for arm, farm, row_set, metric in cells:
        key = (farm, row_set, metric)
        index = row_of.setdefault(key, len(row_of))
        value = report[f"{arm}-R|{farm}|{row_set}|{metric}"]
        lane = LANE_OFFSET if arm == ARMS[1] else -LANE_OFFSET
        rows.append(
            {
                "arm": ARM_SHORT[arm],
                "row": index,
                "y": index + lane,
                "point": value["point"],
                "low": value["low"] if math.isfinite(value["low"]) else None,
                "high": value["high"],
            }
        )
    return pl.DataFrame(rows)


def contrast_panel(
    *,
    data: pl.DataFrame,
    row_labels: list[list[str]],
    x_title: str,
    domain: tuple[float, float],
    rules: list[tuple[float, tuple[int, ...], float]],
    zero_label: str | None,
    one_sided: bool,
    show_row_labels: bool = True,
) -> alt.LayerChart:
    """Return a panel of dots and intervals on striped rows, with vertical reference rules.

    Args:
        data: The output of `interval_rows`.
        row_labels: The label lines of each row.
        x_title: The x axis title, which says which direction is better.
        domain: The x axis range.
        rules: Each extra rule as its x value, dash, and stroke width.
        zero_label: The text written above the zero rule, or `None` for no text.
        one_sided: Whether each mark is a dot with a bar to an upper bound with a cap.
        show_row_labels: Whether the row labels are drawn.

    Returns:
        The panel.
    """
    n_rows = len(row_labels)
    y_scale = alt.Scale(domain=[n_rows - 0.5, -HEADER_ROWS])
    axis = alt.Axis(
        values=list(range(n_rows)),
        labelExpr=label_expr(labels=row_labels),
        labels=show_row_labels,
        labelLimit=LABEL_PX,
        ticks=False,
        domain=False,
        grid=False,
        title=None,
    )
    x_scale = alt.Scale(domain=list(domain), nice=False)
    x_axis = alt.Axis(grid=True, gridColor=ocf.GRID, format="+.2f", title=x_title, titlePadding=8)
    stripes = (
        alt.Chart(
            pl.DataFrame({"top": [i - 0.5 for i in range(n_rows) if i % 2 == 1]}).with_columns(
                bottom=pl.col("top") + 1
            )
        )
        .mark_rect(color=STRIPE_COLOUR, aria=False)
        .encode(  # ty: ignore[missing-attribute]
            y=alt.Y("top:Q", scale=y_scale, axis=axis),
            y2="bottom:Q",
            x=alt.value(0),
            x2=alt.value(SIDE_PLOT_PX),
        )
    )
    arm_colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=[ARM_SHORT[a] for a in ARMS], range=[ARM_COLOURS[a] for a in ARMS]),
        legend=None,
    )
    x_encoding = alt.X("point:Q", scale=x_scale, axis=x_axis)
    y_encoding = alt.Y("y:Q", scale=y_scale, axis=axis)
    bars = (
        alt.Chart(data.with_columns(left=pl.col("low").fill_null(pl.col("point"))))
        .mark_rule(strokeWidth=INTERVAL_WIDTH, aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("left:Q", scale=x_scale, axis=x_axis),
            x2="high:Q",
            y=y_encoding,
            color=arm_colour,
        )
    )
    top, bottom = alt.value(HEADER_PX), alt.value(ROW_PX * n_rows + HEADER_PX)
    layers = [stripes]
    zero = (
        alt.Chart(pl.DataFrame({"x": [0.0]}))
        .mark_rule(color=RULE_COLOUR, strokeWidth=1.5, aria=False)
        .encode(x=alt.X("x:Q", scale=x_scale, axis=x_axis), y=top, y2=bottom)  # ty: ignore[missing-attribute]
    )
    layers.append(zero)
    for value, dash, width in rules:
        layers.append(
            alt.Chart(pl.DataFrame({"x": [value]}))
            .mark_rule(color=RULE_COLOUR, strokeWidth=width, strokeDash=list(dash), aria=False)
            .encode(x=alt.X("x:Q", scale=x_scale, axis=x_axis), y=top, y2=bottom)  # ty: ignore[missing-attribute]
        )
    if zero_label is not None:
        layers.append(
            alt.Chart(pl.DataFrame({"x": [0.0], "t": [zero_label]}))
            .mark_text(align="center", baseline="bottom", fontSize=KEY_FONT_PX, aria=False)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("x:Q", scale=x_scale, axis=x_axis), y=alt.value(HEADER_PX / 2), text="t:N"
            )
        )
    layers.append(bars)
    if one_sided:
        layers.append(
            alt.Chart(data)
            .mark_tick(orient="vertical", thickness=INTERVAL_WIDTH, size=10, aria=False)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("high:Q", scale=x_scale, axis=x_axis), y=y_encoding, color=arm_colour
            )
        )
    layers.append(
        alt.Chart(data)
        .mark_point(filled=True, size=DOT_SIZE, opacity=1.0, aria=False)
        .encode(x=x_encoding, y=y_encoding, color=arm_colour)  # ty: ignore[missing-attribute]
    )
    return alt.layer(*layers).properties(width=SIDE_PLOT_PX, height=ROW_PX * (n_rows + HEADER_ROWS))  # ty: ignore[invalid-explicit-return]


def arm_glyphs(*, kind: str) -> list[Glyph]:
    """Return the key entries of arms Z and D as dots with a bar, or a dot with a capped bar.

    Args:
        kind: `dotbar` or `dotcap`.

    Returns:
        One glyph per arm, in the arm's colour.
    """
    suffix = {
        "dotbar": "dot and 99.17% interval",
        "dotcap": "dot and 95% upper bound",
    }[kind]
    return [
        Glyph(kind=kind, label=f"{ARM_SHORT[arm]}: {suffix}", colour=ARM_COLOURS[arm])
        for arm in ARMS
    ]


def contrasts_chart(*, report: ContrastTable) -> alt.VConcatChart:
    """Draw arms Z and D minus arm R on the pooled row sets, and on the two tail pinball losses.

    Args:
        report: The `contrasts` table of the report.

    Returns:
        The chart.
    """
    sets = list(ROW_SET_LABELS)
    main = interval_rows(
        report=report,
        cells=[(arm, "None", row_set, "score") for row_set in sets for arm in ARMS],
    )
    tails = interval_rows(
        report=report,
        cells=[(arm, "None", "raw", metric) for metric in ("q99", "q01") for arm in ARMS],
    )
    domain = round_out(frame=main)
    panel_main = contrast_panel(
        data=main,
        row_labels=list(ROW_SET_LABELS.values()),
        x_title="Score minus arm R's (points of capacity; negative is better)",
        domain=domain,
        rules=[(GATE, GATE_DASH, 1.5), (HARM, HARM_DASH, 1.5)],
        zero_label="same as arm R",
        one_sided=False,
    )
    tail_labels = [["q99 pinball loss", "(upper tail)"], ["q01 pinball loss", "(lower tail)"]]
    panel_tails = contrast_panel(
        data=tails,
        row_labels=tail_labels,
        x_title="Pinball loss minus arm R's (points of capacity; negative is better)",
        domain=(-0.02, 0.1),
        rules=[(GUARD, GUARD_DASH, 1.5)],
        zero_label="same as arm R",
        one_sided=True,
    )
    key = key_row(
        width_px=SIDE_PLOT_PX,
        rows=[
            arm_glyphs(kind="dotbar"),
            arm_glyphs(kind="dotcap"),
            [
                Glyph(kind="vline", label="Zero: same as arm R"),
                Glyph(kind="vline", label=f"Gain gate ({GATE:+.2f})", dash=GATE_DASH),
                Glyph(kind="vline", label=f"Harm bound ({HARM:+.2f})", dash=HARM_DASH),
                Glyph(kind="vline", label=f"Guard ({GUARD:+.2f})", dash=GUARD_DASH),
            ],
        ],
    )
    return assemble(
        key=key,
        panels=[panel_main, panel_tails],
        title=(
            "Score of arm Z and of arm D against arm R, on the pooled row sets and on the tails"
        ),
        subtitle=[
            (
                "Mean pinball loss over 11 quantile levels, in points of capacity: arm Z or arm D"
                " minus arm R (negative means the arm beats arm R), for the three wind farms"
                " pooled, on the development block of 8 monthly refits and 5 seeds. Lines are"
                " two-sided 99.17% block-bootstrap intervals. The upper panel scores the row sets"
                " shown; the lower panel scores the q99 and q01 pinball losses on raw rows, where a"
                " capped bar ends at the one-sided 95% upper bound."
            ),
        ],
    )


def farm_chart(*, report: ContrastTable, labels: dict[int, str]) -> alt.VConcatChart:
    """Draw the cleaned-zero and unflagged contrasts of arms Z and D for each farm.

    Args:
        report: The `contrasts` table of the report.
        labels: The anonymised label of each farm's identifier.

    Returns:
        The chart.
    """
    ordered = sorted(labels.items(), key=lambda item: item[1])
    cells = []
    row_labels: list[list[str]] = []
    for row_set in ("cleaned_zero", "unflagged"):
        for ts_id, label in ordered:
            row_labels.append([f"{ROW_SET_LABELS[row_set][0]},", f"farm {label}"])
            cells.extend((arm, str(ts_id), row_set, "score") for arm in ARMS)
    data = interval_rows(report=report, cells=cells)
    panel = contrast_panel(
        data=data,
        row_labels=row_labels,
        x_title="Score minus arm R's (points of capacity; negative is better)",
        domain=round_out(frame=data),
        rules=[],
        zero_label="same as arm R",
        one_sided=False,
    )
    key = key_row(
        width_px=SIDE_PLOT_PX,
        rows=[arm_glyphs(kind="dotbar"), [Glyph(kind="vline", label="Zero: same as arm R")]],
    )
    return assemble(
        key=key,
        panels=[panel],
        title="Score of arm Z and of arm D against arm R, farm by farm",
        subtitle=[
            (
                "Mean pinball loss over 11 quantile levels, in points of capacity: arm Z or arm D"
                " minus arm R (negative means the arm beats arm R), for each of three wind farms,"
                " labelled with anonymised names, on the development block of 8 monthly refits and"
                " 5 seeds. Lines are two-sided 99.17% block-bootstrap intervals."
            ),
        ],
    )


def example_run(*, labels: dict[int, str]) -> tuple[pl.DataFrame, str]:
    """Return arms R and Z's forecasts and the readings for the example farm and run.

    The farm and run are those, among the example refit's runs, with the most flagged
    half-hours in the first 14 days and no dropped (outage) half-hours.

    Args:
        labels: The anonymised label of each farm's identifier.

    Returns:
        One row per arm and half-hour, with the day of the forecast, and the farm's label.
    """
    mask, idle = score.m_final()
    truth = score.actuals(mask=mask, idle=idle)
    frames = {}
    for arm in ("R", "Z"):
        path = score.arm_folder(arm=arm) / f"refit={EXAMPLE_REFIT}_seed={EXAMPLE_SEED}.parquet"
        frames[arm] = (
            pl.read_parquet(path)
            .with_columns(
                day=(
                    pl.col("valid_time")
                    - (pl.col("power_fcst_init_time") - score.RUN_START_BEFORE_STAMP)
                ).dt.total_seconds()
                / (HOURS_PER_DAY * 3600)
            )
            .filter(pl.col("day") < EXAMPLE_DAYS)
            .join(truth, on=["time_series_id", "valid_time"], how="inner", validate="m:1")
            .filter(pl.col("power").is_finite())
        )
    pick = (
        frames["R"]
        .group_by("time_series_id", "power_fcst_init_time")
        .agg(flagged=pl.col("flagged").sum(), outage=pl.col("outage").sum())
        .filter(pl.col("outage") == 0)
        .sort("flagged", "time_series_id", "power_fcst_init_time", descending=[True, False, False])
        .row(0, named=True)
    )
    parts = []
    for arm, frame in frames.items():
        parts.append(
            frame.filter(
                (pl.col("time_series_id") == pick["time_series_id"])
                & (pl.col("power_fcst_init_time") == pick["power_fcst_init_time"])
            ).select(
                arm=pl.lit(ARM_SHORT[arm]),
                day="day",
                reading=100 * pl.col("power") / pl.col("new_mw"),
                median=100 * pl.col("q50") / pl.col("new_mw"),
                low=100 * pl.col("q05") / pl.col("new_mw"),
                high=100 * pl.col("q95") / pl.col("new_mw"),
                flagged=pl.col("flagged") & ~pl.col("outage"),
            )
        )
    return pl.concat(parts), labels[pick["time_series_id"]]


def forecast_panel(*, data: pl.DataFrame, days: int, height: int, title: str) -> alt.LayerChart:
    """Draw the median, the 5-95% band, the reading, and the flagged half-hours for some days.

    Args:
        data: The output of `example_run`.
        days: How many days of the forecast the x axis spans.
        height: The plot's height in pixels.
        title: The panel's title.

    Returns:
        The panel.
    """
    shown = data.filter(pl.col("day") < days)
    arm_names = [ARM_SHORT[a] for a in ("R", "Z")]
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=arm_names, range=[ARM_COLOURS["R"], ARM_COLOURS["Z"]]),
        legend=None,
    )
    x = alt.X(
        "day:Q",
        title="Day of the forecast (1 to 14)",
        scale=alt.Scale(domain=[0, days], nice=False),
        axis=alt.Axis(
            values=[d + 0.5 for d in range(days)],
            labelExpr="datum.value + 0.5",
            ticks=False,
            grid=False,
            labelOverlap=True,
        ),
    )
    y = alt.Y(
        "median:Q",
        title="Power (% of capacity)",
        scale=Y_SCALE,
        axis=alt.Axis(values=[0, 25, 50, 75, 100], gridColor=ocf.GRID),
    )
    band = (
        alt.Chart(shown)
        .mark_area(opacity=BAND_OPACITY, aria=False, clip=True)
        .encode(x=x, y=alt.Y("low:Q", scale=Y_SCALE), y2="high:Q", color=colour)  # ty: ignore[missing-attribute]
    )
    median = (
        alt.Chart(shown)
        .mark_line(strokeWidth=LINE_WIDTH, aria=False, clip=True)
        .encode(x=x, y=y, color=colour)  # ty: ignore[missing-attribute]
    )
    truth = shown.filter(pl.col("arm") == ARM_SHORT["R"])
    reading = (
        alt.Chart(truth)
        .mark_line(color=READING_COLOUR, strokeWidth=1.2, aria=False, clip=True)
        .encode(x=x, y=alt.Y("reading:Q", scale=Y_SCALE))  # ty: ignore[missing-attribute]
    )
    flagged = (
        alt.Chart(truth.filter(pl.col("flagged")))
        .mark_point(
            shape="diamond", filled=True, color=FLAG_COLOUR, size=22, opacity=1.0, aria=False
        )
        .encode(x=x, y=alt.Y("reading:Q", scale=Y_SCALE))  # ty: ignore[missing-attribute]
    )
    return alt.layer(band, median, reading, flagged).properties(  # ty: ignore[invalid-explicit-return]
        width=TIME_PLOT_PX, height=height, title=alt.TitleParams(title, anchor="start")
    )


def forecast_chart(*, labels: dict[int, str]) -> alt.VConcatChart:
    """Draw one run of arms R and Z for one farm: days 1 to 2 above all 14 days.

    Args:
        labels: The anonymised label of each farm's identifier.

    Returns:
        The chart.
    """
    data, farm = example_run(labels=labels)
    key = key_row(
        width_px=TIME_PLOT_PX,
        rows=[
            [
                Glyph(kind="line", label="Reading", colour=READING_COLOUR, stroke=1.2),
                Glyph(
                    kind="diamond", label="Reading in a flagged idle half-hour", colour=FLAG_COLOUR
                ),
            ],
            [
                Glyph(kind="line", label="Arm R median", colour=ARM_COLOURS["R"]),
                Glyph(
                    kind="swatch",
                    label="Arm R 5-95% band",
                    colour=ARM_COLOURS["R"],
                    opacity=BAND_OPACITY,
                ),
                Glyph(kind="line", label="Arm Z median", colour=ARM_COLOURS["Z"]),
                Glyph(
                    kind="swatch",
                    label="Arm Z 5-95% band",
                    colour=ARM_COLOURS["Z"],
                    opacity=BAND_OPACITY,
                ),
            ],
        ],
    )
    return assemble(
        key=key,
        panels=[
            forecast_panel(
                data=data, days=DAY_AHEAD_DAYS, height=170, title="Days 1 to 2 of the run"
            ),
            forecast_panel(
                data=data, days=EXAMPLE_DAYS, height=170, title="All 14 days of the run"
            ),
        ],
        title=f"One 14-day run of arm R and arm Z at wind farm {farm}",
        subtitle=[
            (
                f"One run of wind farm {farm}, forecast by arm R and arm Z in the refit that trains"
                " through the end of February 2026 (seed 100): the median and the 5-95% band of the"
                " forecast, against the reading, as a percentage of capacity. Half-hours that the"
                " idle-half-hour rule flagged are marked on the reading. The run is the one of that"
                " refit with the most flagged half-hours in its first 14 days."
            ),
        ],
    )


def loss_data() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return every arm's training and stopping loss per epoch, and its best epoch.

    Returns:
        The losses with `arm`, `epoch` (from 1), `kind`, and `loss`, and the best epoch of each
        arm with its stopping loss.
    """
    curves = []
    best = []
    for arm in ("R", "Z", "D"):
        path = score.arm_folder(arm=arm) / f"refit={EXAMPLE_REFIT}_seed={EXAMPLE_SEED}.json"
        history = json.loads(path.read_text())
        for kind, name in (("train", "Training loss"), ("stop", "Stopping loss")):
            curves.extend(
                {"arm": ARM_SHORT[arm], "epoch": epoch, "kind": name, "loss": value}
                for epoch, value in enumerate(history[kind], start=1)
            )
        best_epoch = int(history["best_epoch"])
        best.append(
            {
                "arm": ARM_SHORT[arm],
                "epoch": best_epoch,
                "loss": history["stop"][best_epoch - 1],
            }
        )
    return pl.DataFrame(curves), pl.DataFrame(best)


def loss_chart() -> alt.VConcatChart:
    """Draw the training and stopping loss of arms R, Z, and D against the epoch.

    Returns:
        The chart.
    """
    curves, best = loss_data()
    arms = ["R", "Z", "D"]
    names = [ARM_SHORT[a] for a in arms]
    kinds = ["Training loss", "Stopping loss"]
    x = alt.X(
        "epoch:Q",
        title="Epoch (1 to 40)",
        scale=alt.Scale(domain=[0, max(curves["epoch"].to_list()) + 1], nice=False),
        axis=alt.Axis(values=[1, 10, 20, 30, 40]),
    )
    y = alt.Y("loss:Q", title="Loss (lower is better)", scale=alt.Scale(zero=False))
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=names, range=[ARM_COLOURS[a] for a in arms]),
        legend=None,
    )
    lines = (
        alt.Chart(curves)
        .mark_line(strokeWidth=LINE_WIDTH, aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=x,
            y=y,
            color=colour,
            strokeDash=alt.StrokeDash(
                "kind:N",
                scale=alt.Scale(domain=kinds, range=[[1, 0], [6, 3]]),
                legend=None,
            ),
            detail="kind:N",
        )
    )
    marks = (
        alt.Chart(best)
        .mark_point(shape="diamond", filled=True, size=140, opacity=1.0, aria=False)
        .encode(x=x, y=y, color=colour)  # ty: ignore[missing-attribute]
    )
    panel = alt.layer(lines, marks).properties(
        width=TIME_PLOT_PX,
        height=260,
    )
    key = key_row(
        width_px=TIME_PLOT_PX,
        rows=[
            [Glyph(kind="line", label=ARM_NAMES[a], colour=ARM_COLOURS[a]) for a in arms[:2]],
            [Glyph(kind="line", label=ARM_NAMES["D"], colour=ARM_COLOURS["D"])],
            [
                Glyph(kind="line", label="Solid line: training loss"),
                Glyph(kind="line", label="Dashed line: stopping loss", dash=(6, 3)),
                Glyph(kind="diamond", label="Best epoch (lowest stopping loss)"),
            ],
        ],
    )
    return assemble(
        key=key,
        panels=[panel],
        title="Training and stopping loss of arms R, Z, and D at each epoch",
        subtitle=[
            (
                "Training loss and stopping loss at each epoch of one fit per arm: the refit that"
                " trains through the end of February 2026, seed 100. Each arm trains and stops on"
                " its own rows, so the arms' losses are not on the same rows. Lower is better; the"
                " loss is on the scale the fitting code stores."
            ),
        ],
    )


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write a chart as SVG, optimise it with svgo, and render a PNG beside it for checking.

    Args:
        chart: The chart.
        name: The file stem.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )


def main() -> int:
    """Draw and save the four charts.

    Returns:
        The process exit code.
    """
    labels = farm_labels()
    report = json.loads(REPORT.read_text())["contrasts"]
    save(chart=contrasts_chart(report=report), name="contrasts")
    save(chart=farm_chart(report=report, labels=labels), name="by_farm")
    save(chart=forecast_chart(labels=labels), name="example_forecasts")
    save(chart=loss_chart(), name="loss_curves")
    return 0


if __name__ == "__main__":
    sys.exit(main())
