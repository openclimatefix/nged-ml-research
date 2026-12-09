# ruff: noqa: E402
"""Draw experiment 777's Figures 1 to 8 from the export, the scorer's tables, and arm F's tables.

The charts follow the repository's `dataviz` skill: colours from `plotting.ocf_theme`, colour first,
width `studies.charts.CONTENT_WIDTH_PX`, keys above the plot, SVG through `svgo` (experiment 742's
`optimise`; a PNG to check the render goes to the private `charts/png/`, never to `docs/`), and
every chart self-contained. Each key is a
small chart of its own, drawn with the same marks as the plot (part 1's `key_row`), so every glyph
matches its mark: a dashed line is a short dashed line, a band a swatch of the same shade, a rule a
short rule, an interval a short bar with a dot. Farms carry part 1's labels "Solar farm A" to
"Solar farm F" from the private `labels.json`; power and capacity are shares of the stored
effective capacity, of `capacity_before`, or of a hinge height, never megawatts; no axis, title,
or caption carries a calendar date, a generator name, an identifier, or a size; the example days
carry no farm label; and every mark that draws a farm's series sets `aria=False`.

1. `fig1_gallery_<arm>`: six forecast-clear day-ahead farm-days chosen on R2 alone (the 1/12 to
   11/12 quantiles of observed peak over R2's largest q99 of the day); per arm, observed power as
   dots, the median dashed, the q99 solid, and the q05-to-q95 band. `fig1_overlay_margin` (R2, TA,
   PA, PB) and `fig1_overlay_capacity` (R2, C, E, F) draw each arm's median and q99.
2. `fig2_tail_margin` (R2, TA, PA, PB, stored PM30) and `fig2_tail_capacity` (R2 on seeds 100 to
   119, C, D, E, F): B, the share above q99, T, and CRPS with 95% intervals, one striped row per
   system as in experiment 700's `dot_chart`.
3. `fig3_loss`: training and stopping-window loss against the epoch, seed 100, one panel per
   fitted arm, a colour per refit, the stored epoch as a dotted rule. `fig3_parameters`: the mean
   over the six farms of arm D's and E's per-farm scale exp(lambda_f) (solid) and of arm C's and
   D's spread sigma_f (dashed, right axis) against the epoch at refit 1, seed 100, the stored epoch
   as a dot; no single farm's parameter is drawn.
4. `fig4_horizon`: the forecast behind example day 3 over its 14 days: each arm's q05-to-q95 band
   in the arm's colour and its median (R2, TA, and F where exported), one panel per arm on shared
   axes, against observed power, by days since the origin.
5. `fig5_saturation`: every saturating farm's bin quantiles over its hinge height against
   irradiance over its G_sat, the normalised hinge, and rules at 1.0 and 1.15.
6. `fig6_known_answer`: (a) recall of planted steps against update days by step size with bar
   1 (80% by 15 update days) and whether it passed; (b) four example runs of the test part: the
   truth, the causal median, and its level interval at the origin 3 days after each update day.
7. `fig7_capacity` (private): each farm's causal median and level interval of the capacity over
   the stored effective capacity, the update-day observations, and 1.0, against years since the
   farm's first update day.
8. `fig8_capacity_now` (private): the median and level interval at the latest origin and at the
   latest refit, per farm.

Figures 1 to 6 go to the experiment's docs folder; Figures 7 and 8 go to the private `charts/`
folder only. A figure whose inputs do not exist yet is skipped with a message. The colours are
fixed per arm: R2 black, TA Data Blue, PA Brand Orange, PB Data Green, stored PM30 Data Sky, C Data
Purple, D Data Sky, E Data Green, F Brand Orange; PB and E, PA and F, and PM30 and D share a colour
but never a chart.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<618, 666, 742, 743, 745, 775, and 777 folders>:<777 folder>/analysis \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        .venv/bin/python ml-experiments/00777-*/analysis/e00777_charts.py [--figures 1 2] \
        [--check-dir <a scratch folder>]

`--check-dir` reads the export and the scores from the scratch folder that the export and the
scorer wrote with the same option, and writes every figure to `<folder>/charts/`, without the
review marker, a claim, or a stamp. Otherwise the run claims, and after drawing stamps, a manifest
in the private `charts/` folder (`manifest_figures_<figures>.json`, the SHA-256 of every SVG and
PNG written), whose stamp hashes the scripts and every input file the figures read. Peak memory is
under 2 GB: each figure reads only the rows it draws.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import altair as alt
import e00618_common as e618
import e00742_charts as e742_charts
import e00745_common as e745_paths
import e00777_analysis_common as analysis
import e00777_capacity as capacity
import e00777_capacity_known_answer as known_answer
import e00777_common as paths
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from studies.pv_dataset import pv_sites

from studies import charts

e745_paths.require_attributes(
    required={
        e742_charts: ("optimise",),
        charts: ("CONTENT_WIDTH_PX", "wrapped"),
        known_answer: ("recall_table",),
        capacity: (
            "DRIFT_PER_YEAR",
            "ORIGIN_GAP_DAYS",
            "ESTIMATES_PATH",
            "NOW_PATH",
            "COMFORT_FACTOR",
            "KNOWN_ANSWER_VERSION",
            "refit_version",
        ),
        e618: ("Z90",),
    }
)

type MarkType = Literal["area", "circle", "line", "point", "rect", "rule", "text"]

ARM_COLOURS: Final[dict[str, str]] = {
    "R2": ocf.BLACK_1,
    "R2-20": ocf.BLACK_1,
    "TA": ocf.DATA_BLUE,
    "PA": ocf.BRAND_ORANGE,
    "PB": ocf.DATA_GREEN,
    "PM30": ocf.DATA_SKY,
    "C": ocf.DATA_PURPLE,
    "D": ocf.DATA_SKY,
    "E": ocf.DATA_GREEN,
    "F": ocf.BRAND_ORANGE,
}
ARM_NAMES: Final[dict[str, str]] = {
    "R2": "R2 (control refit)",
    "R2-20": "R2 (control refit, 20 seeds)",
    "TA": "TA (margin in training)",
    "PA": "PA (margin after the fact)",
    "PB": "PB (raised cap after the fact)",
    "PM30": "PM30 (stored, experiment 745)",
    "C": "C (learned spread)",
    "D": "D (learned scale and spread)",
    "E": "E (learned scale)",
    "F": "F (re-estimated capacity)",
}
REFIT_COLOURS: Final[tuple[str, ...]] = (ocf.DATA_BLUE, ocf.BRAND_ORANGE, ocf.DATA_GREEN)
WIDTH: Final[int] = charts.CONTENT_WIDTH_PX
PLOT_WIDTH: Final[int] = WIDTH - 130
GALLERY_QUANTILES: Final[tuple[float, ...]] = (1 / 12, 3 / 12, 5 / 12, 7 / 12, 9 / 12, 11 / 12)
HOUR_AXIS: Final[alt.Axis] = alt.Axis(
    values=[4, 8, 12, 16, 20], format="d", title="Hour of day (UTC)"
)
HOUR_SCALE: Final[alt.Scale] = alt.Scale(domain=[4, 20], nice=False)
KEY_FONT_PX: Final[int] = 10
KEY_CHAR_PX: Final[float] = 5.3
"""The width of one character of the key's text at `KEY_FONT_PX`, from part 1's render."""
KEY_ROW_PX: Final[int] = 16
KEY_GLYPH_PX: Final[int] = 26
KEY_GAP_PX: Final[int] = 18
BAND_COLOUR: Final[str] = ocf.GREY_3
BAND_OPACITY: Final[float] = 0.6
HORIZON_BAND_OPACITY: Final[float] = 0.3
"""Each arm's q05-to-q95 band in Figure 4, light enough that the median shows through."""
DASH: Final[list[int]] = [4, 3]
DOT_DASH: Final[list[int]] = [2, 2]
STORED_EPOCH_STROKE: Final[float] = 2.0
REFERENCE_COLOUR: Final[str] = ocf.BLACK_1
STYLE_COLOUR: Final[str] = ocf.ENSEMBLE_LINE
"""The grey of a key glyph that explains a line style or a mark worn by every arm's colour."""
INTERVAL_CAP: Final[str] = "butt"
"""The stroke cap of every interval rule, in the plot and in the key alike."""
STRIPE_COLOUR: Final[str] = "#EDEDED"
OBSERVED_SIZE: Final[int] = 22
OBSERVED_OPACITY: Final[float] = 0.45
EXAMPLE_RUNS: Final[tuple[tuple[str, str], ...]] = (
    ("step-0.08", "8% step down"),
    ("slow_fall", "slow fall"),
    ("commissioning", "staged commissioning"),
    ("outage", "string outage"),
)
STEP_SIZES: Final[tuple[float, ...]] = (0.04, 0.08, 0.12, 0.2)
BAR_RECALL: Final[float] = 0.8
BAR_HORIZON: Final[int] = 15
MARKER_FILES: Final[tuple[str, ...]] = (
    "analysis/e00777_charts.py",
    "analysis/e00777_analysis_common.py",
)
SVG_LIMIT_BYTES: Final[int] = 500_000


class Glyph(NamedTuple):
    """One entry of a key: a glyph drawn exactly as its mark is drawn, and its label."""

    kind: str
    """One of `dot`, `hollow`, `line`, `vline`, `interval`, `swatch`, or `text`."""
    label: str
    colour: str = ocf.BLACK_1
    dash: tuple[int, ...] | None = None
    opacity: float = 1.0
    size: int = 50
    """The area of a dot, in square pixels, as drawn in the plot."""
    stroke: float = 2.0
    """The stroke width of a line, as drawn in the plot."""
    shape: str = "circle"
    filled: bool = True
    """Whether a dot, or an interval's dot, is filled (`hollow` is always unfilled)."""


def mark(kind: MarkType, **properties: Any) -> alt.MarkDef:
    """Return a mark definition with `aria` off, so no point's values reach the SVG's labels.

    A fixed colour of a rule or a line is set as its stroke too, because the OCF theme's own stroke
    of those marks would otherwise win over `color`.
    """
    if "color" in properties and kind in ("rule", "line"):
        properties["stroke"] = properties["color"]
    return alt.MarkDef(type=kind, aria=False, **properties)


def key_row(*, rows: list[list[Glyph]]) -> alt.LayerChart:
    """Return a key of glyphs, one row per list, each glyph drawn as the mark it explains."""
    anchor = pl.DataFrame({"x": [0]})
    layers: list[alt.Chart] = []
    for row_index, row in enumerate(rows):
        y = KEY_ROW_PX * (row_index + 0.5)
        x = 0.0
        for glyph in row:
            width = {"text": 0, "vline": 8, "dot": 12, "hollow": 12}.get(glyph.kind, KEY_GLYPH_PX)
            middle = x + width / 2
            dash = list(glyph.dash) if glyph.dash else [1, 0]
            if glyph.kind in ("dot", "hollow", "interval"):
                if glyph.kind == "interval":
                    layers.append(
                        alt.Chart(
                            anchor,
                            mark=mark(
                                "rule",
                                color=glyph.colour,
                                strokeWidth=glyph.stroke,
                                strokeCap=INTERVAL_CAP,
                            ),
                        ).encode(x=alt.value(x), x2=alt.value(x + width), y=alt.value(y))
                    )
                layers.append(
                    alt.Chart(
                        anchor,
                        mark=mark(
                            "point",
                            shape=glyph.shape,
                            filled=glyph.filled and glyph.kind != "hollow",
                            size=glyph.size,
                            color=glyph.colour,
                            opacity=glyph.opacity,
                        ),
                    ).encode(x=alt.value(middle), y=alt.value(y))
                )
            elif glyph.kind == "line":
                layers.append(
                    alt.Chart(
                        anchor,
                        mark=mark(
                            "rule", color=glyph.colour, strokeWidth=glyph.stroke, strokeDash=dash
                        ),
                    ).encode(x=alt.value(x), x2=alt.value(x + width), y=alt.value(y))
                )
            elif glyph.kind == "vline":
                layers.append(
                    alt.Chart(
                        anchor,
                        mark=mark(
                            "rule", color=glyph.colour, strokeWidth=glyph.stroke, strokeDash=dash
                        ),
                    ).encode(
                        x=alt.value(middle),
                        y=alt.value(y - KEY_ROW_PX / 2 + 2),
                        y2=alt.value(y + KEY_ROW_PX / 2 - 2),
                    )
                )
            elif glyph.kind == "swatch":
                layers.append(
                    alt.Chart(
                        anchor, mark=mark("rect", color=glyph.colour, opacity=glyph.opacity)
                    ).encode(
                        x=alt.value(x),
                        x2=alt.value(x + width),
                        y=alt.value(y - KEY_ROW_PX / 2 + 3),
                        y2=alt.value(y + KEY_ROW_PX / 2 - 3),
                    )
                )
            label_x = x + (width + 6 if width else 0)
            layers.append(
                alt.Chart(
                    anchor,
                    mark=mark(
                        "text",
                        align="left",
                        baseline="middle",
                        fontSize=KEY_FONT_PX,
                        color=ocf.BLACK_1,
                    ),
                ).encode(x=alt.value(label_x), y=alt.value(y), text=alt.value(glyph.label))
            )
            x = label_x + KEY_CHAR_PX * len(glyph.label) + KEY_GAP_PX
    return alt.LayerChart(layer=layers, width=PLOT_WIDTH, height=KEY_ROW_PX * len(rows))


def arm_glyphs(*, arms: tuple[str, ...], kind: str = "line", stroke: float = 2.0) -> list[Glyph]:
    """Return one glyph per arm, in the arm's colour."""
    return [
        Glyph(kind=kind, label=ARM_NAMES[a], colour=ARM_COLOURS[a], stroke=stroke, size=60)
        for a in arms
    ]


def colour_scale(*, arms: tuple[str, ...]) -> alt.Color:
    """Return the colour encoding of the arms; the figure's key explains the colours."""
    return alt.Color(
        "arm:N",
        scale=alt.Scale(domain=[ARM_NAMES[a] for a in arms], range=[ARM_COLOURS[a] for a in arms]),
        legend=None,
    )


def title(*, text: str, lines: list[str]) -> alt.TitleParams:
    """Return a title with its subtitle wrapped to the plot width."""
    return alt.TitleParams(
        text,
        subtitle=[part for line in lines for part in charts.wrapped(text=line)],
        anchor="start",
    )


def served_path(arm: str) -> Path:
    """Return an arm's exported served forecast."""
    return analysis.FOLDERS.served / arm / "solar.parquet"


def midpoint_hour() -> pl.Expr:
    """Return the hour of day (UTC) at a half-hour's midpoint."""
    middle = pl.col("valid_time") - pl.duration(minutes=15)
    return middle.dt.hour() + middle.dt.minute() / 60.0


# ---------------------------------------------------------------------------------------------
# Figure 1 and Figure 4: example days
# ---------------------------------------------------------------------------------------------


def pick_days() -> pl.DataFrame:
    """Return the six example farm-days, ranked on R2 alone by observed peak over its q99 peak."""
    days = pl.read_parquet(analysis.FOLDERS.scores / "farm_days.parquet").filter(
        pl.col("arm") == "R2"
    )
    ranked = days.with_columns(ratio=pl.col("obs_peak_mw") / pl.col("q99_peak_mw")).sort(
        "ratio", "time_series_id", "nwp_init_time"
    )
    n = ranked.height
    index = [min(n - 1, round(q * (n - 1))) for q in GALLERY_QUANTILES]
    return ranked[index].with_row_index("example", offset=1)


def day_forecast(*, arm: str, day: dict, whole_run: bool = False) -> pl.DataFrame:
    """Return one arm's quantiles over the stored capacity on one farm-day (or its whole run)."""
    keep = (pl.col("time_series_id") == day["time_series_id"]) & (
        pl.col("nwp_init_time") == day["nwp_init_time"]
    )
    if not whole_run:
        keep &= (pl.col("valid_time") - pl.duration(minutes=15)).dt.date() == day["valid_date"]
    return (
        pl.scan_parquet(served_path(arm))
        .filter(keep)
        .collect()
        .select(
            "valid_time",
            "power_fcst_init_time",
            hour=midpoint_hour(),
            arm=pl.lit(ARM_NAMES[arm]),
            **{
                q: pl.col(q).cast(pl.Float64) / day["capacity_mw"]
                for q in ("q05", "q50", "q95", "q99")
            },
        )
    )


def day_observed(*, day: dict, whole_run: bool = False) -> pl.DataFrame:
    """Return part 1's observed power (over stored capacity) on one farm-day or its whole run."""
    keep = (pl.col("time_series_id") == day["time_series_id"]) & (
        pl.col("nwp_init_time") == day["nwp_init_time"]
    )
    if not whole_run:
        keep &= pl.col("valid_date") == day["valid_date"]
    return (
        pl.read_parquet(
            paths.E775_BASE_ROWS_PATH,
            columns=[*analysis.KEYS, "power_fcst_init_time", "valid_date", "actual"],
        )
        .filter(keep)
        .select("valid_time", "power_fcst_init_time", hour=midpoint_hour(), observed="actual")
    )


def top_of(*, forecasts: list[pl.DataFrame], observed: list[pl.DataFrame]) -> float:
    """Return the shared top of the example days' y-axis: the largest q99 or observation."""
    values = [float(np.max(f["q99"].to_numpy())) for f in forecasts if f.height]
    values += [float(np.max(o["observed"].to_numpy())) for o in observed if o.height]
    return 1.05 * max(values, default=1.0)


def gallery_panel(
    *, forecast: pl.DataFrame, observed: pl.DataFrame, colour: str, top: float
) -> alt.LayerChart:
    """Return one example day of one arm: band, dashed median, solid q99, and observed dots."""
    x = alt.X("hour:Q", scale=HOUR_SCALE, axis=HOUR_AXIS)
    y_title = "Power / stored capacity"
    return alt.LayerChart(
        layer=[
            alt.Chart(
                forecast, mark=mark("area", color=BAND_COLOUR, opacity=BAND_OPACITY, clip=True)
            ).encode(
                x=x,
                y=alt.Y("q05:Q", title=y_title, scale=alt.Scale(domain=[0, top], nice=False)),
                y2="q95:Q",
            ),
            alt.Chart(forecast, mark=mark("line", color=colour, strokeDash=DASH, clip=True)).encode(
                x=x, y="q50:Q"
            ),
            alt.Chart(forecast, mark=mark("line", color=colour, clip=True)).encode(x=x, y="q99:Q"),
            alt.Chart(
                observed, mark=mark("circle", color=ocf.BLACK_1, size=OBSERVED_SIZE, clip=True)
            ).encode(x=x, y="observed:Q"),
        ]
    )


def gallery(*, arm: str, picked: pl.DataFrame) -> alt.VConcatChart:
    """Figure 1: the six example days of one arm."""
    colour = ARM_COLOURS[arm]
    days = list(picked.iter_rows(named=True))
    forecasts = [day_forecast(arm=arm, day=day) for day in days]
    observed = [day_observed(day=day) for day in days]
    top = top_of(forecasts=forecasts, observed=observed)
    panels = [
        gallery_panel(forecast=f, observed=o, colour=colour, top=top).properties(
            width=PLOT_WIDTH, height=110, title=f"example day {day['example']}"
        )
        for day, f, o in zip(days, forecasts, observed, strict=True)
    ]
    key = key_row(
        rows=[
            [
                Glyph(kind="dot", label="observed power", size=OBSERVED_SIZE),
                Glyph(kind="line", label="median (q50)", colour=colour, dash=tuple(DASH)),
                Glyph(kind="line", label="q99", colour=colour),
                Glyph(kind="swatch", label="q05 to q95", colour=BAND_COLOUR, opacity=BAND_OPACITY),
            ]
        ]
    )
    return alt.vconcat(key, *panels).properties(
        title=title(
            text=f"Arm {ARM_NAMES[arm]}: day-ahead forecast on six forecast-clear days",
            lines=[
                (
                    "Power as a share of the stored effective capacity; daylight hours only. The "
                    "six days are the 1/12 to 11/12 quantiles of observed peak over R2's largest "
                    "q99 "
                    "of the day, chosen on R2 before any other arm was drawn."
                )
            ],
        )
    )


def overlay(*, arms: tuple[str, ...], picked: pl.DataFrame, name: str) -> alt.VConcatChart:
    """Figure 1's overlays: observed power and each arm's median and q99 on the six days."""
    panels = []
    x = alt.X("hour:Q", scale=HOUR_SCALE, axis=HOUR_AXIS)
    days = list(picked.iter_rows(named=True))
    forecasts = [pl.concat([day_forecast(arm=a, day=day) for a in arms]) for day in days]
    observations = [day_observed(day=day) for day in days]
    top = top_of(forecasts=forecasts, observed=observations)
    for day, forecast, observed in zip(days, forecasts, observations, strict=True):
        panels.append(
            alt.layer(
                alt.Chart(forecast, mark=mark("line", strokeDash=DASH, clip=True)).encode(
                    x=x,
                    y=alt.Y(
                        "q50:Q",
                        title="Power / stored capacity",
                        scale=alt.Scale(domain=[0, top], nice=False),
                    ),
                    color=colour_scale(arms=arms),
                ),
                alt.Chart(forecast, mark=mark("line", clip=True)).encode(
                    x=x, y="q99:Q", color=colour_scale(arms=arms)
                ),
                alt.Chart(
                    observed,
                    mark=mark(
                        "circle",
                        color=ocf.BLACK_1,
                        opacity=OBSERVED_OPACITY,
                        size=OBSERVED_SIZE,
                        clip=True,
                    ),
                ).encode(x=x, y="observed:Q"),
            ).properties(width=PLOT_WIDTH, height=110, title=f"example day {day['example']}")
        )
    key = key_row(
        rows=[
            [
                Glyph(
                    kind="dot", label="observed power", opacity=OBSERVED_OPACITY, size=OBSERVED_SIZE
                ),
                Glyph(
                    kind="line",
                    label="dashed: median (q50)",
                    colour=STYLE_COLOUR,
                    dash=tuple(DASH),
                ),
                Glyph(kind="line", label="solid: q99", colour=STYLE_COLOUR),
                Glyph(kind="text", label="(each in its arm's colour)"),
            ],
            arm_glyphs(arms=arms[:2]),
            arm_glyphs(arms=arms[2:]),
        ]
    )
    return alt.vconcat(key, *panels).properties(
        title=title(
            text=f"Median and q99 of each arm on the six example days ({name})",
            lines=[
                (
                    "Power as a share of the stored effective capacity; daylight hours only. Same "
                    "six forecast-clear day-ahead farm-days as the per-arm galleries."
                )
            ],
        )
    )


def horizon(*, picked: pl.DataFrame, arms: tuple[str, ...]) -> alt.VConcatChart:
    """Figure 4: the forecast behind example day 3 over its 14 days, against observed power."""
    day = picked.filter(pl.col("example") == 3).row(0, named=True)
    days_since = (
        (
            pl.col("valid_time") - pl.duration(minutes=15) - pl.col("power_fcst_init_time")
        ).dt.total_minutes()
        / 1440.0
    ).alias("days")
    forecast = pl.concat([day_forecast(arm=a, day=day, whole_run=True) for a in arms]).with_columns(
        days_since
    )
    observed = day_observed(day=day, whole_run=True).with_columns(days_since)
    x = alt.X(
        "days:Q",
        scale=alt.Scale(domain=[0, 14], nice=False),
        axis=alt.Axis(values=list(range(0, 15, 2)), title="Days since the forecast origin"),
    )
    top = top_of(forecasts=[forecast], observed=[observed])
    y = alt.Y(
        "q05:Q", title="Power / stored capacity", scale=alt.Scale(domain=[0, top], nice=False)
    )
    panels = [
        alt.LayerChart(
            layer=[
                alt.Chart(
                    forecast.filter(pl.col("arm") == ARM_NAMES[a]),
                    mark=mark(
                        "area", color=ARM_COLOURS[a], opacity=HORIZON_BAND_OPACITY, clip=True
                    ),
                ).encode(x=x, y=y, y2="q95:Q"),
                alt.Chart(
                    forecast.filter(pl.col("arm") == ARM_NAMES[a]),
                    mark=mark("line", color=ARM_COLOURS[a], strokeWidth=1.2, clip=True),
                ).encode(x=x, y="q50:Q"),
                alt.Chart(
                    observed,
                    mark=mark(
                        "circle", color=ocf.BLACK_1, opacity=OBSERVED_OPACITY, size=12, clip=True
                    ),
                ).encode(x=x, y="observed:Q"),
            ],
            width=PLOT_WIDTH,
            height=150,
            title=f"Arm {ARM_NAMES[a]}",
        )
        for a in arms
    ]
    key = key_row(
        rows=[
            [Glyph(kind="dot", label="observed power", opacity=OBSERVED_OPACITY, size=12)],
            *(
                [
                    Glyph(
                        kind="swatch",
                        label=f"{ARM_NAMES[a]}: q05 to q95",
                        colour=ARM_COLOURS[a],
                        opacity=HORIZON_BAND_OPACITY,
                    ),
                    Glyph(kind="line", label="median", colour=ARM_COLOURS[a], stroke=1.2),
                ]
                for a in arms
            ),
        ]
    )
    return alt.vconcat(key, *panels).properties(
        title=title(
            text="One forecast's 14-day horizon (the forecast behind example day 3)",
            lines=[
                (
                    "Power as a share of the stored effective capacity; one panel per arm on the "
                    "same axes, so the widths of the q05-to-q95 bands compare by lead. Observed "
                    "power exists only on the headline rows, so night half-hours carry no dot."
                )
            ],
        )
    )


# ---------------------------------------------------------------------------------------------
# Figure 2: believability and the upper tail
# ---------------------------------------------------------------------------------------------


TAIL_METRICS: Final[tuple[tuple[str, str, float | None, str], ...]] = (
    (
        "B",
        "B: share of forecast-clear days above the day's q99 (%; smaller is better)",
        5.0,
        "part 1's bar, decides nothing",
    ),
    ("above_q99", "Share of headline rows above q99 (%; nominal 1%)", 1.0, "nominal 1%"),
    ("T", "T: mean q95 and q99 pinball loss, forecast-clear (points; smaller is better)", None, ""),
    ("crps", "Daylight CRPS (points of capacity; smaller is better)", None, ""),
)


def tail_chart(
    *, contrasts: pl.DataFrame, systems: list[tuple[str, str]], name: str
) -> alt.VConcatChart:
    """Figure 2: each system's B, share above q99, T, and CRPS with 95% intervals.

    Args:
        contrasts: The scorer's contrast table.
        systems: (arm, label of its absolute row) in row order.
        name: The figure's group, for the title.

    Returns:
        A vertical concatenation of the four panels.
    """
    present = [
        (arm, label) for arm, label in systems if contrasts.filter(pl.col("label") == label).height
    ]
    n = len(present)
    y_scale = alt.Scale(domain=[n - 0.5, -0.5])
    label_expr = (
        "{"
        + ", ".join(f"{i}: '{ARM_NAMES[a]}'" for i, (a, _) in enumerate(present))
        + "}[datum.value]"
    )
    stripes = pl.DataFrame({"top": [i - 0.5 for i in range(1, n, 2)]}).with_columns(
        bottom=pl.col("top") + 1
    )
    arms = tuple(a for a, _ in present)
    panels = []
    for metric, metric_title, rule, rule_label in TAIL_METRICS:
        rows = [
            {"row": i, "arm": ARM_NAMES[arm]} | {k: r[k] for k in ("point", "lower_95", "upper_95")}
            for i, (arm, label) in enumerate(present)
            for r in contrasts.filter(
                (pl.col("label") == label) & (pl.col("metric") == metric)
            ).rows(named=True)
        ]
        data = pl.DataFrame(rows)
        axis = alt.Axis(
            values=list(range(n)),
            labelExpr=label_expr,
            ticks=False,
            domain=False,
            grid=False,
            title=None,
        )
        layers = [
            alt.Chart(stripes, mark=mark("rect", color=STRIPE_COLOUR)).encode(
                y=alt.Y("top:Q", scale=y_scale, axis=axis),
                y2="bottom:Q",
                x=alt.value(0),
                x2=alt.value(PLOT_WIDTH - 120),
            ),
            alt.Chart(data, mark=mark("rule", strokeWidth=1.5, strokeCap=INTERVAL_CAP)).encode(
                x=alt.X("lower_95:Q", title=metric_title, scale=alt.Scale(zero=False)),
                x2="upper_95:Q",
                y=alt.Y("row:Q", scale=y_scale, axis=axis),
                color=colour_scale(arms=arms),
            ),
            alt.Chart(data, mark=mark("circle", size=60, opacity=1.0)).encode(
                x="point:Q",
                y=alt.Y("row:Q", scale=y_scale, axis=axis),
                color=colour_scale(arms=arms),
            ),
        ]
        if rule is not None:
            reference = pl.DataFrame({"x": [rule], "label": [rule_label]})
            layers += [
                alt.Chart(
                    reference,
                    mark=mark("rule", color=REFERENCE_COLOUR, strokeDash=DASH, strokeWidth=1),
                ).encode(x="x:Q"),
                alt.Chart(
                    reference,
                    mark=mark(
                        "text", align="left", dx=4, dy=-2, baseline="bottom", color=REFERENCE_COLOUR
                    ),
                ).encode(x="x:Q", y=alt.value(0), text="label:N"),
            ]
        panels.append(alt.layer(*layers).properties(width=PLOT_WIDTH - 120, height=26 * n))
    key = key_row(
        rows=[
            [
                Glyph(
                    kind="interval",
                    label="dot and line: value and 95% interval, in the arm's colour",
                    colour=STYLE_COLOUR,
                    stroke=1.5,
                    size=60,
                ),
                Glyph(
                    kind="vline",
                    label="dashed rule: labelled reference",
                    dash=tuple(DASH),
                    stroke=1,
                ),
            ],
            arm_glyphs(arms=arms[:3], kind="interval", stroke=1.5),
            arm_glyphs(arms=arms[3:], kind="interval", stroke=1.5),
        ]
    )
    return alt.vconcat(key, *panels).properties(
        title=title(
            text=f"Believability and the upper tail by arm ({name})",
            lines=[
                (
                    "Served forecasts on part 1's 434,600 daylight headline rows and 477 "
                    "forecast-clear day-ahead farm-days, six metered solar farms. Intervals "
                    "resample "
                    "the seeds and 14-day blocks of origins jointly."
                )
            ],
        )
    )


# ---------------------------------------------------------------------------------------------
# Figure 3: losses and learned parameters
# ---------------------------------------------------------------------------------------------


def history(*, arm: str, refit_index: int, seed: int = 100) -> dict | None:
    """Return one fit's loss and parameter history, or None when it does not exist."""
    path = paths.table_path(arm=arm, refit=paths.REFITS[refit_index], seed=seed).with_suffix(
        ".json"
    )
    return json.loads(path.read_text()) if path.exists() else None


def loss_chart(*, arms: tuple[str, ...]) -> alt.VConcatChart:
    """Figure 3: training and stopping-window loss per epoch, a panel per arm, seed 100."""
    refit_names = [f"refit {i + 1}" for i in range(len(paths.REFITS))]
    colour = alt.Color(
        "refit:N", scale=alt.Scale(domain=refit_names, range=list(REFIT_COLOURS)), legend=None
    )
    panels = []
    for arm in arms:
        rows, stored = [], []
        for r, refit_name in enumerate(refit_names):
            record = history(arm=arm, refit_index=r)
            if record is None:
                continue
            for kind, values in (
                ("training", record["train"]),
                ("stopping window", record["stop"]),
            ):
                rows += [
                    {"refit": refit_name, "kind": kind, "epoch": e + 1, "loss": v}
                    for e, v in enumerate(values)
                ]
            stored.append({"refit": refit_name, "epoch": record["best_epoch"]})
        if not rows:
            continue
        data = pl.DataFrame(rows)
        x = alt.X("epoch:Q", title="Epoch", scale=alt.Scale(domain=[1, 20], nice=False))
        panels.append(
            alt.layer(
                alt.Chart(data.filter(pl.col("kind") == "training"), mark=mark("line")).encode(
                    x=x,
                    y=alt.Y(
                        "loss:Q", title="Mean negative log likelihood", scale=alt.Scale(zero=False)
                    ),
                    color=colour,
                ),
                alt.Chart(
                    data.filter(pl.col("kind") == "stopping window"),
                    mark=mark("line", strokeDash=DASH),
                ).encode(x=x, y="loss:Q", color=colour),
                alt.Chart(
                    pl.DataFrame(stored),
                    mark=mark("rule", strokeDash=DOT_DASH, strokeWidth=STORED_EPOCH_STROKE),
                ).encode(x="epoch:Q", color=colour),
            ).properties(width=PLOT_WIDTH, height=120, title=f"Arm {ARM_NAMES[arm]}")
        )
    key = key_row(
        rows=[
            [
                Glyph(kind="line", label="solid: training loss", colour=STYLE_COLOUR),
                Glyph(
                    kind="line",
                    label="dashed: stopping-window loss",
                    colour=STYLE_COLOUR,
                    dash=tuple(DASH),
                ),
                Glyph(
                    kind="vline",
                    label="dotted rule: stored epoch",
                    colour=STYLE_COLOUR,
                    dash=tuple(DOT_DASH),
                    stroke=STORED_EPOCH_STROKE,
                ),
                Glyph(kind="text", label="(each in its refit's colour)"),
            ],
            [
                Glyph(kind="line", label=name, colour=c)
                for name, c in zip(refit_names, REFIT_COLOURS, strict=True)
            ],
        ]
    )
    return alt.vconcat(key, *panels).properties(
        title=title(
            text="Training and stopping-window loss by epoch, seed 100",
            lines=[
                (
                    "Each arm has its own panel and y-axis: arm TA's loss is in units of 1.025 "
                    "times "
                    "the farm's capacity and sits about log(1.025) per row away from the others. "
                    "Refits 1 to 3 start on the first days of three quarters."
                )
            ],
        )
    )


def parameter_chart() -> alt.VConcatChart | None:
    """Figure 3's second chart: the learned capacity parameters by epoch, averaged over farms.

    Only the mean over the six farms is drawn, so no single farm's scale or spread (and no farm at
    the bound of its scale) can be read from a public chart.
    """
    series = [
        ("D", "location", "D's scale", ARM_COLOURS["D"], "scale"),
        ("E", "location", "E's scale", ARM_COLOURS["E"], "scale"),
        ("C", "spread", "C's spread", ARM_COLOURS["C"], "spread"),
        ("D", "spread", "D's spread", ARM_COLOURS["D"], "spread"),
    ]
    records = []
    for arm, name, label, _, axis in series:
        record = history(arm=arm, refit_index=0)
        if record is None or name not in record.get("parameters", {}):
            continue
        for e, values in enumerate(record["parameters_per_epoch"]):
            raw = np.asarray(values[name], dtype=np.float64)
            records.append(
                {
                    "series": label,
                    "epoch": e + 1,
                    "value": float(np.mean(np.exp(raw) if name == "location" else raw)),
                    "stored": e + 1 == record["best_epoch"],
                    "axis": axis,
                }
            )
    if not records:
        return None
    data = pl.DataFrame(records)
    colour = alt.Color(
        "series:N",
        scale=alt.Scale(domain=[s[2] for s in series], range=[s[3] for s in series]),
        legend=None,
    )
    x = alt.X("epoch:Q", title="Epoch", scale=alt.Scale(domain=[1, 20], nice=False))
    scale = data.filter(pl.col("axis") == "scale")
    spread = data.filter(pl.col("axis") == "spread")
    left = alt.LayerChart(
        layer=[
            alt.Chart(scale, mark=mark("line")).encode(
                x=x,
                y=alt.Y(
                    "value:Q",
                    title="Mean per-farm scale exp(lambda)",
                    scale=alt.Scale(zero=False),
                ),
                color=colour,
            ),
            alt.Chart(scale.filter(pl.col("stored")), mark=mark("circle", size=40)).encode(
                x=x, y="value:Q", color=colour
            ),
        ]
    )
    right = alt.LayerChart(
        layer=[
            alt.Chart(spread, mark=mark("line", strokeDash=DASH)).encode(
                x=x,
                y=alt.Y(
                    "value:Q",
                    title="Mean spread sigma (log units)",
                    axis=alt.Axis(orient="right"),
                ),
                color=colour,
            ),
            alt.Chart(spread.filter(pl.col("stored")), mark=mark("circle", size=40)).encode(
                x=x, y="value:Q", color=colour
            ),
        ]
    )
    plot = alt.LayerChart(
        layer=[left, right],
        resolve=alt.Resolve(scale=alt.ScaleResolveMap(y="independent")),
        width=PLOT_WIDTH - 40,
        height=160,
    )
    key = key_row(
        rows=[
            [
                Glyph(kind="line", label=series[0][2], colour=series[0][3]),
                Glyph(kind="line", label=series[1][2], colour=series[1][3]),
                Glyph(
                    kind="dot",
                    label="stored epoch, in the line's colour",
                    colour=STYLE_COLOUR,
                    size=40,
                ),
            ],
            [
                Glyph(
                    kind="line",
                    label=series[2][2] + " (right axis)",
                    colour=series[2][3],
                    dash=tuple(DASH),
                ),
                Glyph(
                    kind="line",
                    label=series[3][2] + " (right axis)",
                    colour=series[3][3],
                    dash=tuple(DASH),
                ),
            ],
        ]
    )
    return alt.vconcat(key, plot).properties(
        title=title(
            text="Learned capacity parameters by epoch, refit 1, seed 100, mean over six farms",
            lines=[
                (
                    "Solid lines: the mean per-farm scale (1.0 means each farm's capacity_before) "
                    "on the left axis. Dashed lines: the mean spread of the log capacity on the "
                    "right axis. Arm colours as in every chart."
                )
            ],
        )
    )


# ---------------------------------------------------------------------------------------------
# Figures 5 to 8: arm F's estimator
# ---------------------------------------------------------------------------------------------


def saturation_chart() -> alt.VConcatChart:
    """Figure 5: bin quantiles over the hinge height against irradiance over G_sat, all farms."""
    stored = pl.read_parquet(paths.CAPACITY_DIR / "saturation.parquet").filter(pl.col("saturates"))
    table = stored.filter(pl.col("version") != capacity.KNOWN_ANSWER_VERSION)
    count = stored.filter(pl.col("version") == capacity.KNOWN_ANSWER_VERSION)["site"].n_unique()
    known = f"{count} {'farm' if count == 1 else 'farms'}"
    points = [
        {"x": g / row["g_sat"], "y": q / row["height"]}
        for row in table.iter_rows(named=True)
        for g, q, _ in json.loads(row["bins"])
    ]
    data = pl.DataFrame(points)
    top = max(2.0, float(np.max(data["x"].to_numpy())))
    hinge = pl.DataFrame({"x": [0.0, 1.0, top], "y": [0.0, 1.0, 1.0]})
    x = alt.X(
        "x:Q",
        title="Irradiance / the farm's saturating irradiance G_sat",
        scale=alt.Scale(domain=[0, top], nice=False),
    )
    rules = pl.DataFrame({"x": [1.0, capacity.COMFORT_FACTOR]})
    plot = alt.layer(
        alt.Chart(data, mark=mark("circle", color=ocf.DATA_BLUE, size=14, opacity=0.6)).encode(
            x=x, y=alt.Y("y:Q", title="0.9 quantile of power / hinge height")
        ),
        alt.Chart(hinge, mark=mark("line", color=ocf.BLACK_1)).encode(x=x, y="y:Q"),
        alt.Chart(rules.head(1), mark=mark("rule", color=ocf.BLACK_1, strokeDash=DASH)).encode(
            x="x:Q"
        ),
        alt.Chart(
            rules.tail(1),
            mark=mark("rule", color=ocf.BRAND_ORANGE, strokeDash=DOT_DASH, strokeWidth=1.5),
        ).encode(x="x:Q"),
    ).properties(width=PLOT_WIDTH, height=240)
    key = key_row(
        rows=[
            [
                Glyph(
                    kind="dot",
                    label=(
                        f"one irradiance bin, pooled over the {table.height} refit thresholds "
                        f"that saturate ({table['site'].n_unique()} farms)"
                    ),
                    colour=ocf.DATA_BLUE,
                    size=14,
                    opacity=0.6,
                ),
                Glyph(kind="line", label="normalised hinge"),
            ],
            [
                Glyph(kind="vline", label="1.0: G_sat", dash=tuple(DASH), stroke=1),
                Glyph(
                    kind="vline",
                    label="1.15 G_sat: update-day threshold",
                    colour=ocf.BRAND_ORANGE,
                    dash=tuple(DOT_DASH),
                    stroke=1.5,
                ),
            ],
        ]
    )
    g_sat = table["g_sat"]
    return alt.vconcat(key, plot).properties(
        title=title(
            text="How the saturation threshold is found",
            lines=[
                (
                    f"Every refit threshold that saturates pooled, with no farm label: "
                    f"{table.height} fits at {table['site'].n_unique()} farms; at the known-answer "
                    f"threshold {known} saturate{'s' if count == 1 else ''}. G_sat ranges from "
                    f"{float(np.min(g_sat.to_numpy())):.0f} to "
                    f"{float(np.max(g_sat.to_numpy())):.0f} W/m² over the fits. Half-hours with a "
                    "clear-sky "
                    "index of at least 0.9 and the sun at least 20 degrees up."
                )
            ],
        )
    )


def known_answer_chart(*, gates: dict) -> alt.VConcatChart:
    """Figure 6: recall of planted steps against update days, and four example runs."""
    table = pl.read_parquet(paths.CAPACITY_DIR / "known_answer.parquet")
    recall = (
        known_answer.recall_table(table=table)
        .filter(pl.col("part") == "test")
        .with_columns(size=pl.col("scenario").str.extract(r"([0-9.]+)$").cast(pl.Float64))
        .group_by("size", "horizon")
        .agg(recall=(pl.col("recall") * pl.col("starts")).sum() / pl.col("starts").sum())
        .with_columns(
            step=(pl.col("size") * 100).round(0).cast(pl.Int64).cast(pl.String) + "% step"
        )
        .sort("size", "horizon")
    )
    steps = [f"{round(s * 100)}% step" for s in STEP_SIZES]
    step_colours = [ocf.DATA_BLUE, ocf.BRAND_ORANGE, ocf.DATA_GREEN, ocf.BLACK_1]
    colour = alt.Color("step:N", scale=alt.Scale(domain=steps, range=step_colours), legend=None)
    x = alt.X(
        "horizon:Q",
        title="Update days since the planted step",
        scale=alt.Scale(domain=[0, 45], nice=False),
    )
    bar = pl.DataFrame({"horizon": [BAR_HORIZON], "recall": [BAR_RECALL]})
    part_a = alt.layer(
        alt.Chart(
            recall, mark=mark("line", point=alt.OverlayMarkDef(aria=False, filled=True))
        ).encode(
            x=x,
            y=alt.Y(
                "recall:Q",
                title="Recall (share of planted steps found)",
                scale=alt.Scale(domain=[0, 1]),
            ),
            color=colour,
        ),
        alt.Chart(
            bar, mark=mark("point", shape="diamond", filled=True, size=90, color=ocf.BLACK_1)
        ).encode(x=x, y="recall:Q"),
    ).properties(
        width=PLOT_WIDTH,
        height=180,
        title=(
            "(a) Recall of planted steps, both signs, test part: bar 1 "
            + ("passes" if gates["bars"].get("bar1", False) else "FAILED")
        ),
    )
    test = table.filter(pl.col("part") == "test")
    widen = float(gates["widen"])
    runs = []
    for scenario, name in EXAMPLE_RUNS:
        rows = test.filter(pl.col("scenario") == scenario)
        if not rows.height:
            continue
        starts = rows["start"].unique().sort()
        start = starts[len(starts) // 2]
        chosen = rows.filter(pl.col("start") == start)
        run = chosen.filter(pl.col("farm") == chosen["farm"][0]).sort("after")
        half = (
            e618.Z90
            * (
                (widen * run["sigma"]) ** 2 / run["n_last"]
                + (capacity.DRIFT_PER_YEAR * capacity.ORIGIN_GAP_DAYS / 365.25) ** 2
            ).sqrt()
        )
        median = run["truth"] + run["error"]
        runs.append(
            pl.DataFrame(
                {
                    "run": name,
                    "after": run["after"],
                    "truth": run["truth"].exp(),
                    "median": median.exp(),
                    "low": (median - half).exp(),
                    "high": (median + half).exp(),
                }
            )
        )
    panels = []
    for frame in runs:
        xr = alt.X("after:Q", title="Update days since the start of the run")
        panels.append(
            alt.layer(
                alt.Chart(frame, mark=mark("area", color=ocf.DATA_BLUE_LIGHT, opacity=0.6)).encode(
                    x=xr,
                    y=alt.Y(
                        "low:Q", title="Level / level before the run", scale=alt.Scale(zero=False)
                    ),
                    y2="high:Q",
                ),
                alt.Chart(frame, mark=mark("line", color=ocf.DATA_BLUE)).encode(x=xr, y="median:Q"),
                alt.Chart(frame, mark=mark("line", color=ocf.BLACK_1, strokeDash=DASH)).encode(
                    x=xr, y="truth:Q"
                ),
            ).properties(width=PLOT_WIDTH, height=90, title=f"(b) {frame['run'][0]}")
        )
    key = key_row(
        rows=[
            [
                Glyph(kind="interval", label=s, colour=c, size=30)
                for s, c in zip(steps, step_colours, strict=True)
            ],
            [Glyph(kind="dot", label="bar 1: 80% by 15 update days", shape="diamond", size=90)],
            [
                Glyph(kind="line", label="planted truth", dash=tuple(DASH)),
                Glyph(kind="line", label="causal median", colour=ocf.DATA_BLUE),
                Glyph(
                    kind="swatch",
                    label="90% level interval",
                    colour=ocf.DATA_BLUE_LIGHT,
                    opacity=0.6,
                ),
            ],
        ]
    )
    return alt.vconcat(key, part_a, *panels).properties(
        title=title(
            text="The estimator finds planted capacity changes",
            lines=[
                (
                    "Planted on each tested farm's own update-day series (test part), pooled over "
                    "farms and step directions in (a). Bar 1 "
                    + (
                        "passes"
                        if gates["bars"].get("bar1", False)
                        else "(80% recall by 15 update days) failed"
                    )
                    + ", so "
                    + (
                        "the farms that pass it can be active in arm F."
                        if gates["bars"].get("bar1", False)
                        else "arm F is inconclusive and its activity gate fails too."
                    )
                    + " Each run in (b) is the middle start day of its scenario; its interval is "
                    "the one served at the origin 3 days after each update day, as the bar-2 "
                    "coverage reads it, so its drift term covers those 3 days."
                )
            ],
        )
    )


def site_capacity() -> dict[str, tuple[int, float]]:
    """Return each estimator site's `time_series_id` and stored effective capacity (MW)."""
    return {
        str(r["site"]): (int(r["time_series_id"]), float(r["effective_capacity_mw"]))
        for r in pv_sites().iter_rows(named=True)
    }


def serving_version(updates: pl.DataFrame) -> pl.DataFrame:
    """Keep each update day once: at the threshold of the refit that serves the day.

    A day before refit 1 takes refit 1's threshold, as the deliverable's estimates do.
    """
    refits = [r.date() for r in paths.REFITS]
    versions = [capacity.refit_version(r) for r in paths.REFITS]
    index = np.maximum(
        np.searchsorted(
            np.asarray(refits, dtype="datetime64[D]"), updates["day"].to_numpy(), side="right"
        )
        - 1,
        0,
    )
    return updates.filter(pl.col("version") == pl.Series([versions[i] for i in index]))


def capacity_chart(*, labels: dict[int, str]) -> alt.VConcatChart:
    """Figure 7 (private): each farm's causal capacity over the stored capacity through time."""
    estimates = pl.read_parquet(capacity.ESTIMATES_PATH)
    updates = serving_version(
        pl.read_parquet(paths.CAPACITY_DIR / "update_days.parquet").filter(pl.col("update"))
    )
    sites = site_capacity()
    panels = []
    for site in sorted(estimates["site"].unique().to_list(), key=lambda s: labels[sites[s][0]]):
        ts_id, stored = sites[site]
        mine = updates.filter(pl.col("site") == site)
        if not mine.height:
            continue
        first = mine["day"].sort()[0]
        rows = estimates.filter(pl.col("site") == site).select(
            years=(pl.col("origin_date") - pl.lit(first)).dt.total_days() / 365.25,
            median=pl.col("median_mw") / stored,
            low=pl.col("level_p05_mw") / stored,
            high=pl.col("level_p95_mw") / stored,
        )
        dots = mine.select(
            years=(pl.col("day") - pl.lit(first)).dt.total_days() / 365.25,
            value=pl.col("z").exp() / stored,
        )
        x = alt.X("years:Q", title="Years since the farm's first update day")
        panels.append(
            alt.layer(
                alt.Chart(rows, mark=mark("area", color=ocf.DATA_BLUE_LIGHT, opacity=0.6)).encode(
                    x=x,
                    y=alt.Y("low:Q", title="Capacity / stored", scale=alt.Scale(zero=False)),
                    y2="high:Q",
                ),
                alt.Chart(rows, mark=mark("line", color=ocf.DATA_BLUE)).encode(x=x, y="median:Q"),
                alt.Chart(dots, mark=mark("circle", color=ocf.BRAND_ORANGE, size=10)).encode(
                    x=x, y="value:Q"
                ),
                alt.Chart(
                    pl.DataFrame({"y": [1.0]}),
                    mark=mark("rule", color=ocf.BLACK_1, strokeDash=DASH),
                ).encode(y="y:Q"),
            ).properties(width=PLOT_WIDTH, height=90, title=labels[ts_id])
        )
    key = key_row(
        rows=[
            [
                Glyph(kind="line", label="causal median", colour=ocf.DATA_BLUE),
                Glyph(
                    kind="swatch",
                    label="90% level interval",
                    colour=ocf.DATA_BLUE_LIGHT,
                    opacity=0.6,
                ),
                Glyph(kind="dot", label="update-day observation", colour=ocf.BRAND_ORANGE, size=10),
                Glyph(kind="line", label="1.0: stored capacity", dash=tuple(DASH)),
            ]
        ]
    )
    return alt.vconcat(key, *panels).properties(
        title=title(
            text="Estimated effective capacity through time (private)",
            lines=["Capacity as a share of each farm's stored effective capacity."],
        )
    )


def now_chart(*, labels: dict[int, str]) -> alt.VConcatChart:
    """Figure 8 (private): the capacity at the latest origin and at the latest refit, per farm."""
    now = pl.read_parquet(capacity.NOW_PATH)
    rows = [
        {
            "farm": labels[int(r["time_series_id"])],
            "when": name,
            "median": r[f"{prefix}_median_share"],
            "low": r[f"{prefix}_level_p05_share"],
            "high": r[f"{prefix}_level_p95_share"],
            "offset": -0.15 if name == "latest origin" else 0.15,
        }
        for r in now.iter_rows(named=True)
        for name, prefix in (("latest origin", "latest_origin"), ("latest refit", "latest_refit"))
        if r[f"{prefix}_median_share"] is not None
    ]
    data = pl.DataFrame(rows)
    farms = sorted(data["farm"].unique().to_list())
    data = data.with_columns(
        y=pl.col("farm").replace_strict(
            {f: i for i, f in enumerate(farms)}, return_dtype=pl.Float64
        )
        + pl.col("offset")
    )
    y_scale = alt.Scale(domain=[len(farms) - 0.5, -0.5])
    axis = alt.Axis(
        values=list(range(len(farms))),
        labelExpr="{" + ", ".join(f"{i}: '{f}'" for i, f in enumerate(farms)) + "}[datum.value]",
        title=None,
        grid=False,
    )
    layers = []
    for name, shape, filled, colour in (
        ("latest origin", "circle", True, ocf.DATA_BLUE),
        ("latest refit", "diamond", False, ocf.BRAND_ORANGE),
    ):
        part = data.filter(pl.col("when") == name)
        layers += [
            alt.Chart(
                part, mark=mark("rule", color=colour, strokeWidth=1.5, strokeCap=INTERVAL_CAP)
            ).encode(
                x=alt.X(
                    "low:Q",
                    title="Capacity / stored effective capacity",
                    scale=alt.Scale(zero=False),
                ),
                x2="high:Q",
                y=alt.Y("y:Q", scale=y_scale, axis=axis),
            ),
            alt.Chart(
                part, mark=mark("point", shape=shape, filled=filled, size=70, color=colour)
            ).encode(x="median:Q", y=alt.Y("y:Q", scale=y_scale, axis=axis)),
        ]
    layers.append(
        alt.Chart(
            pl.DataFrame({"x": [1.0]}), mark=mark("rule", color=ocf.BLACK_1, strokeDash=DASH)
        ).encode(x="x:Q")
    )
    key = key_row(
        rows=[
            [
                Glyph(
                    kind="interval",
                    label="latest origin: median and 90% level interval",
                    colour=ocf.DATA_BLUE,
                    stroke=1.5,
                    size=70,
                ),
                Glyph(kind="vline", label="1.0: stored capacity", dash=tuple(DASH), stroke=1),
            ],
            [
                Glyph(
                    kind="interval",
                    label="latest refit: median and 90% level interval",
                    colour=ocf.BRAND_ORANGE,
                    stroke=1.5,
                    size=70,
                    shape="diamond",
                    filled=False,
                )
            ],
        ]
    )
    return alt.vconcat(
        key, alt.layer(*layers).properties(width=PLOT_WIDTH, height=34 * len(farms))
    ).properties(
        title=title(
            text="The capacity now (private)",
            lines=["Capacity as a share of each farm's stored effective capacity."],
        )
    )


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------


def save(*, chart: alt.TopLevelMixin, name: str, public: bool, written: list[Path]) -> None:
    """Write a chart's optimised SVG to the docs or private folder, and its PNG to the private one.

    The PNG only checks the render, so it never goes to `docs/`: it goes to `charts/png/`.
    """
    folder = analysis.FOLDERS.page if public else analysis.FOLDERS.private_charts
    pngs = analysis.FOLDERS.private_charts / "png"
    folder.mkdir(parents=True, exist_ok=True)
    pngs.mkdir(parents=True, exist_ok=True)
    svg = folder / f"{name}.svg"
    png = pngs / f"{name}.png"
    chart.save(svg)
    chart.save(png, scale_factor=1.0)
    e742_charts.optimise(svg)
    size = svg.stat().st_size
    if size >= SVG_LIMIT_BYTES:
        msg = f"{name}.svg is {size:,} bytes, over the 500 KB limit"
        raise AssertionError(msg)
    written += [svg, png]
    print(f"wrote {svg} ({size / 1000:.0f} KB) and {png}", flush=True)


def chart_inputs() -> list[Path]:
    """Return every input file that exists among those the figures read."""
    candidates = [
        *(served_path(a) for a in (*analysis.ARMS, "R2-20", "PA-20")),
        analysis.FOLDERS.scores / "farm_days.parquet",
        analysis.FOLDERS.scores / "contrasts.parquet",
        paths.E775_BASE_ROWS_PATH,
        paths.E775_LABELS_PATH,
        *(
            paths.CAPACITY_DIR / n
            for n in ("saturation.parquet", "update_days.parquet", "known_answer.parquet")
        ),
        paths.CAPACITY_DIR / "gates.json",
        capacity.ESTIMATES_PATH,
        capacity.NOW_PATH,
        *(
            paths.table_path(arm=a, refit=r, seed=100).with_suffix(".json")
            for a in paths.FITTED_ARMS
            for r in paths.REFITS
        ),
    ]
    return sorted({p for p in candidates if p.exists()})


def available(arms: tuple[str, ...]) -> tuple[str, ...]:
    """Return the arms whose served forecast exists."""
    return tuple(a for a in arms if served_path(a).exists())


def main() -> None:  # noqa: PLR0912, PLR0915 - one figure per branch
    """Draw every requested figure whose inputs exist."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="+", type=int, default=list(range(1, 9)))
    parser.add_argument("--check-dir", type=Path, default=None)
    args = parser.parse_args()
    if paths.IS_SMOKE:
        parser.error("the analysis reads part 1's headline rows; run without E00777_DATA_DIR")
    if args.check_dir is not None:
        analysis.use_check_dir(args.check_dir)
    else:
        paths.require_marker(phase="charts", data_files=MARKER_FILES)
    figures = sorted(set(args.figures))
    manifest = analysis.FOLDERS.private_charts / (
        "manifest_figures_" + "-".join(map(str, figures)) + ".json"
    )
    stamp = ""
    if not analysis.FOLDERS.check:
        stamp = e745_paths.code_stamp(
            scripts=[
                Path(__file__),
                analysis.ANALYSIS_DIR / "e00777_analysis_common.py",
                paths.CODE_DIR / "e00777_common.py",
                Path(capacity.__file__),
                Path(known_answer.__file__),
                Path(e742_charts.__file__),
            ],
            options=f"figures={figures} inputs=" + paths.inputs_digest(files=chart_inputs()),
        )
        if not paths.claim_outputs(outputs=[manifest], stamp=stamp):
            print("these figures exist with this stamp; kept", flush=True)
            return
    written: list[Path] = []
    labels = analysis.labels()
    scored = (analysis.FOLDERS.scores / "farm_days.parquet").exists() and served_path("R2").exists()
    picked = pick_days() if scored else None
    if 1 in args.figures and picked is not None:
        for arm in available(("R2", "TA", "PA", "PB", "C", "D", "E", "F")):
            save(
                chart=gallery(arm=arm, picked=picked),
                name=f"fig1_gallery_{arm}",
                public=True,
                written=written,
            )
        for arms, name in (
            (("R2", "TA", "PA", "PB"), "margin"),
            (("R2", "C", "E", "F"), "capacity"),
        ):
            present = available(arms)
            if len(present) > 1:
                save(
                    chart=overlay(arms=present, picked=picked, name=name),
                    name=f"fig1_overlay_{name}",
                    public=True,
                    written=written,
                )
    contrasts_path = analysis.FOLDERS.scores / "contrasts.parquet"
    if 2 in args.figures and contrasts_path.exists():
        contrasts = pl.read_parquet(contrasts_path)
        margin = [(a, f"absolute {a} (30)") for a in ("R2", "TA", "PA", "PB")] + [
            ("PM30", "absolute PM30 (K5)")
        ]
        cap = [("R2-20", "absolute R2 (20)")] + [
            (a, f"absolute {a} (20)") for a in ("C", "D", "E", "F")
        ]
        save(
            chart=tail_chart(contrasts=contrasts, systems=margin, name="margin arms"),
            name="fig2_tail_margin",
            public=True,
            written=written,
        )
        if contrasts.filter(pl.col("seed_set") == "20").height:
            save(
                chart=tail_chart(contrasts=contrasts, systems=cap, name="capacity arms"),
                name="fig2_tail_capacity",
                public=True,
                written=written,
            )
    if 3 in args.figures:
        fitted = tuple(a for a in paths.FITTED_ARMS if history(arm=a, refit_index=0) is not None)
        save(chart=loss_chart(arms=fitted), name="fig3_loss", public=True, written=written)
        parameters = parameter_chart()
        if parameters is not None:
            save(chart=parameters, name="fig3_parameters", public=True, written=written)
    if 4 in args.figures and picked is not None:
        save(
            chart=horizon(picked=picked, arms=available(("R2", "TA", "F"))),
            name="fig4_horizon",
            public=True,
            written=written,
        )
    if 5 in args.figures:
        save(chart=saturation_chart(), name="fig5_saturation", public=True, written=written)
    if 6 in args.figures:
        gates = json.loads((paths.CAPACITY_DIR / "gates.json").read_text())
        save(
            chart=known_answer_chart(gates=gates),
            name="fig6_known_answer",
            public=True,
            written=written,
        )
    if capacity.ESTIMATES_PATH.exists():
        if 7 in args.figures:
            save(
                chart=capacity_chart(labels=labels),
                name="fig7_capacity",
                public=False,
                written=written,
            )
        if 8 in args.figures and capacity.NOW_PATH.exists():
            save(
                chart=now_chart(labels=labels),
                name="fig8_capacity_now",
                public=False,
                written=written,
            )
    else:
        print(
            "Figures 7 and 8 wait for the deliverable's estimates.parquet and now.parquet",
            flush=True,
        )
    if picked is None:
        print(
            "Figures 1 and 4 wait for the export of R2 and the scorer's farm_days.parquet",
            flush=True,
        )
    record = {path.name: paths.file_sha256(path) for path in written}
    analysis.FOLDERS.private_charts.mkdir(parents=True, exist_ok=True)
    paths.write_json(path=manifest, payload={"figures": figures, "files": record})
    if not analysis.FOLDERS.check:
        paths.stamp_outputs(outputs=[manifest], stamp=stamp)


if __name__ == "__main__":
    paths.guarded_main(main)
