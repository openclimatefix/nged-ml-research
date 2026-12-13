"""Draw experiment 800's figures and print every number the page quotes.

The script reads stored tables only: the four committed facts files in the docs folder, the loss
histories under `fits/` of this experiment and of experiment 795, and the stored forecast tables
for the example. It fits and scores nothing. Every plotted number is printed. The charts follow
the `dataviz` skill: main OCF data colours, colour first, text-column width, every mark in a
legend, SVG through `svgo`. Values are means over the six metered solar farms in points of the
stored effective capacity (positive when the median is too high). No farm is named and no calendar
date is drawn on a farm series: the example counts days from the run, and its label is drawn from
`secrets` at run time and is neither seeded nor stored.

    PYTHONPATH=<the experiment folders> .venv/bin/python e00800_charts.py [--report]

`--report` prints the tables of numbers that the page quotes, and draws nothing.
"""

import json
import secrets
import statistics
import string
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Final, NamedTuple

import altair as alt
import e00788_decompose as e788
import e00800_common as paths
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

OUT: Final[Path] = paths.DOCS_DIR
WIDTH: Final[int] = charts.CONTENT_WIDTH_PX
PLOT_WIDTH: Final[int] = WIDTH - 120
ARM_COLOURS: Final[dict[str, str]] = {
    "E0": ocf.DATA_BLUE,
    "E0B": ocf.DATA_SKY,
    "A2": ocf.BRAND_ORANGE,
    "F": ocf.DATA_PURPLE,
    "E0F": ocf.DATA_GREEN,
    "M": ocf.BRAND_ORANGE,
    "MF": ocf.DATA_GREEN,
}
ARM_NAMES: Final[dict[str, str]] = {
    "E0": "E0: trained and fed ENS",
    "E0B": "E0B: E0 with 28-day correction",
    "A2": "A2: trained on CAMS and ERA5",
    "F": "F: A2 fine-tuned on ENS",
    "E0F": "E0F: E0 given the same fine-tune",
    "M": "M: one network on both kinds of rows",
    "MF": "MF: M fine-tuned on ENS",
}
MONTH_PANELS: Final[tuple[tuple[str, ...], ...]] = (
    ("E0", "E0B", "A2", "F", "E0F"),
    ("E0", "F", "M", "MF"),
)
MONTH_PANEL_TITLES: Final[tuple[str, str]] = (
    "Panel 1: E0, E0B, A2, F, and E0F",
    "Panel 2: E0 and F again, beside M and MF, the arms trained on both kinds of rows",
)
ERROR_AXIS_TITLE: Final[list[str]] = [
    "Error of the median",
    "(points of capacity;",
    "closer to zero is better)",
]
TRUTH_COLOUR: Final[str] = ocf.BLACK_1
HORIZON_DAYS: Final[int] = 14
EXAMPLE_REFIT: Final[str] = "2026-10-01"
EXAMPLE_SEED: Final[int] = 310
LOSS_REFIT: Final[str] = "2025-09-01"
LOSS_SEED: Final[int] = 310
MAX_DRAWS: Final[int] = 200
MIN_OBSERVED_SHARE: Final[float] = 0.95
FACTS_FILES: Final[tuple[str, ...]] = (
    "facts_dev.json",
    "facts_confirm.json",
    "facts_dev_second.json",
    "facts_confirm_second.json",
)
REFIT_NAMES: Final[tuple[str, ...]] = tuple(f"{r:%Y-%m-%d}" for r in paths.REFITS)
GPU_SECONDS_PER_HOUR: Final[float] = 3600.0
EPOCH_ZERO_TOLERANCE: Final[float] = 1e-5
pl.Config.set_tbl_rows(-1).set_tbl_cols(-1).set_tbl_width_chars(200)


def load_facts() -> dict[str, dict[str, Any]]:
    """Read the four committed facts files from the docs folder."""
    return {
        name.removeprefix("facts_").removesuffix(".json"): json.loads((OUT / name).read_text())
        for name in FACTS_FILES
    }


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write the chart as SVG next to the write-up and optimise it with svgo."""
    path = OUT / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )


def show(*, title: str, data: pl.DataFrame) -> None:
    """Print a figure's data so every plotted number is on record."""
    print(f"\n=== data of {title} ===")
    print(data)


ZERO_DASH: Final[list[int]] = [4, 3]
MONTH_NAMES: Final[tuple[str, ...]] = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)  # fmt: skip
FIRST_YEAR_END: Final[tuple[int, int]] = (2026, 9)
"""Origin months before this year-and-month belong to the first year of origins."""


def short_month(*, month: str) -> str:
    """Return `Sep Y1` for `2025-09`, counting origins before 2026-09 as year 1."""
    cycle = 1 if (int(month[:4]), int(month[5:7])) < FIRST_YEAR_END else 2
    return f"{MONTH_NAMES[int(month[5:7]) - 1]} Y{cycle}"


KEY_FONT_PX: Final[int] = 10
KEY_CHAR_PX: Final[float] = 5.3
"""The width of one character of the key's monospace text at `KEY_FONT_PX`, from a render."""
KEY_ROW_PX: Final[int] = 16
KEY_GLYPH_PX: Final[int] = 26
"""The width of a line glyph, and of a swatch, in the key."""
KEY_DOT_PX: Final[int] = 12
KEY_GAP_PX: Final[int] = 18
KEY_TITLE_PX: Final[int] = 12
BAND_OPACITY: Final[float] = 0.15
LINE_STROKE: Final[float] = 1.5
BAR_STROKE: Final[int] = 2
FIGURE_TEXT_PX: Final[int] = 560
"""The width that a key row may fill: the plot area's width."""


class Glyph(NamedTuple):
    """One entry of a key: a glyph drawn as its mark is drawn, and its label."""

    kind: str
    """One of `dotbar`, `dotbar_h`, `dot`, `diamond`, `square`, `line`, `lineband`, `dashline`."""
    label: str
    colour: str = ocf.BLACK_1
    size: int = 30
    """The area of a dot, diamond, or square, in square pixels, as drawn in the plot."""
    stroke: float = LINE_STROKE
    """The stroke width of a line or a bar, as drawn in the plot."""


def glyph_width(*, glyph: Glyph) -> int:
    """Return the horizontal space that a glyph takes, without its label."""
    return KEY_DOT_PX if glyph.kind in ("dotbar", "dot", "diamond", "square") else KEY_GLYPH_PX


def glyph_layers(*, glyph: Glyph, x: float, y: float) -> list[alt.Chart]:
    """Return the layers that draw one glyph with its left edge at `x` and its middle at `y`."""
    anchor = alt.Chart(pl.DataFrame({"x": [0]}))  # ty: ignore[missing-attribute]
    width = glyph_width(glyph=glyph)
    mid = x + width / 2
    layers: list[alt.Chart] = []
    if glyph.kind in ("line", "lineband", "dashline", "dotbar_h"):
        if glyph.kind == "lineband":
            layers.append(
                anchor.mark_rect(color=glyph.colour, opacity=BAND_OPACITY, aria=False).encode(  # ty: ignore[missing-attribute]
                    x=alt.value(x),
                    x2=alt.value(x + width),
                    y=alt.value(y - KEY_ROW_PX / 2 + 2),
                    y2=alt.value(y + KEY_ROW_PX / 2 - 2),
                )
            )
        layers.append(
            anchor.mark_rule(  # ty: ignore[missing-attribute]
                color=glyph.colour,
                strokeWidth=BAR_STROKE if glyph.kind == "dotbar_h" else glyph.stroke,
                strokeDash=ZERO_DASH if glyph.kind == "dashline" else [1, 0],
                aria=False,
            ).encode(x=alt.value(x), x2=alt.value(x + width), y=alt.value(y))
        )
        if glyph.kind == "dotbar_h":
            layers.append(
                anchor.mark_point(  # ty: ignore[missing-attribute]
                    shape="circle", filled=True, size=glyph.size, color=glyph.colour, aria=False
                ).encode(x=alt.value(mid), y=alt.value(y))
            )
        return layers
    if glyph.kind == "dotbar":
        layers.append(
            anchor.mark_rule(color=glyph.colour, strokeWidth=BAR_STROKE, aria=False).encode(  # ty: ignore[missing-attribute]
                x=alt.value(mid),
                y=alt.value(y - KEY_ROW_PX / 2 + 1),
                y2=alt.value(y + KEY_ROW_PX / 2 - 1),
            )
        )
    shape = {"diamond": "diamond", "square": "square"}.get(glyph.kind, "circle")
    layers.append(
        anchor.mark_point(  # ty: ignore[missing-attribute]
            shape=shape, filled=True, size=glyph.size, color=glyph.colour, aria=False
        ).encode(x=alt.value(mid), y=alt.value(y))
    )
    return layers


def key_row(
    *, glyphs: list[Glyph], title: str | None = None, width: int = FIGURE_TEXT_PX
) -> alt.LayerChart:
    """Return a key that draws each glyph as the mark it explains, wrapped to the plot's width.

    A Vega-Lite legend draws every entry with one symbol type, so it cannot show a dot with a bar,
    a dashed line, and a shaded band together. The key is a short chart of its own that sits above
    the panels it explains. Its glyphs take their colours, sizes, and stroke widths from the same
    constants as the marks.
    """
    layers: list[alt.Chart] = []
    x, row = 0.0, 0
    for glyph in glyphs:
        label_x = x + glyph_width(glyph=glyph) + 6
        end = label_x + KEY_CHAR_PX * len(glyph.label)
        if x > 0 and end > width:
            x, row = 0.0, row + 1
            label_x = glyph_width(glyph=glyph) + 6
            end = label_x + KEY_CHAR_PX * len(glyph.label)
        y = KEY_ROW_PX * (row + 0.5)
        layers.extend(glyph_layers(glyph=glyph, x=x, y=y))
        layers.append(
            alt.Chart(pl.DataFrame({"x": [0]}))  # ty: ignore[missing-attribute]
            .mark_text(
                align="left",
                baseline="middle",
                fontSize=KEY_FONT_PX,
                color=ocf.BLACK_1,
                aria=False,
            )
            .encode(x=alt.value(label_x), y=alt.value(y), text=alt.value(glyph.label))
        )
        x = end + KEY_GAP_PX
    chart = alt.layer(*layers).properties(width=width, height=KEY_ROW_PX * (row + 1))
    if title is not None:
        chart = chart.properties(
            title=alt.TitleParams(title, anchor="start", fontSize=KEY_TITLE_PX, offset=6)
        )
    return chart  # ty: ignore[invalid-explicit-return]


def zero_glyph(*, label: str) -> Glyph:
    """Return the key entry of the dashed zero reference rule."""
    return Glyph(kind="dashline", label=label, colour=TRUTH_COLOUR, stroke=1)


def zero_rule(*, orient: str = "y") -> alt.Chart:
    """Return the dashed zero reference rule."""
    return (
        alt.Chart(pl.DataFrame({"v": [0.0]}))
        .mark_rule(aria=False, color=TRUTH_COLOUR, strokeWidth=1, strokeDash=ZERO_DASH)  # ty: ignore[invalid-argument-type]
        .encode(**{orient: "v:Q"})  # ty: ignore[missing-attribute]
    )


def figure_error_by_month(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the error of the median by origin month in two panels of arms."""
    rows = [
        {
            "panel": index,
            "order": order,
            "month": short_month(month=month),
            "arm": ARM_NAMES[arm],
            "error": value["E"],
            "low": value["interval_E"][0],
            "high": value["interval_E"][1],
        }
        for index, arms in enumerate(MONTH_PANELS)
        for arm in arms
        for order, (month, value) in enumerate(facts["dev_second"]["per_month"][arm].items())
    ]
    data = pl.DataFrame(rows)
    show(title="error-by-month", data=data)
    months = data.filter(pl.col("order") >= 0)["month"].unique(maintain_order=True).to_list()
    panels = []
    for index, arms in enumerate(MONTH_PANELS):
        sub = data.filter(pl.col("panel") == index)
        colour = alt.Color(
            "arm:N",
            scale=alt.Scale(
                domain=[ARM_NAMES[a] for a in arms], range=[ARM_COLOURS[a] for a in arms]
            ),
            legend=None,
        )
        x = alt.X("month:N", sort=months, title="Origin month", axis=alt.Axis(labelAngle=-45))
        bars = (
            alt.Chart(sub)
            .mark_rule(aria=False, strokeWidth=BAR_STROKE)
            .encode(x=x, y="low:Q", y2="high:Q", color=colour, xOffset="arm:N")  # ty: ignore[missing-attribute]
        )
        dots = (
            alt.Chart(sub)
            .mark_point(aria=False, filled=True, size=30)
            .encode(  # ty: ignore[missing-attribute]
                x=x,
                y=alt.Y("error:Q", title=ERROR_AXIS_TITLE),
                color=colour,
                xOffset="arm:N",
            )
        )
        key = key_row(
            glyphs=[
                *(Glyph(kind="dotbar", label=ARM_NAMES[a], colour=ARM_COLOURS[a]) for a in arms),
                zero_glyph(label="Zero error"),
            ],
            title=MONTH_PANEL_TITLES[index],
        )
        panel = (bars + dots + zero_rule()).properties(width=PLOT_WIDTH, height=230)
        panels.append(alt.vconcat(key, panel, spacing=4))
    return (
        alt.vconcat(*panels)  # ty: ignore[invalid-explicit-return, missing-attribute]  # upstream ty bug astral-sh/ty#2520
        .properties(
            title=alt.TitleParams(
                "Error of the solar median by origin month, seven arms",
                subtitle=[
                    "Daylight half-hours at the six metered solar farms, all leads. Each key entry",
                    "shows a dot (mean error) and a bar (95% interval). A positive error means the",
                    "median is too high. Y1 and Y2 are the first and second year of origins.",
                ],
            )
        )
        .resolve_scale(color="independent")  # each panel has its own arms and colour key
        .configure(view={"stroke": None})
    )


CONTRAST_ROWS: Final[tuple[tuple[str, str, str, str], ...]] = (
    # (facts file, block, contrast key, label); C1, C2, and C8 are the deciding contrasts.
    ("dev", "D", "E0_vs_F", "C1: E0 minus F, 4 autumn months"),
    ("dev", "Y", "A2_vs_F", "C2: A2 minus F, 14 months"),
    ("dev", "D", "E0B_vs_F", "C8: E0B minus F, 4 autumn months"),
    ("dev", "D", "A2_vs_F", "A2 minus F, 4 autumn months"),
    ("dev", "D", "E0F_vs_F", "E0F minus F, 4 autumn months"),
    ("dev", "D", "F_vs_FB", "F minus FB, 4 autumn months"),
    ("dev", "D", "E0B_vs_FB", "E0B minus FB, 4 autumn months"),
    ("dev_second", "D", "E0_vs_M", "E0 minus M, 4 autumn months"),
    ("dev_second", "D", "E0_vs_MF", "E0 minus MF, 4 autumn months"),
    ("dev_second", "D", "F_vs_MF", "F minus MF, 4 autumn months"),
    ("confirm", "K", "E0_vs_F", "E0 minus F, November 2026"),
    ("confirm", "K", "E0B_vs_F", "E0B minus F, November 2026"),
)
METRICS: Final[tuple[tuple[str, str], ...]] = (
    ("bias", "Bias (points; positive favours the second-named arm)"),
    ("mae", "MAE of the median (points; positive favours the second-named arm)"),
    ("crps", "CRPS (points; positive favours the second-named arm)"),
)
CONTRAST_PAD_PX: Final[int] = 8
CONTRAST_PLOT_WIDTH: Final[int] = PLOT_WIDTH - 190
KIND_WIDE: Final[str] = "97.5% interval"
KIND_NARROW: Final[str] = "95% interval"
KIND_COLOURS: Final[dict[str, str]] = {KIND_WIDE: ocf.DATA_BLUE, KIND_NARROW: ocf.DATA_SKY}


def contrast_block(*, facts: dict[str, Any], source: str, block: str, key: str) -> dict[str, Any]:
    """Return one contrast's metrics, and the level of its interval.

    The facts files hold a contrast under `deciding` when its interval is 97.5% (the three
    registered deciding contrasts, and the contrasts that share their level) and under `reference`
    when its interval is 95%.
    """
    section = facts[source]
    for part in ("deciding", "reference"):
        found = section.get(part, {}).get(block, {}).get(key)
        if found is not None:
            return {"found": found, "kind": KIND_WIDE if part == "deciding" else KIND_NARROW}
    msg = f"contrast {key} on {block} not in {source}"
    raise KeyError(msg)


def figure_contrasts(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the contrasts of the page, comparator minus subject, with their intervals."""
    rows = []
    for source, block, key, label in CONTRAST_ROWS:
        entry = contrast_block(facts=facts, source=source, block=block, key=key)
        rows.extend(
            {
                "comparison": label,
                "metric": title,
                "point": entry["found"][metric]["point"],
                "low": entry["found"][metric]["interval"][0],
                "high": entry["found"][metric]["interval"][1],
                "kind": entry["kind"],
            }
            for metric, title in METRICS
        )
    data = pl.DataFrame(rows)
    show(title="contrasts", data=data)
    order = [label for _, _, _, label in CONTRAST_ROWS]
    colour = alt.Color(
        "kind:N",
        scale=alt.Scale(domain=list(KIND_COLOURS), range=list(KIND_COLOURS.values())),
        legend=None,
    )
    key = key_row(
        glyphs=[
            *(Glyph(kind="dotbar_h", label=k, colour=c) for k, c in KIND_COLOURS.items()),
            zero_glyph(label="No difference"),
        ],
        width=CONTRAST_PLOT_WIDTH,
    )
    panels = []
    for _, title in METRICS:
        sub = data.filter(pl.col("metric") == title)
        y = alt.Y("comparison:N", sort=order, title=None, axis=alt.Axis(labelLimit=215))
        bars = (
            alt.Chart(sub)
            .mark_rule(aria=False, strokeWidth=2)
            .encode(  # ty: ignore[missing-attribute]
                y=y,
                x=alt.X("low:Q", scale=alt.Scale(padding=CONTRAST_PAD_PX)),
                x2="high:Q",
                color=colour,
            )
        )
        dots = (
            alt.Chart(sub)
            .mark_point(aria=False, filled=True, size=60)
            .encode(  # ty: ignore[missing-attribute]
                y=y,
                x=alt.X(
                    "point:Q",
                    title=title,
                    scale=alt.Scale(padding=CONTRAST_PAD_PX),
                    axis=alt.Axis(labelOverlap=True),
                ),
                color=colour,
            )  # ty: ignore[missing-attribute]
        )
        panels.append(
            (bars + dots + zero_rule(orient="x")).properties(width=CONTRAST_PLOT_WIDTH, height=250)
        )
    return (
        alt.vconcat(key, *panels)  # ty: ignore[invalid-explicit-return]  # upstream ty bug astral-sh/ty#2520
        .properties(
            title=alt.TitleParams(
                "Contrasts between arms, comparator minus subject",
                subtitle=[
                    "Six metered solar farms. Each key entry shows a dot (point estimate) and",
                    "a bar (interval, widened by sqrt(4/3)). C1, C2, and C8 are the registered",
                    "deciding contrasts. FB is F with the trailing 28-day correction.",
                ],
            )
        )
        .configure(view={"stroke": None})
    )


LEAD_ARMS: Final[tuple[str, ...]] = ("E0", "A2", "F", "E0F")
LEAD_AXIS_TITLE: Final[list[str]] = ["Error of the median (points;", "closer to zero is better)"]


def figure_lead_bands(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the mean error by lead day in each autumn for E0, A2, F, and E0F."""
    rows = [
        {
            "autumn": "First autumn (Sep and Oct, year 1)"
            if year == "year1"
            else "Second autumn (Sep and Oct, year 2)",
            "arm": ARM_NAMES[arm],
            "day": int(day),
            "error": value,
        }
        for year, arms in facts["dev"]["lead_bands"].items()
        for arm, days in arms.items()
        for day, value in days.items()
    ]
    data = pl.DataFrame(rows)
    show(title="error-by-lead-day", data=data)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(
            domain=[ARM_NAMES[a] for a in LEAD_ARMS], range=[ARM_COLOURS[a] for a in LEAD_ARMS]
        ),
        legend=None,
    )
    key = key_row(
        glyphs=[
            *(Glyph(kind="line", label=ARM_NAMES[a], colour=ARM_COLOURS[a]) for a in LEAD_ARMS),
            zero_glyph(label="Zero error"),
        ]
    )
    panels = []
    for autumn in data["autumn"].unique(maintain_order=True).to_list():
        lines = (
            alt.Chart(data.filter(pl.col("autumn") == autumn))
            .mark_line(aria=False, strokeWidth=LINE_STROKE)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X(
                    "day:Q", title="Lead (days after the run)", axis=alt.Axis(values=[0, 7, 14])
                ),
                y=alt.Y("error:Q", title=LEAD_AXIS_TITLE),
                color=colour,
            )
        )
        panels.append((lines + zero_rule()).properties(width=PLOT_WIDTH, height=180, title=autumn))
    return (
        alt.vconcat(key, *panels)  # ty: ignore[invalid-explicit-return]  # upstream ty bug astral-sh/ty#2520
        .properties(
            title=alt.TitleParams(
                "Error by lead day in each autumn",
                subtitle=[
                    "Daylight half-hours, six farms. A positive error means the median is too high."
                ],
            )
        )
        .configure(view={"stroke": None})
    )


def read_history(*, root: Path, family: str) -> dict[str, Any]:
    """Return the loss history of one fit of the loss figure."""
    path = root / "fits" / family / f"refit={LOSS_REFIT}_seed={LOSS_SEED}.json"
    return json.loads(path.read_text())


LOSS_PAIRS: Final[tuple[tuple[str, str, str, str], ...]] = (
    ("A2", "F", "A2 pre-training, then F's fine-tune", "795"),
    ("E0", "E0F", "E0 training, then E0F's fine-tune", "795"),
    ("M", "MF", "M training, then MF's fine-tune", "800"),
)
STAGE_FIRST: Final[str] = "First stage (training from scratch)"
STAGE_SECOND: Final[str] = "Second stage (fine-tune on ENS rows)"


def loss_rows() -> list[dict[str, Any]]:
    """Return the training and stopping losses of the three pairs, with the epoch-0 point."""
    rows: list[dict[str, Any]] = []
    for first, second, label, first_in in LOSS_PAIRS:
        first_root = paths.STORED_795_DIR if first_in == "795" else paths.DATA_DIR
        for family, stage, root in (
            (first, STAGE_FIRST, first_root),
            (second, STAGE_SECOND, paths.DATA_DIR),
        ):
            history = read_history(root=root, family=family)
            for kind, key in (("training", "train"), ("stopping window", "stop")):
                rows.extend(
                    {
                        "pair": label,
                        "stage": stage,
                        "set": kind,
                        "epoch": i + 1,
                        "loss": value,
                        "stored": history["best_epoch"] == i + 1 and key == "stop",
                        "epoch0": False,
                    }
                    for i, value in enumerate(history[key])
                )
            if "stop_epoch0" in history:
                rows.append(
                    {
                        "pair": label,
                        "stage": stage,
                        "set": "stopping window",
                        "epoch": 0,
                        "loss": history["stop_epoch0"],
                        "stored": False,
                        "epoch0": True,
                    }
                )
    return rows


LOSS_STAGE_COLOURS: Final[dict[str, str]] = {
    STAGE_FIRST: ocf.DATA_BLUE,
    STAGE_SECOND: ocf.BRAND_ORANGE,
}
LOSS_SET_DASHES: Final[dict[str, list[int]]] = {"training": [1, 0], "stopping window": [5, 4]}
LOSS_MARK_SIZE: Final[int] = 90
EPOCH_PAD: Final[float] = 0.7
EPOCH_TICK_STEP: Final[int] = 5


def figure_loss() -> alt.TopLevelMixin:
    """Draw the training and stopping-window loss of the three start-then-fine-tune pairs."""
    data = pl.DataFrame(loss_rows())
    show(title="training-loss", data=data)
    colour = alt.Color(
        "stage:N",
        scale=alt.Scale(domain=list(LOSS_STAGE_COLOURS), range=list(LOSS_STAGE_COLOURS.values())),
        legend=None,
    )
    dash = alt.StrokeDash(
        "set:N",
        scale=alt.Scale(domain=list(LOSS_SET_DASHES), range=list(LOSS_SET_DASHES.values())),
        legend=None,
    )
    key = key_row(
        glyphs=[
            Glyph(kind="line", label="First stage (training from scratch)", colour=ocf.DATA_BLUE),
            Glyph(
                kind="line", label="Second stage (fine-tune on ENS rows)", colour=ocf.BRAND_ORANGE
            ),
            Glyph(kind="line", label="Solid: training loss", colour=TRUTH_COLOUR),
            Glyph(kind="dashline", label="Dashed: stopping-window loss", colour=TRUTH_COLOUR),
            Glyph(
                kind="diamond",
                label="Epoch of the stored network",
                colour=TRUTH_COLOUR,
                size=LOSS_MARK_SIZE,
            ),
            Glyph(
                kind="square",
                label="Starting network's stopping loss (epoch 0)",
                colour=TRUTH_COLOUR,
                size=LOSS_MARK_SIZE,
            ),
        ]
    )
    panels = []
    for _, _, label, _ in LOSS_PAIRS:
        sub = data.filter(pl.col("pair") == label)
        last_epoch = int(sub["epoch"].max())  # ty: ignore[invalid-argument-type]
        x = alt.X(
            "epoch:Q",
            title="Epoch of the stage",
            scale=alt.Scale(domain=[-EPOCH_PAD, last_epoch + EPOCH_PAD], nice=False),
            axis=alt.Axis(values=list(range(0, last_epoch + 1, EPOCH_TICK_STEP))),
        )
        lines = (
            alt.Chart(sub.filter(~pl.col("epoch0")))
            .mark_line(aria=False, strokeWidth=LINE_STROKE)
            .encode(  # ty: ignore[missing-attribute]
                x=x,
                y=alt.Y(
                    "loss:Q",
                    title=["Negative log-likelihood", "(lower is better)"],
                    scale=alt.Scale(domain=[-1.8, -0.5]),
                ),
                color=colour,
                strokeDash=dash,
            )
        )
        marks = pl.concat(
            [
                sub.filter(pl.col("stored")).with_columns(mark=pl.lit("diamond")),
                sub.filter(pl.col("epoch0")).with_columns(mark=pl.lit("square")),
            ]
        )
        shapes = (
            alt.Chart(marks)
            .mark_point(aria=False, filled=True, size=LOSS_MARK_SIZE, color=TRUTH_COLOUR)
            .encode(  # ty: ignore[missing-attribute]
                x=x,
                y="loss:Q",
                shape=alt.Shape(
                    "mark:N",
                    scale=alt.Scale(domain=["diamond", "square"], range=["diamond", "square"]),
                    legend=None,
                ),
            )
        )
        panels.append((lines + shapes).properties(width=PLOT_WIDTH, height=190, title=label))
    return (
        alt.vconcat(key, *panels)  # ty: ignore[invalid-explicit-return]  # upstream ty bug astral-sh/ty#2520
        .properties(
            title=alt.TitleParams(
                "Training and stopping-window loss of each start and its fine-tune",
                subtitle=[
                    "One refit and one seed (first September refit, seed 310). Lower is better.",
                    "A2's first-stage losses use analysis-weather rows; every other stopping loss",
                    "and every second-stage loss uses ENS rows.",
                ],
            )
        )
        .configure(view={"stroke": None})
    )


EXAMPLE_ARMS: Final[tuple[str, ...]] = ("E0", "A2", "F")


def example_rows() -> pl.DataFrame:
    """Return one run's quantiles for E0, A2, and F at one farm, with the observed power.

    The farm and the run are drawn without a seed and never printed or stored, so the example
    cannot be traced to a farm or a day. The frame holds no timestamp.
    """
    frames = []
    for family in EXAMPLE_ARMS:
        root = paths.DATA_DIR if family == "F" else paths.STORED_795_DIR
        table = pl.read_parquet(
            root / "fits" / family / f"refit={EXAMPLE_REFIT}_seed={EXAMPLE_SEED}.parquet"
        )
        frames.append(
            table.with_columns(arm=pl.lit(family)).select(
                "arm",
                "series",
                "time_series_id",
                "init_time",
                "time",
                "new_mw",
                "q05",
                "q50",
                "q95",
            )
        )
    both = pl.concat(frames)
    observed = (
        e788.observed_power()
        .rename({"valid_time": "time"})
        .with_columns(pl.col("time_series_id").cast(pl.Int32))
    )
    farms = sorted(both["series"].unique().to_list())
    runs = sorted(both["init_time"].unique().to_list())
    for _ in range(MAX_DRAWS):
        farm, init = secrets.choice(farms), secrets.choice(runs)
        run = both.filter((pl.col("series") == farm) & (pl.col("init_time") == init))
        joined = run.join(observed, on=["time", "time_series_id"], how="left")
        if float(joined["actual"].is_not_null().to_numpy().mean()) >= MIN_OBSERVED_SHARE:
            return joined.with_columns(
                hours=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0
            ).drop("time", "init_time", "series", "time_series_id")
    msg = "no example run with observed power found"
    raise RuntimeError(msg)


def forecast_panel(
    *, data: pl.DataFrame, x: alt.X, title: alt.TitleParams, domain: list[float]
) -> alt.Chart:
    """Draw the medians, the 90% bands, and the observed power over the given x domain."""
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(
            domain=[*EXAMPLE_ARMS, "Observed"],
            range=[*(ARM_COLOURS[a] for a in EXAMPLE_ARMS), TRUTH_COLOUR],
        ),
        legend=None,
    )
    x = x.scale(alt.Scale(domain=domain))  # ty: ignore[invalid-assignment]
    band = (
        alt.Chart(data)
        .mark_area(aria=False, opacity=BAND_OPACITY, clip=True)
        .encode(x=x, y="lo:Q", y2="hi:Q", color=colour)  # ty: ignore[missing-attribute]
    )
    median = (
        alt.Chart(data)
        .mark_line(aria=False, strokeWidth=LINE_STROKE, clip=True)
        .encode(x=x, y=alt.Y("q50p:Q", title="Power (% of capacity)"), color=colour)  # ty: ignore[missing-attribute]
    )
    observed = (
        data.filter(pl.col("arm") == "E0")
        .drop_nulls("actualp")
        .with_columns(arm=pl.lit("Observed"), q50p=pl.col("actualp"))
    )
    truth = (
        alt.Chart(observed)
        .mark_line(aria=False, strokeWidth=OBSERVED_STROKE, clip=True)
        .encode(x=x, y="q50p:Q", color=colour)  # ty: ignore[missing-attribute]
    )
    return (band + median + truth).properties(width=PLOT_WIDTH, height=190, title=title)


OBSERVED_STROKE: Final[float] = 1.2
LABEL_LETTERS: Final[str] = "BCDGHJKLNPQRSTUVWXYZ"
"""Letters for the farm label that are not the first letter of an arm (A, E, F, and M)."""
DAY_AHEAD_HOURS: Final[tuple[float, float]] = (4.0, 20.0)
"""The daylight hours of the second day, UTC, that the day-ahead panel draws."""
HOURS_PER_DAY: Final[float] = 24.0


def figure_example() -> alt.TopLevelMixin:
    """Draw the day-ahead forecast and the 14-day horizon of one run at one anonymised farm."""
    label = "Farm " + secrets.choice(LABEL_LETTERS) + secrets.choice(string.digits)
    rows = example_rows()
    data = rows.with_columns(
        day=pl.col("hours") / HOURS_PER_DAY,
        hour=pl.col("hours") - HOURS_PER_DAY,
        lo=100.0 * pl.col("q05") / pl.col("new_mw"),
        hi=100.0 * pl.col("q95") / pl.col("new_mw"),
        q50p=100.0 * pl.col("q50") / pl.col("new_mw"),
        actualp=100.0 * pl.col("actual"),
    )
    print(f"\n=== example forecast: label {label}; {data.height} rows; no timestamps kept ===")
    print(data.group_by("arm").agg(pl.len().alias("rows"), pl.col("q50p").max().alias("max_q50p")))
    key = key_row(
        glyphs=[
            *(
                Glyph(
                    kind="lineband", label=f"{a}: median and 5% to 95% band", colour=ARM_COLOURS[a]
                )
                for a in EXAMPLE_ARMS
            ),
            Glyph(kind="line", label="Observed power", colour=TRUTH_COLOUR, stroke=OBSERVED_STROKE),
        ]
    )
    day_ahead = forecast_panel(
        data=data,
        x=alt.X(
            "hour:Q",
            title="Hour of the second day after the run (UTC)",
            axis=alt.Axis(values=[4, 8, 12, 16, 20]),
        ),
        domain=list(DAY_AHEAD_HOURS),
        title=alt.TitleParams(
            f"Day-ahead forecast, the second day of one run ({label})",
            subtitle=[
                "One of the six farms, one run, both drawn at random. Daylight hours only.",
            ],
        ),
    )
    horizon = forecast_panel(
        data=data,
        x=alt.X("day:Q", title="Days after the run (day 0 starts at 00 UTC)"),
        domain=[0.0, float(HORIZON_DAYS)],
        title=alt.TitleParams(f"The full 14-day horizon of the same run ({label})"),
    )
    return alt.vconcat(key, day_ahead, horizon).configure(  # ty: ignore[invalid-explicit-return]
        view={"stroke": None}
    )


SEED_SERIES: Final[tuple[tuple[str, str, str], ...]] = (
    ("E0 minus F", "F", "dev"),
    ("E0 minus M", "M", "dev_second:per_seed_E0_vs_M"),
    ("E0 minus MF", "MF", "dev_second:per_seed_E0_vs_MF"),
)


def per_seed_rows(*, facts: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the per-seed contrasts on bias and CRPS for F, M, and MF against E0."""
    rows = []
    for label, arm, source in SEED_SERIES:
        values = (
            facts["dev"]["per_seed"]
            if source == "dev"
            else facts["dev_second"][source.split(":")[1]]
        )
        rows.extend(
            {"series": label, "arm": arm, "seed": int(seed), "metric": metric, "value": v[metric]}
            for seed, v in values.items()
            for metric in ("bias", "crps")
        )
    return rows


def figure_per_seed(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the per-seed bias and CRPS contrasts of E0 against F, M, and MF."""
    data = pl.DataFrame(per_seed_rows(facts=facts))
    show(title="per-seed-contrasts", data=data)
    colour = alt.Color(
        "series:N",
        scale=alt.Scale(
            domain=[s for s, _, _ in SEED_SERIES],
            range=[ARM_COLOURS[arm] for _, arm, _ in SEED_SERIES],
        ),
        legend=None,
    )
    key = key_row(
        glyphs=[
            *(
                Glyph(kind="dot", label=f"{s}, one seed", colour=ARM_COLOURS[a])
                for s, a, _ in SEED_SERIES
            ),
            zero_glyph(label="No difference"),
        ]
    )
    panels = []
    for metric, title in (
        ("bias", ["Bias contrast (points;", "positive favours", "the second-named arm)"]),
        ("crps", ["CRPS contrast (points;", "positive favours", "the second-named arm)"]),
    ):
        dots = (
            alt.Chart(data.filter(pl.col("metric") == metric))
            .mark_point(aria=False, filled=True, size=50)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("seed:O", title="Seed", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("value:Q", title=title),
                color=colour,
                xOffset="series:N",
            )
        )
        panels.append((dots + zero_rule()).properties(width=PLOT_WIDTH, height=200))
    return (
        alt.vconcat(key, *panels)  # ty: ignore[invalid-explicit-return]  # upstream ty bug astral-sh/ty#2520
        .properties(
            title=alt.TitleParams(
                "The four autumn months, one contrast per seed",
                subtitle=["Each dot is one seed of the 10, over all six farms."],
            )
        )
        .configure(view={"stroke": None})
    )


def history_paths(*, family: str) -> list[Path]:
    """Return the history files of every refit and seed of one fitted family."""
    return [
        paths.FIT_DIR / family / f"refit={r}_seed={s}.json"
        for r in REFIT_NAMES
        for s in paths.SEEDS
    ]


def report_histories() -> None:
    """Print how often the kept epoch beats the starting state, per arm, and M's best epochs."""
    print("\n=== kept epoch against the starting state (stopping-window loss, ENS-fed) ===")
    for family in ("F", "E0F", "MF"):
        fits = [json.loads(p.read_text()) for p in history_paths(family=family)]
        beats = [h["stop"][h["best_epoch"] - 1] < h["stop_epoch0"] for h in fits]
        gains = [h["stop_epoch0"] - h["stop"][h["best_epoch"] - 1] for h in fits]
        ran = Counter(h["epochs_run"] for h in fits)
        best = Counter(h["best_epoch"] for h in fits)
        at_cap = sum(h["best_epoch"] == h["epoch_cap"] for h in fits)
        print(
            f"{family}: fits {len(fits)}; kept epoch beats epoch 0 in {sum(beats)} "
            f"({100 * sum(beats) / len(fits):.1f}%); worse in {len(fits) - sum(beats)}; "
            f"median loss gain {statistics.median(gains):.4f}; mean {statistics.mean(gains):.4f}; "
            f"min {min(gains):.4f}; best epoch at the cap of 8: {at_cap}; "
            f"best-epoch counts {dict(sorted(best.items()))}; "
            f"epochs-run counts {dict(sorted(ran.items()))}"
        )
        if family == "F":
            print(
                "  F epoch-0 stopping loss (the A2 state fed ENS): "
                f"median {statistics.median(h['stop_epoch0'] for h in fits):.3f}"
            )
    m_fits = [json.loads(p.read_text()) for p in history_paths(family="M")]
    best_m = Counter(h["best_epoch"] for h in m_fits)
    print(
        f"M: fits {len(m_fits)}; best-epoch counts {dict(sorted(best_m.items()))}; "
        f"median {statistics.median(h['best_epoch'] for h in m_fits)}; "
        f"best epoch 20 in {best_m.get(20, 0)}; best epoch 1 in {best_m.get(1, 0)}; "
        f"epochs run {Counter(h['epochs_run'] for h in m_fits)}"
    )
    mf_fits = [json.loads(p.read_text()) for p in history_paths(family="MF")]
    match = sum(
        abs(mh["stop"][mh["best_epoch"] - 1] - fh["stop_epoch0"]) < EPOCH_ZERO_TOLERANCE
        for mh, fh in zip(m_fits, mf_fits, strict=True)
    )
    print(
        f"MF epoch-0 stopping loss equals the M fit's stored-epoch stopping loss (same refit and "
        f"seed, tolerance {EPOCH_ZERO_TOLERANCE}) in {match} of {len(mf_fits)} fits; the MF "
        "histories themselves do not name the M state"
    )
    sample = json.loads(history_paths(family="F")[40].read_text())
    print(
        f"last_train_time of one F fit: {sample['last_train_time']}; its stopping window starts "
        f"{sample['stop_start']}; refit {sample['refit']}"
    )


def report_time() -> None:
    """Print the GPU-process-hours (the `fit` rows only) and the CPU hours from the time log."""
    log = pl.read_csv(paths.TIME_LOG_PATH)
    fits = log.filter(pl.col("job").str.starts_with("fit "))
    seconds = float(fits["seconds"].sum())
    print(f"GPU fits: {fits.height} rows, {seconds / GPU_SECONDS_PER_HOUR:.2f} process-hours")
    for family in ("F", "E0F", "M", "MF"):
        rows = fits.filter(pl.col("job").str.starts_with(f"fit {family} "))
        print(
            f"  {family}: {rows.height} rows, "
            f"{float(rows['seconds'].sum()) / GPU_SECONDS_PER_HOUR:.2f} h"
        )
    cpu = float(log.filter(pl.col("device") == "CPU")["seconds"].sum())
    print(f"CPU rows: {cpu / GPU_SECONDS_PER_HOUR:.2f} process-hours")
    print("rows by status:", log.group_by("status").len().to_dicts())


def fmt(*, entry: dict[str, Any]) -> str:
    """Return `point (low to high)` with two decimals."""
    low, high = entry["interval"]
    return f"{entry['point']:+.2f} ({low:+.2f} to {high:+.2f})"


def report_tables(*, facts: dict[str, Any]) -> None:
    """Print the per-arm table and the contrasts of the page as text, from the facts files."""
    arms = ("E0", "E0B", "A2", "A2B", "F", "FB", "E0F", "E0FB", "M", "MB", "MF", "MFB")
    print("\n=== per-arm table: B, MAE, CRPS, share above q99 (D); B, CRPS (K); CRPS Y ===")
    for arm in arms:
        d = facts["dev_second"]["arm_table"][arm]
        k = {m: v["point"] for m, v in facts["confirm_second"]["arm_table"][arm]["K"].items()}
        print(
            f"{arm}: B_D {d['D']['B']['point']:.2f} MAE_D {d['D']['MAE']['point']:.2f} "
            f"CRPS_D {d['D']['CRPS']['point']:.2f} "
            f"q99share_D {d['D']['share_above_q99']['point']:.2f} "
            f"CRPS_Y {d['Y']['CRPS']['point']:.2f} MAE_Y {d['Y']['MAE']['point']:.2f} "
            f"B_Y {d['Y']['B']['point']:.2f} | B_K {k['B']:.2f} MAE_K {k['MAE']:.2f} "
            f"CRPS_K {k['CRPS']:.2f} q99share_K {k['share_above_q99']:.2f}"
        )
    print("\n=== tails in D (pinball loss at q01, q05, q95, q99) ===")
    for arm in arms:
        d = facts["dev_second"]["arm_table"][arm]["D"]
        print(arm, *(f"{q} {d[q]['point']:.2f}" for q in ("q01", "q05", "q95", "q99")))
    print("\n=== median minus mean forecast, D and K ===")
    for arm in arms:
        d = facts["dev_second"]["arm_table"][arm]["D"]["median_minus_mean"]["point"]
        k = facts["confirm_second"]["arm_table"][arm]["K"]["median_minus_mean"]["point"]
        print(f"{arm}: D {d:+.2f} K {k:+.2f}")
    print("\n=== contrasts (comparator minus subject; point and interval) ===")
    for source, block, key, label in CONTRAST_ROWS:
        entry = contrast_block(facts=facts, source=source, block=block, key=key)["found"]
        print(
            f"{label}: bias {fmt(entry=entry['bias'])}; MAE {fmt(entry=entry['mae'])}; "
            f"CRPS {fmt(entry=entry['crps'])}; "
            f"signed error {fmt(entry=entry['signed_error_difference'])}"
        )
    print("\n=== further contrasts: second-group and corrected arms ===")
    for source in ("dev", "dev_second", "confirm", "confirm_second"):
        for block, contrasts in facts[source].get("reference", {}).items():
            for key, entry in contrasts.items():
                print(
                    f"[{source} {block}] {key}: bias {fmt(entry=entry['bias'])}; "
                    f"MAE {fmt(entry=entry['mae'])}; CRPS {fmt(entry=entry['crps'])}"
                )
    for block in ("Y", "Y_outside_D"):
        for key, entry in facts["dev"]["deciding"][block].items():
            print(
                f"[dev deciding {block}] {key}: bias {fmt(entry=entry['bias'])}; "
                f"MAE {fmt(entry=entry['mae'])}; CRPS {fmt(entry=entry['crps'])}"
            )
    report_readings(facts=facts)


def report_readings(*, facts: dict[str, Any]) -> None:
    """Print the K restriction, the autumn, seed, farm, and null readings, and the decision."""
    print("\n=== K restricted to valid times from 2026-11-15 (mean error) ===")
    print({k: round(v, 2) for k, v in facts["confirm_second"]["K_valid_from_2026_11_15"].items()})
    print("\n=== per-autumn contrasts ===")
    for source in ("dev", "dev_second"):
        for year, entries in facts[source]["autumns"].items():
            for key, value in entries.items():
                print(
                    f"[{source} {year}] {key}: contrast {fmt(entry=value['bias_contrast'])}; "
                    f"S {fmt(entry=value['shift_S'])}; M comparator {value['M_comparator']:+.2f}; "
                    f"M subject {value['M_subject']:+.2f}"
                )
    print("\n=== case table ===")
    print(json.dumps(facts["dev"]["case_table"], indent=1))
    print("\n=== per-seed: E0 minus F ===")
    for seed, v in facts["dev"]["per_seed"].items():
        print(seed, {k: round(x, 3) for k, x in v.items()})
    for name in ("per_seed_E0_vs_M", "per_seed_E0_vs_MF"):
        values = facts["dev_second"][name]
        positives = sum(v["bias"] > 0 for v in values.values())
        print(f"{name}: bias positive in {positives} of {len(values)} seeds")
    print(
        "E0 minus F per-seed bias positive in",
        sum(v["bias"] > 0 for v in facts["dev"]["per_seed"].values()),
        "of 10 seeds",
    )
    print("\n=== leave one farm out (counts and ranges) ===")
    print(json.dumps(facts["dev"]["leave_one_farm_out"]))
    print("\n=== seed-split null of F (seeds 310 to 314 against 315 to 319) ===")
    for block, entries in facts["dev"]["seed_split_null_Fa_vs_Fb"].items():
        for key, entry in entries.items():
            print(f"{block} {key}: bias {fmt(entry=entry['bias'])}; MAE {fmt(entry=entry['mae'])}")
    print(
        "\n=== lead-day mean error: differences from E0 (points), range over the 15 lead days ==="
    )
    for year, arms in facts["dev"]["lead_bands"].items():
        for arm in ("F", "E0F", "A2"):
            diffs = [arms[arm][day] - arms["E0"][day] for day in arms["E0"]]
            print(f"{year} {arm} minus E0: min {min(diffs):+.2f} max {max(diffs):+.2f}")
    print("\n=== gates and rows ===")
    for name in ("dev", "confirm", "dev_second", "confirm_second"):
        print(
            name,
            "rows",
            facts[name]["rows"],
            "gate",
            facts[name]["gate"],
            "head",
            facts[name]["head_sha"][:9],
        )
    print("\n=== decision ===")
    print(json.dumps(facts["confirm"]["decision"], indent=1))
    print("\n=== climatology MAE ===")
    print(facts["dev"]["climatology_mae"])
    print("\n=== K per month rows ===")
    print(facts["confirm"]["months"])


def main() -> None:
    """Draw and save the figures, or print the report tables."""
    facts = load_facts()
    if "--report" in sys.argv:
        report_tables(facts=facts)
        report_histories()
        report_time()
        return
    save(chart=figure_error_by_month(facts=facts), name="error-by-month")
    save(chart=figure_contrasts(facts=facts), name="contrasts")
    save(chart=figure_lead_bands(facts=facts), name="error-by-lead-day")
    save(chart=figure_loss(), name="training-loss")
    save(chart=figure_example(), name="example-forecast")
    save(chart=figure_per_seed(facts=facts), name="per-seed-contrasts")


if __name__ == "__main__":
    main()
