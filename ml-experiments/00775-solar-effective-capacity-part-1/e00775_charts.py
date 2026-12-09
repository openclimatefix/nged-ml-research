"""Draw experiment 775's six figures from the scorer's private tables.

The charts follow the repository's `dataviz` skill: colours from `plotting.ocf_theme` (the main
data colours only), colour first, width `studies.charts.CONTENT_WIDTH_PX`, keys above the plot, SVG
through `svgo` (via `e00742_charts.save`), and every chart self-contained. Farms are "Solar farm A"
to "Solar farm F", from the private labels that `e00775_common.farm_labels` draws once from the
operating system's entropy (never a seed in committed code). Power is a fraction of the stored
effective capacity, no axis or caption carries a calendar date or a generator name, identifier, or
size, and `aria=False` is set on every mark that draws a farm's series.

1. **Raw data:** per farm, the distribution of observed daily peak over `capacity_before` on
   forecast-clear day-ahead farm-days, with rules at 1.0, m_r, and c_f,r. One panel per farm.
2. **Day-ahead gallery:** six forecast-clear day-ahead farm-days from PM30, chosen before any arm
   is drawn: rank every eligible farm-day by observed peak over R's daily peak of q99 and take the
   1/12, 3/12, 5/12, 7/12, 9/12, and 11/12 quantiles. Observed power as dots, R's median and
   q05-to-q95 band, and the q99 of R, A, B, and C over hours 4 to 20 UTC. A second gallery repeats
   the same six farm-days on C30.
3. **Upper tail by arm:** dots with interval lines of the share above q99, the believability share,
   and T, for each file and each arm.
4. **Response curves:** T, CRPS, and the believability share against the descriptive grids of
   arm A's margin and arm C's spread, on PM30 and C30.
5. **Clip binding:** the distribution of R's q99 peak over the cap on forecast-clear day-ahead
   farm-days, on PM30 and C30, coloured by whether the farm-day failed the believability test.
6. **One forecast's 14-day horizon:** the forecast behind gallery day 3, from R and the best arm,
   against observed power, by days since the origin.

No loss plot is drawn, because the experiment fits no network.

    PYTHONPATH=<666>:<742>:<745>:<775 folder> .venv/bin/python e00775_charts.py [--smoke]
"""

import argparse
import json
import os
from datetime import timedelta
from typing import Final, NamedTuple

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import e00742_charts as e742_charts  # ty: ignore[import-not-found]
import e00745_common as e745_paths  # ty: ignore[import-not-found]
import e00775_common as paths
import e00775_rows as rows_lib
import e00775_score as score
import plotting.ocf_theme as ocf
import polars as pl
from studies.pv_dataset import pv_sites

from studies import charts

e745_paths.require_attributes(
    required={e742_charts: ("save", "optimise"), charts: ("CONTENT_WIDTH_PX", "wrapped")}
)

ARM_COLOURS: Final[dict[str, str]] = {
    "R": ocf.BLACK_1,
    "A": ocf.DATA_BLUE,
    "B": ocf.BRAND_ORANGE,
    "C": ocf.DATA_GREEN,
}
ARM_NAMES: Final[dict[str, str]] = {
    "R": "R (stored)",
    "A": "A (headroom margin)",
    "B": "B (raised clip)",
    "C": "C (capacity distribution)",
}
WIDTH: Final[int] = charts.CONTENT_WIDTH_PX
PLOT_WIDTH: Final[int] = WIDTH - 130
GALLERY_QUANTILES: Final[tuple[float, ...]] = (1 / 12, 3 / 12, 5 / 12, 7 / 12, 9 / 12, 11 / 12)
HOUR_AXIS: Final[alt.Axis] = alt.Axis(
    values=[4, 8, 12, 16, 20], format="d", title="Hour of day (UTC)"
)
HOUR_SCALE: Final[alt.Scale] = alt.Scale(domain=[4, 20], nice=False)
LANE_STEP: Final[float] = 0.12
KEY_FONT_PX: Final[int] = 10
KEY_CHAR_PX: Final[float] = 5.3
"""The width of one character of the key's monospace text at `KEY_FONT_PX`, from a render."""
KEY_ROW_PX: Final[int] = 16
KEY_GLYPH_PX: Final[int] = 26
"""The width of a line glyph, and of a swatch, in the key."""
KEY_GAP_PX: Final[int] = 18
BAND_COLOUR: Final[str] = ocf.GREY_3
BAND_OPACITY: Final[float] = 0.6
DASH: Final[list[int]] = [4, 3]
REFERENCE_COLOUR: Final[str] = ocf.BLACK_1


class Glyph(NamedTuple):
    """One entry of a key: a glyph drawn exactly as its mark is drawn, and its label."""

    kind: str
    """One of `dot`, `diamond`, `line`, `vline`, `dotline`, `swatch`, or `text`."""
    label: str
    colour: str = ocf.BLACK_1
    dash: tuple[int, ...] | None = None
    opacity: float = 1.0
    size: int = 50
    stroke: int = 2
    """The stroke width of a line glyph, as drawn in the plot."""
    """The area of a `dot` or a `diamond`, in square pixels, as drawn in the plot."""


def key_row(*, rows: list[list[Glyph]]) -> alt.LayerChart:
    """Return a key of glyphs, one row per list, each glyph drawn as the mark it explains.

    Altair cannot put a dashed line, a circle, and a shaded swatch in one legend row at the width
    of the plot, so the key is a short chart of its own that sits above the panels.
    """
    anchor = pl.DataFrame({"x": [0]})
    layers = []
    for row_index, row in enumerate(rows):
        y = KEY_ROW_PX * (row_index + 0.5)
        x = 0.0
        for glyph in row:
            width = {"text": 0, "vline": 8, "dot": 12, "diamond": 12}.get(glyph.kind, KEY_GLYPH_PX)
            mid = x + width / 2
            base = alt.Chart(anchor)  # ty: ignore[missing-attribute]
            if glyph.kind in ("dot", "diamond", "dotline"):
                if glyph.kind == "dotline":
                    layers.append(
                        base.mark_rule(
                            color=glyph.colour, strokeWidth=glyph.stroke, aria=False
                        ).encode(  # ty: ignore[missing-attribute]
                            x=alt.value(x), x2=alt.value(x + width), y=alt.value(y)
                        )
                    )
                layers.append(
                    base.mark_point(  # ty: ignore[missing-attribute]
                        shape="diamond" if glyph.kind == "diamond" else "circle",
                        filled=True,
                        size=glyph.size,
                        color=glyph.colour,
                        aria=False,
                    ).encode(x=alt.value(mid), y=alt.value(y))
                )
            elif glyph.kind == "line":
                layers.append(
                    base.mark_rule(  # ty: ignore[missing-attribute]
                        color=glyph.colour,
                        strokeWidth=glyph.stroke,
                        strokeDash=list(glyph.dash) if glyph.dash else [1, 0],
                        aria=False,
                    ).encode(x=alt.value(x), x2=alt.value(x + width), y=alt.value(y))
                )
            elif glyph.kind == "vline":
                layers.append(
                    base.mark_rule(  # ty: ignore[missing-attribute]
                        color=glyph.colour,
                        strokeWidth=glyph.stroke,
                        strokeDash=list(glyph.dash) if glyph.dash else [1, 0],
                        aria=False,
                    ).encode(
                        x=alt.value(mid),
                        y=alt.value(y - KEY_ROW_PX / 2 + 2),
                        y2=alt.value(y + KEY_ROW_PX / 2 - 2),
                    )
                )
            elif glyph.kind == "swatch":
                layers.append(
                    base.mark_rect(color=glyph.colour, opacity=glyph.opacity, aria=False).encode(  # ty: ignore[missing-attribute]
                        x=alt.value(x),
                        x2=alt.value(x + width),
                        y=alt.value(y - KEY_ROW_PX / 2 + 3),
                        y2=alt.value(y + KEY_ROW_PX / 2 - 3),
                    )
                )
            label_x = x + (width + 6 if width else 0)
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
    return alt.layer(*layers).properties(width=PLOT_WIDTH, height=KEY_ROW_PX * len(rows))  # ty: ignore[invalid-explicit-return]


def arm_glyphs(
    *,
    kind: str = "line",
    arms: tuple[str, ...] = tuple(ARM_COLOURS),
    size: int = 50,
    stroke: int = 2,
) -> list[Glyph]:
    """Return one glyph per arm, in the arm's colour."""
    return [
        Glyph(kind=kind, label=ARM_NAMES[a], colour=ARM_COLOURS[a], size=size, stroke=stroke)
        for a in arms
    ]


def colour_scale(*, arms: tuple[str, ...] = tuple(ARM_COLOURS)) -> alt.Color:
    """Return the colour encoding of the arms; the figure's `key_row` explains the colours."""
    return alt.Color(
        "arm:N",
        scale=alt.Scale(domain=[ARM_NAMES[a] for a in arms], range=[ARM_COLOURS[a] for a in arms]),
        legend=None,
    )


def wrap(*, lines: list[str]) -> list[str]:
    """Wrap each subtitle line to the plot width."""
    return [part for line in lines for part in charts.wrapped(text=line)]


def raw_data_chart(*, look: pl.DataFrame, labels: dict[int, str]) -> alt.VConcatChart:
    """Figure 1: the observed daily peak over `capacity_before`, one panel per farm."""
    panels = []
    for ts_id, label in sorted(labels.items(), key=lambda kv: kv[1]):
        farm = look.filter(pl.col("time_series_id") == ts_id)
        if farm.height == 0:
            continue
        rules = pl.concat(
            [
                pl.DataFrame({"x": [1.0], "rule": ["1.0 (the stored cap)"]}),
                farm.group_by("refit")
                .agg(x=pl.col("m").first())
                .select("x", rule=pl.lit("margin m (arm A)")),
                farm.group_by("refit")
                .agg(x=pl.col("clip").first())
                .select("x", rule=pl.lit("clip c (arm B)")),
            ]
        )
        bars = (
            alt.Chart(farm.select("ratio"))  # ty: ignore[missing-attribute]
            .mark_bar(color=ocf.GREY_2, aria=False)
            .encode(
                x=alt.X(
                    "ratio:Q",
                    bin=alt.Bin(step=0.02),
                    title="Observed daily peak over capacity_before",
                ),
                y=alt.Y("count()", title="Farm-days"),
            )
        )
        lines = (
            alt.Chart(rules)  # ty: ignore[missing-attribute]
            .mark_rule(strokeWidth=2)
            .encode(
                x="x:Q",
                color=alt.Color(
                    "rule:N",
                    scale=alt.Scale(
                        domain=["1.0 (the stored cap)", "margin m (arm A)", "clip c (arm B)"],
                        range=[ocf.BLACK_1, ocf.DATA_BLUE, ocf.BRAND_ORANGE],
                    ),
                    legend=None,
                ),
            )
        )
        panels.append(alt.layer(bars, lines).properties(width=PLOT_WIDTH, height=90, title=label))
    key = key_row(
        rows=[
            [
                Glyph(kind="swatch", label="Bars: farm-days", colour=ocf.GREY_2),
                Glyph(kind="vline", label="Rule: the stored cap, 1.0", colour=ocf.BLACK_1),
            ],
            [
                Glyph(kind="vline", label="Rule: margin m (arm A)", colour=ocf.DATA_BLUE),
                Glyph(kind="vline", label="Rule: clip c (arm B)", colour=ocf.BRAND_ORANGE),
            ],
        ]
    )
    return alt.vconcat(key, *panels).properties(
        title=alt.TitleParams(
            "Observed clear-day peaks reach past the stored cap at some farms",
            subtitle=wrap(
                lines=[
                    (
                        "Forecast-clear day-ahead farm-days, all six farms, valid"
                        " times to the end of the headline period. Bars count "
                        "farm-days by observed daily peak (the largest cleaned "
                        "half-hour) over capacity_before; rules mark 1.0 and each"
                        " refit's margin and clip."
                    )
                ]
            ),
        )
    )


def pick_gallery(*, days: pl.DataFrame) -> pl.DataFrame:
    """Return the six gallery farm-days: quantiles of observed peak over R's daily q99 peak."""
    ranked = (
        days.filter(pl.col("eligible") & pl.col("clear"))
        .with_columns(ratio=pl.col("obs_peak_mw") / pl.col("q99_peak_mw__R"))
        .sort("ratio", "time_series_id", "nwp_init_time")
    )
    n = ranked.height
    index = [min(n - 1, round(q * (n - 1))) for q in GALLERY_QUANTILES]
    return ranked[index].with_row_index("example", offset=1)


def day_frame(*, file: str, day: dict, arm_paths: dict[str, object], smoke: bool) -> pl.DataFrame:
    """Return the half-hourly quantiles of each arm on one farm-day, per unit of capacity."""
    window = rows_lib.window_for(smoke=smoke)
    capacity = day["capacity_mw"]
    start = day["valid_date"]
    pieces = []
    for arm, path in arm_paths.items():
        frame = (
            pl.scan_parquet(path)  # ty: ignore[invalid-argument-type]
            .filter(
                (pl.col("time_series_id") == day["time_series_id"])
                & (pl.col("nwp_init_time") == day["nwp_init_time"])
                & ((pl.col("valid_time") - pl.duration(minutes=15)).dt.date() == start)
            )
            .collect()
        )
        pieces.append(
            frame.select(
                hour=(pl.col("valid_time") - pl.duration(minutes=15)).dt.hour()
                + (pl.col("valid_time") - pl.duration(minutes=15)).dt.minute() / 60.0,
                arm=pl.lit(ARM_NAMES[arm]),
                **{q: pl.col(q).cast(pl.Float64) / capacity for q in ("q05", "q50", "q95", "q99")},
            )
        )
    del window
    return pl.concat(pieces)


def observed_day(*, day: dict, smoke: bool) -> pl.DataFrame:
    """Return the farm's observed power on one valid date, as a fraction of stored capacity."""
    window = rows_lib.window_for(smoke=smoke)
    observed = rows_lib.observed_power(ids=[day["time_series_id"]], window=window)
    return observed.filter(
        (pl.col("valid_time") - pl.duration(minutes=15)).dt.date() == day["valid_date"]
    ).select(
        hour=(pl.col("valid_time") - pl.duration(minutes=15)).dt.hour()
        + (pl.col("valid_time") - pl.duration(minutes=15)).dt.minute() / 60.0,
        observed="actual",
    )


def gallery_chart(*, file: str, picked: pl.DataFrame, smoke: bool) -> alt.VConcatChart:
    """Figure 2: the six example days of one file."""
    folder = paths.served_dir(file=file)
    arm_files = {
        "R": paths.FILES[file].export if not smoke else folder / "R0.parquet",
        "A": folder / "A.parquet",
        "B": folder / "B.parquet",
        "C": folder / "C.parquet",
    }
    panels = []
    for day in picked.iter_rows(named=True):
        forecast = day_frame(file=file, day=day, arm_paths=arm_files, smoke=smoke)  # ty: ignore[invalid-argument-type]
        observed = observed_day(day=day, smoke=smoke)
        r_name = ARM_NAMES["R"]
        band = (
            alt.Chart(forecast.filter(pl.col("arm") == r_name))  # ty: ignore[missing-attribute]
            .mark_area(opacity=BAND_OPACITY, color=BAND_COLOUR, aria=False, clip=True)
            .encode(
                x=alt.X("hour:Q", scale=HOUR_SCALE, axis=HOUR_AXIS),
                y=alt.Y("q05:Q", title="Power / capacity"),
                y2="q95:Q",
            )
        )
        median = (
            alt.Chart(forecast.filter(pl.col("arm") == r_name))  # ty: ignore[missing-attribute]
            .mark_line(color=ocf.BLACK_1, strokeDash=DASH, aria=False, clip=True)
            .encode(x="hour:Q", y="q50:Q")
        )
        q99 = (
            alt.Chart(forecast)  # ty: ignore[missing-attribute]
            .mark_line(aria=False, clip=True)
            .encode(x="hour:Q", y=alt.Y("q99:Q"), color=colour_scale())
        )
        dots = (
            alt.Chart(observed)  # ty: ignore[missing-attribute]
            .mark_circle(color=ocf.BLACK_1, size=22, aria=False, clip=True)
            .encode(x="hour:Q", y="observed:Q")
        )
        panels.append(
            alt.layer(band, median, q99, dots).properties(
                width=PLOT_WIDTH, height=130, title=f"example day {day['example']}"
            )
        )
    key = key_row(
        rows=[
            [
                Glyph(kind="dot", label="Dots: observed power", size=22),
                Glyph(kind="line", label="Dashed line: R's median", dash=tuple(DASH)),
                Glyph(
                    kind="swatch",
                    label="Grey shade: R's q05 to q95",
                    colour=BAND_COLOUR,
                    opacity=BAND_OPACITY,
                ),
            ],
            [Glyph(kind="text", label="Solid lines: q99 of"), *arm_glyphs(arms=("R", "A"))],
            arm_glyphs(arms=("B", "C")),
        ]
    )
    return (
        alt.vconcat(key, *panels)  # ty: ignore[missing-attribute]
        .resolve_scale(color="shared")
        .properties(
            title=alt.TitleParams(
                f"Day-ahead q99 of each arm on six forecast-clear days ({file})",
                subtitle=wrap(
                    lines=[
                        (
                            "Dots: observed power. Dashed line: R's median; grey "
                            "shade: R's q05 to q95. Coloured lines: q99 of each arm. "
                            "Power is a fraction of the stored effective capacity; "
                            "daylight hours only. The days are the 1/12, 3/12, 5/12, "
                            "7/12, 9/12, and 11/12 quantiles of observed peak over "
                            "R's peak q99 on PM30, chosen before any arm was drawn."
                        )
                    ]
                ),
            )
        )
    )


def tail_chart(*, contrasts: pl.DataFrame, files: list[str]) -> alt.VConcatChart:
    """Figure 3: share above q99, believability share, and T by file and arm, with intervals."""
    panels = []
    specs = (
        ("above q99", "Share of observations above q99", 0.01, "nominal 1%"),
        ("belief", "Believability share (farm-days)", 0.05, "bar: pooled 5%"),
        ("T", "T: mean of q95 and q99 pinball loss (points of capacity)", None, None),
    )
    for name, title, rule, rule_label in specs:
        rows = []
        for i, file in enumerate(files):
            for j, arm in enumerate(ARM_COLOURS):
                match = contrasts.filter(pl.col("label") == f"absolute {name} {arm} {file}")
                if match.height:
                    r = match.row(0, named=True)
                    rows.append(
                        {
                            "y": i + (j - 1.5) * LANE_STEP * 2,
                            "row": file,
                            "arm": ARM_NAMES[arm],
                            "point": r["point"],
                            "lo": r["lo"],
                            "hi": r["hi"],
                        }
                    )
        if not rows:
            continue
        data = pl.DataFrame(rows)
        y = alt.Y(
            "y:Q",
            scale=alt.Scale(domain=[len(files) - 0.5, -0.5]),
            axis=alt.Axis(
                values=list(range(len(files))),
                labelExpr="{"
                + ", ".join(f"{i}: '{f}'" for i, f in enumerate(files))
                + "}[datum.value]",
                title=None,
                ticks=False,
            ),
        )
        layers = [
            alt.Chart(data)  # ty: ignore[missing-attribute]
            .mark_rule(aria=False)
            .encode(x="lo:Q", x2="hi:Q", y=y, color=colour_scale()),
            alt.Chart(data)  # ty: ignore[missing-attribute]
            .mark_circle(size=60, aria=False)
            .encode(
                x=alt.X("point:Q", title=title, scale=alt.Scale(zero=True)),
                y=y,
                color=colour_scale(),
            ),
        ]
        if rule is not None:
            layers.append(
                alt.Chart(pl.DataFrame({"x": [rule], "label": [rule_label]}))  # ty: ignore[missing-attribute]
                .mark_rule(strokeDash=DASH, color=REFERENCE_COLOUR, strokeWidth=1, aria=False)
                .encode(x="x:Q")
            )
            layers.append(
                alt.Chart(pl.DataFrame({"x": [rule], "label": [rule_label]}))  # ty: ignore[missing-attribute]
                .mark_text(
                    align="left", dx=4, dy=-4, color=REFERENCE_COLOUR, baseline="bottom", aria=False
                )
                .encode(x="x:Q", text="label:N", y=alt.value(0))
            )
        panels.append(alt.layer(*layers).properties(width=PLOT_WIDTH, height=36 * len(files)))
    key = key_row(
        rows=[
            [
                Glyph(kind="dot", label="Dot: pooled value on the headline rows", size=60),
                Glyph(
                    kind="line",
                    label="Line: 95% interval from resampling 14-day blocks of origins",
                    stroke=1,
                ),
            ],
            [
                Glyph(
                    kind="vline",
                    label="Dashed rule: the nominal level or the bar, labelled in the panel",
                    colour=REFERENCE_COLOUR,
                    dash=tuple(DASH),
                    stroke=1,
                )
            ],
            arm_glyphs(kind="dotline", size=60, stroke=1),
        ]
    )
    return (
        alt.vconcat(key, *panels)  # ty: ignore[missing-attribute]
        .resolve_scale(color="shared")
        .properties(
            title=alt.TitleParams(
                "Upper-tail scores of each arm, by stored file",
                subtitle=wrap(
                    lines=[
                        (
                            "Dot: pooled value on the headline rows. Line: 95% "
                            "interval from resampling 14-day blocks of origins. "
                            "Dashed rule: the nominal level or the bar. Smaller is "
                            "better in every panel. PM30 is the headline file; arms "
                            "A, B, and C exist only on files whose networks were "
                            "stored."
                        )
                    ]
                ),
            )
        )
    )


def response_chart(*, files: tuple[str, ...] = paths.GRID_FILES) -> alt.VConcatChart:
    """Figure 4: T, CRPS, and the believability share against arm A's margin and arm C's spread."""
    params = pl.read_parquet(paths.PARAMETERS_PATH)
    base = pl.read_parquet(score.BASE_PATH, columns=[*rows_lib.KEYS, "clear"])
    records = []
    for file in files:
        losses = pl.read_parquet(score.SCORE_DIR / f"rows_{file}.parquet")
        days = pl.read_parquet(score.SCORE_DIR / f"days_{file}.parquet")
        joined = base.join(losses, on=rows_lib.KEYS)
        clear = joined.filter(pl.col("clear"))
        for family, grid, null_arm, null_x, pre in (
            (
                "A",
                [(f"A{m:.2f}", m) for m in paths.MARGIN_GRID],
                "R0",
                1.0,
                float(params["m"].mean()),  # ty: ignore[invalid-argument-type]
            ),
            (
                "C",
                [(f"C{s:.2f}", s) for s in paths.SIGMA_GRID],
                paths.SIGMA_GRID_REFERENCE,
                0.0,
                float(params["sigma"].mean()),  # ty: ignore[invalid-argument-type]
            ),
        ):
            if family == "C" and file not in paths.SIGMA_GRID_FILES:
                continue
            settings = [(null_arm, null_x), *grid, (family, pre)]
            for arm, x in settings:
                if f"crps__{arm}" not in joined.columns:
                    continue
                belief = score.believability(days=days, arm=arm, params=score.parameters_by_refit())
                records.append(
                    {
                        "family": family,
                        "file": file,
                        "x": x,
                        "pre": arm == family,
                        "T": float(clear[f"tail__{arm}"].mean()),  # ty: ignore[invalid-argument-type]
                        "CRPS": float(joined[f"crps__{arm}"].mean()),  # ty: ignore[invalid-argument-type]
                        "Believability share": float(belief.get("share", float("nan"))),  # ty: ignore[invalid-argument-type]
                    }
                )
    data = pl.DataFrame(records)
    panels = []
    for family, x_title in (
        ("A", "Margin m (arm A)"),
        ("C", f"Spread sigma of log capacity (arm C; grid {paths.SIGMA_GRID_NOTE}, PM30 only)"),
    ):
        for metric in ("T", "CRPS", "Believability share"):
            part = data.filter(pl.col("family") == family)
            line = (
                alt.Chart(part.filter(~pl.col("pre")))  # ty: ignore[missing-attribute]
                .mark_line(point=True, aria=False)
                .encode(
                    x=alt.X("x:Q", title=x_title, scale=alt.Scale(zero=False)),
                    y=alt.Y(f"{metric}:Q", title=metric, scale=alt.Scale(zero=False)),
                    color=alt.Color(
                        "file:N",
                        scale=alt.Scale(
                            domain=list(files), range=[ocf.DATA_BLUE, ocf.BRAND_ORANGE]
                        ),
                        legend=None,
                    ),
                )
            )
            marked = (
                alt.Chart(part.filter(pl.col("pre")))  # ty: ignore[missing-attribute]
                .mark_point(shape="diamond", size=140, filled=True, aria=False)
                .encode(x="x:Q", y=f"{metric}:Q", color="file:N")
            )
            panels.append(alt.layer(line, marked).properties(width=PLOT_WIDTH, height=110))
    key = key_row(
        rows=[
            [
                Glyph(kind="dotline", label="PM30", colour=ocf.DATA_BLUE),
                Glyph(kind="dotline", label="C30", colour=ocf.BRAND_ORANGE),
                Glyph(kind="dot", label="Circle: a grid setting", size=30),
                Glyph(kind="diamond", label="Diamond: the pre-registered setting", size=140),
            ]
        ]
    )
    return (
        alt.vconcat(key, *panels)  # ty: ignore[missing-attribute]
        .resolve_scale(color="shared")
        .properties(
            title=alt.TitleParams(
                "How the upper tail and the overall score respond to the size of the change",
                subtitle=wrap(
                    lines=[
                        (
                            "Circles: the descriptive grid. Diamond: the pre-"
                            "registered setting, placed at its mean over refits (and "
                            "farms for the spread). The first circle is R0, the "
                            "unchanged control. The sigma grid is drawn for PM30 only, "
                            f"{paths.SIGMA_GRID_NOTE}, against R0 on the same 10 seeds; "
                            "the sigma diamond is the 30-seed arm C. T and the believability "
                            "share on "
                            "forecast-clear day-ahead rows, CRPS on all headline "
                            "rows; smaller is better."
                        )
                    ]
                ),
            )
        )
    )


def clip_chart(*, files: tuple[str, ...] = paths.GRID_FILES) -> alt.VConcatChart:
    """Figure 5: R's q99 peak over the cap on forecast-clear day-ahead farm-days."""
    params = score.parameters_by_refit()
    panels = []
    for file in files:
        days = pl.read_parquet(score.SCORE_DIR / f"days_{file}.parquet")
        data = (
            days.filter(pl.col("eligible") & pl.col("clear"))
            .join(
                params.select(
                    pl.col("time_series_id").cast(pl.Int8), "refit", "capacity_before_mw"
                ),
                on=["time_series_id", "refit"],
            )
            .select(
                ratio=pl.col("q99_peak_mw__R") / pl.col("capacity_before_mw"),
                outcome=pl.when(pl.col("obs_peak_mw") > pl.col("q99_peak_mw__R"))
                .then(pl.lit("observed peak above q99 peak"))
                .otherwise(pl.lit("observed peak at or below q99 peak")),
            )
        )
        panels.append(
            alt.Chart(data)  # ty: ignore[missing-attribute]
            .mark_bar(aria=False)
            .encode(
                x=alt.X(
                    "ratio:Q",
                    bin=alt.Bin(step=0.01),
                    title="R's daily peak of q99 over capacity_before",
                ),
                y=alt.Y("count()", title="Farm-days"),
                color=alt.Color(
                    "outcome:N",
                    scale=alt.Scale(
                        domain=[
                            "observed peak above q99 peak",
                            "observed peak at or below q99 peak",
                        ],
                        range=[ocf.BRAND_ORANGE, ocf.DATA_BLUE_LIGHT],
                    ),
                    legend=alt.Legend(
                        title=None,
                        orient="top",
                        direction="horizontal",
                        labelLimit=PLOT_WIDTH,
                        symbolType="square",
                    ),
                ),
            )
            .properties(width=PLOT_WIDTH, height=130, title=file)
        )
    return (
        alt.vconcat(*panels)  # ty: ignore[missing-attribute]
        .resolve_scale(color="shared")
        .properties(
            title=alt.TitleParams(
                "How often R's q99 sits at the cap on forecast-clear days",
                subtitle=wrap(
                    lines=[
                        (
                            "Each farm-day is one forecast-clear day-ahead farm-day. "
                            "A bar at 1.00 means the q99 peak equals the cap at 1.0 "
                            "of capacity_before. Orange: the observed daily peak "
                            "exceeded the forecast's q99 peak."
                        )
                    ]
                ),
            )
        )
    )


def horizon_chart(*, day: dict, best_arm: str, smoke: bool) -> alt.VConcatChart:
    """Figure 6: the 14-day forecast behind gallery day 3, from R and the best arm."""
    folder = paths.served_dir(file="PM30")
    r_path = paths.FILES["PM30"].export if not smoke else folder / "R0.parquet"
    window = rows_lib.window_for(smoke=smoke)
    observed = rows_lib.observed_power(ids=[day["time_series_id"]], window=window)
    origin = day["power_fcst_init_time"]
    panels = []
    for arm, path in (("R", r_path), (best_arm, folder / f"{best_arm}.parquet")):
        frame = (
            pl.scan_parquet(path)
            .filter(
                (pl.col("time_series_id") == day["time_series_id"])
                & (pl.col("nwp_init_time") == day["nwp_init_time"])
            )
            .collect()
            .select(
                days=(pl.col("valid_time") - origin).dt.total_minutes() / 1440.0,
                **{
                    q: pl.col(q).cast(pl.Float64) / day["capacity_mw"]
                    for q in ("q05", "q50", "q95", "q99")
                },
            )
        )
        obs = observed.filter(
            (pl.col("valid_time") > origin) & (pl.col("valid_time") <= origin + timedelta(days=14))
        ).select(
            days=(pl.col("valid_time") - origin).dt.total_minutes() / 1440.0, observed="actual"
        )
        x = alt.X(
            "days:Q",
            title="Days since the origin",
            scale=alt.Scale(domain=[0, 14], nice=False),
            axis=alt.Axis(values=list(range(0, 15, 2))),
        )
        band = (
            alt.Chart(frame)  # ty: ignore[missing-attribute]
            .mark_area(opacity=0.25, color=ARM_COLOURS[arm], aria=False)
            .encode(x=x, y="q05:Q", y2="q95:Q")
        )
        q99 = (
            alt.Chart(frame)  # ty: ignore[missing-attribute]
            .mark_line(color=ARM_COLOURS[arm], strokeWidth=1, aria=False)
            .encode(x="days:Q", y="q99:Q")
        )
        q50 = (
            alt.Chart(frame)  # ty: ignore[missing-attribute]
            .mark_line(color=ARM_COLOURS[arm], strokeDash=[4, 3], aria=False)
            .encode(x="days:Q", y="q50:Q")
        )
        dots = (
            alt.Chart(obs)  # ty: ignore[missing-attribute]
            .mark_circle(color=ocf.BLACK_1, size=8, aria=False)
            .encode(x="days:Q", y="observed:Q")
        )
        panels.append(
            alt.layer(band, q99, q50, dots).properties(
                width=PLOT_WIDTH, height=130, title=ARM_NAMES[arm]
            )
        )
    key = key_row(
        rows=[
            [
                Glyph(kind="dot", label="Dots: observed power", size=8),
                Glyph(kind="line", label="Dashed line: median", dash=tuple(DASH)),
                Glyph(kind="line", label="Solid line: q99", stroke=1),
                Glyph(
                    kind="swatch",
                    label="Shade: q05 to q95",
                    colour=ocf.BLACK_1,
                    opacity=0.25,
                ),
            ],
            [Glyph(kind="text", label="Lines and shade take the colour of the panel's arm")],
        ]
    )
    return alt.vconcat(key, *panels).properties(
        title=alt.TitleParams(
            "Whether the bands widen with lead time, for example day 3",
            subtitle=wrap(
                lines=[
                    (
                        "Dots: observed power. Dashed line: median. Solid line: "
                        "q99. Shade: q05 to q95. Power is a fraction of the "
                        "stored effective capacity; the best arm is the one the "
                        "verdict names."
                    )
                ]
            ),
        )
    )


def main() -> None:
    """Draw and save the six figures."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    paths.require_marker(phase="charts")
    labels = paths.farm_labels(time_series_ids=pv_sites()["time_series_id"].to_list())
    folder = paths.CHART_DIR
    contrasts = pl.read_parquet(score.SCORE_DIR / "contrasts.parquet")
    verdict = json.loads(score.VERDICT_PATH.read_text())
    best = verdict["decision"]["best_arm"] or "A"
    look = pl.read_parquet(score.SCORE_DIR / "data_look.parquet")
    e742_charts.save(
        chart=raw_data_chart(look=look, labels=labels), name="fig1_raw_data", folder=folder
    )
    days = pl.read_parquet(score.SCORE_DIR / "days_PM30.parquet")
    picked = pick_gallery(days=days)
    for file in paths.GRID_FILES:
        if args.smoke and file != "PM30":
            continue
        e742_charts.save(
            chart=gallery_chart(file=file, picked=picked, smoke=args.smoke),
            name=f"fig2_gallery_{file}",
            folder=folder,
        )
    files = ["PM30"] if args.smoke else [*paths.FILE_NAMES, *paths.STORED_EXPORTS]
    e742_charts.save(
        chart=tail_chart(contrasts=contrasts, files=files), name="fig3_upper_tail", folder=folder
    )
    if not args.smoke:
        e742_charts.save(chart=response_chart(), name="fig4_response", folder=folder)
        e742_charts.save(chart=clip_chart(), name="fig5_clip_binding", folder=folder)
    else:
        e742_charts.save(chart=response_chart(files=("PM30",)), name="fig4_response", folder=folder)
        e742_charts.save(chart=clip_chart(files=("PM30",)), name="fig5_clip_binding", folder=folder)
    third = picked.filter(pl.col("example") == min(3, picked.height)).row(0, named=True)
    e742_charts.save(
        chart=horizon_chart(day=third, best_arm=best, smoke=args.smoke),
        name="fig6_horizon",
        folder=folder,
    )
    print(f"charts in {folder}", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
