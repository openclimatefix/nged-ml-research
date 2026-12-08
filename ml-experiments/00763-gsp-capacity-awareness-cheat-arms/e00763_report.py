"""Experiment 763: the figures and tables of the write-up, drawn from the stored scores (CPU).

The script reads the files that the scorers wrote under `<763 data>/phase_b/scores/` (the
development scorer's `metrics.parquet`, `per_fold.parquet`, `contrasts.json`, `timing_slices.json`,
`verdict.json`, `meta.json`, and the sealed scorer's `sealed/` folder), the stored forecasts of
arms RL, Ca, Ta, and Cb (ten seeds each, 13 quantile levels), the loss histories, the capacity
tables, PV_Live's file, and experiment 760's observed power and ensemble weather summaries. It fits
nothing and scores nothing: every number it prints comes from a stored file, and the page copies
the numbers from the file `tables.md` that it writes beside the scores.

Figures go to `docs/ml-experiments/00763-gsp-capacity-awareness-cheat-arms/` as SVG, and each is
then run through `npx svgo@4 --multipass --precision=1 --final-newline`.

- `contrasts.svg`: the four contrasts at both series, development interval and sealed point.
- `per_fold_gap.svg`: the per-fold CRPS gap Ca minus Ta and Cb minus Tb, development and sealed.
- `capacity_paths.svg`: PV_Live's capacity at both series with the time-line placebo of five folds.
- `timing_slices.svg`: the contrasts on folds 2024-11 to 2025-01 against 2025-02 to 2025-06.
- `strata_crps.svg` and `strata_median_error.svg`: the strata, forecast-defined beside outcome.
- `example_day_ahead_*.svg` and `example_14_day_*.svg`: forecasts of RL, Ca, Ta, and Cb against
  the reading, for sunny and cloudy origins.
- `loss_history.svg`: the training and validation loss of one fold and seed of each arm.
- `weight_norms.svg`: the norms of the capacity vectors and of the solar branch's output layer.

An example origin is the origin with the highest, or the lowest, mean short-wave forecast for the
next day (valid times 15 to 39 hours after the origin) among the origins of the fold, per series.
The forecast of an arm is the sorted average of its ten seeds' quantiles, as the scorer averages
them. A forecast is in megawatts: the quantile (a share of the effective capacity) times the
effective capacity of the series. Series 28 (Bicker Fen 132kV) and series 27 (Walpole 132kV) are
grid supply points, not NGED metered generators, so the figures name them and show dates.

The norms of arms Ca and Cb are recomputed here from the saved networks (CPU) into
`<763 data>/phase_b/scores/report_weight_norms.json`, because the hidden-power gate rewrote those
two arms' `checks/weights_log.json` with its own two networks after the full log had been written.
Arms Ta and Tb are read from their `weights_log.json`.

Usage: python e00763_report.py   (with `PYTHONPATH` holding this folder and `src`)
"""

import json
import os
import subprocess
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00763_capacity as cap
import e00763_common as common
import numpy as np
import plotting.ocf_theme as theme
import polars as pl

SCORES: Final[Path] = common.DATA_DIR / common.PHASE_B_DIRNAME / "scores"
"""The development scorer's output folder."""
SEALED: Final[Path] = SCORES / "sealed"
"""The sealed scorer's output folder."""
PHASE_B: Final[Path] = common.DATA_DIR / common.PHASE_B_DIRNAME
"""Phase B's data folder."""
DOCS: Final[Path] = Path(__file__).resolve().parents[2] / "docs" / "ml-experiments" / common.NAME
"""The write-up's folder, which holds the figures."""
E760_OBSERVED: Final[Path] = common.E760_INPUTS / "observed.parquet"
"""Experiment 760's observed power (megawatts) of the grid supply points."""
E760_FLAGGED: Final[Path] = common.E760_INPUTS / "flagged_keys.parquet"
"""Half-hours that the `substation_zero` rule drops."""
E760_SUMMARY: Final[Path] = common.E760_INPUTS / "ens_summary_nodes"
"""Experiment 760's ensemble-mean and ensemble-spread weather summaries, one file per origin day."""
E760_LOSS: Final[Path] = common.E760_ARM_R.parent / "arm_RL" / "work" / "gsp" / "loss_history"
"""Experiment 760's loss histories of the control RL."""

WIDTH: Final[int] = 640
"""The plot area's width in pixels (the figure is about 680 pixels wide with its labels)."""
SERIES_NAME: Final[dict[int, str]] = {
    28: "Bicker Fen 132kV (series 28)",
    27: "Walpole 132kV (series 27)",
}
ARM_COLOUR: Final[dict[str, str]] = {
    "RL": theme.DATA_BLUE,
    "Ca": theme.BRAND_ORANGE,
    "Ta": theme.BRAND_ORANGE_LIGHT,
    "Cb": theme.DATA_PURPLE,
    "Tb": theme.DATA_PURPLE_LIGHT,
}
"""RL is blue; the cheat arms are the saturated hue and their placebos the light shade of it."""
ARM_ORDER: Final[tuple[str, ...]] = ("RL", "Ca", "Ta", "Cb", "Tb")
EXAMPLE_ARMS: Final[tuple[str, ...]] = ("RL", "Ca", "Ta", "Cb")
EXAMPLE_FOLDS: Final[tuple[str, ...]] = ("2025-06", "2026-05")
"""The folds that the example forecasts come from (a summer month and a spring month)."""
BAND_OUTER: Final[tuple[str, str]] = ("q05", "q95")
BAND_INNER: Final[tuple[str, str]] = ("q20", "q80")
LOSS_FOLD: Final[str] = "2025-06"
LOSS_SEED: Final[int] = 0
CONTRASTS: Final[tuple[tuple[str, str], ...]] = (
    ("Q1", "Q1: Ca minus Ta (capacity input against placebo)"),
    ("Q2", "Q2: Cb minus Tb (ratio branch against placebo)"),
    ("G_Ca", "G_Ca: Ca minus RL"),
    ("G_Cb", "G_Cb: Cb minus RL"),
)
"""The four reported contrasts and their labels."""
LEVELS: Final[tuple[str, ...]] = (
    "q01",
    "q02",
    "q05",
    "q10",
    "q20",
    "q35",
    "q50",
    "q65",
    "q80",
    "q90",
    "q95",
    "q98",
    "q99",
)
"""NGED's 13 delivery quantile levels, the columns of a stored forecast."""
METRIC_COLUMNS: Final[tuple[str, ...]] = (
    "crps",
    "mae_median",
    "in90",
    "below_q01",
    "below_q05",
    "above_q95",
    "above_q99",
    "pinball_q01",
    "pinball_q05",
    "pinball_q95",
    "pinball_q99",
)
STRATUM_LABEL: Final[dict[str, str]] = {
    "all": "All counted rows",
    "sunny_sw": "Sunny by forecast short-wave",
    "sunny_csi": "Sunny by forecast clear-sky index",
    "outcome": "Sunny by observed output",
    "lead_12_36": "Leads 12 to 36 hours",
}
TABLES: list[str] = []
"""The markdown that `main` writes to `tables.md`."""


def say(*, text: str = "") -> None:
    """Print a line and keep it for `tables.md`."""
    print(text)
    TABLES.append(text)


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write a chart as SVG into the docs folder and optimise it with svgo."""
    path = DOCS / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        [
            "npx",
            "--yes",
            "svgo@4",
            "--multipass",
            "--precision=1",
            "--final-newline",
            str(path),
            "-o",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    size_kb = path.stat().st_size / 1024
    assert size_kb < 500, f"{path} is {size_kb:.0f} KB"
    print(f"wrote {path.name} ({size_kb:.0f} KB)")


def wrap(*, text: str, width: int = 110) -> list[str]:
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


def titled(*, chart: alt.TopLevelMixin, title: str, subtitle: str) -> alt.TopLevelMixin:
    """Return the chart with a wrapped title and subtitle."""
    return chart.properties(
        title=alt.TitleParams(text=wrap(text=title, width=90), subtitle=wrap(text=subtitle))
    )


def interval_panel(
    *,
    rows: pl.DataFrame,
    labels: list[str],
    lane_colours: Mapping[str, str],
    x_title: str,
    title: str,
    with_zero_rule: bool = True,
) -> alt.LayerChart | alt.FacetChart:
    """Draw one panel of dots with intervals on striped numeric rows.

    Args:
        rows: Columns `row` (an integer), `lane`, `offset` (the lane's vertical offset), `point`,
            `lower`, `upper` (null for a point without an interval), and `shape`.
        labels: The row names, indexed by `row`.
        lane_colours: The colour of each lane.
        x_title: The axis title.
        title: The panel's title.
        with_zero_rule: Whether to draw a rule at zero.

    Returns:
        The layered chart.
    """
    data = rows.with_columns(y=pl.col("row") + pl.col("offset"))
    n = len(labels)
    label_expr = "[" + ",".join(json.dumps(label) for label in labels) + "][datum.value]"
    y_axis = alt.Axis(
        values=list(range(n)),
        labelExpr=label_expr,
        title=None,
        grid=False,
        labelLimit=330,
        ticks=False,
        domain=False,
    )
    y = alt.Y("y:Q", scale=alt.Scale(domain=[n - 0.5, -0.5]), axis=y_axis)
    colour = alt.Color(
        "lane:N",
        scale=alt.Scale(domain=list(lane_colours), range=list(lane_colours.values())),
        legend=alt.Legend(
            title=None,
            orient="top",
            columns=len(lane_colours) if len(lane_colours) > 2 else 1,
            labelLimit=600,
        ),
    )
    height = 36 * n
    stripes = (
        alt.Chart(  # ty: ignore[missing-attribute]
            pl.DataFrame(
                {"lo": [i - 0.5 for i in range(1, n, 2)], "hi": [i + 0.5 for i in range(1, n, 2)]}
            )
        )
        .mark_rect(color="#EDEDED")
        .encode(y=alt.Y("lo:Q", scale=alt.Scale(domain=[n - 0.5, -0.5]), axis=y_axis), y2="hi:Q")
    )
    base = alt.Chart(data)
    bars = (
        base.transform_filter("datum.lower != null")  # ty: ignore[missing-attribute]
        .mark_rule(strokeWidth=3)
        .encode(y=y, x=alt.X("lower:Q", title=x_title), x2="upper:Q", color=colour)
    )
    dots = base.mark_point(aria=False, filled=True, size=70, opacity=1).encode(  # ty: ignore[missing-attribute]
        y=y,
        x=alt.X("point:Q", title=x_title),
        color=colour,
        shape=alt.Shape(
            "shape:N",
            scale=alt.Scale(
                domain=["circle", "diamond", "square"], range=["circle", "diamond", "square"]
            ),
            legend=None,
        ),
        tooltip=alt.value(None),
    )
    layers = [stripes, bars, dots]
    if with_zero_rule:
        layers.append(
            alt.Chart(pl.DataFrame({"x": [0.0]}))  # ty: ignore[missing-attribute]
            .mark_rule(color="black", strokeDash=[4, 3])
            .encode(x="x:Q")
        )
    return alt.layer(*layers).properties(width=WIDTH, height=height, title=title)


def contrasts_figure() -> None:
    """Draw the four contrasts at both series, with the sealed block's points."""
    dev = json.loads((SCORES / "contrasts.json").read_text())
    sealed = json.loads((SEALED / "result.json").read_text())["points"]
    lanes = {
        "Development folds 2024-11 to 2026-06 (interval)": theme.DATA_BLUE,
        "Sealed folds 2026-07 to 2026-11 (point only)": theme.BRAND_ORANGE,
    }
    lane_keys = list(lanes)
    labels = [label for _name, label in CONTRASTS]
    panels = []
    for series in (28, 27):
        rows = []
        for row, (name, _label) in enumerate(CONTRASTS):
            entry = dev[f"{name}|{series}|all"]
            rows.append(
                {
                    "row": row,
                    "lane": lane_keys[0],
                    "offset": -0.14,
                    "point": entry["point"],
                    "lower": entry["lower"],
                    "upper": entry["upper"],
                    "shape": "circle",
                }
            )
            rows.append(
                {
                    "row": row,
                    "lane": lane_keys[1],
                    "offset": 0.14,
                    "point": sealed[f"{name}|{series}"],
                    "lower": None,
                    "upper": None,
                    "shape": "diamond",
                }
            )
        frame = pl.DataFrame(rows, schema_overrides={"lower": pl.Float64, "upper": pl.Float64})
        panels.append(
            interval_panel(
                rows=frame,
                labels=labels,
                lane_colours=lanes,
                x_title=(
                    "CRPS difference (points of effective capacity; negative favours the first arm "
                    "named)"
                ),
                title=SERIES_NAME[series],
            )
        )
    chart = alt.vconcat(*panels).resolve_scale(color="shared")
    save(
        chart=titled(
            chart=chart,  # ty: ignore[invalid-argument-type]
            title=(
                "Neither capacity-aware arm beat its placebo, and every development interval "
                "spans zero"
            ),
            subtitle=(
                "Dot: difference in mean 13-level CRPS of the 10-seed quantile average, leads "
                "above 0 and up to 120 hours. "
                "Line: 97.5% interval from resampling whole months plus the seed jackknife "
                "(Bonferroni over 2 counted contrasts). "
                "Diamond: sealed-block point estimate, scored once, no interval. Dashed rule: no "
                "difference."
            ),
        ),
        name="contrasts",
    )


def per_fold_figure() -> None:
    """Draw the per-fold CRPS gap Ca minus Ta and Cb minus Tb for both series."""
    frame = pl.concat(
        [
            pl.read_parquet(SCORES / "per_fold.parquet").with_columns(window=pl.lit("Development")),
            pl.read_parquet(SEALED / "per_fold.parquet").with_columns(window=pl.lit("Sealed")),
        ]
    )
    wide = frame.pivot(on="model", index=["series", "month", "window"], values="crps")
    gaps = pl.concat(
        [
            wide.select(
                "series",
                "month",
                "window",
                gap=pl.col("Ca") - pl.col("Ta"),
                pair=pl.lit("Ca minus Ta"),
            ),
            wide.select(
                "series",
                "month",
                "window",
                gap=pl.col("Cb") - pl.col("Tb"),
                pair=pl.lit("Cb minus Tb"),
            ),
        ]
    ).with_columns(date=pl.col("month").str.to_date("%Y-%m").cast(pl.Datetime))
    gaps.write_csv(SCORES / "per_fold_gaps.csv")
    panels = []
    for series in (28, 27):
        data = gaps.filter(pl.col("series") == series)
        colour = alt.Color(
            "pair:N",
            scale=alt.Scale(
                domain=["Ca minus Ta", "Cb minus Tb"], range=[theme.BRAND_ORANGE, theme.DATA_PURPLE]
            ),
            legend=alt.Legend(title=None, orient="top"),
        )
        line = (
            alt.Chart(data)  # ty: ignore[missing-attribute]
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X(
                    "date:T",
                    title=None,
                    axis=alt.Axis(format="%Y-%m", labelAngle=-45, tickCount="month"),
                ),
                y=alt.Y("gap:Q", title="CRPS gap (points)"),
                color=colour,
            )
        )
        dots = (
            alt.Chart(data)  # ty: ignore[missing-attribute]
            .mark_point(aria=False, filled=True, size=40, opacity=1)
            .encode(
                x="date:T",
                y="gap:Q",
                color=colour,
                shape=alt.Shape(
                    "window:N",
                    scale=alt.Scale(domain=["Development", "Sealed"], range=["circle", "diamond"]),
                    legend=alt.Legend(title=None, orient="top"),
                ),
            )
        )
        zero = (
            alt.Chart(pl.DataFrame({"y": [0.0]}))  # ty: ignore[missing-attribute]
            .mark_rule(color="black", strokeDash=[4, 3])
            .encode(y="y:Q")
        )
        step = (
            alt.Chart(pl.DataFrame({"x": [date(2025, 1, 30)]}))  # ty: ignore[missing-attribute]
            .mark_rule(color=theme.GREY_3, strokeWidth=2)
            .encode(x="x:T")
        )
        panels.append(
            alt.layer(zero, step, line, dots).properties(
                width=WIDTH, height=170, title=SERIES_NAME[series]
            )
        )
    save(
        chart=titled(
            chart=alt.vconcat(*panels),
            title=(
                "The CRPS gap between each cheat arm and its placebo changes sign from fold to fold"
            ),
            subtitle=(
                "Each dot is one fold's mean CRPS of the cheat arm minus its placebo's (points of "
                "effective capacity; "
                "negative favours the cheat arm). Circle: development fold. Diamond: sealed fold. "
                "Grey rule: 2025-01-30, the +70 MW step at series 28. Dashed rule: no difference."
            ),
        ),
        name="per_fold_gap",
    )


def capacity_figure() -> None:
    """Draw PV_Live's capacity with the time-line placebo of five folds and the known steps."""
    pv = pl.read_parquet(common.PVLIVE_PATH)
    lines = pl.read_parquet(PHASE_B / "inputs" / "capacity" / "lines.parquet")
    folds = ("2024-11", "2025-02", "2025-06", "2025-12", "2026-06")
    panels = []
    for series in (28, 27):
        daily = (
            pv.filter(pl.col("gsp_id") == common.PVLIVE_GSP_OF_SERIES[series])
            .filter(pl.col("time") >= datetime(2021, 10, 1, tzinfo=UTC))
            .sort("time")
            .group_by_dynamic("time", every="1d")
            .agg(pl.col("capacity_mwp").last())
            .select(origin=pl.col("time").dt.replace_time_zone(None), mw=pl.col("capacity_mwp"))
            .with_columns(kind=pl.lit("PV_Live capacity (arms Ca and Cb)"))
        )
        placebo = (
            lines.filter((pl.col("series") == series) & pl.col("month").is_in(folds))
            .select(
                origin=pl.col("origin").dt.replace_time_zone(None),
                mw=pl.col("line_mw"),
                fold=pl.col("month"),
            )
            .with_columns(kind=pl.lit("Time-line placebo (arms Ta and Tb), one line per fold"))
        )
        domain = [
            alt.DateTime(year=2021, month=10, date=1),
            alt.DateTime(year=2026, month=11, date=1),
        ]
        x = alt.X(
            "origin:T",
            title=None,
            scale=alt.Scale(domain=domain),
            axis=alt.Axis(format="%Y-%m", tickCount="year"),
        )
        colour = alt.Color(
            "kind:N",
            scale=alt.Scale(
                domain=[
                    "PV_Live capacity (arms Ca and Cb)",
                    "Time-line placebo (arms Ta and Tb), one line per fold",
                ],
                range=[theme.BRAND_ORANGE, theme.DATA_BLUE],
            ),
            legend=alt.Legend(title=None, orient="top", columns=1, labelLimit=600),
        )
        capacity = (
            alt.Chart(daily)  # ty: ignore[missing-attribute]
            .mark_line(strokeWidth=3, interpolate="step-after")
            .encode(x=x, y=alt.Y("mw:Q", title="Capacity (MWp, DC)"), color=colour)
        )
        lines_layer = (
            alt.Chart(placebo)  # ty: ignore[missing-attribute]
            .mark_line(strokeWidth=1.2, opacity=0.8)
            .encode(x=x, y="mw:Q", detail="fold:N", color=colour)
        )
        step_rows = [
            {
                "x": date.fromisoformat(d),
                "label": f"+{mw:g} MW on {d}",
            }
            for i, (d, mw) in enumerate(s for s in cap.KNOWN_STEPS[series] if s[0] >= "2024-01-01")
        ]
        steps = (
            alt.Chart(pl.DataFrame(step_rows))  # ty: ignore[missing-attribute]
            .mark_rule(color="grey", strokeDash=[2, 3])
            .encode(x="x:T")
        )
        step_texts = [
            alt.Chart(pl.DataFrame([row]))  # ty: ignore[missing-attribute]
            .mark_text(align="left", baseline="top", dx=4, dy=4 + 80 * i, fontSize=11)
            .encode(x="x:T", y=alt.value(0), text="label:N")
            for i, row in enumerate(step_rows)
        ]
        panels.append(
            alt.layer(capacity, lines_layer, steps, *step_texts).properties(
                width=WIDTH, height=190, title=SERIES_NAME[series]
            )
        )
    save(
        chart=titled(
            chart=alt.vconcat(*panels).resolve_scale(color="shared"),  # ty: ignore[invalid-argument-type]
            title=(
                "The capacity grows in steps, and the placebo gives the same start and end by a "
                "straight line"
            ),
            subtitle=(
                "Orange: PV_Live's latest revision of the capacity behind each grid supply point "
                "(daily). "
                "Blue: the time-line placebo of five folds (2024-11, 2025-02, 2025-06, 2025-12, "
                "2026-06), each a straight "
                "line from the capacity at 2021-10-01 to the capacity at its fold's cut-off, "
                "ending there. "
                "Dotted rules: capacity steps since 2024 that PV_Live shows."
            ),
        ),
        name="capacity_paths",
    )


def timing_figure() -> None:
    """Draw the contrasts on the early folds (around the 2025-01-30 step) against the late folds."""
    timing = json.loads((SCORES / "timing_slices.json").read_text())
    lanes = {
        "Folds 2024-11 to 2025-01 (the 2025-01-30 step is after the cut-off)": theme.BRAND_ORANGE,
        "Folds 2025-02 to 2025-06 (the step is before the cut-off)": theme.DATA_BLUE,
    }
    keys = dict(zip(lanes, ("early", "late"), strict=True))
    labels = [label for _name, label in CONTRASTS]
    panels = []
    for series in (28, 27):
        rows = []
        for row, (name, _label) in enumerate(CONTRASTS):
            for i, lane in enumerate(lanes):
                entry = timing[f"{name}|{series}|{keys[lane]}"]
                rows.append(
                    {
                        "row": row,
                        "lane": lane,
                        "offset": (-0.14, 0.14)[i],
                        "point": entry["point"],
                        "lower": entry["lower"],
                        "upper": entry["upper"],
                        "shape": "circle",
                    }
                )
        panels.append(
            interval_panel(
                rows=pl.DataFrame(rows),
                labels=labels,
                lane_colours=lanes,
                x_title=(
                    "CRPS difference (points of effective capacity; negative favours the first arm "
                    "named)"
                ),
                title=SERIES_NAME[series],
            )
        )
    save(
        chart=titled(
            chart=alt.vconcat(*panels).resolve_scale(color="shared"),  # ty: ignore[invalid-argument-type]
            title=(
                "Around the +70 MW step at Bicker Fen, the capacity input is not clearly better "
                "than its placebo"
            ),
            subtitle=(
                "Same contrasts as the first figure, on two groups of folds. Dot: difference in "
                "mean CRPS. "
                "Line: 97.5% interval from resampling whole months (3 or 5 months only) plus the "
                "seed jackknife. "
                "Dashed rule: no difference."
            ),
        ),
        name="timing_slices",
    )


def strata_figure(*, column: str, name: str, title: str, subtitle: str, x_title: str) -> None:
    """Draw one metric by stratum for both series and the five arms (dots in lanes)."""
    metrics = pl.read_parquet(SCORES / "metrics.parquet").filter(pl.col("model").is_in(ARM_ORDER))
    strata = ("all", "sunny_sw", "sunny_csi", "outcome")
    labels = [STRATUM_LABEL[s] for s in strata]
    panels = []
    for series in (28, 27):
        rows = []
        for row, stratum in enumerate(strata):
            for lane, arm in enumerate(ARM_ORDER):
                value = metrics.filter(
                    (pl.col("model") == arm)
                    & (pl.col("series") == series)
                    & (pl.col("stratum") == stratum)
                )[column].item()
                rows.append(
                    {
                        "row": row,
                        "lane": arm,
                        "offset": (lane - 2) * 0.14,
                        "point": value,
                        "lower": None,
                        "upper": None,
                        "shape": "circle" if arm in {"RL", "Ca", "Cb"} else "square",
                    }
                )
        panels.append(
            interval_panel(
                rows=pl.DataFrame(
                    rows, schema_overrides={"lower": pl.Float64, "upper": pl.Float64}
                ),
                labels=labels,
                lane_colours={arm: ARM_COLOUR[arm] for arm in ARM_ORDER},
                x_title=x_title,
                title=SERIES_NAME[series],
                with_zero_rule=column == "median_err",
            )
        )
    save(
        chart=titled(
            chart=alt.vconcat(*panels).resolve_scale(color="shared"),  # ty: ignore[invalid-argument-type]
            title=title,
            subtitle=subtitle,  # ty: ignore[invalid-argument-type]
        ),
        name=name,
    )


def read_observed() -> pl.DataFrame:
    """Return the observed power (MW) of both series, with the flagged half-hours removed."""
    flagged = pl.read_parquet(E760_FLAGGED).select("time_series_id", "valid_time")
    observed = pl.read_parquet(
        E760_OBSERVED, columns=["time_series_id", "valid_time", "power"]
    ).filter(pl.col("time_series_id").is_in([28, 27]))
    return observed.join(flagged, on=["time_series_id", "valid_time"], how="anti")


def read_average(*, arm: str, month: str, series: int) -> pl.DataFrame:
    """Return an arm's sorted 10-seed quantile average for a fold and series, in MW."""
    stack = []
    keys = None
    for seed in common.SEEDS:
        path = common.model_dir(model=arm) / f"{month}_s{seed}.parquet"
        frame = (
            pl.read_parquet(path)
            .filter(pl.col("time_series_id") == series)
            .sort("power_fcst_init_time", "valid_time")
        )
        keys = frame.select("power_fcst_init_time", "valid_time")
        stack.append(frame.select(list(LEVELS)).to_numpy().astype(np.float64))
    mean = np.sort(np.mean(stack, axis=0), axis=1) * common.EFFECTIVE_CAPACITY_MW[series]
    assert keys is not None
    return keys.hstack(pl.DataFrame(mean, schema=list(LEVELS)))


def pick_origins(*, month: str, series: int) -> dict[str, datetime]:
    """Return the sunniest and the cloudiest origin of a fold, by next-day mean short-wave."""
    rows = []
    year, number = map(int, month.split("-"))
    first = date(year, number, 1)
    for day in range(31):
        current = date.fromordinal(first.toordinal() + day)
        if current.month != number:
            break
        path = E760_SUMMARY / f"init={current:%Y-%m-%d}.parquet"
        frame = pl.read_parquet(
            path, columns=["time_series_id", "power_fcst_init_time", "valid_time", "mean_shortwave"]
        ).filter(pl.col("time_series_id") == series)
        lead = (frame["valid_time"] - frame["power_fcst_init_time"]).dt.total_hours()
        window = frame.filter((lead >= 15) & (lead < 39))
        rows.append(
            {
                "origin": frame["power_fcst_init_time"][0],
                "sw": float(window["mean_shortwave"].to_numpy().mean()),
            }
        )
    table = pl.DataFrame(rows).sort("sw")
    print(f"{month} series {series}: cloudiest {table.row(0)}, sunniest {table.row(-1)}")
    return {"cloudy": table["origin"][0], "sunny": table["origin"][-1]}


def example_chart(
    *,
    forecasts: dict[str, pl.DataFrame],
    truth: pl.DataFrame,
    origin: datetime,
    horizon: str,
    series: int,
) -> alt.VConcatChart:
    """Draw one panel per arm for one origin: bands and median against the reading."""
    origin_utc = origin.replace(tzinfo=UTC) if origin.tzinfo is None else origin
    panels = []
    parts = []
    for arm, frame in forecasts.items():
        part = frame.filter(pl.col("power_fcst_init_time") == origin).with_columns(arm=pl.lit(arm))
        parts.append(part)
    stacked = pl.concat(parts)
    if horizon == "day_ahead":
        day_start = (origin_utc.replace(hour=0, minute=0, second=0, microsecond=0)).replace(
            tzinfo=None
        )
        day_start = datetime.fromordinal(day_start.toordinal() + 1)
        lo = datetime(day_start.year, day_start.month, day_start.day, tzinfo=UTC)
        hi = datetime.fromordinal(day_start.toordinal() + 1)
        hi = datetime(hi.year, hi.month, hi.day, tzinfo=UTC)
        scale_hours = 1.0
        x_title = "Hour of the day after the origin (UTC)"
        x_axis = alt.Axis(values=[0, 6, 12, 18, 24])
        x_domain = [0, 24]
    else:
        lo = origin_utc
        hi = datetime.fromordinal(origin_utc.toordinal() + 14)
        hi = datetime(hi.year, hi.month, hi.day, origin_utc.hour, tzinfo=UTC)
        scale_hours = 24.0
        x_title = "Days after the origin (09:00 UTC)"
        x_axis = alt.Axis(values=list(range(0, 15, 2)))
        x_domain = [0, 14]
    window = stacked.filter(
        (pl.col("valid_time") >= lo) & (pl.col("valid_time") <= hi)
    ).with_columns(x=(pl.col("valid_time") - pl.lit(lo)).dt.total_minutes() / (60.0 * scale_hours))
    actual = truth.filter(
        (pl.col("time_series_id") == series)
        & (pl.col("valid_time") >= lo)
        & (pl.col("valid_time") <= hi)
    ).with_columns(x=(pl.col("valid_time") - pl.lit(lo)).dt.total_minutes() / (60.0 * scale_hours))
    low = float(window["q01"].to_numpy().min())
    high = float(window["q99"].to_numpy().max())
    reading = actual["power"].to_numpy()
    pad = 0.05 * (high - low)
    y_scale = alt.Scale(
        domain=[min(low, float(reading.min())) - pad, max(high, float(reading.max())) + pad]
    )
    x = alt.X("x:Q", title=x_title, scale=alt.Scale(domain=x_domain), axis=x_axis)
    for arm in forecasts:
        data = window.filter(pl.col("arm") == arm)
        outer = (
            alt.Chart(data)  # ty: ignore[missing-attribute]
            .mark_area(color=ARM_COLOUR[arm], opacity=0.25)
            .encode(
                x=x,
                y=alt.Y(f"{BAND_OUTER[0]}:Q", scale=y_scale, title="MW"),
                y2=f"{BAND_OUTER[1]}:Q",
            )
        )
        inner = (
            alt.Chart(data)  # ty: ignore[missing-attribute]
            .mark_area(color=ARM_COLOUR[arm], opacity=0.45)
            .encode(x=x, y=alt.Y(f"{BAND_INNER[0]}:Q", scale=y_scale), y2=f"{BAND_INNER[1]}:Q")
        )
        median = (
            alt.Chart(data)  # ty: ignore[missing-attribute]
            .mark_line(color=ARM_COLOUR[arm], strokeWidth=2)
            .encode(x=x, y=alt.Y("q50:Q", scale=y_scale))
        )
        reading = (
            alt.Chart(actual)  # ty: ignore[missing-attribute]
            .mark_line(color=theme.BLACK_1, strokeWidth=1.5)
            .encode(x=x, y=alt.Y("power:Q", scale=y_scale))
        )
        layers = [outer, inner, median, reading]
        if horizon == "full":
            layers.append(
                alt.Chart(pl.DataFrame({"x": [5.0]}))  # ty: ignore[missing-attribute]
                .mark_rule(color="grey", strokeDash=[4, 3])
                .encode(x="x:Q")
            )
        panels.append(alt.layer(*layers).properties(width=WIDTH, height=105, title=f"Arm {arm}"))
    return alt.vconcat(*panels)


def examples_figures() -> None:
    """Draw the day-ahead and 14-day examples for sunny and cloudy origins of both series."""
    truth = read_observed()
    for series in (28, 27):
        for month in EXAMPLE_FOLDS:
            origins = pick_origins(month=month, series=series)
            forecasts = {
                arm: read_average(arm=arm, month=month, series=series) for arm in EXAMPLE_ARMS
            }
            for kind, origin in origins.items():
                horizons = ("day_ahead", "full") if month == EXAMPLE_FOLDS[0] else ("day_ahead",)
                for horizon in horizons:
                    chart = example_chart(
                        forecasts=forecasts,
                        truth=truth,
                        origin=origin,
                        horizon=horizon,
                        series=series,
                    )
                    where = (
                        "the day after the origin"
                        if horizon == "day_ahead"
                        else "the 14 days after the origin"
                    )
                    sunny = "the sunniest" if kind == "sunny" else "the cloudiest"
                    title = (
                        f"{SERIES_NAME[series]}: {where}, {sunny} origin of {month}"
                        f" ({origin:%Y-%m-%d}), in megawatts"
                    )
                    sub = (
                        "Black line: the reading. Coloured line: the median of the 10-seed "
                        "average. Dark band: 20% to 80%. "
                        "Light band: 5% to 95%. "
                        + (
                            "Grey rule: the 5-day limit of the scored leads. "
                            if horizon == "full"
                            else ""
                        )
                        + "The origin has the highest (sunny) or lowest (cloudy) mean forecast "
                        "short-wave over the day after it."
                    )
                    stem = "day_ahead" if horizon == "day_ahead" else "14_day"
                    save(
                        chart=titled(chart=chart, title=title, subtitle=sub),
                        name=f"example_{stem}_s{series}_{month}_{kind}",
                    )


def read_losses() -> pl.DataFrame:
    """Return the loss histories of one fold and seed, per arm and stage."""
    rows = []
    for arm in ARM_ORDER:
        for stage in ("step2", "finetune"):
            if arm == "RL":
                path = E760_LOSS / stage / f"{LOSS_FOLD}_s{LOSS_SEED}.json"
            else:
                path = (
                    common.work_dir(arm=arm)
                    / "loss_history"
                    / stage
                    / f"{LOSS_FOLD}_s{LOSS_SEED}.json"
                )
            if not path.exists():
                print(f"no loss history for {arm} {stage}")
                continue
            body = json.loads(path.read_text())
            rows.extend(
                {
                    "arm": arm,
                    "stage": stage,
                    "epoch": entry["epoch"],
                    "training": entry["train"],
                    "validation": entry["val"],
                    "best": body["best_epoch"],
                }
                for entry in body["epochs"]
            )
    return pl.DataFrame(rows)


def loss_figure() -> None:
    """Draw the training and validation loss of each arm, with the stored epoch marked."""
    frame = read_losses()
    long = frame.unpivot(
        on=["training", "validation"],
        index=["arm", "stage", "epoch", "best"],
        variable_name="set",
        value_name="loss",
    )
    panels = []
    for stage, label in (
        ("step2", "Stage 2: the whole network on the long ensemble window"),
        ("finetune", "Fine-tuning on the recent window"),
    ):
        data = long.filter(pl.col("stage") == stage)
        colour = alt.Color(
            "arm:N",
            scale=alt.Scale(domain=list(ARM_ORDER), range=[ARM_COLOUR[a] for a in ARM_ORDER]),
            legend=alt.Legend(title=None, orient="top"),
        )
        lines = (
            alt.Chart(data)  # ty: ignore[missing-attribute]
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("loss:Q", title="Negative log-likelihood", scale=alt.Scale(zero=False)),
                color=colour,
                strokeDash=alt.StrokeDash(
                    "set:N",
                    scale=alt.Scale(domain=["training", "validation"], range=[[1, 0], [5, 3]]),
                    legend=alt.Legend(title=None, orient="top"),
                ),
            )
        )
        best = (
            alt.Chart(  # ty: ignore[missing-attribute]
                data.filter((pl.col("epoch") == pl.col("best")) & (pl.col("set") == "validation"))
            )
            .mark_point(
                aria=False,
                filled=True,
                size=110,
                shape="diamond",
                stroke="black",
                strokeWidth=1,
                opacity=1,
            )
            .encode(x="epoch:Q", y="loss:Q", color=colour)
        )
        panels.append(alt.layer(lines, best).properties(width=WIDTH, height=190, title=label))
    save(
        chart=titled(
            chart=alt.vconcat(*panels).resolve_scale(color="shared"),  # ty: ignore[invalid-argument-type]
            title=(
                "In this fold and seed, Ca and Ta reach a lower loss than RL, Cb, and Tb, and Ca "
                "and Ta behave alike"
            ),
            subtitle=(
                f"Fold {LOSS_FOLD}, seed {LOSS_SEED}. Solid line: training loss. Dashed line: "
                f"validation loss. "
                "Diamond: the epoch of the stored network (the lowest validation loss). The loss "
                "is the mixture's negative "
                "log-likelihood on standardised targets, so it is comparable between arms and not "
                "in physical units."
            ),
        ),
        name="loss_history",
    )


def cap_norms_of(*, arm: str) -> list[dict[str, Any]]:
    """Return the capacity-vector or solar-output norms of an arm's saved networks (CPU)."""
    import torch  # ty: ignore[import-not-found]

    rows = []
    work = common.work_dir(arm=arm)
    for stage, pattern in (
        ("step2", "step2/{tag}/{month}_s{seed}.pt"),
        ("finetune", "models/{tag}/{month}_d0_s{seed}.pt"),
    ):
        for month in common.MONTHS_B:
            for seed in common.SEEDS:
                path = work / pattern.format(tag=common.TAG, month=month, seed=seed)
                if not path.exists():
                    continue
                state = torch.load(path, map_location="cpu")
                norms = {n: float(state[n].double().norm()) for n in common.CAP_NAMES if n in state}
                numbers = {
                    int(n.split(".")[1])
                    for n in state
                    if n.startswith(common.SOLAR_H_PREFIX) and n.endswith(".weight")
                }
                if numbers:
                    layer = f"{common.SOLAR_H_PREFIX}{max(numbers)}"
                    parts = [
                        state[f"{layer}.weight"].double().flatten(),
                        state[f"{layer}.bias"].double(),
                    ]
                    norms["solar_h_out"] = float(torch.cat(parts).norm())
                rows.append({"stage": stage, "month": month, "seed": seed, **norms})
    return rows


def weight_rows() -> pl.DataFrame:
    """Return the norms of all four arms, from `weights_log.json` or from the saved networks."""
    cache = SCORES / "report_weight_norms.json"
    if cache.exists():
        data = json.loads(cache.read_text())
    else:
        data = {}
        for arm in ("Ca", "Ta", "Cb", "Tb"):
            log = json.loads((PHASE_B / arm / "checks" / "weights_log.json").read_text())
            rows = log["rows"] if len(log["rows"]) >= 500 else cap_norms_of(arm=arm)
            data[arm] = rows
        cache.write_text(json.dumps(data))
    frames = [
        pl.DataFrame(rows, infer_schema_length=None).with_columns(arm=pl.lit(arm))
        for arm, rows in data.items()
    ]
    return pl.concat(frames, how="diagonal")


def weights_figure() -> None:
    """Draw the capacity-vector norms (Ca, Ta) and the solar output norm (Cb, Tb)."""
    frame = weight_rows().filter(pl.col("stage") == "finetune")
    low = float(
        min(
            float(frame[c].to_numpy().min())
            for c in (*common.CAP_NAMES, "solar_h_out")
            if c in frame.columns and frame[c].null_count() < frame.height
        )
    )
    print(f"smallest fine-tuned norm over all networks: {low:.3g}")
    capacity = (
        frame.filter(pl.col("arm").is_in(["Ca", "Ta"]))
        .unpivot(
            on=list(common.CAP_NAMES),
            index=["arm", "month", "seed"],
            variable_name="vector",
            value_name="norm",
        )
        .group_by("arm", "month", "vector")
        .agg(norm=pl.col("norm").mean())
        .with_columns(date=pl.col("month").str.to_date("%Y-%m").cast(pl.Datetime))
    )
    solar = (
        frame.filter(pl.col("arm").is_in(["Cb", "Tb"]))
        .group_by("arm", "month")
        .agg(norm=pl.col("solar_h_out").mean())
        .with_columns(date=pl.col("month").str.to_date("%Y-%m").cast(pl.Datetime))
    )
    x = alt.X(
        "date:T", title=None, axis=alt.Axis(format="%Y-%m", labelAngle=-45, tickCount="month")
    )
    cap_chart = (
        alt.Chart(capacity)  # ty: ignore[missing-attribute]
        .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=30))
        .encode(
            x=x,
            y=alt.Y("norm:Q", title="Mean norm over 10 seeds", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(domain=["Ca", "Ta"], range=[ARM_COLOUR["Ca"], ARM_COLOUR["Ta"]]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            strokeDash=alt.StrokeDash("vector:N", legend=alt.Legend(title=None, orient="top")),
        )
        .properties(
            width=WIDTH,
            height=200,
            title="Arms Ca and Ta: norm of each of the three capacity vectors after fine-tuning",
        )
    )
    solar_chart = (
        alt.Chart(solar)  # ty: ignore[missing-attribute]
        .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=30))
        .encode(
            x=x,
            y=alt.Y("norm:Q", title="Mean norm over 10 seeds", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(domain=["Cb", "Tb"], range=[ARM_COLOUR["Cb"], ARM_COLOUR["Tb"]]),
                legend=alt.Legend(title=None, orient="top"),
            ),
        )
        .properties(
            width=WIDTH,
            height=200,
            title="Arms Cb and Tb: norm of the solar branch's output layer after fine-tuning",
        )
    )
    save(
        chart=titled(
            chart=alt.vconcat(cap_chart, solar_chart).resolve_scale(
                color="independent", strokeDash="independent"
            ),  # ty: ignore[invalid-argument-type]
            title=(
                "The capacity weights moved away from zero in every network, so the arms did use "
                "the capacity"
            ),
            subtitle=(
                "Each point is one fold's mean over 10 seeds of the Euclidean norm of a weight "
                "vector. All weights start at zero. "
                "A norm below 1e-6 anywhere would have stopped the run. Dash: which of the three "
                "capacity vectors "
                "(the weather encoder, the date-time encoder, or the mixer)."
            ),
        ),
        name="weight_norms",
    )


def metric_row(*, frame: pl.DataFrame, arm: str, series: int, stratum: str) -> pl.DataFrame:
    """Return the rows of a metrics table for one arm, series, and stratum."""
    return frame.filter(
        (pl.col("model") == arm) & (pl.col("series") == series) & (pl.col("stratum") == stratum)
    )


def metric_tables() -> None:
    """Print the all-rows tables of the development and the sealed block."""
    arms = (*ARM_ORDER, "Ca-cut", "climatology", "manual_heuristic")
    sources = (
        ("DEVELOPMENT", pl.read_parquet(SCORES / "metrics.parquet")),
        ("SEALED", pl.read_parquet(SEALED / "metrics.parquet")),
    )
    for title, source in sources:
        for series in (28, 27):
            say(text=f"### {title} series {series}: all counted rows")
            say(
                text="| Arm | Rows | CRPS | MAE of median | In 90% band | Below q01 | Below q05 "
                "| Above q95 | Above q99 |"
            )
            say(text="|---|---|---|---|---|---|---|---|---|")
            for arm in arms:
                found = metric_row(frame=source, arm=arm, series=series, stratum="all")
                if found.height == 0:
                    continue
                r = found.row(0, named=True)
                say(
                    text=f"| {arm} | {r['rows']:,} | {r['crps']:.3f} | {r['mae_median']:.3f} "
                    f"| {r['in90']:.3f} | {r['below_q01']:.4f} | {r['below_q05']:.4f} "
                    f"| {r['above_q95']:.4f} | {r['above_q99']:.4f} |"
                )
            say()
            say(text=f"### {title} series {series}: tail pinball loss (points) and twCRPS")
            say(text="| Arm | q01 | q05 | q95 | q99 | twCRPS upper tail | twCRPS lower tail |")
            say(text="|---|---|---|---|---|---|---|")
            for arm in arms:
                found = metric_row(frame=source, arm=arm, series=series, stratum="all")
                if found.height == 0:
                    continue
                r = found.row(0, named=True)
                say(
                    text=f"| {arm} | {r['pinball_q01']:.3f} | {r['pinball_q05']:.3f} "
                    f"| {r['pinball_q95']:.3f} | {r['pinball_q99']:.3f} | {r['twcrps']:.3f} "
                    f"| {r['twcrps_lower']:.3f} |"
                )
            say()


def strata_tables() -> None:
    """Print the strata tables and the contrasts by stratum of the development block."""
    metrics = pl.read_parquet(SCORES / "metrics.parquet")
    dev = json.loads((SCORES / "contrasts.json").read_text())
    say(text="### DEVELOPMENT strata (CRPS, MAE of median, median error; RL, Ca, Ta, Cb, Tb)")
    for series in (28, 27):
        say(text=f"#### series {series}")
        say(
            text="| Stratum | Rows | "
            + " | ".join(f"{c} {a}" for c in ("CRPS", "MAE", "ME") for a in ARM_ORDER)
            + " |"
        )
        say(text="|" + "---|" * 17)
        for stratum in ("all", "sunny_sw", "sunny_csi", "outcome", "lead_12_36"):
            rows = metric_row(frame=metrics, arm="RL", series=series, stratum=stratum)
            parts = [STRATUM_LABEL[stratum], f"{rows['rows'].item():,}"]
            for column in ("crps", "mae_median", "median_err"):
                for arm in ARM_ORDER:
                    found = metric_row(frame=metrics, arm=arm, series=series, stratum=stratum)
                    parts.append(f"{found[column].item():.3f}")
            say(text="| " + " | ".join(parts) + " |")
        say()
    say(text="### Contrasts by stratum (development; point and 97.5% interval)")
    say(text="| Contrast | Series | Stratum | Point | Lower | Upper |")
    say(text="|---|---|---|---|---|---|")
    for name, _label in CONTRASTS:
        for series in (28, 27):
            for stratum in ("all", "sunny_sw", "sunny_csi", "outcome", "lead_12_36"):
                e = dev[f"{name}|{series}|{stratum}"]
                say(
                    text=f"| {name} | {series} | {stratum} | {e['point']:+.3f} "
                    f"| {e['lower']:+.3f} | {e['upper']:+.3f} |"
                )
    say()
    say(text="### Readouts of Ca and the gap of Ta to RL (development, stratum all)")
    for name in ("Q1_cut", "G_Ca_cut", "Ca_minus_Ca_cut", "Ta_minus_RL"):
        for series in (28, 27):
            e = dev[f"{name}|{series}|all"]
            say(
                text=f"{name} series {series}: {e['point']:+.4f} "
                f"({e['lower']:+.4f} to {e['upper']:+.4f})"
            )
    for name in ("Q1", "Q2"):
        e = dev[f"{name}|28|all"]
        status = e["status"]
        say(
            text=f"{name}|28: seed pairs below zero {status['pairs_below_zero']} of 10; "
            f"supported {status['supported']}; refuted {status['refuted']}"
        )
    say()


def sealed_tables() -> None:
    """Print the sealed block's points."""
    sealed = json.loads((SEALED / "result.json").read_text())["points"]
    say(text="### Sealed points (no intervals)")
    for key, value in sealed.items():
        say(text=f"{key}: {value:+.3f}")
    say()


def ood_tables() -> None:
    """Print the out-of-distribution table of the development folds."""
    ood = pl.read_parquet(SCORES / "ood.parquet").filter(pl.col("window") == "development")
    say(text="### Out-of-distribution (development folds)")
    say(
        text="| Fold | Share above the training maximum, series 28 | Excess (MW), series 28 "
        "| Share, series 27 | Excess (MW), series 27 |"
    )
    say(text="|---|---|---|---|---|")
    for month in common.DEVELOPMENT_MONTHS_B:
        a = ood.filter((pl.col("month") == month) & (pl.col("series") == 28)).row(0, named=True)
        b = ood.filter((pl.col("month") == month) & (pl.col("series") == 27)).row(0, named=True)
        say(
            text=f"| {month} | {a['share_above_max']:.0%} "
            f"| {a['excess_mw']:.2f} ({a['excess_share_of_level']:.2%}) "
            f"| {b['share_above_max']:.0%} "
            f"| {b['excess_mw']:.2f} ({b['excess_share_of_level']:.2%}) |"
        )
    for series in (28, 27):
        s = ood.filter(pl.col("series") == series)
        say(
            text=f"series {series}: share min {s['share_above_max'].min():.2f}, "
            f"max {s['share_above_max'].max():.2f}; excess MW min {s['excess_mw'].min():.2f}, "
            f"max {s['excess_mw'].max():.2f}; z_max min {s['z_max'].min():.2f}, "
            f"max {s['z_max'].max():.2f}; training std first fold {s['train_std'][0]:.1f}, "
            f"last fold {s['train_std'][-1]:.1f}"
        )
    say()


def check_tables() -> None:
    """Print the capacity-weight norms and the GPU hours of the time log."""
    say(text="### Weights and time log")
    rows = weight_rows()
    for arm in ("Ca", "Ta", "Cb", "Tb"):
        sub = rows.filter(pl.col("arm") == arm)
        columns = [
            c
            for c in (*common.CAP_NAMES, "solar_h_out")
            if c in sub.columns and sub[c].null_count() < sub.height
        ]
        smallest = min(float(sub[c].to_numpy().min()) for c in columns)
        largest = max(float(sub[c].to_numpy().max()) for c in columns)
        say(
            text=f"{arm}: networks {sub.height}; smallest norm {smallest:.4g}; "
            f"largest {largest:.4g}"
        )
    meta = json.loads((SCORES / "meta.json").read_text())["median_minus_mean_points"]
    say(text="median forecast minus mean forecast (points of capacity), mean and range over folds")
    for arm, values in meta.items():
        for series in (28, 27):
            found = [v for k, v in values.items() if k.startswith(f"{series}|")]
            say(
                text=f"{arm} series {series}: mean {sum(found) / len(found):+.2f}, "
                f"min {min(found):+.2f}, max {max(found):+.2f} over {len(found)} folds"
            )
    hours = {"A": 0.0, "B": 0.0}
    cpu_hours = {"A": 0.0, "B": 0.0}
    for line in (common.DATA_DIR / "logs" / "phase_times.tsv").read_text().splitlines():
        fields = line.split("\t")
        phase = fields[8] if len(fields) > 8 else "A"
        seconds = int(fields[7]) - int(fields[6])
        target = hours if fields[2] == "gpu" else cpu_hours
        target[phase] += seconds / 3600
    say(
        text=f"time log: GPU-process-hours phase A {hours['A']:.3f}, phase B {hours['B']:.3f}; "
        f"CPU-process-hours phase A {cpu_hours['A']:.3f}, phase B {cpu_hours['B']:.3f}"
    )


def tables() -> None:
    """Print the markdown tables that the page copies."""
    metric_tables()
    strata_tables()
    sealed_tables()
    ood_tables()
    check_tables()


def main() -> None:
    """Draw every figure and print every table."""
    os.environ[common.PHASE_ENV] = "B"
    DOCS.mkdir(parents=True, exist_ok=True)
    contrasts_figure()
    per_fold_figure()
    capacity_figure()
    timing_figure()
    strata_figure(
        column="crps",
        name="strata_crps",
        title=(
            "Sunny half-hours score worse than all rows at Bicker Fen and better at "
            "Walpole, and the arms differ little"
        ),
        subtitle=(
            "Mean 13-level CRPS in each stratum (a top decile per series of the forecast "
            "short-wave, of the forecast "
            "clear-sky index, or of PV_Live's observed load factor). Smaller is better. Circle: "
            "RL, Ca, Cb. Square: Ta, Tb."
        ),
        x_title="CRPS (points of effective capacity; smaller is better)",
    )
    strata_figure(
        column="median_err",
        name="strata_median_error",
        title=(
            "On sunny half-hours the median forecast runs too high, by most in the forecast "
            "clear-sky stratum"
        ),
        subtitle=(
            "Median over rows of the signed error of the median forecast (forecast minus reading, "
            "points of effective "
            "capacity). Positive means the forecast is too high. Dashed rule: no error."
        ),
        x_title="Median signed error (points of effective capacity)",
    )
    examples_figures()
    loss_figure()
    weights_figure()
    tables()
    (SCORES / "tables.md").write_text("\n".join(TABLES) + "\n")
    print(f"wrote {SCORES / 'tables.md'}")


if __name__ == "__main__":
    main()
